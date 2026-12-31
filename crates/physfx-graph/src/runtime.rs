//! Zero-allocation compiled DAG runtime, PDC delay execution, sample-accurate event
//! delivery, control-rate automation/expression updates, and numerical instability guard.

use std::collections::BTreeMap;

use physfx_core::dsp::{DelayLine64, validate_block_finite};
use physfx_core::expr::{ExprEvalError, ExprProgram};
use physfx_core::math::clamp;
use physfx_core::node::{DspError, DspNode, ProcessContext};
use physfx_core::signal::{
    AudioBuf, AudioSlice, AudioSliceMut, BlockEvent, ChannelCount, EventPayload, SampleRate,
};
use thiserror::Error;

use crate::GraphError;
use crate::automation::CompiledAutomationLane;
use crate::compiler::{CompileOptions, compile_graph};
use crate::registry::NodeRegistry;
use crate::schema::Patch;
use crate::validate::MAX_PORTS_PER_NODE;

/// Maximum number of pending live events buffered per node without heap allocation.
pub const MAX_LIVE_EVENTS_PER_NODE: usize = 64;

/// Opaque compact handle identifying a modulatable parameter on a compiled node
/// for O(1), zero-allocation real-time updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeParamHandle(u32);

impl NodeParamHandle {
    /// Constructs a handle from its raw integer index (for C-ABI / WASM interop).
    #[inline]
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the raw integer index of this handle (for C-ABI / WASM interop).
    #[inline]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Runtime error returned by [`CompiledGraph::process_block`] or dynamic control setters.
#[derive(Debug, Error)]
pub enum RuntimeError {
    /// Non-finite sample (`NaN` or `Inf`) produced during rendering (maps to Exit Code 5).
    #[error("numerical instability (NaN/Inf) in node `{node_id}` at sample {sample_index}")]
    NumericalInstability { node_id: String, sample_index: u64 },
    /// Requested `block_frames` exceeded the graph's compiled `max_block_size`.
    #[error("block size {actual} exceeds compiled max_block_size {max}")]
    BlockTooLarge { actual: usize, max: usize },
    /// Underlying DSP node error during block processing.
    #[error("DSP error in node `{node_id}`: {source}")]
    Dsp { node_id: String, source: DspError },
    /// Compiled macro expression failed to evaluate at runtime.
    #[error("expression evaluation error in node `{node_id}`: {source}")]
    ExpressionEval {
        node_id: String,
        source: ExprEvalError,
    },
    /// Invalid macro slot or out-of-bounds macro value supplied to `set_macro_by_slot`.
    #[error("invalid macro update for slot {slot}: {message}")]
    InvalidMacroUpdate { slot: u16, message: String },
    /// Invalid handle or out-of-bounds value supplied to `set_node_param_by_handle`.
    #[error("invalid node param update for handle {handle}: {message}")]
    InvalidParamUpdate { handle: u32, message: String },
    /// Invalid node index supplied to `trigger_event`.
    #[error("invalid node index {node_index} for live event trigger")]
    InvalidNodeIndex { node_index: usize },
    /// Invalid event payload (e.g., non-finite velocity) supplied to `trigger_event`.
    #[error("invalid live event payload: {message}")]
    InvalidEventPayload { message: String },
    /// Pre-allocated per-node live event buffer reached capacity without reallocation.
    #[error("live event queue full for node index {node_index} (capacity {capacity})")]
    EventQueueFull { node_index: usize, capacity: usize },
}

/// Static pre-allocated PDC compensation delay line for mono or stereo audio paths.
pub(crate) enum PdcDelay {
    Mono {
        line: DelayLine64,
        delay_samples: usize,
    },
    Stereo {
        left: DelayLine64,
        right: DelayLine64,
        delay_samples: usize,
    },
}

impl PdcDelay {
    pub(crate) fn new(channels: ChannelCount, delay_samples: usize) -> Self {
        match channels {
            ChannelCount::Mono => Self::Mono {
                line: DelayLine64::new(delay_samples),
                delay_samples,
            },
            ChannelCount::Stereo => Self::Stereo {
                left: DelayLine64::new(delay_samples),
                right: DelayLine64::new(delay_samples),
                delay_samples,
            },
        }
    }

    pub(crate) fn reset(&mut self) {
        match self {
            Self::Mono { line, .. } => line.reset(),
            Self::Stereo { left, right, .. } => {
                left.reset();
                right.reset();
            }
        }
    }

    #[inline]
    pub(crate) fn process(&mut self, src: AudioSlice<'_>, dst: &mut AudioBuf, frames: usize) {
        match (self, src, dst.as_slice_mut(frames)) {
            (
                Self::Mono {
                    line,
                    delay_samples,
                },
                AudioSlice::Mono(src_l),
                AudioSliceMut::Mono(dst_l),
            ) => {
                let d = *delay_samples;
                for (out_s, &in_s) in dst_l.iter_mut().zip(src_l.iter()) {
                    line.push(in_s as f64);
                    *out_s = line.read_int(d) as f32;
                }
            }
            (
                Self::Stereo {
                    left,
                    right,
                    delay_samples,
                },
                AudioSlice::Stereo(src_l, src_r),
                AudioSliceMut::Stereo(dst_l, dst_r),
            ) => {
                let d = *delay_samples;
                for ((out_l, out_r), (&in_l, &in_r)) in dst_l
                    .iter_mut()
                    .zip(dst_r.iter_mut())
                    .zip(src_l.iter().zip(src_r.iter()))
                {
                    left.push(in_l as f64);
                    right.push(in_r as f64);
                    *out_l = left.read_int(d) as f32;
                    *out_r = right.read_int(d) as f32;
                }
            }
            _ => unreachable!("PDC delay channel layout matches source and scratch buffer"),
        }
    }
}

pub(crate) struct CompiledAudioEdge {
    pub(crate) src_node: usize,
    pub(crate) src_port: usize,
    pub(crate) dst_port: usize,
    pub(crate) gain_lin: f32,
    pub(crate) pdc_delay: Option<PdcDelay>,
}

pub(crate) enum CompiledControlDestination {
    Port(usize),
    Param { param_id: usize, min: f64, max: f64 },
}

pub(crate) struct CompiledControlEdge {
    pub(crate) src_node: usize,
    pub(crate) src_port: usize,
    pub(crate) gain_lin: f64,
    pub(crate) pdc_delay: Option<(DelayLine64, usize)>,
    pub(crate) dst: CompiledControlDestination,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ScheduledEvent {
    pub(crate) sample_index: u64,
    pub(crate) payload: EventPayload,
}

pub(crate) struct CompiledNodeParam {
    pub(crate) node_idx: usize,
    pub(crate) node_id: String,
    pub(crate) name: &'static str,
    pub(crate) param_id: usize,
    pub(crate) min: f64,
    pub(crate) max: f64,
    pub(crate) initial_value: f64,
    pub(crate) current_value: f64,
    pub(crate) modified_live: bool,
}

pub(crate) struct CompiledNode {
    pub(crate) id: String,
    pub(crate) dsp: Box<dyn DspNode>,
    pub(crate) audio_ins: Vec<AudioBuf>,
    pub(crate) audio_outs: Vec<AudioBuf>,
    pub(crate) control_ins: Vec<Vec<f64>>,
    pub(crate) control_outs: Vec<Vec<f64>>,
    pub(crate) audio_edges: Vec<CompiledAudioEdge>,
    pub(crate) control_edges: Vec<CompiledControlEdge>,
    pub(crate) scheduled_events: Vec<ScheduledEvent>,
    pub(crate) event_cursor: usize,
    pub(crate) live_events: Vec<ScheduledEvent>,
    pub(crate) block_events: Vec<BlockEvent>,
    pub(crate) pdc_in_latency: usize,
    pub(crate) pdc_out_latency: usize,
}

pub(crate) struct CompiledParamBinding {
    pub(crate) node_idx: usize,
    pub(crate) param_id: usize,
    pub(crate) program: ExprProgram,
    pub(crate) used_macros: Vec<u16>,
    pub(crate) min: f64,
    pub(crate) max: f64,
}

pub(crate) struct CompiledMacroAutomation {
    pub(crate) macro_slot: u16,
    pub(crate) lane: CompiledAutomationLane,
    pub(crate) min: f64,
    pub(crate) max: f64,
}

pub(crate) struct CompiledParamAutomation {
    pub(crate) node_idx: usize,
    pub(crate) param_id: usize,
    pub(crate) lane: CompiledAutomationLane,
    pub(crate) min: f64,
    pub(crate) max: f64,
    pub(crate) pdc_in_latency: usize,
}

pub(crate) struct CompiledOutput {
    pub(crate) name: String,
    pub(crate) src_node: usize,
    pub(crate) src_port: usize,
    pub(crate) buf: AudioBuf,
    pub(crate) pdc_delay: Option<PdcDelay>,
}

pub(crate) struct CompiledGraphParts {
    pub(crate) sample_rate: SampleRate,
    pub(crate) channels: ChannelCount,
    pub(crate) duration_s: f64,
    pub(crate) effective_seed: u64,
    pub(crate) max_block_size: usize,
    pub(crate) total_pdc_latency: usize,
    pub(crate) macro_slots: BTreeMap<String, u16>,
    pub(crate) macro_names: Vec<String>,
    pub(crate) macro_bounds: Vec<(f64, f64)>,
    pub(crate) macro_values: Vec<f64>,
    pub(crate) resolved_macros: BTreeMap<String, f64>,
    pub(crate) resolved_node_params: BTreeMap<String, BTreeMap<String, f64>>,
    pub(crate) resolved_jitter_values: BTreeMap<String, f64>,
    pub(crate) resolved_event_times_s: BTreeMap<String, f64>,
    pub(crate) node_indices: BTreeMap<String, usize>,
    pub(crate) node_params: Vec<CompiledNodeParam>,
    pub(crate) nodes: Vec<CompiledNode>,
    pub(crate) param_bindings: Vec<CompiledParamBinding>,
    pub(crate) macro_automations: Vec<CompiledMacroAutomation>,
    pub(crate) param_automations: Vec<CompiledParamAutomation>,
    pub(crate) initial_dynamic_params: Vec<(usize, usize, f64)>,
    pub(crate) outputs: Vec<CompiledOutput>,
    pub(crate) main_output_index: usize,
}

/// Prepared, zero-allocation audio/control DAG runtime with automatic PDC alignment.
pub struct CompiledGraph {
    sample_rate: SampleRate,
    channels: ChannelCount,
    duration_s: f64,
    effective_seed: u64,
    max_block_size: usize,
    total_pdc_latency: usize,
    sample_cursor: u64,
    last_block_frames: usize,

    macro_slots: BTreeMap<String, u16>,
    macro_names: Vec<String>,
    macro_bounds: Vec<(f64, f64)>,
    initial_macro_values: Vec<f64>,
    macro_values: Vec<f64>,
    macro_dirty: Vec<bool>,

    resolved_macros: BTreeMap<String, f64>,
    resolved_node_params: BTreeMap<String, BTreeMap<String, f64>>,
    resolved_jitter_values: BTreeMap<String, f64>,
    resolved_event_times_s: BTreeMap<String, f64>,

    node_indices: BTreeMap<String, usize>,
    node_params: Vec<CompiledNodeParam>,
    nodes: Vec<CompiledNode>,
    param_bindings: Vec<CompiledParamBinding>,
    macro_automations: Vec<CompiledMacroAutomation>,
    param_automations: Vec<CompiledParamAutomation>,
    initial_dynamic_params: Vec<(usize, usize, f64)>,

    outputs: Vec<CompiledOutput>,
    main_output_index: usize,

    // Pre-allocated scratch buffers used for PDC edge delays (zero allocations on hot path).
    scratch_mono: AudioBuf,
    scratch_stereo: AudioBuf,
    scratch_control: Vec<f64>,
}

impl CompiledGraph {
    /// Validates and compiles a [`Patch`] using default [`CompileOptions`]
    /// (`apply_jitter = variation_index > 0`, `max_block_size = DEFAULT_BLOCK_SIZE`).
    pub fn compile(
        patch: &Patch,
        registry: &NodeRegistry,
        macro_overrides: &BTreeMap<String, f64>,
        variation_index: u32,
    ) -> Result<Self, GraphError> {
        let options = CompileOptions {
            macro_overrides: macro_overrides.clone(),
            variation_index,
            apply_jitter: variation_index > 0,
            ..CompileOptions::default()
        };
        compile_graph(patch, registry, &options)
    }

    /// Validates and compiles a [`Patch`] with explicit [`CompileOptions`].
    pub fn compile_with_options(
        patch: &Patch,
        registry: &NodeRegistry,
        options: &CompileOptions,
    ) -> Result<Self, GraphError> {
        compile_graph(patch, registry, options)
    }

    pub(crate) fn from_parts(parts: CompiledGraphParts) -> Self {
        let macro_count = parts.macro_values.len();
        let initial_macro_values = parts.macro_values.clone();
        Self {
            sample_rate: parts.sample_rate,
            channels: parts.channels,
            duration_s: parts.duration_s,
            effective_seed: parts.effective_seed,
            max_block_size: parts.max_block_size,
            total_pdc_latency: parts.total_pdc_latency,
            sample_cursor: 0,
            last_block_frames: 0,
            macro_slots: parts.macro_slots,
            macro_names: parts.macro_names,
            macro_bounds: parts.macro_bounds,
            initial_macro_values,
            macro_values: parts.macro_values,
            macro_dirty: vec![false; macro_count],
            resolved_macros: parts.resolved_macros,
            resolved_node_params: parts.resolved_node_params,
            resolved_jitter_values: parts.resolved_jitter_values,
            resolved_event_times_s: parts.resolved_event_times_s,
            node_indices: parts.node_indices,
            node_params: parts.node_params,
            nodes: parts.nodes,
            param_bindings: parts.param_bindings,
            macro_automations: parts.macro_automations,
            param_automations: parts.param_automations,
            initial_dynamic_params: parts.initial_dynamic_params,
            outputs: parts.outputs,
            main_output_index: parts.main_output_index,
            scratch_mono: AudioBuf::new(ChannelCount::Mono, parts.max_block_size),
            scratch_stereo: AudioBuf::new(ChannelCount::Stereo, parts.max_block_size),
            scratch_control: vec![0.0f64; parts.max_block_size],
        }
    }

    /// Configured render sample rate.
    #[inline]
    pub fn sample_rate(&self) -> SampleRate {
        self.sample_rate
    }

    /// Configured render channel count.
    #[inline]
    pub fn channels(&self) -> ChannelCount {
        self.channels
    }

    /// Configured nominal render duration in seconds.
    #[inline]
    pub fn duration_s(&self) -> f64 {
        self.duration_s
    }

    /// Maximum supported block size in frames for [`Self::process_block`].
    #[inline]
    pub fn max_block_size(&self) -> usize {
        self.max_block_size
    }

    /// Total PDC latency in samples across all declared outputs.
    #[inline]
    pub fn total_pdc_latency_samples(&self) -> usize {
        self.total_pdc_latency
    }

    /// Current absolute sample cursor (number of samples processed since construction or [`Self::reset`]).
    #[inline]
    pub fn sample_cursor(&self) -> u64 {
        self.sample_cursor
    }

    /// Number of frames produced by the most recent [`Self::process_block`] call.
    #[inline]
    pub fn last_block_frames(&self) -> usize {
        self.last_block_frames
    }

    /// Topological execution order of node IDs.
    pub fn execution_order(&self) -> Vec<&str> {
        self.nodes.iter().map(|n| n.id.as_str()).collect()
    }

    /// Returns the aligned input latency (in samples) for a specific node.
    pub fn node_pdc_in_latency(&self, node_id: &str) -> Option<usize> {
        self.nodes
            .iter()
            .find(|n| n.id == node_id)
            .map(|n| n.pdc_in_latency)
    }

    /// Returns the aligned output latency (in samples) for a specific node.
    pub fn node_pdc_out_latency(&self, node_id: &str) -> Option<usize> {
        self.nodes
            .iter()
            .find(|n| n.id == node_id)
            .map(|n| n.pdc_out_latency)
    }

    /// Returns the initially resolved macro values (after overrides and optional jitter).
    pub fn resolved_macros(&self) -> &BTreeMap<String, f64> {
        &self.resolved_macros
    }

    /// Returns the initially resolved parameter values per node (after defaults, expressions, and optional jitter).
    pub fn resolved_node_params(&self) -> &BTreeMap<String, BTreeMap<String, f64>> {
        &self.resolved_node_params
    }

    /// Returns the final clamped values for every applied `variations.jitter` rule keyed by
    /// canonical target path (empty when `apply_jitter == false` or no jitter rules exist).
    pub fn resolved_jitter_values(&self) -> &BTreeMap<String, f64> {
        &self.resolved_jitter_values
    }

    /// Returns the resolved trigger time (seconds) for every declared event keyed by `event.id`
    /// (reflecting nominal `time_s` or clamped jittered `time_s` in `[0.0, duration_s]`).
    pub fn resolved_event_times_s(&self) -> &BTreeMap<String, f64> {
        &self.resolved_event_times_s
    }

    /// Returns the effective global seed used for both per-node PRNG and variation jitter streams
    /// (`CompileOptions.seed_override.unwrap_or(patch.render.seed)`).
    #[inline]
    pub fn effective_seed(&self) -> u64 {
        self.effective_seed
    }

    /// Number of declared macros in the compiled graph.
    #[inline]
    pub fn macro_count(&self) -> usize {
        self.macro_names.len()
    }

    /// Returns the macro name for `slot`, if in bounds.
    #[inline]
    pub fn macro_name(&self, slot: u16) -> Option<&str> {
        self.macro_names.get(slot as usize).map(String::as_str)
    }

    /// Returns the validated `(min, max)` bounds for macro `slot`, if in bounds.
    #[inline]
    pub fn macro_bounds(&self, slot: u16) -> Option<(f64, f64)> {
        self.macro_bounds.get(slot as usize).copied()
    }

    /// Looks up the compact slot index of a macro by name.
    pub fn macro_slot(&self, name: &str) -> Option<u16> {
        self.macro_slots.get(name).copied()
    }

    /// Returns the current runtime value of a macro slot.
    #[inline]
    pub fn macro_value(&self, slot: u16) -> Option<f64> {
        self.macro_values.get(slot as usize).copied()
    }

    /// Updates a macro value by slot index with **zero heap allocations** on success.
    ///
    /// Dependent macro expressions are re-evaluated on the next [`Self::process_block`].
    pub fn set_macro_by_slot(&mut self, slot: u16, value: f64) -> Result<(), RuntimeError> {
        let idx = slot as usize;
        let Some(&(min, max)) = self.macro_bounds.get(idx) else {
            return Err(RuntimeError::InvalidMacroUpdate {
                slot,
                message: "macro slot out of bounds".to_string(),
            });
        };
        if !value.is_finite() || value < min || value > max {
            return Err(RuntimeError::InvalidMacroUpdate {
                slot,
                message: format!("value {value} outside bounds [{min}..={max}]"),
            });
        }
        if self.macro_values[idx] != value {
            self.macro_values[idx] = value;
            self.macro_dirty[idx] = true;
        }
        Ok(())
    }

    /// Number of compiled DSP nodes in topological execution order.
    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the node ID at topological `node_index`, if in bounds.
    #[inline]
    pub fn node_name(&self, node_index: usize) -> Option<&str> {
        self.nodes.get(node_index).map(|n| n.id.as_str())
    }

    /// Looks up a node's topological index by its patch ID (zero heap allocations).
    #[inline]
    pub fn node_index(&self, node_id: &str) -> Option<usize> {
        self.node_indices.get(node_id).copied()
    }

    /// Number of directly addressable runtime node parameters exposed via [`NodeParamHandle`].
    #[inline]
    pub fn node_param_count(&self) -> usize {
        self.node_params.len()
    }

    /// Resolves `(node_id, param_name)` to a compact [`NodeParamHandle`] for O(1),
    /// zero-allocation real-time updates (lookup itself allocates zero bytes).
    pub fn node_param_handle(&self, node_id: &str, param_name: &str) -> Option<NodeParamHandle> {
        for (idx, entry) in self.node_params.iter().enumerate() {
            if entry.node_id == node_id && entry.name == param_name {
                return Some(NodeParamHandle::from_raw(idx as u32));
            }
        }
        None
    }

    /// Returns `(node_id, param_name, min, max)` metadata for `handle`, if valid.
    #[inline]
    pub fn node_param_info(&self, handle: NodeParamHandle) -> Option<(&str, &str, f64, f64)> {
        self.node_params
            .get(handle.as_u32() as usize)
            .map(|p| (p.node_id.as_str(), p.name, p.min, p.max))
    }

    /// Returns the validated `(min, max)` bounds for `handle`, if valid.
    #[inline]
    pub fn node_param_bounds(&self, handle: NodeParamHandle) -> Option<(f64, f64)> {
        self.node_params
            .get(handle.as_u32() as usize)
            .map(|p| (p.min, p.max))
    }

    /// Returns the last set/initial runtime value of `handle`, if valid.
    #[inline]
    pub fn node_param_value(&self, handle: NodeParamHandle) -> Option<f64> {
        self.node_params
            .get(handle.as_u32() as usize)
            .map(|p| p.current_value)
    }

    /// Updates a compiled node's modulatable parameter directly by [`NodeParamHandle`] with
    /// **zero heap allocations** on success.
    pub fn set_node_param_by_handle(
        &mut self,
        handle: NodeParamHandle,
        value: f64,
    ) -> Result<(), RuntimeError> {
        let idx = handle.as_u32() as usize;
        let Some(entry) = self.node_params.get_mut(idx) else {
            return Err(RuntimeError::InvalidParamUpdate {
                handle: handle.as_u32(),
                message: "node param handle out of bounds".to_string(),
            });
        };
        if !value.is_finite() || value < entry.min || value > entry.max {
            return Err(RuntimeError::InvalidParamUpdate {
                handle: handle.as_u32(),
                message: format!(
                    "value {value} outside bounds [{}..={}]",
                    entry.min, entry.max
                ),
            });
        }
        let node = &mut self.nodes[entry.node_idx];
        if let Err(err) = node.dsp.set_param_by_id(entry.param_id, value) {
            return Err(RuntimeError::Dsp {
                node_id: node.id.clone(),
                source: err,
            });
        }
        entry.current_value = value;
        entry.modified_live = true;
        Ok(())
    }

    /// Schedules a sample-accurate live event on `node_index` at `sample_offset` frames from the
    /// current [`Self::sample_cursor`] with **zero heap allocations** on success.
    ///
    /// Events with `sample_offset >= block_frames` remain queued in the node's pre-allocated
    /// buffer and fire automatically on the exact later block containing that sample index.
    pub fn trigger_event(
        &mut self,
        node_index: usize,
        sample_offset: usize,
        velocity: f64,
        tag: u32,
    ) -> Result<(), RuntimeError> {
        if !velocity.is_finite() {
            return Err(RuntimeError::InvalidEventPayload {
                message: format!("event velocity must be finite, got {velocity}"),
            });
        }
        let Some(node) = self.nodes.get_mut(node_index) else {
            return Err(RuntimeError::InvalidNodeIndex { node_index });
        };
        if node.live_events.len() >= node.live_events.capacity() {
            return Err(RuntimeError::EventQueueFull {
                node_index,
                capacity: node.live_events.capacity(),
            });
        }
        let sample_index = self.sample_cursor.saturating_add(sample_offset as u64);
        node.live_events.push(ScheduledEvent {
            sample_index,
            payload: EventPayload { velocity, tag },
        });
        Ok(())
    }

    /// Queries all [`physfx_core::node::PeriodicSource`] nodes in the compiled graph and returns
    /// the maximum valid finite positive fundamental cycle period in seconds (for `physfx loop`).
    ///
    /// Selecting the maximum period ensures multi-rotor patches (e.g., `main_rotor` + `tail_rotor`)
    /// always lock onto the slowest full shaft revolution regardless of node naming or topological order.
    pub fn fundamental_period_s(&self) -> Option<f64> {
        let mut max_period: Option<f64> = None;
        for node in &self.nodes {
            if let Some(periodic) = node.dsp.as_periodic()
                && let Some(period) = periodic.fundamental_period_s()
                && period.is_finite()
                && period > 0.0
            {
                max_period = Some(match max_period {
                    Some(prev) => prev.max(period),
                    None => period,
                });
            }
        }
        max_period
    }

    /// Queries the maximum physical direct-path acoustic arrival delay (seconds) across all
    /// `AtmosphericPropagation` nodes in the compiled graph, using their post-jitter resolved
    /// `distance_m`, `source_height_m`, `listener_height_m`, and `temp_c`.
    ///
    /// Always reports the true physical delay (`r1 / c(T)`) regardless of each node's
    /// `apply_propagation_delay` setting. Returns `None` when the graph contains no
    /// `AtmosphericPropagation` nodes.
    pub fn physical_arrival_delay_s(&self) -> Option<f64> {
        let mut max_delay: Option<f64> = None;
        let defaults = physfx_fx::propagation::AtmosphericPropagationParams::default();
        for node in &self.nodes {
            if node.dsp.descriptor().type_name
                != physfx_fx::propagation::ATMOSPHERIC_PROPAGATION_DESCRIPTOR.type_name
            {
                continue;
            }
            let params = self.resolved_node_params.get(&node.id);
            let distance_m = params
                .and_then(|p| p.get("distance_m"))
                .copied()
                .unwrap_or(defaults.distance_m);
            let source_height_m = params
                .and_then(|p| p.get("source_height_m"))
                .copied()
                .unwrap_or(defaults.source_height_m);
            let listener_height_m = params
                .and_then(|p| p.get("listener_height_m"))
                .copied()
                .unwrap_or(defaults.listener_height_m);
            let temp_c = params
                .and_then(|p| p.get("temp_c"))
                .copied()
                .unwrap_or(defaults.temp_c);
            let delay = physfx_fx::propagation::compute_arrival_delay_s(
                distance_m,
                source_height_m,
                listener_height_m,
                temp_c,
            );
            if delay.is_finite() {
                max_delay = Some(match max_delay {
                    Some(prev) => prev.max(delay),
                    None => delay,
                });
            }
        }
        max_delay
    }

    /// Number of declared output buses.
    #[inline]
    pub fn output_count(&self) -> usize {
        self.outputs.len()
    }

    /// Returns the declared output bus name at index `idx`, if in bounds.
    #[inline]
    pub fn output_name(&self, idx: usize) -> Option<&str> {
        self.outputs.get(idx).map(|o| o.name.as_str())
    }

    /// Returns the channel layout (`Mono` or `Stereo`) of output bus `idx`, if in bounds.
    #[inline]
    pub fn output_channels(&self, idx: usize) -> Option<ChannelCount> {
        self.outputs.get(idx).map(|o| o.buf.channels())
    }

    /// Lists all declared output bus names in deterministic sorted order.
    pub fn output_names(&self) -> Vec<&str> {
        self.outputs.iter().map(|o| o.name.as_str()).collect()
    }

    /// Resolves a declared output bus name to its compact index for O(1) hot-path reads.
    pub fn output_index(&self, name: &str) -> Option<usize> {
        self.outputs
            .binary_search_by(|o| o.name.as_str().cmp(name))
            .ok()
    }

    /// Borrows the audio slice produced for output bus `idx` on the most recent block.
    #[inline]
    pub fn output_by_index(&self, idx: usize) -> Option<AudioSlice<'_>> {
        self.outputs
            .get(idx)
            .map(|o| o.buf.as_slice(self.last_block_frames))
    }

    /// Borrows the audio slice produced for named output bus `name` on the most recent block
    /// (zero heap allocations via binary search).
    #[inline]
    pub fn output(&self, name: &str) -> Option<AudioSlice<'_>> {
        let idx = self.output_index(name)?;
        self.output_by_index(idx)
    }

    /// Borrows the `"main"` output bus slice from the most recent [`Self::process_block`].
    #[inline]
    pub fn main_output(&self) -> AudioSlice<'_> {
        self.outputs[self.main_output_index]
            .buf
            .as_slice(self.last_block_frames)
    }

    /// Resets all node states, PDC delay lines, event cursors, and dynamic parameters
    /// deterministically back to sample 0 with zero heap allocations.
    pub fn reset(&mut self) {
        self.sample_cursor = 0;
        self.last_block_frames = 0;
        self.macro_values
            .copy_from_slice(&self.initial_macro_values);
        self.macro_dirty.fill(false);

        // Restore any dynamic params whose runtime values were mutated during playback
        // BEFORE calling `node.dsp.reset()` so each node snaps internal smoothers and
        // derived coefficients cleanly to initial values.
        for &(node_idx, param_id, init_val) in &self.initial_dynamic_params {
            let _ = self.nodes[node_idx].dsp.set_param_by_id(param_id, init_val);
        }
        for param in &mut self.node_params {
            if param.modified_live {
                let _ = self.nodes[param.node_idx]
                    .dsp
                    .set_param_by_id(param.param_id, param.initial_value);
                param.current_value = param.initial_value;
                param.modified_live = false;
            }
        }

        for node in &mut self.nodes {
            node.dsp.reset();
            node.event_cursor = 0;
            node.live_events.clear();
            node.block_events.clear();
            for buf in &mut node.audio_ins {
                buf.clear(buf.capacity_frames());
            }
            for buf in &mut node.audio_outs {
                buf.clear(buf.capacity_frames());
            }
            for buf in &mut node.control_ins {
                buf.fill(0.0);
            }
            for buf in &mut node.control_outs {
                buf.fill(0.0);
            }
            for edge in &mut node.audio_edges {
                if let Some(delay) = &mut edge.pdc_delay {
                    delay.reset();
                }
            }
            for edge in &mut node.control_edges {
                if let Some((delay, _)) = &mut edge.pdc_delay {
                    delay.reset();
                }
            }
        }

        for out in &mut self.outputs {
            out.buf.clear(out.buf.capacity_frames());
            if let Some(delay) = &mut out.pdc_delay {
                delay.reset();
            }
        }
    }

    /// Processes a single audio/control block of `block_frames` samples with **ZERO heap allocations**.
    ///
    /// After `Ok(())`, read aligned output buffers via [`Self::main_output`], [`Self::output`],
    /// or [`Self::output_by_index`].
    pub fn process_block(&mut self, block_frames: usize) -> Result<(), RuntimeError> {
        if block_frames > self.max_block_size {
            return Err(RuntimeError::BlockTooLarge {
                actual: block_frames,
                max: self.max_block_size,
            });
        }
        if block_frames == 0 {
            self.last_block_frames = 0;
            return Ok(());
        }

        let sr_inv = self.sample_rate.inv_f64();
        let block_time_s = (self.sample_cursor as f64) * sr_inv;

        // 1. Evaluate macro automation lanes at block start time.
        for auto in &self.macro_automations {
            let val = clamp(auto.lane.eval(block_time_s), auto.min, auto.max);
            let slot = auto.macro_slot as usize;
            if self.macro_values[slot] != val {
                self.macro_values[slot] = val;
                self.macro_dirty[slot] = true;
            }
        }

        // 2. Re-evaluate dependent macro expressions when any referenced macro changed.
        for binding in &self.param_bindings {
            let mut needs_eval = false;
            for &slot in &binding.used_macros {
                if self.macro_dirty[slot as usize] {
                    needs_eval = true;
                    break;
                }
            }
            if !needs_eval {
                continue;
            }
            let val = match binding.program.eval(&self.macro_values) {
                Ok(v) => clamp(v, binding.min, binding.max),
                Err(ExprEvalError::NonFiniteResult) => {
                    return Err(RuntimeError::NumericalInstability {
                        node_id: self.nodes[binding.node_idx].id.clone(),
                        sample_index: self.sample_cursor,
                    });
                }
                Err(err) => {
                    return Err(RuntimeError::ExpressionEval {
                        node_id: self.nodes[binding.node_idx].id.clone(),
                        source: err,
                    });
                }
            };
            let node = &mut self.nodes[binding.node_idx];
            if let Err(err) = node.dsp.set_param_by_id(binding.param_id, val) {
                return Err(RuntimeError::Dsp {
                    node_id: node.id.clone(),
                    source: err,
                });
            }
        }
        self.macro_dirty.fill(false);

        // 3. Evaluate direct node-param automation lanes (aligned with node upstream PDC).
        for auto in &self.param_automations {
            let aligned_sample = self
                .sample_cursor
                .saturating_sub(auto.pdc_in_latency as u64);
            let t = (aligned_sample as f64) * sr_inv;
            let val = clamp(auto.lane.eval(t), auto.min, auto.max);
            let node = &mut self.nodes[auto.node_idx];
            if let Err(err) = node.dsp.set_param_by_id(auto.param_id, val) {
                return Err(RuntimeError::Dsp {
                    node_id: node.id.clone(),
                    source: err,
                });
            }
        }

        // 4. Execute nodes in topological order (src_node < node_idx is guaranteed).
        let node_count = self.nodes.len();
        let sample_cursor = self.sample_cursor;
        let sample_rate = self.sample_rate;
        let block_end = sample_cursor + block_frames as u64;

        for node_idx in 0..node_count {
            let (upstream, current_and_rest) = self.nodes.split_at_mut(node_idx);
            let node = &mut current_and_rest[0];

            // 4a. Clear input accumulators.
            for in_buf in &mut node.audio_ins {
                in_buf.clear(block_frames);
            }
            for ctrl_in in &mut node.control_ins {
                ctrl_in[..block_frames].fill(0.0);
            }

            // 4b. Route incoming audio edges (PDC delay + linear gain + equal-power upmix).
            for edge in &mut node.audio_edges {
                let src_slice =
                    upstream[edge.src_node].audio_outs[edge.src_port].as_slice(block_frames);
                let dst_buf = &mut node.audio_ins[edge.dst_port];
                if let Some(delay) = &mut edge.pdc_delay {
                    match src_slice.channels() {
                        ChannelCount::Mono => {
                            delay.process(src_slice, &mut self.scratch_mono, block_frames);
                            dst_buf.add_scaled_from(
                                self.scratch_mono.as_slice(block_frames),
                                edge.gain_lin,
                            );
                        }
                        ChannelCount::Stereo => {
                            delay.process(src_slice, &mut self.scratch_stereo, block_frames);
                            dst_buf.add_scaled_from(
                                self.scratch_stereo.as_slice(block_frames),
                                edge.gain_lin,
                            );
                        }
                    }
                } else {
                    dst_buf.add_scaled_from(src_slice, edge.gain_lin);
                }
            }

            // 4c. Route incoming control-rate edges (to ControlRate ports or node params).
            for edge in &mut node.control_edges {
                let src_ctrl = &upstream[edge.src_node].control_outs[edge.src_port][..block_frames];
                let gain = edge.gain_lin;

                let ctrl_slice: &[f64] = if let Some((delay, delay_samples)) = &mut edge.pdc_delay {
                    let d = *delay_samples;
                    for (dst_s, &src_s) in self.scratch_control[..block_frames]
                        .iter_mut()
                        .zip(src_ctrl.iter())
                    {
                        delay.push(src_s);
                        *dst_s = delay.read_int(d) * gain;
                    }
                    &self.scratch_control[..block_frames]
                } else if gain != 1.0 {
                    for (dst_s, &src_s) in self.scratch_control[..block_frames]
                        .iter_mut()
                        .zip(src_ctrl.iter())
                    {
                        *dst_s = src_s * gain;
                    }
                    &self.scratch_control[..block_frames]
                } else {
                    src_ctrl
                };

                match edge.dst {
                    CompiledControlDestination::Port(dst_port) => {
                        node.control_ins[dst_port][..block_frames].copy_from_slice(ctrl_slice);
                    }
                    CompiledControlDestination::Param { param_id, min, max } => {
                        let raw_val = ctrl_slice[block_frames - 1];
                        if !raw_val.is_finite() {
                            return Err(RuntimeError::NumericalInstability {
                                node_id: node.id.clone(),
                                sample_index: sample_cursor + (block_frames - 1) as u64,
                            });
                        }
                        let clamped = clamp(raw_val, min, max);
                        if let Err(err) = node.dsp.set_param_by_id(param_id, clamped) {
                            return Err(RuntimeError::Dsp {
                                node_id: node.id.clone(),
                                source: err,
                            });
                        }
                    }
                }
            }

            // 4d. Clear output buffers.
            for out_buf in &mut node.audio_outs {
                out_buf.clear(block_frames);
            }
            for ctrl_out in &mut node.control_outs {
                ctrl_out[..block_frames].fill(0.0);
            }

            // 4e. Gather block-relative sample-accurate events (scheduled + live, zero alloc).
            node.block_events.clear();
            while node.event_cursor < node.scheduled_events.len() {
                let ev = node.scheduled_events[node.event_cursor];
                if ev.sample_index < sample_cursor {
                    node.event_cursor += 1;
                    continue;
                }
                if ev.sample_index >= block_end {
                    break;
                }
                node.block_events.push(BlockEvent {
                    sample_offset: (ev.sample_index - sample_cursor) as usize,
                    payload: ev.payload,
                });
                node.event_cursor += 1;
            }

            if !node.live_events.is_empty() {
                let mut added_live = false;
                let mut write_idx = 0usize;
                for read_idx in 0..node.live_events.len() {
                    let ev = node.live_events[read_idx];
                    if ev.sample_index < sample_cursor {
                        // Drop stale past event without retaining.
                        continue;
                    }
                    if ev.sample_index < block_end {
                        node.block_events.push(BlockEvent {
                            sample_offset: (ev.sample_index - sample_cursor) as usize,
                            payload: ev.payload,
                        });
                        added_live = true;
                    } else {
                        node.live_events[write_idx] = ev;
                        write_idx += 1;
                    }
                }
                node.live_events.truncate(write_idx);

                // In-place stable insertion sort by `sample_offset` (O(N), zero heap allocation).
                if added_live && node.block_events.len() > 1 {
                    for i in 1..node.block_events.len() {
                        let key = node.block_events[i];
                        let mut j = i;
                        while j > 0 && node.block_events[j - 1].sample_offset > key.sample_offset {
                            node.block_events[j] = node.block_events[j - 1];
                            j -= 1;
                        }
                        node.block_events[j] = key;
                    }
                }
            }

            // 4f. Build ProcessContext strictly on stack (zero heap allocations).
            let mut audio_in_arr = [AudioSlice::Mono(&[]); MAX_PORTS_PER_NODE];
            let n_ain = node.audio_ins.len();
            for (slot, buf) in audio_in_arr.iter_mut().zip(node.audio_ins.iter()) {
                *slot = buf.as_slice(block_frames);
            }

            let mut audio_out_arr: [AudioSliceMut<'_>; MAX_PORTS_PER_NODE] =
                core::array::from_fn(|_| AudioSliceMut::Mono(&mut []));
            let n_aout = node.audio_outs.len();
            for (slot, buf) in audio_out_arr.iter_mut().zip(node.audio_outs.iter_mut()) {
                *slot = buf.as_slice_mut(block_frames);
            }

            let mut control_in_arr: [&[f64]; MAX_PORTS_PER_NODE] = [&[]; MAX_PORTS_PER_NODE];
            let n_cin = node.control_ins.len();
            for (slot, buf) in control_in_arr.iter_mut().zip(node.control_ins.iter()) {
                *slot = &buf[..block_frames];
            }

            let mut control_out_arr: [&mut [f64]; MAX_PORTS_PER_NODE] =
                core::array::from_fn(|_| &mut [][..]);
            let n_cout = node.control_outs.len();
            for (slot, buf) in control_out_arr.iter_mut().zip(node.control_outs.iter_mut()) {
                *slot = &mut buf[..block_frames];
            }

            let mut ctx = ProcessContext {
                sample_rate,
                block_frames,
                sample_cursor,
                audio_in: &audio_in_arr[..n_ain],
                audio_out: &mut audio_out_arr[..n_aout],
                control_in: &control_in_arr[..n_cin],
                control_out: &mut control_out_arr[..n_cout],
                events: &node.block_events,
            };

            if let Err(err) = node.dsp.process(&mut ctx) {
                return match err {
                    DspError::NumericalInstability { sample_offset } => {
                        Err(RuntimeError::NumericalInstability {
                            node_id: node.id.clone(),
                            sample_index: sample_cursor + sample_offset as u64,
                        })
                    }
                    other => Err(RuntimeError::Dsp {
                        node_id: node.id.clone(),
                        source: other,
                    }),
                };
            }

            // 4g. Numerical Instability Guard across all audio and control outputs.
            for out_buf in &node.audio_outs {
                if let Err(offset) = check_audio_finite(out_buf.as_slice(block_frames)) {
                    return Err(RuntimeError::NumericalInstability {
                        node_id: node.id.clone(),
                        sample_index: sample_cursor + offset as u64,
                    });
                }
            }
            for ctrl_out in &node.control_outs {
                for (offset, &v) in ctrl_out[..block_frames].iter().enumerate() {
                    if !v.is_finite() {
                        return Err(RuntimeError::NumericalInstability {
                            node_id: node.id.clone(),
                            sample_index: sample_cursor + offset as u64,
                        });
                    }
                }
            }
        }

        // 5. Populate aligned declared outputs (applying output-level PDC delays where needed).
        for out in &mut self.outputs {
            let src_slice =
                self.nodes[out.src_node].audio_outs[out.src_port].as_slice(block_frames);
            if let Some(delay) = &mut out.pdc_delay {
                delay.process(src_slice, &mut out.buf, block_frames);
            } else {
                copy_audio_slice(src_slice, &mut out.buf, block_frames);
            }
        }

        self.last_block_frames = block_frames;
        self.sample_cursor += block_frames as u64;
        Ok(())
    }
}

#[inline]
fn check_audio_finite(slice: AudioSlice<'_>) -> Result<(), usize> {
    match slice {
        AudioSlice::Mono(l) => validate_block_finite(l),
        AudioSlice::Stereo(l, r) => match (validate_block_finite(l), validate_block_finite(r)) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(li), Ok(())) => Err(li),
            (Ok(()), Err(ri)) => Err(ri),
            (Err(li), Err(ri)) => Err(li.min(ri)),
        },
    }
}

#[inline]
fn copy_audio_slice(src: AudioSlice<'_>, dst: &mut AudioBuf, frames: usize) {
    match (src, dst.as_slice_mut(frames)) {
        (AudioSlice::Mono(sl), AudioSliceMut::Mono(dl)) => {
            dl.copy_from_slice(sl);
        }
        (AudioSlice::Stereo(sl, sr), AudioSliceMut::Stereo(dl, dr)) => {
            dl.copy_from_slice(sl);
            dr.copy_from_slice(sr);
        }
        _ => unreachable!("output buffer channel layout matches source port"),
    }
}
