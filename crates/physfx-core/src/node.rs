//! Core `DspNode` and `PeriodicSource` traits and execution contexts.

use alloc::string::String;
use thiserror::Error;

use crate::rng::NodeRng;
use crate::signal::{AudioSlice, AudioSliceMut, BlockEvent, NodeDescriptor, SampleRate};

/// Error returned during DSP node preparation or real-time block processing.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum DspError {
    #[error("invalid node configuration: {0}")]
    InvalidConfig(&'static str),
    #[error("unknown parameter: {0}")]
    UnknownParam(&'static str),
    #[error("parameter value out of range: {param} = {value}")]
    ParamOutOfRange { param: &'static str, value: f64 },
    #[error("port count or channel mismatch on node {node}")]
    PortMismatch { node: &'static str },
    #[error("block size {actual} exceeds prepared max_block_size {max}")]
    BlockTooLarge { actual: usize, max: usize },
    #[error("numerical instability (NaN/Inf) at block sample offset {sample_offset}")]
    NumericalInstability { sample_offset: usize },
}

/// Initialization context passed once to [`DspNode::prepare`].
///
/// Heap allocations are permitted during `prepare()`.
#[derive(Clone, Debug)]
pub struct PrepareContext {
    pub sample_rate: SampleRate,
    pub max_block_size: usize,
    pub global_seed: u64,
    pub variation_index: u32,
    pub node_id: String,
}

impl PrepareContext {
    /// Derives this node's isolated deterministic [`NodeRng`].
    pub fn node_rng(&self) -> NodeRng {
        NodeRng::for_node(self.global_seed, &self.node_id, self.variation_index)
    }
}

/// Hot-path execution context passed to [`DspNode::process`].
///
/// Implementations MUST perform **zero heap allocations** while processing this context.
pub struct ProcessContext<'a> {
    pub sample_rate: SampleRate,
    pub block_frames: usize,
    /// Absolute sample index at the start of this block (for deterministic diagnostics).
    pub sample_cursor: u64,
    pub audio_in: &'a [AudioSlice<'a>],
    pub audio_out: &'a mut [AudioSliceMut<'a>],
    pub control_in: &'a [&'a [f64]],
    pub control_out: &'a mut [&'a mut [f64]],
    pub events: &'a [BlockEvent],
}

/// Implemented by periodic continuous sources (`PistonEngine1D`, `RotorBladeBank`, `TurbineSpool`)
/// so `physfx loop` can snap durations to exact phase-coherent cycle multiples.
pub trait PeriodicSource {
    /// Returns the current fundamental cycle period in seconds, if well-defined.
    fn fundamental_period_s(&self) -> Option<f64>;

    /// Convenience helper returning fundamental frequency in Hz.
    fn fundamental_hz(&self) -> Option<f64> {
        self.fundamental_period_s()
            .filter(|&t| t > 0.0 && t.is_finite())
            .map(|t| 1.0 / t)
    }
}

/// Core trait implemented by every DSP node across `physfx-core`, `physfx-physics`, and `physfx-fx`.
pub trait DspNode: Send {
    /// Static metadata describing this node's type, category, and typed ports.
    fn descriptor(&self) -> &'static NodeDescriptor;

    /// Allocates internal state buffers and initializes coefficients/PRNGs for the given render spec.
    fn prepare(&mut self, ctx: &PrepareContext) -> Result<(), DspError>;

    /// Resets dynamic runtime state (filter delays, envelopes, phases, PRNGs) deterministically
    /// without reallocating buffers.
    fn reset(&mut self);

    /// Reports exact algorithmic latency in samples (e.g., oversampling FIR or lookahead limiter)
    /// used by `physfx-graph` for Automatic Node Delay Compensation (PDC).
    fn latency_samples(&self) -> usize {
        0
    }

    /// Processes a single audio/control block with **zero heap allocations**.
    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError>;

    /// Resolves a modulatable parameter name to a compact integer ID during graph compilation
    /// so automation updates avoid string lookup on the hot path.
    fn param_id(&self, _name: &str) -> Option<usize> {
        None
    }

    /// Updates a modulatable parameter by its compiled integer ID (zero allocations).
    fn set_param_by_id(&mut self, _id: usize, _value: f64) -> Result<(), DspError> {
        Err(DspError::UnknownParam("unknown param id"))
    }

    /// Convenience helper updating a modulatable parameter by name.
    fn set_param(&mut self, name: &str, value: f64) -> Result<(), DspError> {
        let id = self
            .param_id(name)
            .ok_or(DspError::UnknownParam("unknown param"))?;
        self.set_param_by_id(id, value)
    }

    /// Optional periodic source interface for cycle-locked seamless looping (`physfx loop`).
    fn as_periodic(&self) -> Option<&dyn PeriodicSource> {
        None
    }
}
