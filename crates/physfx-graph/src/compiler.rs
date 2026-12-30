//! DAG compiler, variation jitter resolver, and Automatic Node Delay Compensation (PDC)
//! latency planner.

use std::collections::BTreeMap;

use physfx_core::dsp::DelayLine64;
use physfx_core::math::{clamp, db_to_lin, exp, fabs, ln, round};
use physfx_core::node::{DspNode, PrepareContext};
use physfx_core::rng::NodeRng;
use physfx_core::signal::{
    AudioBuf, ChannelCount, DEFAULT_BLOCK_SIZE, EventPayload, MAX_BLOCK_SIZE, PortType,
};

use crate::GraphError;
use crate::automation::{AutomationTarget, CompiledAutomationLane};
use crate::registry::NodeRegistry;
use crate::runtime::{
    CompiledAudioEdge, CompiledControlDestination, CompiledControlEdge, CompiledGraph,
    CompiledMacroAutomation, CompiledNode, CompiledOutput, CompiledParamAutomation,
    CompiledParamBinding, PdcDelay, ScheduledEvent,
};
use crate::schema::{JitterDistribution, Patch};
use crate::validate::{
    ConnectionDestination, JitterTarget, ValidatedPatch, escape_json_pointer, validate_patch,
};

/// Options controlling graph compilation.
#[derive(Clone, Debug)]
pub struct CompileOptions {
    /// CLI `--set` macro overrides validated against macro `[min, max]` bounds.
    pub macro_overrides: BTreeMap<String, f64>,
    /// Variation index used for deterministic per-node PRNG derivation and jitter streams.
    pub variation_index: u32,
    /// Whether `variations.jitter` rules should be applied during compilation.
    /// Defaults to `variation_index > 0` in [`CompiledGraph::compile`].
    pub apply_jitter: bool,
    /// Maximum outer processing block size in frames (`1..=MAX_BLOCK_SIZE`).
    pub max_block_size: usize,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            macro_overrides: BTreeMap::new(),
            variation_index: 0,
            apply_jitter: false,
            max_block_size: DEFAULT_BLOCK_SIZE,
        }
    }
}

/// Compiles a declarative [`Patch`] against a [`NodeRegistry`] into a ready-to-tick
/// zero-allocation [`CompiledGraph`] with full PDC latency alignment.
pub fn compile_graph(
    patch: &Patch,
    registry: &NodeRegistry,
    options: &CompileOptions,
) -> Result<CompiledGraph, GraphError> {
    if options.max_block_size == 0 || options.max_block_size > MAX_BLOCK_SIZE {
        return Err(GraphError::SchemaValidation {
            json_pointer: "/render".to_string(),
            message: format!(
                "max_block_size {} must be in 1..={MAX_BLOCK_SIZE}",
                options.max_block_size
            ),
            suggestion: None,
        });
    }

    let validated = validate_patch(patch, registry, &options.macro_overrides)?;
    compile_validated_graph(patch, &validated, registry, options)
}

/// Compiles an already-validated [`ValidatedPatch`] into a [`CompiledGraph`].
pub fn compile_validated_graph(
    patch: &Patch,
    validated: &ValidatedPatch,
    registry: &NodeRegistry,
    options: &CompileOptions,
) -> Result<CompiledGraph, GraphError> {
    if options.max_block_size == 0 || options.max_block_size > MAX_BLOCK_SIZE {
        return Err(GraphError::SchemaValidation {
            json_pointer: "/render".to_string(),
            message: format!(
                "max_block_size {} must be in 1..={MAX_BLOCK_SIZE}",
                options.max_block_size
            ),
            suggestion: None,
        });
    }

    // 1. Copy mutable resolved state (macros, node params, event times) and apply optional jitter
    //    in deterministic Section 3.5 evaluation order.
    let mut macro_values = validated.macro_values.clone();
    let mut resolved_node_params: BTreeMap<String, BTreeMap<String, f64>> = validated
        .nodes
        .iter()
        .map(|(id, n)| (id.clone(), n.resolved_params.clone()))
        .collect();
    let mut event_times: Vec<f64> = validated.events.iter().map(|e| e.time_s).collect();

    if options.apply_jitter && !validated.jitter_rules.is_empty() {
        // 1a. Macro jitter first (so macro-bound expressions can re-evaluate deterministically).
        let mut macro_jittered = false;
        for rule in &validated.jitter_rules {
            if let JitterTarget::Macro { slot, min, max, .. } = &rule.target {
                let mut rng =
                    NodeRng::for_jitter(validated.seed, &rule.raw_target, options.variation_index);
                let base = macro_values[*slot as usize];
                let jittered = apply_jitter_sample(
                    base,
                    rule.distribution,
                    rule.range_pct,
                    rule.range_abs,
                    &mut rng,
                );
                macro_values[*slot as usize] = clamp(jittered, *min, *max);
                macro_jittered = true;
            }
        }
        if macro_jittered {
            for expr in &validated.param_exprs {
                let val =
                    expr.expr
                        .program
                        .eval(&macro_values)
                        .map_err(|e| GraphError::Expression {
                            json_pointer: format!(
                                "/nodes/{}/params/{}",
                                escape_json_pointer(&expr.node_id),
                                escape_json_pointer(&expr.param_name)
                            ),
                            message: format!("failed evaluating jittered macro expression: {e}"),
                        })?;
                if let Some(params) = resolved_node_params.get_mut(&expr.node_id) {
                    params.insert(expr.param_name.clone(), clamp(val, expr.min, expr.max));
                }
            }
        }

        // 1b. Direct node param and event timing jitter.
        for rule in &validated.jitter_rules {
            match &rule.target {
                JitterTarget::Macro { .. } => {}
                JitterTarget::NodeParam {
                    node_id,
                    param,
                    min,
                    max,
                } => {
                    let mut rng = NodeRng::for_jitter(
                        validated.seed,
                        &rule.raw_target,
                        options.variation_index,
                    );
                    if let Some(params) = resolved_node_params.get_mut(node_id)
                        && let Some(val) = params.get_mut(param)
                    {
                        let jittered = apply_jitter_sample(
                            *val,
                            rule.distribution,
                            rule.range_pct,
                            rule.range_abs,
                            &mut rng,
                        );
                        *val = clamp(jittered, *min, *max);
                    }
                }
                JitterTarget::EventTime { event_index, .. } => {
                    let mut rng = NodeRng::for_jitter(
                        validated.seed,
                        &rule.raw_target,
                        options.variation_index,
                    );
                    let base = event_times[*event_index];
                    let jittered = apply_jitter_sample(
                        base,
                        rule.distribution,
                        rule.range_pct,
                        rule.range_abs,
                        &mut rng,
                    );
                    event_times[*event_index] = if jittered < 0.0 { 0.0 } else { jittered };
                }
            }
        }
    }

    // 2. Map topological order to compact node indices 0..N.
    let node_count = validated.topo_order.len();
    let mut node_index_by_id: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, id) in validated.topo_order.iter().enumerate() {
        node_index_by_id.insert(id.clone(), idx);
    }

    // 3. Instantiate and prepare every DSP node in topological order, querying exact
    //    post-prepare `latency_samples()`.
    let mut dsp_nodes: Vec<Box<dyn DspNode>> = Vec::with_capacity(node_count);
    let mut intrinsic_latencies: Vec<usize> = Vec::with_capacity(node_count);

    for node_id in &validated.topo_order {
        let inst = patch.nodes.get(node_id).expect("validated node exists");
        let factory = registry
            .get(&inst.node_type)
            .expect("validated factory exists");
        let params = resolved_node_params
            .get(node_id)
            .expect("validated params exist");
        let mut dsp = factory.instantiate(&inst.config, params)?;

        let prepare_ctx = PrepareContext {
            sample_rate: validated.sample_rate,
            max_block_size: options.max_block_size,
            global_seed: validated.seed,
            variation_index: options.variation_index,
            node_id: node_id.clone(),
        };
        dsp.prepare(&prepare_ctx)
            .map_err(|e| GraphError::SchemaValidation {
                json_pointer: format!("/nodes/{}", escape_json_pointer(node_id)),
                message: format!("node `{node_id}` prepare() failed: {e}"),
                suggestion: None,
            })?;

        intrinsic_latencies.push(dsp.latency_samples());
        dsp_nodes.push(dsp);
    }

    // 4. Automatic PDC Latency Alignment across all internal summing junctions and outputs.
    //
    //    For each node v in topological order:
    //      T_in(v)  = max { T_out(u) | audio edge u -> v }   (0 if no incoming audio edges)
    //      T_out(v) = T_in(v) + L(v)
    //    Every incoming audio edge e = (u -> v) gets compensation delay d(e) = T_in(v) - T_out(u).
    //    Every incoming control edge e = (u -> v) with T_in(v) > T_out(u) also gets delay
    //    d(e) = T_in(v) - T_out(u) so envelopes/modulators stay aligned with delayed audio.
    let mut pdc_in_latency = vec![0usize; node_count];
    let mut pdc_out_latency = vec![0usize; node_count];

    // Group incoming connections per destination node index.
    let mut incoming_conns: Vec<Vec<usize>> = vec![Vec::new(); node_count];
    for (conn_idx, conn) in validated.connections.iter().enumerate() {
        let dst_id = match &conn.dst {
            ConnectionDestination::Port { node_id, .. }
            | ConnectionDestination::NodeParam { node_id, .. } => node_id,
        };
        let dst_idx = *node_index_by_id.get(dst_id).expect("dst node exists");
        incoming_conns[dst_idx].push(conn_idx);
    }

    for v in 0..node_count {
        let mut max_in = 0usize;
        for &conn_idx in &incoming_conns[v] {
            let conn = &validated.connections[conn_idx];
            if matches!(
                conn.src_port_type,
                PortType::AudioMono | PortType::AudioStereo | PortType::ControlRate
            ) {
                let u = *node_index_by_id
                    .get(&conn.src_node)
                    .expect("src node exists");
                if pdc_out_latency[u] > max_in {
                    max_in = pdc_out_latency[u];
                }
            }
        }
        pdc_in_latency[v] = max_in;
        pdc_out_latency[v] = max_in.saturating_add(intrinsic_latencies[v]);
    }

    // Compute total output PDC latency across all declared outputs so multi-stem buses
    // arrive sample-aligned.
    let mut total_pdc_latency = 0usize;
    for out in validated.outputs.values() {
        let u = *node_index_by_id
            .get(&out.node_id)
            .expect("output node exists");
        if pdc_out_latency[u] > total_pdc_latency {
            total_pdc_latency = pdc_out_latency[u];
        }
    }

    // 5. Build per-node compiled execution structures, edge PDC delays, and scheduled events.
    let mut compiled_nodes = Vec::with_capacity(node_count);
    let mut initial_dynamic_params: Vec<(usize, usize, f64)> = Vec::new();
    let mut dsp_iter = dsp_nodes.into_iter();

    for v in 0..node_count {
        let node_id = &validated.topo_order[v];
        let vnode = validated.nodes.get(node_id).expect("validated node exists");
        let dsp = dsp_iter.next().expect("dsp node count matches");

        let audio_ins: Vec<AudioBuf> = vnode
            .audio_in_channels
            .iter()
            .map(|&ch| AudioBuf::new(ch, options.max_block_size))
            .collect();
        let audio_outs: Vec<AudioBuf> = vnode
            .audio_out_channels
            .iter()
            .map(|&ch| AudioBuf::new(ch, options.max_block_size))
            .collect();
        let control_ins: Vec<Vec<f64>> = (0..vnode.control_in_count)
            .map(|_| vec![0.0f64; options.max_block_size])
            .collect();
        let control_outs: Vec<Vec<f64>> = (0..vnode.control_out_count)
            .map(|_| vec![0.0f64; options.max_block_size])
            .collect();

        let mut audio_edges = Vec::new();
        let mut control_edges = Vec::new();

        for &conn_idx in &incoming_conns[v] {
            let conn = &validated.connections[conn_idx];
            let src_idx = *node_index_by_id
                .get(&conn.src_node)
                .expect("src node exists");
            debug_assert!(src_idx < v, "connections must respect topological order");

            match &conn.dst {
                ConnectionDestination::Port {
                    port_index,
                    port_type,
                    ..
                } => match port_type {
                    PortType::AudioMono | PortType::AudioStereo => {
                        let delay_samples =
                            pdc_in_latency[v].saturating_sub(pdc_out_latency[src_idx]);
                        let src_channels = match conn.src_port_type {
                            PortType::AudioMono => ChannelCount::Mono,
                            PortType::AudioStereo => ChannelCount::Stereo,
                            _ => unreachable!("validated audio edge"),
                        };
                        let pdc_delay =
                            (delay_samples > 0).then(|| PdcDelay::new(src_channels, delay_samples));
                        audio_edges.push(CompiledAudioEdge {
                            src_node: src_idx,
                            src_port: conn.src_port_index,
                            dst_port: *port_index,
                            gain_lin: db_to_lin(conn.gain_db) as f32,
                            pdc_delay,
                        });
                    }
                    PortType::ControlRate => {
                        let delay_samples =
                            pdc_in_latency[v].saturating_sub(pdc_out_latency[src_idx]);
                        let pdc_delay = (delay_samples > 0)
                            .then(|| (DelayLine64::new(delay_samples), delay_samples));
                        control_edges.push(CompiledControlEdge {
                            src_node: src_idx,
                            src_port: conn.src_port_index,
                            gain_lin: db_to_lin(conn.gain_db),
                            pdc_delay,
                            dst: CompiledControlDestination::Port(*port_index),
                        });
                    }
                    PortType::EventTrigger => {}
                },
                ConnectionDestination::NodeParam {
                    param_name,
                    param_min,
                    param_max,
                    ..
                } => {
                    let param_id = resolve_runtime_param_id(dsp.as_ref(), node_id, param_name)?;
                    if let Some(&init_val) = resolved_node_params
                        .get(node_id)
                        .and_then(|m| m.get(param_name))
                    {
                        initial_dynamic_params.push((v, param_id, init_val));
                    }
                    let delay_samples = pdc_in_latency[v].saturating_sub(pdc_out_latency[src_idx]);
                    let pdc_delay = (delay_samples > 0)
                        .then(|| (DelayLine64::new(delay_samples), delay_samples));
                    control_edges.push(CompiledControlEdge {
                        src_node: src_idx,
                        src_port: conn.src_port_index,
                        gain_lin: db_to_lin(conn.gain_db),
                        pdc_delay,
                        dst: CompiledControlDestination::Param {
                            param_id,
                            min: *param_min,
                            max: *param_max,
                        },
                    });
                }
            }
        }

        // Gather & sort sample-accurate events targeting this node (shifted by upstream PDC).
        let mut scheduled_events = Vec::new();
        let sr_f64 = validated.sample_rate.as_f64();
        let pdc_shift = pdc_in_latency[v] as u64;
        for (ev_i, ev) in validated.events.iter().enumerate() {
            if ev.target_node == *node_id {
                let sample_index =
                    (round(event_times[ev_i] * sr_f64).max(0.0) as u64).saturating_add(pdc_shift);
                scheduled_events.push(ScheduledEvent {
                    sample_index,
                    payload: EventPayload {
                        velocity: ev.velocity,
                        tag: ev.tag,
                    },
                });
            }
        }
        scheduled_events.sort_by_key(|e| e.sample_index);
        let block_events = Vec::with_capacity(scheduled_events.len());

        compiled_nodes.push(CompiledNode {
            id: node_id.clone(),
            dsp,
            audio_ins,
            audio_outs,
            control_ins,
            control_outs,
            audio_edges,
            control_edges,
            scheduled_events,
            event_cursor: 0,
            block_events,
            pdc_in_latency: pdc_in_latency[v],
            pdc_out_latency: pdc_out_latency[v],
        });
    }

    // 6. Compile dynamic macro-bound expression bindings and automation lanes.
    let mut param_bindings = Vec::with_capacity(validated.param_exprs.len());
    for expr in &validated.param_exprs {
        if expr.expr.used_macros.is_empty() {
            // Constant expression never needs runtime re-evaluation.
            continue;
        }
        let node_idx = *node_index_by_id
            .get(&expr.node_id)
            .expect("expr node exists");
        let param_id = resolve_runtime_param_id(
            compiled_nodes[node_idx].dsp.as_ref(),
            &expr.node_id,
            &expr.param_name,
        )?;
        if let Some(&init_val) = resolved_node_params
            .get(&expr.node_id)
            .and_then(|m| m.get(&expr.param_name))
        {
            initial_dynamic_params.push((node_idx, param_id, init_val));
        }
        param_bindings.push(CompiledParamBinding {
            node_idx,
            param_id,
            program: expr.expr.program.clone(),
            used_macros: expr.expr.used_macros.clone(),
            min: expr.min,
            max: expr.max,
        });
    }

    let mut macro_automations: Vec<CompiledMacroAutomation> = Vec::new();
    let mut param_automations: Vec<CompiledParamAutomation> = Vec::new();
    for lane in &validated.automation {
        compile_automation_binding(
            lane,
            validated,
            &node_index_by_id,
            &compiled_nodes,
            &resolved_node_params,
            &mut macro_automations,
            &mut param_automations,
            &mut initial_dynamic_params,
        )?;
    }

    // 7. Compile output buses with output-level PDC delay alignment.
    let mut outputs = Vec::with_capacity(validated.outputs.len());
    let mut main_output_index = 0usize;
    for (out_idx, (out_name, out)) in validated.outputs.iter().enumerate() {
        if out_name == "main" {
            main_output_index = out_idx;
        }
        let src_node = *node_index_by_id
            .get(&out.node_id)
            .expect("output node exists");
        let delay_samples = total_pdc_latency.saturating_sub(pdc_out_latency[src_node]);
        let pdc_delay = (delay_samples > 0).then(|| PdcDelay::new(out.channels, delay_samples));
        outputs.push(CompiledOutput {
            name: out_name.clone(),
            src_node,
            src_port: out.port_index,
            buf: AudioBuf::new(out.channels, options.max_block_size),
            pdc_delay,
        });
    }

    // Build deterministic resolved macro snapshot for manifests / diagnostics.
    let resolved_macros: BTreeMap<String, f64> = validated
        .macro_names
        .iter()
        .enumerate()
        .map(|(i, name)| (name.clone(), macro_values[i]))
        .collect();

    Ok(CompiledGraph::from_parts(
        validated.sample_rate,
        validated.channels,
        validated.duration_s,
        options.max_block_size,
        total_pdc_latency,
        validated.macro_slots.clone(),
        validated.macro_bounds.clone(),
        macro_values,
        resolved_macros,
        resolved_node_params,
        compiled_nodes,
        param_bindings,
        macro_automations,
        param_automations,
        initial_dynamic_params,
        outputs,
        main_output_index,
    ))
}

#[allow(clippy::too_many_arguments)]
fn compile_automation_binding(
    lane: &CompiledAutomationLane,
    validated: &ValidatedPatch,
    node_index_by_id: &BTreeMap<String, usize>,
    compiled_nodes: &[CompiledNode],
    resolved_node_params: &BTreeMap<String, BTreeMap<String, f64>>,
    macro_automations: &mut Vec<CompiledMacroAutomation>,
    param_automations: &mut Vec<CompiledParamAutomation>,
    initial_dynamic_params: &mut Vec<(usize, usize, f64)>,
) -> Result<(), GraphError> {
    match lane.target() {
        AutomationTarget::Macro(macro_name) => {
            let slot = *validated
                .macro_slots
                .get(macro_name)
                .expect("validated macro slot");
            let (min, max) = validated.macro_bounds[slot as usize];
            macro_automations.push(CompiledMacroAutomation {
                macro_slot: slot,
                lane: lane.clone(),
                min,
                max,
            });
        }
        AutomationTarget::NodeParam { node_id, param } => {
            let node_idx = *node_index_by_id
                .get(node_id)
                .expect("validated automation node");
            let vnode = validated.nodes.get(node_id).expect("validated node");
            let meta = vnode.param_metas.get(param).expect("validated param meta");
            let param_id =
                resolve_runtime_param_id(compiled_nodes[node_idx].dsp.as_ref(), node_id, param)?;
            if let Some(&init_val) = resolved_node_params.get(node_id).and_then(|m| m.get(param)) {
                initial_dynamic_params.push((node_idx, param_id, init_val));
            }
            param_automations.push(CompiledParamAutomation {
                node_idx,
                param_id,
                lane: lane.clone(),
                min: meta.min,
                max: meta.max,
                pdc_in_latency: compiled_nodes[node_idx].pdc_in_latency,
            });
        }
    }
    Ok(())
}

fn resolve_runtime_param_id(
    dsp: &dyn DspNode,
    node_id: &str,
    param_name: &str,
) -> Result<usize, GraphError> {
    dsp.param_id(param_name).ok_or_else(|| {
        GraphError::SchemaValidation {
            json_pointer: format!(
                "/nodes/{}/params/{}",
                escape_json_pointer(node_id),
                escape_json_pointer(param_name)
            ),
            message: format!(
                "node `{node_id}` does not expose a runtime param_id for modulatable param `{param_name}`"
            ),
            suggestion: None,
        }
    })
}

fn apply_jitter_sample(
    base: f64,
    dist: JitterDistribution,
    range_pct: Option<f64>,
    range_abs: Option<f64>,
    rng: &mut NodeRng,
) -> f64 {
    let delta = range_abs.unwrap_or(0.0) + range_pct.unwrap_or(0.0) * fabs(base);
    if delta == 0.0 {
        return base;
    }
    match dist {
        JitterDistribution::Uniform => base + rng.next_bipolar_f64() * delta,
        JitterDistribution::NormalClamped => {
            let z = clamp(rng.next_normal_f64() / 3.0, -1.0, 1.0);
            base + z * delta
        }
        JitterDistribution::LogNormal => {
            if base > 0.0 {
                let frac = range_pct.unwrap_or(delta / base);
                let z = clamp(rng.next_normal_f64() / 3.0, -1.0, 1.0);
                base * exp(z * ln(1.0 + frac))
            } else {
                let z = clamp(rng.next_normal_f64() / 3.0, -1.0, 1.0);
                base + z * delta
            }
        }
    }
}
