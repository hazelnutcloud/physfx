//! Strict patch validator: schema version, render bounds, macro bounds & overrides,
//! node registry/config/param/expression checks, automation target validation,
//! typed port connection checks, single-writer `ControlRate` enforcement, and Kahn's
//! topological cycle detection.
//!
//! Also provides structured JSON/TOML deserialization diagnostics extracting exact
//! RFC 6901 JSON Pointers and Levenshtein nearest-field typo suggestions when
//! `#[serde(deny_unknown_fields)]` rejects a patch.

use std::collections::{BTreeMap, BTreeSet};

use physfx_core::signal::{
    ChannelCount, NodeDescriptor, PortDirection, PortSpec, PortType, SampleRate,
};
use serde_json::Value;

use crate::GraphError;
use crate::automation::{AutomationTarget, CompiledAutomationLane};
use crate::expr_compiler::{CompiledExpr, compile_expr_with_deps};
use crate::registry::{NodeRegistry, ParamSpecMeta, suggest_nearest};
use crate::schema::{JitterDistribution, ParamValue, Patch};

/// Minimum supported sample rate (Hz).
pub const MIN_SAMPLE_RATE: u32 = 8_000;
/// Maximum supported sample rate (Hz).
pub const MAX_SAMPLE_RATE: u32 = 384_000;
/// Maximum number of ports per direction/kind supported by zero-alloc stack dispatch.
pub const MAX_PORTS_PER_NODE: usize = 64;

/// Escapes a single segment for an RFC 6901 JSON Pointer (`~` -> `~0`, `/` -> `~1`).
pub fn escape_json_pointer(segment: &str) -> String {
    segment.replace('~', "~0").replace('/', "~1")
}

/// Joins path segments into an RFC 6901 JSON Pointer (e.g. `["nodes", "blast", "type"]` -> `"/nodes/blast/type"`).
pub fn join_json_pointer(segments: &[&str]) -> String {
    if segments.is_empty() {
        return "/".to_string();
    }
    let mut out = String::new();
    for seg in segments {
        out.push('/');
        out.push_str(&escape_json_pointer(seg));
    }
    out
}

/// Destination of a validated graph connection.
#[derive(Clone, Debug, PartialEq)]
pub enum ConnectionDestination {
    /// Connected to a declared typed input port on the target node.
    Port {
        node_id: String,
        port_name: String,
        /// Index within the target node's audio-input or control-input list.
        port_index: usize,
        port_type: PortType,
    },
    /// Connected from a `ControlRate` output directly to a modulatable parameter on the target node.
    NodeParam {
        node_id: String,
        param_name: String,
        param_min: f64,
        param_max: f64,
    },
}

/// Validated directed edge in the signal DAG.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedConnection {
    pub src_node: String,
    pub src_port_name: String,
    /// Index within the source node's audio-output or control-output list.
    pub src_port_index: usize,
    pub src_port_type: PortType,
    pub dst: ConnectionDestination,
    pub gain_db: f64,
}

/// Validated named output bus (`outputs` map entry).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedOutput {
    pub name: String,
    pub node_id: String,
    pub port_name: String,
    /// Index within the source node's audio-output list.
    pub port_index: usize,
    pub channels: ChannelCount,
}

/// Compiled macro expression bound to a specific node parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledParamExpr {
    pub node_id: String,
    pub param_name: String,
    pub expr: CompiledExpr,
    pub min: f64,
    pub max: f64,
}

/// Validated variation jitter target.
#[derive(Clone, Debug, PartialEq)]
pub enum JitterTarget {
    Macro {
        name: String,
        slot: u16,
        min: f64,
        max: f64,
    },
    NodeParam {
        node_id: String,
        param: String,
        min: f64,
        max: f64,
    },
    EventTime {
        event_index: usize,
        event_id: String,
    },
}

/// Validated variation jitter rule.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedJitterRule {
    pub raw_target: String,
    pub target: JitterTarget,
    pub distribution: JitterDistribution,
    pub range_pct: Option<f64>,
    pub range_abs: Option<f64>,
}

/// Validated node instance metadata and resolved initial parameters.
#[derive(Clone, Debug)]
pub struct ValidatedNode {
    pub id: String,
    pub node_type: String,
    pub descriptor: &'static NodeDescriptor,
    pub resolved_params: BTreeMap<String, f64>,
    pub param_metas: BTreeMap<String, ParamSpecMeta>,
    pub audio_in_channels: Vec<ChannelCount>,
    pub audio_out_channels: Vec<ChannelCount>,
    pub control_in_count: usize,
    pub control_out_count: usize,
}

/// Validated event reference targeting a node.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedEvent {
    pub id: String,
    pub time_s: f64,
    pub target_node: String,
    pub velocity: f64,
    pub tag: u32,
}

/// Result of full static validation of a [`Patch`] against a [`NodeRegistry`].
#[derive(Clone, Debug)]
pub struct ValidatedPatch {
    pub sample_rate: SampleRate,
    pub channels: ChannelCount,
    pub duration_s: f64,
    pub seed: u64,
    pub macro_slots: BTreeMap<String, u16>,
    pub macro_names: Vec<String>,
    pub macro_bounds: Vec<(f64, f64)>,
    pub macro_values: Vec<f64>,
    pub nodes: BTreeMap<String, ValidatedNode>,
    pub topo_order: Vec<String>,
    pub param_exprs: Vec<CompiledParamExpr>,
    pub events: Vec<ValidatedEvent>,
    pub automation: Vec<CompiledAutomationLane>,
    pub jitter_rules: Vec<ValidatedJitterRule>,
    pub connections: Vec<ResolvedConnection>,
    pub outputs: BTreeMap<String, ResolvedOutput>,
}

/// Strictly validates a parsed [`Patch`] against `registry` and CLI `macro_overrides`.
///
/// - Schema/bounds/config/automation errors return [`GraphError::SchemaValidation`] (Exit Code 3).
/// - Expression compile/eval errors return [`GraphError::Expression`] (Exit Code 3).
/// - Missing ports, direction/type mismatches, multi-writer `ControlRate`, and cycles
///   return [`GraphError::Topology`] (Exit Code 4).
pub fn validate_patch(
    patch: &Patch,
    registry: &NodeRegistry,
    macro_overrides: &BTreeMap<String, f64>,
) -> Result<ValidatedPatch, GraphError> {
    // 1. Schema version
    if patch.schema_version != "2.0" {
        return Err(GraphError::SchemaValidation {
            json_pointer: "/schema_version".to_string(),
            message: format!(
                "unsupported schema_version `{}`; expected `2.0`",
                patch.schema_version
            ),
            suggestion: Some("2.0".to_string()),
        });
    }

    // 2. Render config
    let (sample_rate, channels) = validate_render_config(patch)?;

    // 3. Macros & CLI overrides
    let (macro_slots, macro_names, macro_bounds, macro_values) =
        validate_macros(patch, macro_overrides)?;

    // 4. Nodes, config schemas, params, and expressions
    let (nodes, config_keys_by_node, param_exprs) =
        validate_nodes(patch, registry, &macro_slots, &macro_values)?;

    // 5. Events
    let events = validate_events(patch, &nodes)?;

    // 6. Automation lanes
    let (automation, automated_node_params) = validate_automation(
        patch,
        &macro_slots,
        &macro_bounds,
        &nodes,
        &config_keys_by_node,
    )?;

    // 7. Variation jitter rules
    let jitter_rules = validate_jitter_rules(
        patch,
        &macro_slots,
        &macro_bounds,
        &nodes,
        &config_keys_by_node,
        &events,
    )?;

    // 8. Connections & Kahn's topological sort (cycle detection + single-writer ControlRate)
    let (connections, topo_order) =
        validate_connections_and_sort(patch, &nodes, &config_keys_by_node, &automated_node_params)?;

    // 9. Outputs map
    let outputs = validate_outputs(patch, &nodes)?;

    Ok(ValidatedPatch {
        sample_rate,
        channels,
        duration_s: patch.render.duration_s,
        seed: patch.render.seed,
        macro_slots,
        macro_names,
        macro_bounds,
        macro_values,
        nodes,
        topo_order,
        param_exprs,
        events,
        automation,
        jitter_rules,
        connections,
        outputs,
    })
}

fn validate_render_config(patch: &Patch) -> Result<(SampleRate, ChannelCount), GraphError> {
    let r = &patch.render;
    if r.sample_rate < MIN_SAMPLE_RATE || r.sample_rate > MAX_SAMPLE_RATE {
        return Err(GraphError::SchemaValidation {
            json_pointer: "/render/sample_rate".to_string(),
            message: format!(
                "sample_rate {} out of supported bounds ({MIN_SAMPLE_RATE}..={MAX_SAMPLE_RATE})",
                r.sample_rate
            ),
            suggestion: Some("48000".to_string()),
        });
    }

    let channels = match r.channels {
        1 => ChannelCount::Mono,
        2 => ChannelCount::Stereo,
        other => {
            return Err(GraphError::SchemaValidation {
                json_pointer: "/render/channels".to_string(),
                message: format!("channels must be 1 (mono) or 2 (stereo), got {other}"),
                suggestion: Some("2".to_string()),
            });
        }
    };

    if !r.duration_s.is_finite() || r.duration_s <= 0.0 {
        return Err(GraphError::SchemaValidation {
            json_pointer: "/render/duration_s".to_string(),
            message: format!("duration_s must be finite and > 0.0, got {}", r.duration_s),
            suggestion: None,
        });
    }

    if let Some(pp) = &r.post_process {
        if let Some(db) = pp.auto_trim_tail_db
            && !db.is_finite()
        {
            return Err(GraphError::SchemaValidation {
                json_pointer: "/render/post_process/auto_trim_tail_db".to_string(),
                message: format!("auto_trim_tail_db must be finite, got {db}"),
                suggestion: None,
            });
        }
        if let Some(ms) = pp.tail_fade_out_ms
            && (!ms.is_finite() || ms < 0.0)
        {
            return Err(GraphError::SchemaValidation {
                json_pointer: "/render/post_process/tail_fade_out_ms".to_string(),
                message: format!("tail_fade_out_ms must be finite and >= 0.0, got {ms}"),
                suggestion: None,
            });
        }
        if let Some(norm) = &pp.normalize {
            if let Some(v) = norm.target_lufs
                && !v.is_finite()
            {
                return Err(GraphError::SchemaValidation {
                    json_pointer: "/render/post_process/normalize/target_lufs".to_string(),
                    message: format!("target_lufs must be finite, got {v}"),
                    suggestion: None,
                });
            }
            if let Some(v) = norm.target_dbfs
                && !v.is_finite()
            {
                return Err(GraphError::SchemaValidation {
                    json_pointer: "/render/post_process/normalize/target_dbfs".to_string(),
                    message: format!("target_dbfs must be finite, got {v}"),
                    suggestion: None,
                });
            }
            if let Some(v) = norm.true_peak_ceiling_dbtp
                && !v.is_finite()
            {
                return Err(GraphError::SchemaValidation {
                    json_pointer: "/render/post_process/normalize/true_peak_ceiling_dbtp"
                        .to_string(),
                    message: format!("true_peak_ceiling_dbtp must be finite, got {v}"),
                    suggestion: None,
                });
            }
        }
    }

    Ok((SampleRate(r.sample_rate), channels))
}

#[allow(clippy::type_complexity)]
fn validate_macros(
    patch: &Patch,
    macro_overrides: &BTreeMap<String, f64>,
) -> Result<
    (
        BTreeMap<String, u16>,
        Vec<String>,
        Vec<(f64, f64)>,
        Vec<f64>,
    ),
    GraphError,
> {
    if patch.macros.len() > u16::MAX as usize {
        return Err(GraphError::SchemaValidation {
            json_pointer: "/macros".to_string(),
            message: format!("too many macros (max {})", u16::MAX),
            suggestion: None,
        });
    }

    let mut macro_slots = BTreeMap::new();
    let mut macro_names = Vec::with_capacity(patch.macros.len());
    let mut macro_bounds = Vec::with_capacity(patch.macros.len());
    let mut macro_values = Vec::with_capacity(patch.macros.len());

    for (idx, (name, spec)) in patch.macros.iter().enumerate() {
        let esc_name = escape_json_pointer(name);
        if !spec.min.is_finite() {
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/macros/{esc_name}/min"),
                message: format!("macro `{name}` min must be finite, got {}", spec.min),
                suggestion: None,
            });
        }
        if !spec.max.is_finite() {
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/macros/{esc_name}/max"),
                message: format!("macro `{name}` max must be finite, got {}", spec.max),
                suggestion: None,
            });
        }
        if !spec.default.is_finite() {
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/macros/{esc_name}/default"),
                message: format!(
                    "macro `{name}` default must be finite, got {}",
                    spec.default
                ),
                suggestion: None,
            });
        }
        if spec.min > spec.max {
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/macros/{esc_name}/min"),
                message: format!(
                    "macro `{name}` min ({}) exceeds max ({})",
                    spec.min, spec.max
                ),
                suggestion: None,
            });
        }
        if spec.default < spec.min || spec.default > spec.max {
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/macros/{esc_name}/default"),
                message: format!(
                    "macro `{name}` default ({}) is outside bounds [{}..={}]",
                    spec.default, spec.min, spec.max
                ),
                suggestion: None,
            });
        }

        macro_slots.insert(name.clone(), idx as u16);
        macro_names.push(name.clone());
        macro_bounds.push((spec.min, spec.max));
        macro_values.push(spec.default);
    }

    for (override_name, &override_val) in macro_overrides {
        let esc_name = escape_json_pointer(override_name);
        let Some(&slot) = macro_slots.get(override_name) else {
            let suggestion =
                suggest_nearest(override_name, patch.macros.keys().map(String::as_str));
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/macros/{esc_name}"),
                message: format!("unknown macro override `{override_name}`"),
                suggestion,
            });
        };

        let (min, max) = macro_bounds[slot as usize];
        if !override_val.is_finite() || override_val < min || override_val > max {
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/macros/{esc_name}"),
                message: format!(
                    "macro override `{override_name}` = {override_val} is outside valid bounds [{min}..={max}]"
                ),
                suggestion: None,
            });
        }
        macro_values[slot as usize] = override_val;
    }

    Ok((macro_slots, macro_names, macro_bounds, macro_values))
}

#[allow(clippy::type_complexity)]
fn validate_nodes(
    patch: &Patch,
    registry: &NodeRegistry,
    macro_slots: &BTreeMap<String, u16>,
    macro_values: &[f64],
) -> Result<
    (
        BTreeMap<String, ValidatedNode>,
        BTreeMap<String, BTreeSet<String>>,
        Vec<CompiledParamExpr>,
    ),
    GraphError,
> {
    let mut validated_nodes = BTreeMap::new();
    let mut config_keys_by_node: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut param_exprs = Vec::new();

    for (node_id, inst) in &patch.nodes {
        let esc_id = escape_json_pointer(node_id);
        let Some(factory) = registry.get(&inst.node_type) else {
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/nodes/{esc_id}/type"),
                message: format!("unknown node type `{}`", inst.node_type),
                suggestion: registry.suggest_node_type(&inst.node_type),
            });
        };

        let info = factory.schema_info();
        let desc = info.descriptor;

        // Collect declared param metadata.
        let mut param_metas = BTreeMap::new();
        let mut resolved_params = BTreeMap::new();
        for meta in info.params {
            param_metas.insert(meta.name.to_string(), *meta);
            resolved_params.insert(meta.name.to_string(), meta.default);
        }

        // Validate config keys against `config_schema` properties/required if present.
        let mut known_config_keys = BTreeSet::new();
        if let Some(schema_obj) = info.config_schema.as_object() {
            let explicit_additional = schema_obj
                .get("additionalProperties")
                .and_then(Value::as_bool);
            let allow_additional = explicit_additional.unwrap_or(false);
            let has_props = schema_obj
                .get("properties")
                .and_then(Value::as_object)
                .is_some();
            if let Some(props) = schema_obj.get("properties").and_then(Value::as_object) {
                for key in props.keys() {
                    known_config_keys.insert(key.clone());
                }
            }
            if (has_props || explicit_additional == Some(false)) && !allow_additional {
                for key in inst.config.keys() {
                    if !known_config_keys.contains(key) {
                        let esc_key = escape_json_pointer(key);
                        if param_metas.contains_key(key) {
                            return Err(GraphError::SchemaValidation {
                                json_pointer: format!("/nodes/{esc_id}/config/{esc_key}"),
                                message: format!(
                                    "`{key}` is a modulatable `params` field on `{}`, not an init-time `config` field",
                                    inst.node_type
                                ),
                                suggestion: None,
                            });
                        }
                        let suggestion =
                            suggest_nearest(key, known_config_keys.iter().map(String::as_str));
                        return Err(GraphError::SchemaValidation {
                            json_pointer: format!("/nodes/{esc_id}/config/{esc_key}"),
                            message: format!(
                                "unknown config field `{key}` on node `{node_id}` (`{}`)",
                                inst.node_type
                            ),
                            suggestion,
                        });
                    }
                }
            }
            if let Some(required) = schema_obj.get("required").and_then(Value::as_array) {
                for req in required {
                    if let Some(req_key) = req.as_str()
                        && !inst.config.contains_key(req_key)
                    {
                        return Err(GraphError::SchemaValidation {
                            json_pointer: format!("/nodes/{esc_id}/config"),
                            message: format!(
                                "missing required config field `{req_key}` on node `{node_id}` (`{}`)",
                                inst.node_type
                            ),
                            suggestion: None,
                        });
                    }
                }
            }
        }

        // Allow concrete factory to perform strict typed config validation.
        factory.validate_config(node_id, &inst.config)?;

        // Validate params and compile expressions.
        for (param_name, param_val) in &inst.params {
            let esc_param = escape_json_pointer(param_name);
            let ptr = format!("/nodes/{esc_id}/params/{esc_param}");
            let Some(&meta) = param_metas.get(param_name) else {
                if known_config_keys.contains(param_name) {
                    return Err(GraphError::SchemaValidation {
                        json_pointer: ptr,
                        message: format!(
                            "`{param_name}` is an init-time `config` field on `{}`, not a modulatable `params` field",
                            inst.node_type
                        ),
                        suggestion: None,
                    });
                }
                let suggestion =
                    suggest_nearest(param_name, param_metas.keys().map(String::as_str));
                return Err(GraphError::SchemaValidation {
                    json_pointer: ptr,
                    message: format!(
                        "unknown param `{param_name}` on node `{node_id}` (`{}`)",
                        inst.node_type
                    ),
                    suggestion,
                });
            };

            let evaluated = match param_val {
                ParamValue::Number(v) => {
                    if !v.is_finite() || *v < meta.min || *v > meta.max {
                        return Err(GraphError::SchemaValidation {
                            json_pointer: ptr,
                            message: format!(
                                "param `{param_name}` = {v} on node `{node_id}` is outside bounds [{}..={}]",
                                meta.min, meta.max
                            ),
                            suggestion: None,
                        });
                    }
                    *v
                }
                ParamValue::Expr(expr_str) => {
                    let compiled = compile_expr_with_deps(expr_str, macro_slots, &ptr)?;
                    let val = compiled.program.eval(macro_values).map_err(|e| {
                        GraphError::Expression {
                            json_pointer: ptr.clone(),
                            message: format!("failed evaluating expression `{expr_str}`: {e}"),
                        }
                    })?;
                    if !val.is_finite() || val < meta.min || val > meta.max {
                        return Err(GraphError::SchemaValidation {
                            json_pointer: ptr,
                            message: format!(
                                "expression `{expr_str}` for param `{param_name}` on node `{node_id}` evaluated to {val}, outside bounds [{}..={}]",
                                meta.min, meta.max
                            ),
                            suggestion: None,
                        });
                    }
                    param_exprs.push(CompiledParamExpr {
                        node_id: node_id.clone(),
                        param_name: param_name.clone(),
                        expr: compiled,
                        min: meta.min,
                        max: meta.max,
                    });
                    val
                }
            };

            resolved_params.insert(param_name.clone(), evaluated);
        }

        // Allow concrete factory to enforce cross-parameter invariants (e.g., min_out <= max_out).
        factory.validate_params(node_id, &inst.config, &resolved_params)?;

        // Summarize port layout for zero-alloc execution.
        let mut audio_in_channels = Vec::new();
        let mut audio_out_channels = Vec::new();
        let mut control_in_count = 0usize;
        let mut control_out_count = 0usize;
        for port in desc.ports {
            match (port.direction, port.port_type) {
                (PortDirection::Input, PortType::AudioMono) => {
                    audio_in_channels.push(ChannelCount::Mono);
                }
                (PortDirection::Input, PortType::AudioStereo) => {
                    audio_in_channels.push(ChannelCount::Stereo);
                }
                (PortDirection::Output, PortType::AudioMono) => {
                    audio_out_channels.push(ChannelCount::Mono);
                }
                (PortDirection::Output, PortType::AudioStereo) => {
                    audio_out_channels.push(ChannelCount::Stereo);
                }
                (PortDirection::Input, PortType::ControlRate) => {
                    control_in_count += 1;
                }
                (PortDirection::Output, PortType::ControlRate) => {
                    control_out_count += 1;
                }
                (_, PortType::EventTrigger) => {}
            }
        }
        if audio_in_channels.len() > MAX_PORTS_PER_NODE
            || audio_out_channels.len() > MAX_PORTS_PER_NODE
            || control_in_count > MAX_PORTS_PER_NODE
            || control_out_count > MAX_PORTS_PER_NODE
        {
            return Err(GraphError::Topology(format!(
                "node `{node_id}` exceeds maximum supported ports per direction ({MAX_PORTS_PER_NODE})"
            )));
        }

        config_keys_by_node.insert(node_id.clone(), known_config_keys);
        validated_nodes.insert(
            node_id.clone(),
            ValidatedNode {
                id: node_id.clone(),
                node_type: inst.node_type.clone(),
                descriptor: desc,
                resolved_params,
                param_metas,
                audio_in_channels,
                audio_out_channels,
                control_in_count,
                control_out_count,
            },
        );
    }

    Ok((validated_nodes, config_keys_by_node, param_exprs))
}

fn validate_events(
    patch: &Patch,
    nodes: &BTreeMap<String, ValidatedNode>,
) -> Result<Vec<ValidatedEvent>, GraphError> {
    let mut events = Vec::with_capacity(patch.events.len());
    for (i, ev) in patch.events.iter().enumerate() {
        if !ev.time_s.is_finite() || ev.time_s < 0.0 {
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/events/{i}/time_s"),
                message: format!(
                    "event `{}` time_s must be finite and >= 0.0, got {}",
                    ev.id, ev.time_s
                ),
                suggestion: None,
            });
        }
        if !ev.velocity.is_finite() {
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/events/{i}/velocity"),
                message: format!(
                    "event `{}` velocity must be finite, got {}",
                    ev.id, ev.velocity
                ),
                suggestion: None,
            });
        }

        let target_node = if nodes.contains_key(&ev.target) {
            ev.target.clone()
        } else if let Some((node_id, port_name)) = ev.target.split_once('.') {
            let Some(node) = nodes.get(node_id) else {
                return Err(GraphError::SchemaValidation {
                    json_pointer: format!("/events/{i}/target"),
                    message: format!("event `{}` targets unknown node `{node_id}`", ev.id),
                    suggestion: suggest_nearest(node_id, nodes.keys().map(String::as_str)),
                });
            };
            let has_event_port = node.descriptor.ports.iter().any(|p| {
                p.name == port_name
                    && p.direction == PortDirection::Input
                    && p.port_type == PortType::EventTrigger
            });
            if !has_event_port {
                return Err(GraphError::SchemaValidation {
                    json_pointer: format!("/events/{i}/target"),
                    message: format!(
                        "event `{}` targets `{}` which is not an EventTrigger input port on node `{node_id}`",
                        ev.id, ev.target
                    ),
                    suggestion: None,
                });
            }
            node_id.to_string()
        } else {
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/events/{i}/target"),
                message: format!("event `{}` targets unknown node `{}`", ev.id, ev.target),
                suggestion: suggest_nearest(&ev.target, nodes.keys().map(String::as_str)),
            });
        };

        events.push(ValidatedEvent {
            id: ev.id.clone(),
            time_s: ev.time_s,
            target_node,
            velocity: ev.velocity,
            tag: ev.tag,
        });
    }
    Ok(events)
}

#[allow(clippy::type_complexity)]
fn validate_automation(
    patch: &Patch,
    macro_slots: &BTreeMap<String, u16>,
    macro_bounds: &[(f64, f64)],
    nodes: &BTreeMap<String, ValidatedNode>,
    config_keys_by_node: &BTreeMap<String, BTreeSet<String>>,
) -> Result<(Vec<CompiledAutomationLane>, BTreeSet<(String, String)>), GraphError> {
    let mut compiled_lanes = Vec::with_capacity(patch.automation.len());
    let mut seen_targets = BTreeSet::new();
    let mut automated_node_params = BTreeSet::new();

    for (i, lane) in patch.automation.iter().enumerate() {
        let compiled = CompiledAutomationLane::compile(lane, i)?;
        let target_ptr = format!("/automation/{i}/target");

        if !seen_targets.insert(compiled.target().clone()) {
            return Err(GraphError::SchemaValidation {
                json_pointer: target_ptr,
                message: format!(
                    "duplicate automation lane targeting `{}` (use a single lane or `ControlMix`)",
                    lane.target
                ),
                suggestion: None,
            });
        }

        let (min, max) = match compiled.target() {
            AutomationTarget::Macro(macro_name) => {
                let Some(&slot) = macro_slots.get(macro_name) else {
                    let suggestion =
                        suggest_nearest(macro_name, macro_slots.keys().map(String::as_str))
                            .map(|s| format!("macros.{s}"));
                    return Err(GraphError::SchemaValidation {
                        json_pointer: target_ptr,
                        message: format!("automation targets unknown macro `{macro_name}`"),
                        suggestion,
                    });
                };
                macro_bounds[slot as usize]
            }
            AutomationTarget::NodeParam { node_id, param } => {
                let Some(node) = nodes.get(node_id) else {
                    let suggestion = suggest_nearest(node_id, nodes.keys().map(String::as_str))
                        .map(|s| format!("nodes.{s}.params.{param}"));
                    return Err(GraphError::SchemaValidation {
                        json_pointer: target_ptr,
                        message: format!("automation targets unknown node `{node_id}`"),
                        suggestion,
                    });
                };
                let Some(&meta) = node.param_metas.get(param) else {
                    if config_keys_by_node
                        .get(node_id)
                        .is_some_and(|keys| keys.contains(param))
                    {
                        return Err(GraphError::SchemaValidation {
                            json_pointer: target_ptr,
                            message: format!(
                                "cannot automate init-time `config` field `{param}` on node `{node_id}`; only modulatable `params` may be automated"
                            ),
                            suggestion: None,
                        });
                    }
                    let suggestion =
                        suggest_nearest(param, node.param_metas.keys().map(String::as_str))
                            .map(|s| format!("nodes.{node_id}.params.{s}"));
                    return Err(GraphError::SchemaValidation {
                        json_pointer: target_ptr,
                        message: format!(
                            "automation targets unknown param `{param}` on node `{node_id}`"
                        ),
                        suggestion,
                    });
                };
                automated_node_params.insert((node_id.clone(), param.clone()));
                (meta.min, meta.max)
            }
        };

        for (j, pt) in lane.points.iter().enumerate() {
            if pt.value < min || pt.value > max {
                return Err(GraphError::SchemaValidation {
                    json_pointer: format!("/automation/{i}/points/{j}/value"),
                    message: format!(
                        "automation value {} for `{}` is outside valid bounds [{min}..={max}]",
                        pt.value, lane.target
                    ),
                    suggestion: None,
                });
            }
        }

        compiled_lanes.push(compiled);
    }

    Ok((compiled_lanes, automated_node_params))
}

fn validate_jitter_rules(
    patch: &Patch,
    macro_slots: &BTreeMap<String, u16>,
    macro_bounds: &[(f64, f64)],
    nodes: &BTreeMap<String, ValidatedNode>,
    config_keys_by_node: &BTreeMap<String, BTreeSet<String>>,
    events: &[ValidatedEvent],
) -> Result<Vec<ValidatedJitterRule>, GraphError> {
    let Some(variations) = &patch.variations else {
        return Ok(Vec::new());
    };

    let mut rules = Vec::with_capacity(variations.jitter.len());
    for (i, rule) in variations.jitter.iter().enumerate() {
        let ptr = format!("/variations/jitter/{i}/target");
        if rule.range_pct.is_none() && rule.range_abs.is_none() {
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/variations/jitter/{i}"),
                message: "jitter rule must specify `range_pct` and/or `range_abs`".to_string(),
                suggestion: None,
            });
        }
        if let Some(pct) = rule.range_pct
            && (!pct.is_finite() || pct < 0.0)
        {
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/variations/jitter/{i}/range_pct"),
                message: format!("range_pct must be finite and >= 0.0, got {pct}"),
                suggestion: None,
            });
        }
        if let Some(abs) = rule.range_abs
            && (!abs.is_finite() || abs < 0.0)
        {
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/variations/jitter/{i}/range_abs"),
                message: format!("range_abs must be finite and >= 0.0, got {abs}"),
                suggestion: None,
            });
        }

        let target = if let Some(macro_name) = rule.target.strip_prefix("macros.") {
            let Some(&slot) = macro_slots.get(macro_name) else {
                return Err(GraphError::SchemaValidation {
                    json_pointer: ptr,
                    message: format!("jitter targets unknown macro `{macro_name}`"),
                    suggestion: suggest_nearest(macro_name, macro_slots.keys().map(String::as_str))
                        .map(|s| format!("macros.{s}")),
                });
            };
            let (min, max) = macro_bounds[slot as usize];
            JitterTarget::Macro {
                name: macro_name.to_string(),
                slot,
                min,
                max,
            }
        } else if let Some(rest) = rule.target.strip_prefix("nodes.") {
            let parts: Vec<&str> = rest.split('.').collect();
            if parts.len() >= 2 && parts[1] == "config" {
                return Err(GraphError::SchemaValidation {
                    json_pointer: ptr,
                    message: format!(
                        "cannot jitter init-time `config` field `{}`; only macros, node `params`, or event `time_s` may be jittered",
                        rule.target
                    ),
                    suggestion: None,
                });
            }
            if parts.len() != 3 || parts[1] != "params" {
                return Err(GraphError::SchemaValidation {
                    json_pointer: ptr,
                    message: format!(
                        "invalid jitter target `{}`; expected `nodes.<id>.params.<param>`, `macros.<name>`, or `events.<id>.time_s`",
                        rule.target
                    ),
                    suggestion: None,
                });
            }
            let (node_id, param) = (parts[0], parts[2]);
            let Some(node) = nodes.get(node_id) else {
                return Err(GraphError::SchemaValidation {
                    json_pointer: ptr,
                    message: format!("jitter targets unknown node `{node_id}`"),
                    suggestion: suggest_nearest(node_id, nodes.keys().map(String::as_str)),
                });
            };
            let Some(&meta) = node.param_metas.get(param) else {
                if config_keys_by_node
                    .get(node_id)
                    .is_some_and(|keys| keys.contains(param))
                {
                    return Err(GraphError::SchemaValidation {
                        json_pointer: ptr,
                        message: format!(
                            "cannot jitter init-time `config` field `{param}` on node `{node_id}`"
                        ),
                        suggestion: None,
                    });
                }
                return Err(GraphError::SchemaValidation {
                    json_pointer: ptr,
                    message: format!("jitter targets unknown param `{param}` on node `{node_id}`"),
                    suggestion: suggest_nearest(param, node.param_metas.keys().map(String::as_str)),
                });
            };
            JitterTarget::NodeParam {
                node_id: node_id.to_string(),
                param: param.to_string(),
                min: meta.min,
                max: meta.max,
            }
        } else if let Some(rest) = rule.target.strip_prefix("events.") {
            let Some((event_id, field)) = rest.split_once('.') else {
                return Err(GraphError::SchemaValidation {
                    json_pointer: ptr,
                    message: format!(
                        "invalid event jitter target `{}`; expected `events.<event_id>.time_s`",
                        rule.target
                    ),
                    suggestion: None,
                });
            };
            if field != "time_s" {
                return Err(GraphError::SchemaValidation {
                    json_pointer: ptr,
                    message: format!(
                        "unsupported event jitter field `{field}`; only `events.<event_id>.time_s` is supported"
                    ),
                    suggestion: Some(format!("events.{event_id}.time_s")),
                });
            }
            let Some(event_index) = events.iter().position(|e| e.id == event_id) else {
                return Err(GraphError::SchemaValidation {
                    json_pointer: ptr,
                    message: format!("jitter targets unknown event `{event_id}`"),
                    suggestion: suggest_nearest(event_id, events.iter().map(|e| e.id.as_str())),
                });
            };
            JitterTarget::EventTime {
                event_index,
                event_id: event_id.to_string(),
            }
        } else {
            return Err(GraphError::SchemaValidation {
                json_pointer: ptr,
                message: format!(
                    "invalid jitter target `{}`; expected `macros.<name>`, `nodes.<id>.params.<param>`, or `events.<id>.time_s`",
                    rule.target
                ),
                suggestion: None,
            });
        };

        rules.push(ValidatedJitterRule {
            raw_target: rule.target.clone(),
            target,
            distribution: rule.distribution,
            range_pct: rule.range_pct,
            range_abs: rule.range_abs,
        });
    }

    Ok(rules)
}

fn find_port_with_index(
    ports: &[PortSpec],
    name: &str,
    direction: PortDirection,
) -> Option<(usize, PortSpec)> {
    let mut audio_idx = 0usize;
    let mut control_idx = 0usize;
    let mut event_idx = 0usize;

    for &p in ports {
        if p.direction != direction {
            continue;
        }
        let idx = match p.port_type {
            PortType::AudioMono | PortType::AudioStereo => {
                let i = audio_idx;
                audio_idx += 1;
                i
            }
            PortType::ControlRate => {
                let i = control_idx;
                control_idx += 1;
                i
            }
            PortType::EventTrigger => {
                let i = event_idx;
                event_idx += 1;
                i
            }
        };
        if p.name == name {
            return Some((idx, p));
        }
    }
    None
}

fn port_types_compatible(src: PortType, dst: PortType) -> bool {
    matches!(
        (src, dst),
        (PortType::AudioMono, PortType::AudioMono)
            | (PortType::AudioStereo, PortType::AudioStereo)
            | (PortType::AudioMono, PortType::AudioStereo)
            | (PortType::AudioStereo, PortType::AudioMono)
            | (PortType::ControlRate, PortType::ControlRate)
            | (PortType::EventTrigger, PortType::EventTrigger)
    )
}

fn validate_connections_and_sort(
    patch: &Patch,
    nodes: &BTreeMap<String, ValidatedNode>,
    config_keys_by_node: &BTreeMap<String, BTreeSet<String>>,
    automated_node_params: &BTreeSet<(String, String)>,
) -> Result<(Vec<ResolvedConnection>, Vec<String>), GraphError> {
    let mut resolved = Vec::with_capacity(patch.connections.len());
    let mut control_port_writers: BTreeMap<(String, String), String> = BTreeMap::new();
    let mut control_param_writers: BTreeMap<(String, String), String> = BTreeMap::new();

    // Pre-seed control_param_writers with direct node-param automation lanes so
    // combining an automation lane AND a ControlRate connection on the same param
    // is caught as a multi-writer ControlRate conflict (use ControlMix instead).
    for (node_id, param) in automated_node_params {
        control_param_writers.insert(
            (node_id.clone(), param.clone()),
            format!("automation(nodes.{node_id}.params.{param})"),
        );
    }

    // Adjacency graph for Kahn's topological sort (deduplicated edges via BTreeSet).
    let mut outgoing: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut in_degree: BTreeMap<String, usize> = BTreeMap::new();
    for node_id in nodes.keys() {
        outgoing.insert(node_id.clone(), BTreeSet::new());
        in_degree.insert(node_id.clone(), 0);
    }

    for (i, conn) in patch.connections.iter().enumerate() {
        if !conn.gain_db.is_finite() {
            return Err(GraphError::SchemaValidation {
                json_pointer: format!("/connections/{i}/gain_db"),
                message: format!("connection gain_db must be finite, got {}", conn.gain_db),
                suggestion: None,
            });
        }

        // Parse source `<node>.<port>`.
        let Some((src_node_id, src_port_name)) = conn.from.split_once('.') else {
            return Err(GraphError::Topology(format!(
                "connection[{i}] `from` endpoint `{}` must have format `<node>.<port>`",
                conn.from
            )));
        };
        if src_port_name.contains('.') || src_node_id.is_empty() || src_port_name.is_empty() {
            return Err(GraphError::Topology(format!(
                "connection[{i}] invalid `from` endpoint `{}`; expected `<node>.<port>`",
                conn.from
            )));
        }
        let Some(src_node) = nodes.get(src_node_id) else {
            let hint = suggest_nearest(src_node_id, nodes.keys().map(String::as_str))
                .map(|s| format!(" (did you mean `{s}`?)"))
                .unwrap_or_default();
            return Err(GraphError::Topology(format!(
                "connection[{i}] references unknown source node `{src_node_id}`{hint}"
            )));
        };
        let (src_port_index, src_port_spec) = match find_port_with_index(
            src_node.descriptor.ports,
            src_port_name,
            PortDirection::Output,
        ) {
            Some(found) => found,
            None => {
                if find_port_with_index(
                    src_node.descriptor.ports,
                    src_port_name,
                    PortDirection::Input,
                )
                .is_some()
                {
                    return Err(GraphError::Topology(format!(
                        "connection[{i}] source `{}` is an Input port, expected an Output port",
                        conn.from
                    )));
                }
                let hint = suggest_nearest(
                    src_port_name,
                    src_node
                        .descriptor
                        .ports
                        .iter()
                        .filter(|p| p.direction == PortDirection::Output)
                        .map(|p| p.name),
                )
                .map(|s| format!(" (did you mean `{src_node_id}.{s}`?)"))
                .unwrap_or_default();
                return Err(GraphError::Topology(format!(
                    "connection[{i}] references unknown output port `{src_port_name}` on node `{src_node_id}`{hint}"
                )));
            }
        };

        // Parse destination `<node>.<port>`, `<node>.params.<param>`, or `<node>.<param>`.
        let Some((dst_node_id, dst_rest)) = conn.to.split_once('.') else {
            return Err(GraphError::Topology(format!(
                "connection[{i}] `to` endpoint `{}` must have format `<node>.<port>` or `<node>.params.<param>`",
                conn.to
            )));
        };
        if dst_node_id.is_empty() || dst_rest.is_empty() {
            return Err(GraphError::Topology(format!(
                "connection[{i}] invalid `to` endpoint `{}`",
                conn.to
            )));
        }
        let Some(dst_node) = nodes.get(dst_node_id) else {
            let hint = suggest_nearest(dst_node_id, nodes.keys().map(String::as_str))
                .map(|s| format!(" (did you mean `{s}`?)"))
                .unwrap_or_default();
            return Err(GraphError::Topology(format!(
                "connection[{i}] references unknown destination node `{dst_node_id}`{hint}"
            )));
        };

        let dst = if let Some(cfg_field) = dst_rest.strip_prefix("config.") {
            return Err(GraphError::Topology(format!(
                "connection[{i}] cannot route signal to init-time config field `{dst_node_id}.config.{cfg_field}`"
            )));
        } else if let Some(param_name) = dst_rest.strip_prefix("params.") {
            resolve_param_connection(
                i,
                &conn.from,
                src_port_spec.port_type,
                dst_node_id,
                dst_node,
                param_name,
                config_keys_by_node,
                &mut control_param_writers,
            )?
        } else if dst_rest.contains('.') {
            return Err(GraphError::Topology(format!(
                "connection[{i}] invalid `to` endpoint `{}`; expected `<node>.<port>` or `<node>.params.<param>`",
                conn.to
            )));
        } else if let Some((dst_port_index, dst_port_spec)) =
            find_port_with_index(dst_node.descriptor.ports, dst_rest, PortDirection::Input)
        {
            if !port_types_compatible(src_port_spec.port_type, dst_port_spec.port_type) {
                return Err(GraphError::Topology(format!(
                    "connection[{i}] incompatible port types: `{}` ({:?}) -> `{}` ({:?})",
                    conn.from, src_port_spec.port_type, conn.to, dst_port_spec.port_type
                )));
            }
            if dst_port_spec.port_type == PortType::ControlRate {
                let key = (dst_node_id.to_string(), dst_rest.to_string());
                if let Some(existing) = control_port_writers.insert(key, conn.from.clone()) {
                    return Err(GraphError::Topology(format!(
                        "multi-writer ControlRate input `{}` driven by both `{existing}` and `{}`; combine modulators explicitly with `ControlMix`",
                        conn.to, conn.from
                    )));
                }
            }
            ConnectionDestination::Port {
                node_id: dst_node_id.to_string(),
                port_name: dst_rest.to_string(),
                port_index: dst_port_index,
                port_type: dst_port_spec.port_type,
            }
        } else if find_port_with_index(dst_node.descriptor.ports, dst_rest, PortDirection::Output)
            .is_some()
        {
            return Err(GraphError::Topology(format!(
                "connection[{i}] destination `{}` is an Output port, expected an Input port",
                conn.to
            )));
        } else if dst_node.param_metas.contains_key(dst_rest) {
            resolve_param_connection(
                i,
                &conn.from,
                src_port_spec.port_type,
                dst_node_id,
                dst_node,
                dst_rest,
                config_keys_by_node,
                &mut control_param_writers,
            )?
        } else if config_keys_by_node
            .get(dst_node_id)
            .is_some_and(|keys| keys.contains(dst_rest))
        {
            return Err(GraphError::Topology(format!(
                "connection[{i}] cannot route signal to init-time config field `{dst_rest}` on node `{dst_node_id}`"
            )));
        } else {
            let candidates = dst_node
                .descriptor
                .ports
                .iter()
                .filter(|p| p.direction == PortDirection::Input)
                .map(|p| p.name)
                .chain(dst_node.param_metas.keys().map(String::as_str));
            let hint = suggest_nearest(dst_rest, candidates)
                .map(|s| format!(" (did you mean `{dst_node_id}.{s}`?)"))
                .unwrap_or_default();
            return Err(GraphError::Topology(format!(
                "connection[{i}] references unknown input port or param `{dst_rest}` on node `{dst_node_id}`{hint}"
            )));
        };

        // Self-loop check
        if src_node_id == dst_node_id {
            return Err(GraphError::Topology(format!(
                "cycle detected: self-loop on node `{src_node_id}` (`{}` -> `{}`)",
                conn.from, conn.to
            )));
        }

        // Record edge for Kahn's sort
        if outgoing
            .get_mut(src_node_id)
            .expect("src_node exists")
            .insert(dst_node_id.to_string())
        {
            *in_degree.get_mut(dst_node_id).expect("dst_node exists") += 1;
        }

        resolved.push(ResolvedConnection {
            src_node: src_node_id.to_string(),
            src_port_name: src_port_name.to_string(),
            src_port_index,
            src_port_type: src_port_spec.port_type,
            dst,
            gain_db: conn.gain_db,
        });
    }

    // Deterministic Kahn's topological sort using a BTreeSet ready queue.
    let mut ready: BTreeSet<String> = in_degree
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(k, _)| k.clone())
        .collect();
    let mut topo_order = Vec::with_capacity(nodes.len());

    while let Some(u) = ready.pop_first() {
        topo_order.push(u.clone());
        if let Some(neighbors) = outgoing.get(&u) {
            for v in neighbors {
                let deg = in_degree.get_mut(v).expect("neighbor exists");
                *deg -= 1;
                if *deg == 0 {
                    ready.insert(v.clone());
                }
            }
        }
    }

    if topo_order.len() != nodes.len() {
        let cycle_nodes: Vec<&str> = in_degree
            .iter()
            .filter_map(|(k, &deg)| (deg > 0).then_some(k.as_str()))
            .collect();
        return Err(GraphError::Topology(format!(
            "cycle detected in signal graph involving nodes: [{}]",
            cycle_nodes.join(", ")
        )));
    }

    Ok((resolved, topo_order))
}

#[allow(clippy::too_many_arguments)]
fn resolve_param_connection(
    conn_idx: usize,
    from: &str,
    src_type: PortType,
    dst_node_id: &str,
    dst_node: &ValidatedNode,
    param_name: &str,
    config_keys_by_node: &BTreeMap<String, BTreeSet<String>>,
    control_param_writers: &mut BTreeMap<(String, String), String>,
) -> Result<ConnectionDestination, GraphError> {
    if config_keys_by_node
        .get(dst_node_id)
        .is_some_and(|keys| keys.contains(param_name))
    {
        return Err(GraphError::Topology(format!(
            "connection[{conn_idx}] cannot modulate init-time config field `{param_name}` on node `{dst_node_id}`"
        )));
    }
    let Some(&meta) = dst_node.param_metas.get(param_name) else {
        let hint = suggest_nearest(param_name, dst_node.param_metas.keys().map(String::as_str))
            .map(|s| format!(" (did you mean `{dst_node_id}.params.{s}`?)"))
            .unwrap_or_default();
        return Err(GraphError::Topology(format!(
            "connection[{conn_idx}] references unknown modulatable param `{param_name}` on node `{dst_node_id}`{hint}"
        )));
    };
    if src_type != PortType::ControlRate {
        return Err(GraphError::Topology(format!(
            "connection[{conn_idx}] incompatible port type: `{from}` ({src_type:?}) cannot modulate param `{dst_node_id}.params.{param_name}` (requires ControlRate)"
        )));
    }
    let key = (dst_node_id.to_string(), param_name.to_string());
    if let Some(existing) = control_param_writers.insert(key, from.to_string()) {
        return Err(GraphError::Topology(format!(
            "multi-writer ControlRate modulation on `{dst_node_id}.params.{param_name}` driven by both `{existing}` and `{from}`; combine modulators explicitly with `ControlMix`"
        )));
    }
    Ok(ConnectionDestination::NodeParam {
        node_id: dst_node_id.to_string(),
        param_name: param_name.to_string(),
        param_min: meta.min,
        param_max: meta.max,
    })
}

fn validate_outputs(
    patch: &Patch,
    nodes: &BTreeMap<String, ValidatedNode>,
) -> Result<BTreeMap<String, ResolvedOutput>, GraphError> {
    if !patch.outputs.contains_key("main") {
        return Err(GraphError::SchemaValidation {
            json_pointer: "/outputs".to_string(),
            message: "outputs map must include a `main` output bus".to_string(),
            suggestion: Some("main".to_string()),
        });
    }

    let mut outputs = BTreeMap::new();
    for (out_name, endpoint) in &patch.outputs {
        let Some((node_id, port_name)) = endpoint.split_once('.') else {
            return Err(GraphError::Topology(format!(
                "output `{out_name}` endpoint `{endpoint}` must have format `<node>.<port>`"
            )));
        };
        if port_name.contains('.') || node_id.is_empty() || port_name.is_empty() {
            return Err(GraphError::Topology(format!(
                "output `{out_name}` has invalid endpoint `{endpoint}`; expected `<node>.<port>`"
            )));
        }
        let Some(node) = nodes.get(node_id) else {
            let hint = suggest_nearest(node_id, nodes.keys().map(String::as_str))
                .map(|s| format!(" (did you mean `{s}`?)"))
                .unwrap_or_default();
            return Err(GraphError::Topology(format!(
                "output `{out_name}` references unknown node `{node_id}`{hint}"
            )));
        };

        let (port_index, port_spec) = match find_port_with_index(
            node.descriptor.ports,
            port_name,
            PortDirection::Output,
        ) {
            Some(found) => found,
            None => {
                if find_port_with_index(node.descriptor.ports, port_name, PortDirection::Input)
                    .is_some()
                {
                    return Err(GraphError::Topology(format!(
                        "output `{out_name}` endpoint `{endpoint}` is an Input port, expected an Output port"
                    )));
                }
                let hint = suggest_nearest(
                    port_name,
                    node.descriptor
                        .ports
                        .iter()
                        .filter(|p| p.direction == PortDirection::Output)
                        .map(|p| p.name),
                )
                .map(|s| format!(" (did you mean `{node_id}.{s}`?)"))
                .unwrap_or_default();
                return Err(GraphError::Topology(format!(
                    "output `{out_name}` references unknown output port `{port_name}` on node `{node_id}`{hint}"
                )));
            }
        };

        let channels = match port_spec.port_type {
            PortType::AudioMono => ChannelCount::Mono,
            PortType::AudioStereo => ChannelCount::Stereo,
            other => {
                return Err(GraphError::Topology(format!(
                    "output `{out_name}` endpoint `{endpoint}` has non-audio port type `{other:?}`"
                )));
            }
        };

        outputs.insert(
            out_name.clone(),
            ResolvedOutput {
                name: out_name.clone(),
                node_id: node_id.to_string(),
                port_name: port_name.to_string(),
                port_index,
                channels,
            },
        );
    }

    Ok(outputs)
}

// ============================================================================
// Structured JSON / TOML deserialization diagnostics (exact JSON Pointer +
// nearest-field Levenshtein suggestions for `#[serde(deny_unknown_fields)]`)
// ============================================================================

const PATCH_FIELDS: &[&str] = &[
    "schema_version",
    "meta",
    "render",
    "macros",
    "variations",
    "events",
    "automation",
    "nodes",
    "connections",
    "outputs",
];
const PATCH_REQUIRED: &[&str] = &[
    "schema_version",
    "meta",
    "render",
    "nodes",
    "connections",
    "outputs",
];
const META_FIELDS: &[&str] = &["name", "category", "description"];
const META_REQUIRED: &[&str] = &["name", "category"];
const RENDER_FIELDS: &[&str] = &[
    "sample_rate",
    "channels",
    "bit_depth",
    "duration_s",
    "seed",
    "post_process",
];
const RENDER_REQUIRED: &[&str] = &["sample_rate", "channels", "duration_s"];
const BIT_DEPTH_VARIANTS: &[&str] = &["pcm16", "pcm24", "f32"];
const POST_PROCESS_FIELDS: &[&str] = &[
    "trim_leading_silence",
    "auto_trim_tail_db",
    "tail_fade_out_ms",
    "normalize",
];
const NORMALIZE_FIELDS: &[&str] = &[
    "mode",
    "target_lufs",
    "target_dbfs",
    "true_peak_ceiling_dbtp",
];
const NORMALIZE_MODE_VARIANTS: &[&str] = &[
    "peak_dbtp",
    "momentary_max_lufs",
    "max_rms50ms_dbfs",
    "integrated_lufs",
];
const MACRO_SPEC_FIELDS: &[&str] = &["default", "min", "max", "unit", "description"];
const MACRO_SPEC_REQUIRED: &[&str] = &["default", "min", "max"];
const VARIATION_FIELDS: &[&str] = &["jitter"];
const JITTER_FIELDS: &[&str] = &["target", "distribution", "range_pct", "range_abs"];
const JITTER_DIST_VARIANTS: &[&str] = &["uniform", "normal_clamped", "log_normal"];
const EVENT_FIELDS: &[&str] = &["id", "time_s", "target", "velocity", "tag"];
const EVENT_REQUIRED: &[&str] = &["id", "time_s", "target", "velocity"];
const AUTOMATION_LANE_FIELDS: &[&str] = &["target", "points"];
const AUTOMATION_POINT_FIELDS: &[&str] = &["time_s", "value", "curve"];
const AUTOMATION_CURVE_VARIANTS: &[&str] = &["step", "linear", "exp", "smoothstep", "cubic"];
const NODE_INSTANCE_FIELDS: &[&str] = &["type", "config", "params"];
const CONNECTION_FIELDS: &[&str] = &["from", "to", "gain_db"];
const CONNECTION_REQUIRED: &[&str] = &["from", "to"];

/// Inspects a parsed JSON [`Value`] tree to extract the exact JSON Pointer and
/// nearest-field typo suggestion when `serde` rejects a patch document.
pub(crate) fn diagnose_patch_value(root: &Value) -> Option<GraphError> {
    let Some(obj) = root.as_object() else {
        return Some(GraphError::SchemaValidation {
            json_pointer: "/".to_string(),
            message: "root patch document must be a JSON object".to_string(),
            suggestion: None,
        });
    };

    if let Some(err) = check_object_fields(obj, &[], PATCH_FIELDS, PATCH_REQUIRED) {
        return Some(err);
    }

    if let Some(sv) = obj.get("schema_version")
        && !sv.is_string()
    {
        return Some(type_err(&["schema_version"], "string"));
    }

    if let Some(meta) = obj.get("meta") {
        let Some(m) = meta.as_object() else {
            return Some(type_err(&["meta"], "object"));
        };
        if let Some(err) = check_object_fields(m, &["meta"], META_FIELDS, META_REQUIRED) {
            return Some(err);
        }
        for k in ["name", "category", "description"] {
            if let Some(v) = m.get(k)
                && !v.is_string()
            {
                return Some(type_err(&["meta", k], "string"));
            }
        }
    }

    if let Some(render) = obj.get("render")
        && let Some(err) = diagnose_render(render)
    {
        return Some(err);
    }

    if let Some(macros) = obj.get("macros") {
        let Some(map) = macros.as_object() else {
            return Some(type_err(&["macros"], "object"));
        };
        for (name, spec) in map {
            let Some(so) = spec.as_object() else {
                return Some(type_err(&["macros", name], "object"));
            };
            if let Some(err) = check_object_fields(
                so,
                &["macros", name],
                MACRO_SPEC_FIELDS,
                MACRO_SPEC_REQUIRED,
            ) {
                return Some(err);
            }
            for num_k in ["default", "min", "max"] {
                if let Some(v) = so.get(num_k)
                    && !v.is_number()
                {
                    return Some(type_err(&["macros", name, num_k], "number"));
                }
            }
        }
    }

    if let Some(vars) = obj.get("variations")
        && !vars.is_null()
    {
        let Some(vo) = vars.as_object() else {
            return Some(type_err(&["variations"], "object or null"));
        };
        if let Some(err) = check_object_fields(vo, &["variations"], VARIATION_FIELDS, &[]) {
            return Some(err);
        }
        if let Some(jit) = vo.get("jitter") {
            let Some(arr) = jit.as_array() else {
                return Some(type_err(&["variations", "jitter"], "array"));
            };
            for (i, item) in arr.iter().enumerate() {
                let idx = i.to_string();
                let Some(io) = item.as_object() else {
                    return Some(type_err(&["variations", "jitter", &idx], "object"));
                };
                if let Some(err) = check_object_fields(
                    io,
                    &["variations", "jitter", &idx],
                    JITTER_FIELDS,
                    &["target"],
                ) {
                    return Some(err);
                }
                if let Some(dist) = io.get("distribution")
                    && let Some(err) = check_enum_variant(
                        dist,
                        &["variations", "jitter", &idx, "distribution"],
                        "distribution",
                        JITTER_DIST_VARIANTS,
                    )
                {
                    return Some(err);
                }
            }
        }
    }

    if let Some(events) = obj.get("events") {
        let Some(arr) = events.as_array() else {
            return Some(type_err(&["events"], "array"));
        };
        for (i, ev) in arr.iter().enumerate() {
            let idx = i.to_string();
            let Some(eo) = ev.as_object() else {
                return Some(type_err(&["events", &idx], "object"));
            };
            if let Some(err) =
                check_object_fields(eo, &["events", &idx], EVENT_FIELDS, EVENT_REQUIRED)
            {
                return Some(err);
            }
        }
    }

    if let Some(auto) = obj.get("automation") {
        let Some(arr) = auto.as_array() else {
            return Some(type_err(&["automation"], "array"));
        };
        for (i, lane) in arr.iter().enumerate() {
            let idx = i.to_string();
            let Some(lo) = lane.as_object() else {
                return Some(type_err(&["automation", &idx], "object"));
            };
            if let Some(err) = check_object_fields(
                lo,
                &["automation", &idx],
                AUTOMATION_LANE_FIELDS,
                AUTOMATION_LANE_FIELDS,
            ) {
                return Some(err);
            }
            if let Some(pts) = lo.get("points") {
                let Some(parr) = pts.as_array() else {
                    return Some(type_err(&["automation", &idx, "points"], "array"));
                };
                for (j, pt) in parr.iter().enumerate() {
                    let jdx = j.to_string();
                    let Some(po) = pt.as_object() else {
                        return Some(type_err(&["automation", &idx, "points", &jdx], "object"));
                    };
                    if let Some(err) = check_object_fields(
                        po,
                        &["automation", &idx, "points", &jdx],
                        AUTOMATION_POINT_FIELDS,
                        &["time_s", "value"],
                    ) {
                        return Some(err);
                    }
                    if let Some(curve) = po.get("curve")
                        && let Some(err) = check_enum_variant(
                            curve,
                            &["automation", &idx, "points", &jdx, "curve"],
                            "curve",
                            AUTOMATION_CURVE_VARIANTS,
                        )
                    {
                        return Some(err);
                    }
                }
            }
        }
    }

    if let Some(nodes) = obj.get("nodes") {
        let Some(map) = nodes.as_object() else {
            return Some(type_err(&["nodes"], "object"));
        };
        for (id, inst) in map {
            let Some(no) = inst.as_object() else {
                return Some(type_err(&["nodes", id], "object"));
            };
            if let Some(err) =
                check_object_fields(no, &["nodes", id], NODE_INSTANCE_FIELDS, &["type"])
            {
                return Some(err);
            }
            if let Some(cfg) = no.get("config")
                && !cfg.is_object()
            {
                return Some(type_err(&["nodes", id, "config"], "object"));
            }
            if let Some(params) = no.get("params") {
                let Some(pmap) = params.as_object() else {
                    return Some(type_err(&["nodes", id, "params"], "object"));
                };
                for (pk, pv) in pmap {
                    if !pv.is_number() && !pv.is_string() {
                        return Some(type_err(
                            &["nodes", id, "params", pk],
                            "number or expression string",
                        ));
                    }
                }
            }
        }
    }

    if let Some(conns) = obj.get("connections") {
        let Some(arr) = conns.as_array() else {
            return Some(type_err(&["connections"], "array"));
        };
        for (i, c) in arr.iter().enumerate() {
            let idx = i.to_string();
            let Some(co) = c.as_object() else {
                return Some(type_err(&["connections", &idx], "object"));
            };
            if let Some(err) = check_object_fields(
                co,
                &["connections", &idx],
                CONNECTION_FIELDS,
                CONNECTION_REQUIRED,
            ) {
                return Some(err);
            }
        }
    }

    if let Some(outputs) = obj.get("outputs") {
        let Some(omap) = outputs.as_object() else {
            return Some(type_err(&["outputs"], "object"));
        };
        for (k, v) in omap {
            if !v.is_string() {
                return Some(type_err(&["outputs", k], "string"));
            }
        }
    }

    None
}

fn diagnose_render(render: &Value) -> Option<GraphError> {
    let Some(ro) = render.as_object() else {
        return Some(type_err(&["render"], "object"));
    };
    if let Some(err) = check_object_fields(ro, &["render"], RENDER_FIELDS, RENDER_REQUIRED) {
        return Some(err);
    }
    if let Some(sr) = ro.get("sample_rate")
        && sr.as_u64().is_none()
    {
        return Some(type_err(&["render", "sample_rate"], "unsigned integer"));
    }
    if let Some(ch) = ro.get("channels")
        && ch.as_u64().is_none()
    {
        return Some(type_err(&["render", "channels"], "unsigned integer"));
    }
    if let Some(dur) = ro.get("duration_s")
        && !dur.is_number()
    {
        return Some(type_err(&["render", "duration_s"], "number"));
    }
    if let Some(bd) = ro.get("bit_depth")
        && let Some(err) = check_enum_variant(
            bd,
            &["render", "bit_depth"],
            "bit_depth",
            BIT_DEPTH_VARIANTS,
        )
    {
        return Some(err);
    }
    if let Some(pp) = ro.get("post_process")
        && !pp.is_null()
    {
        let Some(ppo) = pp.as_object() else {
            return Some(type_err(&["render", "post_process"], "object or null"));
        };
        if let Some(err) =
            check_object_fields(ppo, &["render", "post_process"], POST_PROCESS_FIELDS, &[])
        {
            return Some(err);
        }
        if let Some(norm) = ppo.get("normalize")
            && !norm.is_null()
        {
            let Some(no) = norm.as_object() else {
                return Some(type_err(
                    &["render", "post_process", "normalize"],
                    "object or null",
                ));
            };
            if let Some(err) = check_object_fields(
                no,
                &["render", "post_process", "normalize"],
                NORMALIZE_FIELDS,
                &["mode"],
            ) {
                return Some(err);
            }
            if let Some(mode) = no.get("mode")
                && let Some(err) = check_enum_variant(
                    mode,
                    &["render", "post_process", "normalize", "mode"],
                    "mode",
                    NORMALIZE_MODE_VARIANTS,
                )
            {
                return Some(err);
            }
        }
    }
    None
}

fn check_object_fields(
    obj: &serde_json::Map<String, Value>,
    path: &[&str],
    allowed: &[&str],
    required: &[&str],
) -> Option<GraphError> {
    // Check unknown fields in deterministic sorted key order.
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort_unstable();
    for key in keys {
        if !allowed.contains(&key) {
            let mut full_path = Vec::with_capacity(path.len() + 1);
            full_path.extend_from_slice(path);
            full_path.push(key);
            let suggestion = suggest_nearest(key, allowed.iter().copied());
            return Some(GraphError::SchemaValidation {
                json_pointer: join_json_pointer(&full_path),
                message: format!(
                    "unknown field `{key}`, expected one of: {}",
                    allowed
                        .iter()
                        .map(|f| format!("`{f}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                suggestion,
            });
        }
    }

    for &req in required {
        if !obj.contains_key(req) {
            return Some(GraphError::SchemaValidation {
                json_pointer: join_json_pointer(path),
                message: format!("missing required field `{req}`"),
                suggestion: None,
            });
        }
    }

    None
}

fn check_enum_variant(
    value: &Value,
    path: &[&str],
    label: &str,
    variants: &[&str],
) -> Option<GraphError> {
    let Some(s) = value.as_str() else {
        return Some(type_err(path, "string"));
    };
    if !variants.contains(&s) {
        let suggestion = suggest_nearest(s, variants.iter().copied());
        return Some(GraphError::SchemaValidation {
            json_pointer: join_json_pointer(path),
            message: format!(
                "unknown {label} `{s}`, expected one of: {}",
                variants
                    .iter()
                    .map(|v| format!("`{v}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            suggestion,
        });
    }
    None
}

fn type_err(path: &[&str], expected: &str) -> GraphError {
    GraphError::SchemaValidation {
        json_pointer: join_json_pointer(path),
        message: format!("invalid type: expected {expected}"),
        suggestion: None,
    }
}

/// Fallback extractor when serde reports an unknown field without a parseable Value tree.
pub(crate) fn fallback_serde_error(message: String) -> GraphError {
    let suggestion = extract_unknown_field_suggestion(&message);
    GraphError::SchemaValidation {
        json_pointer: "/".to_string(),
        message,
        suggestion,
    }
}

fn extract_unknown_field_suggestion(msg: &str) -> Option<String> {
    let after = msg.strip_prefix("unknown field `")?;
    let end = after.find('`')?;
    let unknown = &after[..end];
    let rest = &after[end + 1..];

    let mut candidates = Vec::new();
    let mut cursor = rest;
    while let Some(open) = cursor.find('`') {
        let inner = &cursor[open + 1..];
        let Some(close) = inner.find('`') else {
            break;
        };
        candidates.push(&inner[..close]);
        cursor = &inner[close + 1..];
    }

    suggest_nearest(unknown, candidates)
}
