//! Built-in Phase 1 DSP node factories wired into [`crate::default_registry`].
//!
//! Registers all 10 Phase 1 nodes:
//! - Physics: `FriedlanderBlast`, `ModalBank`, `ContactExciter`
//! - Mastering: `GameFeelMaster`
//! - Utilities: `utility.Oscillator`, `utility.Noise`, `utility.Filter`,
//!   `utility.Envelope`, `utility.Waveshaper`, `utility.ControlMix`
//!
//! Every factory validates init-time `config` strictly (`deny_unknown_fields`) with
//! RFC 6901 JSON Pointer diagnostics and Levenshtein typo suggestions, validates
//! modulatable `params` against crate `ParamMeta` bounds, and emits rich JSON Schema
//! Draft 2020-12 metadata.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use physfx_core::node::{DspError, DspNode};
use physfx_fx::mastering::{
    GAME_FEEL_MASTER_DESCRIPTOR, GAME_FEEL_MASTER_PARAMS, GameFeelMaster, GameFeelMasterConfig,
    GameFeelMasterParams,
};
use physfx_fx::utility::{
    CONTROL_MIX_DESCRIPTOR, CONTROL_MIX_PARAMS, ControlMix, ControlMixConfig, ControlMixParams,
    ENVELOPE_DESCRIPTOR, ENVELOPE_PARAMS, Envelope, EnvelopeConfig, EnvelopeParams,
    FILTER_DESCRIPTOR, FILTER_PARAMS, Filter, FilterConfig, FilterParams, NOISE_DESCRIPTOR,
    NOISE_PARAMS, Noise, NoiseConfig, NoiseParams, OSCILLATOR_DESCRIPTOR, OSCILLATOR_PARAMS,
    Oscillator, OscillatorConfig, OscillatorParams, WAVESHAPER_DESCRIPTOR, WAVESHAPER_PARAMS,
    Waveshaper, WaveshaperConfig, WaveshaperParams,
};
use physfx_physics::blasts::{
    FRIEDLANDER_BLAST_DESCRIPTOR, FRIEDLANDER_BLAST_PARAMS, FriedlanderBlast,
    FriedlanderBlastConfig, FriedlanderBlastParams,
};
use physfx_physics::solids::{
    CONTACT_EXCITER_DESCRIPTOR, CONTACT_EXCITER_PARAMS, ContactExciter, ContactExciterConfig,
    ContactExciterParams, MAX_MODAL_MODES, MODAL_BANK_DESCRIPTOR, MODAL_BANK_PARAMS, ModalBank,
    ModalBankConfig, ModalBankParams,
};
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

use crate::GraphError;
use crate::registry::{NodeFactory, NodeRegistry, NodeSchemaInfo, ParamSpecMeta, suggest_nearest};
use crate::validate::join_json_pointer;

/// Registers all 10 Phase 1 built-in DSP nodes into `registry`.
pub fn register_phase1_builtins(registry: &mut NodeRegistry) {
    registry
        .register(FriedlanderBlastFactory)
        .register(ModalBankFactory)
        .register(ContactExciterFactory)
        .register(GameFeelMasterFactory)
        .register(OscillatorFactory)
        .register(NoiseFactory)
        .register(FilterFactory)
        .register(EnvelopeFactory)
        .register(WaveshaperFactory)
        .register(ControlMixFactory);
}

// ============================================================================
// Shared metadata conversion & structured config/param validation helpers
// ============================================================================

fn physics_params_spec(
    cell: &'static OnceLock<Vec<ParamSpecMeta>>,
    src: &'static [physfx_physics::ParamMeta],
) -> &'static [ParamSpecMeta] {
    cell.get_or_init(|| {
        src.iter()
            .map(|m| ParamSpecMeta {
                name: m.name,
                min: m.min,
                max: m.max,
                default: m.default,
                unit: m.unit,
                description: m.description,
            })
            .collect()
    })
    .as_slice()
}

fn fx_params_spec(
    cell: &'static OnceLock<Vec<ParamSpecMeta>>,
    src: &'static [physfx_fx::ParamMeta],
) -> &'static [ParamSpecMeta] {
    cell.get_or_init(|| {
        src.iter()
            .map(|m| ParamSpecMeta {
                name: m.name,
                min: m.min,
                max: m.max,
                default: m.default,
                unit: m.unit,
                description: m.description,
            })
            .collect()
    })
    .as_slice()
}

fn config_pointer(node_id: Option<&str>, segments: &[&str]) -> String {
    let mut parts: Vec<&str> = Vec::with_capacity(segments.len() + 3);
    if let Some(id) = node_id {
        parts.push("nodes");
        parts.push(id);
    }
    parts.push("config");
    parts.extend_from_slice(segments);
    join_json_pointer(&parts)
}

fn param_pointer(node_id: Option<&str>, param: &str) -> String {
    match node_id {
        Some(id) => join_json_pointer(&["nodes", id, "params", param]),
        None => join_json_pointer(&["params", param]),
    }
}

fn check_allowed_config_keys(
    node_type: &str,
    node_id: Option<&str>,
    config: &BTreeMap<String, Value>,
    allowed_keys: &[&str],
    param_metas: &[ParamSpecMeta],
) -> Result<(), GraphError> {
    for key in config.keys() {
        if !allowed_keys.contains(&key.as_str()) {
            let ptr = config_pointer(node_id, &[key]);
            if param_metas.iter().any(|p| p.name == key) {
                return Err(GraphError::SchemaValidation {
                    json_pointer: ptr,
                    message: format!(
                        "`{key}` is a modulatable `params` field on `{node_type}`, not an init-time `config` field"
                    ),
                    suggestion: None,
                });
            }
            let suggestion = suggest_nearest(key, allowed_keys.iter().copied());
            return Err(GraphError::SchemaValidation {
                json_pointer: ptr,
                message: format!(
                    "unknown config field `{key}` on `{node_type}`, expected one of: {}",
                    allowed_keys
                        .iter()
                        .map(|f| format!("`{f}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                suggestion,
            });
        }
    }
    Ok(())
}

fn check_enum_field(
    node_type: &str,
    node_id: Option<&str>,
    config: &BTreeMap<String, Value>,
    field: &str,
    variants: &[&str],
) -> Result<(), GraphError> {
    let Some(val) = config.get(field) else {
        return Ok(());
    };
    let ptr = config_pointer(node_id, &[field]);
    let Some(s) = val.as_str() else {
        return Err(GraphError::SchemaValidation {
            json_pointer: ptr,
            message: format!(
                "invalid type for `{field}` on `{node_type}`: expected string in [{}]",
                variants.join(", ")
            ),
            suggestion: None,
        });
    };
    if !variants.contains(&s) {
        let suggestion = suggest_nearest(s, variants.iter().copied());
        return Err(GraphError::SchemaValidation {
            json_pointer: ptr,
            message: format!(
                "unknown `{field}` variant `{s}` on `{node_type}`, expected one of: {}",
                variants
                    .iter()
                    .map(|v| format!("`{v}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            suggestion,
        });
    }
    Ok(())
}

fn check_oversample_field(
    node_type: &str,
    node_id: Option<&str>,
    config: &BTreeMap<String, Value>,
) -> Result<(), GraphError> {
    const VALID_INTS: [u64; 4] = [1, 2, 4, 8];
    const VALID_STRINGS: &[&str] = &[
        "X1", "X2", "X4", "X8", "x1", "x2", "x4", "x8", "1", "2", "4", "8",
    ];
    const CANONICAL_STRINGS: &[&str] = &["X1", "X2", "X4", "X8"];

    let Some(val) = config.get("oversample_factor") else {
        return Ok(());
    };
    let ptr = config_pointer(node_id, &["oversample_factor"]);
    if let Some(n) = val.as_u64() {
        if VALID_INTS.contains(&n) {
            return Ok(());
        }
        let nearest = VALID_INTS
            .iter()
            .copied()
            .min_by_key(|&c| c.abs_diff(n))
            .map(|c| c.to_string());
        return Err(GraphError::SchemaValidation {
            json_pointer: ptr,
            message: format!(
                "invalid `oversample_factor` {n} on `{node_type}`; expected one of 1, 2, 4, or 8"
            ),
            suggestion: nearest,
        });
    }
    if let Some(s) = val.as_str() {
        if VALID_STRINGS.contains(&s) {
            return Ok(());
        }
        let suggestion = suggest_nearest(s, CANONICAL_STRINGS.iter().copied());
        return Err(GraphError::SchemaValidation {
            json_pointer: ptr,
            message: format!(
                "invalid `oversample_factor` `{s}` on `{node_type}`; expected integer 1, 2, 4, 8 (or \"X1\"..\"X8\")"
            ),
            suggestion,
        });
    }
    Err(GraphError::SchemaValidation {
        json_pointer: ptr,
        message: format!(
            "invalid type for `oversample_factor` on `{node_type}`; expected integer 1, 2, 4, or 8"
        ),
        suggestion: Some("4".to_string()),
    })
}

fn deserialize_typed_config<T: DeserializeOwned>(
    node_type: &str,
    node_id: Option<&str>,
    config: &BTreeMap<String, Value>,
) -> Result<T, GraphError> {
    let mut map = Map::with_capacity(config.len());
    for (k, v) in config {
        map.insert(k.clone(), v.clone());
    }
    serde_json::from_value(Value::Object(map)).map_err(|err| GraphError::SchemaValidation {
        json_pointer: config_pointer(node_id, &[]),
        message: format!("invalid `{node_type}` config: {err}"),
        suggestion: None,
    })
}

fn check_unknown_params(
    node_type: &str,
    resolved_params: &BTreeMap<String, f64>,
    param_metas: &[ParamSpecMeta],
    config_keys: &[&str],
) -> Result<(), GraphError> {
    for key in resolved_params.keys() {
        if !param_metas.iter().any(|p| p.name == key) {
            let ptr = param_pointer(None, key);
            if config_keys.contains(&key.as_str()) {
                return Err(GraphError::SchemaValidation {
                    json_pointer: ptr,
                    message: format!(
                        "`{key}` is an init-time `config` field on `{node_type}`, not a modulatable `params` field"
                    ),
                    suggestion: None,
                });
            }
            let suggestion = suggest_nearest(key, param_metas.iter().map(|p| p.name));
            return Err(GraphError::SchemaValidation {
                json_pointer: ptr,
                message: format!("unknown param `{key}` on `{node_type}`"),
                suggestion,
            });
        }
    }
    Ok(())
}

fn resolve_param_value(
    node_type: &str,
    resolved_params: &BTreeMap<String, f64>,
    meta: &ParamSpecMeta,
) -> Result<f64, GraphError> {
    let val = resolved_params
        .get(meta.name)
        .copied()
        .unwrap_or(meta.default);
    if !val.is_finite() || val < meta.min || val > meta.max {
        return Err(GraphError::SchemaValidation {
            json_pointer: param_pointer(None, meta.name),
            message: format!(
                "param `{}` = {val} on `{node_type}` is outside bounds [{}..={}]",
                meta.name, meta.min, meta.max
            ),
            suggestion: None,
        });
    }
    Ok(val)
}

fn map_dsp_ctor_error(node_type: &str, node_id: Option<&str>, err: DspError) -> GraphError {
    match err {
        DspError::ParamOutOfRange { param, value } => GraphError::SchemaValidation {
            json_pointer: param_pointer(node_id, param),
            message: format!("param `{param}` = {value} on `{node_type}` is out of bounds"),
            suggestion: None,
        },
        DspError::InvalidConfig(msg) => GraphError::SchemaValidation {
            json_pointer: config_pointer(node_id, &[]),
            message: format!("invalid `{node_type}` configuration: {msg}"),
            suggestion: None,
        },
        other => GraphError::SchemaValidation {
            json_pointer: config_pointer(node_id, &[]),
            message: format!("failed to construct `{node_type}`: {other}"),
            suggestion: None,
        },
    }
}

fn oversample_factor_schema(default_factor: u8, description: &str) -> Value {
    json!({
        "type": "integer",
        "enum": [1, 2, 4, 8],
        "default": default_factor,
        "description": description
    })
}

// ============================================================================
// 1. FriedlanderBlast
// ============================================================================

static FRIEDLANDER_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const FRIEDLANDER_CONFIG_KEYS: &[&str] = &["mode"];
const FRIEDLANDER_MODE_VARIANTS: &[&str] = &["TntYield", "Parametric"];

/// Built-in factory for [`FriedlanderBlast`].
#[derive(Clone, Copy, Debug, Default)]
pub struct FriedlanderBlastFactory;

impl FriedlanderBlastFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        physics_params_spec(&FRIEDLANDER_PARAM_SPECS, &FRIEDLANDER_BLAST_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<FriedlanderBlastConfig, GraphError> {
        let node_type = FRIEDLANDER_BLAST_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            FRIEDLANDER_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_enum_field(
            node_type,
            node_id,
            config,
            "mode",
            FRIEDLANDER_MODE_VARIANTS,
        )?;
        let cfg: FriedlanderBlastConfig = deserialize_typed_config(node_type, node_id, config)?;
        cfg.validate()
            .map_err(|e| map_dsp_ctor_error(node_type, node_id, e))?;
        Ok(cfg)
    }
}

impl NodeFactory for FriedlanderBlastFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &FRIEDLANDER_BLAST_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time operating mode configuration for FriedlanderBlast.",
                "additionalProperties": false,
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": ["TntYield", "Parametric"],
                        "default": "Parametric",
                        "description": "TntYield derives P_s, t_+, and alpha from yield_kg and source_ref_m via Hopkinson-Cranz / Kinney-Graham; Parametric uses peak_pressure_kpa, positive_phase_ms, and decay_alpha directly."
                    }
                }
            }),
            params: Self::params_slice(),
        }
    }

    fn validate_config(
        &self,
        node_id: &str,
        config: &BTreeMap<String, Value>,
    ) -> Result<(), GraphError> {
        Self::parse_config(Some(node_id), config)?;
        Ok(())
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let node_type = FRIEDLANDER_BLAST_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(node_type, resolved_params, metas, FRIEDLANDER_CONFIG_KEYS)?;

        let params = FriedlanderBlastParams {
            yield_kg: resolve_param_value(node_type, resolved_params, &metas[0])?,
            source_ref_m: resolve_param_value(node_type, resolved_params, &metas[1])?,
            peak_pressure_kpa: resolve_param_value(node_type, resolved_params, &metas[2])?,
            positive_phase_ms: resolve_param_value(node_type, resolved_params, &metas[3])?,
            decay_alpha: resolve_param_value(node_type, resolved_params, &metas[4])?,
            rise_time_us: resolve_param_value(node_type, resolved_params, &metas[5])?,
            azimuth_deg: resolve_param_value(node_type, resolved_params, &metas[6])?,
            weak_shock_broadening: resolve_param_value(node_type, resolved_params, &metas[7])?,
        };
        let node = FriedlanderBlast::new(cfg, params)
            .map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 2. ModalBank
// ============================================================================

static MODAL_BANK_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const MODAL_BANK_CONFIG_KEYS: &[&str] = &["material", "mode_count", "modes"];
const MATERIAL_VARIANTS: &[&str] = &["steel", "aluminum", "concrete", "glass", "wood", "brass"];
const MODE_SPEC_KEYS: &[&str] = &["freq_hz", "gain", "damping_ratio", "t60_s", "shape_pos"];
const MODE_SPEC_REQUIRED: &[&str] = &["freq_hz", "gain"];

/// Built-in factory for [`ModalBank`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ModalBankFactory;

impl ModalBankFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        physics_params_spec(&MODAL_BANK_PARAM_SPECS, &MODAL_BANK_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<ModalBankConfig, GraphError> {
        let node_type = MODAL_BANK_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            MODAL_BANK_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_enum_field(node_type, node_id, config, "material", MATERIAL_VARIANTS)?;

        if let Some(mc) = config.get("mode_count") {
            let ptr = config_pointer(node_id, &["mode_count"]);
            let Some(n) = mc.as_u64() else {
                return Err(GraphError::SchemaValidation {
                    json_pointer: ptr,
                    message: format!(
                        "invalid `mode_count` on `{node_type}`: expected integer in 1..={MAX_MODAL_MODES}"
                    ),
                    suggestion: None,
                });
            };
            if n == 0 || n > MAX_MODAL_MODES as u64 {
                return Err(GraphError::SchemaValidation {
                    json_pointer: ptr,
                    message: format!(
                        "`mode_count` = {n} on `{node_type}` is outside valid bounds (1..={MAX_MODAL_MODES})"
                    ),
                    suggestion: None,
                });
            }
        }

        if let Some(modes_val) = config.get("modes") {
            let modes_ptr = config_pointer(node_id, &["modes"]);
            let Some(arr) = modes_val.as_array() else {
                return Err(GraphError::SchemaValidation {
                    json_pointer: modes_ptr,
                    message: format!(
                        "invalid `modes` on `{node_type}`: expected array of ModeSpec objects"
                    ),
                    suggestion: None,
                });
            };
            if arr.len() > MAX_MODAL_MODES {
                return Err(GraphError::SchemaValidation {
                    json_pointer: modes_ptr,
                    message: format!(
                        "`modes` length {} on `{node_type}` exceeds maximum {MAX_MODAL_MODES}",
                        arr.len()
                    ),
                    suggestion: None,
                });
            }
            for (idx, item) in arr.iter().enumerate() {
                let idx_s = idx.to_string();
                let Some(obj) = item.as_object() else {
                    return Err(GraphError::SchemaValidation {
                        json_pointer: config_pointer(node_id, &["modes", &idx_s]),
                        message: format!(
                            "invalid `modes[{idx}]` on `{node_type}`: expected ModeSpec object"
                        ),
                        suggestion: None,
                    });
                };

                // Check unknown keys in deterministic sorted order.
                let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
                keys.sort_unstable();
                for key in keys {
                    if !MODE_SPEC_KEYS.contains(&key) {
                        let suggestion = suggest_nearest(key, MODE_SPEC_KEYS.iter().copied());
                        return Err(GraphError::SchemaValidation {
                            json_pointer: config_pointer(node_id, &["modes", &idx_s, key]),
                            message: format!(
                                "unknown field `{key}` in `modes[{idx}]` on `{node_type}`, expected one of: {}",
                                MODE_SPEC_KEYS
                                    .iter()
                                    .map(|f| format!("`{f}`"))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ),
                            suggestion,
                        });
                    }
                }
                for &req in MODE_SPEC_REQUIRED {
                    if !obj.contains_key(req) {
                        return Err(GraphError::SchemaValidation {
                            json_pointer: config_pointer(node_id, &["modes", &idx_s]),
                            message: format!(
                                "missing required field `{req}` in `modes[{idx}]` on `{node_type}`"
                            ),
                            suggestion: None,
                        });
                    }
                }

                // Validate field types and physical bounds with exact JSON Pointers.
                if let Some(v) = obj.get("freq_hz") {
                    match v.as_f64() {
                        Some(f) if f.is_finite() && f > 0.0 => {}
                        _ => {
                            return Err(GraphError::SchemaValidation {
                                json_pointer: config_pointer(
                                    node_id,
                                    &["modes", &idx_s, "freq_hz"],
                                ),
                                message: format!(
                                    "`modes[{idx}].freq_hz` on `{node_type}` must be a finite number > 0"
                                ),
                                suggestion: None,
                            });
                        }
                    }
                }
                if let Some(v) = obj.get("gain") {
                    match v.as_f64() {
                        Some(g) if g.is_finite() && g >= 0.0 => {}
                        _ => {
                            return Err(GraphError::SchemaValidation {
                                json_pointer: config_pointer(node_id, &["modes", &idx_s, "gain"]),
                                message: format!(
                                    "`modes[{idx}].gain` on `{node_type}` must be a finite number >= 0"
                                ),
                                suggestion: None,
                            });
                        }
                    }
                }
                if let Some(v) = obj.get("damping_ratio")
                    && !v.is_null()
                {
                    match v.as_f64() {
                        Some(z) if z.is_finite() && z > 0.0 => {}
                        _ => {
                            return Err(GraphError::SchemaValidation {
                                json_pointer: config_pointer(
                                    node_id,
                                    &["modes", &idx_s, "damping_ratio"],
                                ),
                                message: format!(
                                    "`modes[{idx}].damping_ratio` on `{node_type}` must be a finite number > 0"
                                ),
                                suggestion: None,
                            });
                        }
                    }
                }
                if let Some(v) = obj.get("t60_s")
                    && !v.is_null()
                {
                    match v.as_f64() {
                        Some(t60) if t60.is_finite() && t60 > 0.0 => {}
                        _ => {
                            return Err(GraphError::SchemaValidation {
                                json_pointer: config_pointer(node_id, &["modes", &idx_s, "t60_s"]),
                                message: format!(
                                    "`modes[{idx}].t60_s` on `{node_type}` must be a finite number > 0"
                                ),
                                suggestion: None,
                            });
                        }
                    }
                }
                if let Some(v) = obj.get("shape_pos") {
                    match v.as_f64() {
                        Some(pos) if pos.is_finite() && (0.0..=1.0).contains(&pos) => {}
                        _ => {
                            return Err(GraphError::SchemaValidation {
                                json_pointer: config_pointer(
                                    node_id,
                                    &["modes", &idx_s, "shape_pos"],
                                ),
                                message: format!(
                                    "`modes[{idx}].shape_pos` on `{node_type}` must be a finite number in 0.0..=1.0"
                                ),
                                suggestion: None,
                            });
                        }
                    }
                }
            }
        }

        let cfg: ModalBankConfig = deserialize_typed_config(node_type, node_id, config)?;
        cfg.validate()
            .map_err(|e| map_dsp_ctor_error(node_type, node_id, e))?;
        Ok(cfg)
    }
}

impl NodeFactory for ModalBankFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &MODAL_BANK_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time material and modal table configuration for ModalBank.",
                "additionalProperties": false,
                "properties": {
                    "material": {
                        "type": "string",
                        "enum": ["steel", "aluminum", "concrete", "glass", "wood", "brass"],
                        "default": "steel",
                        "description": "Canonical physical material modal preset."
                    },
                    "mode_count": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 256,
                        "default": 32,
                        "description": "Number of parallel damped modal resonators (1..=256) expanded from the material preset when custom modes is empty."
                    },
                    "modes": {
                        "type": "array",
                        "default": [],
                        "maxItems": 256,
                        "description": "Optional custom modal table overriding the canonical material preset frequencies and gains.",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["freq_hz", "gain"],
                            "properties": {
                                "freq_hz": {
                                    "type": "number",
                                    "exclusiveMinimum": 0.0,
                                    "description": "Base modal resonant frequency in Hz at size_scale = 1.0."
                                },
                                "gain": {
                                    "type": "number",
                                    "minimum": 0.0,
                                    "description": "Relative modal amplitude gain (>= 0.0)."
                                },
                                "damping_ratio": {
                                    "type": ["number", "null"],
                                    "exclusiveMinimum": 0.0,
                                    "default": null,
                                    "description": "Optional viscous damping ratio zeta_k (gamma_k = zeta_k * omega_k)."
                                },
                                "t60_s": {
                                    "type": ["number", "null"],
                                    "exclusiveMinimum": 0.0,
                                    "default": null,
                                    "description": "Optional decay time T60 in seconds (used when damping_ratio is omitted)."
                                },
                                "shape_pos": {
                                    "type": "number",
                                    "minimum": 0.0,
                                    "maximum": 1.0,
                                    "default": 0.5,
                                    "description": "Spatial modal phase offset coordinate in 0.0..=1.0."
                                }
                            }
                        }
                    }
                }
            }),
            params: Self::params_slice(),
        }
    }

    fn validate_config(
        &self,
        node_id: &str,
        config: &BTreeMap<String, Value>,
    ) -> Result<(), GraphError> {
        Self::parse_config(Some(node_id), config)?;
        Ok(())
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let node_type = MODAL_BANK_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(node_type, resolved_params, metas, MODAL_BANK_CONFIG_KEYS)?;

        let params = ModalBankParams {
            size_scale: resolve_param_value(node_type, resolved_params, &metas[0])?,
            damping_scale: resolve_param_value(node_type, resolved_params, &metas[1])?,
            inharmonicity: resolve_param_value(node_type, resolved_params, &metas[2])?,
            strike_position: resolve_param_value(node_type, resolved_params, &metas[3])?,
            residual_mix: resolve_param_value(node_type, resolved_params, &metas[4])?,
        };
        let node =
            ModalBank::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 3. ContactExciter
// ============================================================================

static CONTACT_EXCITER_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const CONTACT_EXCITER_CONFIG_KEYS: &[&str] = &["exciter_mode"];
const EXCITER_MODE_VARIANTS: &[&str] = &["Impact", "StochasticStream"];

/// Built-in factory for [`ContactExciter`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ContactExciterFactory;

impl ContactExciterFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        physics_params_spec(&CONTACT_EXCITER_PARAM_SPECS, &CONTACT_EXCITER_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<ContactExciterConfig, GraphError> {
        let node_type = CONTACT_EXCITER_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            CONTACT_EXCITER_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_enum_field(
            node_type,
            node_id,
            config,
            "exciter_mode",
            EXCITER_MODE_VARIANTS,
        )?;
        let cfg: ContactExciterConfig = deserialize_typed_config(node_type, node_id, config)?;
        cfg.validate()
            .map_err(|e| map_dsp_ctor_error(node_type, node_id, e))?;
        Ok(cfg)
    }
}

impl NodeFactory for ContactExciterFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &CONTACT_EXCITER_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time excitation mode configuration for ContactExciter.",
                "additionalProperties": false,
                "properties": {
                    "exciter_mode": {
                        "type": "string",
                        "enum": ["Impact", "StochasticStream"],
                        "default": "Impact",
                        "description": "Impact emits event-triggered Hertzian force pulses; StochasticStream generates a PhISM Poisson micro-impact stream."
                    }
                }
            }),
            params: Self::params_slice(),
        }
    }

    fn validate_config(
        &self,
        node_id: &str,
        config: &BTreeMap<String, Value>,
    ) -> Result<(), GraphError> {
        Self::parse_config(Some(node_id), config)?;
        Ok(())
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let node_type = CONTACT_EXCITER_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(
            node_type,
            resolved_params,
            metas,
            CONTACT_EXCITER_CONFIG_KEYS,
        )?;

        let params = ContactExciterParams {
            impact_velocity_mps: resolve_param_value(node_type, resolved_params, &metas[0])?,
            contact_hardness: resolve_param_value(node_type, resolved_params, &metas[1])?,
            roughness: resolve_param_value(node_type, resolved_params, &metas[2])?,
            normal_force_n: resolve_param_value(node_type, resolved_params, &metas[3])?,
            scatter_rate_hz: resolve_param_value(node_type, resolved_params, &metas[4])?,
        };
        let node =
            ContactExciter::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 4. GameFeelMaster
// ============================================================================

static GAME_FEEL_MASTER_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const GAME_FEEL_MASTER_CONFIG_KEYS: &[&str] = &["oversample_factor", "lookahead_ms"];

/// Built-in factory for [`GameFeelMaster`].
#[derive(Clone, Copy, Debug, Default)]
pub struct GameFeelMasterFactory;

impl GameFeelMasterFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        fx_params_spec(&GAME_FEEL_MASTER_PARAM_SPECS, GAME_FEEL_MASTER_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<GameFeelMasterConfig, GraphError> {
        let node_type = GAME_FEEL_MASTER_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            GAME_FEEL_MASTER_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_oversample_field(node_type, node_id, config)?;

        if let Some(la) = config.get("lookahead_ms") {
            let ptr = config_pointer(node_id, &["lookahead_ms"]);
            match la.as_f64() {
                Some(ms) if ms.is_finite() && (0.0..=10.0).contains(&ms) => {}
                Some(ms) => {
                    return Err(GraphError::SchemaValidation {
                        json_pointer: ptr,
                        message: format!(
                            "`lookahead_ms` = {ms} on `{node_type}` is outside valid bounds [0.0..=10.0]"
                        ),
                        suggestion: None,
                    });
                }
                None => {
                    return Err(GraphError::SchemaValidation {
                        json_pointer: ptr,
                        message: format!(
                            "invalid type for `lookahead_ms` on `{node_type}`: expected finite number in 0.0..=10.0"
                        ),
                        suggestion: None,
                    });
                }
            }
        }

        let cfg: GameFeelMasterConfig = deserialize_typed_config(node_type, node_id, config)?;
        if !cfg.lookahead_ms.is_finite() || !(0.0..=10.0).contains(&cfg.lookahead_ms) {
            return Err(GraphError::SchemaValidation {
                json_pointer: config_pointer(node_id, &["lookahead_ms"]),
                message: format!(
                    "`lookahead_ms` = {} on `{node_type}` is outside valid bounds [0.0..=10.0]",
                    cfg.lookahead_ms
                ),
                suggestion: None,
            });
        }
        Ok(cfg)
    }
}

impl NodeFactory for GameFeelMasterFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &GAME_FEEL_MASTER_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time oversampling and limiter lookahead configuration for GameFeelMaster.",
                "additionalProperties": false,
                "properties": {
                    "oversample_factor": oversample_factor_schema(
                        4,
                        "Oversampling factor for asymmetric capsule saturation (1, 2, 4, or 8; string aliases \"X1\"..\"X8\" are also accepted)."
                    ),
                    "lookahead_ms": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 10.0,
                        "default": 2.0,
                        "description": "Brickwall true-peak limiter lookahead window in milliseconds (0.0..=10.0)."
                    }
                }
            }),
            params: Self::params_slice(),
        }
    }

    fn validate_config(
        &self,
        node_id: &str,
        config: &BTreeMap<String, Value>,
    ) -> Result<(), GraphError> {
        Self::parse_config(Some(node_id), config)?;
        Ok(())
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let node_type = GAME_FEEL_MASTER_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(
            node_type,
            resolved_params,
            metas,
            GAME_FEEL_MASTER_CONFIG_KEYS,
        )?;

        let params = GameFeelMasterParams {
            mic_sensitivity_spl_db: resolve_param_value(node_type, resolved_params, &metas[0])?,
            mic_overload: resolve_param_value(node_type, resolved_params, &metas[1])?,
            transient_attack: resolve_param_value(node_type, resolved_params, &metas[2])?,
            sub_punch_db: resolve_param_value(node_type, resolved_params, &metas[3])?,
            sub_start_hz: resolve_param_value(node_type, resolved_params, &metas[4])?,
            sub_end_hz: resolve_param_value(node_type, resolved_params, &metas[5])?,
            sub_decay_ms: resolve_param_value(node_type, resolved_params, &metas[6])?,
            true_peak_dbtp: resolve_param_value(node_type, resolved_params, &metas[7])?,
        };
        let node =
            GameFeelMaster::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 5. utility.Oscillator
// ============================================================================

static OSCILLATOR_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const OSCILLATOR_CONFIG_KEYS: &[&str] = &["waveform", "oversample_factor"];
const WAVEFORM_VARIANTS: &[&str] = &["Sine", "Saw", "Square", "Triangle"];

/// Built-in factory for [`Oscillator`] (`utility.Oscillator`).
#[derive(Clone, Copy, Debug, Default)]
pub struct OscillatorFactory;

impl OscillatorFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        fx_params_spec(&OSCILLATOR_PARAM_SPECS, OSCILLATOR_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<OscillatorConfig, GraphError> {
        let node_type = OSCILLATOR_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            OSCILLATOR_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_enum_field(node_type, node_id, config, "waveform", WAVEFORM_VARIANTS)?;
        check_oversample_field(node_type, node_id, config)?;
        deserialize_typed_config(node_type, node_id, config)
    }
}

impl NodeFactory for OscillatorFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &OSCILLATOR_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time waveform and oversampling configuration for utility.Oscillator.",
                "additionalProperties": false,
                "properties": {
                    "waveform": {
                        "type": "string",
                        "enum": ["Sine", "Saw", "Square", "Triangle"],
                        "default": "Sine",
                        "description": "Band-limited PolyBLEP/PolyBLAMP waveform shape."
                    },
                    "oversample_factor": oversample_factor_schema(
                        1,
                        "Polyphase oversampling factor (1, 2, 4, or 8; string aliases \"X1\"..\"X8\" are also accepted)."
                    )
                }
            }),
            params: Self::params_slice(),
        }
    }

    fn validate_config(
        &self,
        node_id: &str,
        config: &BTreeMap<String, Value>,
    ) -> Result<(), GraphError> {
        Self::parse_config(Some(node_id), config)?;
        Ok(())
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let node_type = OSCILLATOR_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(node_type, resolved_params, metas, OSCILLATOR_CONFIG_KEYS)?;

        let params = OscillatorParams {
            freq_hz: resolve_param_value(node_type, resolved_params, &metas[0])?,
            fm_depth_hz: resolve_param_value(node_type, resolved_params, &metas[1])?,
            phase_offset: resolve_param_value(node_type, resolved_params, &metas[2])?,
            amplitude_pa: resolve_param_value(node_type, resolved_params, &metas[3])?,
        };
        let node =
            Oscillator::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 6. utility.Noise
// ============================================================================

static NOISE_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const NOISE_CONFIG_KEYS: &[&str] = &["color"];
const NOISE_COLOR_VARIANTS: &[&str] = &["White", "Pink", "Brown", "Velvet"];

/// Built-in factory for [`Noise`] (`utility.Noise`).
#[derive(Clone, Copy, Debug, Default)]
pub struct NoiseFactory;

impl NoiseFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        fx_params_spec(&NOISE_PARAM_SPECS, NOISE_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<NoiseConfig, GraphError> {
        let node_type = NOISE_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            NOISE_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_enum_field(node_type, node_id, config, "color", NOISE_COLOR_VARIANTS)?;
        deserialize_typed_config(node_type, node_id, config)
    }
}

impl NodeFactory for NoiseFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &NOISE_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time spectral color configuration for utility.Noise.",
                "additionalProperties": false,
                "properties": {
                    "color": {
                        "type": "string",
                        "enum": ["White", "Pink", "Brown", "Velvet"],
                        "default": "White",
                        "description": "Noise spectral color / distribution mode."
                    }
                }
            }),
            params: Self::params_slice(),
        }
    }

    fn validate_config(
        &self,
        node_id: &str,
        config: &BTreeMap<String, Value>,
    ) -> Result<(), GraphError> {
        Self::parse_config(Some(node_id), config)?;
        Ok(())
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let node_type = NOISE_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(node_type, resolved_params, metas, NOISE_CONFIG_KEYS)?;

        let params = NoiseParams {
            density_hz: resolve_param_value(node_type, resolved_params, &metas[0])?,
            amplitude_pa: resolve_param_value(node_type, resolved_params, &metas[1])?,
        };
        let node = Noise::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 7. utility.Filter
// ============================================================================

static FILTER_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const FILTER_CONFIG_KEYS: &[&str] = &["filter_type", "slope_db_oct"];
const FILTER_TYPE_VARIANTS: &[&str] = &[
    "LowPass",
    "HighPass",
    "BandPass",
    "Notch",
    "Peak",
    "LowShelf",
    "HighShelf",
];

/// Built-in factory for [`Filter`] (`utility.Filter`).
#[derive(Clone, Copy, Debug, Default)]
pub struct FilterFactory;

impl FilterFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        fx_params_spec(&FILTER_PARAM_SPECS, FILTER_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<FilterConfig, GraphError> {
        let node_type = FILTER_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            FILTER_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_enum_field(
            node_type,
            node_id,
            config,
            "filter_type",
            FILTER_TYPE_VARIANTS,
        )?;
        if let Some(slope) = config.get("slope_db_oct") {
            let ptr = config_pointer(node_id, &["slope_db_oct"]);
            match slope.as_u64() {
                Some(12 | 24) => {}
                Some(other) => {
                    let suggestion = if other.abs_diff(12) <= other.abs_diff(24) {
                        Some("12".to_string())
                    } else {
                        Some("24".to_string())
                    };
                    return Err(GraphError::SchemaValidation {
                        json_pointer: ptr,
                        message: format!(
                            "invalid `slope_db_oct` {other} on `{node_type}`; expected 12 or 24"
                        ),
                        suggestion,
                    });
                }
                None => {
                    return Err(GraphError::SchemaValidation {
                        json_pointer: ptr,
                        message: format!(
                            "invalid type for `slope_db_oct` on `{node_type}`; expected integer 12 or 24"
                        ),
                        suggestion: Some("12".to_string()),
                    });
                }
            }
        }
        deserialize_typed_config(node_type, node_id, config)
    }
}

impl NodeFactory for FilterFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &FILTER_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time topology and slope configuration for utility.Filter.",
                "additionalProperties": false,
                "properties": {
                    "filter_type": {
                        "type": "string",
                        "enum": ["LowPass", "HighPass", "BandPass", "Notch", "Peak", "LowShelf", "HighShelf"],
                        "default": "LowPass",
                        "description": "Zero-delay-feedback State Variable Filter response mode."
                    },
                    "slope_db_oct": {
                        "type": "integer",
                        "enum": [12, 24],
                        "default": 12,
                        "description": "Filter rolloff slope in dB/oct (12 = 1 ZDF SVF stage, 24 = 2 cascaded stages)."
                    }
                }
            }),
            params: Self::params_slice(),
        }
    }

    fn validate_config(
        &self,
        node_id: &str,
        config: &BTreeMap<String, Value>,
    ) -> Result<(), GraphError> {
        Self::parse_config(Some(node_id), config)?;
        Ok(())
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let node_type = FILTER_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(node_type, resolved_params, metas, FILTER_CONFIG_KEYS)?;

        let params = FilterParams {
            cutoff_hz: resolve_param_value(node_type, resolved_params, &metas[0])?,
            q: resolve_param_value(node_type, resolved_params, &metas[1])?,
            gain_db: resolve_param_value(node_type, resolved_params, &metas[2])?,
        };
        let node = Filter::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 8. utility.Envelope
// ============================================================================

static ENVELOPE_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const ENVELOPE_CONFIG_KEYS: &[&str] = &["curve_mode"];
const ENVELOPE_CURVE_VARIANTS: &[&str] = &["Linear", "Exponential"];

/// Built-in factory for [`Envelope`] (`utility.Envelope`).
#[derive(Clone, Copy, Debug, Default)]
pub struct EnvelopeFactory;

impl EnvelopeFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        fx_params_spec(&ENVELOPE_PARAM_SPECS, ENVELOPE_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<EnvelopeConfig, GraphError> {
        let node_type = ENVELOPE_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            ENVELOPE_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_enum_field(
            node_type,
            node_id,
            config,
            "curve_mode",
            ENVELOPE_CURVE_VARIANTS,
        )?;
        deserialize_typed_config(node_type, node_id, config)
    }
}

impl NodeFactory for EnvelopeFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &ENVELOPE_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time curve shape configuration for utility.Envelope.",
                "additionalProperties": false,
                "properties": {
                    "curve_mode": {
                        "type": "string",
                        "enum": ["Linear", "Exponential"],
                        "default": "Exponential",
                        "description": "Envelope segment trajectory shape (Linear ramp or Exponential RC curve)."
                    }
                }
            }),
            params: Self::params_slice(),
        }
    }

    fn validate_config(
        &self,
        node_id: &str,
        config: &BTreeMap<String, Value>,
    ) -> Result<(), GraphError> {
        Self::parse_config(Some(node_id), config)?;
        Ok(())
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let node_type = ENVELOPE_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(node_type, resolved_params, metas, ENVELOPE_CONFIG_KEYS)?;

        let params = EnvelopeParams {
            attack_ms: resolve_param_value(node_type, resolved_params, &metas[0])?,
            decay_ms: resolve_param_value(node_type, resolved_params, &metas[1])?,
            sustain: resolve_param_value(node_type, resolved_params, &metas[2])?,
            release_ms: resolve_param_value(node_type, resolved_params, &metas[3])?,
        };
        let node =
            Envelope::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 9. utility.Waveshaper
// ============================================================================

static WAVESHAPER_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const WAVESHAPER_CONFIG_KEYS: &[&str] = &["shape_mode", "oversample_factor"];
const SHAPE_MODE_VARIANTS: &[&str] = &["Tanh", "AsymmetricClip", "Wavefold", "RingMod"];

/// Built-in factory for [`Waveshaper`] (`utility.Waveshaper`).
#[derive(Clone, Copy, Debug, Default)]
pub struct WaveshaperFactory;

impl WaveshaperFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        fx_params_spec(&WAVESHAPER_PARAM_SPECS, WAVESHAPER_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<WaveshaperConfig, GraphError> {
        let node_type = WAVESHAPER_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            WAVESHAPER_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_enum_field(
            node_type,
            node_id,
            config,
            "shape_mode",
            SHAPE_MODE_VARIANTS,
        )?;
        check_oversample_field(node_type, node_id, config)?;
        deserialize_typed_config(node_type, node_id, config)
    }
}

impl NodeFactory for WaveshaperFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &WAVESHAPER_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time transfer curve and oversampling configuration for utility.Waveshaper.",
                "additionalProperties": false,
                "properties": {
                    "shape_mode": {
                        "type": "string",
                        "enum": ["Tanh", "AsymmetricClip", "Wavefold", "RingMod"],
                        "default": "Tanh",
                        "description": "Nonlinear waveshaping transfer curve."
                    },
                    "oversample_factor": oversample_factor_schema(
                        4,
                        "Polyphase oversampling factor (1, 2, 4, or 8; string aliases \"X1\"..\"X8\" are also accepted)."
                    )
                }
            }),
            params: Self::params_slice(),
        }
    }

    fn validate_config(
        &self,
        node_id: &str,
        config: &BTreeMap<String, Value>,
    ) -> Result<(), GraphError> {
        Self::parse_config(Some(node_id), config)?;
        Ok(())
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let node_type = WAVESHAPER_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(node_type, resolved_params, metas, WAVESHAPER_CONFIG_KEYS)?;

        let params = WaveshaperParams {
            drive_db: resolve_param_value(node_type, resolved_params, &metas[0])?,
            asymmetry: resolve_param_value(node_type, resolved_params, &metas[1])?,
            mix: resolve_param_value(node_type, resolved_params, &metas[2])?,
        };
        let node =
            Waveshaper::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 10. utility.ControlMix
// ============================================================================

static CONTROL_MIX_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const CONTROL_MIX_CONFIG_KEYS: &[&str] = &["op", "input_count"];
const CONTROL_MIX_OP_VARIANTS: &[&str] = &["Sum", "Multiply", "Clamp", "Lerp"];

/// Built-in factory for [`ControlMix`] (`utility.ControlMix`).
#[derive(Clone, Copy, Debug, Default)]
pub struct ControlMixFactory;

impl ControlMixFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        fx_params_spec(&CONTROL_MIX_PARAM_SPECS, CONTROL_MIX_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<ControlMixConfig, GraphError> {
        let node_type = CONTROL_MIX_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            CONTROL_MIX_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_enum_field(node_type, node_id, config, "op", CONTROL_MIX_OP_VARIANTS)?;

        if let Some(ic) = config.get("input_count") {
            let ptr = config_pointer(node_id, &["input_count"]);
            match ic.as_u64() {
                Some(1..=4) => {}
                Some(other) => {
                    let clamped = other.clamp(1, 4).to_string();
                    return Err(GraphError::SchemaValidation {
                        json_pointer: ptr,
                        message: format!(
                            "`input_count` = {other} on `{node_type}` is outside valid bounds (1..=4)"
                        ),
                        suggestion: Some(clamped),
                    });
                }
                None => {
                    return Err(GraphError::SchemaValidation {
                        json_pointer: ptr,
                        message: format!(
                            "invalid type for `input_count` on `{node_type}`; expected integer in 1..=4"
                        ),
                        suggestion: Some("2".to_string()),
                    });
                }
            }
        }

        deserialize_typed_config(node_type, node_id, config)
    }

    fn check_min_max_bounds(
        node_id: Option<&str>,
        min_out: f64,
        max_out: f64,
    ) -> Result<(), GraphError> {
        if min_out > max_out {
            return Err(GraphError::SchemaValidation {
                json_pointer: param_pointer(node_id, "min_out"),
                message: format!(
                    "param `min_out` ({min_out}) exceeds `max_out` ({max_out}) on `{}`",
                    CONTROL_MIX_DESCRIPTOR.type_name
                ),
                suggestion: None,
            });
        }
        Ok(())
    }
}

impl NodeFactory for ControlMixFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &CONTROL_MIX_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time operator and active input count configuration for utility.ControlMix. Scalar per-input weights are configured via modulatable params weight_0..weight_3, bias, min_out, and max_out.",
                "additionalProperties": false,
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": ["Sum", "Multiply", "Clamp", "Lerp"],
                        "default": "Sum",
                        "description": "ControlRate combination operation across active inputs."
                    },
                    "input_count": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 4,
                        "default": 2,
                        "description": "Number of active ControlRate inputs in_0..in_(input_count-1) (1..=4)."
                    }
                }
            }),
            params: Self::params_slice(),
        }
    }

    fn validate_config(
        &self,
        node_id: &str,
        config: &BTreeMap<String, Value>,
    ) -> Result<(), GraphError> {
        Self::parse_config(Some(node_id), config)?;
        Ok(())
    }

    fn validate_params(
        &self,
        node_id: &str,
        _config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<(), GraphError> {
        let metas = Self::params_slice();
        let min_out = resolved_params
            .get("min_out")
            .copied()
            .unwrap_or(metas[5].default);
        let max_out = resolved_params
            .get("max_out")
            .copied()
            .unwrap_or(metas[6].default);
        Self::check_min_max_bounds(Some(node_id), min_out, max_out)
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let node_type = CONTROL_MIX_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(node_type, resolved_params, metas, CONTROL_MIX_CONFIG_KEYS)?;

        let params = ControlMixParams {
            weight_0: resolve_param_value(node_type, resolved_params, &metas[0])?,
            weight_1: resolve_param_value(node_type, resolved_params, &metas[1])?,
            weight_2: resolve_param_value(node_type, resolved_params, &metas[2])?,
            weight_3: resolve_param_value(node_type, resolved_params, &metas[3])?,
            bias: resolve_param_value(node_type, resolved_params, &metas[4])?,
            min_out: resolve_param_value(node_type, resolved_params, &metas[5])?,
            max_out: resolve_param_value(node_type, resolved_params, &metas[6])?,
        };
        Self::check_min_max_bounds(None, params.min_out, params.max_out)?;

        let node =
            ControlMix::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}
