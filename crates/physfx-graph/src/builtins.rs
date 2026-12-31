//! Built-in Phase 1 + Phase 2 + Phase 3A + Phase 3B + Firearms DSP node factories wired into [`crate::default_registry`].
//!
//! Registers all 23 built-in nodes:
//! - Physics (13): `FriedlanderBlast`, `BallisticNWave`, `FireballTurbulence`, `FirearmBlast`,
//!   `ModalBank`, `ContactExciter`, `CoupledFrictionModal`,
//!   `AeolianWhoosh`, `ElectricArc`, `MinnaertBubbleStream`,
//!   `RotorBladeBank`, `TurbineSpool`, `PistonEngine1D`
//! - Environment & Spatial (3): `AtmosphericPropagation`, `AcousticSpace`, `SpatialPanner`
//! - Mastering (1): `GameFeelMaster`
//! - Utilities (6): `utility.Oscillator`, `utility.Noise`, `utility.Filter`,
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
use physfx_fx::propagation::{
    ATMOSPHERIC_PROPAGATION_DESCRIPTOR, ATMOSPHERIC_PROPAGATION_PARAMS, AtmosphericPropagation,
    AtmosphericPropagationConfig, AtmosphericPropagationParams,
};
use physfx_fx::space::{
    ACOUSTIC_SPACE_DESCRIPTOR, ACOUSTIC_SPACE_PARAMS, AcousticSpace, AcousticSpaceConfig,
    AcousticSpaceParams,
};
use physfx_fx::spatial::{
    SPATIAL_PANNER_DESCRIPTOR, SPATIAL_PANNER_PARAMS, SpatialPanner, SpatialPannerConfig,
    SpatialPannerParams,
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
    BALLISTIC_NWAVE_DESCRIPTOR, BALLISTIC_NWAVE_PARAMS, BallisticNWave, BallisticNWaveConfig,
    BallisticNWaveParams, FIREARM_BLAST_DESCRIPTOR, FIREARM_BLAST_PARAMS,
    FIREBALL_TURBULENCE_DESCRIPTOR, FIREBALL_TURBULENCE_PARAMS, FRIEDLANDER_BLAST_DESCRIPTOR,
    FRIEDLANDER_BLAST_PARAMS, FirearmBlast, FirearmBlastConfig, FirearmBlastParams,
    FireballTurbulence, FireballTurbulenceConfig, FireballTurbulenceParams, FriedlanderBlast,
    FriedlanderBlastConfig, FriedlanderBlastParams, MAX_BAFFLE_COUNT, MAX_CALIBER_MM,
    MAX_TURBULENCE_BANDS, MIN_BAFFLE_COUNT, MIN_CALIBER_MM, MIN_TURBULENCE_BANDS,
};
use physfx_physics::engines::{
    MAX_CYLINDERS, MAX_DISPLACEMENT_CC, MAX_FAN_BLADES, MAX_HEADER_LENGTH_M, MAX_MUFFLER_CHAMBERS,
    MAX_MUFFLER_VOLUME_L, MAX_ROTOR_BLADES, MIN_CYLINDERS, MIN_DISPLACEMENT_CC, MIN_FAN_BLADES,
    MIN_HEADER_LENGTH_M, MIN_MUFFLER_VOLUME_L, MIN_ROTOR_BLADES, PISTON_ENGINE_1D_DESCRIPTOR,
    PISTON_ENGINE_1D_PARAMS, PistonEngine1D, PistonEngine1DConfig, PistonEngine1DParams,
    ROTOR_BLADE_BANK_DESCRIPTOR, ROTOR_BLADE_BANK_PARAMS, RotorBladeBank, RotorBladeBankConfig,
    RotorBladeBankParams, TURBINE_SPOOL_DESCRIPTOR, TURBINE_SPOOL_PARAMS, TurbineSpool,
    TurbineSpoolConfig, TurbineSpoolParams,
};
use physfx_physics::fluids_wind_electric::{
    AEOLIAN_WHOOSH_DESCRIPTOR, AEOLIAN_WHOOSH_PARAMS, AeolianWhoosh, AeolianWhooshConfig,
    AeolianWhooshParams, ELECTRIC_ARC_DESCRIPTOR, ELECTRIC_ARC_PARAMS, ElectricArc,
    ElectricArcConfig, ElectricArcParams, MAX_BUBBLE_VOICES, MINNAERT_BUBBLE_STREAM_DESCRIPTOR,
    MINNAERT_BUBBLE_STREAM_PARAMS, MinnaertBubbleStream, MinnaertBubbleStreamConfig,
    MinnaertBubbleStreamParams,
};
use physfx_physics::solids::{
    CONTACT_EXCITER_DESCRIPTOR, CONTACT_EXCITER_PARAMS, COUPLED_FRICTION_MODAL_DESCRIPTOR,
    COUPLED_FRICTION_MODAL_PARAMS, ContactExciter, ContactExciterConfig, ContactExciterParams,
    CoupledFrictionModal, CoupledFrictionModalConfig, CoupledFrictionModalParams,
    MAX_COUPLED_MODES, MAX_MODAL_MODES, MODAL_BANK_DESCRIPTOR, MODAL_BANK_PARAMS, ModalBank,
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

/// Registers all 8 Phase 2 built-in DSP nodes into `registry`.
pub fn register_phase2_builtins(registry: &mut NodeRegistry) {
    registry
        .register(BallisticNWaveFactory)
        .register(FireballTurbulenceFactory)
        .register(CoupledFrictionModalFactory)
        .register(AeolianWhooshFactory)
        .register(ElectricArcFactory)
        .register(AtmosphericPropagationFactory)
        .register(AcousticSpaceFactory)
        .register(SpatialPannerFactory);
}

/// Registers all 3 Phase 3A built-in DSP nodes into `registry`.
pub fn register_phase3a_builtins(registry: &mut NodeRegistry) {
    registry
        .register(RotorBladeBankFactory)
        .register(TurbineSpoolFactory)
        .register(MinnaertBubbleStreamFactory);
}

/// Registers the Phase 3B built-in DSP node (`PistonEngine1D`) into `registry`.
pub fn register_phase3b_builtins(registry: &mut NodeRegistry) {
    registry.register(PistonEngine1DFactory);
}

/// Registers all 23 built-in DSP nodes into `registry`.
pub fn register_all_builtins(registry: &mut NodeRegistry) {
    register_phase1_builtins(registry);
    register_phase2_builtins(registry);
    register_phase3a_builtins(registry);
    register_phase3b_builtins(registry);
    registry.register(FirearmBlastFactory);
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

fn check_bool_field(
    node_type: &str,
    node_id: Option<&str>,
    config: &BTreeMap<String, Value>,
    field: &str,
) -> Result<(), GraphError> {
    let Some(val) = config.get(field) else {
        return Ok(());
    };
    if val.as_bool().is_some() {
        return Ok(());
    }
    Err(GraphError::SchemaValidation {
        json_pointer: config_pointer(node_id, &[field]),
        message: format!("invalid type for `{field}` on `{node_type}`: expected boolean"),
        suggestion: None,
    })
}

fn check_f64_range_field(
    node_type: &str,
    node_id: Option<&str>,
    config: &BTreeMap<String, Value>,
    field: &str,
    min: f64,
    max: f64,
) -> Result<(), GraphError> {
    let Some(val) = config.get(field) else {
        return Ok(());
    };
    let ptr = config_pointer(node_id, &[field]);
    match val.as_f64() {
        Some(v) if v.is_finite() && (min..=max).contains(&v) => Ok(()),
        Some(v) => Err(GraphError::SchemaValidation {
            json_pointer: ptr,
            message: format!(
                "`{field}` = {v} on `{node_type}` is outside valid bounds [{min}..={max}]"
            ),
            suggestion: None,
        }),
        None => Err(GraphError::SchemaValidation {
            json_pointer: ptr,
            message: format!(
                "invalid type for `{field}` on `{node_type}`: expected finite number in [{min}..={max}]"
            ),
            suggestion: None,
        }),
    }
}

fn check_u64_range_field(
    node_type: &str,
    node_id: Option<&str>,
    config: &BTreeMap<String, Value>,
    field: &str,
    min: u64,
    max: u64,
    default_hint: Option<&str>,
) -> Result<(), GraphError> {
    let Some(val) = config.get(field) else {
        return Ok(());
    };
    let ptr = config_pointer(node_id, &[field]);
    match val.as_u64() {
        Some(n) if (min..=max).contains(&n) => Ok(()),
        Some(n) => Err(GraphError::SchemaValidation {
            json_pointer: ptr,
            message: format!(
                "`{field}` = {n} on `{node_type}` is outside valid bounds ({min}..={max})"
            ),
            suggestion: Some(n.clamp(min, max).to_string()),
        }),
        None => Err(GraphError::SchemaValidation {
            json_pointer: ptr,
            message: format!(
                "invalid type for `{field}` on `{node_type}`: expected integer in {min}..={max}"
            ),
            suggestion: default_hint.map(str::to_string),
        }),
    }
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
            gas_turbulence: resolve_param_value(node_type, resolved_params, &metas[8])?,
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

// ============================================================================
// 11. BallisticNWave (Phase 2)
// ============================================================================

static BALLISTIC_NWAVE_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const BALLISTIC_NWAVE_CONFIG_KEYS: &[&str] = &["caliber_mm", "projectile_length_mm"];

/// Built-in factory for [`BallisticNWave`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BallisticNWaveFactory;

impl BallisticNWaveFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        physics_params_spec(&BALLISTIC_NWAVE_PARAM_SPECS, &BALLISTIC_NWAVE_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<BallisticNWaveConfig, GraphError> {
        let node_type = BALLISTIC_NWAVE_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            BALLISTIC_NWAVE_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_f64_range_field(node_type, node_id, config, "caliber_mm", 1.0, 500.0)?;
        check_f64_range_field(
            node_type,
            node_id,
            config,
            "projectile_length_mm",
            2.0,
            3000.0,
        )?;
        let cfg: BallisticNWaveConfig = deserialize_typed_config(node_type, node_id, config)?;
        cfg.validate()
            .map_err(|e| map_dsp_ctor_error(node_type, node_id, e))?;
        Ok(cfg)
    }
}

impl NodeFactory for BallisticNWaveFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &BALLISTIC_NWAVE_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time projectile geometry configuration for BallisticNWave.",
                "additionalProperties": false,
                "properties": {
                    "caliber_mm": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 500.0,
                        "default": 5.56,
                        "description": "Projectile diameter (caliber) in millimeters (1.0..=500.0)."
                    },
                    "projectile_length_mm": {
                        "type": "number",
                        "minimum": 2.0,
                        "maximum": 3000.0,
                        "default": 23.0,
                        "description": "Projectile length in millimeters (2.0..=3000.0)."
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
        let node_type = BALLISTIC_NWAVE_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(
            node_type,
            resolved_params,
            metas,
            BALLISTIC_NWAVE_CONFIG_KEYS,
        )?;

        let params = BallisticNWaveParams {
            mach_number: resolve_param_value(node_type, resolved_params, &metas[0])?,
            miss_distance_m: resolve_param_value(node_type, resolved_params, &metas[1])?,
            downrange_distance_m: resolve_param_value(node_type, resolved_params, &metas[2])?,
            ambient_temp_c: resolve_param_value(node_type, resolved_params, &metas[3])?,
            wake_mix: resolve_param_value(node_type, resolved_params, &metas[4])?,
        };
        let node =
            BallisticNWave::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 12. FireballTurbulence (Phase 2)
// ============================================================================

static FIREBALL_TURBULENCE_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const FIREBALL_TURBULENCE_CONFIG_KEYS: &[&str] = &["band_count"];

/// Built-in factory for [`FireballTurbulence`].
#[derive(Clone, Copy, Debug, Default)]
pub struct FireballTurbulenceFactory;

impl FireballTurbulenceFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        physics_params_spec(
            &FIREBALL_TURBULENCE_PARAM_SPECS,
            &FIREBALL_TURBULENCE_PARAMS,
        )
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<FireballTurbulenceConfig, GraphError> {
        let node_type = FIREBALL_TURBULENCE_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            FIREBALL_TURBULENCE_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_u64_range_field(
            node_type,
            node_id,
            config,
            "band_count",
            MIN_TURBULENCE_BANDS as u64,
            MAX_TURBULENCE_BANDS as u64,
            Some("4"),
        )?;
        let cfg: FireballTurbulenceConfig = deserialize_typed_config(node_type, node_id, config)?;
        cfg.validate()
            .map_err(|e| map_dsp_ctor_error(node_type, node_id, e))?;
        Ok(cfg)
    }
}

impl NodeFactory for FireballTurbulenceFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &FIREBALL_TURBULENCE_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time convective filter bank configuration for FireballTurbulence.",
                "additionalProperties": false,
                "properties": {
                    "band_count": {
                        "type": "integer",
                        "minimum": MIN_TURBULENCE_BANDS,
                        "maximum": MAX_TURBULENCE_BANDS,
                        "default": 4,
                        "description": "Number of parallel ZDF SVF convective turbulence filter bands (2..=8)."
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
        let node_type = FIREBALL_TURBULENCE_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(
            node_type,
            resolved_params,
            metas,
            FIREBALL_TURBULENCE_CONFIG_KEYS,
        )?;

        let params = FireballTurbulenceParams {
            gas_temp_k: resolve_param_value(node_type, resolved_params, &metas[0])?,
            expansion_rate: resolve_param_value(node_type, resolved_params, &metas[1])?,
            crackle_density: resolve_param_value(node_type, resolved_params, &metas[2])?,
            crackle_skewness: resolve_param_value(node_type, resolved_params, &metas[3])?,
            rumble_decay_s: resolve_param_value(node_type, resolved_params, &metas[4])?,
            pressure_scale_pa: resolve_param_value(node_type, resolved_params, &metas[5])?,
        };
        let node = FireballTurbulence::new(cfg, params)
            .map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 13. CoupledFrictionModal (Phase 2)
// ============================================================================

static COUPLED_FRICTION_MODAL_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const COUPLED_FRICTION_MODAL_CONFIG_KEYS: &[&str] =
    &["material", "mode_count", "oversample_factor"];

/// Built-in factory for [`CoupledFrictionModal`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CoupledFrictionModalFactory;

impl CoupledFrictionModalFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        physics_params_spec(
            &COUPLED_FRICTION_MODAL_PARAM_SPECS,
            &COUPLED_FRICTION_MODAL_PARAMS,
        )
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<CoupledFrictionModalConfig, GraphError> {
        let node_type = COUPLED_FRICTION_MODAL_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            COUPLED_FRICTION_MODAL_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_enum_field(node_type, node_id, config, "material", MATERIAL_VARIANTS)?;
        check_u64_range_field(
            node_type,
            node_id,
            config,
            "mode_count",
            1,
            MAX_COUPLED_MODES as u64,
            Some("16"),
        )?;
        check_oversample_field(node_type, node_id, config)?;
        let cfg: CoupledFrictionModalConfig = deserialize_typed_config(node_type, node_id, config)?;
        cfg.validate()
            .map_err(|e| map_dsp_ctor_error(node_type, node_id, e))?;
        Ok(cfg)
    }
}

impl NodeFactory for CoupledFrictionModalFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &COUPLED_FRICTION_MODAL_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time material, coupled modal resonator count, and oversampling configuration for CoupledFrictionModal.",
                "additionalProperties": false,
                "properties": {
                    "material": {
                        "type": "string",
                        "enum": ["steel", "aluminum", "concrete", "glass", "wood", "brass"],
                        "default": "steel",
                        "description": "Canonical physical material preset governing coupled modal ratios and Rayleigh damping."
                    },
                    "mode_count": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_COUPLED_MODES,
                        "default": 16,
                        "description": "Number of coupled internal trapezoidal modal resonators (1..=64)."
                    },
                    "oversample_factor": oversample_factor_schema(
                        4,
                        "Substep oversampling factor for two-way LuGre/Stribeck modal coupling (1, 2, 4, or 8; string aliases \"X1\"..\"X8\" are also accepted)."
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
        let node_type = COUPLED_FRICTION_MODAL_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(
            node_type,
            resolved_params,
            metas,
            COUPLED_FRICTION_MODAL_CONFIG_KEYS,
        )?;

        let params = CoupledFrictionModalParams {
            slide_velocity_mps: resolve_param_value(node_type, resolved_params, &metas[0])?,
            normal_force_n: resolve_param_value(node_type, resolved_params, &metas[1])?,
            mu_static: resolve_param_value(node_type, resolved_params, &metas[2])?,
            mu_kinetic: resolve_param_value(node_type, resolved_params, &metas[3])?,
            stribeck_vel_mps: resolve_param_value(node_type, resolved_params, &metas[4])?,
            size_scale: resolve_param_value(node_type, resolved_params, &metas[5])?,
            damping_scale: resolve_param_value(node_type, resolved_params, &metas[6])?,
        };
        let node = CoupledFrictionModal::new(cfg, params)
            .map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 14. AeolianWhoosh (Phase 2)
// ============================================================================

static AEOLIAN_WHOOSH_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const AEOLIAN_WHOOSH_CONFIG_KEYS: &[&str] = &["cavity_mode", "strouhal_number"];
const CAVITY_MODE_VARIANTS: &[&str] = &["None", "Helmholtz"];

/// Built-in factory for [`AeolianWhoosh`].
#[derive(Clone, Copy, Debug, Default)]
pub struct AeolianWhooshFactory;

impl AeolianWhooshFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        physics_params_spec(&AEOLIAN_WHOOSH_PARAM_SPECS, &AEOLIAN_WHOOSH_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<AeolianWhooshConfig, GraphError> {
        let node_type = AEOLIAN_WHOOSH_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            AEOLIAN_WHOOSH_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_enum_field(
            node_type,
            node_id,
            config,
            "cavity_mode",
            CAVITY_MODE_VARIANTS,
        )?;
        check_f64_range_field(node_type, node_id, config, "strouhal_number", 0.05, 0.50)?;
        let cfg: AeolianWhooshConfig = deserialize_typed_config(node_type, node_id, config)?;
        cfg.validate()
            .map_err(|e| map_dsp_ctor_error(node_type, node_id, e))?;
        Ok(cfg)
    }
}

impl NodeFactory for AeolianWhooshFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &AEOLIAN_WHOOSH_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time cavity resonator mode and Strouhal number configuration for AeolianWhoosh.",
                "additionalProperties": false,
                "properties": {
                    "cavity_mode": {
                        "type": "string",
                        "enum": ["None", "Helmholtz"],
                        "default": "None",
                        "description": "None for pure vortex shedding and dipole turbulence; Helmholtz adds a high-Q cavity whistle resonator at cavity_freq_hz."
                    },
                    "strouhal_number": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 0.50,
                        "default": 0.20,
                        "description": "Dimensionless Strouhal vortex-shedding number governing f_s = St * v / d (0.05..=0.50)."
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
        let node_type = AEOLIAN_WHOOSH_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(
            node_type,
            resolved_params,
            metas,
            AEOLIAN_WHOOSH_CONFIG_KEYS,
        )?;

        let params = AeolianWhooshParams {
            airspeed_mps: resolve_param_value(node_type, resolved_params, &metas[0])?,
            object_diameter_m: resolve_param_value(node_type, resolved_params, &metas[1])?,
            turbulence: resolve_param_value(node_type, resolved_params, &metas[2])?,
            cavity_freq_hz: resolve_param_value(node_type, resolved_params, &metas[3])?,
            pressure_scale_pa: resolve_param_value(node_type, resolved_params, &metas[4])?,
        };
        let node =
            AeolianWhoosh::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 15. ElectricArc (Phase 2)
// ============================================================================

static ELECTRIC_ARC_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const ELECTRIC_ARC_CONFIG_KEYS: &[&str] = &["arc_mode", "oversample_factor"];
const ARC_MODE_VARIANTS: &[&str] = &["AcMains", "HighVoltagePulse", "SingleBolt"];

/// Built-in factory for [`ElectricArc`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ElectricArcFactory;

impl ElectricArcFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        physics_params_spec(&ELECTRIC_ARC_PARAM_SPECS, &ELECTRIC_ARC_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<ElectricArcConfig, GraphError> {
        let node_type = ELECTRIC_ARC_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            ELECTRIC_ARC_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_enum_field(node_type, node_id, config, "arc_mode", ARC_MODE_VARIANTS)?;
        check_oversample_field(node_type, node_id, config)?;
        let cfg: ElectricArcConfig = deserialize_typed_config(node_type, node_id, config)?;
        cfg.validate()
            .map_err(|e| map_dsp_ctor_error(node_type, node_id, e))?;
        Ok(cfg)
    }
}

impl NodeFactory for ElectricArcFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &ELECTRIC_ARC_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time spark discharge topology and oversampling configuration for ElectricArc.",
                "additionalProperties": false,
                "properties": {
                    "arc_mode": {
                        "type": "string",
                        "enum": ["AcMains", "HighVoltagePulse", "SingleBolt"],
                        "default": "HighVoltagePulse",
                        "description": "AcMains for continuous full-wave AC arc + mains hum; HighVoltagePulse for spark-gap/Tesla coil pulse train; SingleBolt for event-triggered lightning/ESD."
                    },
                    "oversample_factor": oversample_factor_schema(
                        4,
                        "Substep oversampling factor for plasma air-snap steepening and nonlinear magnetic core hum (1, 2, 4, or 8; string aliases \"X1\"..\"X8\" are also accepted)."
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
        let node_type = ELECTRIC_ARC_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(node_type, resolved_params, metas, ELECTRIC_ARC_CONFIG_KEYS)?;

        let params = ElectricArcParams {
            pulse_rate_hz: resolve_param_value(node_type, resolved_params, &metas[0])?,
            voltage_kv: resolve_param_value(node_type, resolved_params, &metas[1])?,
            gap_mm: resolve_param_value(node_type, resolved_params, &metas[2])?,
            stability: resolve_param_value(node_type, resolved_params, &metas[3])?,
            hum_mix: resolve_param_value(node_type, resolved_params, &metas[4])?,
            pressure_scale_pa: resolve_param_value(node_type, resolved_params, &metas[5])?,
        };
        let node =
            ElectricArc::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 16. AtmosphericPropagation (Phase 2)
// ============================================================================

static ATMOSPHERIC_PROPAGATION_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const ATMOSPHERIC_PROPAGATION_CONFIG_KEYS: &[&str] = &["apply_propagation_delay", "max_distance_m"];

/// Built-in factory for [`AtmosphericPropagation`].
#[derive(Clone, Copy, Debug, Default)]
pub struct AtmosphericPropagationFactory;

impl AtmosphericPropagationFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        fx_params_spec(
            &ATMOSPHERIC_PROPAGATION_PARAM_SPECS,
            ATMOSPHERIC_PROPAGATION_PARAMS,
        )
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<AtmosphericPropagationConfig, GraphError> {
        let node_type = ATMOSPHERIC_PROPAGATION_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            ATMOSPHERIC_PROPAGATION_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_bool_field(node_type, node_id, config, "apply_propagation_delay")?;
        check_f64_range_field(node_type, node_id, config, "max_distance_m", 1.0, 20_000.0)?;
        let cfg: AtmosphericPropagationConfig =
            deserialize_typed_config(node_type, node_id, config)?;
        if !cfg.max_distance_m.is_finite() || !(1.0..=20_000.0).contains(&cfg.max_distance_m) {
            return Err(GraphError::SchemaValidation {
                json_pointer: config_pointer(node_id, &["max_distance_m"]),
                message: format!(
                    "`max_distance_m` = {} on `{node_type}` is outside valid bounds [1.0..=20000.0]",
                    cfg.max_distance_m
                ),
                suggestion: None,
            });
        }
        Ok(cfg)
    }
}

impl NodeFactory for AtmosphericPropagationFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &ATMOSPHERIC_PROPAGATION_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time time-of-flight delay mode and delay buffer distance capacity for AtmosphericPropagation.",
                "additionalProperties": false,
                "properties": {
                    "apply_propagation_delay": {
                        "type": "boolean",
                        "default": false,
                        "description": "When false, subtracts initial static time-of-flight delay so game assets start at t = 0 while preserving differential ground bounce and relative Doppler; when true, applies full physical r1 / c(T) delay."
                    },
                    "max_distance_m": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 20000.0,
                        "default": 1000.0,
                        "description": "Maximum propagation distance in meters used to pre-allocate the fractional delay buffer (1.0..=20000.0)."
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
        let node_type = ATMOSPHERIC_PROPAGATION_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(
            node_type,
            resolved_params,
            metas,
            ATMOSPHERIC_PROPAGATION_CONFIG_KEYS,
        )?;

        let params = AtmosphericPropagationParams {
            distance_m: resolve_param_value(node_type, resolved_params, &metas[0])?,
            source_height_m: resolve_param_value(node_type, resolved_params, &metas[1])?,
            listener_height_m: resolve_param_value(node_type, resolved_params, &metas[2])?,
            ground_flow_resistivity: resolve_param_value(node_type, resolved_params, &metas[3])?,
            temp_c: resolve_param_value(node_type, resolved_params, &metas[4])?,
            humidity_pct: resolve_param_value(node_type, resolved_params, &metas[5])?,
            pressure_kpa: resolve_param_value(node_type, resolved_params, &metas[6])?,
        };
        let node = AtmosphericPropagation::new(cfg, params)
            .map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 17. AcousticSpace (Phase 2)
// ============================================================================

static ACOUSTIC_SPACE_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const ACOUSTIC_SPACE_CONFIG_KEYS: &[&str] = &["space_mode", "room_dimensions_m", "terrain_preset"];
const SPACE_MODE_VARIANTS: &[&str] = &["IndoorShoebox", "OutdoorTerrain"];
const TERRAIN_PRESET_VARIANTS: &[&str] = &["open_valley", "forest", "urban_canyon", "mountain"];

/// Built-in factory for [`AcousticSpace`].
#[derive(Clone, Copy, Debug, Default)]
pub struct AcousticSpaceFactory;

impl AcousticSpaceFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        fx_params_spec(&ACOUSTIC_SPACE_PARAM_SPECS, ACOUSTIC_SPACE_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<AcousticSpaceConfig, GraphError> {
        let node_type = ACOUSTIC_SPACE_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            ACOUSTIC_SPACE_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_enum_field(
            node_type,
            node_id,
            config,
            "space_mode",
            SPACE_MODE_VARIANTS,
        )?;
        check_enum_field(
            node_type,
            node_id,
            config,
            "terrain_preset",
            TERRAIN_PRESET_VARIANTS,
        )?;

        if let Some(dims_val) = config.get("room_dimensions_m") {
            let dims_ptr = config_pointer(node_id, &["room_dimensions_m"]);
            let Some(arr) = dims_val.as_array() else {
                return Err(GraphError::SchemaValidation {
                    json_pointer: dims_ptr,
                    message: format!(
                        "invalid type for `room_dimensions_m` on `{node_type}`: expected [length_m, width_m, height_m] array of 3 numbers in [1.0..=200.0]"
                    ),
                    suggestion: None,
                });
            };
            if arr.len() != 3 {
                return Err(GraphError::SchemaValidation {
                    json_pointer: dims_ptr,
                    message: format!(
                        "`room_dimensions_m` on `{node_type}` must have exactly 3 elements [length_m, width_m, height_m], got {}",
                        arr.len()
                    ),
                    suggestion: None,
                });
            }
            for (idx, elem) in arr.iter().enumerate() {
                let idx_s = idx.to_string();
                let elem_ptr = config_pointer(node_id, &["room_dimensions_m", &idx_s]);
                match elem.as_f64() {
                    Some(v) if v.is_finite() && (1.0..=200.0).contains(&v) => {}
                    Some(v) => {
                        return Err(GraphError::SchemaValidation {
                            json_pointer: elem_ptr,
                            message: format!(
                                "`room_dimensions_m[{idx}]` = {v} on `{node_type}` is outside valid bounds [1.0..=200.0]"
                            ),
                            suggestion: None,
                        });
                    }
                    None => {
                        return Err(GraphError::SchemaValidation {
                            json_pointer: elem_ptr,
                            message: format!(
                                "invalid type for `room_dimensions_m[{idx}]` on `{node_type}`: expected finite number in [1.0..=200.0]"
                            ),
                            suggestion: None,
                        });
                    }
                }
            }
        }

        let cfg: AcousticSpaceConfig = deserialize_typed_config(node_type, node_id, config)?;
        for (idx, &dim) in cfg.room_dimensions_m.iter().enumerate() {
            if !dim.is_finite() || !(1.0..=200.0).contains(&dim) {
                let idx_s = idx.to_string();
                return Err(GraphError::SchemaValidation {
                    json_pointer: config_pointer(node_id, &["room_dimensions_m", &idx_s]),
                    message: format!(
                        "`room_dimensions_m[{idx}]` = {dim} on `{node_type}` is outside valid bounds [1.0..=200.0]"
                    ),
                    suggestion: None,
                });
            }
        }
        Ok(cfg)
    }
}

impl NodeFactory for AcousticSpaceFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &ACOUSTIC_SPACE_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time spatial reverberation mode, shoebox room dimensions, and outdoor terrain reflector preset for AcousticSpace.",
                "additionalProperties": false,
                "properties": {
                    "space_mode": {
                        "type": "string",
                        "enum": ["IndoorShoebox", "OutdoorTerrain"],
                        "default": "IndoorShoebox",
                        "description": "IndoorShoebox synthesizes 1st/2nd-order image-source early reflections + 8-ch Hadamard FDN; OutdoorTerrain synthesizes velvet-noise terrain reflectors + air-absorbed horizon FDN."
                    },
                    "room_dimensions_m": {
                        "type": "array",
                        "default": [8.0, 6.0, 3.2],
                        "minItems": 3,
                        "maxItems": 3,
                        "items": {
                            "type": "number",
                            "minimum": 1.0,
                            "maximum": 200.0
                        },
                        "description": "Shoebox room dimensions [length_m, width_m, height_m] in meters (each 1.0..=200.0)."
                    },
                    "terrain_preset": {
                        "type": "string",
                        "enum": ["open_valley", "forest", "urban_canyon", "mountain"],
                        "default": "open_valley",
                        "description": "Outdoor terrain reflector distribution profile used in OutdoorTerrain mode."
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
        let node_type = ACOUSTIC_SPACE_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(
            node_type,
            resolved_params,
            metas,
            ACOUSTIC_SPACE_CONFIG_KEYS,
        )?;

        let params = AcousticSpaceParams {
            wall_absorption: resolve_param_value(node_type, resolved_params, &metas[0])?,
            rt60_s: resolve_param_value(node_type, resolved_params, &metas[1])?,
            early_mix: resolve_param_value(node_type, resolved_params, &metas[2])?,
            wet_mix: resolve_param_value(node_type, resolved_params, &metas[3])?,
        };
        let node =
            AcousticSpace::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 18. SpatialPanner (Phase 2)
// ============================================================================

static SPATIAL_PANNER_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const SPATIAL_PANNER_CONFIG_KEYS: &[&str] = &["enable_itd"];

/// Built-in factory for [`SpatialPanner`].
#[derive(Clone, Copy, Debug, Default)]
pub struct SpatialPannerFactory;

impl SpatialPannerFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        fx_params_spec(&SPATIAL_PANNER_PARAM_SPECS, SPATIAL_PANNER_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<SpatialPannerConfig, GraphError> {
        let node_type = SPATIAL_PANNER_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            SPATIAL_PANNER_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_bool_field(node_type, node_id, config, "enable_itd")?;
        deserialize_typed_config(node_type, node_id, config)
    }
}

impl NodeFactory for SpatialPannerFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &SPATIAL_PANNER_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time binaural ITD micro-delay configuration for SpatialPanner.",
                "additionalProperties": false,
                "properties": {
                    "enable_itd": {
                        "type": "boolean",
                        "default": true,
                        "description": "Enables Woodworth spherical-head interaural time difference (ITD) micro-delay on the contralateral ear (<= 0.7 ms)."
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
        let node_type = SPATIAL_PANNER_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(
            node_type,
            resolved_params,
            metas,
            SPATIAL_PANNER_CONFIG_KEYS,
        )?;

        let params = SpatialPannerParams {
            azimuth_deg: resolve_param_value(node_type, resolved_params, &metas[0])?,
            width: resolve_param_value(node_type, resolved_params, &metas[1])?,
        };
        let node =
            SpatialPanner::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 19. RotorBladeBank (Phase 3A)
// ============================================================================

static ROTOR_BLADE_BANK_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const ROTOR_BLADE_BANK_CONFIG_KEYS: &[&str] = &["blade_count", "blade_radius_m"];

/// Built-in factory for [`RotorBladeBank`].
#[derive(Clone, Copy, Debug, Default)]
pub struct RotorBladeBankFactory;

impl RotorBladeBankFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        physics_params_spec(&ROTOR_BLADE_BANK_PARAM_SPECS, &ROTOR_BLADE_BANK_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<RotorBladeBankConfig, GraphError> {
        let node_type = ROTOR_BLADE_BANK_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            ROTOR_BLADE_BANK_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_u64_range_field(
            node_type,
            node_id,
            config,
            "blade_count",
            MIN_ROTOR_BLADES as u64,
            MAX_ROTOR_BLADES as u64,
            Some("4"),
        )?;
        check_f64_range_field(node_type, node_id, config, "blade_radius_m", 0.2, 25.0)?;
        let cfg: RotorBladeBankConfig = deserialize_typed_config(node_type, node_id, config)?;
        cfg.validate()
            .map_err(|e| map_dsp_ctor_error(node_type, node_id, e))?;
        Ok(cfg)
    }
}

impl NodeFactory for RotorBladeBankFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &ROTOR_BLADE_BANK_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time rotor hub geometry configuration for RotorBladeBank.",
                "additionalProperties": false,
                "properties": {
                    "blade_count": {
                        "type": "integer",
                        "minimum": MIN_ROTOR_BLADES,
                        "maximum": MAX_ROTOR_BLADES,
                        "default": 4,
                        "description": "Number of blades on the rotor hub (2..=12)."
                    },
                    "blade_radius_m": {
                        "type": "number",
                        "minimum": 0.2,
                        "maximum": 25.0,
                        "default": 5.5,
                        "description": "Rotor blade tip radius in meters (0.2..=25.0)."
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
        let node_type = ROTOR_BLADE_BANK_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(
            node_type,
            resolved_params,
            metas,
            ROTOR_BLADE_BANK_CONFIG_KEYS,
        )?;

        let params = RotorBladeBankParams {
            rpm: resolve_param_value(node_type, resolved_params, &metas[0])?,
            collective_pitch_deg: resolve_param_value(node_type, resolved_params, &metas[1])?,
            airspeed_mps: resolve_param_value(node_type, resolved_params, &metas[2])?,
            descent_rate_mps: resolve_param_value(node_type, resolved_params, &metas[3])?,
            bvi_intensity: resolve_param_value(node_type, resolved_params, &metas[4])?,
        };
        let node =
            RotorBladeBank::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 20. TurbineSpool (Phase 3A)
// ============================================================================

static TURBINE_SPOOL_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const TURBINE_SPOOL_CONFIG_KEYS: &[&str] = &["fan_blades", "fan_radius_m"];

/// Built-in factory for [`TurbineSpool`].
#[derive(Clone, Copy, Debug, Default)]
pub struct TurbineSpoolFactory;

impl TurbineSpoolFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        physics_params_spec(&TURBINE_SPOOL_PARAM_SPECS, &TURBINE_SPOOL_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<TurbineSpoolConfig, GraphError> {
        let node_type = TURBINE_SPOOL_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            TURBINE_SPOOL_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_u64_range_field(
            node_type,
            node_id,
            config,
            "fan_blades",
            MIN_FAN_BLADES as u64,
            MAX_FAN_BLADES as u64,
            Some("22"),
        )?;
        check_f64_range_field(node_type, node_id, config, "fan_radius_m", 0.05, 2.5)?;
        let cfg: TurbineSpoolConfig = deserialize_typed_config(node_type, node_id, config)?;
        cfg.validate()
            .map_err(|e| map_dsp_ctor_error(node_type, node_id, e))?;
        Ok(cfg)
    }
}

impl NodeFactory for TurbineSpoolFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &TURBINE_SPOOL_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time N1 front fan geometry configuration for TurbineSpool.",
                "additionalProperties": false,
                "properties": {
                    "fan_blades": {
                        "type": "integer",
                        "minimum": MIN_FAN_BLADES,
                        "maximum": MAX_FAN_BLADES,
                        "default": 22,
                        "description": "Number of N1 front fan blades (8..=64)."
                    },
                    "fan_radius_m": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 2.5,
                        "default": 0.85,
                        "description": "N1 fan tip radius in meters (0.05..=2.5)."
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
        let node_type = TURBINE_SPOOL_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(node_type, resolved_params, metas, TURBINE_SPOOL_CONFIG_KEYS)?;

        let params = TurbineSpoolParams {
            n1_rpm: resolve_param_value(node_type, resolved_params, &metas[0])?,
            n2_rpm: resolve_param_value(node_type, resolved_params, &metas[1])?,
            exhaust_mach: resolve_param_value(node_type, resolved_params, &metas[2])?,
            observer_angle_deg: resolve_param_value(node_type, resolved_params, &metas[3])?,
            afterburner_mix: resolve_param_value(node_type, resolved_params, &metas[4])?,
            surge_depth: resolve_param_value(node_type, resolved_params, &metas[5])?,
        };
        let node =
            TurbineSpool::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 21. MinnaertBubbleStream (Phase 3A)
// ============================================================================

static MINNAERT_BUBBLE_STREAM_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const MINNAERT_BUBBLE_STREAM_CONFIG_KEYS: &[&str] =
    &["max_voices", "fluid_density_kg_m3", "surface_tension"];

/// Built-in factory for [`MinnaertBubbleStream`].
#[derive(Clone, Copy, Debug, Default)]
pub struct MinnaertBubbleStreamFactory;

impl MinnaertBubbleStreamFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        physics_params_spec(
            &MINNAERT_BUBBLE_STREAM_PARAM_SPECS,
            &MINNAERT_BUBBLE_STREAM_PARAMS,
        )
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<MinnaertBubbleStreamConfig, GraphError> {
        let node_type = MINNAERT_BUBBLE_STREAM_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            MINNAERT_BUBBLE_STREAM_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_u64_range_field(
            node_type,
            node_id,
            config,
            "max_voices",
            1,
            MAX_BUBBLE_VOICES as u64,
            Some("64"),
        )?;
        check_f64_range_field(
            node_type,
            node_id,
            config,
            "fluid_density_kg_m3",
            500.0,
            2_000.0,
        )?;
        check_f64_range_field(node_type, node_id, config, "surface_tension", 0.005, 0.5)?;
        let cfg: MinnaertBubbleStreamConfig = deserialize_typed_config(node_type, node_id, config)?;
        cfg.validate()
            .map_err(|e| map_dsp_ctor_error(node_type, node_id, e))?;
        Ok(cfg)
    }
}

impl NodeFactory for MinnaertBubbleStreamFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &MINNAERT_BUBBLE_STREAM_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time fixed voice pool capacity and liquid fluid property configuration for MinnaertBubbleStream.",
                "additionalProperties": false,
                "properties": {
                    "max_voices": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_BUBBLE_VOICES,
                        "default": 64,
                        "description": "Fixed voice-pool capacity pre-allocated in prepare() (1..=128)."
                    },
                    "fluid_density_kg_m3": {
                        "type": "number",
                        "minimum": 500.0,
                        "maximum": 2000.0,
                        "default": 998.0,
                        "description": "Liquid mass density rho in kg/m^3 (500.0..=2000.0; 998.0 for water)."
                    },
                    "surface_tension": {
                        "type": "number",
                        "minimum": 0.005,
                        "maximum": 0.5,
                        "default": 0.0728,
                        "description": "Liquid surface tension sigma in N/m (0.005..=0.5; 0.0728 for water at 20 C)."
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
        let node_type = MINNAERT_BUBBLE_STREAM_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(
            node_type,
            resolved_params,
            metas,
            MINNAERT_BUBBLE_STREAM_CONFIG_KEYS,
        )?;

        let params = MinnaertBubbleStreamParams {
            bubble_rate_hz: resolve_param_value(node_type, resolved_params, &metas[0])?,
            radius_min_mm: resolve_param_value(node_type, resolved_params, &metas[1])?,
            radius_max_mm: resolve_param_value(node_type, resolved_params, &metas[2])?,
            radius_exponent: resolve_param_value(node_type, resolved_params, &metas[3])?,
            chirp_rate: resolve_param_value(node_type, resolved_params, &metas[4])?,
            flow_turbulence: resolve_param_value(node_type, resolved_params, &metas[5])?,
            submersion_depth_m: resolve_param_value(node_type, resolved_params, &metas[6])?,
            pressure_scale_pa: resolve_param_value(node_type, resolved_params, &metas[7])?,
        };
        let node = MinnaertBubbleStream::new(cfg, params)
            .map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 22. PistonEngine1D (Phase 3B)
// ============================================================================

static PISTON_ENGINE_1D_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const PISTON_ENGINE_1D_CONFIG_KEYS: &[&str] = &[
    "cycle_strokes",
    "cylinders",
    "firing_angles_deg",
    "displacement_cc",
    "header_lengths_m",
    "muffler_volumes_l",
    "oversample_factor",
];

/// Built-in factory for [`PistonEngine1D`].
#[derive(Clone, Copy, Debug, Default)]
pub struct PistonEngine1DFactory;

impl PistonEngine1DFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        physics_params_spec(&PISTON_ENGINE_1D_PARAM_SPECS, &PISTON_ENGINE_1D_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<PistonEngine1DConfig, GraphError> {
        let node_type = PISTON_ENGINE_1D_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            PISTON_ENGINE_1D_CONFIG_KEYS,
            Self::params_slice(),
        )?;

        let cycle_strokes: u8 = if let Some(strokes) = config.get("cycle_strokes") {
            let ptr = config_pointer(node_id, &["cycle_strokes"]);
            match strokes.as_u64() {
                Some(2) => 2,
                Some(4) => 4,
                Some(other) => {
                    let suggestion = if other.abs_diff(2) < other.abs_diff(4) {
                        Some("2".to_string())
                    } else {
                        Some("4".to_string())
                    };
                    return Err(GraphError::SchemaValidation {
                        json_pointer: ptr,
                        message: format!(
                            "invalid `cycle_strokes` {other} on `{node_type}`; expected 2 or 4"
                        ),
                        suggestion,
                    });
                }
                None => {
                    return Err(GraphError::SchemaValidation {
                        json_pointer: ptr,
                        message: format!(
                            "invalid type for `cycle_strokes` on `{node_type}`; expected integer 2 or 4"
                        ),
                        suggestion: Some("4".to_string()),
                    });
                }
            }
        } else {
            4
        };

        check_u64_range_field(
            node_type,
            node_id,
            config,
            "cylinders",
            MIN_CYLINDERS as u64,
            MAX_CYLINDERS as u64,
            Some("8"),
        )?;
        let cylinders: usize = config
            .get("cylinders")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(8);

        let cycle_deg = 360.0 * ((cycle_strokes as f64) * 0.5);

        if let Some(angles_val) = config.get("firing_angles_deg") {
            let angles_ptr = config_pointer(node_id, &["firing_angles_deg"]);
            let Some(arr) = angles_val.as_array() else {
                return Err(GraphError::SchemaValidation {
                    json_pointer: angles_ptr,
                    message: format!(
                        "invalid type for `firing_angles_deg` on `{node_type}`: expected array of numbers in [0.0..{cycle_deg})"
                    ),
                    suggestion: None,
                });
            };
            if !arr.is_empty() {
                if arr.len() != cylinders {
                    return Err(GraphError::SchemaValidation {
                        json_pointer: angles_ptr,
                        message: format!(
                            "`firing_angles_deg` length {} on `{node_type}` must match `cylinders` ({cylinders})",
                            arr.len()
                        ),
                        suggestion: None,
                    });
                }
                for (idx, elem) in arr.iter().enumerate() {
                    let idx_s = idx.to_string();
                    let elem_ptr = config_pointer(node_id, &["firing_angles_deg", &idx_s]);
                    match elem.as_f64() {
                        Some(ang) if ang.is_finite() && (0.0..cycle_deg).contains(&ang) => {}
                        Some(ang) => {
                            return Err(GraphError::SchemaValidation {
                                json_pointer: elem_ptr,
                                message: format!(
                                    "`firing_angles_deg[{idx}]` = {ang} on `{node_type}` is outside valid bounds [0.0..{cycle_deg}) for {cycle_strokes}-stroke cycle"
                                ),
                                suggestion: None,
                            });
                        }
                        None => {
                            return Err(GraphError::SchemaValidation {
                                json_pointer: elem_ptr,
                                message: format!(
                                    "invalid type for `firing_angles_deg[{idx}]` on `{node_type}`: expected finite number in [0.0..{cycle_deg})"
                                ),
                                suggestion: None,
                            });
                        }
                    }
                }
            }
        }

        check_f64_range_field(
            node_type,
            node_id,
            config,
            "displacement_cc",
            MIN_DISPLACEMENT_CC,
            MAX_DISPLACEMENT_CC,
        )?;

        if let Some(headers_val) = config.get("header_lengths_m") {
            let headers_ptr = config_pointer(node_id, &["header_lengths_m"]);
            let Some(arr) = headers_val.as_array() else {
                return Err(GraphError::SchemaValidation {
                    json_pointer: headers_ptr,
                    message: format!(
                        "invalid type for `header_lengths_m` on `{node_type}`: expected array of numbers in [{MIN_HEADER_LENGTH_M}..={MAX_HEADER_LENGTH_M}]"
                    ),
                    suggestion: None,
                });
            };
            if !arr.is_empty() {
                if arr.len() != cylinders {
                    return Err(GraphError::SchemaValidation {
                        json_pointer: headers_ptr,
                        message: format!(
                            "`header_lengths_m` length {} on `{node_type}` must match `cylinders` ({cylinders})",
                            arr.len()
                        ),
                        suggestion: None,
                    });
                }
                for (idx, elem) in arr.iter().enumerate() {
                    let idx_s = idx.to_string();
                    let elem_ptr = config_pointer(node_id, &["header_lengths_m", &idx_s]);
                    match elem.as_f64() {
                        Some(len)
                            if len.is_finite()
                                && (MIN_HEADER_LENGTH_M..=MAX_HEADER_LENGTH_M).contains(&len) => {}
                        Some(len) => {
                            return Err(GraphError::SchemaValidation {
                                json_pointer: elem_ptr,
                                message: format!(
                                    "`header_lengths_m[{idx}]` = {len} on `{node_type}` is outside valid bounds [{MIN_HEADER_LENGTH_M}..={MAX_HEADER_LENGTH_M}]"
                                ),
                                suggestion: None,
                            });
                        }
                        None => {
                            return Err(GraphError::SchemaValidation {
                                json_pointer: elem_ptr,
                                message: format!(
                                    "invalid type for `header_lengths_m[{idx}]` on `{node_type}`: expected finite number in [{MIN_HEADER_LENGTH_M}..={MAX_HEADER_LENGTH_M}]"
                                ),
                                suggestion: None,
                            });
                        }
                    }
                }
            }
        }

        if let Some(mufflers_val) = config.get("muffler_volumes_l") {
            let mufflers_ptr = config_pointer(node_id, &["muffler_volumes_l"]);
            let Some(arr) = mufflers_val.as_array() else {
                return Err(GraphError::SchemaValidation {
                    json_pointer: mufflers_ptr,
                    message: format!(
                        "invalid type for `muffler_volumes_l` on `{node_type}`: expected array of up to {MAX_MUFFLER_CHAMBERS} numbers in [{MIN_MUFFLER_VOLUME_L}..={MAX_MUFFLER_VOLUME_L}]"
                    ),
                    suggestion: None,
                });
            };
            if arr.len() > MAX_MUFFLER_CHAMBERS {
                return Err(GraphError::SchemaValidation {
                    json_pointer: mufflers_ptr,
                    message: format!(
                        "`muffler_volumes_l` length {} on `{node_type}` exceeds maximum {MAX_MUFFLER_CHAMBERS}",
                        arr.len()
                    ),
                    suggestion: None,
                });
            }
            for (idx, elem) in arr.iter().enumerate() {
                let idx_s = idx.to_string();
                let elem_ptr = config_pointer(node_id, &["muffler_volumes_l", &idx_s]);
                match elem.as_f64() {
                    Some(vol)
                        if vol.is_finite()
                            && (MIN_MUFFLER_VOLUME_L..=MAX_MUFFLER_VOLUME_L).contains(&vol) => {}
                    Some(vol) => {
                        return Err(GraphError::SchemaValidation {
                            json_pointer: elem_ptr,
                            message: format!(
                                "`muffler_volumes_l[{idx}]` = {vol} on `{node_type}` is outside valid bounds [{MIN_MUFFLER_VOLUME_L}..={MAX_MUFFLER_VOLUME_L}]"
                            ),
                            suggestion: None,
                        });
                    }
                    None => {
                        return Err(GraphError::SchemaValidation {
                            json_pointer: elem_ptr,
                            message: format!(
                                "invalid type for `muffler_volumes_l[{idx}]` on `{node_type}`: expected finite number in [{MIN_MUFFLER_VOLUME_L}..={MAX_MUFFLER_VOLUME_L}]"
                            ),
                            suggestion: None,
                        });
                    }
                }
            }
        }

        check_oversample_field(node_type, node_id, config)?;

        let cfg: PistonEngine1DConfig = deserialize_typed_config(node_type, node_id, config)?;
        cfg.validate()
            .map_err(|e| map_dsp_ctor_error(node_type, node_id, e))?;
        Ok(cfg)
    }
}

impl NodeFactory for PistonEngine1DFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &PISTON_ENGINE_1D_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time engine geometry, firing schedule, exhaust manifold header lengths, Helmholtz muffler chamber volumes, and oversampling configuration for PistonEngine1D.",
                "additionalProperties": false,
                "properties": {
                    "cycle_strokes": {
                        "type": "integer",
                        "enum": [2, 4],
                        "default": 4,
                        "description": "Engine operating cycle in strokes (2 for 2-stroke 360 deg cycle, 4 for 4-stroke 720 deg cycle)."
                    },
                    "cylinders": {
                        "type": "integer",
                        "minimum": MIN_CYLINDERS,
                        "maximum": MAX_CYLINDERS,
                        "default": 8,
                        "description": "Number of cylinders (1..=16)."
                    },
                    "firing_angles_deg": {
                        "type": "array",
                        "default": [],
                        "minItems": 0,
                        "maxItems": MAX_CYLINDERS,
                        "items": {
                            "type": "number",
                            "minimum": 0.0,
                            "exclusiveMaximum": 720.0
                        },
                        "description": "Optional per-cylinder combustion firing angles in degrees across [0.0, cycle_deg) (empty auto-generates canonical schedule; when non-empty, length must match cylinders and each angle must be < 360 for 2-stroke or < 720 for 4-stroke)."
                    },
                    "displacement_cc": {
                        "type": "number",
                        "minimum": MIN_DISPLACEMENT_CC,
                        "maximum": MAX_DISPLACEMENT_CC,
                        "default": 5000.0,
                        "description": "Total engine swept displacement in cubic centimeters (50.0..=25000.0)."
                    },
                    "header_lengths_m": {
                        "type": "array",
                        "default": [],
                        "minItems": 0,
                        "maxItems": MAX_CYLINDERS,
                        "items": {
                            "type": "number",
                            "minimum": MIN_HEADER_LENGTH_M,
                            "maximum": MAX_HEADER_LENGTH_M
                        },
                        "description": "Optional per-cylinder primary exhaust header runner lengths in meters (0.05..=5.0; empty auto-generates realistic staggered lengths, otherwise length must match cylinders)."
                    },
                    "muffler_volumes_l": {
                        "type": "array",
                        "default": [6.0, 10.0],
                        "minItems": 0,
                        "maxItems": MAX_MUFFLER_CHAMBERS,
                        "items": {
                            "type": "number",
                            "minimum": MIN_MUFFLER_VOLUME_L,
                            "maximum": MAX_MUFFLER_VOLUME_L
                        },
                        "description": "Cascaded Helmholtz muffler chamber volumes in liters (0..=4 chambers, each 0.2..=100.0; empty = straight pipe)."
                    },
                    "oversample_factor": oversample_factor_schema(
                        4,
                        "Polyphase substep oversampling factor (1, 2, 4, or 8; string aliases \"X1\"..\"X8\" are also accepted)."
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
        let node_type = PISTON_ENGINE_1D_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(
            node_type,
            resolved_params,
            metas,
            PISTON_ENGINE_1D_CONFIG_KEYS,
        )?;

        let params = PistonEngine1DParams {
            rpm: resolve_param_value(node_type, resolved_params, &metas[0])?,
            throttle: resolve_param_value(node_type, resolved_params, &metas[1])?,
            load: resolve_param_value(node_type, resolved_params, &metas[2])?,
            exhaust_temp_k: resolve_param_value(node_type, resolved_params, &metas[3])?,
            muffler_damping: resolve_param_value(node_type, resolved_params, &metas[4])?,
            intake_mix: resolve_param_value(node_type, resolved_params, &metas[5])?,
            mech_mix: resolve_param_value(node_type, resolved_params, &metas[6])?,
            overrun_pops: resolve_param_value(node_type, resolved_params, &metas[7])?,
        };
        let node =
            PistonEngine1D::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}

// ============================================================================
// 23. FirearmBlast
// ============================================================================

static FIREARM_BLAST_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();
const FIREARM_BLAST_CONFIG_KEYS: &[&str] = &["caliber_mm", "baffle_count"];

/// Built-in factory for [`FirearmBlast`].
#[derive(Clone, Copy, Debug, Default)]
pub struct FirearmBlastFactory;

impl FirearmBlastFactory {
    fn params_slice() -> &'static [ParamSpecMeta] {
        physics_params_spec(&FIREARM_BLAST_PARAM_SPECS, &FIREARM_BLAST_PARAMS)
    }

    fn parse_config(
        node_id: Option<&str>,
        config: &BTreeMap<String, Value>,
    ) -> Result<FirearmBlastConfig, GraphError> {
        let node_type = FIREARM_BLAST_DESCRIPTOR.type_name;
        check_allowed_config_keys(
            node_type,
            node_id,
            config,
            FIREARM_BLAST_CONFIG_KEYS,
            Self::params_slice(),
        )?;
        check_f64_range_field(
            node_type,
            node_id,
            config,
            "caliber_mm",
            MIN_CALIBER_MM,
            MAX_CALIBER_MM,
        )?;
        check_u64_range_field(
            node_type,
            node_id,
            config,
            "baffle_count",
            MIN_BAFFLE_COUNT as u64,
            MAX_BAFFLE_COUNT as u64,
            Some("7"),
        )?;
        let cfg: FirearmBlastConfig = deserialize_typed_config(node_type, node_id, config)?;
        cfg.validate()
            .map_err(|e| map_dsp_ctor_error(node_type, node_id, e))?;
        Ok(cfg)
    }
}

impl NodeFactory for FirearmBlastFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &FIREARM_BLAST_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "description": "Init-time bore caliber and suppressor baffle stack configuration for FirearmBlast.",
                "additionalProperties": false,
                "properties": {
                    "caliber_mm": {
                        "type": "number",
                        "minimum": MIN_CALIBER_MM,
                        "maximum": MAX_CALIBER_MM,
                        "default": 5.56,
                        "description": "Bore diameter (caliber) in millimeters (2.0..=50.0)."
                    },
                    "baffle_count": {
                        "type": "integer",
                        "minimum": MIN_BAFFLE_COUNT,
                        "maximum": MAX_BAFFLE_COUNT,
                        "default": 7,
                        "description": "Number of coupled suppressor expansion-chamber baffle stages (1..=12)."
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
        let node_type = FIREARM_BLAST_DESCRIPTOR.type_name;
        let cfg = Self::parse_config(None, config)?;
        let metas = Self::params_slice();
        check_unknown_params(node_type, resolved_params, metas, FIREARM_BLAST_CONFIG_KEYS)?;

        let params = FirearmBlastParams {
            barrel_length_m: resolve_param_value(node_type, resolved_params, &metas[0])?,
            muzzle_pressure_mpa: resolve_param_value(node_type, resolved_params, &metas[1])?,
            muzzle_device: resolve_param_value(node_type, resolved_params, &metas[2])?,
            azimuth_deg: resolve_param_value(node_type, resolved_params, &metas[3])?,
            brake_port_redirect: resolve_param_value(node_type, resolved_params, &metas[4])?,
            suppressor_damping: resolve_param_value(node_type, resolved_params, &metas[5])?,
            frp_intensity: resolve_param_value(node_type, resolved_params, &metas[6])?,
            port_pop_mix: resolve_param_value(node_type, resolved_params, &metas[7])?,
            bore_resonance_mix: resolve_param_value(node_type, resolved_params, &metas[8])?,
            gas_turbulence: resolve_param_value(node_type, resolved_params, &metas[9])?,
            shot_variance: resolve_param_value(node_type, resolved_params, &metas[10])?,
        };
        let node =
            FirearmBlast::new(cfg, params).map_err(|e| map_dsp_ctor_error(node_type, None, e))?;
        Ok(Box::new(node))
    }
}
