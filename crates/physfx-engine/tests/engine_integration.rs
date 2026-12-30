#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use physfx_analysis::measure_loudness;
use physfx_core::dsp::DelayLine64;
use physfx_core::math::{FRAC_1_SQRT_2, TAU, db_to_lin, exp, sin};
use physfx_core::node::{DspError, DspNode, PrepareContext, ProcessContext};
use physfx_core::signal::{
    NodeCategory, NodeDescriptor, PortDirection, PortSpec, PortType, SampleRate, SignalDomain,
};
use physfx_engine::{
    EngineError, ExitStatusCode, RenderRequest, ResourceLimits, apply_post_process, error_to_json,
    render_patch, render_patch_with_registry, validate_patch, validate_patch_with_registry,
    write_render_outputs,
};
use physfx_fx::mastering::{
    GAME_FEEL_MASTER_DESCRIPTOR, GAME_FEEL_MASTER_PARAMS, GameFeelMaster, GameFeelMasterConfig,
    GameFeelMasterParams,
};
use physfx_fx::utility::{
    FILTER_DESCRIPTOR, FILTER_PARAMS, Filter, FilterConfig, FilterParams, OSCILLATOR_DESCRIPTOR,
    OSCILLATOR_PARAMS, Oscillator, OscillatorConfig, OscillatorParams,
};
use physfx_graph::{
    BitDepth, GraphError, NodeFactory, NodeRegistry, NodeSchemaInfo, NormalizeConfig,
    NormalizeMode, ParamSpecMeta, Patch, PostProcessConfig, parse_patch_json,
};
use physfx_io::{inspect_wav_chunks, read_audio_file};
use physfx_physics::blasts::{
    FRIEDLANDER_BLAST_DESCRIPTOR, FRIEDLANDER_BLAST_PARAMS, FriedlanderBlast,
    FriedlanderBlastConfig, FriedlanderBlastParams,
};
use physfx_physics::solids::{
    CONTACT_EXCITER_DESCRIPTOR, CONTACT_EXCITER_PARAMS, ContactExciter, ContactExciterConfig,
    ContactExciterParams, MODAL_BANK_DESCRIPTOR, MODAL_BANK_PARAMS, ModalBank, ModalBankConfig,
    ModalBankParams,
};
use serde_json::{Map, Value, json};

// ---------------------------------------------------------------------------
// Test helper: unique temporary file paths (zero external crates needed)
// ---------------------------------------------------------------------------

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(label: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("physfx_engine_test_{label}_{pid}_{n}"));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

// ---------------------------------------------------------------------------
// Test helper: local NodeRegistry wrapping real Phase 1 DSP nodes + test nodes
// ---------------------------------------------------------------------------

fn config_to_struct<T: serde::de::DeserializeOwned + Default>(
    config: &BTreeMap<String, Value>,
) -> Result<T, GraphError> {
    if config.is_empty() {
        return Ok(T::default());
    }
    let mut map = Map::new();
    for (k, v) in config {
        map.insert(k.clone(), v.clone());
    }
    serde_json::from_value(Value::Object(map)).map_err(|e| GraphError::SchemaValidation {
        json_pointer: "/nodes".to_string(),
        message: format!("invalid node config: {e}"),
        suggestion: None,
    })
}

fn params_to_struct<T: serde::de::DeserializeOwned + Default>(
    resolved: &BTreeMap<String, f64>,
) -> Result<T, GraphError> {
    if resolved.is_empty() {
        return Ok(T::default());
    }
    let mut map = Map::new();
    for (k, &v) in resolved {
        map.insert(k.clone(), json!(v));
    }
    serde_json::from_value(Value::Object(map)).map_err(|e| GraphError::SchemaValidation {
        json_pointer: "/nodes".to_string(),
        message: format!("invalid node params: {e}"),
        suggestion: None,
    })
}

fn convert_physics_params(meta: &'static [physfx_physics::ParamMeta]) -> &'static [ParamSpecMeta] {
    let leaked: Vec<ParamSpecMeta> = meta
        .iter()
        .map(|m| ParamSpecMeta {
            name: m.name,
            min: m.min,
            max: m.max,
            default: m.default,
            unit: m.unit,
            description: m.description,
        })
        .collect();
    Box::leak(leaked.into_boxed_slice())
}

fn convert_fx_params(meta: &'static [physfx_fx::ParamMeta]) -> &'static [ParamSpecMeta] {
    let leaked: Vec<ParamSpecMeta> = meta
        .iter()
        .map(|m| ParamSpecMeta {
            name: m.name,
            min: m.min,
            max: m.max,
            default: m.default,
            unit: m.unit,
            description: m.description,
        })
        .collect();
    Box::leak(leaked.into_boxed_slice())
}

struct FriedlanderFactory {
    params: &'static [ParamSpecMeta],
}

impl NodeFactory for FriedlanderFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &FRIEDLANDER_BLAST_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": { "mode": { "type": "string" } }
            }),
            params: self.params,
        }
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let cfg: FriedlanderBlastConfig = config_to_struct(config)?;
        let params: FriedlanderBlastParams = params_to_struct(resolved_params)?;
        let node =
            FriedlanderBlast::new(cfg, params).map_err(|e| GraphError::SchemaValidation {
                json_pointer: "/nodes".to_string(),
                message: e.to_string(),
                suggestion: None,
            })?;
        Ok(Box::new(node))
    }
}

struct ContactExciterFactory {
    params: &'static [ParamSpecMeta],
}

impl NodeFactory for ContactExciterFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &CONTACT_EXCITER_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": { "exciter_mode": { "type": "string" } }
            }),
            params: self.params,
        }
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let cfg: ContactExciterConfig = config_to_struct(config)?;
        let params: ContactExciterParams = params_to_struct(resolved_params)?;
        let node = ContactExciter::new(cfg, params).map_err(|e| GraphError::SchemaValidation {
            json_pointer: "/nodes".to_string(),
            message: e.to_string(),
            suggestion: None,
        })?;
        Ok(Box::new(node))
    }
}

struct ModalBankFactory {
    params: &'static [ParamSpecMeta],
}

impl NodeFactory for ModalBankFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &MODAL_BANK_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "material": { "type": "string" },
                    "mode_count": { "type": "integer" },
                    "modes": { "type": "array" }
                }
            }),
            params: self.params,
        }
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let cfg: ModalBankConfig = config_to_struct(config)?;
        let params: ModalBankParams = params_to_struct(resolved_params)?;
        let node = ModalBank::new(cfg, params).map_err(|e| GraphError::SchemaValidation {
            json_pointer: "/nodes".to_string(),
            message: e.to_string(),
            suggestion: None,
        })?;
        Ok(Box::new(node))
    }
}

struct GameFeelMasterFactory {
    params: &'static [ParamSpecMeta],
}

impl NodeFactory for GameFeelMasterFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &GAME_FEEL_MASTER_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "oversample_factor": { "type": "integer" },
                    "lookahead_ms": { "type": "number" }
                }
            }),
            params: self.params,
        }
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let cfg: GameFeelMasterConfig = config_to_struct(config)?;
        let params: GameFeelMasterParams = params_to_struct(resolved_params)?;
        let node = GameFeelMaster::new(cfg, params).map_err(|e| GraphError::SchemaValidation {
            json_pointer: "/nodes".to_string(),
            message: e.to_string(),
            suggestion: None,
        })?;
        Ok(Box::new(node))
    }
}

struct FilterFactory {
    params: &'static [ParamSpecMeta],
}

impl NodeFactory for FilterFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &FILTER_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "filter_type": { "type": "string" },
                    "slope_db_oct": { "type": "integer" }
                }
            }),
            params: self.params,
        }
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let cfg: FilterConfig = config_to_struct(config)?;
        let params: FilterParams = params_to_struct(resolved_params)?;
        let node = Filter::new(cfg, params).map_err(|e| GraphError::SchemaValidation {
            json_pointer: "/nodes".to_string(),
            message: e.to_string(),
            suggestion: None,
        })?;
        Ok(Box::new(node))
    }
}

struct OscillatorFactory {
    params: &'static [ParamSpecMeta],
}

impl NodeFactory for OscillatorFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &OSCILLATOR_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "waveform": { "type": "string" },
                    "oversample_factor": { "type": "integer" }
                }
            }),
            params: self.params,
        }
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let cfg: OscillatorConfig = config_to_struct(config)?;
        let params: OscillatorParams = params_to_struct(resolved_params)?;
        let node = Oscillator::new(cfg, params).map_err(|e| GraphError::SchemaValidation {
            json_pointer: "/nodes".to_string(),
            message: e.to_string(),
            suggestion: None,
        })?;
        Ok(Box::new(node))
    }
}

// --- Deterministic diagnostic test nodes (Impulse, FixedLatency23, StereoPair, NaNInjector) ---

static IMPULSE_PORTS: [PortSpec; 2] = [
    PortSpec {
        name: "trigger",
        port_type: PortType::EventTrigger,
        direction: PortDirection::Input,
        domain: SignalDomain::Event,
    },
    PortSpec {
        name: "out",
        port_type: PortType::AudioMono,
        direction: PortDirection::Output,
        domain: SignalDomain::LineDbfs,
    },
];

static IMPULSE_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "test.Impulse",
    category: NodeCategory::Utility,
    summary: "Emits a single-sample impulse of amplitude `amp` on every EventTrigger",
    ports: &IMPULSE_PORTS,
};

static IMPULSE_PARAMS: [ParamSpecMeta; 1] = [ParamSpecMeta {
    name: "amp",
    min: -100_000.0,
    max: 100_000.0,
    default: 0.8,
    unit: "lin",
    description: "Impulse peak amplitude",
}];

struct ImpulseNode {
    amp: f32,
}

impl DspNode for ImpulseNode {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &IMPULSE_DESCRIPTOR
    }
    fn prepare(&mut self, _ctx: &PrepareContext) -> Result<(), DspError> {
        Ok(())
    }
    fn reset(&mut self) {}
    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let out = ctx.audio_out[0].as_mono_mut().expect("mono out");
        out.fill(0.0);
        for ev in ctx.events {
            if ev.sample_offset < ctx.block_frames {
                out[ev.sample_offset] += (ev.payload.velocity as f32) * self.amp;
            }
        }
        Ok(())
    }
}

struct ImpulseFactory;
impl NodeFactory for ImpulseFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &IMPULSE_DESCRIPTOR,
            config_schema: json!({"type": "object", "additionalProperties": false, "properties": {}}),
            params: &IMPULSE_PARAMS,
        }
    }
    fn instantiate(
        &self,
        _config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let amp = resolved_params.get("amp").copied().unwrap_or(0.8) as f32;
        Ok(Box::new(ImpulseNode { amp }))
    }
}

static DELAY23_PORTS: [PortSpec; 2] = [
    PortSpec {
        name: "in",
        port_type: PortType::AudioMono,
        direction: PortDirection::Input,
        domain: SignalDomain::LineDbfs,
    },
    PortSpec {
        name: "out",
        port_type: PortType::AudioMono,
        direction: PortDirection::Output,
        domain: SignalDomain::LineDbfs,
    },
];

static DELAY23_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "test.FixedLatency23",
    category: NodeCategory::Utility,
    summary: "Exact 23-sample causal delay line reporting latency_samples() == 23",
    ports: &DELAY23_PORTS,
};

struct FixedLatency23Node {
    delay: DelayLine64,
}

impl DspNode for FixedLatency23Node {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &DELAY23_DESCRIPTOR
    }
    fn prepare(&mut self, _ctx: &PrepareContext) -> Result<(), DspError> {
        self.delay = DelayLine64::new(23);
        Ok(())
    }
    fn reset(&mut self) {
        self.delay.reset();
    }
    fn latency_samples(&self) -> usize {
        23
    }
    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let inp = ctx.audio_in[0].as_mono().expect("mono in");
        let out = ctx.audio_out[0].as_mono_mut().expect("mono out");
        for i in 0..ctx.block_frames {
            self.delay.push(inp[i] as f64);
            out[i] = self.delay.read_int(23) as f32;
        }
        Ok(())
    }
}

struct FixedLatency23Factory;
impl NodeFactory for FixedLatency23Factory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &DELAY23_DESCRIPTOR,
            config_schema: json!({"type": "object", "additionalProperties": false, "properties": {}}),
            params: &[],
        }
    }
    fn instantiate(
        &self,
        _config: &BTreeMap<String, Value>,
        _resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        Ok(Box::new(FixedLatency23Node {
            delay: DelayLine64::new(23),
        }))
    }
}

static NAN_PORTS: [PortSpec; 1] = [PortSpec {
    name: "out",
    port_type: PortType::AudioMono,
    direction: PortDirection::Output,
    domain: SignalDomain::LineDbfs,
}];

static NAN_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "test.NaNInjector",
    category: NodeCategory::Utility,
    summary: "Injects NaN at configured exact global sample index",
    ports: &NAN_PORTS,
};

struct NaNInjectorNode {
    trigger_sample: u64,
}

impl DspNode for NaNInjectorNode {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &NAN_DESCRIPTOR
    }
    fn prepare(&mut self, _ctx: &PrepareContext) -> Result<(), DspError> {
        Ok(())
    }
    fn reset(&mut self) {}
    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let out = ctx.audio_out[0].as_mono_mut().expect("mono out");
        for (i, sample) in out.iter_mut().take(ctx.block_frames).enumerate() {
            let abs_idx = ctx.sample_cursor + i as u64;
            *sample = if abs_idx == self.trigger_sample {
                f32::NAN
            } else {
                0.0
            };
        }
        Ok(())
    }
}

struct NaNInjectorFactory;
impl NodeFactory for NaNInjectorFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &NAN_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": { "trigger_sample": { "type": "integer" } }
            }),
            params: &[],
        }
    }
    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        _resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let trigger_sample = config
            .get("trigger_sample")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        Ok(Box::new(NaNInjectorNode { trigger_sample }))
    }
}

static STEREO_CONST_PORTS: [PortSpec; 1] = [PortSpec {
    name: "out",
    port_type: PortType::AudioStereo,
    direction: PortDirection::Output,
    domain: SignalDomain::LineDbfs,
}];

static STEREO_CONST_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "test.StereoConst",
    category: NodeCategory::Utility,
    summary: "Outputs constant (left, right) stereo values for channel-conversion verification",
    ports: &STEREO_CONST_PORTS,
};

static STEREO_CONST_PARAMS: [ParamSpecMeta; 2] = [
    ParamSpecMeta {
        name: "left",
        min: -1.0,
        max: 1.0,
        default: 0.6,
        unit: "lin",
        description: "Left channel value",
    },
    ParamSpecMeta {
        name: "right",
        min: -1.0,
        max: 1.0,
        default: 0.2,
        unit: "lin",
        description: "Right channel value",
    },
];

struct StereoConstNode {
    left: f32,
    right: f32,
}

impl DspNode for StereoConstNode {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &STEREO_CONST_DESCRIPTOR
    }
    fn prepare(&mut self, _ctx: &PrepareContext) -> Result<(), DspError> {
        Ok(())
    }
    fn reset(&mut self) {}
    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let (l, r) = ctx.audio_out[0].as_stereo_mut().expect("stereo out");
        l[..ctx.block_frames].fill(self.left);
        r[..ctx.block_frames].fill(self.right);
        Ok(())
    }
}

struct StereoConstFactory;
impl NodeFactory for StereoConstFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &STEREO_CONST_DESCRIPTOR,
            config_schema: json!({"type": "object", "additionalProperties": false, "properties": {}}),
            params: &STEREO_CONST_PARAMS,
        }
    }
    fn instantiate(
        &self,
        _config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let left = resolved_params.get("left").copied().unwrap_or(0.6) as f32;
        let right = resolved_params.get("right").copied().unwrap_or(0.2) as f32;
        Ok(Box::new(StereoConstNode { left, right }))
    }
}

fn build_test_registry() -> NodeRegistry {
    let mut reg = NodeRegistry::new();
    reg.register(FriedlanderFactory {
        params: convert_physics_params(&FRIEDLANDER_BLAST_PARAMS),
    });
    reg.register(ContactExciterFactory {
        params: convert_physics_params(&CONTACT_EXCITER_PARAMS),
    });
    reg.register(ModalBankFactory {
        params: convert_physics_params(&MODAL_BANK_PARAMS),
    });
    reg.register(GameFeelMasterFactory {
        params: convert_fx_params(GAME_FEEL_MASTER_PARAMS),
    });
    reg.register(FilterFactory {
        params: convert_fx_params(FILTER_PARAMS),
    });
    reg.register(OscillatorFactory {
        params: convert_fx_params(OSCILLATOR_PARAMS),
    });
    reg.register(ImpulseFactory);
    reg.register(FixedLatency23Factory);
    reg.register(NaNInjectorFactory);
    reg.register(StereoConstFactory);
    reg
}

fn blast_impact_patch_json(bit_depth: &str) -> String {
    json!({
        "schema_version": "2.0",
        "meta": {
            "name": "steel_blast_shot",
            "category": "weapon.gunshot",
            "description": "Friedlander blast layered with steel modal impact and GameFeelMaster"
        },
        "render": {
            "sample_rate": 48000,
            "channels": 2,
            "bit_depth": bit_depth,
            "duration_s": 0.65,
            "seed": 42019,
            "post_process": {
                "trim_leading_silence": false,
                "auto_trim_tail_db": -72.0,
                "tail_fade_out_ms": 15.0,
                "normalize": {
                    "mode": "momentary_max_lufs",
                    "target_lufs": -14.0,
                    "true_peak_ceiling_dbtp": -1.0
                }
            }
        },
        "macros": {
            "punch": { "default": 0.5, "min": 0.0, "max": 1.0 }
        },
        "events": [
            { "id": "blast_ign", "time_s": 0.005, "target": "blast", "velocity": 1.0 },
            { "id": "bolt_hit", "time_s": 0.005, "target": "exciter", "velocity": 0.9 }
        ],
        "nodes": {
            "blast": {
                "type": "FriedlanderBlast",
                "config": { "mode": "Parametric" },
                "params": {
                    "peak_pressure_kpa": 35.0,
                    "positive_phase_ms": 1.2,
                    "decay_alpha": 1.8,
                    "rise_time_us": 45.0
                }
            },
            "exciter": {
                "type": "ContactExciter",
                "config": { "exciter_mode": "Impact" },
                "params": { "contact_hardness": 0.85, "impact_velocity_mps": 4.0 }
            },
            "body": {
                "type": "ModalBank",
                "config": { "material": "steel", "mode_count": 16 },
                "params": { "size_scale": 0.4, "damping_scale": 2.0, "strike_position": 0.35 }
            },
            "tail_lpf": {
                "type": "utility.Filter",
                "config": { "filter_type": "LowPass", "slope_db_oct": 12 },
                "params": { "cutoff_hz": 900.0, "q": FRAC_1_SQRT_2 }
            },
            "master": {
                "type": "GameFeelMaster",
                "config": { "oversample_factor": 4, "lookahead_ms": 2.0 },
                "params": {
                    "mic_sensitivity_spl_db": 150.0,
                    "mic_overload": 0.25,
                    "transient_attack": 0.2,
                    "sub_punch_db": "6.0 * macros.punch",
                    "true_peak_dbtp": -1.0
                }
            }
        },
        "connections": [
            { "from": "exciter.out", "to": "body.in", "gain_db": 0.0 },
            { "from": "body.out", "to": "tail_lpf.in", "gain_db": 0.0 },
            { "from": "blast.out", "to": "master.in", "gain_db": 0.0 },
            { "from": "tail_lpf.out", "to": "master.in", "gain_db": -6.0 }
        ],
        "outputs": {
            "main": "master.out",
            "dry": "blast.out",
            "tail": "tail_lpf.out"
        }
    })
    .to_string()
}

// ---------------------------------------------------------------------------
// 1. Full end-to-end render -> post_process -> write_render_outputs -> inspect_wav_chunks
// ---------------------------------------------------------------------------

#[test]
fn full_render_post_process_and_wav_metadata_roundtrip() {
    let reg = build_test_registry();
    let raw = blast_impact_patch_json("pcm24");
    let patch: Patch = parse_patch_json(&raw).expect("parse patch");

    let mut overrides = BTreeMap::new();
    overrides.insert("punch".to_string(), 0.8);

    let report = validate_patch_with_registry(&patch, &reg, &overrides, &ResourceLimits::default())
        .expect("validate patch");
    assert_eq!(report.status, "ok");
    assert_eq!(report.patch_name, "steel_blast_shot");
    assert_eq!(report.schema_version, "2.0");
    assert_eq!(report.sample_rate, 48_000);
    assert_eq!(report.channels, 2);
    assert_eq!(report.node_count, 5);
    assert!(report.pdc_total_latency_samples >= 96);
    assert_eq!(report.outputs, vec!["dry", "main", "tail"]);
    assert_eq!(report.resolved_macros.get("punch"), Some(&0.8));

    let req = RenderRequest {
        macro_overrides: overrides,
        stems: vec!["dry".to_string(), "tail".to_string()],
        analyze: true,
        limits: ResourceLimits::default(),
        ..RenderRequest::default()
    };
    let mut rendered =
        render_patch_with_registry(&patch, Some(raw.as_bytes()), &reg, &req).expect("render patch");

    assert_eq!(rendered.sample_rate, SampleRate::HZ_48000);
    assert_eq!(rendered.bit_depth, BitDepth::Pcm24);
    assert_eq!(rendered.main.channel_count(), 2);
    assert_eq!(
        rendered.pdc_total_latency_samples,
        report.pdc_total_latency_samples
    );
    assert_eq!(rendered.patch_sha256, physfx_io::sha256_hex(raw.as_bytes()));
    assert_eq!(rendered.seed, 42019);
    assert_eq!(rendered.resolved_macros.get("punch"), Some(&0.8));
    assert!(rendered.telemetry.is_some());

    // Strict true-peak ceiling verification on rendered main output.
    let main_slices = rendered.main.as_slices();
    let loudness = measure_loudness(&main_slices, SampleRate::HZ_48000).expect("measure");
    assert!(
        loudness.true_peak_dbtp <= -1.0,
        "rendered output exceeded -1.0 dBTP ceiling: {}",
        loudness.true_peak_dbtp
    );

    // Write WAV files (main + dry + tail) and inspect RIFF chunks.
    let dir = unique_temp_dir("full_roundtrip");
    let out_path = dir.join("shot.wav");
    let written = write_render_outputs(&patch, &mut rendered, &out_path).expect("write wavs");

    assert_eq!(written.main_path, out_path);
    assert_eq!(
        written.stem_paths.get("dry"),
        Some(&dir.join("shot_dry.wav"))
    );
    assert_eq!(
        written.stem_paths.get("tail"),
        Some(&dir.join("shot_tail.wav"))
    );

    let telemetry = rendered.telemetry.as_ref().expect("telemetry present");
    assert_eq!(telemetry.status, "ok");
    assert_eq!(
        telemetry.output_path.as_deref(),
        Some(out_path.to_string_lossy().as_ref())
    );
    assert!(!telemetry.sanity.has_nan_or_inf);
    assert!(!telemetry.sanity.is_silent);
    assert_eq!(
        telemetry.pdc_total_latency_samples,
        rendered.pdc_total_latency_samples
    );

    // Inspect written main WAV chunks (`bext` + `cue ` + `labl`).
    let wav_bytes = std::fs::read(&out_path).expect("read written wav");
    let info = inspect_wav_chunks(&wav_bytes).expect("inspect wav chunks");
    assert_eq!(info.fmt.sample_rate, 48_000);
    assert_eq!(info.fmt.channels, 2);
    assert_eq!(info.fmt.bits_per_sample, 24);

    let bext = info.bext.expect("bext chunk present");
    assert_eq!(bext.originator, "physfx");
    assert_eq!(bext.originator_reference, "steel_blast_shot");
    assert_eq!(
        bext.description,
        "Friedlander blast layered with steel modal impact and GameFeelMaster"
    );
    assert!(
        bext.coding_history
            .contains(&format!("patch_sha256={}", rendered.patch_sha256)),
        "bext coding_history missing patch_sha256: {}",
        bext.coding_history
    );
    assert!(
        bext.coding_history.contains("seed=42019"),
        "bext coding_history missing seed: {}",
        bext.coding_history
    );

    assert_eq!(info.cue_points.len(), 1);
    assert_eq!(info.cue_points[0].id, 1);
    let expected_peak_sample =
        physfx_core::math::round(rendered.main.trimmed_peak_time_s * 48_000.0) as u32;
    assert_eq!(info.cue_points[0].sample_offset, expected_peak_sample);
    assert_eq!(info.labels.len(), 1);
    assert_eq!(info.labels[0].cue_point_id, 1);
    assert_eq!(info.labels[0].label, "peak");

    // Verify stems exist and have matching frame lengths with main!
    let main_decoded = read_audio_file(&out_path).expect("decode main");
    let dry_decoded = read_audio_file(written.stem_paths.get("dry").unwrap()).expect("decode dry");
    let tail_decoded =
        read_audio_file(written.stem_paths.get("tail").unwrap()).expect("decode tail");
    assert_eq!(main_decoded.frames(), rendered.main.frames());
    assert_eq!(dry_decoded.frames(), main_decoded.frames());
    assert_eq!(tail_decoded.frames(), main_decoded.frames());

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 2. Post-processing unit/integration coverage: trims, fade, all 4 modes, ceiling, silent
// ---------------------------------------------------------------------------

#[test]
fn post_process_leading_and_tail_trim_with_smooth_fade() {
    let sr = SampleRate::HZ_48000;
    let total = 9_600; // 200 ms
    let mut left = vec![0.0f32; total];
    let mut right = vec![0.0f32; total];

    // Silence in [0..1000), burst in [1000..4000), silence in [4000..9600).
    for i in 1000..4000 {
        let env = exp(-((i - 1000) as f64) / 800.0);
        let t = (i as f64) / sr.as_f64();
        let s = (0.6 * env * sin(TAU * 440.0 * t)) as f32;
        left[i] = s;
        right[i] = s * 0.8;
    }
    // Sharp peak at exact frame 1050.
    left[1050] = 0.9;

    let cfg = PostProcessConfig {
        trim_leading_silence: true,
        auto_trim_tail_db: Some(-60.0),
        tail_fade_out_ms: Some(10.0), // 480 samples
        normalize: None,
    };

    let out = apply_post_process(vec![left, right], sr, &cfg).expect("post_process");

    assert!((out.original_peak_time_s - (1050.0 / 48_000.0)).abs() < 1e-9);
    // Leading trim finds first sample >= -72 dB around 1000, keeps 1-sample guard.
    assert!(out.trim_start_sample >= 990 && out.trim_start_sample <= 1001);
    assert!(out.trim_end_sample > out.trim_start_sample && out.trim_end_sample < total);
    assert_eq!(out.frames(), out.trim_end_sample - out.trim_start_sample);
    assert!(
        out.trimmed_peak_time_s < out.original_peak_time_s - 0.015,
        "trimmed peak should shift earlier after leading trim"
    );
    // Final sample smoothly faded to exact zero on both channels.
    assert!(out.channels[0].last().unwrap().abs() < 1e-6);
    assert!(out.channels[1].last().unwrap().abs() < 1e-6);
}

#[test]
fn post_process_all_four_normalize_modes_and_short_clip_fallbacks() {
    let sr = SampleRate::HZ_48000;

    // Helper: steady 1 kHz stereo sine of given duration and amplitude.
    let make_sine = |frames: usize, amp: f64| -> Vec<Vec<f32>> {
        let ch: Vec<f32> = (0..frames)
            .map(|i| (amp * sin(TAU * 1000.0 * (i as f64) / sr.as_f64())) as f32)
            .collect();
        vec![ch.clone(), ch]
    };

    // (a) MomentaryMaxLufs on >= 400 ms clip (0.8 s).
    let out_m = apply_post_process(
        make_sine(38_400, 0.05),
        sr,
        &PostProcessConfig {
            trim_leading_silence: false,
            auto_trim_tail_db: None,
            tail_fade_out_ms: None,
            normalize: Some(NormalizeConfig {
                mode: NormalizeMode::MomentaryMaxLufs,
                target_lufs: Some(-16.0),
                target_dbfs: None,
                true_peak_ceiling_dbtp: Some(-1.0),
            }),
        },
    )
    .expect("momentary norm");
    let m_meas = measure_loudness(&out_m.as_slices(), sr).expect("measure");
    assert!(
        (m_meas.momentary_max_lufs.unwrap() - (-16.0)).abs() < 0.25,
        "expected ~-16 LUFS, got {:?}",
        m_meas.momentary_max_lufs
    );
    assert!(m_meas.true_peak_dbtp <= -1.0);

    // (a2) MomentaryMaxLufs graceful fallback on short (< 400 ms) clip (100 ms).
    let out_m_short = apply_post_process(
        make_sine(4_800, 0.05),
        sr,
        &PostProcessConfig {
            trim_leading_silence: false,
            auto_trim_tail_db: None,
            tail_fade_out_ms: None,
            normalize: Some(NormalizeConfig {
                mode: NormalizeMode::MomentaryMaxLufs,
                target_lufs: Some(-14.0),
                target_dbfs: None,
                true_peak_ceiling_dbtp: Some(-1.0),
            }),
        },
    )
    .expect("short momentary fallback");
    let ms_meas = measure_loudness(&out_m_short.as_slices(), sr).expect("measure");
    assert!(ms_meas.momentary_max_lufs.is_none());
    assert!(
        (ms_meas.peak_rms_50ms_dbfs - (-14.0)).abs() < 0.25,
        "short clip should fall back to peak_rms_50ms_dbfs: {}",
        ms_meas.peak_rms_50ms_dbfs
    );
    assert!(ms_meas.true_peak_dbtp <= -1.0);

    // (b) MaxRms50msDbfs.
    let out_rms = apply_post_process(
        make_sine(12_000, 0.04),
        sr,
        &PostProcessConfig {
            trim_leading_silence: false,
            auto_trim_tail_db: None,
            tail_fade_out_ms: None,
            normalize: Some(NormalizeConfig {
                mode: NormalizeMode::MaxRms50msDbfs,
                target_lufs: None,
                target_dbfs: Some(-12.0),
                true_peak_ceiling_dbtp: Some(-1.0),
            }),
        },
    )
    .expect("rms50 norm");
    let r_meas = measure_loudness(&out_rms.as_slices(), sr).expect("measure");
    assert!(
        (r_meas.peak_rms_50ms_dbfs - (-12.0)).abs() < 0.25,
        "expected ~-12 dBFS, got {}",
        r_meas.peak_rms_50ms_dbfs
    );
    assert!(r_meas.true_peak_dbtp <= -1.0);

    // (c) IntegratedLufs (on 1.0 s steady clip).
    let out_int = apply_post_process(
        make_sine(48_000, 0.05),
        sr,
        &PostProcessConfig {
            trim_leading_silence: false,
            auto_trim_tail_db: None,
            tail_fade_out_ms: None,
            normalize: Some(NormalizeConfig {
                mode: NormalizeMode::IntegratedLufs,
                target_lufs: Some(-18.0),
                target_dbfs: None,
                true_peak_ceiling_dbtp: Some(-1.0),
            }),
        },
    )
    .expect("integrated norm");
    let i_meas = measure_loudness(&out_int.as_slices(), sr).expect("measure");
    assert!(
        (i_meas.integrated_lufs.unwrap() - (-18.0)).abs() < 0.25,
        "expected ~-18 LUFS, got {:?}",
        i_meas.integrated_lufs
    );
    assert!(i_meas.true_peak_dbtp <= -1.0);

    // (c2) IntegratedLufs fallback on very quiet ungated clip (e.g. -80 dBFS below BS.1770 -70 LUFS gate).
    let out_int_quiet = apply_post_process(
        make_sine(24_000, db_to_lin(-80.0)),
        sr,
        &PostProcessConfig {
            trim_leading_silence: false,
            auto_trim_tail_db: None,
            tail_fade_out_ms: None,
            normalize: Some(NormalizeConfig {
                mode: NormalizeMode::IntegratedLufs,
                target_lufs: Some(-14.0),
                target_dbfs: None,
                true_peak_ceiling_dbtp: Some(-1.0),
            }),
        },
    )
    .expect("integrated ungated fallback");
    assert!(out_int_quiet.applied_gain_db > 40.0);
    let iq_meas = measure_loudness(&out_int_quiet.as_slices(), sr).expect("measure");
    assert!(iq_meas.true_peak_dbtp <= -1.0);

    // (d) PeakDbtp.
    let out_peak = apply_post_process(
        make_sine(12_000, 0.1),
        sr,
        &PostProcessConfig {
            trim_leading_silence: false,
            auto_trim_tail_db: None,
            tail_fade_out_ms: None,
            normalize: Some(NormalizeConfig {
                mode: NormalizeMode::PeakDbtp,
                target_lufs: None,
                target_dbfs: Some(-3.0),
                true_peak_ceiling_dbtp: Some(-1.0),
            }),
        },
    )
    .expect("peak norm");
    let p_meas = measure_loudness(&out_peak.as_slices(), sr).expect("measure");
    assert!(
        (p_meas.true_peak_dbtp - (-3.0)).abs() < 0.1,
        "expected ~-3.0 dBTP, got {}",
        p_meas.true_peak_dbtp
    );
}

#[test]
fn post_process_true_peak_ceiling_strictly_clamps_high_crest_transient() {
    let sr = SampleRate::HZ_48000;
    let mut ch = vec![0.0f32; 24_000]; // 0.5 s
    // Single sharp impulse with inter-sample overshoot potential (alternating +/- peak).
    ch[1000] = 0.25;
    ch[1001] = 0.25;
    ch[1002] = -0.25;
    ch[1003] = 0.25;

    let out = apply_post_process(
        vec![ch],
        sr,
        &PostProcessConfig {
            trim_leading_silence: false,
            auto_trim_tail_db: None,
            tail_fade_out_ms: None,
            normalize: Some(NormalizeConfig {
                mode: NormalizeMode::MomentaryMaxLufs,
                target_lufs: Some(-6.0), // Would require > +30 dB without ceiling!
                target_dbfs: None,
                true_peak_ceiling_dbtp: Some(-1.0),
            }),
        },
    )
    .expect("ceiling clamp");

    let measured = measure_loudness(&out.as_slices(), sr).expect("measure");
    assert!(
        measured.true_peak_dbtp <= -1.0,
        "true peak {} dBTP exceeded strict -1.0 dBTP ceiling!",
        measured.true_peak_dbtp
    );
    assert!(
        measured.true_peak_dbtp > -1.05,
        "ceiling should clamp tightly near -1.0 dBTP, got {}",
        measured.true_peak_dbtp
    );
}

// ---------------------------------------------------------------------------
// 3. Exact PDC Latency Drain (23-sample exact delay AND real GameFeelMaster chain)
// ---------------------------------------------------------------------------

#[test]
fn pdc_latency_drain_aligns_t0_and_preserves_end_of_clip_exact_23_samples() {
    let reg = build_test_registry();
    let patch_json = json!({
        "schema_version": "2.0",
        "meta": { "name": "pdc_23", "category": "test" },
        "render": {
            "sample_rate": 48000,
            "channels": 1,
            "duration_s": 0.01, // 480 frames
            "seed": 1
        },
        "events": [
            { "id": "start", "time_s": 0.0, "target": "src", "velocity": 1.0 },
            // Frame 479 (very last sample of 480-frame clip) must NOT be truncated!
            { "id": "end", "time_s": 479.0 / 48000.0, "target": "src", "velocity": 0.5 }
        ],
        "nodes": {
            "src": { "type": "test.Impulse", "params": { "amp": 0.8 } },
            "lat": { "type": "test.FixedLatency23" }
        },
        "connections": [
            { "from": "src.out", "to": "lat.in" }
        ],
        "outputs": { "main": "lat.out" }
    })
    .to_string();
    let patch = parse_patch_json(&patch_json).expect("parse");

    let out =
        render_patch_with_registry(&patch, None, &reg, &RenderRequest::default()).expect("render");
    assert_eq!(out.pdc_total_latency_samples, 23);
    assert_eq!(out.main.frames(), 480);

    let ch = &out.main.channels[0];
    assert!(
        (ch[0] - 0.8).abs() < 1e-6,
        "t=0 impulse must align to sample 0 after PDC drain, got ch[0]={}",
        ch[0]
    );
    assert!(
        (ch[479] - 0.4).abs() < 1e-6,
        "end-of-clip impulse at sample 479 must not be truncated by PDC drain, got ch[479]={}",
        ch[479]
    );
    assert_eq!(out.main.original_peak_time_s, 0.0);
    assert_eq!(out.main.trimmed_peak_time_s, 0.0);
}

#[test]
fn pdc_latency_drain_aligns_game_feel_master_impulse_near_t0() {
    let reg = build_test_registry();
    let patch_json = json!({
        "schema_version": "2.0",
        "meta": { "name": "pdc_master", "category": "test" },
        "render": {
            "sample_rate": 48000,
            "channels": 2,
            "duration_s": 0.05,
            "seed": 7
        },
        "events": [
            { "id": "hit", "time_s": 0.0, "target": "src", "velocity": 1.0 }
        ],
        "nodes": {
            "src": { "type": "test.Impulse", "params": { "amp": 100.0 } },
            "master": {
                "type": "GameFeelMaster",
                "config": { "oversample_factor": 4, "lookahead_ms": 2.0 },
                "params": {
                    "mic_sensitivity_spl_db": 140.0,
                    "mic_overload": 0.0,
                    "transient_attack": 0.0,
                    "sub_punch_db": 0.0,
                    "true_peak_dbtp": -1.0
                }
            }
        },
        "connections": [
            { "from": "src.out", "to": "master.in" }
        ],
        "outputs": { "main": "master.out" }
    })
    .to_string();
    let patch = parse_patch_json(&patch_json).expect("parse");

    let out =
        render_patch_with_registry(&patch, None, &reg, &RenderRequest::default()).expect("render");
    assert!(
        out.pdc_total_latency_samples >= 96,
        "GameFeelMaster lookahead+oversampling latency should be >= 96 samples, got {}",
        out.pdc_total_latency_samples
    );
    // Without PDC drain, peak would sit at >= 2.0 ms; with PDC drain, peak sits right near t = 0!
    assert!(
        out.main.trimmed_peak_time_s < 0.0005,
        "impulse through GameFeelMaster should peak near t = 0 after PDC drain, got {} s",
        out.main.trimmed_peak_time_s
    );
}

// ---------------------------------------------------------------------------
// 4. Channel conversion: mono->stereo (-3.01 dB equal-power) and stereo->mono
// ---------------------------------------------------------------------------

#[test]
fn channel_conversion_mono_to_stereo_and_stereo_to_mono() {
    let reg = build_test_registry();

    // Mono output bus rendered to Stereo (channels: 2) -> -3.01 dB (1/sqrt(2)) on both L & R.
    let mono_to_stereo_json = json!({
        "schema_version": "2.0",
        "meta": { "name": "m2s", "category": "test" },
        "render": { "sample_rate": 48000, "channels": 2, "duration_s": 0.002, "seed": 1 },
        "events": [{ "id": "e0", "time_s": 0.0, "target": "src", "velocity": 1.0 }],
        "nodes": { "src": { "type": "test.Impulse", "params": { "amp": 1.0 } } },
        "connections": [],
        "outputs": { "main": "src.out" }
    })
    .to_string();
    let patch_m2s = parse_patch_json(&mono_to_stereo_json).expect("parse");
    let out_m2s = render_patch_with_registry(&patch_m2s, None, &reg, &RenderRequest::default())
        .expect("render m2s");
    assert_eq!(out_m2s.main.channel_count(), 2);
    let expected_pan = FRAC_1_SQRT_2 as f32;
    assert!((out_m2s.main.channels[0][0] - expected_pan).abs() < 1e-6);
    assert!((out_m2s.main.channels[1][0] - expected_pan).abs() < 1e-6);

    // Stereo output bus rendered to Mono (channels: 1) -> 0.5 * (L + R) = 0.5 * (0.6 + 0.2) = 0.4.
    let stereo_to_mono_json = json!({
        "schema_version": "2.0",
        "meta": { "name": "s2m", "category": "test" },
        "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.002, "seed": 1 },
        "nodes": {
            "src": { "type": "test.StereoConst", "params": { "left": 0.6, "right": 0.2 } }
        },
        "connections": [],
        "outputs": { "main": "src.out" }
    })
    .to_string();
    let patch_s2m = parse_patch_json(&stereo_to_mono_json).expect("parse");
    let out_s2m = render_patch_with_registry(&patch_s2m, None, &reg, &RenderRequest::default())
        .expect("render s2m");
    assert_eq!(out_s2m.main.channel_count(), 1);
    assert!((out_s2m.main.channels[0][0] - 0.4).abs() < 1e-6);
}

// ---------------------------------------------------------------------------
// 5. Error Exit Code Matrix & structured JSON formatter (Exits 3, 4, 5, 6)
// ---------------------------------------------------------------------------

#[test]
fn error_exit_codes_and_json_diagnostics() {
    let reg = build_test_registry();

    // --- Exit 3: Schema/bounds error ---
    let bad_schema_json = json!({
        "schema_version": "9.9",
        "meta": { "name": "bad", "category": "test" },
        "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.1 },
        "nodes": { "src": { "type": "test.Impulse" } },
        "connections": [],
        "outputs": { "main": "src.out" }
    })
    .to_string();
    let bad_schema_patch = parse_patch_json(&bad_schema_json).expect("parse");
    let err_schema = validate_patch_with_registry(
        &bad_schema_patch,
        &reg,
        &BTreeMap::new(),
        &ResourceLimits::default(),
    )
    .unwrap_err();
    assert_eq!(err_schema.exit_code(), ExitStatusCode::SchemaValidation);
    let j3 = error_to_json(&err_schema);
    assert_eq!(j3["status"], "error");
    assert_eq!(j3["exit_code"], 3);
    assert_eq!(j3["code"], "schema_validation");
    assert_eq!(j3["json_pointer"], "/schema_version");
    assert_eq!(j3["suggestion"], "2.0");

    // --- Exit 3: Unknown stem name -> JSON Pointer `/outputs/<stem>` + suggestion ---
    let valid_patch: Patch = parse_patch_json(&blast_impact_patch_json("pcm24")).expect("parse");
    let bad_stem_req = RenderRequest {
        stems: vec!["dri".to_string()], // typo for "dry"
        ..RenderRequest::default()
    };
    let err_stem = render_patch_with_registry(&valid_patch, None, &reg, &bad_stem_req).unwrap_err();
    assert_eq!(err_stem.exit_code(), ExitStatusCode::SchemaValidation);
    let j_stem = error_to_json(&err_stem);
    assert_eq!(j_stem["exit_code"], 3);
    assert_eq!(j_stem["json_pointer"], "/outputs/dri");
    assert_eq!(j_stem["suggestion"], "dry");

    // --- Exit 4: Graph topology error (cycle) ---
    let cycle_json = json!({
        "schema_version": "2.0",
        "meta": { "name": "cycle", "category": "test" },
        "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.1 },
        "nodes": {
            "a": { "type": "utility.Filter" },
            "b": { "type": "utility.Filter" }
        },
        "connections": [
            { "from": "a.out", "to": "b.in" },
            { "from": "b.out", "to": "a.in" }
        ],
        "outputs": { "main": "b.out" }
    })
    .to_string();
    let cycle_patch = parse_patch_json(&cycle_json).expect("parse");
    let err_topo = render_patch_with_registry(&cycle_patch, None, &reg, &RenderRequest::default())
        .unwrap_err();
    assert_eq!(err_topo.exit_code(), ExitStatusCode::GraphTopology);
    let j4 = error_to_json(&err_topo);
    assert_eq!(j4["exit_code"], 4);
    assert_eq!(j4["code"], "graph_topology");

    // --- Exit 5: Numerical instability (exact node_id & sample_index) ---
    let nan_json = json!({
        "schema_version": "2.0",
        "meta": { "name": "nan_case", "category": "test" },
        "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.01 },
        "nodes": {
            "exploding_node": {
                "type": "test.NaNInjector",
                "config": { "trigger_sample": 137 }
            }
        },
        "connections": [],
        "outputs": { "main": "exploding_node.out" }
    })
    .to_string();
    let nan_patch = parse_patch_json(&nan_json).expect("parse");
    let err_nan =
        render_patch_with_registry(&nan_patch, None, &reg, &RenderRequest::default()).unwrap_err();
    assert_eq!(err_nan.exit_code(), ExitStatusCode::NumericalInstability);
    match &err_nan {
        EngineError::NumericalInstability {
            node_id,
            sample_index,
        } => {
            assert_eq!(node_id, "exploding_node");
            assert_eq!(*sample_index, 137);
        }
        other => panic!("expected NumericalInstability, got {other:?}"),
    }
    let j5 = error_to_json(&err_nan);
    assert_eq!(j5["status"], "error");
    assert_eq!(j5["exit_code"], 5);
    assert_eq!(j5["code"], "numerical_instability");
    assert_eq!(j5["node_id"], "exploding_node");
    assert_eq!(j5["sample_index"], 137);

    // --- Exit 6: ResourceLimits exceeded (duration_s and sample_rate) ---
    let strict_limits = ResourceLimits {
        max_duration_s: 0.25,
        max_sample_rate: 48_000,
        ..ResourceLimits::default()
    };
    let err_dur =
        validate_patch_with_registry(&valid_patch, &reg, &BTreeMap::new(), &strict_limits)
            .unwrap_err();
    assert_eq!(err_dur.exit_code(), ExitStatusCode::ResourceLimitExceeded);
    let j6 = error_to_json(&err_dur);
    assert_eq!(j6["exit_code"], 6);
    assert_eq!(j6["code"], "resource_limit_exceeded");

    let mut high_sr_patch = valid_patch.clone();
    high_sr_patch.render.duration_s = 0.1;
    high_sr_patch.render.sample_rate = 96_000;
    let err_sr = render_patch_with_registry(
        &high_sr_patch,
        None,
        &reg,
        &RenderRequest {
            limits: strict_limits.clone(),
            ..RenderRequest::default()
        },
    )
    .unwrap_err();
    assert_eq!(err_sr.exit_code(), ExitStatusCode::ResourceLimitExceeded);

    // Exact boundary values (`duration_s == max_duration_s`, `sample_rate == max_sample_rate`) must pass.
    let mut boundary_patch = valid_patch.clone();
    boundary_patch.render.duration_s = strict_limits.max_duration_s;
    boundary_patch.render.sample_rate = strict_limits.max_sample_rate;
    let boundary_report =
        validate_patch_with_registry(&boundary_patch, &reg, &BTreeMap::new(), &strict_limits)
            .expect("exact resource limit boundary must be accepted");
    assert_eq!(boundary_report.status, "ok");

    // --- Exit 3: Expression error JSON shape ---
    let bad_expr_err = EngineError::Graph(GraphError::Expression {
        json_pointer: "/nodes/master/params/sub_punch_db".to_string(),
        message: "unknown macro `macros.missing`".to_string(),
    });
    assert_eq!(bad_expr_err.exit_code(), ExitStatusCode::SchemaValidation);
    let j_expr = error_to_json(&bad_expr_err);
    assert_eq!(j_expr["exit_code"], 3);
    assert_eq!(j_expr["code"], "expression_error");
    assert_eq!(j_expr["json_pointer"], "/nodes/master/params/sub_punch_db");

    // --- Exit 1: IO error JSON shape ---
    let io_err = EngineError::Io(physfx_io::IoError::InvalidInput("bad wav".to_string()));
    assert_eq!(io_err.exit_code(), ExitStatusCode::IoOrRuntime);
    let j_io = error_to_json(&io_err);
    assert_eq!(j_io["exit_code"], 1);
    assert_eq!(j_io["code"], "io_error");
}

// ---------------------------------------------------------------------------
// 6. Convenience `validate_patch` / `render_patch` wrappers delegate cleanly to default_registry
// ---------------------------------------------------------------------------

#[test]
fn default_registry_convenience_wrappers_respect_resource_limits_and_delegate() {
    let valid_patch: Patch = parse_patch_json(&blast_impact_patch_json("pcm24")).expect("parse");

    // Resource limit check fires cleanly even before registry lookup.
    let tiny_limits = ResourceLimits {
        max_duration_s: 0.1,
        ..ResourceLimits::default()
    };
    assert_eq!(
        validate_patch(&valid_patch, &BTreeMap::new(), &tiny_limits)
            .unwrap_err()
            .exit_code(),
        ExitStatusCode::ResourceLimitExceeded
    );
    assert_eq!(
        render_patch(
            &valid_patch,
            None,
            &RenderRequest {
                limits: tiny_limits,
                ..RenderRequest::default()
            }
        )
        .unwrap_err()
        .exit_code(),
        ExitStatusCode::ResourceLimitExceeded
    );
}

// ---------------------------------------------------------------------------
// 7. Bit-identical determinism across repeated renders & WAV writes (PCM16 TPDF + PCM24)
// ---------------------------------------------------------------------------

#[test]
fn repeated_renders_and_wav_exports_are_bit_identical() {
    let reg = build_test_registry();
    let dir = unique_temp_dir("determinism");

    for bit_depth in ["pcm16", "pcm24", "f32"] {
        let raw = blast_impact_patch_json(bit_depth);
        let patch: Patch = parse_patch_json(&raw).expect("parse");
        let req = RenderRequest {
            stems: vec!["dry".to_string(), "tail".to_string()],
            analyze: true,
            ..RenderRequest::default()
        };

        let mut run1 =
            render_patch_with_registry(&patch, Some(raw.as_bytes()), &reg, &req).expect("run 1");
        let mut run2 =
            render_patch_with_registry(&patch, Some(raw.as_bytes()), &reg, &req).expect("run 2");

        assert_eq!(run1.patch_sha256, run2.patch_sha256);
        assert_eq!(run1.main.channels, run2.main.channels);
        assert_eq!(
            run1.main.applied_gain_db.to_bits(),
            run2.main.applied_gain_db.to_bits()
        );
        assert_eq!(run1.stems, run2.stems);

        let p1 = dir.join(format!("det_{bit_depth}_1.wav"));
        let p2 = dir.join(format!("det_{bit_depth}_2.wav"));
        let w1 = write_render_outputs(&patch, &mut run1, &p1).expect("write 1");
        let w2 = write_render_outputs(&patch, &mut run2, &p2).expect("write 2");

        assert_eq!(
            std::fs::read(&w1.main_path).expect("read 1"),
            std::fs::read(&w2.main_path).expect("read 2"),
            "WAV bytes must be bit-identical for {bit_depth}"
        );
        assert_eq!(
            std::fs::read(w1.stem_paths.get("dry").unwrap()).expect("read dry 1"),
            std::fs::read(w2.stem_paths.get("dry").unwrap()).expect("read dry 2"),
            "dry stem WAV bytes must be bit-identical for {bit_depth}"
        );
        assert_eq!(
            std::fs::read(w1.stem_paths.get("tail").unwrap()).expect("read tail 1"),
            std::fs::read(w2.stem_paths.get("tail").unwrap()).expect("read tail 2"),
            "tail stem WAV bytes must be bit-identical for {bit_depth}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
