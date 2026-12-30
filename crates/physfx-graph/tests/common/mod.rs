#![allow(dead_code)]

use std::collections::BTreeMap;

use physfx_core::dsp::DelayLine64;
use physfx_core::node::{DspError, DspNode, PeriodicSource, PrepareContext, ProcessContext};
use physfx_core::signal::{
    AudioSlice, AudioSliceMut, NodeCategory, NodeDescriptor, PortDirection, PortSpec, PortType,
    SignalDomain,
};
use physfx_graph::{GraphError, NodeFactory, NodeRegistry, NodeSchemaInfo, ParamSpecMeta};
use serde_json::{Value, json};

// ============================================================================
// 1. ImpulseSource: emits an impulse of `velocity * gain` on each BlockEvent
// ============================================================================

static IMPULSE_PORTS: &[PortSpec] = &[
    PortSpec {
        name: "trig",
        port_type: PortType::EventTrigger,
        direction: PortDirection::Input,
        domain: SignalDomain::Event,
    },
    PortSpec {
        name: "out",
        port_type: PortType::AudioMono,
        direction: PortDirection::Output,
        domain: SignalDomain::PressurePa,
    },
];

static IMPULSE_DESC: NodeDescriptor = NodeDescriptor {
    type_name: "MockImpulseSource",
    category: NodeCategory::Utility,
    summary: "Emits sample-accurate impulses on event triggers (or sample 0 when auto_fire=true).",
    ports: IMPULSE_PORTS,
};

static IMPULSE_PARAMS: &[ParamSpecMeta] = &[ParamSpecMeta {
    name: "gain",
    min: 0.0,
    max: 100.0,
    default: 1.0,
    unit: "Pa",
    description: "Impulse amplitude scale",
}];

struct MockImpulseSource {
    auto_fire: bool,
    fired: bool,
    gain: f64,
    latency: usize,
    delay: DelayLine64,
}

impl DspNode for MockImpulseSource {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &IMPULSE_DESC
    }

    fn prepare(&mut self, _ctx: &PrepareContext) -> Result<(), DspError> {
        self.fired = false;
        self.delay = DelayLine64::new(self.latency.max(1));
        Ok(())
    }

    fn reset(&mut self) {
        self.fired = false;
        self.delay.reset();
    }

    fn latency_samples(&self) -> usize {
        self.latency
    }

    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let out = ctx.audio_out[0]
            .as_mono_mut()
            .ok_or(DspError::PortMismatch {
                node: "MockImpulseSource",
            })?;
        for (i, sample) in out.iter_mut().enumerate().take(ctx.block_frames) {
            let mut val = 0.0f64;
            if self.auto_fire && !self.fired && ctx.sample_cursor + i as u64 == 0 {
                val += self.gain;
                self.fired = true;
            }
            for ev in ctx.events {
                if ev.sample_offset == i {
                    val += ev.payload.velocity * self.gain;
                }
            }
            if self.latency > 0 {
                self.delay.push(val);
                *sample = self.delay.read_int(self.latency) as f32;
            } else {
                *sample = val as f32;
            }
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "gain" => Some(0),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        match id {
            0 => {
                self.gain = value;
                Ok(())
            }
            _ => Err(DspError::UnknownParam("unknown")),
        }
    }
}

pub struct MockImpulseFactory;

impl NodeFactory for MockImpulseFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &IMPULSE_DESC,
            config_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "auto_fire": { "type": "boolean" },
                    "latency_samples": { "type": "integer", "minimum": 0 }
                }
            }),
            params: IMPULSE_PARAMS,
        }
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let auto_fire = config
            .get("auto_fire")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let latency = config
            .get("latency_samples")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let gain = resolved_params.get("gain").copied().unwrap_or(1.0);
        Ok(Box::new(MockImpulseSource {
            auto_fire,
            fired: false,
            gain,
            latency,
            delay: DelayLine64::new(latency.max(1)),
        }))
    }
}

// ============================================================================
// 2. LatencyFxNode: mono audio processor with configurable latency + gain param
// ============================================================================

static LATENCY_FX_PORTS: &[PortSpec] = &[
    PortSpec {
        name: "in",
        port_type: PortType::AudioMono,
        direction: PortDirection::Input,
        domain: SignalDomain::PressurePa,
    },
    PortSpec {
        name: "out",
        port_type: PortType::AudioMono,
        direction: PortDirection::Output,
        domain: SignalDomain::PressurePa,
    },
];

static LATENCY_FX_DESC: NodeDescriptor = NodeDescriptor {
    type_name: "MockLatencyFx",
    category: NodeCategory::Utility,
    summary: "Mono processor introducing exact configurable latency samples (simulates oversampler/lookahead).",
    ports: LATENCY_FX_PORTS,
};

static LATENCY_FX_PARAMS: &[ParamSpecMeta] = &[
    ParamSpecMeta {
        name: "gain",
        min: 0.0,
        max: 10.0,
        default: 1.0,
        unit: "linear",
        description: "Output gain multiplier",
    },
    ParamSpecMeta {
        name: "bias",
        min: -10.0,
        max: 10.0,
        default: 0.0,
        unit: "Pa",
        description: "DC offset bias",
    },
];

struct MockLatencyFx {
    latency: usize,
    delay: DelayLine64,
    gain: f64,
    bias: f64,
}

impl DspNode for MockLatencyFx {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &LATENCY_FX_DESC
    }

    fn prepare(&mut self, _ctx: &PrepareContext) -> Result<(), DspError> {
        self.delay = DelayLine64::new(self.latency.max(1));
        Ok(())
    }

    fn reset(&mut self) {
        self.delay.reset();
    }

    fn latency_samples(&self) -> usize {
        self.latency
    }

    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let inp = ctx.audio_in[0].as_mono().ok_or(DspError::PortMismatch {
            node: "MockLatencyFx",
        })?;
        let out = ctx.audio_out[0]
            .as_mono_mut()
            .ok_or(DspError::PortMismatch {
                node: "MockLatencyFx",
            })?;
        for (d, &s) in out.iter_mut().zip(inp.iter()) {
            let delayed = if self.latency > 0 {
                self.delay.push(s as f64);
                self.delay.read_int(self.latency)
            } else {
                s as f64
            };
            *d = (delayed * self.gain + self.bias) as f32;
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "gain" => Some(0),
            "bias" => Some(1),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        match id {
            0 => {
                self.gain = value;
                Ok(())
            }
            1 => {
                self.bias = value;
                Ok(())
            }
            _ => Err(DspError::UnknownParam("unknown")),
        }
    }
}

pub struct MockLatencyFxFactory;

impl NodeFactory for MockLatencyFxFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &LATENCY_FX_DESC,
            config_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["latency_samples"],
                "properties": {
                    "latency_samples": { "type": "integer", "minimum": 0 },
                    "mode": { "type": "string" }
                }
            }),
            params: LATENCY_FX_PARAMS,
        }
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let latency = config
            .get("latency_samples")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let gain = resolved_params.get("gain").copied().unwrap_or(1.0);
        let bias = resolved_params.get("bias").copied().unwrap_or(0.0);
        Ok(Box::new(MockLatencyFx {
            latency,
            delay: DelayLine64::new(latency.max(1)),
            gain,
            bias,
        }))
    }
}

// ============================================================================
// 3. StereoBusNode: Stereo input -> Stereo output (for fan-in & upmix tests)
// ============================================================================

static STEREO_BUS_PORTS: &[PortSpec] = &[
    PortSpec {
        name: "in",
        port_type: PortType::AudioStereo,
        direction: PortDirection::Input,
        domain: SignalDomain::PressurePa,
    },
    PortSpec {
        name: "out",
        port_type: PortType::AudioStereo,
        direction: PortDirection::Output,
        domain: SignalDomain::PressurePa,
    },
];

static STEREO_BUS_DESC: NodeDescriptor = NodeDescriptor {
    type_name: "MockStereoBus",
    category: NodeCategory::Utility,
    summary: "Stereo summing bus passing input to output scaled by gain.",
    ports: STEREO_BUS_PORTS,
};

static STEREO_BUS_PARAMS: &[ParamSpecMeta] = &[ParamSpecMeta {
    name: "gain",
    min: 0.0,
    max: 10.0,
    default: 1.0,
    unit: "linear",
    description: "Bus output gain",
}];

struct MockStereoBus {
    gain: f64,
    latency: usize,
    delay_l: DelayLine64,
    delay_r: DelayLine64,
}

impl DspNode for MockStereoBus {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &STEREO_BUS_DESC
    }

    fn prepare(&mut self, _ctx: &PrepareContext) -> Result<(), DspError> {
        self.delay_l = DelayLine64::new(self.latency.max(1));
        self.delay_r = DelayLine64::new(self.latency.max(1));
        Ok(())
    }

    fn reset(&mut self) {
        self.delay_l.reset();
        self.delay_r.reset();
    }

    fn latency_samples(&self) -> usize {
        self.latency
    }

    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let AudioSlice::Stereo(in_l, in_r) = ctx.audio_in[0] else {
            return Err(DspError::PortMismatch {
                node: "MockStereoBus",
            });
        };
        let AudioSliceMut::Stereo(out_l, out_r) = &mut ctx.audio_out[0] else {
            return Err(DspError::PortMismatch {
                node: "MockStereoBus",
            });
        };
        for ((dl, dr), (&sl, &sr)) in out_l
            .iter_mut()
            .zip(out_r.iter_mut())
            .zip(in_l.iter().zip(in_r.iter()))
        {
            if self.latency > 0 {
                self.delay_l.push(sl as f64);
                self.delay_r.push(sr as f64);
                *dl = (self.delay_l.read_int(self.latency) * self.gain) as f32;
                *dr = (self.delay_r.read_int(self.latency) * self.gain) as f32;
            } else {
                *dl = (sl as f64 * self.gain) as f32;
                *dr = (sr as f64 * self.gain) as f32;
            }
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "gain" => Some(0),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        match id {
            0 => {
                self.gain = value;
                Ok(())
            }
            _ => Err(DspError::UnknownParam("unknown")),
        }
    }
}

pub struct MockStereoBusFactory;

impl NodeFactory for MockStereoBusFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &STEREO_BUS_DESC,
            config_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "latency_samples": { "type": "integer", "minimum": 0 }
                }
            }),
            params: STEREO_BUS_PARAMS,
        }
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let latency = config
            .get("latency_samples")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let gain = resolved_params.get("gain").copied().unwrap_or(1.0);
        Ok(Box::new(MockStereoBus {
            gain,
            latency,
            delay_l: DelayLine64::new(latency.max(1)),
            delay_r: DelayLine64::new(latency.max(1)),
        }))
    }
}

// ============================================================================
// 4. ControlGenNode & ControlPassNode (ControlRate testing)
// ============================================================================

static CTRL_GEN_PORTS: &[PortSpec] = &[PortSpec {
    name: "out",
    port_type: PortType::ControlRate,
    direction: PortDirection::Output,
    domain: SignalDomain::Control,
}];

static CTRL_GEN_DESC: NodeDescriptor = NodeDescriptor {
    type_name: "MockControlGen",
    category: NodeCategory::Utility,
    summary: "Emits a constant or ramp ControlRate signal.",
    ports: CTRL_GEN_PORTS,
};

static CTRL_GEN_PARAMS: &[ParamSpecMeta] = &[ParamSpecMeta {
    name: "value",
    min: -100.0,
    max: 100.0,
    default: 1.0,
    unit: "unitless",
    description: "Control output value",
}];

struct MockControlGen {
    value: f64,
    emit_nan_at: Option<u64>,
}

impl DspNode for MockControlGen {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &CTRL_GEN_DESC
    }

    fn prepare(&mut self, _ctx: &PrepareContext) -> Result<(), DspError> {
        Ok(())
    }

    fn reset(&mut self) {}

    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        for (i, s) in ctx.control_out[0].iter_mut().enumerate() {
            if self.emit_nan_at == Some(ctx.sample_cursor + i as u64) {
                *s = f64::NAN;
            } else {
                *s = self.value;
            }
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        (name == "value").then_some(0)
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        if id == 0 {
            self.value = value;
            Ok(())
        } else {
            Err(DspError::UnknownParam("unknown"))
        }
    }
}

pub struct MockControlGenFactory;

impl NodeFactory for MockControlGenFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &CTRL_GEN_DESC,
            config_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "emit_nan_at": { "type": "integer", "minimum": 0 }
                }
            }),
            params: CTRL_GEN_PARAMS,
        }
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let emit_nan_at = config.get("emit_nan_at").and_then(Value::as_u64);
        let value = resolved_params.get("value").copied().unwrap_or(1.0);
        Ok(Box::new(MockControlGen { value, emit_nan_at }))
    }
}

static CTRL_SCALE_PORTS: &[PortSpec] = &[
    PortSpec {
        name: "in",
        port_type: PortType::ControlRate,
        direction: PortDirection::Input,
        domain: SignalDomain::Control,
    },
    PortSpec {
        name: "out",
        port_type: PortType::ControlRate,
        direction: PortDirection::Output,
        domain: SignalDomain::Control,
    },
];

static CTRL_SCALE_DESC: NodeDescriptor = NodeDescriptor {
    type_name: "MockControlScale",
    category: NodeCategory::Utility,
    summary: "Scales a single ControlRate input by factor.",
    ports: CTRL_SCALE_PORTS,
};

static CTRL_SCALE_PARAMS: &[ParamSpecMeta] = &[ParamSpecMeta {
    name: "factor",
    min: -100.0,
    max: 100.0,
    default: 1.0,
    unit: "unitless",
    description: "Control scaling factor",
}];

struct MockControlScale {
    factor: f64,
}

impl DspNode for MockControlScale {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &CTRL_SCALE_DESC
    }

    fn prepare(&mut self, _ctx: &PrepareContext) -> Result<(), DspError> {
        Ok(())
    }

    fn reset(&mut self) {}

    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        for (o, &i) in ctx.control_out[0].iter_mut().zip(ctx.control_in[0].iter()) {
            *o = i * self.factor;
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        (name == "factor").then_some(0)
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        if id == 0 {
            self.factor = value;
            Ok(())
        } else {
            Err(DspError::UnknownParam("unknown"))
        }
    }
}

pub struct MockControlScaleFactory;

impl NodeFactory for MockControlScaleFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &CTRL_SCALE_DESC,
            config_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }),
            params: CTRL_SCALE_PARAMS,
        }
    }

    fn instantiate(
        &self,
        _config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        Ok(Box::new(MockControlScale {
            factor: resolved_params.get("factor").copied().unwrap_or(1.0),
        }))
    }
}

// ============================================================================
// 5. EventEmitterMock (for testing EventTrigger <-> Audio* mismatch)
// ============================================================================

static EVENT_EMITTER_PORTS: &[PortSpec] = &[PortSpec {
    name: "trig_out",
    port_type: PortType::EventTrigger,
    direction: PortDirection::Output,
    domain: SignalDomain::Event,
}];

static EVENT_EMITTER_DESC: NodeDescriptor = NodeDescriptor {
    type_name: "MockEventEmitter",
    category: NodeCategory::Utility,
    summary: "Emits EventTrigger signals for port compatibility validation tests.",
    ports: EVENT_EMITTER_PORTS,
};

struct MockEventEmitter;

impl DspNode for MockEventEmitter {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &EVENT_EMITTER_DESC
    }
    fn prepare(&mut self, _ctx: &PrepareContext) -> Result<(), DspError> {
        Ok(())
    }
    fn reset(&mut self) {}
    fn process(&mut self, _ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        Ok(())
    }
}

pub struct MockEventEmitterFactory;

impl NodeFactory for MockEventEmitterFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &EVENT_EMITTER_DESC,
            config_schema: json!({ "type": "object", "additionalProperties": false, "properties": {} }),
            params: &[],
        }
    }

    fn instantiate(
        &self,
        _config: &BTreeMap<String, Value>,
        _resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        Ok(Box::new(MockEventEmitter))
    }
}

// ============================================================================
// 6. NanInjectorNode & PeriodicMockNode
// ============================================================================

static NAN_INJECTOR_PORTS: &[PortSpec] = &[
    PortSpec {
        name: "in",
        port_type: PortType::AudioStereo,
        direction: PortDirection::Input,
        domain: SignalDomain::PressurePa,
    },
    PortSpec {
        name: "out",
        port_type: PortType::AudioStereo,
        direction: PortDirection::Output,
        domain: SignalDomain::PressurePa,
    },
];

static NAN_INJECTOR_DESC: NodeDescriptor = NodeDescriptor {
    type_name: "MockNanInjector",
    category: NodeCategory::Utility,
    summary: "Injects NaN or +Inf at an exact global sample index for instability guard testing.",
    ports: NAN_INJECTOR_PORTS,
};

struct MockNanInjector {
    sample_index: u64,
    right_channel: bool,
    use_inf: bool,
}

impl DspNode for MockNanInjector {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &NAN_INJECTOR_DESC
    }
    fn prepare(&mut self, _ctx: &PrepareContext) -> Result<(), DspError> {
        Ok(())
    }
    fn reset(&mut self) {}
    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let AudioSlice::Stereo(in_l, in_r) = ctx.audio_in[0] else {
            return Err(DspError::PortMismatch {
                node: "MockNanInjector",
            });
        };
        let AudioSliceMut::Stereo(out_l, out_r) = &mut ctx.audio_out[0] else {
            return Err(DspError::PortMismatch {
                node: "MockNanInjector",
            });
        };
        out_l.copy_from_slice(in_l);
        out_r.copy_from_slice(in_r);

        let block_end = ctx.sample_cursor + ctx.block_frames as u64;
        if self.sample_index >= ctx.sample_cursor && self.sample_index < block_end {
            let off = (self.sample_index - ctx.sample_cursor) as usize;
            let bad = if self.use_inf {
                f32::INFINITY
            } else {
                f32::NAN
            };
            if self.right_channel {
                out_r[off] = bad;
            } else {
                out_l[off] = bad;
            }
        }
        Ok(())
    }
}

pub struct MockNanInjectorFactory;

impl NodeFactory for MockNanInjectorFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &NAN_INJECTOR_DESC,
            config_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["sample_index"],
                "properties": {
                    "sample_index": { "type": "integer", "minimum": 0 },
                    "right_channel": { "type": "boolean" },
                    "use_inf": { "type": "boolean" }
                }
            }),
            params: &[],
        }
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        _resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let sample_index = config
            .get("sample_index")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let right_channel = config
            .get("right_channel")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let use_inf = config
            .get("use_inf")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Ok(Box::new(MockNanInjector {
            sample_index,
            right_channel,
            use_inf,
        }))
    }
}

static PERIODIC_PORTS: &[PortSpec] = &[PortSpec {
    name: "out",
    port_type: PortType::AudioMono,
    direction: PortDirection::Output,
    domain: SignalDomain::PressurePa,
}];

static PERIODIC_DESC: NodeDescriptor = NodeDescriptor {
    type_name: "MockPeriodic",
    category: NodeCategory::EnginesRotors,
    summary: "Periodic mock source exposing fundamental_period_s.",
    ports: PERIODIC_PORTS,
};

static PERIODIC_PARAMS: &[ParamSpecMeta] = &[ParamSpecMeta {
    name: "freq_hz",
    min: 1.0,
    max: 10000.0,
    default: 100.0,
    unit: "Hz",
    description: "Fundamental frequency",
}];

struct MockPeriodic {
    freq_hz: f64,
}

impl PeriodicSource for MockPeriodic {
    fn fundamental_period_s(&self) -> Option<f64> {
        Some(1.0 / self.freq_hz)
    }
}

impl DspNode for MockPeriodic {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &PERIODIC_DESC
    }
    fn prepare(&mut self, _ctx: &PrepareContext) -> Result<(), DspError> {
        Ok(())
    }
    fn reset(&mut self) {}
    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let out = ctx.audio_out[0].as_mono_mut().unwrap();
        out.fill(self.freq_hz as f32);
        Ok(())
    }
    fn param_id(&self, name: &str) -> Option<usize> {
        (name == "freq_hz").then_some(0)
    }
    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        if id == 0 {
            self.freq_hz = value;
            Ok(())
        } else {
            Err(DspError::UnknownParam("unknown"))
        }
    }
    fn as_periodic(&self) -> Option<&dyn PeriodicSource> {
        Some(self)
    }
}

pub struct MockPeriodicFactory;

impl NodeFactory for MockPeriodicFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &PERIODIC_DESC,
            config_schema: json!({ "type": "object", "additionalProperties": false, "properties": {} }),
            params: PERIODIC_PARAMS,
        }
    }
    fn instantiate(
        &self,
        _config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        Ok(Box::new(MockPeriodic {
            freq_hz: resolved_params.get("freq_hz").copied().unwrap_or(100.0),
        }))
    }
}

/// Builds a test [`NodeRegistry`] containing all mock nodes.
pub fn mock_registry() -> NodeRegistry {
    let mut reg = NodeRegistry::new();
    reg.register(MockImpulseFactory)
        .register(MockLatencyFxFactory)
        .register(MockStereoBusFactory)
        .register(MockControlGenFactory)
        .register(MockControlScaleFactory)
        .register(MockEventEmitterFactory)
        .register(MockNanInjectorFactory)
        .register(MockPeriodicFactory);
    reg
}
