//! Deterministic seeded noise source (`utility.Noise`).
//!
//! Supports `White`, `Pink` (Paul Kellet's refined 7-stage filter), `Brown` (sample-rate
//! normalized leaky integrator), and `Velvet` (deterministic sparse velvet-noise grid).

use physfx_core::math::{TAU, exp, floor, flush_denormal_f64, sqrt};
use physfx_core::prelude::{
    AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, NodeRng, OnePoleSmoother,
    PortDirection, PortSpec, PortType, PrepareContext, ProcessContext, SampleRate, SignalDomain,
    validate_block_finite,
};
use serde::{Deserialize, Serialize};

use crate::meta::{ParamMeta, validate_range};

/// Static port table for [`Noise`].
pub const NOISE_PORTS: &[PortSpec] = &[PortSpec {
    name: "out",
    port_type: PortType::AudioMono,
    direction: PortDirection::Output,
    domain: SignalDomain::PressurePa,
}];

/// Static descriptor for [`Noise`].
pub const NOISE_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "utility.Noise",
    category: NodeCategory::Utility,
    summary: "Deterministic seeded noise generator (White, Pink, Brown, Velvet) in calibrated Pa",
    ports: NOISE_PORTS,
};

/// Parameter metadata table for [`Noise`].
pub const NOISE_PARAMS: &[ParamMeta] = &[
    ParamMeta {
        name: "density_hz",
        default: 2000.0,
        min: 1.0,
        max: 48000.0,
        unit: "Hz",
        description: "Average impulse density in Hz for Velvet noise color",
    },
    ParamMeta {
        name: "amplitude_pa",
        default: 1.0,
        min: 0.0,
        max: 100000.0,
        unit: "Pa",
        description: "Output acoustic pressure scale in Pascals (default 1.0 Pa)",
    },
];

const PARAM_DENSITY_HZ: usize = 0;
const PARAM_AMPLITUDE_PA: usize = 1;

/// Spectral color / distribution mode for [`Noise`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NoiseColor {
    #[default]
    White,
    Pink,
    Brown,
    Velvet,
}

/// Init-time structural configuration for [`Noise`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NoiseConfig {
    pub color: NoiseColor,
}

impl Default for NoiseConfig {
    fn default() -> Self {
        Self {
            color: NoiseColor::White,
        }
    }
}

/// Real-time modulatable parameters for [`Noise`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NoiseParams {
    pub density_hz: f64,
    pub amplitude_pa: f64,
}

impl Default for NoiseParams {
    fn default() -> Self {
        Self {
            density_hz: 2000.0,
            amplitude_pa: 1.0,
        }
    }
}

impl NoiseParams {
    fn validate(&self) -> Result<(), DspError> {
        validate_range("density_hz", self.density_hz, 1.0, 48000.0)?;
        validate_range("amplitude_pa", self.amplitude_pa, 0.0, 100000.0)?;
        Ok(())
    }
}

/// Deterministic seeded noise generator (`utility.Noise`).
#[derive(Clone, Debug)]
pub struct Noise {
    config: NoiseConfig,
    params: NoiseParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    initial_rng: NodeRng,
    rng: NodeRng,
    amp_smooth: OnePoleSmoother,

    // Paul Kellet pink filter state
    b0: f64,
    b1: f64,
    b2: f64,
    b3: f64,
    b4: f64,
    b5: f64,
    b6: f64,

    // Brown leaky integrator state
    brown: f64,
    brown_leak: f64,
    brown_gain: f64,

    // Velvet noise deterministic grid state
    velvet_sample_idx: u64,
    velvet_cell_end: f64,
    velvet_pulse_idx: u64,
    velvet_pulse_sign: f64,
}

impl Noise {
    pub fn new(config: NoiseConfig, params: NoiseParams) -> Result<Self, DspError> {
        params.validate()?;
        let sr = SampleRate::HZ_48000;
        let rng = NodeRng::for_node(0, "utility.Noise", 0);
        let mut node = Self {
            amp_smooth: OnePoleSmoother::new(params.amplitude_pa, 2.0, sr),
            initial_rng: rng.clone(),
            rng,
            config,
            params,
            sample_rate: sr,
            max_block_size: 0,
            b0: 0.0,
            b1: 0.0,
            b2: 0.0,
            b3: 0.0,
            b4: 0.0,
            b5: 0.0,
            b6: 0.0,
            brown: 0.0,
            brown_leak: 0.9987,
            brown_gain: 0.051,
            velvet_sample_idx: 0,
            velvet_cell_end: 0.0,
            velvet_pulse_idx: 0,
            velvet_pulse_sign: 1.0,
        };
        node.update_brown_coeffs(sr);
        node.schedule_velvet_cell(0.0);
        Ok(node)
    }

    pub fn config(&self) -> &NoiseConfig {
        &self.config
    }

    pub fn params(&self) -> &NoiseParams {
        &self.params
    }

    pub fn params_meta() -> &'static [ParamMeta] {
        NOISE_PARAMS
    }

    fn update_brown_coeffs(&mut self, sr: SampleRate) {
        let leak = exp(-TAU * 10.0 / sr.as_f64());
        self.brown_leak = leak;
        self.brown_gain = sqrt((1.0 - leak * leak).max(1.0e-12));
    }

    #[inline]
    fn schedule_velvet_cell(&mut self, cell_start: f64) {
        let grid_len = (self.sample_rate.as_f64() / self.params.density_hz).max(1.0);
        let offset = floor(self.rng.next_f64() * grid_len);
        self.velvet_pulse_idx = (cell_start + offset) as u64;
        self.velvet_pulse_sign = if (self.rng.next_u32() & 1) == 0 {
            1.0
        } else {
            -1.0
        };
        self.velvet_cell_end = cell_start + grid_len;
    }

    #[inline]
    fn next_raw_sample(&mut self) -> f64 {
        match self.config.color {
            NoiseColor::White => self.rng.next_bipolar_f64(),
            NoiseColor::Pink => {
                let w = self.rng.next_bipolar_f64();
                self.b0 = flush_denormal_f64(0.99886 * self.b0 + w * 0.0555179);
                self.b1 = flush_denormal_f64(0.99332 * self.b1 + w * 0.0750759);
                self.b2 = flush_denormal_f64(0.96900 * self.b2 + w * 0.1538520);
                self.b3 = flush_denormal_f64(0.86650 * self.b3 + w * 0.3104856);
                self.b4 = flush_denormal_f64(0.55000 * self.b4 + w * 0.5329522);
                self.b5 = flush_denormal_f64(-0.7616 * self.b5 - w * 0.0168980);
                let out = (self.b0
                    + self.b1
                    + self.b2
                    + self.b3
                    + self.b4
                    + self.b5
                    + self.b6
                    + w * 0.5362)
                    * 0.11;
                self.b6 = flush_denormal_f64(w * 0.115926);
                out
            }
            NoiseColor::Brown => {
                let w = self.rng.next_bipolar_f64();
                self.brown = flush_denormal_f64(self.brown_leak * self.brown + self.brown_gain * w);
                self.brown
            }
            NoiseColor::Velvet => {
                let idx = self.velvet_sample_idx;
                let out = if idx == self.velvet_pulse_idx {
                    self.velvet_pulse_sign
                } else {
                    0.0
                };
                self.velvet_sample_idx = idx + 1;
                if (self.velvet_sample_idx as f64) >= self.velvet_cell_end {
                    let next_start = self.velvet_cell_end.max(self.velvet_sample_idx as f64);
                    self.schedule_velvet_cell(next_start);
                }
                out
            }
        }
    }
}

impl DspNode for Noise {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &NOISE_DESCRIPTOR
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<(), DspError> {
        if ctx.sample_rate.as_u32() == 0 {
            return Err(DspError::InvalidConfig("sample_rate must be > 0"));
        }
        self.sample_rate = ctx.sample_rate;
        self.max_block_size = ctx.max_block_size;
        self.initial_rng = ctx.node_rng();
        self.amp_smooth.set_time_ms(2.0, ctx.sample_rate);
        self.update_brown_coeffs(ctx.sample_rate);
        self.reset();
        Ok(())
    }

    fn reset(&mut self) {
        self.rng = self.initial_rng.clone();
        self.amp_smooth.reset(self.params.amplitude_pa);
        self.b0 = 0.0;
        self.b1 = 0.0;
        self.b2 = 0.0;
        self.b3 = 0.0;
        self.b4 = 0.0;
        self.b5 = 0.0;
        self.b6 = 0.0;
        self.brown = 0.0;
        self.velvet_sample_idx = 0;
        self.schedule_velvet_cell(0.0);
    }

    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let frames = ctx.block_frames;
        if frames > self.max_block_size {
            return Err(DspError::BlockTooLarge {
                actual: frames,
                max: self.max_block_size,
            });
        }
        let out_slice = ctx
            .audio_out
            .first_mut()
            .and_then(AudioSliceMut::as_mono_mut)
            .ok_or(DspError::PortMismatch {
                node: NOISE_DESCRIPTOR.type_name,
            })?;
        if out_slice.len() < frames {
            return Err(DspError::PortMismatch {
                node: NOISE_DESCRIPTOR.type_name,
            });
        }

        for sample in out_slice[..frames].iter_mut() {
            let amp = self.amp_smooth.next_sample();
            let raw = self.next_raw_sample();
            *sample = (raw * amp) as f32;
        }

        if let Err(sample_offset) = validate_block_finite(&out_slice[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "density_hz" => Some(PARAM_DENSITY_HZ),
            "amplitude_pa" => Some(PARAM_AMPLITUDE_PA),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        match id {
            PARAM_DENSITY_HZ => {
                let v = validate_range("density_hz", value, 1.0, 48000.0)?;
                self.params.density_hz = v;
                Ok(())
            }
            PARAM_AMPLITUDE_PA => {
                let v = validate_range("amplitude_pa", value, 0.0, 100000.0)?;
                self.params.amplitude_pa = v;
                self.amp_smooth.set_target(v);
                Ok(())
            }
            _ => Err(DspError::UnknownParam("unknown Noise param id")),
        }
    }
}
