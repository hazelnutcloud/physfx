//! Band-limited PolyBLEP/PolyBLAMP waveform generator (`utility.Oscillator`).

use alloc::vec;
use alloc::vec::Vec;

use physfx_core::math::{TAU, clamp, fabs, floor, sin};
use physfx_core::prelude::{
    AudioSlice, AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, OnePoleSmoother,
    OversampleFactor, Oversampler, PortDirection, PortSpec, PortType, PrepareContext,
    ProcessContext, SampleRate, SignalDomain, validate_block_finite,
};
use serde::{Deserialize, Serialize};

use crate::meta::{ParamMeta, serde_oversample, validate_range};

/// Static port table for [`Oscillator`].
pub const OSCILLATOR_PORTS: &[PortSpec] = &[
    PortSpec {
        name: "fm_in",
        port_type: PortType::AudioMono,
        direction: PortDirection::Input,
        domain: SignalDomain::Control,
    },
    PortSpec {
        name: "out",
        port_type: PortType::AudioMono,
        direction: PortDirection::Output,
        domain: SignalDomain::PressurePa,
    },
];

/// Static descriptor for [`Oscillator`].
pub const OSCILLATOR_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "utility.Oscillator",
    category: NodeCategory::Utility,
    summary: "Band-limited PolyBLEP/PolyBLAMP oscillator with linear FM and calibrated Pa amplitude",
    ports: OSCILLATOR_PORTS,
};

/// Parameter metadata table for [`Oscillator`].
pub const OSCILLATOR_PARAMS: &[ParamMeta] = &[
    ParamMeta {
        name: "freq_hz",
        default: 440.0,
        min: 0.01,
        max: 24000.0,
        unit: "Hz",
        description: "Base oscillation frequency in Hz",
    },
    ParamMeta {
        name: "fm_depth_hz",
        default: 0.0,
        min: -24000.0,
        max: 24000.0,
        unit: "Hz",
        description: "Linear frequency modulation deviation in Hz per unit fm_in",
    },
    ParamMeta {
        name: "phase_offset",
        default: 0.0,
        min: -1.0,
        max: 1.0,
        unit: "cycles",
        description: "Normalized phase offset in cycles (-1.0..=1.0)",
    },
    ParamMeta {
        name: "amplitude_pa",
        default: 1.0,
        min: 0.0,
        max: 100000.0,
        unit: "Pa",
        description: "Peak acoustic pressure output amplitude in Pascals (default 1.0 Pa)",
    },
];

const PARAM_FREQ_HZ: usize = 0;
const PARAM_FM_DEPTH_HZ: usize = 1;
const PARAM_PHASE_OFFSET: usize = 2;
const PARAM_AMPLITUDE_PA: usize = 3;

/// Supported oscillator waveforms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Waveform {
    #[default]
    Sine,
    Saw,
    Square,
    Triangle,
}

/// Init-time structural configuration for [`Oscillator`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OscillatorConfig {
    pub waveform: Waveform,
    #[serde(with = "serde_oversample")]
    pub oversample_factor: OversampleFactor,
}

impl Default for OscillatorConfig {
    fn default() -> Self {
        Self {
            waveform: Waveform::Sine,
            oversample_factor: OversampleFactor::X1,
        }
    }
}

/// Real-time modulatable parameters for [`Oscillator`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OscillatorParams {
    pub freq_hz: f64,
    pub fm_depth_hz: f64,
    pub phase_offset: f64,
    pub amplitude_pa: f64,
}

impl Default for OscillatorParams {
    fn default() -> Self {
        Self {
            freq_hz: 440.0,
            fm_depth_hz: 0.0,
            phase_offset: 0.0,
            amplitude_pa: 1.0,
        }
    }
}

impl OscillatorParams {
    fn validate(&self) -> Result<(), DspError> {
        validate_range("freq_hz", self.freq_hz, 0.01, 24000.0)?;
        validate_range("fm_depth_hz", self.fm_depth_hz, -24000.0, 24000.0)?;
        validate_range("phase_offset", self.phase_offset, -1.0, 1.0)?;
        validate_range("amplitude_pa", self.amplitude_pa, 0.0, 100000.0)?;
        Ok(())
    }
}

/// 2nd-order PolyBLEP residual for a unit step discontinuity at wrapped phase `t = 0`.
#[inline]
fn poly_blep(t: f64, dt: f64) -> f64 {
    if dt <= 0.0 {
        return 0.0;
    }
    if t < dt {
        let x = t / dt;
        x + x - x * x - 1.0
    } else if t > 1.0 - dt {
        let x = (t - 1.0) / dt;
        x * x + x + x + 1.0
    } else {
        0.0
    }
}

/// 2nd-order PolyBLAMP residual for a unit slope corner discontinuity at wrapped phase `t = 0`.
#[inline]
fn poly_blamp(t: f64, dt: f64) -> f64 {
    if dt <= 0.0 {
        return 0.0;
    }
    if t < dt {
        let u = 1.0 - t / dt;
        (dt / 6.0) * u * u * u
    } else if t > 1.0 - dt {
        let u = (t - (1.0 - dt)) / dt;
        (dt / 6.0) * u * u * u
    } else {
        0.0
    }
}

#[inline]
fn wrap_unit(x: f64) -> f64 {
    let w = x - floor(x);
    if w >= 1.0 { 0.0 } else { w }
}

/// Evaluates one band-limited sample at phase `t` in `[0, 1)` with normalized step `dt`.
#[inline]
fn eval_waveform(waveform: Waveform, t: f64, dt: f64) -> f64 {
    match waveform {
        Waveform::Sine => sin(TAU * t),
        Waveform::Saw => (2.0 * t - 1.0) - poly_blep(t, dt),
        Waveform::Square => {
            let naive = if t < 0.5 { 1.0 } else { -1.0 };
            let t_half = if t >= 0.5 { t - 0.5 } else { t + 0.5 };
            naive + poly_blep(t, dt) - poly_blep(t_half, dt)
        }
        Waveform::Triangle => {
            let naive = if t < 0.25 {
                4.0 * t
            } else if t < 0.75 {
                2.0 - 4.0 * t
            } else {
                4.0 * t - 4.0
            };
            let t_q1 = wrap_unit(t - 0.25);
            let t_q3 = wrap_unit(t - 0.75);
            naive - 8.0 * poly_blamp(t_q1, dt) + 8.0 * poly_blamp(t_q3, dt)
        }
    }
}

/// Band-limited deterministic oscillator node (`utility.Oscillator`).
#[derive(Clone, Debug)]
pub struct Oscillator {
    config: OscillatorConfig,
    params: OscillatorParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    phase: f64,
    freq_smooth: OnePoleSmoother,
    fm_depth_smooth: OnePoleSmoother,
    phase_off_smooth: OnePoleSmoother,
    amp_smooth: OnePoleSmoother,
    oversampler: Oversampler,
    zero_buf: Vec<f32>,
}

impl Oscillator {
    pub fn new(config: OscillatorConfig, params: OscillatorParams) -> Result<Self, DspError> {
        params.validate()?;
        let sr = SampleRate::HZ_48000;
        let os_sr = SampleRate(sr.as_u32() * (config.oversample_factor.factor() as u32));
        Ok(Self {
            freq_smooth: OnePoleSmoother::new(params.freq_hz, 2.0, os_sr),
            fm_depth_smooth: OnePoleSmoother::new(params.fm_depth_hz, 2.0, os_sr),
            phase_off_smooth: OnePoleSmoother::new(params.phase_offset, 2.0, os_sr),
            amp_smooth: OnePoleSmoother::new(params.amplitude_pa, 2.0, os_sr),
            oversampler: Oversampler::new(config.oversample_factor, 0),
            zero_buf: Vec::new(),
            config,
            params,
            sample_rate: sr,
            max_block_size: 0,
            phase: 0.0,
        })
    }

    pub fn config(&self) -> &OscillatorConfig {
        &self.config
    }

    pub fn params(&self) -> &OscillatorParams {
        &self.params
    }

    pub fn params_meta() -> &'static [ParamMeta] {
        OSCILLATOR_PARAMS
    }
}

impl DspNode for Oscillator {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &OSCILLATOR_DESCRIPTOR
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<(), DspError> {
        if ctx.sample_rate.as_u32() == 0 {
            return Err(DspError::InvalidConfig("sample_rate must be > 0"));
        }
        self.sample_rate = ctx.sample_rate;
        self.max_block_size = ctx.max_block_size;
        self.oversampler = Oversampler::new(self.config.oversample_factor, ctx.max_block_size);
        self.zero_buf = vec![0.0f32; ctx.max_block_size];

        let os_sr =
            SampleRate(ctx.sample_rate.as_u32() * (self.config.oversample_factor.factor() as u32));
        self.freq_smooth.set_time_ms(2.0, os_sr);
        self.fm_depth_smooth.set_time_ms(2.0, os_sr);
        self.phase_off_smooth.set_time_ms(2.0, os_sr);
        self.amp_smooth.set_time_ms(2.0, os_sr);

        self.reset();
        Ok(())
    }

    fn reset(&mut self) {
        self.phase = 0.0;
        self.oversampler.reset();
        self.freq_smooth.reset(self.params.freq_hz);
        self.fm_depth_smooth.reset(self.params.fm_depth_hz);
        self.phase_off_smooth.reset(self.params.phase_offset);
        self.amp_smooth.reset(self.params.amplitude_pa);
    }

    fn latency_samples(&self) -> usize {
        self.oversampler.latency_samples()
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
                node: OSCILLATOR_DESCRIPTOR.type_name,
            })?;
        if out_slice.len() < frames {
            return Err(DspError::PortMismatch {
                node: OSCILLATOR_DESCRIPTOR.type_name,
            });
        }
        let fm_slice: &[f32] = match ctx.audio_in.first() {
            Some(AudioSlice::Mono(s)) => {
                if s.len() < frames {
                    return Err(DspError::PortMismatch {
                        node: OSCILLATOR_DESCRIPTOR.type_name,
                    });
                }
                &s[..frames]
            }
            None => &self.zero_buf[..frames],
            Some(AudioSlice::Stereo(_, _)) => {
                return Err(DspError::PortMismatch {
                    node: OSCILLATOR_DESCRIPTOR.type_name,
                });
            }
        };

        if frames == 0 {
            return Ok(());
        }

        let waveform = self.config.waveform;
        let inv_os_sr =
            1.0 / (self.sample_rate.as_f64() * (self.config.oversample_factor.factor() as f64));
        let phase = &mut self.phase;
        let freq_sm = &mut self.freq_smooth;
        let fm_sm = &mut self.fm_depth_smooth;
        let po_sm = &mut self.phase_off_smooth;
        let amp_sm = &mut self.amp_smooth;

        self.oversampler
            .process_block(fm_slice, &mut out_slice[..frames], |buf| {
                for s in buf.iter_mut() {
                    let fm_in = *s;
                    let freq = freq_sm.next_sample();
                    let fm_depth = fm_sm.next_sample();
                    let phase_off = po_sm.next_sample();
                    let amp = amp_sm.next_sample();

                    let inst_freq = freq + fm_depth * fm_in;
                    let dt = clamp(fabs(inst_freq) * inv_os_sr, 0.0, 0.49);
                    let t = wrap_unit(*phase + phase_off);
                    *s = eval_waveform(waveform, t, dt) * amp;

                    *phase = wrap_unit(*phase + inst_freq * inv_os_sr);
                }
            });

        if let Err(sample_offset) = validate_block_finite(&out_slice[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "freq_hz" => Some(PARAM_FREQ_HZ),
            "fm_depth_hz" => Some(PARAM_FM_DEPTH_HZ),
            "phase_offset" => Some(PARAM_PHASE_OFFSET),
            "amplitude_pa" => Some(PARAM_AMPLITUDE_PA),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        match id {
            PARAM_FREQ_HZ => {
                let v = validate_range("freq_hz", value, 0.01, 24000.0)?;
                self.params.freq_hz = v;
                self.freq_smooth.set_target(v);
                Ok(())
            }
            PARAM_FM_DEPTH_HZ => {
                let v = validate_range("fm_depth_hz", value, -24000.0, 24000.0)?;
                self.params.fm_depth_hz = v;
                self.fm_depth_smooth.set_target(v);
                Ok(())
            }
            PARAM_PHASE_OFFSET => {
                let v = validate_range("phase_offset", value, -1.0, 1.0)?;
                self.params.phase_offset = v;
                self.phase_off_smooth.set_target(v);
                Ok(())
            }
            PARAM_AMPLITUDE_PA => {
                let v = validate_range("amplitude_pa", value, 0.0, 100000.0)?;
                self.params.amplitude_pa = v;
                self.amp_smooth.set_target(v);
                Ok(())
            }
            _ => Err(DspError::UnknownParam("unknown Oscillator param id")),
        }
    }
}
