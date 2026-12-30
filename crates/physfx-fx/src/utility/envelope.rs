//! Sample-accurate event-triggered ADSR / decay envelope (`utility.Envelope`).
//!
//! Outputs unitless envelope control values to `control_out[0]` (`out`) and, when an audio output
//! slice is connected (`audio_out`), gates `audio_in[0]` (`in`) by the envelope in-place.

use physfx_core::math::{clamp, exp, fabs, flush_denormal_f64};
use physfx_core::prelude::{
    AudioSlice, AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, PortDirection,
    PortSpec, PortType, PrepareContext, ProcessContext, SampleRate, SignalDomain,
    validate_block_finite,
};
use serde::{Deserialize, Serialize};

use crate::meta::{ParamMeta, validate_range};

/// Static port table for [`Envelope`].
pub const ENVELOPE_PORTS: &[PortSpec] = &[
    PortSpec {
        name: "in",
        port_type: PortType::AudioMono,
        direction: PortDirection::Input,
        domain: SignalDomain::PressurePa,
    },
    PortSpec {
        name: "trigger",
        port_type: PortType::EventTrigger,
        direction: PortDirection::Input,
        domain: SignalDomain::Event,
    },
    PortSpec {
        name: "out",
        port_type: PortType::ControlRate,
        direction: PortDirection::Output,
        domain: SignalDomain::Control,
    },
    PortSpec {
        name: "audio_out",
        port_type: PortType::AudioMono,
        direction: PortDirection::Output,
        domain: SignalDomain::PressurePa,
    },
];

/// Static descriptor for [`Envelope`].
pub const ENVELOPE_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "utility.Envelope",
    category: NodeCategory::Utility,
    summary: "Sample-accurate event-triggered ADSR/decay envelope (ControlRate output + optional inline audio gate)",
    ports: ENVELOPE_PORTS,
};

/// Parameter metadata table for [`Envelope`].
pub const ENVELOPE_PARAMS: &[ParamMeta] = &[
    ParamMeta {
        name: "attack_ms",
        default: 5.0,
        min: 0.0,
        max: 10000.0,
        unit: "ms",
        description: "Attack rise time from current level to velocity-scaled peak",
    },
    ParamMeta {
        name: "decay_ms",
        default: 100.0,
        min: 0.0,
        max: 30000.0,
        unit: "ms",
        description: "Decay time from peak to sustain level",
    },
    ParamMeta {
        name: "sustain",
        default: 0.0,
        min: 0.0,
        max: 1.0,
        unit: "ratio",
        description: "Sustain level fraction of peak (0.0 auto-releases after decay)",
    },
    ParamMeta {
        name: "release_ms",
        default: 100.0,
        min: 0.0,
        max: 30000.0,
        unit: "ms",
        description: "Release time to zero after a release event (tag == 1) or auto-release",
    },
];

const PARAM_ATTACK_MS: usize = 0;
const PARAM_DECAY_MS: usize = 1;
const PARAM_SUSTAIN: usize = 2;
const PARAM_RELEASE_MS: usize = 3;

/// Event tag convention: `tag == 1` triggers release (note-off); any other tag triggers attack.
pub const EVENT_TAG_TRIGGER: u32 = 0;
pub const EVENT_TAG_RELEASE: u32 = 1;

/// Natural log of 1000 (~60 dB decay across the nominal time constant).
const LN_1000: f64 = 6.907_755_278_982_137;
/// Natural log of 101 (~1% overshoot target so RC attack reaches peak at exact `attack_ms`).
const LN_101: f64 = 4.615_120_516_841_26;

/// Envelope curve shape mode for [`Envelope`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EnvelopeCurve {
    Linear,
    #[default]
    Exponential,
}

/// Init-time structural configuration for [`Envelope`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EnvelopeConfig {
    pub curve_mode: EnvelopeCurve,
}

impl Default for EnvelopeConfig {
    fn default() -> Self {
        Self {
            curve_mode: EnvelopeCurve::Exponential,
        }
    }
}

/// Real-time modulatable parameters for [`Envelope`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EnvelopeParams {
    pub attack_ms: f64,
    pub decay_ms: f64,
    pub sustain: f64,
    pub release_ms: f64,
}

impl Default for EnvelopeParams {
    fn default() -> Self {
        Self {
            attack_ms: 5.0,
            decay_ms: 100.0,
            sustain: 0.0,
            release_ms: 100.0,
        }
    }
}

impl EnvelopeParams {
    fn validate(&self) -> Result<(), DspError> {
        validate_range("attack_ms", self.attack_ms, 0.0, 10000.0)?;
        validate_range("decay_ms", self.decay_ms, 0.0, 30000.0)?;
        validate_range("sustain", self.sustain, 0.0, 1.0)?;
        validate_range("release_ms", self.release_ms, 0.0, 30000.0)?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

/// Sample-accurate event-triggered ADSR / decay envelope node (`utility.Envelope`).
#[derive(Clone, Debug)]
pub struct Envelope {
    config: EnvelopeConfig,
    params: EnvelopeParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    stage: Stage,
    level: f64,
    peak_level: f64,
    attack_rising: bool,
    linear_step: f64,
    exp_coeff: f64,
    exp_target: f64,
}

impl Envelope {
    pub fn new(config: EnvelopeConfig, params: EnvelopeParams) -> Result<Self, DspError> {
        params.validate()?;
        Ok(Self {
            config,
            params,
            sample_rate: SampleRate::HZ_48000,
            max_block_size: 0,
            stage: Stage::Idle,
            level: 0.0,
            peak_level: 1.0,
            attack_rising: true,
            linear_step: 0.0,
            exp_coeff: 0.0,
            exp_target: 0.0,
        })
    }

    pub fn config(&self) -> &EnvelopeConfig {
        &self.config
    }

    pub fn params(&self) -> &EnvelopeParams {
        &self.params
    }

    pub fn params_meta() -> &'static [ParamMeta] {
        ENVELOPE_PARAMS
    }

    #[inline]
    fn ms_to_samples(&self, ms: f64) -> f64 {
        (ms * 0.001) * self.sample_rate.as_f64()
    }

    fn enter_attack(&mut self, velocity: f64) -> bool {
        self.peak_level = velocity;
        self.attack_rising = self.peak_level >= self.level;
        let attack_samples = self.ms_to_samples(self.params.attack_ms);
        if attack_samples < 1.0 {
            self.level = self.peak_level;
            self.enter_decay();
            return true; // Already at exact peak on trigger sample; emit peak before decaying.
        }
        self.stage = Stage::Attack;
        match self.config.curve_mode {
            EnvelopeCurve::Linear => {
                self.linear_step = (self.peak_level - self.level) / attack_samples;
            }
            EnvelopeCurve::Exponential => {
                let span = fabs(self.peak_level - self.level).max(1.0e-4);
                self.exp_target = if self.attack_rising {
                    self.peak_level + 0.01 * span
                } else {
                    self.peak_level - 0.01 * span
                };
                self.exp_coeff = exp(-LN_101 / attack_samples);
            }
        }
        false
    }

    fn enter_decay(&mut self) {
        let sustain_level = self.peak_level * self.params.sustain;
        let decay_samples = self.ms_to_samples(self.params.decay_ms);
        if decay_samples < 1.0 {
            if self.params.sustain <= 0.0 {
                // AR one-shot mode when decay_ms == 0 and sustain == 0: decay via release_ms.
                self.enter_release();
            } else {
                self.level = sustain_level;
                self.stage = Stage::Sustain;
            }
            return;
        }
        self.stage = Stage::Decay;
        match self.config.curve_mode {
            EnvelopeCurve::Linear => {
                self.linear_step = (sustain_level - self.level) / decay_samples;
            }
            EnvelopeCurve::Exponential => {
                self.exp_target = sustain_level;
                self.exp_coeff = exp(-LN_1000 / decay_samples);
            }
        }
    }

    fn enter_release(&mut self) {
        let release_samples = self.ms_to_samples(self.params.release_ms);
        if release_samples < 1.0 || self.level <= 1.0e-12 {
            self.level = 0.0;
            self.stage = Stage::Idle;
            return;
        }
        self.stage = Stage::Release;
        match self.config.curve_mode {
            EnvelopeCurve::Linear => {
                self.linear_step = -self.level / release_samples;
            }
            EnvelopeCurve::Exponential => {
                self.exp_target = 0.0;
                self.exp_coeff = exp(-LN_1000 / release_samples);
            }
        }
    }

    #[inline]
    fn refresh_active_stage_rates(&mut self) {
        match self.stage {
            Stage::Idle => {}
            Stage::Attack => {
                let attack_samples = self.ms_to_samples(self.params.attack_ms);
                if attack_samples < 1.0 {
                    self.level = self.peak_level;
                    self.enter_decay();
                } else {
                    match self.config.curve_mode {
                        EnvelopeCurve::Linear => {
                            self.linear_step = (self.peak_level - self.level) / attack_samples;
                        }
                        EnvelopeCurve::Exponential => {
                            let span = fabs(self.peak_level - self.level).max(1.0e-4);
                            self.exp_target = if self.attack_rising {
                                self.peak_level + 0.01 * span
                            } else {
                                self.peak_level - 0.01 * span
                            };
                            self.exp_coeff = exp(-LN_101 / attack_samples);
                        }
                    }
                }
            }
            Stage::Decay => {
                let sustain_level = self.peak_level * self.params.sustain;
                let decay_samples = self.ms_to_samples(self.params.decay_ms);
                if decay_samples < 1.0 {
                    if self.params.sustain <= 0.0 {
                        self.enter_release();
                    } else {
                        self.level = sustain_level;
                        self.stage = Stage::Sustain;
                    }
                } else {
                    match self.config.curve_mode {
                        EnvelopeCurve::Linear => {
                            self.linear_step = (sustain_level - self.level) / decay_samples;
                        }
                        EnvelopeCurve::Exponential => {
                            self.exp_target = sustain_level;
                            self.exp_coeff = exp(-LN_1000 / decay_samples);
                        }
                    }
                }
            }
            Stage::Sustain => {
                self.level = self.peak_level * self.params.sustain;
            }
            Stage::Release => {
                let release_samples = self.ms_to_samples(self.params.release_ms);
                if release_samples < 1.0 {
                    self.level = 0.0;
                    self.stage = Stage::Idle;
                } else {
                    match self.config.curve_mode {
                        EnvelopeCurve::Linear => {
                            self.linear_step = -self.level / release_samples;
                        }
                        EnvelopeCurve::Exponential => {
                            self.exp_target = 0.0;
                            self.exp_coeff = exp(-LN_1000 / release_samples);
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn advance_sample(&mut self) -> f64 {
        let eps = 1.0e-6 * self.peak_level.max(1.0);
        match self.stage {
            Stage::Idle => {
                self.level = 0.0;
            }
            Stage::Attack => {
                match self.config.curve_mode {
                    EnvelopeCurve::Linear => {
                        self.level += self.linear_step;
                    }
                    EnvelopeCurve::Exponential => {
                        self.level = flush_denormal_f64(
                            self.exp_target + (self.level - self.exp_target) * self.exp_coeff,
                        );
                    }
                }
                if (self.attack_rising && self.level >= self.peak_level)
                    || (!self.attack_rising && self.level <= self.peak_level)
                {
                    self.level = self.peak_level;
                    self.enter_decay();
                }
            }
            Stage::Decay => {
                let sustain_level = self.peak_level * self.params.sustain;
                match self.config.curve_mode {
                    EnvelopeCurve::Linear => {
                        self.level += self.linear_step;
                        if (self.linear_step <= 0.0 && self.level <= sustain_level)
                            || (self.linear_step > 0.0 && self.level >= sustain_level)
                        {
                            self.level = sustain_level;
                            if self.params.sustain <= 0.0 {
                                self.stage = Stage::Idle;
                            } else {
                                self.stage = Stage::Sustain;
                            }
                        }
                    }
                    EnvelopeCurve::Exponential => {
                        self.level = flush_denormal_f64(
                            sustain_level + (self.level - sustain_level) * self.exp_coeff,
                        );
                        if fabs(self.level - sustain_level) <= eps {
                            self.level = sustain_level;
                            if self.params.sustain <= 0.0 {
                                self.stage = Stage::Idle;
                            } else {
                                self.stage = Stage::Sustain;
                            }
                        }
                    }
                }
            }
            Stage::Sustain => {
                self.level = self.peak_level * self.params.sustain;
            }
            Stage::Release => match self.config.curve_mode {
                EnvelopeCurve::Linear => {
                    self.level += self.linear_step;
                    if self.level <= 0.0 {
                        self.level = 0.0;
                        self.stage = Stage::Idle;
                    }
                }
                EnvelopeCurve::Exponential => {
                    self.level = flush_denormal_f64(self.level * self.exp_coeff);
                    if self.level <= eps {
                        self.level = 0.0;
                        self.stage = Stage::Idle;
                    }
                }
            },
        }
        self.level
    }
}

impl DspNode for Envelope {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &ENVELOPE_DESCRIPTOR
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<(), DspError> {
        if ctx.sample_rate.as_u32() == 0 {
            return Err(DspError::InvalidConfig("sample_rate must be > 0"));
        }
        self.sample_rate = ctx.sample_rate;
        self.max_block_size = ctx.max_block_size;
        self.reset();
        Ok(())
    }

    fn reset(&mut self) {
        self.stage = Stage::Idle;
        self.level = 0.0;
        self.peak_level = 1.0;
        self.attack_rising = true;
        self.linear_step = 0.0;
        self.exp_coeff = 0.0;
        self.exp_target = 0.0;
    }

    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let frames = ctx.block_frames;
        if frames > self.max_block_size {
            return Err(DspError::BlockTooLarge {
                actual: frames,
                max: self.max_block_size,
            });
        }

        // Validate optional mono audio input.
        let audio_in: Option<&[f32]> = match ctx.audio_in.first() {
            Some(AudioSlice::Mono(s)) => {
                if s.len() < frames {
                    return Err(DspError::PortMismatch {
                        node: ENVELOPE_DESCRIPTOR.type_name,
                    });
                }
                Some(&s[..frames])
            }
            None => None,
            Some(AudioSlice::Stereo(_, _)) => {
                return Err(DspError::PortMismatch {
                    node: ENVELOPE_DESCRIPTOR.type_name,
                });
            }
        };

        // Validate optional mono audio output.
        let mut audio_out: Option<&mut [f32]> = match ctx.audio_out.first_mut() {
            Some(AudioSliceMut::Mono(s)) => {
                if s.len() < frames {
                    return Err(DspError::PortMismatch {
                        node: ENVELOPE_DESCRIPTOR.type_name,
                    });
                }
                Some(&mut s[..frames])
            }
            None => None,
            Some(AudioSliceMut::Stereo(_, _)) => {
                return Err(DspError::PortMismatch {
                    node: ENVELOPE_DESCRIPTOR.type_name,
                });
            }
        };

        // Validate optional control output.
        let mut control_out: Option<&mut [f64]> = match ctx.control_out.first_mut() {
            Some(c) => {
                if c.len() < frames {
                    return Err(DspError::PortMismatch {
                        node: ENVELOPE_DESCRIPTOR.type_name,
                    });
                }
                Some(&mut c[..frames])
            }
            None => None,
        };

        let has_events = !ctx.events.is_empty();

        for i in 0..frames {
            let mut hold_instant_peak = false;
            if has_events {
                for ev in ctx.events {
                    if ev.sample_offset == i {
                        if ev.payload.tag == EVENT_TAG_RELEASE {
                            if self.stage != Stage::Idle && self.stage != Stage::Release {
                                self.enter_release();
                            }
                            hold_instant_peak = false;
                        } else {
                            let vel = if ev.payload.velocity.is_finite() {
                                clamp(ev.payload.velocity, 0.0, 100.0)
                            } else {
                                0.0
                            };
                            if vel <= 0.0 {
                                if self.stage != Stage::Idle && self.stage != Stage::Release {
                                    self.enter_release();
                                }
                                hold_instant_peak = false;
                            } else {
                                hold_instant_peak = self.enter_attack(vel);
                            }
                        }
                    }
                }
            }

            let env = if hold_instant_peak {
                self.level
            } else {
                self.advance_sample()
            };

            if !env.is_finite() {
                return Err(DspError::NumericalInstability { sample_offset: i });
            }

            if let Some(ctrl) = control_out.as_deref_mut() {
                ctrl[i] = env;
            }
            if let Some(a_out) = audio_out.as_deref_mut() {
                let dry = audio_in.map_or(0.0, |a_in| a_in[i] as f64);
                a_out[i] = (dry * env) as f32;
            }
        }

        if let Some(a_out) = audio_out.as_deref()
            && let Err(sample_offset) = validate_block_finite(a_out)
        {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "attack_ms" => Some(PARAM_ATTACK_MS),
            "decay_ms" => Some(PARAM_DECAY_MS),
            "sustain" => Some(PARAM_SUSTAIN),
            "release_ms" => Some(PARAM_RELEASE_MS),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        match id {
            PARAM_ATTACK_MS => {
                self.params.attack_ms = validate_range("attack_ms", value, 0.0, 10000.0)?;
            }
            PARAM_DECAY_MS => {
                self.params.decay_ms = validate_range("decay_ms", value, 0.0, 30000.0)?;
            }
            PARAM_SUSTAIN => {
                self.params.sustain = validate_range("sustain", value, 0.0, 1.0)?;
            }
            PARAM_RELEASE_MS => {
                self.params.release_ms = validate_range("release_ms", value, 0.0, 30000.0)?;
            }
            _ => return Err(DspError::UnknownParam("unknown Envelope param id")),
        }
        self.refresh_active_stage_rates();
        Ok(())
    }
}
