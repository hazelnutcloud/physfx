//! Feed-forward mechanical contact excitation generator (`ContactExciter`):
//! - `Impact` mode: sample-accurate event-triggered Hertzian contact force pulses
//!   ($\sin^{1.5}(\pi t / T_c)$) with hardness-controlled duration/bandwidth and velocity scaling.
//! - `StochasticStream` mode: Perry Cook PhISM stochastic Poisson micro-impact stream driven by
//!   [`NodeRng`].

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use physfx_core::dsp::validate_block_finite;
use physfx_core::math::{PI, clamp, flush_denormal_f64, lerp, pow, sin, sqrt};
use physfx_core::prelude::{
    AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, NodeRng, PortDirection,
    PortSpec, PortType, PrepareContext, ProcessContext, SampleRate, SignalDomain,
};

use crate::ParamMeta;

/// Fixed voice pool capacity for overlapping Hertzian impacts and PhISM micro-grains.
const MAX_EXCITER_VOICES: usize = 32;

/// Minimum Hertzian pulse duration in samples to guarantee Nyquist band-limiting.
const MIN_PULSE_SAMPLES: f64 = 4.0;

/// Softest Hertzian contact duration at `contact_hardness = 0.0` (8.0 ms).
const SOFT_DURATION_S: f64 = 8.0e-3;

/// Hardest Hertzian contact duration at `contact_hardness = 1.0` (0.16 ms).
const HARD_DURATION_S: f64 = 0.16e-3;

/// Calibrated Pascal peak reference scale for a 1.0 m/s Hertzian impact.
const IMPACT_REF_PA: f64 = 4.0;

/// Maximum stochastic Poisson grains spawned within a single sample (O(1) bounded work).
const MAX_SPAWNS_PER_SAMPLE: usize = 4;

/// Excitation synthesis mode for [`ContactExciter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExciterMode {
    /// Sample-accurate event-triggered Hertzian contact force pulses (`sin^1.5`).
    #[default]
    Impact,
    /// Perry Cook PhISM stochastic Poisson micro-impact stream driven by `NodeRng`.
    StochasticStream,
}

/// Init-time structural configuration for [`ContactExciter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ContactExciterConfig {
    pub exciter_mode: ExciterMode,
}

impl ContactExciterConfig {
    pub fn validate(&self) -> Result<(), DspError> {
        Ok(())
    }
}

/// Runtime modulatable parameters for [`ContactExciter`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ContactExciterParams {
    /// Collision speed in m/s scaling Hertzian peak force as $v^{1.2}$.
    pub impact_velocity_mps: f64,
    /// Normalized contact stiffness in `0.0..=1.0` (higher = shorter duration & wider bandwidth).
    pub contact_hardness: f64,
    /// Surface micro-asperity roughness in `0.0..=1.0`.
    pub roughness: f64,
    /// Normal load force in Newtons driving stochastic rolling/scraping stream intensity.
    pub normal_force_n: f64,
    /// Mean Poisson micro-impact arrival rate in Hz (`StochasticStream` mode).
    pub scatter_rate_hz: f64,
}

impl Default for ContactExciterParams {
    fn default() -> Self {
        Self {
            impact_velocity_mps: 2.5,
            contact_hardness: 0.7,
            roughness: 0.3,
            normal_force_n: 10.0,
            scatter_rate_hz: 120.0,
        }
    }
}

impl ContactExciterParams {
    pub fn validate(&self) -> Result<(), DspError> {
        CONTACT_EXCITER_PARAMS[0].validate(self.impact_velocity_mps)?;
        CONTACT_EXCITER_PARAMS[1].validate(self.contact_hardness)?;
        CONTACT_EXCITER_PARAMS[2].validate(self.roughness)?;
        CONTACT_EXCITER_PARAMS[3].validate(self.normal_force_n)?;
        CONTACT_EXCITER_PARAMS[4].validate(self.scatter_rate_hz)?;
        Ok(())
    }
}

/// Physical parameter metadata table for [`ContactExciter`].
pub static CONTACT_EXCITER_PARAMS: [ParamMeta; 5] = [
    ParamMeta {
        id: 0,
        name: "impact_velocity_mps",
        default: 2.5,
        min: 0.01,
        max: 100.0,
        unit: "m/s",
        description: "Impact velocity driving Hertzian peak contact force (F_max ~ v^1.2).",
    },
    ParamMeta {
        id: 1,
        name: "contact_hardness",
        default: 0.7,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Contact stiffness (0.0 = soft felt/rubber, 1.0 = hardened steel); higher hardness shortens pulse duration and widens bandwidth.",
    },
    ParamMeta {
        id: 2,
        name: "roughness",
        default: 0.3,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Surface micro-asperity roughness governing PhISM stochastic amplitude/duration variance.",
    },
    ParamMeta {
        id: 3,
        name: "normal_force_n",
        default: 10.0,
        min: 0.0,
        max: 10_000.0,
        unit: "N",
        description: "Normal contact force scaling StochasticStream rolling/scraping micro-impact intensity.",
    },
    ParamMeta {
        id: 4,
        name: "scatter_rate_hz",
        default: 120.0,
        min: 0.0,
        max: 20_000.0,
        unit: "Hz",
        description: "Mean Poisson micro-impact arrival rate in StochasticStream mode.",
    },
];

static CONTACT_EXCITER_PORTS: [PortSpec; 2] = [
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
        domain: SignalDomain::PressurePa,
    },
];

/// Static node descriptor for [`ContactExciter`].
pub static CONTACT_EXCITER_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "ContactExciter",
    category: NodeCategory::SolidsContacts,
    summary: "Hertzian impact pulse and Perry Cook PhISM stochastic Poisson micro-impact exciter in calibrated Pascals.",
    ports: &CONTACT_EXCITER_PORTS,
};

/// Computes the band-limited Hertzian contact duration $T_c$ in seconds for a given
/// `contact_hardness` in `[0.0, 1.0]`, `impact_velocity_mps`, and `sample_rate`.
///
/// Higher hardness exponentially shortens $T_c$ (widening spectral bandwidth), while the
/// lower clamp `>= 4 / sample_rate` prevents Nyquist aliasing.
#[inline]
pub fn hertz_contact_duration_s(
    contact_hardness: f64,
    impact_velocity_mps: f64,
    sample_rate: SampleRate,
) -> f64 {
    let h = clamp(contact_hardness, 0.0, 1.0);
    let v = clamp(impact_velocity_mps, 0.01, 100.0);
    // Exponential stiffness-to-duration map (T_c ~ K^(-2/5) * v^(-1/5)).
    let ratio = HARD_DURATION_S / SOFT_DURATION_S; // 0.02
    let base_dur = SOFT_DURATION_S * pow(ratio, h);
    let vel_factor = pow(v / 2.5, -0.1);
    let raw_dur = base_dur * vel_factor;
    let min_dur = MIN_PULSE_SAMPLES * sample_rate.inv_f64();
    if raw_dur < min_dur { min_dur } else { raw_dur }
}

#[derive(Clone, Copy, Debug, Default)]
struct HertzVoice {
    active: bool,
    sample_age: u64,
    amplitude_pa: f64,
    duration_s: f64,
}

impl HertzVoice {
    const fn inactive() -> Self {
        Self {
            active: false,
            sample_age: 0,
            amplitude_pa: 0.0,
            duration_s: 1.0e-3,
        }
    }

    #[inline]
    fn next_sample(&mut self, dt: f64) -> f64 {
        if !self.active {
            return 0.0;
        }
        // Sample at midpoint of sample interval so trigger at sample_offset produces a
        // smooth, causal, non-zero output sample right on sample_offset.
        let t = (self.sample_age as f64 + 0.5) * dt;
        self.sample_age += 1;

        if t >= self.duration_s {
            self.active = false;
            return 0.0;
        }
        let s = sin(PI * (t / self.duration_s));
        let shaped = if s > 0.0 { s * sqrt(s) } else { 0.0 }; // sin^1.5(pi * t / T_c)
        flush_denormal_f64(self.amplitude_pa * shaped)
    }
}

/// Mechanical contact excitation generator (`AudioMono`, calibrated `PressurePa`).
#[derive(Clone, Debug)]
pub struct ContactExciter {
    config: ContactExciterConfig,
    params: ContactExciterParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    voices: Vec<HertzVoice>,
    rng_seed: [u8; 32],
    rng: NodeRng,
    time_to_next_grain_s: f64,
    stream_primed: bool,
}

impl ContactExciter {
    /// Creates a new [`ContactExciter`] after validating `config` and `params`.
    pub fn new(
        config: ContactExciterConfig,
        params: ContactExciterParams,
    ) -> Result<Self, DspError> {
        config.validate()?;
        params.validate()?;
        Ok(Self {
            config,
            params,
            sample_rate: SampleRate::HZ_48000,
            max_block_size: 0,
            voices: Vec::new(),
            rng_seed: [0u8; 32],
            rng: NodeRng::from_seed([0u8; 32]),
            time_to_next_grain_s: 0.0,
            stream_primed: false,
        })
    }

    /// Returns static parameter metadata for schema generation and validation.
    pub fn param_meta() -> &'static [ParamMeta] {
        &CONTACT_EXCITER_PARAMS
    }

    pub fn config(&self) -> &ContactExciterConfig {
        &self.config
    }

    pub fn params(&self) -> &ContactExciterParams {
        &self.params
    }

    fn alloc_voice_slot(&self) -> Option<usize> {
        if self.voices.is_empty() {
            return None;
        }
        let mut slot = 0usize;
        let mut oldest_age = 0u64;
        for (idx, v) in self.voices.iter().enumerate() {
            if !v.active {
                return Some(idx);
            }
            if v.sample_age >= oldest_age {
                oldest_age = v.sample_age;
                slot = idx;
            }
        }
        Some(slot)
    }

    fn spawn_impact_voice(&mut self, event_velocity: f64, sample_rate: SampleRate) {
        let vel = clamp(
            if event_velocity.is_finite() {
                event_velocity
            } else {
                0.0
            },
            0.0,
            10.0,
        );
        if vel <= 0.0 {
            return;
        }
        let Some(slot) = self.alloc_voice_slot() else {
            return;
        };

        let h = self.params.contact_hardness;
        let v_mps = self.params.impact_velocity_mps;
        let duration_s = hertz_contact_duration_s(h, v_mps, sample_rate);
        // Hertzian peak force scales as K^(2/5) * v^(6/5).
        let amplitude_pa = IMPACT_REF_PA * pow(v_mps, 1.2) * (0.5 + 0.5 * h) * vel;

        self.voices[slot] = HertzVoice {
            active: true,
            sample_age: 0,
            amplitude_pa,
            duration_s,
        };
    }

    fn spawn_phism_grain(&mut self, sample_rate: SampleRate) {
        if self.params.normal_force_n <= 0.0 {
            return;
        }
        let Some(slot) = self.alloc_voice_slot() else {
            return;
        };

        let h = self.params.contact_hardness;
        let r = self.params.roughness;
        let v_mps = self.params.impact_velocity_mps;
        let base_dur = hertz_contact_duration_s(h, v_mps, sample_rate);

        // Micro-asperity duration jitter driven by surface roughness.
        let dur_jitter = 1.0 + r * self.rng.next_range_f64(-0.35, 0.35);
        let min_dur = MIN_PULSE_SAMPLES * sample_rate.inv_f64();
        let duration_s = if base_dur * dur_jitter < min_dur {
            min_dur
        } else {
            base_dur * dur_jitter
        };

        // PhISM micro-impact amplitude: scales with sqrt(normal_force_n) and roughness asperity spikes.
        let u = self.rng.next_f64();
        let asperity_scale = lerp(1.0, 0.2 + 2.2 * u * u, r);
        let vel_scale = 0.5 + 0.5 * clamp(v_mps, 0.01, 10.0) / 2.5;
        let base_pa = 0.30 * sqrt(self.params.normal_force_n) * (0.2 + 0.8 * r) * vel_scale;
        let polarity = if self.rng.next_f64() < 0.5 * r {
            -1.0
        } else {
            1.0
        };

        self.voices[slot] = HertzVoice {
            active: true,
            sample_age: 0,
            amplitude_pa: polarity * base_pa * asperity_scale,
            duration_s,
        };
    }

    fn prime_stream(&mut self) {
        if self.config.exciter_mode == ExciterMode::StochasticStream
            && self.params.scatter_rate_hz > 0.0
        {
            self.time_to_next_grain_s = self.rng.next_exponential_f64(self.params.scatter_rate_hz);
            self.stream_primed = true;
        } else {
            self.time_to_next_grain_s = 0.0;
            self.stream_primed = false;
        }
    }
}

impl DspNode for ContactExciter {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &CONTACT_EXCITER_DESCRIPTOR
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<(), DspError> {
        if ctx.sample_rate.as_u32() == 0 {
            return Err(DspError::InvalidConfig("sample_rate must be > 0"));
        }
        if ctx.max_block_size == 0 {
            return Err(DspError::InvalidConfig("max_block_size must be > 0"));
        }
        self.sample_rate = ctx.sample_rate;
        self.max_block_size = ctx.max_block_size;
        self.voices = vec![HertzVoice::inactive(); MAX_EXCITER_VOICES];
        self.rng_seed =
            NodeRng::derive_seed(ctx.global_seed, "node", &ctx.node_id, ctx.variation_index);
        self.rng = NodeRng::from_seed(self.rng_seed);
        self.prime_stream();
        Ok(())
    }

    fn reset(&mut self) {
        for v in self.voices.iter_mut() {
            *v = HertzVoice::inactive();
        }
        self.rng = NodeRng::from_seed(self.rng_seed);
        self.prime_stream();
    }

    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let frames = ctx.block_frames;
        if self.max_block_size > 0 && frames > self.max_block_size {
            return Err(DspError::BlockTooLarge {
                actual: frames,
                max: self.max_block_size,
            });
        }
        let out = ctx
            .audio_out
            .first_mut()
            .and_then(AudioSliceMut::as_mono_mut)
            .ok_or(DspError::PortMismatch {
                node: CONTACT_EXCITER_DESCRIPTOR.type_name,
            })?;
        if out.len() < frames {
            return Err(DspError::PortMismatch {
                node: CONTACT_EXCITER_DESCRIPTOR.type_name,
            });
        }

        let dt = ctx.sample_rate.inv_f64();
        let has_events = !ctx.events.is_empty();
        let is_stream = self.config.exciter_mode == ExciterMode::StochasticStream;
        let rate_hz = self.params.scatter_rate_hz;

        for (sample_idx, out_sample) in out[..frames].iter_mut().enumerate() {
            if has_events {
                for ev in ctx.events.iter() {
                    if ev.sample_offset == sample_idx {
                        self.spawn_impact_voice(ev.payload.velocity, ctx.sample_rate);
                    }
                }
            }

            if is_stream && rate_hz > 0.0 {
                if !self.stream_primed {
                    self.time_to_next_grain_s = self.rng.next_exponential_f64(rate_hz);
                    self.stream_primed = true;
                }
                self.time_to_next_grain_s -= dt;
                let mut spawned = 0usize;
                while self.time_to_next_grain_s <= 0.0 && spawned < MAX_SPAWNS_PER_SAMPLE {
                    self.spawn_phism_grain(ctx.sample_rate);
                    self.time_to_next_grain_s += self.rng.next_exponential_f64(rate_hz);
                    spawned += 1;
                }
                if self.time_to_next_grain_s < 0.0 {
                    // Cap backlog if scatter_rate_hz is extreme relative to sample rate.
                    self.time_to_next_grain_s = 0.0;
                }
            }

            let mut acc = 0.0f64;
            for voice in self.voices.iter_mut() {
                if voice.active {
                    acc += voice.next_sample(dt);
                }
            }
            *out_sample = flush_denormal_f64(acc) as f32;
        }

        if let Err(sample_offset) = validate_block_finite(&out[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "impact_velocity_mps" => Some(0),
            "contact_hardness" => Some(1),
            "roughness" => Some(2),
            "normal_force_n" => Some(3),
            "scatter_rate_hz" => Some(4),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        let meta = CONTACT_EXCITER_PARAMS
            .get(id)
            .ok_or(DspError::UnknownParam("unknown ContactExciter param id"))?;
        let valid = meta.validate(value)?;
        match id {
            0 => self.params.impact_velocity_mps = valid,
            1 => self.params.contact_hardness = valid,
            2 => self.params.roughness = valid,
            3 => self.params.normal_force_n = valid,
            4 => {
                self.params.scatter_rate_hz = valid;
                if self.config.exciter_mode == ExciterMode::StochasticStream {
                    if valid <= 0.0 {
                        self.stream_primed = false;
                        self.time_to_next_grain_s = 0.0;
                    } else if !self.stream_primed || self.time_to_next_grain_s > 4.0 / valid {
                        // Re-draw countdown so raising scatter_rate_hz responds promptly.
                        self.time_to_next_grain_s = self.rng.next_exponential_f64(valid);
                        self.stream_primed = true;
                    }
                }
            }
            _ => return Err(DspError::UnknownParam("unknown ContactExciter param id")),
        }
        Ok(())
    }
}
