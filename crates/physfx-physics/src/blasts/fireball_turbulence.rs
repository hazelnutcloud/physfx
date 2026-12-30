//! Multi-band turbulent thermal convection and Ffowcs Williams acoustic crackle synthesizer
//! (`FireballTurbulence`).
//!
//! Combines:
//! - Event-triggered thermal fireball rise & decay envelope driven by `expansion_rate` and
//!   `rumble_decay_s`.
//! - `band_count` (`2..=8`) `ZdfSvf` convective turbulence bands driven by `NodeRng`, including
//!   lingering sub-bass thermal rumble scaled by hot-gas temperature (`gas_temp_k`).
//! - **Ffowcs Williams acoustic crackle**: Poisson-distributed, positively skewed micro-N-wave
//!   shocklets in a fixed 32-voice pool (sharp $C^2$ band-limited compression rise + slower
//!   negative rarefaction recovery) producing pressure derivative skewness $S > 0.4$ when
//!   `crackle_density > 0` and `crackle_skewness >= 0.5`.

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use physfx_core::dsp::{SvfMode, ZdfSvf, validate_block_finite};
use physfx_core::math::{
    DENORMAL_THRESHOLD_F64, TAU, clamp, exp, fabs, flush_denormal_f64, lerp, ln, pow, sin, sqrt,
};
use physfx_core::prelude::{
    AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, NodeRng, PortDirection,
    PortSpec, PortType, PrepareContext, ProcessContext, SampleRate, SignalDomain,
};

use crate::ParamMeta;

/// Minimum and maximum configurable turbulence filter bands.
pub const MIN_TURBULENCE_BANDS: usize = 2;
pub const MAX_TURBULENCE_BANDS: usize = 8;

/// Fixed voice pool capacity for Poisson-distributed Ffowcs Williams crackle shocklets.
const MAX_CRACKLE_VOICES: usize = 32;

/// Minimum shocklet compression rise time in samples for Nyquist-safe $C^2$ band-limiting.
const MIN_SHOCKLET_RISE_SAMPLES: f64 = 4.5;

/// Cap on Poisson shocklet spawns per sample (O(1) bounded hot-path work).
const MAX_SPAWNS_PER_SAMPLE: usize = 4;

/// Cutoff exponential argument beyond which a shocklet tail is silent.
const SHOCKLET_CUTOFF_EXP: f64 = 24.0;

fn default_band_count() -> usize {
    4
}

/// Init-time structural configuration for [`FireballTurbulence`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FireballTurbulenceConfig {
    /// Number of convective turbulence filter bands (`2..=8`, default `4`).
    #[serde(default = "default_band_count")]
    pub band_count: usize,
}

impl Default for FireballTurbulenceConfig {
    fn default() -> Self {
        Self { band_count: 4 }
    }
}

impl FireballTurbulenceConfig {
    pub fn validate(&self) -> Result<(), DspError> {
        if self.band_count < MIN_TURBULENCE_BANDS || self.band_count > MAX_TURBULENCE_BANDS {
            return Err(DspError::InvalidConfig("band_count must be in 2..=8"));
        }
        Ok(())
    }
}

/// Runtime modulatable parameters for [`FireballTurbulence`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FireballTurbulenceParams {
    /// Peak fireball gas temperature in Kelvin (`300.0..=6000.0`, default `1800.0`).
    pub gas_temp_k: f64,
    /// Thermal expansion & convective eddy turnover rate (`0.05..=20.0`, default `1.0`).
    pub expansion_rate: f64,
    /// Mean Poisson crackle shocklet arrival rate at peak intensity in Hz (`0.0..=5000.0`, default `180.0`).
    pub crackle_density: f64,
    /// Ffowcs Williams shocklet asymmetry / positive compression bias (`0.0..=1.0`, default `0.75`).
    pub crackle_skewness: f64,
    /// Exponential thermal rumble decay time constant in seconds (`0.05..=30.0`, default `1.2`).
    pub rumble_decay_s: f64,
    /// Calibrated acoustic pressure output scale in Pascals (`0.0..=100000.0`, default `800.0`).
    pub pressure_scale_pa: f64,
}

impl Default for FireballTurbulenceParams {
    fn default() -> Self {
        Self {
            gas_temp_k: 1800.0,
            expansion_rate: 1.0,
            crackle_density: 180.0,
            crackle_skewness: 0.75,
            rumble_decay_s: 1.2,
            pressure_scale_pa: 800.0,
        }
    }
}

impl FireballTurbulenceParams {
    pub fn validate(&self) -> Result<(), DspError> {
        FIREBALL_TURBULENCE_PARAMS[0].validate(self.gas_temp_k)?;
        FIREBALL_TURBULENCE_PARAMS[1].validate(self.expansion_rate)?;
        FIREBALL_TURBULENCE_PARAMS[2].validate(self.crackle_density)?;
        FIREBALL_TURBULENCE_PARAMS[3].validate(self.crackle_skewness)?;
        FIREBALL_TURBULENCE_PARAMS[4].validate(self.rumble_decay_s)?;
        FIREBALL_TURBULENCE_PARAMS[5].validate(self.pressure_scale_pa)?;
        Ok(())
    }
}

/// Physical parameter metadata table for [`FireballTurbulence`].
pub static FIREBALL_TURBULENCE_PARAMS: [ParamMeta; 6] = [
    ParamMeta {
        id: 0,
        name: "gas_temp_k",
        default: 1800.0,
        min: 300.0,
        max: 6000.0,
        unit: "K",
        description: "Hot-gas fireball temperature scaling convective sound speed and spectral brightness.",
    },
    ParamMeta {
        id: 1,
        name: "expansion_rate",
        default: 1.0,
        min: 0.05,
        max: 20.0,
        unit: "1/s",
        description: "Fireball expansion and turbulent eddy turnover rate.",
    },
    ParamMeta {
        id: 2,
        name: "crackle_density",
        default: 180.0,
        min: 0.0,
        max: 5000.0,
        unit: "Hz",
        description: "Peak Poisson arrival rate of Ffowcs Williams micro-N-wave crackle shocklets.",
    },
    ParamMeta {
        id: 3,
        name: "crackle_skewness",
        default: 0.75,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Asymmetry and positive compression-shock bias controlling pressure derivative skewness.",
    },
    ParamMeta {
        id: 4,
        name: "rumble_decay_s",
        default: 1.2,
        min: 0.05,
        max: 30.0,
        unit: "s",
        description: "Exponential decay time constant of sub-bass thermal rumble and fireball energy.",
    },
    ParamMeta {
        id: 5,
        name: "pressure_scale_pa",
        default: 800.0,
        min: 0.0,
        max: 100_000.0,
        unit: "Pa",
        description: "Calibrated peak acoustic pressure scale in Pascals.",
    },
];

static FIREBALL_TURBULENCE_PORTS: [PortSpec; 2] = [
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

/// Static node descriptor for [`FireballTurbulence`].
pub static FIREBALL_TURBULENCE_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "FireballTurbulence",
    category: NodeCategory::BlastsBallistics,
    summary: "Multi-band thermal convection rumble and Ffowcs Williams positively-skewed acoustic crackle shocklet synthesizer in calibrated Pascals.",
    ports: &FIREBALL_TURBULENCE_PORTS,
};

#[derive(Clone, Copy, Debug)]
struct TurbulenceBand {
    filter: ZdfSvf,
    eddy_state: f64,
    eddy_coeff: f64,
    gain: f64,
    decay_exp: f64,
}

impl TurbulenceBand {
    const fn new() -> Self {
        Self {
            filter: ZdfSvf::new(),
            eddy_state: 0.0,
            eddy_coeff: 0.99,
            gain: 0.0,
            decay_exp: 1.0,
        }
    }

    fn reset(&mut self) {
        self.filter.reset();
        self.eddy_state = 0.0;
    }
}

/// A single Ffowcs Williams asymmetric micro-N-wave / Friedlander compression shocklet.
///
/// Exhibits a fast $C^2$ Hann-integral compression rise over `rise_s` followed by a slower
/// zero-DC exponential rarefaction recovery over `decay_s`, creating strongly positive
/// pressure-derivative skewness when `polarity > 0` and `decay_s >> rise_s`.
#[derive(Clone, Copy, Debug, Default)]
struct CrackleVoice {
    active: bool,
    sample_age: u64,
    amplitude_pa: f64,
    rise_s: f64,
    decay_s: f64,
    zero_dc_coeff: f64,
}

impl CrackleVoice {
    const fn inactive() -> Self {
        Self {
            active: false,
            sample_age: 0,
            amplitude_pa: 0.0,
            rise_s: 1.2e-4,
            decay_s: 1.2e-3,
            zero_dc_coeff: 1.05,
        }
    }

    #[inline]
    fn next_sample(&mut self, dt: f64) -> f64 {
        if !self.active {
            return 0.0;
        }
        let t = (self.sample_age as f64 + 0.5) * dt;
        self.sample_age += 1;

        if t < self.rise_s {
            let u = t / self.rise_s;
            let ramp = u - sin(TAU * u) / TAU;
            flush_denormal_f64(self.amplitude_pa * ramp)
        } else {
            let v = (t - self.rise_s) / self.decay_s;
            if v >= SHOCKLET_CUTOFF_EXP {
                self.active = false;
                return 0.0;
            }
            let val = self.amplitude_pa * (1.0 - self.zero_dc_coeff * v) * exp(-v);
            let flushed = flush_denormal_f64(val);
            if v > 2.0 && fabs(val) < DENORMAL_THRESHOLD_F64 {
                self.active = false;
                return 0.0;
            }
            flushed
        }
    }
}

/// Multi-band convective fireball rumble and Ffowcs Williams acoustic crackle generator.
#[derive(Clone, Debug)]
pub struct FireballTurbulence {
    config: FireballTurbulenceConfig,
    params: FireballTurbulenceParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    bands: Vec<TurbulenceBand>,
    crackle_voices: Vec<CrackleVoice>,
    rng_seed: [u8; 32],
    rng: NodeRng,
    // Dual-exponential thermal fireball envelope state (exact causal attack + rumble_decay_s).
    env_rise_state: f64,
    env_decay_state: f64,
    env_rise_coeff: f64,
    env_decay_coeff: f64,
    env_norm: f64,
    // Poisson inter-arrival countdown for crackle shocklets.
    time_to_next_crackle_s: f64,
    crackle_primed: bool,
}

impl FireballTurbulence {
    /// Creates a new [`FireballTurbulence`] after validating `config` and `params`.
    pub fn new(
        config: FireballTurbulenceConfig,
        params: FireballTurbulenceParams,
    ) -> Result<Self, DspError> {
        config.validate()?;
        params.validate()?;
        Ok(Self {
            config,
            params,
            sample_rate: SampleRate::HZ_48000,
            max_block_size: 0,
            bands: Vec::new(),
            crackle_voices: Vec::new(),
            rng_seed: [0u8; 32],
            rng: NodeRng::from_seed([0u8; 32]),
            env_rise_state: 0.0,
            env_decay_state: 0.0,
            env_rise_coeff: 0.0,
            env_decay_coeff: 0.0,
            env_norm: 1.0,
            time_to_next_crackle_s: 0.0,
            crackle_primed: false,
        })
    }

    /// Returns static parameter metadata for schema generation and validation.
    pub fn param_meta() -> &'static [ParamMeta] {
        &FIREBALL_TURBULENCE_PARAMS
    }

    pub fn config(&self) -> &FireballTurbulenceConfig {
        &self.config
    }

    pub fn params(&self) -> &FireballTurbulenceParams {
        &self.params
    }

    fn update_envelope_coeffs(&mut self) {
        let dt = self.sample_rate.inv_f64();
        let tau_d = clamp(self.params.rumble_decay_s, 0.05, 30.0);
        let tau_r = clamp(0.018 / self.params.expansion_rate, 0.002, 0.25 * tau_d);

        self.env_rise_coeff = exp(-dt / tau_r);
        self.env_decay_coeff = exp(-dt / tau_d);

        // Normalize peak of (exp(-t/tau_d) - exp(-t/tau_r)) to 1.0 for unit-velocity trigger.
        let t_peak = (tau_r * tau_d / (tau_d - tau_r)) * ln(tau_d / tau_r);
        let peak_val = exp(-t_peak / tau_d) - exp(-t_peak / tau_r);
        self.env_norm = if peak_val > 1.0e-9 {
            1.0 / peak_val
        } else {
            1.0
        };
    }

    fn update_band_coeffs(&mut self, env_level: f64) {
        let n = self.bands.len();
        if n == 0 {
            return;
        }
        let sr = self.sample_rate.as_f64();
        let dt = self.sample_rate.inv_f64();
        // Hot-gas speed of sound scales as sqrt(T), shifting convective eddy frequencies.
        let temp_scale = sqrt(self.params.gas_temp_k / 1800.0);
        // Cooling shift: bands drift slightly downward as the fireball expands and cools.
        let cool_factor = 0.72 + 0.28 * clamp(env_level, 0.0, 1.5);
        let f_lo = clamp(38.0 * temp_scale * cool_factor, 20.0, 200.0);
        let f_hi = clamp(
            1250.0 * temp_scale * cool_factor,
            f_lo * 2.5,
            (sr * 0.14).min(3200.0),
        );
        let log_ratio = ln(f_hi / f_lo);
        let inv_n_sqrt = 1.0 / sqrt(n as f64);

        for (i, band) in self.bands.iter_mut().enumerate() {
            let frac = if n > 1 {
                (i as f64) / ((n - 1) as f64)
            } else {
                0.0
            };
            let fc = f_lo * exp(frac * log_ratio);
            let q = if i == 0 { 0.85 } else { 1.35 + 0.45 * frac };
            let mode = if i == 0 {
                SvfMode::LowPass
            } else {
                SvfMode::BandPass
            };
            band.filter.set_params(mode, fc, q, 0.0, self.sample_rate);

            // Equalize per-band RMS across center frequency & Q with warm thermal rolloff.
            let bw_norm = if i == 0 {
                1.0 / sqrt(clamp(fc / sr, 2.0e-4, 0.5))
            } else {
                1.0 / sqrt(clamp(q * fc / sr, 2.0e-4, 0.5))
            };
            // Sub-bass thermal rumble carries highest pressure energy; upper bands roll off smoothly.
            let spectral_tilt = pow(1.0 + 3.0 * frac, -0.75);
            band.gain = 0.24 * inv_n_sqrt * bw_norm * spectral_tilt;
            // Higher bands decay faster while sub-bass thermal rumble lingers.
            band.decay_exp = 0.82 + 0.45 * frac;

            // Slow turbulent eddy modulation rate increases with band frequency and expansion_rate.
            let eddy_hz = clamp((1.8 + 10.0 * frac) * self.params.expansion_rate, 0.2, 60.0);
            band.eddy_coeff = exp(-TAU * eddy_hz * dt);
        }
    }

    fn alloc_crackle_slot(&self) -> Option<usize> {
        if self.crackle_voices.is_empty() {
            return None;
        }
        let mut slot = 0usize;
        let mut oldest_age = 0u64;
        for (idx, v) in self.crackle_voices.iter().enumerate() {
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

    fn spawn_crackle_shocklet(&mut self, env_level: f64, sample_rate: SampleRate) {
        if self.params.pressure_scale_pa <= 0.0 || env_level <= 1.0e-5 {
            return;
        }
        let Some(slot) = self.alloc_crackle_slot() else {
            return;
        };

        let dt = sample_rate.inv_f64();
        let skew = self.params.crackle_skewness;
        let temp_scale = sqrt(self.params.gas_temp_k / 1800.0);

        // Sharpness of compression front increases strongly with crackle_skewness.
        let min_rise_s = MIN_SHOCKLET_RISE_SAMPLES * dt;
        let base_rise_s = lerp(0.9e-3, 0.11e-3, skew) / clamp(temp_scale, 0.5, 2.0);
        let rise_jitter = self.rng.next_range_f64(0.82, 1.25);
        let rise_s = (base_rise_s * rise_jitter).max(min_rise_s);

        // Asymmetry ratio (recovery / rise): near-symmetric at skew=0, strongly asymmetric for skew>=0.5.
        let asym_ratio = lerp(1.5, 13.0, skew);
        let decay_s = rise_s * asym_ratio * self.rng.next_range_f64(0.8, 1.3);

        // Positive shock bias: symmetric 50/50 at skew=0, purely positive compression shocks for skew >= 0.35.
        let pos_prob = 0.5 + 0.5 * clamp(skew / 0.35, 0.0, 1.0);
        let polarity = if self.rng.next_f64() < pos_prob {
            1.0
        } else {
            -1.0
        };

        // Heavy-tailed turbulent shocklet intensity distribution.
        let u = self.rng.next_f64();
        let amp_var = 0.35 + 1.45 * u * u;
        let env_clamped = clamp(env_level, 0.0, 4.0);
        let amplitude_pa =
            polarity * 0.42 * self.params.pressure_scale_pa * pow(env_clamped, 0.9) * amp_var;

        // Exact zero-DC coefficient: integral of ramp (+0.5 * rise_s) + integral of (1 - c*v)*e^-v * decay_s = 0.
        let zero_dc_coeff = 1.0 + 0.5 * (rise_s / decay_s);

        self.crackle_voices[slot] = CrackleVoice {
            active: true,
            sample_age: 0,
            amplitude_pa,
            rise_s,
            decay_s,
            zero_dc_coeff,
        };
    }

    fn trigger_fireball(&mut self, velocity: f64, sample_rate: SampleRate) {
        let vel = clamp(if velocity.is_finite() { velocity } else { 0.0 }, 0.0, 10.0);
        if vel <= 0.0 {
            return;
        }
        self.env_rise_state = (self.env_rise_state + vel).min(12.0);
        self.env_decay_state = (self.env_decay_state + vel).min(12.0);
        if self.params.crackle_density > 0.0 {
            self.time_to_next_crackle_s =
                self.rng.next_exponential_f64(self.params.crackle_density);
            self.crackle_primed = true;
            // Seed an initial ignition crackle shocklet on trigger.
            self.spawn_crackle_shocklet(0.6 * vel, sample_rate);
        }
    }
}

impl DspNode for FireballTurbulence {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &FIREBALL_TURBULENCE_DESCRIPTOR
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<(), DspError> {
        if ctx.sample_rate.as_u32() == 0 {
            return Err(DspError::InvalidConfig("sample_rate must be > 0"));
        }
        if ctx.max_block_size == 0 {
            return Err(DspError::InvalidConfig("max_block_size must be > 0"));
        }
        self.config.validate()?;
        self.params.validate()?;

        self.sample_rate = ctx.sample_rate;
        self.max_block_size = ctx.max_block_size;
        self.bands = vec![TurbulenceBand::new(); self.config.band_count];
        self.crackle_voices = vec![CrackleVoice::inactive(); MAX_CRACKLE_VOICES];
        self.rng_seed =
            NodeRng::derive_seed(ctx.global_seed, "node", &ctx.node_id, ctx.variation_index);
        self.rng = NodeRng::from_seed(self.rng_seed);

        self.env_rise_state = 0.0;
        self.env_decay_state = 0.0;
        self.time_to_next_crackle_s = 0.0;
        self.crackle_primed = false;

        self.update_envelope_coeffs();
        self.update_band_coeffs(1.0);
        Ok(())
    }

    fn reset(&mut self) {
        for band in self.bands.iter_mut() {
            band.reset();
        }
        for voice in self.crackle_voices.iter_mut() {
            *voice = CrackleVoice::inactive();
        }
        self.rng = NodeRng::from_seed(self.rng_seed);
        self.env_rise_state = 0.0;
        self.env_decay_state = 0.0;
        self.time_to_next_crackle_s = 0.0;
        self.crackle_primed = false;
        self.update_envelope_coeffs();
        self.update_band_coeffs(1.0);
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
                node: FIREBALL_TURBULENCE_DESCRIPTOR.type_name,
            })?;
        if out.len() < frames {
            return Err(DspError::PortMismatch {
                node: FIREBALL_TURBULENCE_DESCRIPTOR.type_name,
            });
        }
        if frames == 0 {
            return Ok(());
        }

        self.update_envelope_coeffs();
        let block_env = self.env_norm * (self.env_decay_state - self.env_rise_state).max(0.0);
        self.update_band_coeffs(block_env);

        let dt = ctx.sample_rate.inv_f64();
        let has_events = !ctx.events.is_empty();
        let pressure_scale = self.params.pressure_scale_pa;
        let crackle_density = self.params.crackle_density;

        for (sample_idx, out_sample) in out[..frames].iter_mut().enumerate() {
            if has_events {
                for ev in ctx.events.iter() {
                    if ev.sample_offset == sample_idx {
                        self.trigger_fireball(ev.payload.velocity, ctx.sample_rate);
                    }
                }
            }

            // Advance causal thermal fireball envelope.
            let env = flush_denormal_f64(
                self.env_norm * (self.env_decay_state - self.env_rise_state).max(0.0),
            );
            self.env_rise_state = flush_denormal_f64(self.env_rise_state * self.env_rise_coeff);
            self.env_decay_state = flush_denormal_f64(self.env_decay_state * self.env_decay_coeff);

            // 1. Multi-band convective turbulence + sub-bass thermal rumble.
            let mut turb_sum = 0.0f64;
            if env > 1.0e-12 && pressure_scale > 0.0 {
                let env_capped = clamp(env, 0.0, 4.0);
                for band in self.bands.iter_mut() {
                    let eddy_noise = self.rng.next_bipolar_f64();
                    band.eddy_state = flush_denormal_f64(
                        band.eddy_coeff * band.eddy_state + (1.0 - band.eddy_coeff) * eddy_noise,
                    );
                    let eddy_mod = clamp(0.70 + 1.2 * band.eddy_state, 0.25, 1.5);
                    let band_env = pow(env_capped, band.decay_exp);
                    let white = self.rng.next_bipolar_f64();
                    let filtered = band.filter.process_sample(white);
                    turb_sum += filtered * band.gain * eddy_mod * band_env;
                }
                turb_sum *= pressure_scale;
            } else {
                // Keep filter states decaying cleanly to zero when inactive.
                for band in self.bands.iter_mut() {
                    let _ = band.filter.process_sample(0.0);
                }
            }

            // 2. Poisson-distributed Ffowcs Williams acoustic crackle shocklets.
            if crackle_density > 0.0 && env > 1.0e-4 {
                let eff_rate = crackle_density * (0.20 + 0.80 * clamp(env, 0.0, 2.0));
                if !self.crackle_primed {
                    self.time_to_next_crackle_s = self.rng.next_exponential_f64(eff_rate);
                    self.crackle_primed = true;
                }
                self.time_to_next_crackle_s -= dt;
                let mut spawned = 0usize;
                while self.time_to_next_crackle_s <= 0.0 && spawned < MAX_SPAWNS_PER_SAMPLE {
                    self.spawn_crackle_shocklet(env, ctx.sample_rate);
                    self.time_to_next_crackle_s += self.rng.next_exponential_f64(eff_rate);
                    spawned += 1;
                }
                if self.time_to_next_crackle_s < 0.0 {
                    self.time_to_next_crackle_s = 0.0;
                }
            } else if env <= 1.0e-4 {
                self.crackle_primed = false;
            }

            let mut crackle_sum = 0.0f64;
            for voice in self.crackle_voices.iter_mut() {
                if voice.active {
                    crackle_sum += voice.next_sample(dt);
                }
            }

            *out_sample = flush_denormal_f64(turb_sum + crackle_sum) as f32;
        }

        if let Err(sample_offset) = validate_block_finite(&out[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "gas_temp_k" => Some(0),
            "expansion_rate" => Some(1),
            "crackle_density" => Some(2),
            "crackle_skewness" => Some(3),
            "rumble_decay_s" => Some(4),
            "pressure_scale_pa" => Some(5),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        let meta = FIREBALL_TURBULENCE_PARAMS
            .get(id)
            .ok_or(DspError::UnknownParam(
                "unknown FireballTurbulence param id",
            ))?;
        let valid = meta.validate(value)?;
        match id {
            0 => self.params.gas_temp_k = valid,
            1 => self.params.expansion_rate = valid,
            2 => {
                self.params.crackle_density = valid;
                if valid <= 0.0 {
                    self.crackle_primed = false;
                    self.time_to_next_crackle_s = 0.0;
                } else if self.crackle_primed && self.time_to_next_crackle_s > 4.0 / valid {
                    self.time_to_next_crackle_s = self.rng.next_exponential_f64(valid);
                }
            }
            3 => self.params.crackle_skewness = valid,
            4 => self.params.rumble_decay_s = valid,
            5 => self.params.pressure_scale_pa = valid,
            _ => {
                return Err(DspError::UnknownParam(
                    "unknown FireballTurbulence param id",
                ));
            }
        }
        Ok(())
    }
}
