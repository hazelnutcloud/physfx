//! Minnaert acoustic bubble resonance & liquid stream synthesizer (`MinnaertBubbleStream`).
//!
//! Models rain, pouring water, splashes, streams, and underwater bubble clouds using Van den Doel /
//! Minnaert liquid acoustics with a fixed-capacity voice pool (`<= 128` voices allocated once in
//! `prepare()`, strictly **zero heap allocations** in `process()` even under full saturation):
//! - Exact Minnaert bubble frequency $f_0 = \frac{1}{2\pi R}\sqrt{\frac{3\gamma P_h}{\rho}}$ with
//!   hydrostatic depth pressure and Laplace surface tension $2\sigma / R$ (~3.26–3.29 kHz for
//!   $R = 1\text{ mm}$ at sea level in water).
//! - Power-law radius sampling $p(R) \propto R^{-\alpha}$ via deterministic inverse-CDF on
//!   `[min(r_min, r_max), max(r_min, r_max)]` driven by an inhomogeneous Poisson hazard stream.
//! - Physical radiation + viscous + thermal bubble damping, rising pitch chirp
//!   $f(t) = f_0 (1 + \xi (1 - e^{-d t}))$ clamped safely below Nyquist, soft `sin^2` cavity
//!   pinch-off attack micro-transient, and a continuous multi-band `ZdfSvf` `flow_turbulence` bed.

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use physfx_core::dsp::{SvfMode, ZdfSvf, validate_block_finite};
use physfx_core::math::{PI, TAU, clamp, exp, fabs, flush_denormal_f64, pow, sin, sqrt};
use physfx_core::prelude::{
    AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, NodeRng, OnePoleSmoother,
    PortDirection, PortSpec, PortType, PrepareContext, ProcessContext, SampleRate, SignalDomain,
};

use crate::ParamMeta;

/// Maximum configurable fixed voice-pool capacity for [`MinnaertBubbleStream`].
pub const MAX_BUBBLE_VOICES: usize = 128;

/// Standard sea-level atmospheric pressure in Pascals.
const ATM_PRESSURE_PA: f64 = 101_325.0;

/// Standard gravitational acceleration in m/s^2.
const GRAVITY_MPS2: f64 = 9.806_65;

/// Polytropic / adiabatic gas index for air bubbles ($\gamma = 1.4$).
const GAMMA_AIR: f64 = 1.4;

/// Maximum Poisson bubble spawns per sample (O(1) bounded hot-path execution).
const MAX_SPAWNS_PER_SAMPLE: usize = 4;

/// Control-rate sub-block stride (samples) for smoothly updating turbulent flow bed SVFs.
const COEFF_UPDATE_STRIDE: usize = 8;

/// Voice envelope deactivation threshold (-100 dB relative to initial bubble peak).
const VOICE_SILENCE_ENV: f64 = 1.0e-5;

fn default_max_voices() -> usize {
    64
}

fn default_fluid_density_kg_m3() -> f64 {
    998.0
}

fn default_surface_tension() -> f64 {
    0.0728
}

/// Init-time structural configuration for [`MinnaertBubbleStream`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MinnaertBubbleStreamConfig {
    /// Fixed voice-pool capacity pre-allocated in `prepare()` (`1..=128`, default `64`).
    #[serde(default = "default_max_voices")]
    pub max_voices: usize,
    /// Liquid mass density $\rho$ in $\text{kg/m}^3$ (`500.0..=2000.0`, default `998.0` for water).
    #[serde(default = "default_fluid_density_kg_m3")]
    pub fluid_density_kg_m3: f64,
    /// Liquid surface tension $\sigma$ in N/m (`0.005..=0.5`, default `0.0728` for water at 20°C).
    #[serde(default = "default_surface_tension")]
    pub surface_tension: f64,
}

impl Default for MinnaertBubbleStreamConfig {
    fn default() -> Self {
        Self {
            max_voices: 64,
            fluid_density_kg_m3: 998.0,
            surface_tension: 0.0728,
        }
    }
}

impl MinnaertBubbleStreamConfig {
    pub fn validate(&self) -> Result<(), DspError> {
        if self.max_voices < 1 || self.max_voices > MAX_BUBBLE_VOICES {
            return Err(DspError::InvalidConfig("max_voices must be in 1..=128"));
        }
        if !self.fluid_density_kg_m3.is_finite()
            || self.fluid_density_kg_m3 < 500.0
            || self.fluid_density_kg_m3 > 2_000.0
        {
            return Err(DspError::InvalidConfig(
                "fluid_density_kg_m3 must be finite and in 500.0..=2000.0",
            ));
        }
        if !self.surface_tension.is_finite()
            || self.surface_tension < 0.005
            || self.surface_tension > 0.5
        {
            return Err(DspError::InvalidConfig(
                "surface_tension must be finite and in 0.005..=0.5",
            ));
        }
        Ok(())
    }
}

/// Runtime modulatable parameters for [`MinnaertBubbleStream`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MinnaertBubbleStreamParams {
    /// Mean Poisson bubble formation rate in Hz (`0.0..=2000.0`, default `85.0`).
    pub bubble_rate_hz: f64,
    /// Minimum bubble radius in millimeters (`0.2..=30.0`, default `0.8`).
    pub radius_min_mm: f64,
    /// Maximum bubble radius in millimeters (`0.3..=50.0`, default `4.5`).
    pub radius_max_mm: f64,
    /// Power-law radius distribution exponent $\alpha$ in $p(R) \propto R^{-\alpha}$ (`0.5..=5.0`, default `2.5`).
    pub radius_exponent: f64,
    /// Fractional rising pitch chirp strength (`0.0..=2.0`, default `0.18`).
    pub chirp_rate: f64,
    /// Continuous turbulent liquid rush bed mix (`0.0..=1.0`, default `0.35`).
    pub flow_turbulence: f64,
    /// Submersion depth below free surface in meters (`0.0..=100.0`, default `0.05`).
    pub submersion_depth_m: f64,
    /// Calibrated acoustic pressure output scale in Pascals (`0.0..=10000.0`, default `1.5`).
    pub pressure_scale_pa: f64,
}

impl Default for MinnaertBubbleStreamParams {
    fn default() -> Self {
        Self {
            bubble_rate_hz: 85.0,
            radius_min_mm: 0.8,
            radius_max_mm: 4.5,
            radius_exponent: 2.5,
            chirp_rate: 0.18,
            flow_turbulence: 0.35,
            submersion_depth_m: 0.05,
            pressure_scale_pa: 1.5,
        }
    }
}

impl MinnaertBubbleStreamParams {
    pub fn validate(&self) -> Result<(), DspError> {
        MINNAERT_BUBBLE_STREAM_PARAMS[0].validate(self.bubble_rate_hz)?;
        MINNAERT_BUBBLE_STREAM_PARAMS[1].validate(self.radius_min_mm)?;
        MINNAERT_BUBBLE_STREAM_PARAMS[2].validate(self.radius_max_mm)?;
        MINNAERT_BUBBLE_STREAM_PARAMS[3].validate(self.radius_exponent)?;
        MINNAERT_BUBBLE_STREAM_PARAMS[4].validate(self.chirp_rate)?;
        MINNAERT_BUBBLE_STREAM_PARAMS[5].validate(self.flow_turbulence)?;
        MINNAERT_BUBBLE_STREAM_PARAMS[6].validate(self.submersion_depth_m)?;
        MINNAERT_BUBBLE_STREAM_PARAMS[7].validate(self.pressure_scale_pa)?;
        Ok(())
    }
}

/// Physical parameter metadata table for [`MinnaertBubbleStream`].
pub static MINNAERT_BUBBLE_STREAM_PARAMS: [ParamMeta; 8] = [
    ParamMeta {
        id: 0,
        name: "bubble_rate_hz",
        default: 85.0,
        min: 0.0,
        max: 2_000.0,
        unit: "Hz",
        description: "Mean Poisson bubble formation rate (drops/bubbles per second).",
    },
    ParamMeta {
        id: 1,
        name: "radius_min_mm",
        default: 0.8,
        min: 0.2,
        max: 30.0,
        unit: "mm",
        description: "Minimum bubble radius in millimeters (sets upper Minnaert frequency bound).",
    },
    ParamMeta {
        id: 2,
        name: "radius_max_mm",
        default: 4.5,
        min: 0.3,
        max: 50.0,
        unit: "mm",
        description: "Maximum bubble radius in millimeters (sets lower Minnaert frequency bound).",
    },
    ParamMeta {
        id: 3,
        name: "radius_exponent",
        default: 2.5,
        min: 0.5,
        max: 5.0,
        unit: "dimensionless",
        description: "Power-law bubble size distribution exponent alpha in p(R) ~ R^(-alpha).",
    },
    ParamMeta {
        id: 4,
        name: "chirp_rate",
        default: 0.18,
        min: 0.0,
        max: 2.0,
        unit: "dimensionless",
        description: "Rising pitch chirp factor as bubbles pinch off and ascend toward the free surface.",
    },
    ParamMeta {
        id: 5,
        name: "flow_turbulence",
        default: 0.35,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Continuous multi-band turbulent water rush bed mix (0.0 = pure bubbles only).",
    },
    ParamMeta {
        id: 6,
        name: "submersion_depth_m",
        default: 0.05,
        min: 0.0,
        max: 100.0,
        unit: "m",
        description: "Hydrostatic submersion depth increasing equilibrium pressure and Minnaert frequency.",
    },
    ParamMeta {
        id: 7,
        name: "pressure_scale_pa",
        default: 1.5,
        min: 0.0,
        max: 10_000.0,
        unit: "Pa",
        description: "Calibrated acoustic pressure output scale in Pascals.",
    },
];

static MINNAERT_BUBBLE_STREAM_PORTS: [PortSpec; 1] = [PortSpec {
    name: "out",
    port_type: PortType::AudioMono,
    direction: PortDirection::Output,
    domain: SignalDomain::PressurePa,
}];

/// Static node descriptor for [`MinnaertBubbleStream`].
pub static MINNAERT_BUBBLE_STREAM_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "MinnaertBubbleStream",
    category: NodeCategory::FluidsWindElectrical,
    summary: "Fixed-capacity zero-alloc Minnaert bubble resonance voice pool with power-law radius distribution, rising pitch chirp, cavity onset transients, and turbulent liquid flow bed in calibrated Pascals.",
    ports: &MINNAERT_BUBBLE_STREAM_PORTS,
};

/// Computes the exact physical Minnaert bubble resonance frequency in Hz:
///
/// $$P_h = 101325 + \rho g h + \frac{2\sigma}{R}, \qquad
///   f_0 = \frac{1}{2\pi R}\sqrt{\frac{3\gamma P_h}{\rho}}$$
///
/// For $R = 1.0\text{ mm}$ in sea-level water ($\rho = 998\text{ kg/m}^3$, $\sigma = 0.0728\text{ N/m}$,
/// $h = 0\text{ m}$), this yields $\approx 3288.9\text{ Hz}$.
#[inline]
pub fn minnaert_frequency_hz(
    radius_mm: f64,
    fluid_density_kg_m3: f64,
    surface_tension: f64,
    submersion_depth_m: f64,
) -> f64 {
    if !radius_mm.is_finite()
        || !fluid_density_kg_m3.is_finite()
        || !surface_tension.is_finite()
        || !submersion_depth_m.is_finite()
        || radius_mm <= 0.0
        || fluid_density_kg_m3 <= 0.0
    {
        return 0.0;
    }
    let r_m = radius_mm * 1.0e-3;
    let depth = submersion_depth_m.max(0.0);
    let sigma = surface_tension.max(0.0);
    let p_h = ATM_PRESSURE_PA + fluid_density_kg_m3 * GRAVITY_MPS2 * depth + (2.0 * sigma) / r_m;
    (1.0 / (TAU * r_m)) * sqrt((3.0 * GAMMA_AIR * p_h) / fluid_density_kg_m3)
}

/// Smooth anti-aliasing gain rolloff reaching `0.0` at `0.47 * sr`.
#[inline]
fn nyquist_fade(freq_hz: f64, sr: f64) -> f64 {
    let f_lo = sr * 0.42;
    let f_hi = sr * 0.47;
    if freq_hz <= 0.0 || freq_hz >= f_hi {
        0.0
    } else if freq_hz <= f_lo {
        1.0
    } else {
        let u = (f_hi - freq_hz) / (f_hi - f_lo);
        u * u * (3.0 - 2.0 * u)
    }
}

/// Single damped, chirping Minnaert bubble voice (Copy, zero heap allocations).
#[derive(Clone, Copy, Debug, Default)]
struct BubbleVoice {
    active: bool,
    age_samples: u64,
    attack_samples: u64,
    f0_hz: f64,
    chirp_rate: f64,
    amplitude: f64,
    env: f64,
    decay_mul: f64,
    cavity_env: f64,
    cavity_decay_mul: f64,
    phase_rad: f64,
}

impl BubbleVoice {
    const fn inactive() -> Self {
        Self {
            active: false,
            age_samples: 0,
            attack_samples: 1,
            f0_hz: 1_000.0,
            chirp_rate: 0.0,
            amplitude: 0.0,
            env: 0.0,
            decay_mul: 0.0,
            cavity_env: 0.0,
            cavity_decay_mul: 0.0,
            phase_rad: 0.0,
        }
    }

    #[inline]
    fn current_level(&self) -> f64 {
        self.amplitude * self.env
    }

    #[inline]
    fn next_sample(&mut self, dt: f64, sr: f64) -> f64 {
        if !self.active {
            return 0.0;
        }
        let max_freq = sr * 0.47;
        // Exact exponential rising chirp f(t) = f0 * (1 + chirp_rate * (1 - exp(-d * t)))
        // using env == exp(-d * t) with zero per-sample exp() calls.
        let f_inst = (self.f0_hz * (1.0 + self.chirp_rate * (1.0 - self.env))).min(max_freq);
        self.phase_rad += TAU * f_inst * dt;
        if self.phase_rad >= TAU {
            self.phase_rad -= TAU;
        }

        // Smooth sin^2 onset ramp over ~0.65 bubble cycles (Rayleigh pinch-off / click suppression).
        let attack = if self.age_samples < self.attack_samples {
            let u = ((self.age_samples as f64) + 0.5) / (self.attack_samples as f64);
            let s = sin(0.5 * PI * u);
            s * s
        } else {
            1.0
        };

        let mut sig = sin(self.phase_rad);
        // Subtle scale-invariant meniscus pinch-off 2nd-harmonic micro-transient (band-limited).
        if self.cavity_env > 1.0e-5 && 2.0 * f_inst < sr * 0.44 {
            sig += 0.07 * self.cavity_env * sin(2.0 * self.phase_rad);
        }

        let fade = nyquist_fade(f_inst, sr);
        let out = self.amplitude * attack * self.env * fade * sig;

        self.age_samples += 1;
        self.env = flush_denormal_f64(self.env * self.decay_mul);
        self.cavity_env = flush_denormal_f64(self.cavity_env * self.cavity_decay_mul);
        if self.env < VOICE_SILENCE_ENV {
            self.active = false;
        }
        flush_denormal_f64(out)
    }
}

/// Minnaert bubble stream & turbulent liquid synthesizer (`AudioMono`, calibrated `PressurePa`).
#[derive(Clone, Debug)]
pub struct MinnaertBubbleStream {
    config: MinnaertBubbleStreamConfig,
    params: MinnaertBubbleStreamParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    rng_seed: [u8; 32],
    rng: NodeRng,
    // Fixed-capacity voice pool pre-allocated in prepare() (<= 128 voices)
    voices: Vec<BubbleVoice>,
    // Inhomogeneous Poisson unit-exponential hazard accumulator
    hazard_remaining: f64,
    // Parameter smoothers
    rate_sm: OnePoleSmoother,
    r_min_sm: OnePoleSmoother,
    r_max_sm: OnePoleSmoother,
    exp_sm: OnePoleSmoother,
    chirp_sm: OnePoleSmoother,
    turb_sm: OnePoleSmoother,
    depth_sm: OnePoleSmoother,
    pressure_sm: OnePoleSmoother,
    // Continuous multi-band turbulent water rush bed
    flow_low_lp: ZdfSvf,
    flow_mid_bp: ZdfSvf,
    flow_hi_bp: ZdfSvf,
    flow_low_gain: f64,
    flow_mid_gain: f64,
    flow_hi_gain: f64,
    eddy_state: f64,
    eddy_coeff: f64,
    gurgle_state: f64,
    gurgle_coeff: f64,
}

impl MinnaertBubbleStream {
    /// Creates a new [`MinnaertBubbleStream`] after validating `config` and `params`.
    pub fn new(
        config: MinnaertBubbleStreamConfig,
        params: MinnaertBubbleStreamParams,
    ) -> Result<Self, DspError> {
        config.validate()?;
        params.validate()?;
        let sr = SampleRate::HZ_48000;
        Ok(Self {
            config,
            params,
            sample_rate: sr,
            max_block_size: 0,
            rng_seed: [0u8; 32],
            rng: NodeRng::from_seed([0u8; 32]),
            voices: Vec::new(),
            hazard_remaining: 1.0,
            rate_sm: OnePoleSmoother::new(params.bubble_rate_hz, 5.0, sr),
            r_min_sm: OnePoleSmoother::new(params.radius_min_mm, 5.0, sr),
            r_max_sm: OnePoleSmoother::new(params.radius_max_mm, 5.0, sr),
            exp_sm: OnePoleSmoother::new(params.radius_exponent, 5.0, sr),
            chirp_sm: OnePoleSmoother::new(params.chirp_rate, 5.0, sr),
            turb_sm: OnePoleSmoother::new(params.flow_turbulence, 5.0, sr),
            depth_sm: OnePoleSmoother::new(params.submersion_depth_m, 5.0, sr),
            pressure_sm: OnePoleSmoother::new(params.pressure_scale_pa, 5.0, sr),
            flow_low_lp: ZdfSvf::new(),
            flow_mid_bp: ZdfSvf::new(),
            flow_hi_bp: ZdfSvf::new(),
            flow_low_gain: 0.0,
            flow_mid_gain: 0.0,
            flow_hi_gain: 0.0,
            eddy_state: 0.0,
            eddy_coeff: 0.999,
            gurgle_state: 0.0,
            gurgle_coeff: 0.9995,
        })
    }

    /// Returns static parameter metadata for schema generation and validation.
    pub fn param_meta() -> &'static [ParamMeta] {
        &MINNAERT_BUBBLE_STREAM_PARAMS
    }

    pub fn config(&self) -> &MinnaertBubbleStreamConfig {
        &self.config
    }

    pub fn params(&self) -> &MinnaertBubbleStreamParams {
        &self.params
    }

    /// Returns the number of currently active voices in the fixed voice pool.
    pub fn active_voice_count(&self) -> usize {
        self.voices.iter().filter(|v| v.active).count()
    }

    /// Returns the fixed pre-allocated voice pool capacity (`<= 128`).
    pub fn voice_capacity(&self) -> usize {
        self.voices.len()
    }

    fn update_flow_filters(&mut self, r_min_mm: f64, r_max_mm: f64) {
        let sr = self.sample_rate.as_f64();
        let nyq_safe = sr * 0.42;
        let r_lo = r_min_mm.min(r_max_mm).max(0.2);
        let r_hi = r_min_mm.max(r_max_mm).max(r_lo);
        let r_mid = sqrt(r_lo * r_hi);
        let scale = clamp(1.9 / r_mid, 0.25, 3.0);

        let f_low = clamp(260.0 * sqrt(scale), 95.0, nyq_safe * 0.42);
        let f_mid = clamp(980.0 * sqrt(scale), 360.0, nyq_safe * 0.70);
        let f_hi = clamp(2_950.0 * sqrt(scale), 1_050.0, nyq_safe * 0.88);

        self.flow_low_lp
            .set_params(SvfMode::LowPass, f_low, 0.707, 0.0, self.sample_rate);
        self.flow_mid_bp
            .set_params(SvfMode::BandPass, f_mid, 0.80, 0.0, self.sample_rate);
        self.flow_hi_bp
            .set_params(SvfMode::BandPass, f_hi, 0.85, 0.0, self.sample_rate);

        let bw_low = sqrt(clamp(f_low / sr, 1.0e-4, 0.5));
        let bw_mid = sqrt(clamp(f_mid * 0.80 / sr, 1.0e-4, 10.0));
        let bw_hi = sqrt(clamp(f_hi * 0.85 / sr, 1.0e-4, 10.0));

        // Warm natural liquid rush tilt: rich low-mid splash body, tamed high-frequency fizz.
        self.flow_low_gain = 0.36 / bw_low.max(1.0e-3);
        self.flow_mid_gain = 0.30 / bw_mid.max(1.0e-3);
        self.flow_hi_gain = 0.095 / bw_hi.max(1.0e-3);
    }

    #[inline]
    fn sample_radius_mm(&mut self, r_min_mm: f64, r_max_mm: f64, exponent: f64) -> f64 {
        let r_lo = r_min_mm.min(r_max_mm);
        let r_hi = r_min_mm.max(r_max_mm);
        if r_hi <= r_lo + 1.0e-9 {
            return r_lo;
        }
        let u = self.rng.next_f64();
        if fabs(exponent - 1.0) < 1.0e-6 {
            r_lo * pow(r_hi / r_lo, u)
        } else {
            let p = 1.0 - exponent;
            let a = pow(r_lo, p);
            let b = pow(r_hi, p);
            let interp = clamp(a + u * (b - a), a.min(b), a.max(b));
            clamp(pow(interp, 1.0 / p), r_lo, r_hi)
        }
    }

    fn spawn_bubble(
        &mut self,
        r_min_mm: f64,
        r_max_mm: f64,
        exponent: f64,
        chirp_rate: f64,
        depth_m: f64,
    ) {
        if self.voices.is_empty() {
            return;
        }
        let r_mm = self.sample_radius_mm(r_min_mm, r_max_mm, exponent);
        let f0 = minnaert_frequency_hz(
            r_mm,
            self.config.fluid_density_kg_m3,
            self.config.surface_tension,
            depth_m,
        );
        let sr = self.sample_rate.as_f64();
        let dt = self.sample_rate.inv_f64();

        // Always consume deterministic jitter draw so voice sequences stay aligned across radius scales.
        let amp_jitter = self.rng.next_range_f64(0.65, 1.35);

        if f0 <= 5.0 || f0 >= sr * 0.47 {
            return;
        }

        // Physical bubble damping: acoustic radiation (~1/R) + viscous/thermal (~1/R^1.5).
        // Scales inversely with radius so small high-pitched bubbles damp faster than large glugs.
        let r_m = r_mm * 1.0e-3;
        let d_rad = 0.13 / r_m;
        let d_visc_therm = 0.0072 / (r_m * sqrt(r_m));
        let damping_s_inv = clamp(d_rad + d_visc_therm, 2.0, sr * 0.25);

        // Select first inactive slot, or deterministically steal the quietest (tie-break: oldest) voice.
        let mut slot = 0usize;
        let mut min_level = f64::INFINITY;
        let mut oldest_tie = 0u64;
        for (idx, v) in self.voices.iter().enumerate() {
            if !v.active {
                slot = idx;
                break;
            }
            let lvl = v.current_level();
            if lvl < min_level || (lvl == min_level && v.age_samples > oldest_tie) {
                min_level = lvl;
                oldest_tie = v.age_samples;
                slot = idx;
            }
        }

        // Bubble acoustic pressure scales cleanly as a physical power law R^1.45: gives larger
        // warmer glugging bubbles natural acoustic weight over tiny high-pitched plinks while
        // preserving the exact scale-invariant 1/R Minnaert centroid law!
        let amplitude = 0.30 * pow(r_mm / 1.8, 1.45) * amp_jitter;
        let attack_s = clamp(0.75 / f0, 2.5 * dt, 0.009);
        let attack_samples = (attack_s * sr).max(2.0) as u64;
        let cavity_tau = clamp(0.35 / f0, 2.0 * dt, 0.005);

        self.voices[slot] = BubbleVoice {
            active: true,
            age_samples: 0,
            attack_samples,
            f0_hz: f0,
            chirp_rate,
            amplitude,
            env: 1.0,
            decay_mul: exp(-damping_s_inv * dt),
            cavity_env: 1.0,
            cavity_decay_mul: exp(-dt / cavity_tau),
            phase_rad: 0.0,
        };
    }
}

impl DspNode for MinnaertBubbleStream {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &MINNAERT_BUBBLE_STREAM_DESCRIPTOR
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
        self.rng_seed =
            NodeRng::derive_seed(ctx.global_seed, "node", &ctx.node_id, ctx.variation_index);

        // Pre-allocate exact fixed-capacity voice pool once in prepare().
        self.voices = vec![BubbleVoice::inactive(); self.config.max_voices];

        self.rate_sm = OnePoleSmoother::new(self.params.bubble_rate_hz, 5.0, ctx.sample_rate);
        self.r_min_sm = OnePoleSmoother::new(self.params.radius_min_mm, 5.0, ctx.sample_rate);
        self.r_max_sm = OnePoleSmoother::new(self.params.radius_max_mm, 5.0, ctx.sample_rate);
        self.exp_sm = OnePoleSmoother::new(self.params.radius_exponent, 5.0, ctx.sample_rate);
        self.chirp_sm = OnePoleSmoother::new(self.params.chirp_rate, 5.0, ctx.sample_rate);
        self.turb_sm = OnePoleSmoother::new(self.params.flow_turbulence, 5.0, ctx.sample_rate);
        self.depth_sm = OnePoleSmoother::new(self.params.submersion_depth_m, 5.0, ctx.sample_rate);
        self.pressure_sm =
            OnePoleSmoother::new(self.params.pressure_scale_pa, 5.0, ctx.sample_rate);

        // Multi-timescale liquid surge (~4.5 Hz eddy) & slower sloshing/gurgle (~1.8 Hz) filters.
        self.eddy_coeff = exp(-TAU * 4.5 * ctx.sample_rate.inv_f64());
        self.gurgle_coeff = exp(-TAU * 1.8 * ctx.sample_rate.inv_f64());

        self.reset();
        Ok(())
    }

    fn reset(&mut self) {
        self.rng = NodeRng::from_seed(self.rng_seed);
        for voice in self.voices.iter_mut() {
            *voice = BubbleVoice::inactive();
        }
        self.hazard_remaining = self.rng.next_exponential_f64(1.0);
        self.rate_sm.reset(self.params.bubble_rate_hz);
        self.r_min_sm.reset(self.params.radius_min_mm);
        self.r_max_sm.reset(self.params.radius_max_mm);
        self.exp_sm.reset(self.params.radius_exponent);
        self.chirp_sm.reset(self.params.chirp_rate);
        self.turb_sm.reset(self.params.flow_turbulence);
        self.depth_sm.reset(self.params.submersion_depth_m);
        self.pressure_sm.reset(self.params.pressure_scale_pa);
        self.flow_low_lp.reset();
        self.flow_mid_bp.reset();
        self.flow_hi_bp.reset();
        self.eddy_state = 0.0;
        self.gurgle_state = 0.0;
        self.update_flow_filters(self.params.radius_min_mm, self.params.radius_max_mm);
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
                node: MINNAERT_BUBBLE_STREAM_DESCRIPTOR.type_name,
            })?;
        if out.len() < frames {
            return Err(DspError::PortMismatch {
                node: MINNAERT_BUBBLE_STREAM_DESCRIPTOR.type_name,
            });
        }
        if frames == 0 {
            return Ok(());
        }

        let sr = self.sample_rate.as_f64();
        let dt = self.sample_rate.inv_f64();
        let eddy_c = self.eddy_coeff;
        let one_minus_eddy = 1.0 - eddy_c;
        let gurgle_c = self.gurgle_coeff;
        let one_minus_gurgle = 1.0 - gurgle_c;

        for (sample_idx, out_sample) in out[..frames].iter_mut().enumerate() {
            let rate_hz = self.rate_sm.next_sample();
            let r_min = self.r_min_sm.next_sample();
            let r_max = self.r_max_sm.next_sample();
            let radius_exp = self.exp_sm.next_sample();
            let chirp_rate = self.chirp_sm.next_sample();
            let flow_turb = self.turb_sm.next_sample();
            let depth_m = self.depth_sm.next_sample();
            let pressure_scale = self.pressure_sm.next_sample();

            if sample_idx % COEFF_UPDATE_STRIDE == 0 {
                self.update_flow_filters(r_min, r_max);
            }

            // Organic liquid sloshing/gurgling surge modulation (clusters bubble bursts naturally
            // without changing radius distribution or 1/R spectral centroid scaling).
            let n_gurgle = self.rng.next_bipolar_f64();
            self.gurgle_state = flush_denormal_f64(
                gurgle_c * self.gurgle_state + one_minus_gurgle * n_gurgle * 5.0,
            );
            let burst_mod = clamp(1.0 + 0.28 * self.gurgle_state, 0.55, 1.55);

            // 1. Inhomogeneous Poisson bubble arrival stream (zero allocations).
            if rate_hz > 0.0 {
                self.hazard_remaining -= rate_hz * burst_mod * dt;
                let mut spawns = 0usize;
                while self.hazard_remaining <= 0.0 && spawns < MAX_SPAWNS_PER_SAMPLE {
                    self.spawn_bubble(r_min, r_max, radius_exp, chirp_rate, depth_m);
                    self.hazard_remaining += self.rng.next_exponential_f64(1.0);
                    spawns += 1;
                }
                if self.hazard_remaining < 0.0 {
                    self.hazard_remaining = 0.0;
                }
            }

            // 2. Sum active Minnaert bubble voices from pre-allocated pool.
            let mut bubble_sum = 0.0f64;
            for voice in self.voices.iter_mut() {
                if voice.active {
                    bubble_sum += voice.next_sample(dt, sr);
                }
            }

            // 3. Continuous multi-band turbulent water rush bed (strictly 0 when flow_turbulence == 0).
            let flow_bed = if flow_turb > 1.0e-9 {
                let n_eddy = self.rng.next_bipolar_f64();
                self.eddy_state =
                    flush_denormal_f64(eddy_c * self.eddy_state + one_minus_eddy * n_eddy * 3.8);
                let eddy_mod =
                    clamp(1.0 + 0.30 * self.eddy_state + 0.24 * self.gurgle_state, 0.40, 1.85);

                let n_lo = self.rng.next_bipolar_f64();
                let n_mid = self.rng.next_bipolar_f64();
                let n_hi = self.rng.next_bipolar_f64();
                let lo = self.flow_low_lp.process_sample(n_lo) * self.flow_low_gain;
                let mid = self.flow_mid_bp.process_sample(n_mid) * self.flow_mid_gain;
                let hi = self.flow_hi_bp.process_sample(n_hi) * self.flow_hi_gain;
                flow_turb * eddy_mod * (lo + mid + hi)
            } else {
                let _ = self.flow_low_lp.process_sample(0.0);
                let _ = self.flow_mid_bp.process_sample(0.0);
                let _ = self.flow_hi_bp.process_sample(0.0);
                0.0
            };

            let sample_pa = pressure_scale * (bubble_sum + flow_bed);
            *out_sample = flush_denormal_f64(sample_pa) as f32;
        }

        if let Err(sample_offset) = validate_block_finite(&out[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "bubble_rate_hz" => Some(0),
            "radius_min_mm" => Some(1),
            "radius_max_mm" => Some(2),
            "radius_exponent" => Some(3),
            "chirp_rate" => Some(4),
            "flow_turbulence" => Some(5),
            "submersion_depth_m" => Some(6),
            "pressure_scale_pa" => Some(7),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        let meta = MINNAERT_BUBBLE_STREAM_PARAMS
            .get(id)
            .ok_or(DspError::UnknownParam(
                "unknown MinnaertBubbleStream param id",
            ))?;
        let valid = meta.validate(value)?;
        match id {
            0 => {
                self.params.bubble_rate_hz = valid;
                self.rate_sm.set_target(valid);
            }
            1 => {
                self.params.radius_min_mm = valid;
                self.r_min_sm.set_target(valid);
            }
            2 => {
                self.params.radius_max_mm = valid;
                self.r_max_sm.set_target(valid);
            }
            3 => {
                self.params.radius_exponent = valid;
                self.exp_sm.set_target(valid);
            }
            4 => {
                self.params.chirp_rate = valid;
                self.chirp_sm.set_target(valid);
            }
            5 => {
                self.params.flow_turbulence = valid;
                self.turb_sm.set_target(valid);
            }
            6 => {
                self.params.submersion_depth_m = valid;
                self.depth_sm.set_target(valid);
            }
            7 => {
                self.params.pressure_scale_pa = valid;
                self.pressure_sm.set_target(valid);
            }
            _ => {
                return Err(DspError::UnknownParam(
                    "unknown MinnaertBubbleStream param id",
                ));
            }
        }
        Ok(())
    }
}
