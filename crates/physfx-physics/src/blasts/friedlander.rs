//! Modified Friedlander blast overpressure synthesizer with Hopkinson-Cranz / Kinney-Graham
//! TNT yield scaling, band-limited viscous shock rise time, directional muzzle radiation lobe,
//! and optional weak-shock nonlinear pulse broadening.

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use physfx_core::dsp::{SvfMode, ZdfSvf, validate_block_finite};
use physfx_core::math::{
    DENORMAL_THRESHOLD_F64, PI, STD_PRESSURE_KPA, TAU, cbrt, clamp, cos, exp, fabs,
    flush_denormal_f64, pow, sin, sqrt, tanh,
};
use physfx_core::prelude::{
    AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, NodeRng, PortDirection,
    PortSpec, PortType, PrepareContext, ProcessContext, SampleRate, SignalDomain,
};

use crate::ParamMeta;

/// Fixed voice pool capacity for overlapping sample-accurate blast triggers.
const MAX_VOICES: usize = 8;

/// Minimum shock rise duration in samples for Nyquist-safe $C^2$ Hann-integral band-limiting.
///
/// At `4.0` samples, the derivative Hann pulse hits its first spectral null right at Nyquist
/// ($f = f_s / 2$), suppressing Nyquist foldback alias energy strongly even when `rise_time_us = 0`.
const MIN_RISE_SAMPLES: f64 = 4.0;

/// Muzzle blast directivity anisotropy factor ($\kappa = 0.45$ yields `0 dB` on-axis at
/// $0^\circ$, `-3.2 dB` abeam at $90^\circ$, and `-8.4 dB` behind muzzle at $180^\circ$).
const DIRECTIVITY_KAPPA: f64 = 0.45;

/// Exponential cutoff argument beyond which the rarefaction tail is below $10^{-13} P_s$.
const VOICE_DECAY_CUTOFF_EXP: f64 = 32.0;

/// Operating mode for [`FriedlanderBlast`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FriedlanderMode {
    /// Derives peak overpressure $P_s$, positive phase duration $t_+$, and decay factor $\alpha$
    /// from TNT equivalent charge mass (`yield_kg`) and standoff distance (`source_ref_m`) via
    /// Hopkinson-Cranz cube-root scaling and Kinney-Graham equations.
    TntYield,
    /// Directly specifies `peak_pressure_kpa`, `positive_phase_ms`, and `decay_alpha`.
    #[default]
    Parametric,
}

/// Init-time structural configuration for [`FriedlanderBlast`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FriedlanderBlastConfig {
    pub mode: FriedlanderMode,
}

impl FriedlanderBlastConfig {
    pub fn validate(&self) -> Result<(), DspError> {
        Ok(())
    }
}

/// Runtime modulatable parameters for [`FriedlanderBlast`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FriedlanderBlastParams {
    /// TNT equivalent yield in kg (used in [`FriedlanderMode::TntYield`]).
    pub yield_kg: f64,
    /// Reference standoff distance in meters (used in [`FriedlanderMode::TntYield`]).
    pub source_ref_m: f64,
    /// Peak blast overpressure in kPa (`1 kPa = 1000 Pa`, used in [`FriedlanderMode::Parametric`]).
    pub peak_pressure_kpa: f64,
    /// Positive overpressure phase duration $t_+$ in ms (used in [`FriedlanderMode::Parametric`]).
    pub positive_phase_ms: f64,
    /// Modified Friedlander exponential decay constant $\alpha$ (used in [`FriedlanderMode::Parametric`]).
    pub decay_alpha: f64,
    /// Viscous shock-front rise time in microseconds (band-limited internally to $\ge 4 / f_s$).
    pub rise_time_us: f64,
    /// Observer azimuth in degrees off blast/muzzle axis (`0.0` = forward on-axis peak).
    pub azimuth_deg: f64,
    /// Optional weak-shock nonlinear pulse broadening factor (`0.0` = ideal Friedlander).
    pub weak_shock_broadening: f64,
    /// Supersonic propellant / detonation gas-plume broadband blast turbulence (`0.0` = pure
    /// analytic Friedlander shockwave, `0.55` = realistic rifle/HE propellant bark & roar).
    pub gas_turbulence: f64,
}

impl Default for FriedlanderBlastParams {
    fn default() -> Self {
        Self {
            yield_kg: 1.0,
            source_ref_m: 5.0,
            peak_pressure_kpa: 45.0,
            positive_phase_ms: 1.1,
            decay_alpha: 1.8,
            rise_time_us: 45.0,
            azimuth_deg: 0.0,
            weak_shock_broadening: 0.0,
            gas_turbulence: 0.55,
        }
    }
}

impl FriedlanderBlastParams {
    /// Validates every parameter against its physical [`FRIEDLANDER_BLAST_PARAMS`] bounds.
    pub fn validate(&self) -> Result<(), DspError> {
        FRIEDLANDER_BLAST_PARAMS[0].validate(self.yield_kg)?;
        FRIEDLANDER_BLAST_PARAMS[1].validate(self.source_ref_m)?;
        FRIEDLANDER_BLAST_PARAMS[2].validate(self.peak_pressure_kpa)?;
        FRIEDLANDER_BLAST_PARAMS[3].validate(self.positive_phase_ms)?;
        FRIEDLANDER_BLAST_PARAMS[4].validate(self.decay_alpha)?;
        FRIEDLANDER_BLAST_PARAMS[5].validate(self.rise_time_us)?;
        FRIEDLANDER_BLAST_PARAMS[6].validate(self.azimuth_deg)?;
        FRIEDLANDER_BLAST_PARAMS[7].validate(self.weak_shock_broadening)?;
        FRIEDLANDER_BLAST_PARAMS[8].validate(self.gas_turbulence)?;
        Ok(())
    }
}

/// Physical parameter metadata table for [`FriedlanderBlast`].
pub static FRIEDLANDER_BLAST_PARAMS: [ParamMeta; 9] = [
    ParamMeta {
        id: 0,
        name: "yield_kg",
        default: 1.0,
        min: 1.0e-4,
        max: 1.0e7,
        unit: "kg",
        description: "Equivalent TNT mass for TntYield mode (Hopkinson-Cranz cube-root scaling).",
    },
    ParamMeta {
        id: 1,
        name: "source_ref_m",
        default: 5.0,
        min: 0.1,
        max: 1.0e5,
        unit: "m",
        description: "Reference standoff distance for TntYield mode (Z = R / W^(1/3)).",
    },
    ParamMeta {
        id: 2,
        name: "peak_pressure_kpa",
        default: 45.0,
        min: 0.001,
        max: 10_000.0,
        unit: "kPa",
        description: "Peak blast overpressure P_s in Parametric mode (1 kPa = 1000 Pa).",
    },
    ParamMeta {
        id: 3,
        name: "positive_phase_ms",
        default: 1.1,
        min: 0.05,
        max: 5_000.0,
        unit: "ms",
        description: "Positive overpressure phase duration t_+ in Parametric mode.",
    },
    ParamMeta {
        id: 4,
        name: "decay_alpha",
        default: 1.8,
        min: 0.05,
        max: 20.0,
        unit: "dimensionless",
        description: "Modified Friedlander exponential decay parameter alpha in Parametric mode.",
    },
    ParamMeta {
        id: 5,
        name: "rise_time_us",
        default: 45.0,
        min: 0.0,
        max: 50_000.0,
        unit: "us",
        description: "Finite viscous shock rise time (clamped to >= 4/f_s to prevent aliasing).",
    },
    ParamMeta {
        id: 6,
        name: "azimuth_deg",
        default: 0.0,
        min: -360.0,
        max: 360.0,
        unit: "deg",
        description: "Observer azimuth off blast/muzzle axis (0 deg = forward peak, 180 deg = rear).",
    },
    ParamMeta {
        id: 7,
        name: "weak_shock_broadening",
        default: 0.0,
        min: 0.0,
        max: 2.0,
        unit: "dimensionless",
        description: "Optional nonlinear weak-shock pulse broadening factor (0.0 = ideal Friedlander).",
    },
    ParamMeta {
        id: 8,
        name: "gas_turbulence",
        default: 0.55,
        min: 0.0,
        max: 1.5,
        unit: "ratio",
        description: "Supersonic propellant/detonation gas-plume broadband bark and low-end pressure body (0.0 = pure analytic Friedlander wave).",
    },
];

static FRIEDLANDER_PORTS: [PortSpec; 2] = [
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

/// Static node descriptor for [`FriedlanderBlast`].
pub static FRIEDLANDER_BLAST_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "FriedlanderBlast",
    category: NodeCategory::BlastsBallistics,
    summary: "Modified Friedlander blast overpressure source (TntYield Hopkinson-Cranz/Kinney-Graham or Parametric) in calibrated Pascals.",
    ports: &FRIEDLANDER_PORTS,
};

/// Derived blast wave quantities from Hopkinson-Cranz & Kinney-Graham (1985) scaling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KinneyGrahamBlast {
    /// Hopkinson-Cranz scaled distance $Z = R / W^{1/3}$ in $\text{m}/\text{kg}^{1/3}$.
    pub scaled_distance_z: f64,
    /// Peak incident overpressure $P_s$ in kPa.
    pub peak_pressure_kpa: f64,
    /// Positive phase duration $t_+$ in milliseconds.
    pub positive_phase_ms: f64,
    /// Friedlander waveform decay constant $\alpha$.
    pub decay_alpha: f64,
}

/// Evaluates Hopkinson-Cranz scaled distance $Z = R / W^{1/3}$ and Kinney-Graham (1985)
/// chemical-explosion relations for peak overpressure, positive phase duration, and decay factor.
///
/// Exact cube-root invariance: scaling `yield_kg` by $8\times$ and `source_ref_m` by $2\times$
/// keeps $Z$, $P_s$, and $\alpha$ identical while doubling $t_+$.
pub fn kinney_graham_tnt(yield_kg: f64, source_ref_m: f64) -> KinneyGrahamBlast {
    let w = clamp(yield_kg, 1.0e-4, 1.0e7);
    let r = clamp(source_ref_m, 0.1, 1.0e5);
    let w_cbrt = cbrt(w);
    let z = r / w_cbrt;

    // Kinney-Graham (1985) peak incident overpressure ratio P_s / P_0:
    //   808 * [1 + (Z / 4.5)^2]
    //   ------------------------------------------------------------------
    //   sqrt(1 + (Z / 0.048)^2) * sqrt(1 + (Z / 0.32)^2) * sqrt(1 + (Z / 1.35)^2)
    let ps_over_p0 = if z <= 1.0 {
        let a = z / 4.5;
        let b = z / 0.048;
        let c = z / 0.32;
        let d = z / 1.35;
        808.0 * (1.0 + a * a) / (sqrt(1.0 + b * b) * sqrt(1.0 + c * c) * sqrt(1.0 + d * d))
    } else {
        // Overflow-proof form for arbitrarily large Z: factor out Z^2 in num and Z^3 in denom.
        let u = 1.0 / z;
        let u2 = u * u;
        let inv_4_5_sq = 1.0 / (4.5 * 4.5);
        let inv_0048_sq = 1.0 / (0.048 * 0.048);
        let inv_032_sq = 1.0 / (0.32 * 0.32);
        let inv_135_sq = 1.0 / (1.35 * 1.35);
        u * 808.0 * (u2 + inv_4_5_sq)
            / (sqrt(u2 + inv_0048_sq) * sqrt(u2 + inv_032_sq) * sqrt(u2 + inv_135_sq))
    };
    let peak_pressure_kpa = STD_PRESSURE_KPA * ps_over_p0;

    // Kinney-Graham (1985) scaled positive phase duration t_+ / W^(1/3) [ms / kg^(1/3)]:
    //   980 * [1 + (Z / 0.54)^10]
    //   ---------------------------------------------------------------------
    //   [1 + (Z / 0.02)^3] * [1 + (Z / 0.74)^6] * sqrt(1 + (Z / 6.9)^2)
    let scaled_t_pos_ms = if z <= 1.0 {
        let num = 980.0 * (1.0 + pow(z / 0.54, 10.0));
        let f1 = 1.0 + pow(z / 0.02, 3.0);
        let f2 = 1.0 + pow(z / 0.74, 6.0);
        let f3 = sqrt(1.0 + (z / 6.9) * (z / 6.9));
        num / (f1 * f2 * f3)
    } else {
        // Overflow-proof factored form dividing numerator and denominator by Z^10.
        let u = 1.0 / z;
        let u2 = u * u;
        let u3 = u2 * u;
        let u6 = u3 * u3;
        let u10 = u6 * u2 * u2;
        const INV_054_POW10: f64 = 474.314_585_990_076_85; // 0.54^-10
        const INV_002_POW3: f64 = 125_000.0; // 0.02^-3
        const INV_074_POW6: f64 = 6.089_900_987_038_719; // 0.74^-6
        const INV_69_POW2: f64 = 1.0 / (6.9 * 6.9);
        let num = 980.0 * (u10 + INV_054_POW10);
        let f1 = u3 + INV_002_POW3;
        let f2 = u6 + INV_074_POW6;
        let f3 = sqrt(u2 + INV_69_POW2);
        num / (f1 * f2 * f3)
    };
    let positive_phase_ms = w_cbrt * scaled_t_pos_ms;

    // Smooth Kinney-Graham decay coefficient alpha(Z) strictly determined by P_s / P_0(Z).
    let decay_alpha = clamp(0.15 + 0.85 * pow(ps_over_p0, 0.55), 0.1, 15.0);

    KinneyGrahamBlast {
        scaled_distance_z: z,
        peak_pressure_kpa,
        positive_phase_ms,
        decay_alpha,
    }
}

/// Evaluates the directional muzzle/blast radiation lobe factor for observer azimuth in degrees.
///
/// Returns `1.0` on-axis (`0 deg`), smoothly attenuating to `~0.69` (`-3.2 dB`) at `±90 deg`
/// and `~0.38` (`-8.4 dB`) at `±180 deg`.
#[inline]
pub fn muzzle_directivity(azimuth_deg: f64) -> f64 {
    let rad = azimuth_deg * (PI / 180.0);
    (1.0 + DIRECTIVITY_KAPPA * cos(rad)) / (1.0 + DIRECTIVITY_KAPPA)
}

#[derive(Clone, Copy, Debug)]
struct BlastVoice {
    active: bool,
    sample_age: u64,
    peak_pa: f64,
    t_pos_s: f64,
    alpha: f64,
    rise_s: f64,
    // Supersonic propellant/detonation gas-plume turbulence state (3 ZDF SVF bands).
    gas_level: f64,
    crack_tau_s: f64,
    body_tau_s: f64,
    rumble_tau_s: f64,
    crack_svf: ZdfSvf,
    body_svf: ZdfSvf,
    rumble_svf: ZdfSvf,
    plume_lp: f64,
    plume_lp_coeff: f64,
}

impl Default for BlastVoice {
    fn default() -> Self {
        Self::inactive()
    }
}

impl BlastVoice {
    const fn inactive() -> Self {
        Self {
            active: false,
            sample_age: 0,
            peak_pa: 0.0,
            t_pos_s: 1.0e-3,
            alpha: 1.0,
            rise_s: 1.0e-4,
            gas_level: 0.0,
            crack_tau_s: 0.012,
            body_tau_s: 0.045,
            rumble_tau_s: 0.120,
            crack_svf: ZdfSvf::new(),
            body_svf: ZdfSvf::new(),
            rumble_svf: ZdfSvf::new(),
            plume_lp: 0.0,
            plume_lp_coeff: 0.5,
        }
    }

    #[inline]
    fn next_sample(&mut self, dt: f64, rng: &mut NodeRng) -> f64 {
        if !self.active {
            return 0.0;
        }
        // Sample at midpoint of the sample interval so trigger at sample_offset produces a
        // strictly causal, smoothly rising non-zero value right on sample_offset.
        let t = (self.sample_age as f64 + 0.5) * dt;
        self.sample_age += 1;

        let mut shock_alive = true;
        let shock = if t < self.rise_s {
            // C^2 smooth Hann-integral ramp: r(0)=0, r'(0)=r''(0)=0, r(1)=1, r'(1)=r''(1)=0.
            let u = t / self.rise_s;
            let ramp = u - sin(TAU * u) / TAU;
            flush_denormal_f64(self.peak_pa * ramp)
        } else {
            let t_decay = t - self.rise_s;
            let u = t_decay / self.t_pos_s;
            let exp_arg = self.alpha * u;
            if exp_arg >= VOICE_DECAY_CUTOFF_EXP {
                shock_alive = false;
                0.0
            } else {
                let val = self.peak_pa * (1.0 - u) * exp(-exp_arg);
                let flushed = flush_denormal_f64(val);
                if u > 1.0 && fabs(val) < DENORMAL_THRESHOLD_F64 {
                    shock_alive = false;
                    0.0
                } else {
                    flushed
                }
            }
        };

        let mut gas_alive = false;
        let mut gas = 0.0;
        if self.gas_level > 1.0e-9 && t >= self.rise_s {
            let td = t - self.rise_s;
            let max_arg = td / self.rumble_tau_s;
            if max_arg < 16.0 {
                gas_alive = true;
                // Smooth fast onset right behind the shock front (zero pre-ring, zero click).
                let onset_tau = (0.35 * self.t_pos_s).clamp(0.0004, 0.006);
                let onset = 1.0 - exp(-td / onset_tau);

                let e_crack = onset * exp(-td / self.crack_tau_s);
                let e_body = onset * exp(-td / self.body_tau_s);
                let e_rumble = onset * exp(-td / self.rumble_tau_s);

                // Band-limited turbulent gas-plume excitation (low-passed to protect Nyquist).
                let w1 = rng.next_bipolar_f64();
                let w2 = rng.next_bipolar_f64();
                let w3 = rng.next_bipolar_f64();
                self.plume_lp =
                    flush_denormal_f64(self.plume_lp + self.plume_lp_coeff * (w1 - self.plume_lp));

                let crack_s = self.crack_svf.process_sample(self.plume_lp) * e_crack;
                let body_s = self.body_svf.process_sample(w2) * e_body;
                let rumble_s = self.rumble_svf.process_sample(w3) * e_rumble;

                // Asymmetric turbulent shock-cell shaping: sharp crisp bark + thick chest punch.
                let raw_plume = 0.72 * crack_s + 0.95 * body_s + 0.85 * rumble_s;
                let shaped = tanh(1.65 * raw_plume) / 1.45;
                gas = flush_denormal_f64(self.peak_pa * self.gas_level * shaped);
            }
        }

        if !shock_alive && !gas_alive {
            self.active = false;
        }
        flush_denormal_f64(shock + gas)
    }
}

/// Modified Friedlander blast overpressure generator (`AudioMono`, calibrated `PressurePa`).
#[derive(Clone, Debug)]
pub struct FriedlanderBlast {
    config: FriedlanderBlastConfig,
    params: FriedlanderBlastParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    voices: Vec<BlastVoice>,
    rng_seed: [u8; 32],
    rng: NodeRng,
}

impl FriedlanderBlast {
    /// Creates a new [`FriedlanderBlast`] after validating `config` and `params`.
    pub fn new(
        config: FriedlanderBlastConfig,
        params: FriedlanderBlastParams,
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
        })
    }

    /// Returns static parameter metadata for schema generation and validation.
    pub fn param_meta() -> &'static [ParamMeta] {
        &FRIEDLANDER_BLAST_PARAMS
    }

    pub fn config(&self) -> &FriedlanderBlastConfig {
        &self.config
    }

    pub fn params(&self) -> &FriedlanderBlastParams {
        &self.params
    }

    /// Computes effective `(peak_pressure_kpa, positive_phase_ms, decay_alpha)` for the current
    /// mode and parameters (prior to azimuth directivity, velocity scaling, and weak-shock broadening).
    pub fn resolved_blast_terms(&self) -> (f64, f64, f64) {
        match self.config.mode {
            FriedlanderMode::TntYield => {
                let kg = kinney_graham_tnt(self.params.yield_kg, self.params.source_ref_m);
                (kg.peak_pressure_kpa, kg.positive_phase_ms, kg.decay_alpha)
            }
            FriedlanderMode::Parametric => (
                self.params.peak_pressure_kpa,
                self.params.positive_phase_ms,
                self.params.decay_alpha,
            ),
        }
    }

    /// Triggers a new voice in the fixed pool (zero heap allocations).
    fn spawn_voice(&mut self, velocity: f64, sample_rate: SampleRate) {
        if self.voices.is_empty() {
            return;
        }
        let vel = clamp(if velocity.is_finite() { velocity } else { 0.0 }, 0.0, 10.0);
        if vel <= 0.0 {
            return;
        }

        let (base_p_kpa, base_t_pos_ms, base_alpha) = self.resolved_blast_terms();

        // Optional weak-shock nonlinear pulse broadening: preserves positive shock impulse
        // (P_s * t_+ = const) while lengthening positive phase and softening decay.
        let ws = self.params.weak_shock_broadening;
        let broaden = sqrt(1.0 + ws);
        let p_kpa = base_p_kpa / broaden;
        let t_pos_s = (base_t_pos_ms * 1.0e-3) * broaden;
        let alpha = clamp(base_alpha / sqrt(broaden), 0.05, 20.0);

        let directivity = muzzle_directivity(self.params.azimuth_deg);
        let peak_pa = p_kpa * 1_000.0 * directivity * vel;

        let dt = sample_rate.inv_f64();
        let min_rise_s = MIN_RISE_SAMPLES * dt;
        let requested_rise_s = self.params.rise_time_us * 1.0e-6;
        let rise_s = if requested_rise_s < min_rise_s {
            min_rise_s
        } else {
            requested_rise_s
        };

        // Pick first inactive voice, or steal the oldest active voice.
        let mut slot = 0usize;
        let mut oldest_age = 0u64;
        for (idx, v) in self.voices.iter().enumerate() {
            if !v.active {
                slot = idx;
                break;
            }
            if v.sample_age >= oldest_age {
                oldest_age = v.sample_age;
                slot = idx;
            }
        }

        // Scale propellant / detonation gas-plume frequencies & durations physically with t_+:
        // small-arms muzzle blasts (t_+ ~ 1 ms) produce a crisp 15-45 ms crack/bark;
        // heavy HE detonations (t_+ ~ 10-40 ms) produce a massive 80-350 ms tearing blast wave.
        let t_pos_clamped = t_pos_s.max(1.0e-6);
        let scale_ref = clamp(pow(t_pos_clamped / 0.0012, 0.55), 0.5, 10.0);
        let sr_f = sample_rate.as_f64();

        let crack_fc = clamp(3200.0 / pow(scale_ref, 0.45), 650.0, (sr_f * 0.24).min(5200.0));
        let body_fc = clamp(540.0 / pow(scale_ref, 0.55), 95.0, 900.0);
        let rumble_fc = clamp(150.0 / pow(scale_ref, 0.45), 42.0, 240.0);

        let mut crack_svf = ZdfSvf::new();
        crack_svf.set_params(SvfMode::BandPass, crack_fc, 0.72, 0.0, sample_rate);
        let mut body_svf = ZdfSvf::new();
        body_svf.set_params(SvfMode::BandPass, body_fc, 0.85, 0.0, sample_rate);
        let mut rumble_svf = ZdfSvf::new();
        rumble_svf.set_params(SvfMode::LowPass, rumble_fc, 0.75, 0.0, sample_rate);

        let crack_tau_s = clamp(0.011 * scale_ref, 0.006, 0.095);
        let body_tau_s = clamp(0.032 * scale_ref, 0.016, 0.240);
        let rumble_tau_s = clamp(0.075 * scale_ref, 0.035, 0.480);

        // Band-limiting 1-pole pre-LP at ~9 kHz protects Nyquist (< -50 dB) across sample rates.
        let pre_lp_fc = clamp(9500.0, 2000.0, sr_f * 0.26);
        let plume_lp_coeff = 1.0 - exp(-TAU * pre_lp_fc * dt);

        self.voices[slot] = BlastVoice {
            active: true,
            sample_age: 0,
            peak_pa,
            t_pos_s: t_pos_clamped,
            alpha,
            rise_s,
            gas_level: self.params.gas_turbulence,
            crack_tau_s,
            body_tau_s,
            rumble_tau_s,
            crack_svf,
            body_svf,
            rumble_svf,
            plume_lp: 0.0,
            plume_lp_coeff,
        };
    }
}

impl DspNode for FriedlanderBlast {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &FRIEDLANDER_BLAST_DESCRIPTOR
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
        self.voices = vec![BlastVoice::inactive(); MAX_VOICES];
        self.rng_seed =
            NodeRng::derive_seed(ctx.global_seed, "node", &ctx.node_id, ctx.variation_index);
        self.rng = NodeRng::from_seed(self.rng_seed);
        Ok(())
    }

    fn reset(&mut self) {
        for v in self.voices.iter_mut() {
            *v = BlastVoice::inactive();
        }
        self.rng = NodeRng::from_seed(self.rng_seed);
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
                node: FRIEDLANDER_BLAST_DESCRIPTOR.type_name,
            })?;
        if out.len() < frames {
            return Err(DspError::PortMismatch {
                node: FRIEDLANDER_BLAST_DESCRIPTOR.type_name,
            });
        }

        let dt = ctx.sample_rate.inv_f64();
        let has_events = !ctx.events.is_empty();

        for (sample_idx, out_sample) in out[..frames].iter_mut().enumerate() {
            if has_events {
                for ev in ctx.events.iter() {
                    if ev.sample_offset == sample_idx {
                        self.spawn_voice(ev.payload.velocity, ctx.sample_rate);
                    }
                }
            }

            let mut acc = 0.0f64;
            for voice in self.voices.iter_mut() {
                if voice.active {
                    acc += voice.next_sample(dt, &mut self.rng);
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
            "yield_kg" => Some(0),
            "source_ref_m" => Some(1),
            "peak_pressure_kpa" => Some(2),
            "positive_phase_ms" => Some(3),
            "decay_alpha" => Some(4),
            "rise_time_us" => Some(5),
            "azimuth_deg" => Some(6),
            "weak_shock_broadening" => Some(7),
            "gas_turbulence" => Some(8),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        let meta = FRIEDLANDER_BLAST_PARAMS
            .get(id)
            .ok_or(DspError::UnknownParam("unknown FriedlanderBlast param id"))?;
        let valid = meta.validate(value)?;
        match id {
            0 => self.params.yield_kg = valid,
            1 => self.params.source_ref_m = valid,
            2 => self.params.peak_pressure_kpa = valid,
            3 => self.params.positive_phase_ms = valid,
            4 => self.params.decay_alpha = valid,
            5 => self.params.rise_time_us = valid,
            6 => self.params.azimuth_deg = valid,
            7 => self.params.weak_shock_broadening = valid,
            8 => self.params.gas_turbulence = valid,
            _ => return Err(DspError::UnknownParam("unknown FriedlanderBlast param id")),
        }
        Ok(())
    }
}
