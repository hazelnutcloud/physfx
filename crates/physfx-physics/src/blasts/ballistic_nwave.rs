//! Supersonic Mach-cone ballistic N-wave and subsonic aerodynamic passby synthesizer (`BallisticNWave`).
//!
//! Models the acoustic signature radiated by a projectile of caliber `caliber_mm` and length
//! `projectile_length_mm` passing at Mach number `mach_number` and miss distance
//! `miss_distance_m` at `downrange_distance_m` downrange from muzzle launch:
//! - Exact temperature-dependent speed of sound $c(T) = 331.3\sqrt{1 + T/273.15}$ via
//!   [`physfx_core::math::speed_of_sound_mps`].
//! - **Supersonic (`mach_number > 1.0`)**: exact Mach-cone geometry ($\theta_M = \arcsin(1/M)$,
//!   emission point $x_e = x - r / \sqrt{M^2 - 1}$), arriving at
//!   $t_{\text{arrive}} = (x + r\sqrt{M^2 - 1}) / (M c)$ with Whitham far-field scaling
//!   ($T \propto r^{1/4}$, $\Delta P \propto r^{-3/4}$, calibrated to ~1.58 kPa at 4 m for
//!   5.56 mm, $M = 2.7$), band-limited Burgers/`tanh` leading & trailing shocks, and trailing
//!   supersonic wake.
//! - **Subsonic (`0.30 <= mach_number <= 1.0`)**: emits zero N-wave shock and synthesizes a
//!   physically timed Doppler-swept aerodynamic projectile passby whiz arriving at
//!   $t_{\text{passby}} = x / (M c)$.

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use physfx_core::dsp::{SvfMode, ZdfSvf, validate_block_finite};
use physfx_core::math::{
    DENORMAL_THRESHOLD_F64, STD_PRESSURE_KPA, clamp, exp, fabs, flush_denormal_f64, ln, pow,
    speed_of_sound_mps, sqrt, tanh,
};
use physfx_core::prelude::{
    AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, NodeRng, PortDirection,
    PortSpec, PortType, PrepareContext, ProcessContext, SampleRate, SignalDomain,
};

use crate::ParamMeta;

/// Fixed voice pool capacity for overlapping sample-accurate ballistic crack/passby triggers.
const MAX_VOICES: usize = 24;

/// Minimum Burgers viscous shock thickness $\tau_s$ in samples.
///
/// The 10%–90% shock rise time of the Burgers profile $\frac{1}{2}(1 + \tanh(t / \tau_s))$
/// is $\tau_s \ln(9) \approx 2.197\,\tau_s$. Setting $\tau_s \ge 1.80 / f_s$ guarantees a
/// 10%–90% rise time $\ge 3.95 / f_s$ (strictly $\ge 3.0 / f_s$) and $> 60\text{ dB}$
/// Nyquist anti-aliasing suppression via the exact $\text{sech}^2$ Burgers kernel.
const MIN_SHOCK_TAU_SAMPLES: f64 = 1.80;

/// Half-window support in multiples of $\tau_s$ before $t = 0$ and after $t = T$
/// ($e^{-2 \times 14} \approx 7 \times 10^{-13}$).
const SHOCK_SUPPORT_TAUS: f64 = 14.0;

/// Calibrated Whitham overpressure shape constant for slender spitzer projectiles.
///
/// Yields ~1.58 kPa at $r = 4.0\text{ m}$ for 5.56 mm ($l = 23\text{ mm}$) at $M = 2.7$.
const WHITHAM_PRESSURE_CONST: f64 = 2.45;

/// Calibrated Whitham N-wave duration constant including base-wake elongation.
///
/// Yields ~0.207 ms at $r = 4.0\text{ m}$ for 5.56 mm ($l = 23\text{ mm}$) at $M = 2.7$.
const WHITHAM_DURATION_CONST: f64 = 2.60;

/// Init-time structural configuration for [`BallisticNWave`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BallisticNWaveConfig {
    /// Projectile diameter (caliber) in millimeters (`1.0..=500.0`, default `5.56`).
    pub caliber_mm: f64,
    /// Projectile length in millimeters (`2.0..=3000.0`, default `23.0`).
    pub projectile_length_mm: f64,
}

impl Default for BallisticNWaveConfig {
    fn default() -> Self {
        Self {
            caliber_mm: 5.56,
            projectile_length_mm: 23.0,
        }
    }
}

impl BallisticNWaveConfig {
    pub fn validate(&self) -> Result<(), DspError> {
        if !self.caliber_mm.is_finite() || self.caliber_mm < 1.0 || self.caliber_mm > 500.0 {
            return Err(DspError::InvalidConfig(
                "caliber_mm must be finite and in 1.0..=500.0",
            ));
        }
        if !self.projectile_length_mm.is_finite()
            || self.projectile_length_mm < 2.0
            || self.projectile_length_mm > 3000.0
        {
            return Err(DspError::InvalidConfig(
                "projectile_length_mm must be finite and in 2.0..=3000.0",
            ));
        }
        Ok(())
    }
}

/// Runtime modulatable parameters for [`BallisticNWave`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BallisticNWaveParams {
    /// Projectile Mach number (`0.30..=10.0`, default `2.5`; `> 1.0` = supersonic Whitham N-wave,
    /// `<= 1.0` = subsonic Doppler-swept aerodynamic passby whiz).
    pub mach_number: f64,
    /// Perpendicular closest-approach miss distance $r$ in meters (`0.1..=500.0`, default `4.0`).
    pub miss_distance_m: f64,
    /// Downrange distance $x$ from launch point along trajectory in meters (`0.1..=2000.0`, default `25.0`).
    pub downrange_distance_m: f64,
    /// Ambient air temperature in Celsius (`-60.0..=60.0`, default `20.0`).
    pub ambient_temp_c: f64,
    /// Trailing supersonic aerodynamic wake / air-whip intensity (`0.0` = pure zero-DC N-wave,
    /// `0.40` = realistic supersonic crack-whip tail).
    pub wake_mix: f64,
}

impl Default for BallisticNWaveParams {
    fn default() -> Self {
        Self {
            mach_number: 2.5,
            miss_distance_m: 4.0,
            downrange_distance_m: 25.0,
            ambient_temp_c: 20.0,
            wake_mix: 0.40,
        }
    }
}

impl BallisticNWaveParams {
    pub fn validate(&self) -> Result<(), DspError> {
        BALLISTIC_NWAVE_PARAMS[0].validate(self.mach_number)?;
        BALLISTIC_NWAVE_PARAMS[1].validate(self.miss_distance_m)?;
        BALLISTIC_NWAVE_PARAMS[2].validate(self.downrange_distance_m)?;
        BALLISTIC_NWAVE_PARAMS[3].validate(self.ambient_temp_c)?;
        BALLISTIC_NWAVE_PARAMS[4].validate(self.wake_mix)?;
        Ok(())
    }
}

/// Physical parameter metadata table for [`BallisticNWave`].
pub static BALLISTIC_NWAVE_PARAMS: [ParamMeta; 5] = [
    ParamMeta {
        id: 0,
        name: "mach_number",
        default: 2.5,
        min: 0.30,
        max: 10.0,
        unit: "Mach",
        description: "Projectile Mach number (> 1.0 emits supersonic Mach-cone Whitham N-wave shock + wake; <= 1.0 emits zero shock with subsonic Doppler passby whiz).",
    },
    ParamMeta {
        id: 1,
        name: "miss_distance_m",
        default: 4.0,
        min: 0.1,
        max: 500.0,
        unit: "m",
        description: "Perpendicular miss distance r governing Whitham T ~ r^(1/4) and dP ~ r^(-3/4) scaling.",
    },
    ParamMeta {
        id: 2,
        name: "downrange_distance_m",
        default: 25.0,
        min: 0.1,
        max: 2000.0,
        unit: "m",
        description: "Downrange observer coordinate x along the trajectory from muzzle launch.",
    },
    ParamMeta {
        id: 3,
        name: "ambient_temp_c",
        default: 20.0,
        min: -60.0,
        max: 60.0,
        unit: "degC",
        description: "Ambient air temperature determining speed of sound c(T).",
    },
    ParamMeta {
        id: 4,
        name: "wake_mix",
        default: 0.40,
        min: 0.0,
        max: 1.5,
        unit: "ratio",
        description: "Trailing supersonic turbulent wake / air-whip level following the N-wave shock (0.0 = pure zero-DC N-wave).",
    },
];

static BALLISTIC_NWAVE_PORTS: [PortSpec; 2] = [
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

/// Static node descriptor for [`BallisticNWave`].
pub static BALLISTIC_NWAVE_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "BallisticNWave",
    category: NodeCategory::BlastsBallistics,
    summary: "Supersonic Mach-cone N-wave ballistic shock synthesizer with Whitham r^(1/4) duration and r^(-3/4) overpressure scaling in calibrated Pascals.",
    ports: &BALLISTIC_NWAVE_PORTS,
};

/// Derived Whitham N-wave acoustic quantities for a supersonic projectile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WhithamNWave {
    /// Peak positive/negative shock overpressure $\Delta P$ in Pascals (`~ r^(-3/4)`).
    pub peak_pressure_pa: f64,
    /// Linear expansion N-wave duration $T$ in seconds (`~ r^(1/4)`).
    pub duration_s: f64,
}

/// Computes exact Mach-cone acoustic arrival time relative to muzzle launch (in seconds).
///
/// Using temperature-dependent speed of sound $c(T)$ and Mach angle $\theta_M = \arcsin(1/M)$:
/// - Emission coordinate along the trajectory: $x_e = x - r / \sqrt{M^2 - 1}$.
/// - Returns `None` if `mach <= 1.0`, `x_e < 0.0` (observer outside Mach cone), or inputs are
///   non-finite / negative distances.
/// - Otherwise returns `Some((downrange_m + miss_m * sqrt(mach^2 - 1)) / (mach * c))`.
pub fn compute_arrival_time_s(
    mach: f64,
    miss_m: f64,
    downrange_m: f64,
    temp_c: f64,
) -> Option<f64> {
    if !mach.is_finite()
        || !miss_m.is_finite()
        || !downrange_m.is_finite()
        || !temp_c.is_finite()
        || mach <= 1.0
        || miss_m < 0.0
        || downrange_m < 0.0
    {
        return None;
    }
    let beta = sqrt(mach * mach - 1.0);
    let x_e = downrange_m - miss_m / beta;
    if x_e < 0.0 {
        return None;
    }
    let c = speed_of_sound_mps(temp_c);
    Some((downrange_m + miss_m * beta) / (mach * c))
}

/// Computes exact subsonic projectile closest-approach passby arrival time relative to
/// muzzle launch (in seconds): $t_{\text{passby}} = x / (M c(T))$.
///
/// Returns `None` if `mach <= 0.0`, `mach > 1.0`, `downrange_m < 0.0`, or inputs are non-finite.
pub fn compute_subsonic_passby_time_s(
    mach: f64,
    downrange_m: f64,
    temp_c: f64,
) -> Option<f64> {
    if !mach.is_finite()
        || !downrange_m.is_finite()
        || !temp_c.is_finite()
        || mach <= 0.0
        || mach > 1.0
        || downrange_m < 0.0
    {
        return None;
    }
    let c = speed_of_sound_mps(temp_c);
    Some(downrange_m / (mach * c))
}

/// Evaluates Whitham supersonic N-wave peak overpressure $\Delta P \propto r^{-3/4}$ and
/// duration $T \propto r^{1/4}$ for the given projectile geometry and flight state.
pub fn whitham_nwave_terms(
    caliber_mm: f64,
    projectile_length_mm: f64,
    mach: f64,
    miss_m: f64,
    temp_c: f64,
) -> Option<WhithamNWave> {
    if !caliber_mm.is_finite()
        || !projectile_length_mm.is_finite()
        || !mach.is_finite()
        || !miss_m.is_finite()
        || !temp_c.is_finite()
        || caliber_mm <= 0.0
        || projectile_length_mm <= 0.0
        || mach <= 1.0
        || miss_m <= 0.0
    {
        return None;
    }

    let d_m = caliber_mm * 1.0e-3;
    let l_m = projectile_length_mm * 1.0e-3;
    let c = speed_of_sound_mps(temp_c);
    let p0_pa = STD_PRESSURE_KPA * 1_000.0;
    let m2_minus_1 = mach * mach - 1.0;

    let l_quarter = pow(l_m, 0.25);
    let r_quarter = pow(miss_m, 0.25);
    let r_three_quarters = r_quarter * r_quarter * r_quarter;

    // Whitham far-field overpressure: dP ~ P_0 * (M^2 - 1)^(1/8) * d / (l^(1/4) * r^(3/4))
    let peak_pressure_pa = WHITHAM_PRESSURE_CONST
        * p0_pa
        * pow(m2_minus_1, 0.125)
        * (d_m / (l_quarter * r_three_quarters));

    // Whitham far-field duration: T ~ (M / (M^2 - 1)^(3/8)) * (d * r^(1/4)) / (c * l^(1/4))
    let duration_s = WHITHAM_DURATION_CONST * (mach / pow(m2_minus_1, 0.375)) * (d_m * r_quarter)
        / (c * l_quarter);

    Some(WhithamNWave {
        peak_pressure_pa,
        duration_s,
    })
}

/// Overflow-proof softplus $\ln(1 + e^x)$ using pure `libm`.
#[inline]
fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + ln(1.0 + exp(-x))
    } else {
        ln(1.0 + exp(x))
    }
}

/// Evaluates the exact $C^\infty$ Burgers-convolved unit N-wave of duration `duration_s` and
/// viscous shock thickness `tau_s`:
///
/// $$g(t) = (N * K_{\tau_s})(t) = \sigma\!\left(\frac{2t}{\tau_s}\right)
///        + \sigma\!\left(\frac{2(t - T)}{\tau_s}\right)
///        - \frac{\tau_s}{T}\left[\text{sp}\!\left(\frac{2t}{\tau_s}\right)
///        - \text{sp}\!\left(\frac{2(t - T)}{\tau_s}\right)\right]$$
///
/// Uses exact odd symmetry $g(T - t) = -g(t)$ for $t > T / 2$ to guarantee zero floating-point
/// cancellation in the trailing tail and exact zero DC integral.
#[inline]
fn burgers_nwave_unit(local_t: f64, duration_s: f64, tau_s: f64) -> f64 {
    if local_t > 0.5 * duration_s {
        return -burgers_nwave_unit(duration_s - local_t, duration_s, tau_s);
    }
    let a = local_t / tau_s;
    let b = (local_t - duration_s) / tau_s;
    let sig_a = if a < -20.0 {
        exp(2.0 * a)
    } else {
        0.5 * (1.0 + tanh(a))
    };
    let sig_b = if b < -20.0 {
        exp(2.0 * b)
    } else {
        0.5 * (1.0 + tanh(b))
    };
    let sp_diff = softplus(2.0 * a) - softplus(2.0 * b);
    sig_a + sig_b - (tau_s / duration_s) * sp_diff
}

#[derive(Clone, Copy, Debug)]
struct NWaveVoice {
    active: bool,
    is_subsonic: bool,
    sample_age: u64,
    arrival_time_s: f64,
    amp_pa: f64,
    peak_pa: f64,
    duration_s: f64,
    tau_s: f64,
    wake_mix: f64,
    wake_tau_s: f64,
    wake_f_start: f64,
    wake_f_end: f64,
    wake_svf: ZdfSvf,
    wake_body_svf: ZdfSvf,
    wake_update_ctr: u32,
    // Subsonic aerodynamic Doppler passby state (used only when `is_subsonic == true`).
    subsonic_tau_s: f64,
    subsonic_v_mps: f64,
    subsonic_miss_m: f64,
    subsonic_mach_eff: f64,
    subsonic_f_whiz_0: f64,
    subsonic_f_body_0: f64,
}

impl Default for NWaveVoice {
    fn default() -> Self {
        Self::inactive()
    }
}

impl NWaveVoice {
    const fn inactive() -> Self {
        Self {
            active: false,
            is_subsonic: false,
            sample_age: 0,
            arrival_time_s: 0.0,
            amp_pa: 0.0,
            peak_pa: 0.0,
            duration_s: 2.0e-4,
            tau_s: 3.0e-5,
            wake_mix: 0.0,
            wake_tau_s: 0.025,
            wake_f_start: 4800.0,
            wake_f_end: 1100.0,
            wake_svf: ZdfSvf::new(),
            wake_body_svf: ZdfSvf::new(),
            wake_update_ctr: 0,
            subsonic_tau_s: 0.015,
            subsonic_v_mps: 280.0,
            subsonic_miss_m: 4.0,
            subsonic_mach_eff: 0.75,
            subsonic_f_whiz_0: 1850.0,
            subsonic_f_body_0: 480.0,
        }
    }

    #[inline]
    fn next_sample(&mut self, dt: f64, sample_rate: SampleRate, rng: &mut NodeRng) -> f64 {
        if !self.active {
            return 0.0;
        }
        let t = (self.sample_age as f64) * dt;
        self.sample_age += 1;

        if self.is_subsonic {
            let u = t - self.arrival_time_s;
            let pre_window = -5.0 * self.subsonic_tau_s;
            let post_window = 6.5 * self.subsonic_tau_s;
            if u < pre_window {
                return 0.0;
            }
            if u > post_window {
                self.active = false;
                return 0.0;
            }

            if (self.wake_update_ctr & 7) == 0 {
                let dx = self.subsonic_v_mps * u;
                let slant = sqrt(self.subsonic_miss_m * self.subsonic_miss_m + dx * dx).max(1.0e-4);
                let cos_phi = -dx / slant;
                let doppler = 1.0 / (1.0 - self.subsonic_mach_eff * cos_phi);
                let sr_f = sample_rate.as_f64();
                let f_whiz = clamp(self.subsonic_f_whiz_0 * doppler, 60.0, sr_f * 0.40);
                let f_body = clamp(self.subsonic_f_body_0 * doppler, 40.0, sr_f * 0.35);
                self.wake_svf
                    .set_params(SvfMode::BandPass, f_whiz, 2.8, 0.0, sample_rate);
                self.wake_body_svf
                    .set_params(SvfMode::BandPass, f_body, 1.1, 0.0, sample_rate);
            }
            self.wake_update_ctr = self.wake_update_ctr.wrapping_add(1);

            let norm_u = u / self.subsonic_tau_s;
            let proximity = pow(1.0 + norm_u * norm_u, -1.15);
            // Smooth causal fade-in over first 1 ms so even tiny downrange_distance_m is click-free.
            let causal_fade = clamp(t / 0.001, 0.0, 1.0);
            // Smooth window edge taper near +/- support boundaries.
            let edge_fade = if u > 5.0 * self.subsonic_tau_s {
                clamp((post_window - u) / (1.5 * self.subsonic_tau_s), 0.0, 1.0)
            } else {
                1.0
            };
            let env = proximity * causal_fade * edge_fade;

            let n1 = rng.next_bipolar_f64();
            let n2 = rng.next_bipolar_f64();
            let whiz = self.wake_svf.process_sample(n1);
            let body = self.wake_body_svf.process_sample(n2);
            return flush_denormal_f64(self.peak_pa * env * (0.72 * whiz + 0.48 * body));
        }

        let local = t - self.arrival_time_s;
        let support = SHOCK_SUPPORT_TAUS * self.tau_s;
        if local < -support {
            return 0.0;
        }

        let mut shock_alive = true;
        let shock = if local > self.duration_s + support {
            shock_alive = false;
            0.0
        } else {
            let val = self.amp_pa * burgers_nwave_unit(local, self.duration_s, self.tau_s);
            let flushed = flush_denormal_f64(val);
            if local > self.duration_s + 4.0 * self.tau_s && fabs(val) < DENORMAL_THRESHOLD_F64 {
                shock_alive = false;
                0.0
            } else {
                flushed
            }
        };

        let mut wake_alive = false;
        let mut wake = 0.0;
        let wake_t = local - (self.duration_s + 2.0 * self.tau_s);
        if self.wake_mix > 1.0e-9 && wake_t >= 0.0 {
            let u = wake_t / self.wake_tau_s;
            if u < 14.0 {
                wake_alive = true;
                if (self.wake_update_ctr & 15) == 0 {
                    let fc = self.wake_f_end
                        + (self.wake_f_start - self.wake_f_end) * exp(-1.8 * u);
                    self.wake_svf
                        .set_params(SvfMode::BandPass, fc, 1.35, 0.0, sample_rate);
                }
                self.wake_update_ctr = self.wake_update_ctr.wrapping_add(1);

                let onset = 1.0 - exp(-wake_t / 0.0008);
                let env_whip = onset * exp(-u);
                let env_body = onset * exp(-0.65 * u);
                let n1 = rng.next_bipolar_f64();
                let n2 = rng.next_bipolar_f64();
                let whip = self.wake_svf.process_sample(n1) * env_whip;
                let body = self.wake_body_svf.process_sample(n2) * env_body;
                wake = flush_denormal_f64(
                    self.peak_pa * self.wake_mix * (0.16 * whip + 0.11 * body),
                );
            }
        }

        if !shock_alive && !wake_alive {
            self.active = false;
        }
        flush_denormal_f64(shock + wake)
    }
}

/// Supersonic Mach-cone ballistic N-wave shock generator (`AudioMono`, calibrated `PressurePa`).
#[derive(Clone, Debug)]
pub struct BallisticNWave {
    config: BallisticNWaveConfig,
    params: BallisticNWaveParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    voices: Vec<NWaveVoice>,
    rng_seed: [u8; 32],
    rng: NodeRng,
}

impl BallisticNWave {
    /// Creates a new [`BallisticNWave`] after validating `config` and `params`.
    pub fn new(
        config: BallisticNWaveConfig,
        params: BallisticNWaveParams,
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
        &BALLISTIC_NWAVE_PARAMS
    }

    pub fn config(&self) -> &BallisticNWaveConfig {
        &self.config
    }

    pub fn params(&self) -> &BallisticNWaveParams {
        &self.params
    }

    /// Computes exact Mach-cone acoustic arrival time relative to trigger (in seconds).
    ///
    /// Delegates to [`compute_arrival_time_s`].
    #[inline]
    pub fn compute_arrival_time_s(
        mach: f64,
        miss_m: f64,
        downrange_m: f64,
        temp_c: f64,
    ) -> Option<f64> {
        compute_arrival_time_s(mach, miss_m, downrange_m, temp_c)
    }

    /// Returns the Mach-cone arrival time for this node's current parameters (supersonic only).
    pub fn arrival_time_s(&self) -> Option<f64> {
        compute_arrival_time_s(
            self.params.mach_number,
            self.params.miss_distance_m,
            self.params.downrange_distance_m,
            self.params.ambient_temp_c,
        )
    }

    /// Returns the subsonic aerodynamic passby arrival time for this node's current parameters
    /// (`Some` when `mach_number <= 1.0`, `None` when supersonic).
    pub fn subsonic_passby_time_s(&self) -> Option<f64> {
        compute_subsonic_passby_time_s(
            self.params.mach_number,
            self.params.downrange_distance_m,
            self.params.ambient_temp_c,
        )
    }

    /// Returns the pre-allocated voice pool capacity (`24`).
    pub fn voice_capacity(&self) -> usize {
        self.voices.len()
    }

    /// Returns the Whitham peak overpressure and duration for this node's current config/params.
    pub fn whitham_terms(&self) -> Option<WhithamNWave> {
        whitham_nwave_terms(
            self.config.caliber_mm,
            self.config.projectile_length_mm,
            self.params.mach_number,
            self.params.miss_distance_m,
            self.params.ambient_temp_c,
        )
    }

    fn spawn_voice(&mut self, velocity: f64, sample_rate: SampleRate) {
        if self.voices.is_empty() {
            return;
        }
        let vel = clamp(if velocity.is_finite() { velocity } else { 0.0 }, 0.0, 10.0);
        if vel <= 0.0 {
            return;
        }

        // Subsonic regime (mach_number <= 1.0): zero N-wave shock; synthesize physically timed
        // Doppler-swept aerodynamic projectile passby whiz arriving at x / (M * c(T)).
        if self.params.mach_number <= 1.0 {
            let Some(t_passby) = self.subsonic_passby_time_s() else {
                return;
            };
            let mach = self.params.mach_number;
            let miss_m = self.params.miss_distance_m.max(0.1);
            let c = speed_of_sound_mps(self.params.ambient_temp_c);
            let v_mps = (mach * c).max(1.0);
            let subsonic_tau_s = clamp(miss_m / v_mps, 0.004, 0.35);
            let subsonic_mach_eff = clamp(mach, 0.25, 0.82);

            let d_ref_scale = clamp(pow(5.56 / self.config.caliber_mm, 0.55), 0.25, 2.5);
            let subsonic_f_whiz_0 =
                clamp(1850.0 * (0.55 + 0.55 * mach) * d_ref_scale, 280.0, 4800.0);
            let subsonic_f_body_0 =
                clamp(480.0 * (0.55 + 0.55 * mach) * d_ref_scale, 90.0, 1400.0);

            // Calibrated aerodynamic dipole/vortex passby pressure scaling with r^(-1) & caliber.
            let wake_scale = 0.75 + 0.35 * self.params.wake_mix;
            let peak_pa = 12.0
                * vel
                * wake_scale
                * pow(mach, 2.2)
                * (self.config.caliber_mm / 5.56)
                * (4.0 / miss_m);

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

            let sr_f = sample_rate.as_f64();
            let mut wake_svf = ZdfSvf::new();
            wake_svf.set_params(
                SvfMode::BandPass,
                clamp(subsonic_f_whiz_0, 60.0, sr_f * 0.40),
                2.8,
                0.0,
                sample_rate,
            );
            let mut wake_body_svf = ZdfSvf::new();
            wake_body_svf.set_params(
                SvfMode::BandPass,
                clamp(subsonic_f_body_0, 40.0, sr_f * 0.35),
                1.1,
                0.0,
                sample_rate,
            );

            self.voices[slot] = NWaveVoice {
                active: true,
                is_subsonic: true,
                sample_age: 0,
                arrival_time_s: t_passby,
                amp_pa: peak_pa,
                peak_pa,
                duration_s: 2.0 * subsonic_tau_s,
                tau_s: subsonic_tau_s,
                wake_mix: self.params.wake_mix,
                wake_tau_s: subsonic_tau_s,
                wake_f_start: subsonic_f_whiz_0,
                wake_f_end: subsonic_f_body_0,
                wake_svf,
                wake_body_svf,
                wake_update_ctr: 0,
                subsonic_tau_s,
                subsonic_v_mps: v_mps,
                subsonic_miss_m: miss_m,
                subsonic_mach_eff,
                subsonic_f_whiz_0,
                subsonic_f_body_0,
            };
            return;
        }

        let Some(t_arrive) = self.arrival_time_s() else {
            return;
        };
        let Some(terms) = self.whitham_terms() else {
            return;
        };

        let dt = sample_rate.inv_f64();
        let duration_s = terms.duration_s.max(1.0e-6);
        let peak_pa = terms.peak_pressure_pa * vel;

        // Taylor viscous shock thickness scales inversely with overpressure, lower-bounded
        // to >= MIN_SHOCK_TAU_SAMPLES * dt so 10%-90% rise time is strictly >= 3.0 / sr.
        let min_tau_s = MIN_SHOCK_TAU_SAMPLES * dt;
        let viscous_tau_s = clamp(4.0e-4 / peak_pa.max(1.0), 0.0, 0.12 * duration_s);
        let tau_s = if viscous_tau_s > min_tau_s {
            viscous_tau_s
        } else {
            min_tau_s
        };

        // Compensate finite-width Burgers kernel peak attenuation analytically so rendered
        // peak pressure adheres tightly to Whitham dP ~ r^(-3/4) while staying bounded at
        // microscopic durations.
        let eps = clamp(tau_s / duration_s, 1.0e-6, 0.35);
        let t_peak_est = 0.5 * tau_s * ln((1.0 - eps) / eps);
        let g_peak = burgers_nwave_unit(t_peak_est, duration_s, tau_s).max(0.25);
        let amp_pa = peak_pa / g_peak;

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

        let sr_f = sample_rate.as_f64();
        let r_scale = pow(clamp(self.params.miss_distance_m / 4.0, 0.2, 25.0), 0.25);
        let wake_tau_s = clamp(0.018 * r_scale, 0.010, 0.075);
        let wake_f_start = clamp(5200.0 / r_scale, 1800.0, (sr_f * 0.24).min(6800.0));
        let wake_f_end = clamp(1200.0 / r_scale, 400.0, wake_f_start * 0.5);
        let mut wake_svf = ZdfSvf::new();
        wake_svf.set_params(SvfMode::BandPass, wake_f_start, 1.35, 0.0, sample_rate);
        let mut wake_body_svf = ZdfSvf::new();
        wake_body_svf.set_params(
            SvfMode::BandPass,
            clamp(900.0 / r_scale, 280.0, 1800.0),
            0.85,
            0.0,
            sample_rate,
        );

        self.voices[slot] = NWaveVoice {
            active: true,
            is_subsonic: false,
            sample_age: 0,
            arrival_time_s: t_arrive,
            amp_pa,
            peak_pa,
            duration_s,
            tau_s,
            wake_mix: self.params.wake_mix,
            wake_tau_s,
            wake_f_start,
            wake_f_end,
            wake_svf,
            wake_body_svf,
            wake_update_ctr: 0,
            subsonic_tau_s: 0.015,
            subsonic_v_mps: 280.0,
            subsonic_miss_m: 4.0,
            subsonic_mach_eff: 0.75,
            subsonic_f_whiz_0: 1850.0,
            subsonic_f_body_0: 480.0,
        };
    }
}

impl DspNode for BallisticNWave {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &BALLISTIC_NWAVE_DESCRIPTOR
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
        self.voices = vec![NWaveVoice::inactive(); MAX_VOICES];
        self.rng_seed =
            NodeRng::derive_seed(ctx.global_seed, "node", &ctx.node_id, ctx.variation_index);
        self.rng = NodeRng::from_seed(self.rng_seed);
        Ok(())
    }

    fn reset(&mut self) {
        for v in self.voices.iter_mut() {
            *v = NWaveVoice::inactive();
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
                node: BALLISTIC_NWAVE_DESCRIPTOR.type_name,
            })?;
        if out.len() < frames {
            return Err(DspError::PortMismatch {
                node: BALLISTIC_NWAVE_DESCRIPTOR.type_name,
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
                    acc += voice.next_sample(dt, ctx.sample_rate, &mut self.rng);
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
            "mach_number" => Some(0),
            "miss_distance_m" => Some(1),
            "downrange_distance_m" => Some(2),
            "ambient_temp_c" => Some(3),
            "wake_mix" => Some(4),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        let meta = BALLISTIC_NWAVE_PARAMS
            .get(id)
            .ok_or(DspError::UnknownParam("unknown BallisticNWave param id"))?;
        let valid = meta.validate(value)?;
        match id {
            0 => self.params.mach_number = valid,
            1 => self.params.miss_distance_m = valid,
            2 => self.params.downrange_distance_m = valid,
            3 => self.params.ambient_temp_c = valid,
            4 => self.params.wake_mix = valid,
            _ => return Err(DspError::UnknownParam("unknown BallisticNWave param id")),
        }
        Ok(())
    }
}
