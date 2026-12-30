//! Atmospheric acoustic propagation (`AtmosphericPropagation`).
//!
//! Models physically calibrated outdoor sound propagation on `PressurePa` buses:
//! 1. Temperature-dependent speed of sound $c(T) = 331.3\sqrt{1 + T / 273.15}$ (never hardcoded `343.0`).
//! 2. Direct ($r_1$) and ground-reflected ($r_2$) path geometry with spherical $1/r$ spreading.
//! 3. Exact ISO 9613-1:1993 frequency-dependent air absorption (classical/rotational + $\text{O}_2$
//!    and $\text{N}_2$ molecular relaxation) realized as a strictly passive 4-stage `f64` `ZdfSvf`
//!    high-shelf cascade.
//! 4. Fractional-delay Doppler shift via pre-allocated `DelayLine64::read_hermite`, supporting both
//!    `apply_propagation_delay: false` (zero-latency game assets with differential ground bounce
//!    and relative Doppler) and `apply_propagation_delay: true` (full physical time-of-flight).
//! 5. Delany-Bazley / Miki (1990) passive porous ground impedance reflection filter on the delayed
//!    ground-bounce tap `(r2 - r1) / c` when `source_height_m > 0` and `listener_height_m > 0`.

use physfx_core::math::{
    PI, atan2, ceil, clamp, exp, fabs, flush_denormal_f64, hypot, log10, pow, sin,
    speed_of_sound_mps, sqrt, tan,
};
use physfx_core::prelude::{
    AudioSlice, AudioSliceMut, DelayLine64, DspError, DspNode, NodeCategory, NodeDescriptor,
    OnePoleSmoother, PortDirection, PortSpec, PortType, PrepareContext, ProcessContext, SampleRate,
    SignalDomain, SvfMode, ZdfSvf, validate_block_finite,
};
use serde::{Deserialize, Serialize};

use crate::meta::{ParamMeta, validate_range};

/// Static port table for [`AtmosphericPropagation`].
pub const ATMOSPHERIC_PROPAGATION_PORTS: &[PortSpec] = &[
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

/// Static descriptor for [`AtmosphericPropagation`].
pub const ATMOSPHERIC_PROPAGATION_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "AtmosphericPropagation",
    category: NodeCategory::EnvironmentSpace,
    summary: "Temperature-dependent speed of sound, 1/r spreading, ISO 9613-1 air absorption, fractional-delay Doppler, and Miki porous ground reflection",
    ports: ATMOSPHERIC_PROPAGATION_PORTS,
};

/// Parameter metadata table for [`AtmosphericPropagation`].
pub const ATMOSPHERIC_PROPAGATION_PARAMS: &[ParamMeta] = &[
    ParamMeta {
        name: "distance_m",
        default: 10.0,
        min: 0.1,
        max: 20000.0,
        unit: "m",
        description: "Horizontal source-to-listener distance in meters",
    },
    ParamMeta {
        name: "source_height_m",
        default: 1.5,
        min: 0.0,
        max: 1000.0,
        unit: "m",
        description: "Height of the acoustic source above ground in meters",
    },
    ParamMeta {
        name: "listener_height_m",
        default: 1.6,
        min: 0.0,
        max: 1000.0,
        unit: "m",
        description: "Height of the listener/microphone above ground in meters",
    },
    ParamMeta {
        name: "ground_flow_resistivity",
        default: 200.0,
        min: 1.0,
        max: 100000.0,
        unit: "kPa*s/m^2",
        description: "Effective flow resistivity of porous ground (Miki 1990 model; ~200 = grass, ~50000 = asphalt)",
    },
    ParamMeta {
        name: "temp_c",
        default: 20.0,
        min: -60.0,
        max: 60.0,
        unit: "degC",
        description: "Ambient air temperature in degrees Celsius",
    },
    ParamMeta {
        name: "humidity_pct",
        default: 50.0,
        min: 0.0,
        max: 100.0,
        unit: "%",
        description: "Relative air humidity in percent",
    },
    ParamMeta {
        name: "pressure_kpa",
        default: 101.325,
        min: 50.0,
        max: 120.0,
        unit: "kPa",
        description: "Ambient barometric pressure in kilopascals",
    },
];

const PARAM_DISTANCE_M: usize = 0;
const PARAM_SOURCE_HEIGHT_M: usize = 1;
const PARAM_LISTENER_HEIGHT_M: usize = 2;
const PARAM_GROUND_FLOW_RESISTIVITY: usize = 3;
const PARAM_TEMP_C: usize = 4;
const PARAM_HUMIDITY_PCT: usize = 5;
const PARAM_PRESSURE_KPA: usize = 6;

const MIN_DISTANCE_M: f64 = 0.1;
const MAX_DISTANCE_M_PARAM: f64 = 20000.0;
const MIN_CONFIG_MAX_DISTANCE_M: f64 = 1.0;
const MAX_CONFIG_MAX_DISTANCE_M: f64 = 20000.0;
const MIN_TEMP_C: f64 = -60.0;
const MAX_TEMP_C: f64 = 60.0;

const AIR_STAGES: usize = 5;
const AIR_EVAL_POINTS: usize = 8;
const AIR_SHELF_FC_HZ: [f64; AIR_STAGES] = [1000.0, 2800.0, 6200.0, 12000.0, 18500.0];
const AIR_FIT_EVAL_HZ: [f64; AIR_EVAL_POINTS] = [
    800.0, 1400.0, 2400.0, 4000.0, 6500.0, 9500.0, 13000.0, 16000.0,
];
const AIR_SHELF_Q: f64 = physfx_core::math::FRAC_1_SQRT_2;
const AIR_STAGE_MIN_DB: f64 = -36.0;

/// Init-time structural configuration for [`AtmosphericPropagation`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AtmosphericPropagationConfig {
    /// When `false` (default), subtracts initial static propagation delay so game assets start
    /// at `t = 0` while retaining differential ground bounce and relative Doppler.
    /// When `true`, applies full physical time-of-flight delay `r1 / c(T)`.
    pub apply_propagation_delay: bool,
    /// Maximum propagation distance in meters used to pre-allocate the delay buffer (`1.0..=20000.0`).
    pub max_distance_m: f64,
}

impl Default for AtmosphericPropagationConfig {
    fn default() -> Self {
        Self {
            apply_propagation_delay: false,
            max_distance_m: 1000.0,
        }
    }
}

/// Real-time modulatable parameters for [`AtmosphericPropagation`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AtmosphericPropagationParams {
    pub distance_m: f64,
    pub source_height_m: f64,
    pub listener_height_m: f64,
    pub ground_flow_resistivity: f64,
    pub temp_c: f64,
    pub humidity_pct: f64,
    pub pressure_kpa: f64,
}

impl Default for AtmosphericPropagationParams {
    fn default() -> Self {
        Self {
            distance_m: 10.0,
            source_height_m: 1.5,
            listener_height_m: 1.6,
            ground_flow_resistivity: 200.0,
            temp_c: 20.0,
            humidity_pct: 50.0,
            pressure_kpa: 101.325,
        }
    }
}

impl AtmosphericPropagationParams {
    fn validate(&self) -> Result<(), DspError> {
        validate_range(
            "distance_m",
            self.distance_m,
            MIN_DISTANCE_M,
            MAX_DISTANCE_M_PARAM,
        )?;
        validate_range("source_height_m", self.source_height_m, 0.0, 1000.0)?;
        validate_range("listener_height_m", self.listener_height_m, 0.0, 1000.0)?;
        validate_range(
            "ground_flow_resistivity",
            self.ground_flow_resistivity,
            1.0,
            100000.0,
        )?;
        validate_range("temp_c", self.temp_c, MIN_TEMP_C, MAX_TEMP_C)?;
        validate_range("humidity_pct", self.humidity_pct, 0.0, 100.0)?;
        validate_range("pressure_kpa", self.pressure_kpa, 50.0, 120.0)?;
        Ok(())
    }
}

/// Computes the exact physical direct-path acoustic arrival delay in seconds using the
/// temperature-dependent speed of sound $c(T) = 331.3\sqrt{1 + T / 273.15}$.
pub fn compute_arrival_delay_s(
    distance_m: f64,
    source_height_m: f64,
    listener_height_m: f64,
    temp_c: f64,
) -> f64 {
    let r1 = hypot(distance_m, listener_height_m - source_height_m).max(MIN_DISTANCE_M);
    r1 / speed_of_sound_mps(temp_c)
}

/// Exact ISO 9613-1:1993 atmospheric sound attenuation coefficient in **dB per meter**.
///
/// Accounts for classical/rotational losses plus oxygen ($f_{rO}$) and nitrogen ($f_{rN}$)
/// vibrational relaxation as a function of frequency, ambient temperature, relative humidity,
/// and barometric pressure.
pub fn iso9613_attenuation_db_per_m(
    freq_hz: f64,
    temp_c: f64,
    humidity_pct: f64,
    pressure_kpa: f64,
) -> f64 {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return 0.0;
    }
    let t_k = clamp(temp_c + 273.15, 180.0, 380.0);
    let t_ref = 293.15;
    let t_01 = 273.16;
    let p_ref = 101.325;

    let t_rel = t_k / t_ref;
    let p_rel = clamp(pressure_kpa, 10.0, 300.0) / p_ref;
    let rh = clamp(humidity_pct, 0.0, 100.0);

    // ISO 9613-1 Annex B saturation vapor pressure ratio (p_sat / p_r).
    let c_exp = -6.8346 * pow(t_01 / t_k, 1.261) + 4.6151;
    let p_sat_ratio = pow(10.0, c_exp);

    // Molar concentration of water vapor h (percent).
    let h = rh * p_sat_ratio / p_rel;

    // Oxygen relaxation frequency f_rO (Hz).
    let f_ro = p_rel * (24.0 + 4.04e4 * h * ((0.02 + h) / (0.391 + h)));

    // Nitrogen relaxation frequency f_rN (Hz).
    let t_rel_inv_cbrt = pow(t_rel, -1.0 / 3.0);
    let f_rn = p_rel * pow(t_rel, -0.5) * (9.0 + 280.0 * h * exp(-4.170 * (t_rel_inv_cbrt - 1.0)));

    let f2 = freq_hz * freq_hz;
    let classical = 1.84e-11 * (1.0 / p_rel) * sqrt(t_rel);
    let o2_term = 0.01275 * exp(-2239.1 / t_k) / (f_ro + f2 / f_ro);
    let n2_term = 0.1068 * exp(-3352.0 / t_k) / (f_rn + f2 / f_rn);

    let alpha = 8.686 * f2 * (classical + pow(t_rel, -2.5) * (o2_term + n2_term));
    if alpha > 0.0 && alpha.is_finite() {
        alpha
    } else {
        0.0
    }
}

/// Evaluates the exact digital magnitude response (in dB) of a [`ZdfSvf`] in `HighShelf` mode
/// for pre-warped bilinear frequencies `omega = tan(pi * f / sr)` and `g0 = tan(pi * fc / sr)`.
#[inline]
fn zdf_highshelf_mag_db(omega: f64, g0: f64, q: f64, gain_db: f64) -> f64 {
    if fabs(gain_db) < 1.0e-12 {
        return 0.0;
    }
    let a = pow(10.0, gain_db / 40.0);
    let g = g0 * sqrt(a);
    let k = 1.0 / q;
    let g2 = g * g;
    let w2 = omega * omega;
    let a2 = a * a;
    let nr = g2 - a2 * w2;
    let ni = k * a * g * omega;
    let dr = g2 - w2;
    let di = k * g * omega;
    let num = nr * nr + ni * ni;
    let den = (dr * dr + di * di).max(1.0e-30);
    10.0 * log10((num / den).max(1.0e-30))
}

/// Computes the passive non-inverting ground reflection gain from the Miki (1990) porous
/// surface impedance $Z_g(f)$ ($\operatorname{Re}(Z_g) > 1$) and grazing angle $\psi$:
/// $\operatorname{Re}(R_p) = \operatorname{Re}\!\left(\frac{Z_g\sin\psi - 1}{Z_g\sin\psi + 1}\right)$
/// clamped to `[0.0, 0.999]` so porous ground smoothly absorbs grazing waves rather than
/// causing unphysical plane-wave low-frequency cancellation at long distances.
#[inline]
fn miki_reflection_gain(freq_hz: f64, flow_resistivity_kpa: f64, sin_psi: f64) -> f64 {
    let ratio = (freq_hz / flow_resistivity_kpa.max(1.0)).max(1.0e-7);
    let term = pow(ratio, -0.632);
    let z_r = 1.0 + 5.50 * term;
    let z_i = -8.43 * term;
    let a = z_r * sin_psi;
    let b = z_i * sin_psi;
    let denom = (a + 1.0) * (a + 1.0) + b * b;
    let re = (a * a + b * b - 1.0) / denom.max(1.0e-12);
    clamp(re, 0.0, 0.999)
}

/// Strictly passive complementary first-order TPT shelving filter realizing smooth Miki ground
/// reflection response $H(j\Omega) = r_{\text{lo}} H_{\text{lp}} + r_{\text{hi}} H_{\text{hp}}$.
///
/// Since $|H(j\Omega)|^2 = \frac{r_{\text{lo}}^2 g^2 + r_{\text{hi}}^2 \Omega^2}{g^2 + \Omega^2}
/// \le \max(r_{\text{lo}}^2, r_{\text{hi}}^2) < 1$, strict passivity holds for all frequencies.
#[derive(Clone, Copy, Debug)]
struct PassiveGroundShelf {
    state: f64,
    g_coeff: f64,
    r_lo: f64,
    r_hi: f64,
}

impl PassiveGroundShelf {
    const fn new() -> Self {
        Self {
            state: 0.0,
            g_coeff: 0.05,
            r_lo: 0.5,
            r_hi: 0.2,
        }
    }

    fn reset(&mut self) {
        self.state = 0.0;
    }

    fn set_params(&mut self, fc_hz: f64, r_lo: f64, r_hi: f64, sr: SampleRate) {
        let fc = clamp(fc_hz, 80.0, sr.as_f64() * 0.42);
        let g = tan(PI * fc / sr.as_f64());
        self.g_coeff = g / (1.0 + g);
        self.r_lo = clamp(r_lo, 0.0, 0.999);
        self.r_hi = clamp(r_hi, 0.0, 0.999);
    }

    #[inline]
    fn process_sample(&mut self, x: f64) -> f64 {
        let v = (x - self.state) * self.g_coeff;
        let lp = flush_denormal_f64(v + self.state);
        self.state = flush_denormal_f64(lp + v);
        let hp = x - lp;
        self.r_lo * lp + self.r_hi * hp
    }
}

/// Reads from a [`DelayLine64`] smoothly across `[0.0, max_delay - 2]`, joining exact
/// zero-delay `read_int(0)` and `read_linear` (`< 1.0`) continuously into 4-point cubic
/// Hermite interpolation (`>= 1.0`).
#[inline]
fn read_delay_smooth(line: &DelayLine64, delay_samples: f64) -> f64 {
    if delay_samples <= 0.0 {
        line.read_int(0)
    } else if delay_samples < 1.0 {
        line.read_linear(delay_samples)
    } else {
        line.read_hermite(delay_samples)
    }
}

/// Outdoor atmospheric propagation node (`AtmosphericPropagation`).
#[derive(Clone, Debug)]
pub struct AtmosphericPropagation {
    config: AtmosphericPropagationConfig,
    params: AtmosphericPropagationParams,
    sample_rate: SampleRate,
    max_block_size: usize,

    delay_line: DelayLine64,
    initial_delay_s: f64,

    // Smoothed physical parameters.
    distance_smooth: OnePoleSmoother,
    source_height_smooth: OnePoleSmoother,
    listener_height_smooth: OnePoleSmoother,
    flow_res_smooth: OnePoleSmoother,
    temp_smooth: OnePoleSmoother,
    humidity_smooth: OnePoleSmoother,
    pressure_smooth: OnePoleSmoother,

    // Passive 5-stage ISO 9613-1 high-shelf cascade + precomputed warped frequencies.
    air_filters: [ZdfSvf; AIR_STAGES],
    air_fc_clamped: [f64; AIR_STAGES],
    air_g0: [f64; AIR_STAGES],
    air_eval_hz: [f64; AIR_EVAL_POINTS],
    air_eval_omega: [f64; AIR_EVAL_POINTS],
    air_stage_gains_db: [f64; AIR_STAGES],
    air_gain_smooth: [OnePoleSmoother; AIR_STAGES],

    // Passive Miki ground-reflection shelving filter.
    ground_shelf: PassiveGroundShelf,
    air_cache_dirty: bool,
    last_air_r1: f64,
    last_air_temp: f64,
    last_air_hum: f64,
    last_air_pres: f64,
    last_ground_sin_psi: f64,
    last_ground_sigma: f64,
}

impl AtmosphericPropagation {
    pub fn new(
        config: AtmosphericPropagationConfig,
        params: AtmosphericPropagationParams,
    ) -> Result<Self, DspError> {
        if !config.max_distance_m.is_finite()
            || config.max_distance_m < MIN_CONFIG_MAX_DISTANCE_M
            || config.max_distance_m > MAX_CONFIG_MAX_DISTANCE_M
        {
            return Err(DspError::InvalidConfig(
                "max_distance_m must be finite and in 1.0..=20000.0",
            ));
        }
        params.validate()?;

        let sr = SampleRate::HZ_48000;
        let initial_delay_s = compute_arrival_delay_s(
            params.distance_m,
            params.source_height_m,
            params.listener_height_m,
            params.temp_c,
        );
        let mut node = Self {
            distance_smooth: OnePoleSmoother::new(params.distance_m, 4.0, sr),
            source_height_smooth: OnePoleSmoother::new(params.source_height_m, 4.0, sr),
            listener_height_smooth: OnePoleSmoother::new(params.listener_height_m, 4.0, sr),
            flow_res_smooth: OnePoleSmoother::new(params.ground_flow_resistivity, 5.0, sr),
            temp_smooth: OnePoleSmoother::new(params.temp_c, 5.0, sr),
            humidity_smooth: OnePoleSmoother::new(params.humidity_pct, 5.0, sr),
            pressure_smooth: OnePoleSmoother::new(params.pressure_kpa, 5.0, sr),
            config,
            params,
            sample_rate: sr,
            max_block_size: 0,
            delay_line: DelayLine64::new(16),
            initial_delay_s,
            air_filters: [ZdfSvf::new(); AIR_STAGES],
            air_fc_clamped: AIR_SHELF_FC_HZ,
            air_g0: [0.0; AIR_STAGES],
            air_eval_hz: AIR_FIT_EVAL_HZ,
            air_eval_omega: [0.0; AIR_EVAL_POINTS],
            air_stage_gains_db: [0.0; AIR_STAGES],
            air_gain_smooth: [OnePoleSmoother::new(0.0, 4.0, sr); AIR_STAGES],
            ground_shelf: PassiveGroundShelf::new(),
            air_cache_dirty: true,
            last_air_r1: -1.0,
            last_air_temp: -1000.0,
            last_air_hum: -1.0,
            last_air_pres: -1.0,
            last_ground_sin_psi: -1.0,
            last_ground_sigma: -1.0,
        };
        node.precompute_air_grid(sr);
        node.snap_filters();
        Ok(node)
    }

    pub fn config(&self) -> &AtmosphericPropagationConfig {
        &self.config
    }

    pub fn params(&self) -> &AtmosphericPropagationParams {
        &self.params
    }

    pub fn params_meta() -> &'static [ParamMeta] {
        ATMOSPHERIC_PROPAGATION_PARAMS
    }

    /// Returns the physical acoustic direct-path arrival delay in seconds for the current
    /// parameters, regardless of `apply_propagation_delay`.
    pub fn physical_arrival_delay_s(&self) -> f64 {
        compute_arrival_delay_s(
            self.params.distance_m,
            self.params.source_height_m,
            self.params.listener_height_m,
            self.params.temp_c,
        )
    }

    fn precompute_air_grid(&mut self, sr: SampleRate) {
        let fs = sr.as_f64();
        let max_fc = fs * 0.44;
        let max_eval = fs * 0.46;
        for i in 0..AIR_STAGES {
            let fc = clamp(AIR_SHELF_FC_HZ[i], 50.0, max_fc);
            self.air_fc_clamped[i] = fc;
            self.air_g0[i] = tan(PI * fc / fs);
        }
        for m in 0..AIR_EVAL_POINTS {
            let fe = clamp(AIR_FIT_EVAL_HZ[m], 80.0, max_eval);
            self.air_eval_hz[m] = fe;
            self.air_eval_omega[m] = tan(PI * fe / fs);
        }
    }

    /// Fits the 5 passive high-shelf stage gains (all `<= 0 dB`) by damped Gauss-Newton
    /// coordinate least-squares to match exact ISO 9613-1 attenuation across `800 Hz .. 16 kHz`
    /// for distance `r1`. Zero allocations.
    fn fit_iso9613_gains(
        &self,
        r1: f64,
        temp_c: f64,
        humidity_pct: f64,
        pressure_kpa: f64,
    ) -> [f64; AIR_STAGES] {
        let mut target_db = [0.0f64; AIR_EVAL_POINTS];
        for m in 0..AIR_EVAL_POINTS {
            let alpha = iso9613_attenuation_db_per_m(
                self.air_eval_hz[m],
                temp_c,
                humidity_pct,
                pressure_kpa,
            );
            target_db[m] = -clamp(alpha * r1, 0.0, 180.0);
        }

        let mut gains = [0.0f64; AIR_STAGES];
        let mut resp = [[0.0f64; AIR_EVAL_POINTS]; AIR_STAGES];
        let mut total_db = [0.0f64; AIR_EVAL_POINTS];

        // Damped Gauss-Newton coordinate least-squares across the 5 passive Butterworth shelves.
        for _ in 0..12 {
            for j in 0..AIR_STAGES {
                let g0 = self.air_g0[j];
                let g_cur = gains[j];
                let step = if g_cur > AIR_STAGE_MIN_DB + 0.5 {
                    -0.25
                } else {
                    0.25
                };
                let g_probe = g_cur + step;

                let mut num = 0.0;
                let mut den = 1.0e-6;
                for m in 0..AIR_EVAL_POINTS {
                    let residual = target_db[m] - total_db[m];
                    let h_probe =
                        zdf_highshelf_mag_db(self.air_eval_omega[m], g0, AIR_SHELF_Q, g_probe);
                    let deriv = (h_probe - resp[j][m]) / step;
                    num += residual * deriv;
                    den += deriv * deriv;
                }

                let delta = clamp(0.8 * (num / den), -12.0, 12.0);
                let updated = clamp(g_cur + delta, AIR_STAGE_MIN_DB, 0.0);
                if fabs(updated - g_cur) > 1.0e-6 {
                    gains[j] = updated;
                    for m in 0..AIR_EVAL_POINTS {
                        let new_h =
                            zdf_highshelf_mag_db(self.air_eval_omega[m], g0, AIR_SHELF_Q, updated);
                        total_db[m] += new_h - resp[j][m];
                        resp[j][m] = new_h;
                    }
                }
            }
        }
        gains
    }

    fn update_air_targets(&mut self, r1: f64, temp_c: f64, humidity_pct: f64, pressure_kpa: f64) {
        let moved = self.air_cache_dirty
            || fabs(r1 - self.last_air_r1) > 1.0e-3
            || fabs(temp_c - self.last_air_temp) > 1.0e-3
            || fabs(humidity_pct - self.last_air_hum) > 1.0e-3
            || fabs(pressure_kpa - self.last_air_pres) > 1.0e-3;
        if !moved {
            return;
        }
        let target_gains = self.fit_iso9613_gains(r1, temp_c, humidity_pct, pressure_kpa);
        for i in 0..AIR_STAGES {
            self.air_gain_smooth[i].set_target(target_gains[i]);
        }
        self.last_air_r1 = r1;
        self.last_air_temp = temp_c;
        self.last_air_hum = humidity_pct;
        self.last_air_pres = pressure_kpa;
        self.air_cache_dirty = false;
    }

    fn update_ground_filter(&mut self, sin_psi: f64, sigma_kpa: f64) {
        if fabs(sin_psi - self.last_ground_sin_psi) < 1.0e-5
            && fabs(sigma_kpa - self.last_ground_sigma) < 1.0e-3
        {
            return;
        }
        let r_lo = miki_reflection_gain(125.0, sigma_kpa, sin_psi);
        let r_hi = miki_reflection_gain(4000.0, sigma_kpa, sin_psi);

        // Transition frequency where |Z_g(f)| * sin(psi) ~ 1 under Miki's impedance curve.
        let ratio = (10.07 * sin_psi) / (1.0 - sin_psi).max(0.05);
        let fc_trans = sigma_kpa * pow(ratio.max(1.0e-6), 1.0 / 0.632);
        let fc = clamp(fc_trans, 200.0, 4000.0);

        self.ground_shelf
            .set_params(fc, r_lo, r_hi, self.sample_rate);
        self.last_ground_sin_psi = sin_psi;
        self.last_ground_sigma = sigma_kpa;
    }

    fn apply_air_stage_coeffs(&mut self, gains: [f64; AIR_STAGES]) {
        for i in 0..AIR_STAGES {
            if fabs(gains[i] - self.air_stage_gains_db[i]) > 1.0e-7 || self.air_cache_dirty {
                self.air_filters[i].set_params(
                    SvfMode::HighShelf,
                    self.air_fc_clamped[i],
                    AIR_SHELF_Q,
                    gains[i],
                    self.sample_rate,
                );
                self.air_stage_gains_db[i] = gains[i];
            }
        }
    }

    fn snap_filters(&mut self) {
        let r1 = hypot(
            self.params.distance_m,
            self.params.listener_height_m - self.params.source_height_m,
        )
        .max(MIN_DISTANCE_M);
        let gains = self.fit_iso9613_gains(
            r1,
            self.params.temp_c,
            self.params.humidity_pct,
            self.params.pressure_kpa,
        );
        for i in 0..AIR_STAGES {
            self.air_gain_smooth[i].reset(gains[i]);
            self.air_filters[i].set_params(
                SvfMode::HighShelf,
                self.air_fc_clamped[i],
                AIR_SHELF_Q,
                gains[i],
                self.sample_rate,
            );
            self.air_stage_gains_db[i] = gains[i];
        }
        self.last_air_r1 = r1;
        self.last_air_temp = self.params.temp_c;
        self.last_air_hum = self.params.humidity_pct;
        self.last_air_pres = self.params.pressure_kpa;
        self.air_cache_dirty = false;

        let h_sum = self.params.source_height_m + self.params.listener_height_m;
        let psi = atan2(h_sum, self.params.distance_m);
        let sin_psi = clamp(sin(psi), 0.0, 1.0);
        self.last_ground_sin_psi = -1.0;
        self.last_ground_sigma = -1.0;
        self.update_ground_filter(sin_psi, self.params.ground_flow_resistivity);
    }

    #[inline]
    fn air_smoothers_active(&self) -> bool {
        self.air_gain_smooth
            .iter()
            .any(|s| fabs(s.target() - s.current()) > 0.0)
    }
}

impl DspNode for AtmosphericPropagation {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &ATMOSPHERIC_PROPAGATION_DESCRIPTOR
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<(), DspError> {
        if ctx.sample_rate.as_u32() == 0 {
            return Err(DspError::InvalidConfig("sample_rate must be > 0"));
        }
        self.sample_rate = ctx.sample_rate;
        self.max_block_size = ctx.max_block_size;

        // Pre-allocate delay buffer sized for max_distance_m at coldest air speed c(-60 C),
        // with headroom for source/listener elevation and Hermite interpolation taps.
        let c_min = speed_of_sound_mps(MIN_TEMP_C);
        let max_path_m = self.config.max_distance_m * 1.1 + 32.0;
        let max_delay_samples = ceil((max_path_m / c_min) * ctx.sample_rate.as_f64()) as usize + 16;
        self.delay_line = DelayLine64::new(max_delay_samples);

        self.distance_smooth.set_time_ms(4.0, ctx.sample_rate);
        self.source_height_smooth.set_time_ms(4.0, ctx.sample_rate);
        self.listener_height_smooth
            .set_time_ms(4.0, ctx.sample_rate);
        self.flow_res_smooth.set_time_ms(5.0, ctx.sample_rate);
        self.temp_smooth.set_time_ms(5.0, ctx.sample_rate);
        self.humidity_smooth.set_time_ms(5.0, ctx.sample_rate);
        self.pressure_smooth.set_time_ms(5.0, ctx.sample_rate);
        for s in &mut self.air_gain_smooth {
            s.set_time_ms(4.0, ctx.sample_rate);
        }

        self.precompute_air_grid(ctx.sample_rate);
        self.reset();
        Ok(())
    }

    fn reset(&mut self) {
        self.delay_line.reset();
        for f in &mut self.air_filters {
            f.reset();
        }
        self.ground_shelf.reset();

        self.distance_smooth.reset(self.params.distance_m);
        self.source_height_smooth.reset(self.params.source_height_m);
        self.listener_height_smooth
            .reset(self.params.listener_height_m);
        self.flow_res_smooth
            .reset(self.params.ground_flow_resistivity);
        self.temp_smooth.reset(self.params.temp_c);
        self.humidity_smooth.reset(self.params.humidity_pct);
        self.pressure_smooth.reset(self.params.pressure_kpa);

        self.initial_delay_s = self.physical_arrival_delay_s();
        self.air_cache_dirty = true;
        self.snap_filters();
    }

    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let frames = ctx.block_frames;
        if frames > self.max_block_size {
            return Err(DspError::BlockTooLarge {
                actual: frames,
                max: self.max_block_size,
            });
        }
        let in_slice =
            ctx.audio_in
                .first()
                .and_then(AudioSlice::as_mono)
                .ok_or(DspError::PortMismatch {
                    node: ATMOSPHERIC_PROPAGATION_DESCRIPTOR.type_name,
                })?;
        let out_slice = ctx
            .audio_out
            .first_mut()
            .and_then(AudioSliceMut::as_mono_mut)
            .ok_or(DspError::PortMismatch {
                node: ATMOSPHERIC_PROPAGATION_DESCRIPTOR.type_name,
            })?;
        if in_slice.len() < frames || out_slice.len() < frames {
            return Err(DspError::PortMismatch {
                node: ATMOSPHERIC_PROPAGATION_DESCRIPTOR.type_name,
            });
        }
        if frames == 0 {
            return Ok(());
        }

        let sr_f64 = self.sample_rate.as_f64();
        let max_delay_f64 = self.delay_line.max_delay().saturating_sub(2) as f64;
        let apply_delay = self.config.apply_propagation_delay;
        let initial_delay_s = self.initial_delay_s;

        // Refresh ISO 9613-1 target shelf gains at block granularity from current target state
        // (individual shelf stage gains are smoothed per-sample by `air_gain_smooth`).
        let r1_block = hypot(
            self.distance_smooth.target(),
            self.listener_height_smooth.target() - self.source_height_smooth.target(),
        )
        .max(MIN_DISTANCE_M);
        self.update_air_targets(
            r1_block,
            self.temp_smooth.target(),
            self.humidity_smooth.target(),
            self.pressure_smooth.target(),
        );

        let air_moving = self.air_smoothers_active();

        for i in 0..frames {
            let d = self.distance_smooth.next_sample();
            let h_s = self.source_height_smooth.next_sample();
            let h_r = self.listener_height_smooth.next_sample();
            let sigma = self.flow_res_smooth.next_sample();
            let temp_c = self.temp_smooth.next_sample();
            let _hum = self.humidity_smooth.next_sample();
            let _pres = self.pressure_smooth.next_sample();

            let c = speed_of_sound_mps(temp_c);
            let r1 = hypot(d, h_r - h_s).max(MIN_DISTANCE_M);
            let r2 = hypot(d, h_r + h_s).max(MIN_DISTANCE_M);

            let raw_delay_s = r1 / c;
            let direct_delay_s = if apply_delay {
                raw_delay_s
            } else {
                (raw_delay_s - initial_delay_s).max(0.0)
            };
            let direct_delay_samples = clamp(direct_delay_s * sr_f64, 0.0, max_delay_f64);

            self.delay_line.push(flush_denormal_f64(in_slice[i] as f64));

            let direct = read_delay_smooth(&self.delay_line, direct_delay_samples) / r1;

            let mut combined = direct;
            if h_s > 0.0 && h_r > 0.0 {
                let diff_delay_s = ((r2 - r1) / c).max(0.0);
                let refl_delay_samples =
                    clamp((direct_delay_s + diff_delay_s) * sr_f64, 0.0, max_delay_f64);
                let psi = atan2(h_s + h_r, d);
                let sin_psi = clamp(sin(psi), 0.0, 1.0);
                self.update_ground_filter(sin_psi, sigma);

                let refl_tap = read_delay_smooth(&self.delay_line, refl_delay_samples) / r2;
                combined += self.ground_shelf.process_sample(refl_tap);
            } else {
                self.ground_shelf.reset();
            }

            if air_moving {
                let mut g = [0.0f64; AIR_STAGES];
                for s in 0..AIR_STAGES {
                    g[s] = self.air_gain_smooth[s].next_sample();
                }
                self.apply_air_stage_coeffs(g);
            }

            let mut y = combined;
            for f in &mut self.air_filters {
                y = f.process_sample(y);
            }
            out_slice[i] = flush_denormal_f64(y) as f32;
        }

        if let Err(sample_offset) = validate_block_finite(&out_slice[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "distance_m" => Some(PARAM_DISTANCE_M),
            "source_height_m" => Some(PARAM_SOURCE_HEIGHT_M),
            "listener_height_m" => Some(PARAM_LISTENER_HEIGHT_M),
            "ground_flow_resistivity" => Some(PARAM_GROUND_FLOW_RESISTIVITY),
            "temp_c" => Some(PARAM_TEMP_C),
            "humidity_pct" => Some(PARAM_HUMIDITY_PCT),
            "pressure_kpa" => Some(PARAM_PRESSURE_KPA),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        match id {
            PARAM_DISTANCE_M => {
                let v = validate_range("distance_m", value, MIN_DISTANCE_M, MAX_DISTANCE_M_PARAM)?;
                self.params.distance_m = v;
                self.distance_smooth.set_target(v);
                self.air_cache_dirty = true;
                Ok(())
            }
            PARAM_SOURCE_HEIGHT_M => {
                let v = validate_range("source_height_m", value, 0.0, 1000.0)?;
                self.params.source_height_m = v;
                self.source_height_smooth.set_target(v);
                self.air_cache_dirty = true;
                Ok(())
            }
            PARAM_LISTENER_HEIGHT_M => {
                let v = validate_range("listener_height_m", value, 0.0, 1000.0)?;
                self.params.listener_height_m = v;
                self.listener_height_smooth.set_target(v);
                self.air_cache_dirty = true;
                Ok(())
            }
            PARAM_GROUND_FLOW_RESISTIVITY => {
                let v = validate_range("ground_flow_resistivity", value, 1.0, 100000.0)?;
                self.params.ground_flow_resistivity = v;
                self.flow_res_smooth.set_target(v);
                Ok(())
            }
            PARAM_TEMP_C => {
                let v = validate_range("temp_c", value, MIN_TEMP_C, MAX_TEMP_C)?;
                self.params.temp_c = v;
                self.temp_smooth.set_target(v);
                self.air_cache_dirty = true;
                Ok(())
            }
            PARAM_HUMIDITY_PCT => {
                let v = validate_range("humidity_pct", value, 0.0, 100.0)?;
                self.params.humidity_pct = v;
                self.humidity_smooth.set_target(v);
                self.air_cache_dirty = true;
                Ok(())
            }
            PARAM_PRESSURE_KPA => {
                let v = validate_range("pressure_kpa", value, 50.0, 120.0)?;
                self.params.pressure_kpa = v;
                self.pressure_smooth.set_target(v);
                self.air_cache_dirty = true;
                Ok(())
            }
            _ => Err(DspError::UnknownParam(
                "unknown AtmosphericPropagation param id",
            )),
        }
    }
}
