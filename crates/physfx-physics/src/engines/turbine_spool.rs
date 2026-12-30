//! Dual-spool jet turbine & turbofan aeroacoustic synthesizer (`TurbineSpool`).
//!
//! Implements [`PeriodicSource`] (`fundamental_period_s() == Some(60.0 / n1_rpm)`) so `physfx loop`
//! wraps N1 fan BPF harmonics and supersonic `1x N1` buzz-saw Multiple Pure Tones (MPTs) with
//! exact phase coherence across seamless loop seams.
//!
//! Synthesizes five physically grounded jet engine acoustic layers in calibrated Pascals (`PressurePa`):
//! 1. **Dual-spool (`N1`/`N2`) BPF + stator interaction tones:** band-limited additive harmonics
//!    (smoothly muted above `0.47 * sr`) at N1 fan BPF (`fan_blades * n1_rpm / 60`), 2x/3x
//!    harmonics, N2 core compressor BPF (`N2_COMPRESSOR_BLADES * n2_rpm / 60`), and N1/N2
//!    rotor-stator sum/difference interaction tones.
//! 2. **Supersonic fan-tip buzz-saw Multiple Pure Tones (MPTs):** when
//!    `fan_tip_mach = (TAU * fan_radius_m * n1_rpm / 60) / c(20°C)` exceeds `0.95` (ramping smoothly
//!    to full strength for `> 1.05`), activates deterministic staggered `1x N1` shaft-order
//!    harmonics (`k = 1..=min(fan_blades, 24)` below Nyquist).
//! 3. **Compressor surge modulation (`surge_depth`):** 4–9 Hz Helmholtz stall oscillation imposing
//!    harsh intake chugging pulses, amplitude drops, and aerodynamic pitch unloading.
//! 4. **Lighthill/Tam jet shear-layer roar + BBSAN + afterburner:** multi-band `ZdfSvf`-shaped
//!    turbulence scaling smoothly with `exhaust_mach`, Broadband Shock-Associated Noise (BBSAN)
//!    spectral ridge for supersonic `exhaust_mach > 1.0`, and `afterburner_mix` sub-bass crackling
//!    combustion roar.
//! 5. **Observer directivity crossfade (`observer_angle_deg`):** `0..60°` emphasizes forward intake
//!    fan whine & buzz-saw MPTs; `110..180°` emphasizes aft jet shear roar, BBSAN, and afterburner.

use serde::{Deserialize, Serialize};

use physfx_core::dsp::{SvfMode, ZdfSvf, validate_block_finite};
use physfx_core::math::{
    PI, TAU, clamp, cos, exp, fabs, floor, flush_denormal_f64, lerp, pow, sin, speed_of_sound_mps,
    sqrt, tanh,
};
use physfx_core::prelude::{
    AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, NodeRng, OnePoleSmoother,
    PeriodicSource, PortDirection, PortSpec, PortType, PrepareContext, ProcessContext, SampleRate,
    SignalDomain,
};

use crate::ParamMeta;

/// Minimum and maximum configurable N1 fan blade counts.
pub const MIN_FAN_BLADES: usize = 8;
pub const MAX_FAN_BLADES: usize = 64;

/// Representative stage-1 high-pressure compressor (`N2`) blade count (coprime with default 22).
pub const N2_COMPRESSOR_BLADES: usize = 29;

/// Maximum number of `1x N1` buzz-saw Multiple Pure Tone (MPT) shaft orders synthesized.
const MAX_MPT_ORDERS: usize = 24;

/// Control-rate sub-block stride (samples) for updating jet/BBSAN/afterburner SVF filters.
const COEFF_UPDATE_STRIDE: usize = 8;

/// Reference air temperature (20°C) used for fan-tip Mach computation.
const REF_TEMP_C: f64 = 20.0;

fn default_fan_blades() -> usize {
    22
}

fn default_fan_radius_m() -> f64 {
    0.85
}

/// Init-time structural configuration for [`TurbineSpool`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TurbineSpoolConfig {
    /// Number of N1 front fan blades (`8..=64`, default `22`).
    #[serde(default = "default_fan_blades")]
    pub fan_blades: usize,
    /// N1 fan tip radius in meters (`0.05..=2.5`, default `0.85`).
    #[serde(default = "default_fan_radius_m")]
    pub fan_radius_m: f64,
}

impl Default for TurbineSpoolConfig {
    fn default() -> Self {
        Self {
            fan_blades: 22,
            fan_radius_m: 0.85,
        }
    }
}

impl TurbineSpoolConfig {
    pub fn validate(&self) -> Result<(), DspError> {
        if self.fan_blades < MIN_FAN_BLADES || self.fan_blades > MAX_FAN_BLADES {
            return Err(DspError::InvalidConfig("fan_blades must be in 8..=64"));
        }
        if !self.fan_radius_m.is_finite() || self.fan_radius_m < 0.05 || self.fan_radius_m > 2.5 {
            return Err(DspError::InvalidConfig(
                "fan_radius_m must be finite and in 0.05..=2.5",
            ));
        }
        Ok(())
    }
}

/// Runtime modulatable parameters for [`TurbineSpool`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TurbineSpoolParams {
    /// Low-pressure N1 fan shaft speed in RPM (`500.0..=50000.0`, default `3600.0`).
    pub n1_rpm: f64,
    /// High-pressure N2 core compressor shaft speed in RPM (`1000.0..=80000.0`, default `11500.0`).
    pub n2_rpm: f64,
    /// Jet exhaust plume Mach number (`0.05..=3.0`, default `0.85`).
    pub exhaust_mach: f64,
    /// Observer polar angle in degrees (`0.0..=180.0`, default `60.0`; `0` = intake, `180` = aft exhaust).
    pub observer_angle_deg: f64,
    /// Afterburner / reheat combustion roar mix (`0.0..=1.0`, default `0.0`).
    pub afterburner_mix: f64,
    /// Compressor surge / stall oscillation depth (`0.0..=1.0`, default `0.0`).
    pub surge_depth: f64,
}

impl Default for TurbineSpoolParams {
    fn default() -> Self {
        Self {
            n1_rpm: 3_600.0,
            n2_rpm: 11_500.0,
            exhaust_mach: 0.85,
            observer_angle_deg: 60.0,
            afterburner_mix: 0.0,
            surge_depth: 0.0,
        }
    }
}

impl TurbineSpoolParams {
    pub fn validate(&self) -> Result<(), DspError> {
        TURBINE_SPOOL_PARAMS[0].validate(self.n1_rpm)?;
        TURBINE_SPOOL_PARAMS[1].validate(self.n2_rpm)?;
        TURBINE_SPOOL_PARAMS[2].validate(self.exhaust_mach)?;
        TURBINE_SPOOL_PARAMS[3].validate(self.observer_angle_deg)?;
        TURBINE_SPOOL_PARAMS[4].validate(self.afterburner_mix)?;
        TURBINE_SPOOL_PARAMS[5].validate(self.surge_depth)?;
        Ok(())
    }
}

/// Physical parameter metadata table for [`TurbineSpool`].
pub static TURBINE_SPOOL_PARAMS: [ParamMeta; 6] = [
    ParamMeta {
        id: 0,
        name: "n1_rpm",
        default: 3_600.0,
        min: 500.0,
        max: 50_000.0,
        unit: "rpm",
        description: "Low-pressure N1 fan shaft speed governing fan BPF and supersonic buzz-saw tip Mach.",
    },
    ParamMeta {
        id: 1,
        name: "n2_rpm",
        default: 11_500.0,
        min: 1_000.0,
        max: 80_000.0,
        unit: "rpm",
        description: "High-pressure N2 core compressor shaft speed governing core BPF and stator interaction tones.",
    },
    ParamMeta {
        id: 2,
        name: "exhaust_mach",
        default: 0.85,
        min: 0.05,
        max: 3.0,
        unit: "mach",
        description: "Exhaust jet Mach number scaling Lighthill/Tam shear-layer roar and supersonic BBSAN shock noise.",
    },
    ParamMeta {
        id: 3,
        name: "observer_angle_deg",
        default: 60.0,
        min: 0.0,
        max: 180.0,
        unit: "deg",
        description: "Observer polar angle from engine axis (0 = forward intake whine/buzz-saw, 180 = aft jet exhaust roar).",
    },
    ParamMeta {
        id: 4,
        name: "afterburner_mix",
        default: 0.0,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Afterburner / reheat sub-bass combustion crackle and low-frequency roar mix.",
    },
    ParamMeta {
        id: 5,
        name: "surge_depth",
        default: 0.0,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Compressor stall/surge Helmholtz oscillation depth (4-9 Hz harsh chugging & intake pitch dip).",
    },
];

static TURBINE_SPOOL_PORTS: [PortSpec; 1] = [PortSpec {
    name: "out",
    port_type: PortType::AudioMono,
    direction: PortDirection::Output,
    domain: SignalDomain::PressurePa,
}];

/// Static node descriptor for [`TurbineSpool`].
pub static TURBINE_SPOOL_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "TurbineSpool",
    category: NodeCategory::EnginesRotors,
    summary: "Dual-spool N1/N2 jet turbine tones, supersonic fan-tip buzz-saw MPTs, compressor surge modulation, Lighthill/Tam jet roar + BBSAN + afterburner, and polar observer directivity in calibrated Pascals.",
    ports: &TURBINE_SPOOL_PORTS,
};

/// Computes the N1 fan tip Mach number at standard $20^\circ\text{C}$ dry air:
/// $M_{\text{tip}} = (2\pi R_{\text{fan}} \cdot \text{N1}_{\text{RPM}} / 60) / c(20^\circ\text{C})$.
#[inline]
pub fn turbine_fan_tip_mach(fan_radius_m: f64, n1_rpm: f64) -> f64 {
    if !fan_radius_m.is_finite() || !n1_rpm.is_finite() || fan_radius_m <= 0.0 || n1_rpm < 0.0 {
        return 0.0;
    }
    let v_tip = TAU * fan_radius_m * (n1_rpm / 60.0);
    v_tip / speed_of_sound_mps(REF_TEMP_C)
}

/// Smooth anti-aliasing gain rolloff reaching strictly `0.0` at `0.47 * sr`.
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

/// Smooth cubic Hermite ramp on `[edge0, edge1]`.
#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let u = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Dual-spool jet turbine & turbofan generator (`AudioMono`, calibrated `PressurePa`).
#[derive(Clone, Debug)]
pub struct TurbineSpool {
    config: TurbineSpoolConfig,
    params: TurbineSpoolParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    rng_seed: [u8; 32],
    rng: NodeRng,
    // Dual-spool shaft phase accumulators in [0.0, 1.0)
    theta_n1: f64,
    theta_n2: f64,
    surge_phase: f64,
    // Deterministic per-order buzz-saw MPT amplitude & phase tables
    mpt_orders: usize,
    mpt_amp: [f64; MAX_MPT_ORDERS],
    mpt_phase: [f64; MAX_MPT_ORDERS],
    // Parameter smoothers
    n1_sm: OnePoleSmoother,
    n2_sm: OnePoleSmoother,
    mach_sm: OnePoleSmoother,
    angle_sm: OnePoleSmoother,
    ab_sm: OnePoleSmoother,
    surge_sm: OnePoleSmoother,
    // Seamless 4-band Tam/Lighthill jet roar, BBSAN shock cell, afterburner & intake shear filters
    jet_sub_lp: ZdfSvf,
    jet_low_lp: ZdfSvf,
    jet_low_hp: ZdfSvf,
    jet_mid_bp: ZdfSvf,
    jet_fine_bp: ZdfSvf,
    intake_air_bp: ZdfSvf,
    n1_howl_bp: ZdfSvf,
    n2_howl_bp: ZdfSvf,
    bbsan_bp: ZdfSvf,
    ab_sub_lp: ZdfSvf,
    ab_crackle_bp: ZdfSvf,
    surge_chug_bp: ZdfSvf,
    // Multi-timescale turbulent plume billow & intake shear modulation states
    rumble_state: f64,
    rumble_coeff: f64,
    billow_state: f64,
    billow_coeff: f64,
    tone_mod_state: f64,
    tone_mod_coeff: f64,
    // Cached per-sub-block filter gains
    jet_sub_gain: f64,
    jet_low_gain: f64,
    jet_mid_gain: f64,
    jet_fine_gain: f64,
    intake_air_gain: f64,
    n1_howl_gain: f64,
    n2_howl_gain: f64,
    bbsan_gain: f64,
    ab_sub_gain: f64,
    ab_crackle_gain: f64,
    surge_chug_gain: f64,
}

impl TurbineSpool {
    /// Creates a new [`TurbineSpool`] after validating `config` and `params`.
    pub fn new(config: TurbineSpoolConfig, params: TurbineSpoolParams) -> Result<Self, DspError> {
        config.validate()?;
        params.validate()?;
        let sr = SampleRate::HZ_48000;
        let mut node = Self {
            config,
            params,
            sample_rate: sr,
            max_block_size: 0,
            rng_seed: [0u8; 32],
            rng: NodeRng::from_seed([0u8; 32]),
            theta_n1: 0.0,
            theta_n2: 0.0,
            surge_phase: 0.0,
            mpt_orders: config.fan_blades.min(MAX_MPT_ORDERS),
            mpt_amp: [0.0; MAX_MPT_ORDERS],
            mpt_phase: [0.0; MAX_MPT_ORDERS],
            n1_sm: OnePoleSmoother::new(params.n1_rpm, 6.0, sr),
            n2_sm: OnePoleSmoother::new(params.n2_rpm, 6.0, sr),
            mach_sm: OnePoleSmoother::new(params.exhaust_mach, 6.0, sr),
            angle_sm: OnePoleSmoother::new(params.observer_angle_deg, 6.0, sr),
            ab_sm: OnePoleSmoother::new(params.afterburner_mix, 6.0, sr),
            surge_sm: OnePoleSmoother::new(params.surge_depth, 6.0, sr),
            jet_sub_lp: ZdfSvf::new(),
            jet_low_lp: ZdfSvf::new(),
            jet_low_hp: ZdfSvf::new(),
            jet_mid_bp: ZdfSvf::new(),
            jet_fine_bp: ZdfSvf::new(),
            intake_air_bp: ZdfSvf::new(),
            n1_howl_bp: ZdfSvf::new(),
            n2_howl_bp: ZdfSvf::new(),
            bbsan_bp: ZdfSvf::new(),
            ab_sub_lp: ZdfSvf::new(),
            ab_crackle_bp: ZdfSvf::new(),
            surge_chug_bp: ZdfSvf::new(),
            rumble_state: 0.0,
            rumble_coeff: 0.995,
            billow_state: 0.0,
            billow_coeff: 0.999,
            tone_mod_state: 0.0,
            tone_mod_coeff: 0.995,
            jet_sub_gain: 0.0,
            jet_low_gain: 0.0,
            jet_mid_gain: 0.0,
            jet_fine_gain: 0.0,
            intake_air_gain: 0.0,
            n1_howl_gain: 0.0,
            n2_howl_gain: 0.0,
            bbsan_gain: 0.0,
            ab_sub_gain: 0.0,
            ab_crackle_gain: 0.0,
            surge_chug_gain: 0.0,
        };
        node.init_mpt_table();
        Ok(node)
    }

    /// Returns static parameter metadata for schema generation and validation.
    pub fn param_meta() -> &'static [ParamMeta] {
        &TURBINE_SPOOL_PARAMS
    }

    pub fn config(&self) -> &TurbineSpoolConfig {
        &self.config
    }

    pub fn params(&self) -> &TurbineSpoolParams {
        &self.params
    }

    /// Returns the current N1 fan tip Mach number at $20^\circ\text{C}$.
    #[inline]
    pub fn fan_tip_mach(&self) -> f64 {
        turbine_fan_tip_mach(self.config.fan_radius_m, self.params.n1_rpm)
    }

    /// Returns the current N1 fan Blade Passage Frequency (`fan_blades * n1_rpm / 60`) in Hz.
    #[inline]
    pub fn n1_bpf_hz(&self) -> f64 {
        (self.config.fan_blades as f64) * self.params.n1_rpm / 60.0
    }

    /// Returns the current N2 core compressor Blade Passage Frequency in Hz.
    #[inline]
    pub fn n2_bpf_hz(&self) -> f64 {
        (N2_COMPRESSOR_BLADES as f64) * self.params.n2_rpm / 60.0
    }

    fn init_mpt_table(&mut self) {
        let count = self.config.fan_blades.min(MAX_MPT_ORDERS);
        self.mpt_orders = count;
        let f_count = count as f64;
        let mut energy_sum = 0.0f64;

        for idx in 0..count {
            let k = (idx + 1) as f64;
            // Characteristic turbofan buzz-saw spectral envelope: peaks in lower-mid shaft orders
            // and rolls off smoothly toward B so there is no artificial brick-wall cutoff shelf.
            let norm_k = k / f_count.max(1.0);
            let env =
                pow(sin(PI * clamp(norm_k, 0.04, 0.96)), 1.35) * exp(-1.15 * norm_k);
            let stagger = 0.60 + 0.55 * fabs(sin(2.73 * k + 0.81 * cos(1.47 * k)));
            let amp = env * stagger;
            self.mpt_amp[idx] = amp;
            // Deterministic staggered phase prevents artificial impulsive peak pile-up.
            self.mpt_phase[idx] = fmod_tau(1.91 * k * k + 0.67 * k + 0.35);
            energy_sum += amp * amp;
        }
        for idx in count..MAX_MPT_ORDERS {
            self.mpt_amp[idx] = 0.0;
            self.mpt_phase[idx] = 0.0;
        }

        // RMS-normalize total MPT bank so buzz-saw loudness is consistent across 8..64 fan blades.
        let norm = if energy_sum > 1.0e-12 {
            1.45 / sqrt(energy_sum)
        } else {
            1.0
        };
        for amp in self.mpt_amp.iter_mut().take(count) {
            *amp *= norm;
        }
    }

    fn update_jet_filters(&mut self, n1_rpm: f64, n2_rpm: f64, exhaust_mach: f64, obs_angle_deg: f64) {
        let sr = self.sample_rate.as_f64();
        let nyq_safe = sr * 0.43;
        let rad = self.config.fan_radius_m;

        // Larger engines have deeper jet mixing spectra (f_peak ~ U_jet / D_nozzle).
        let size_freq_scale = clamp(0.85 / rad, 0.35, 3.5);
        let mach_freq_scale = clamp(0.65 + 0.55 * exhaust_mach, 0.5, 2.4);

        // Seamless 4-band Tam/Lighthill jet shear-layer roar (eliminating sharp noise shelves):
        // 1) Deep sub-bass plume rumble (45..160 Hz)
        let f_sub = clamp(120.0 * sqrt(size_freq_scale), 45.0, 260.0);
        self.jet_sub_lp
            .set_params(SvfMode::LowPass, f_sub, 0.78, 0.0, self.sample_rate);
        let bw_sub = sqrt(clamp(f_sub / sr, 1.0e-5, 0.5));
        self.jet_sub_gain = 1.15 / bw_sub.max(1.0e-3);

        // 2) Low-mid thunderous large-scale turbulent mixing roar (120..700 Hz)
        let aft_u = clamp((obs_angle_deg - 60.0) / 120.0, 0.0, 1.0);
        let f_low_hi = clamp(
            lerp(820.0, 480.0, aft_u) * size_freq_scale * mach_freq_scale,
            160.0,
            nyq_safe * 0.55,
        );
        let f_low_lo = clamp(
            55.0 * sqrt(size_freq_scale),
            24.0,
            (f_low_hi * 0.35).max(24.0),
        );
        self.jet_low_lp
            .set_params(SvfMode::LowPass, f_low_hi, 0.707, 0.0, self.sample_rate);
        self.jet_low_hp
            .set_params(SvfMode::HighPass, f_low_lo, 0.707, 0.0, self.sample_rate);
        let bw_low = sqrt(clamp((f_low_hi - f_low_lo) / sr, 1.0e-4, 0.5));
        self.jet_low_gain = 1.20 / bw_low.max(1.0e-3);

        // 3) Mid-band tearing jet roar (650..1800 Hz) bridging smoothly into fine-scale hiss
        let f_mid = clamp(
            1_050.0 * sqrt(size_freq_scale) * sqrt(mach_freq_scale),
            380.0,
            nyq_safe * 0.65,
        );
        self.jet_mid_bp
            .set_params(SvfMode::BandPass, f_mid, 0.65, 0.0, self.sample_rate);
        let bw_mid = sqrt(clamp(f_mid * 0.65 / sr, 1.0e-4, 10.0));
        self.jet_mid_gain = 0.85 / bw_mid.max(1.0e-3);

        // 4) Fine-scale high-frequency shear-layer air rush (1.8..5.5 kHz, softly tilted)
        let f_fine = clamp(
            2_900.0 * sqrt(size_freq_scale) * sqrt(mach_freq_scale),
            900.0,
            nyq_safe * 0.82,
        );
        let q_fine = 0.55;
        self.jet_fine_bp
            .set_params(SvfMode::BandPass, f_fine, q_fine, 0.0, self.sample_rate);
        let bw_fine = sqrt(clamp(f_fine * q_fine / sr, 1.0e-4, 10.0));
        self.jet_fine_gain = 0.42 / bw_fine.max(1.0e-3);

        // Forward intake nacelle broadband air-suction rush + narrowband turbulent blade-whine
        // skirts tracking N1 & N2 BPF so the turbine howls organically like rushing air, not pure sines.
        let f_in_air = clamp(2_200.0 * sqrt(size_freq_scale), 700.0, nyq_safe * 0.78);
        self.intake_air_bp
            .set_params(SvfMode::BandPass, f_in_air, 0.65, 0.0, self.sample_rate);
        let bw_in_air = sqrt(clamp(f_in_air * 0.65 / sr, 1.0e-4, 10.0));
        self.intake_air_gain = 0.42 / bw_in_air.max(1.0e-3);

        let f_n1_bpf = (self.config.fan_blades as f64) * n1_rpm / 60.0;
        let f_n1_vis = nyquist_fade(f_n1_bpf, sr);
        let f_n1_c = clamp(f_n1_bpf, 80.0, nyq_safe * 0.90);
        let q_n1 = 10.0;
        self.n1_howl_bp
            .set_params(SvfMode::BandPass, f_n1_c, q_n1, 0.0, self.sample_rate);
        let bw_n1 = sqrt(clamp(f_n1_c * q_n1 / sr, 1.0e-5, 100.0));
        self.n1_howl_gain = 0.22 * f_n1_vis / bw_n1.max(1.0e-3);

        let f_n2_bpf = (N2_COMPRESSOR_BLADES as f64) * n2_rpm / 60.0;
        let f_n2_vis = nyquist_fade(f_n2_bpf, sr);
        let f_n2_c = clamp(f_n2_bpf, 120.0, nyq_safe * 0.92);
        let q_n2 = 10.0;
        self.n2_howl_bp
            .set_params(SvfMode::BandPass, f_n2_c, q_n2, 0.0, self.sample_rate);
        let bw_n2 = sqrt(clamp(f_n2_c * q_n2 / sr, 1.0e-5, 100.0));
        self.n2_howl_gain = 0.25 * f_n2_vis / bw_n2.max(1.0e-3);

        // Broadband Shock-Associated Noise (BBSAN) spectral ridge for supersonic exhaust (M > 1.0).
        if exhaust_mach > 1.0 {
            let beta = sqrt(exhaust_mach * exhaust_mach - 1.0);
            let f_bbsan = clamp(
                2_400.0 * sqrt(size_freq_scale) / (0.65 + 0.75 * beta),
                500.0,
                nyq_safe * 0.90,
            );
            let q_bbsan = 2.1;
            self.bbsan_bp
                .set_params(SvfMode::BandPass, f_bbsan, q_bbsan, 0.0, self.sample_rate);
            let bw_bbsan = sqrt(clamp(f_bbsan * q_bbsan / sr, 1.0e-5, 10.0));
            let bbsan_act = smoothstep(1.0, 1.35, exhaust_mach);
            self.bbsan_gain = 0.80 * bbsan_act / bw_bbsan.max(1.0e-3);
        } else {
            self.bbsan_gain = 0.0;
        }

        // Afterburner sub-bass combustion roar + mid-high flame crackle.
        let f_ab_sub = clamp(145.0 * sqrt(size_freq_scale), 55.0, 320.0);
        self.ab_sub_lp
            .set_params(SvfMode::LowPass, f_ab_sub, 0.85, 0.0, self.sample_rate);
        let bw_ab_sub = sqrt(clamp(f_ab_sub / sr, 1.0e-5, 0.5));
        self.ab_sub_gain = 1.65 / bw_ab_sub.max(1.0e-3);

        let f_ab_crack = clamp(1_150.0 * sqrt(size_freq_scale), 400.0, nyq_safe * 0.75);
        self.ab_crackle_bp
            .set_params(SvfMode::BandPass, f_ab_crack, 1.1, 0.0, self.sample_rate);
        let bw_ab_c = sqrt(clamp(f_ab_crack * 1.1 / sr, 1.0e-5, 10.0));
        self.ab_crackle_gain = 0.95 / bw_ab_c.max(1.0e-3);

        // Compressor surge Helmholtz intake chug band.
        let f_chug = clamp(320.0 * sqrt(size_freq_scale), 140.0, 900.0);
        self.surge_chug_bp
            .set_params(SvfMode::BandPass, f_chug, 1.4, 0.0, self.sample_rate);
        let bw_chug = sqrt(clamp(f_chug * 1.4 / sr, 1.0e-5, 10.0));
        self.surge_chug_gain = 1.35 / bw_chug.max(1.0e-3);
    }
}

#[inline]
fn fmod_tau(x: f64) -> f64 {
    x - floor(x / TAU) * TAU
}

impl PeriodicSource for TurbineSpool {
    fn fundamental_period_s(&self) -> Option<f64> {
        let rpm = self.params.n1_rpm;
        if rpm.is_finite() && rpm > 0.0 {
            Some(60.0 / rpm)
        } else {
            None
        }
    }
}

impl DspNode for TurbineSpool {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &TURBINE_SPOOL_DESCRIPTOR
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
        self.init_mpt_table();

        self.n1_sm = OnePoleSmoother::new(self.params.n1_rpm, 6.0, ctx.sample_rate);
        self.n2_sm = OnePoleSmoother::new(self.params.n2_rpm, 6.0, ctx.sample_rate);
        self.mach_sm = OnePoleSmoother::new(self.params.exhaust_mach, 6.0, ctx.sample_rate);
        self.angle_sm = OnePoleSmoother::new(self.params.observer_angle_deg, 6.0, ctx.sample_rate);
        self.ab_sm = OnePoleSmoother::new(self.params.afterburner_mix, 6.0, ctx.sample_rate);
        self.surge_sm = OnePoleSmoother::new(self.params.surge_depth, 6.0, ctx.sample_rate);

        // Multi-timescale turbulent plume billow (~4.5 Hz & ~22 Hz) + intake tonal shear (~18 Hz).
        self.rumble_coeff = exp(-TAU * 22.0 * ctx.sample_rate.inv_f64());
        self.billow_coeff = exp(-TAU * 4.5 * ctx.sample_rate.inv_f64());
        self.tone_mod_coeff = exp(-TAU * 18.0 * ctx.sample_rate.inv_f64());

        self.reset();
        Ok(())
    }

    fn reset(&mut self) {
        self.rng = NodeRng::from_seed(self.rng_seed);
        self.theta_n1 = 0.0;
        self.theta_n2 = 0.0;
        self.surge_phase = 0.0;
        self.rumble_state = 0.0;
        self.billow_state = 0.0;
        self.tone_mod_state = 0.0;
        self.n1_sm.reset(self.params.n1_rpm);
        self.n2_sm.reset(self.params.n2_rpm);
        self.mach_sm.reset(self.params.exhaust_mach);
        self.angle_sm.reset(self.params.observer_angle_deg);
        self.ab_sm.reset(self.params.afterburner_mix);
        self.surge_sm.reset(self.params.surge_depth);
        self.jet_sub_lp.reset();
        self.jet_low_lp.reset();
        self.jet_low_hp.reset();
        self.jet_mid_bp.reset();
        self.jet_fine_bp.reset();
        self.intake_air_bp.reset();
        self.n1_howl_bp.reset();
        self.n2_howl_bp.reset();
        self.bbsan_bp.reset();
        self.ab_sub_lp.reset();
        self.ab_crackle_bp.reset();
        self.surge_chug_bp.reset();
        self.update_jet_filters(
            self.params.n1_rpm,
            self.params.n2_rpm,
            self.params.exhaust_mach,
            self.params.observer_angle_deg,
        );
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
                node: TURBINE_SPOOL_DESCRIPTOR.type_name,
            })?;
        if out.len() < frames {
            return Err(DspError::PortMismatch {
                node: TURBINE_SPOOL_DESCRIPTOR.type_name,
            });
        }
        if frames == 0 {
            return Ok(());
        }

        let sr = self.sample_rate.as_f64();
        let dt = self.sample_rate.inv_f64();
        let fan_blades_f = self.config.fan_blades as f64;
        let n2_blades_f = N2_COMPRESSOR_BLADES as f64;
        let fan_radius = self.config.fan_radius_m;
        let c_sound = speed_of_sound_mps(REF_TEMP_C);
        let size_amp_scale = clamp(pow(fan_radius / 0.85, 0.45), 0.35, 2.2);
        let rumble_c = self.rumble_coeff;
        let one_minus_rumble = 1.0 - rumble_c;
        let billow_c = self.billow_coeff;
        let one_minus_billow = 1.0 - billow_c;
        let tone_c = self.tone_mod_coeff;
        let one_minus_tone = 1.0 - tone_c;

        for (sample_idx, out_sample) in out[..frames].iter_mut().enumerate() {
            let n1_rpm = self.n1_sm.next_sample();
            let n2_rpm = self.n2_sm.next_sample();
            let exhaust_mach = self.mach_sm.next_sample();
            let obs_angle = self.angle_sm.next_sample();
            let ab_mix = self.ab_sm.next_sample();
            let surge_depth = self.surge_sm.next_sample();

            if sample_idx % COEFF_UPDATE_STRIDE == 0 {
                self.update_jet_filters(n1_rpm, n2_rpm, exhaust_mach, obs_angle);
            }

            let f_n1_shaft = n1_rpm / 60.0;
            let f_n2_shaft = n2_rpm / 60.0;
            let f_n1_bpf = fan_blades_f * f_n1_shaft;
            let f_n2_bpf = n2_blades_f * f_n2_shaft;

            // Compressor surge / Helmholtz stall modulation (4.5..8.5 Hz chugging & pitch dip).
            // During each stall cycle, an impulsive backflow cough spike (`chug_pulse`) is followed
            // by aerodynamic stall unloading (`stall_dip`) that chokes tonal intake amplitude/pitch.
            let (surge_tone_amp, surge_pitch_mul, surge_chug_env) = if surge_depth > 1.0e-6 {
                let f_surge = lerp(4.5, 8.5, clamp((n1_rpm - 500.0) / 15_000.0, 0.0, 1.0));
                self.surge_phase += f_surge * dt;
                if self.surge_phase >= 1.0 {
                    self.surge_phase -= floor(self.surge_phase);
                }
                let chug_pulse = pow(0.5 * (1.0 - cos(TAU * self.surge_phase)), 3.0);
                let stall_dip = pow(0.5 * (1.0 + cos(TAU * self.surge_phase - 0.75)), 1.6);
                let tone_mod = 1.0 - 0.72 * surge_depth * stall_dip;
                let pitch_mod = 1.0 - 0.08 * surge_depth * stall_dip;
                (tone_mod, pitch_mod, surge_depth * chug_pulse)
            } else {
                (1.0, 1.0, 0.0)
            };

            let ph_n1 = self.theta_n1;
            let ph_n2 = self.theta_n2;

            // 1. Dual-spool (N1/N2) BPF + subtle stator interaction tones (softened upper harmonics
            //    paired below with aerodynamic turbulent blade-howl skirts).
            let mut n1_tone = 0.0f64;
            let f1 = nyquist_fade(f_n1_bpf, sr);
            if f1 > 0.0 {
                n1_tone += 0.92 * f1 * sin(TAU * fan_blades_f * ph_n1);
            }
            let f2 = nyquist_fade(2.0 * f_n1_bpf, sr);
            if f2 > 0.0 {
                n1_tone += 0.22 * f2 * sin(TAU * 2.0 * fan_blades_f * ph_n1 + 0.55);
            }
            let f3 = nyquist_fade(3.0 * f_n1_bpf, sr);
            if f3 > 0.0 {
                n1_tone += 0.07 * f3 * sin(TAU * 3.0 * fan_blades_f * ph_n1 + 1.15);
            }

            let mut n2_tone = 0.0f64;
            let g1 = nyquist_fade(f_n2_bpf, sr);
            if g1 > 0.0 {
                n2_tone += 0.52 * g1 * sin(TAU * n2_blades_f * ph_n2 + 0.30);
            }
            let g2 = nyquist_fade(2.0 * f_n2_bpf, sr);
            if g2 > 0.0 {
                n2_tone += 0.13 * g2 * sin(TAU * 2.0 * n2_blades_f * ph_n2 + 1.10);
            }
            // Subtle stator / spool interaction sum & difference tones.
            let f_diff = fabs(f_n2_bpf - f_n1_bpf);
            let g_diff = nyquist_fade(f_diff, sr);
            if g_diff > 0.0 {
                n2_tone +=
                    0.06 * g_diff * sin(TAU * (n2_blades_f * ph_n2 - fan_blades_f * ph_n1) + 0.70);
            }
            let f_sum = f_n2_bpf + f_n1_bpf;
            let g_sum = nyquist_fade(f_sum, sr);
            if g_sum > 0.0 {
                n2_tone +=
                    0.04 * g_sum * sin(TAU * (n2_blades_f * ph_n2 + fan_blades_f * ph_n1) + 1.40);
            }

            // 2. Supersonic fan-tip buzz-saw Multiple Pure Tones (MPTs) at 1x N1 shaft orders.
            let m_fan = (TAU * fan_radius * f_n1_shaft) / c_sound;
            let mpt_ramp = smoothstep(0.95, 1.06, m_fan);
            let mpt_tone = if mpt_ramp > 0.0 {
                let mpt_supersonic_boost = if m_fan > 1.06 {
                    1.0 + 0.30 * tanh((m_fan - 1.06) * 2.0)
                } else {
                    1.0
                };
                let mut sum_mpt = 0.0f64;
                let base_ang = TAU * ph_n1;
                for idx in 0..self.mpt_orders {
                    let order = (idx + 1) as f64;
                    let f_k = order * f_n1_shaft;
                    let fade_k = nyquist_fade(f_k, sr);
                    if fade_k > 0.0 {
                        sum_mpt += fade_k
                            * self.mpt_amp[idx]
                            * sin(order * base_ang + self.mpt_phase[idx]);
                    }
                }
                mpt_ramp * mpt_supersonic_boost * 0.90 * sum_mpt
            } else {
                0.0
            };

            // Fan tonal aerodynamic pressure scaling with tip Mach (organic turbulence AM so fan
            // whine breathes through real intake air instead of freezing like a lab sine generator).
            let n_tmod = self.rng.next_bipolar_f64();
            self.tone_mod_state = flush_denormal_f64(
                tone_c * self.tone_mod_state + one_minus_tone * n_tmod * 4.5,
            );
            let tone_shear_am = clamp(1.0 + 0.28 * self.tone_mod_state, 0.58, 1.45);

            let m_fan_eff = clamp(m_fan, 0.05, 1.8);
            let fan_amp =
                4.2 * pow(m_fan_eff / 0.90, 1.35) / sqrt(1.0 + pow(m_fan_eff / 1.35, 3.0));

            // Surge chug noise burst (scales with fan pressure; only active when surge_depth > 0).
            let surge_chug = if surge_chug_env > 1.0e-6 {
                let n_chug = self.rng.next_bipolar_f64();
                let chug_f = self.surge_chug_bp.process_sample(n_chug) * self.surge_chug_gain;
                1.65 * fan_amp * surge_chug_env * chug_f
            } else {
                let _ = self.surge_chug_bp.process_sample(0.0);
                0.0
            };

            // Forward intake nacelle broadband suction air + swirling turbulent N1/N2 howl skirts.
            let n_in_air = self.rng.next_bipolar_f64();
            let intake_air =
                0.42 * fan_amp * self.intake_air_bp.process_sample(n_in_air) * self.intake_air_gain;
            let n_howl = self.rng.next_bipolar_f64();
            let n1_howl = self.n1_howl_bp.process_sample(n_howl) * self.n1_howl_gain;
            let n2_howl = self.n2_howl_bp.process_sample(n_howl) * self.n2_howl_gain;

            let intake_layer = fan_amp
                * surge_tone_amp
                * (tone_shear_am * (n1_tone + 0.68 * n2_tone + mpt_tone) + n1_howl + n2_howl)
                + intake_air
                + surge_chug;

            // 3. Seamless 4-band Tam/Lighthill jet shear-layer roar + BBSAN + afterburner roar.
            let n_rumble = self.rng.next_bipolar_f64();
            self.rumble_state = flush_denormal_f64(
                rumble_c * self.rumble_state + one_minus_rumble * n_rumble * 3.5,
            );
            let n_billow = self.rng.next_bipolar_f64();
            self.billow_state = flush_denormal_f64(
                billow_c * self.billow_state + one_minus_billow * n_billow * 5.0,
            );
            let plume_mod = clamp(
                1.0 + 0.24 * self.rumble_state + 0.28 * self.billow_state,
                0.45,
                1.80,
            );

            // Lighthill velocity-Mach pressure law (M^3 subsonic, bounded smoothly above M > 1.5).
            let m_jet = exhaust_mach;
            let jet_scale = 7.4 * (m_jet * m_jet * m_jet) / sqrt(1.0 + pow(m_jet / 1.45, 5.0));

            let n_sub = self.rng.next_bipolar_f64();
            let jet_sub = self.jet_sub_lp.process_sample(n_sub) * self.jet_sub_gain;

            let n_low = self.rng.next_bipolar_f64();
            let jet_low = self
                .jet_low_hp
                .process_sample(self.jet_low_lp.process_sample(n_low))
                * self.jet_low_gain;

            let n_mid = self.rng.next_bipolar_f64();
            let jet_mid = self.jet_mid_bp.process_sample(n_mid) * self.jet_mid_gain;

            let n_fine = self.rng.next_bipolar_f64();
            let jet_fine = self.jet_fine_bp.process_sample(n_fine) * self.jet_fine_gain;

            let bbsan = if self.bbsan_gain > 0.0 {
                let n_shock = self.rng.next_bipolar_f64();
                self.bbsan_bp.process_sample(n_shock) * self.bbsan_gain
            } else {
                let _ = self.bbsan_bp.process_sample(0.0);
                0.0
            };

            let raw_jet = 0.72 * jet_sub + jet_low + jet_mid + jet_fine + bbsan;
            // Gentle tearing pressure-wave saturation gives real roaring jet texture.
            let shaped_jet = tanh(0.85 * raw_jet) / 0.85;

            let afterburner = if ab_mix > 1.0e-6 {
                let n_ab_sub = self.rng.next_bipolar_f64();
                let ab_sub = self.ab_sub_lp.process_sample(n_ab_sub) * self.ab_sub_gain;
                let n_ab_c = self.rng.next_bipolar_f64();
                let ab_c_raw = self.ab_crackle_bp.process_sample(n_ab_c) * self.ab_crackle_gain;
                // Asymmetric flame-front combustion crackle saturation.
                let ab_crackle = tanh(2.4 * ab_c_raw + 0.35) - tanh(0.35);
                let ab_flow = clamp(0.45 + 0.90 * m_jet, 0.35, 2.2);
                ab_mix * ab_flow * 9.5 * (ab_sub * plume_mod + 0.55 * ab_crackle)
            } else {
                let _ = self.ab_sub_lp.process_sample(0.0);
                let _ = self.ab_crackle_bp.process_sample(0.0);
                0.0
            };

            let aft_layer = jet_scale * plume_mod * shaped_jet + afterburner;

            // 4. Observer polar directivity crossfade (0 deg = intake, 180 deg = aft exhaust).
            let cos_obs = cos(clamp(obs_angle, 0.0, 180.0) * (PI / 180.0));
            let intake_dir = 0.05 + 0.95 * pow(0.5 * (1.0 + cos_obs), 1.55);
            let aft_dir = 0.07 + 1.35 * pow(0.5 * (1.0 - cos_obs), 1.25);

            let total_pa = size_amp_scale * (intake_dir * intake_layer + aft_dir * aft_layer);
            *out_sample = flush_denormal_f64(total_pa) as f32;

            // Advance N1 and N2 shaft phases deterministically in [0.0, 1.0).
            self.theta_n1 += f_n1_shaft * surge_pitch_mul * dt;
            if self.theta_n1 >= 1.0 {
                self.theta_n1 -= floor(self.theta_n1);
            }
            self.theta_n2 += f_n2_shaft * surge_pitch_mul * dt;
            if self.theta_n2 >= 1.0 {
                self.theta_n2 -= floor(self.theta_n2);
            }
        }

        if let Err(sample_offset) = validate_block_finite(&out[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "n1_rpm" => Some(0),
            "n2_rpm" => Some(1),
            "exhaust_mach" => Some(2),
            "observer_angle_deg" => Some(3),
            "afterburner_mix" => Some(4),
            "surge_depth" => Some(5),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        let meta = TURBINE_SPOOL_PARAMS
            .get(id)
            .ok_or(DspError::UnknownParam("unknown TurbineSpool param id"))?;
        let valid = meta.validate(value)?;
        match id {
            0 => {
                self.params.n1_rpm = valid;
                self.n1_sm.set_target(valid);
            }
            1 => {
                self.params.n2_rpm = valid;
                self.n2_sm.set_target(valid);
            }
            2 => {
                self.params.exhaust_mach = valid;
                self.mach_sm.set_target(valid);
            }
            3 => {
                self.params.observer_angle_deg = valid;
                self.angle_sm.set_target(valid);
            }
            4 => {
                self.params.afterburner_mix = valid;
                self.ab_sm.set_target(valid);
            }
            5 => {
                self.params.surge_depth = valid;
                self.surge_sm.set_target(valid);
            }
            _ => return Err(DspError::UnknownParam("unknown TurbineSpool param id")),
        }
        Ok(())
    }

    fn as_periodic(&self) -> Option<&dyn PeriodicSource> {
        Some(self)
    }
}
