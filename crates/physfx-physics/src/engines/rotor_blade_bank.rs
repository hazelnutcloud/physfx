//! Helicopter & multi-blade rotor aeroacoustic synthesizer (`RotorBladeBank`).
//!
//! Implements [`PeriodicSource`] (`fundamental_period_s() == Some(60.0 / rpm)`) so `physfx loop`
//! can snap seamless loops to exact full shaft revolutions without harmonic comb filtering.
//!
//! Synthesizes four physically grounded rotor acoustic components in calibrated Pascals (`PressurePa`):
//! 1. **Ffowcs Williams–Hawkings (FW-H) loading & thickness pulses** at the blade passage frequency
//!    $f_{\text{BPF}} = B \cdot \text{RPM} / 60$ with deterministic per-blade track asymmetry so
//!    full shaft revolutions carry organic blade-to-blade character.
//! 2. **Transonic advancing-tip High-Speed Impulsive (HSI) steepening** as
//!    $M_{\text{tip}} = (2\pi R \cdot \text{RPM}/60 + v_{\text{air}}) / c(20^\circ\text{C})$ rises
//!    toward $0.75\text{–}0.95+$, sharpening the negative thickness peak and expanding band-limited
//!    harmonic content safely below Nyquist.
//! 3. **Descent-coupled Blade-Vortex Interaction (BVI) impulsive slap** activating strongly during
//!    descent (`descent_rate_mps > 0.0`, peaking in the $2\text{–}10\text{ m/s}$ vortex-ring /
//!    approach corridor) scaled by `bvi_intensity`, emitting crisp band-limited mid-high slap
//!    doublets locked to blade passage phase.
//! 4. **Strouhal-scaled trailing-edge vortex broadband noise** via `NodeRng` + dual `ZdfSvf`
//!    bandpass resonators amplitude-modulated at BPF for the signature rotor air wash.

use serde::{Deserialize, Serialize};

use physfx_core::dsp::{SvfMode, ZdfSvf, validate_block_finite};
use physfx_core::math::{
    TAU, clamp, cos, exp, flush_denormal_f64, lerp, pow, round, sin, speed_of_sound_mps, sqrt, tanh,
};
use physfx_core::prelude::{
    AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, NodeRng, OnePoleSmoother,
    PeriodicSource, PortDirection, PortSpec, PortType, PrepareContext, ProcessContext, SampleRate,
    SignalDomain,
};

use crate::ParamMeta;

/// Minimum and maximum configurable rotor blades.
pub const MIN_ROTOR_BLADES: usize = 2;
pub const MAX_ROTOR_BLADES: usize = 12;

/// Control-rate sub-block stride (samples) for smoothly updating trailing-edge SVF filters.
const COEFF_UPDATE_STRIDE: usize = 8;

/// Reference air temperature (20°C) used for advancing-tip Mach calculation.
const REF_TEMP_C: f64 = 20.0;

/// Number of explicit band-limited BPF loading harmonics synthesized alongside FW-H pulses.
const LOADING_HARMONICS: usize = 6;

fn default_blade_count() -> usize {
    4
}

fn default_blade_radius_m() -> f64 {
    5.5
}

/// Init-time structural configuration for [`RotorBladeBank`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RotorBladeBankConfig {
    /// Number of blades on the rotor hub (`2..=12`, default `4`).
    #[serde(default = "default_blade_count")]
    pub blade_count: usize,
    /// Rotor blade tip radius in meters (`0.2..=25.0`, default `5.5`).
    #[serde(default = "default_blade_radius_m")]
    pub blade_radius_m: f64,
}

impl Default for RotorBladeBankConfig {
    fn default() -> Self {
        Self {
            blade_count: 4,
            blade_radius_m: 5.5,
        }
    }
}

impl RotorBladeBankConfig {
    pub fn validate(&self) -> Result<(), DspError> {
        if self.blade_count < MIN_ROTOR_BLADES || self.blade_count > MAX_ROTOR_BLADES {
            return Err(DspError::InvalidConfig("blade_count must be in 2..=12"));
        }
        if !self.blade_radius_m.is_finite()
            || self.blade_radius_m < 0.2
            || self.blade_radius_m > 25.0
        {
            return Err(DspError::InvalidConfig(
                "blade_radius_m must be finite and in 0.2..=25.0",
            ));
        }
        Ok(())
    }
}

/// Runtime modulatable parameters for [`RotorBladeBank`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RotorBladeBankParams {
    /// Rotor shaft rotational speed in revolutions per minute (`10.0..=5000.0`, default `320.0`).
    pub rpm: f64,
    /// Collective blade pitch angle in degrees (`0.0..=25.0`, default `9.0`).
    pub collective_pitch_deg: f64,
    /// Forward airspeed in m/s (`0.0..=150.0`, default `35.0`).
    pub airspeed_mps: f64,
    /// Descent rate in m/s (`-30.0..=30.0`, default `0.0`; positive = descending into wake).
    pub descent_rate_mps: f64,
    /// Blade-Vortex Interaction (BVI) impulsive slap intensity (`0.0..=1.0`, default `0.35`).
    pub bvi_intensity: f64,
}

impl Default for RotorBladeBankParams {
    fn default() -> Self {
        Self {
            rpm: 320.0,
            collective_pitch_deg: 9.0,
            airspeed_mps: 35.0,
            descent_rate_mps: 0.0,
            bvi_intensity: 0.35,
        }
    }
}

impl RotorBladeBankParams {
    pub fn validate(&self) -> Result<(), DspError> {
        ROTOR_BLADE_BANK_PARAMS[0].validate(self.rpm)?;
        ROTOR_BLADE_BANK_PARAMS[1].validate(self.collective_pitch_deg)?;
        ROTOR_BLADE_BANK_PARAMS[2].validate(self.airspeed_mps)?;
        ROTOR_BLADE_BANK_PARAMS[3].validate(self.descent_rate_mps)?;
        ROTOR_BLADE_BANK_PARAMS[4].validate(self.bvi_intensity)?;
        Ok(())
    }
}

/// Physical parameter metadata table for [`RotorBladeBank`].
pub static ROTOR_BLADE_BANK_PARAMS: [ParamMeta; 5] = [
    ParamMeta {
        id: 0,
        name: "rpm",
        default: 320.0,
        min: 10.0,
        max: 5_000.0,
        unit: "rpm",
        description: "Main/tail rotor shaft rotational speed governing BPF = blade_count * rpm / 60 and tip Mach.",
    },
    ParamMeta {
        id: 1,
        name: "collective_pitch_deg",
        default: 9.0,
        min: 0.0,
        max: 25.0,
        unit: "deg",
        description: "Collective blade pitch angle scaling aerodynamic lift loading pulses and trailing-edge wake.",
    },
    ParamMeta {
        id: 2,
        name: "airspeed_mps",
        default: 35.0,
        min: 0.0,
        max: 150.0,
        unit: "m/s",
        description: "Forward flight airspeed raising advancing-tip Mach and asymmetric cyclic blade loading.",
    },
    ParamMeta {
        id: 3,
        name: "descent_rate_mps",
        default: 0.0,
        min: -30.0,
        max: 30.0,
        unit: "m/s",
        description: "Vertical descent rate (positive = descending into tip-vortex wake, triggering BVI slap).",
    },
    ParamMeta {
        id: 4,
        name: "bvi_intensity",
        default: 0.35,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Intensity of descent-coupled Blade-Vortex Interaction (BVI) impulsive slap bursts.",
    },
];

static ROTOR_BLADE_BANK_PORTS: [PortSpec; 1] = [PortSpec {
    name: "out",
    port_type: PortType::AudioMono,
    direction: PortDirection::Output,
    domain: SignalDomain::PressurePa,
}];

/// Static node descriptor for [`RotorBladeBank`].
pub static ROTOR_BLADE_BANK_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "RotorBladeBank",
    category: NodeCategory::EnginesRotors,
    summary: "Ffowcs Williams-Hawkings rotor BPF thickness/loading pulses, transonic advancing-tip HSI steepening, descent-coupled BVI slap, and BPF-modulated Strouhal wake noise in calibrated Pascals.",
    ports: &ROTOR_BLADE_BANK_PORTS,
};

/// Computes the exact rotor Blade Passage Frequency $f_{\text{BPF}} = B \cdot \text{RPM} / 60$ in Hz.
#[inline]
pub fn rotor_bpf_hz(blade_count: usize, rpm: f64) -> f64 {
    if blade_count == 0 || !rpm.is_finite() || rpm <= 0.0 {
        return 0.0;
    }
    (blade_count as f64) * rpm / 60.0
}

/// Computes the advancing blade tip Mach number at standard $20^\circ\text{C}$ dry air:
/// $M_{\text{tip}} = (2\pi R \cdot \text{RPM} / 60 + v_{\text{air}}) / c(20^\circ\text{C})$.
#[inline]
pub fn rotor_advancing_tip_mach(blade_radius_m: f64, rpm: f64, airspeed_mps: f64) -> f64 {
    if !blade_radius_m.is_finite()
        || !rpm.is_finite()
        || !airspeed_mps.is_finite()
        || blade_radius_m <= 0.0
        || rpm < 0.0
    {
        return 0.0;
    }
    let v_tip_rot = TAU * blade_radius_m * (rpm / 60.0);
    let v_adv = (v_tip_rot + airspeed_mps.max(0.0)).max(0.0);
    v_adv / speed_of_sound_mps(REF_TEMP_C)
}

/// Smooth anti-aliasing gain rolloff between `0.42 * sr` and `0.47 * sr`.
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

/// Deterministic per-blade aerodynamic track asymmetry table (zero-alloc fixed array).
#[derive(Clone, Copy, Debug)]
struct BladeTrack {
    phase_offset: f64,
    amp_scale: f64,
    bvi_scale: f64,
    bvi_freq_ratio: f64,
}

impl BladeTrack {
    const fn zero() -> Self {
        Self {
            phase_offset: 0.0,
            amp_scale: 1.0,
            bvi_scale: 1.0,
            bvi_freq_ratio: 1.0,
        }
    }
}

/// Helicopter / multi-blade rotor acoustic synthesizer (`AudioMono`, calibrated `PressurePa`).
#[derive(Clone, Debug)]
pub struct RotorBladeBank {
    config: RotorBladeBankConfig,
    params: RotorBladeBankParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    rng_seed: [u8; 32],
    rng: NodeRng,
    // Shaft revolution phase accumulator in [0.0, 1.0)
    shaft_phase: f64,
    // Deterministic per-blade track geometry
    blades: [BladeTrack; MAX_ROTOR_BLADES],
    // Parameter smoothers
    rpm_sm: OnePoleSmoother,
    pitch_sm: OnePoleSmoother,
    airspeed_sm: OnePoleSmoother,
    descent_sm: OnePoleSmoother,
    bvi_sm: OnePoleSmoother,
    // Strouhal trailing-edge vortex & rotor downwash broadband shaping filters + gust turbulence
    wash_lo_bp: ZdfSvf,
    wash_hi_bp: ZdfSvf,
    wash_lo_gain: f64,
    wash_hi_gain: f64,
    gust_state: f64,
    gust_coeff: f64,
}

impl RotorBladeBank {
    /// Creates a new [`RotorBladeBank`] after validating `config` and `params`.
    pub fn new(
        config: RotorBladeBankConfig,
        params: RotorBladeBankParams,
    ) -> Result<Self, DspError> {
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
            shaft_phase: 0.0,
            blades: [BladeTrack::zero(); MAX_ROTOR_BLADES],
            rpm_sm: OnePoleSmoother::new(params.rpm, 6.0, sr),
            pitch_sm: OnePoleSmoother::new(params.collective_pitch_deg, 6.0, sr),
            airspeed_sm: OnePoleSmoother::new(params.airspeed_mps, 6.0, sr),
            descent_sm: OnePoleSmoother::new(params.descent_rate_mps, 6.0, sr),
            bvi_sm: OnePoleSmoother::new(params.bvi_intensity, 6.0, sr),
            wash_lo_bp: ZdfSvf::new(),
            wash_hi_bp: ZdfSvf::new(),
            wash_lo_gain: 0.0,
            wash_hi_gain: 0.0,
            gust_state: 0.0,
            gust_coeff: 0.999,
        };
        node.init_blade_tracks();
        Ok(node)
    }

    /// Returns static parameter metadata for schema generation and validation.
    pub fn param_meta() -> &'static [ParamMeta] {
        &ROTOR_BLADE_BANK_PARAMS
    }

    pub fn config(&self) -> &RotorBladeBankConfig {
        &self.config
    }

    pub fn params(&self) -> &RotorBladeBankParams {
        &self.params
    }

    /// Returns the current Blade Passage Frequency $f_{\text{BPF}} = B \cdot \text{RPM} / 60$ in Hz.
    #[inline]
    pub fn bpf_hz(&self) -> f64 {
        rotor_bpf_hz(self.config.blade_count, self.params.rpm)
    }

    /// Returns the current advancing blade tip Mach number at $20^\circ\text{C}$.
    #[inline]
    pub fn advancing_tip_mach(&self) -> f64 {
        rotor_advancing_tip_mach(
            self.config.blade_radius_m,
            self.params.rpm,
            self.params.airspeed_mps,
        )
    }

    fn init_blade_tracks(&mut self) {
        let b_count = self.config.blade_count;
        let inv_b = 1.0 / (b_count as f64);
        for (i, slot) in self.blades.iter_mut().enumerate().take(b_count) {
            let fi = (i as f64) + 1.0;
            // Subtle deterministic track tolerances so every revolution is organic & strictly periodic.
            let phase_jit = 0.0055 * sin(2.17 * fi + 0.4) * inv_b;
            let amp_jit = 1.0 + 0.065 * cos(1.63 * fi + 0.9);
            let bvi_jit = 1.0 + 0.18 * sin(2.89 * fi + 1.2);
            let bvi_freq_jit = 1.0 + 0.07 * cos(3.41 * fi + 0.3);
            *slot = BladeTrack {
                phase_offset: (i as f64) * inv_b + phase_jit,
                amp_scale: amp_jit,
                bvi_scale: bvi_jit,
                bvi_freq_ratio: bvi_freq_jit,
            };
        }
    }

    fn update_wake_filters(&mut self, rpm: f64, airspeed: f64, pitch_deg: f64) {
        let sr = self.sample_rate.as_f64();
        let nyq_safe = sr * 0.42;
        let v_tip = TAU * self.config.blade_radius_m * (rpm / 60.0) + 0.5 * airspeed;

        // Characteristic blade trailing-edge thickness & chord scales with rotor radius.
        let te_thick_m = clamp(0.015 * self.config.blade_radius_m, 0.005, 0.28);
        let chord_m = clamp(0.085 * self.config.blade_radius_m, 0.025, 1.4);

        // Strouhal trailing-edge vortex shedding (St ~ 0.20) + higher boundary-layer swish band.
        let f_lo_raw = 0.20 * v_tip / chord_m;
        let f_hi_raw = 0.20 * v_tip / te_thick_m;

        let f_lo = clamp(f_lo_raw, 45.0, nyq_safe * 0.55);
        let f_hi = clamp(f_hi_raw, (f_lo * 1.8).min(nyq_safe), nyq_safe);

        let q_lo = 0.95;
        let q_hi = 1.15;
        self.wash_lo_bp
            .set_params(SvfMode::BandPass, f_lo, q_lo, 0.0, self.sample_rate);
        self.wash_hi_bp
            .set_params(SvfMode::BandPass, f_hi, q_hi, 0.0, self.sample_rate);

        // Constant-RMS SVF bandpass noise normalization (white noise RMS through ZdfSvf::BandPass ~ sqrt(fc * Q / sr)).
        let bw_lo = sqrt(clamp(f_lo * q_lo / sr, 1.0e-5, 10.0));
        let bw_hi = sqrt(clamp(f_hi * q_hi / sr, 1.0e-5, 10.0));

        // Higher collective pitch thickens the turbulent boundary layer and wake air wash.
        let pitch_wake = 0.40 + 0.78 * clamp(pitch_deg / 15.0, 0.0, 1.8);
        self.wash_lo_gain = 0.36 * pitch_wake / bw_lo.max(1.0e-3);
        self.wash_hi_gain = 0.19 * pitch_wake / bw_hi.max(1.0e-3);
    }
}

impl PeriodicSource for RotorBladeBank {
    fn fundamental_period_s(&self) -> Option<f64> {
        let rpm = self.params.rpm;
        if rpm.is_finite() && rpm > 0.0 {
            Some(60.0 / rpm)
        } else {
            None
        }
    }
}

impl DspNode for RotorBladeBank {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &ROTOR_BLADE_BANK_DESCRIPTOR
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
        self.init_blade_tracks();

        self.rpm_sm = OnePoleSmoother::new(self.params.rpm, 6.0, ctx.sample_rate);
        self.pitch_sm =
            OnePoleSmoother::new(self.params.collective_pitch_deg, 6.0, ctx.sample_rate);
        self.airspeed_sm = OnePoleSmoother::new(self.params.airspeed_mps, 6.0, ctx.sample_rate);
        self.descent_sm = OnePoleSmoother::new(self.params.descent_rate_mps, 6.0, ctx.sample_rate);
        self.bvi_sm = OnePoleSmoother::new(self.params.bvi_intensity, 6.0, ctx.sample_rate);
        self.gust_coeff = exp(-TAU * 1.8 * ctx.sample_rate.inv_f64());

        self.reset();
        Ok(())
    }

    fn reset(&mut self) {
        self.rng = NodeRng::from_seed(self.rng_seed);
        self.shaft_phase = 0.0;
        self.gust_state = 0.0;
        self.rpm_sm.reset(self.params.rpm);
        self.pitch_sm.reset(self.params.collective_pitch_deg);
        self.airspeed_sm.reset(self.params.airspeed_mps);
        self.descent_sm.reset(self.params.descent_rate_mps);
        self.bvi_sm.reset(self.params.bvi_intensity);
        self.wash_lo_bp.reset();
        self.wash_hi_bp.reset();
        self.update_wake_filters(
            self.params.rpm,
            self.params.airspeed_mps,
            self.params.collective_pitch_deg,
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
                node: ROTOR_BLADE_BANK_DESCRIPTOR.type_name,
            })?;
        if out.len() < frames {
            return Err(DspError::PortMismatch {
                node: ROTOR_BLADE_BANK_DESCRIPTOR.type_name,
            });
        }
        if frames == 0 {
            return Ok(());
        }

        let sr = self.sample_rate.as_f64();
        let dt = self.sample_rate.inv_f64();
        let b_count = self.config.blade_count;
        let b_f64 = b_count as f64;
        let radius_m = self.config.blade_radius_m;
        let c_sound = speed_of_sound_mps(REF_TEMP_C);
        let chord_m = clamp(0.085 * radius_m, 0.025, 1.4);
        // Scale rotor acoustic radiation power smoothly with disk size (normalized around R = 5.5 m).
        let radius_scale = clamp(pow(radius_m / 5.5, 0.45), 0.25, 2.2);

        // Fixed harmonic weights & odd-aligned phases for FW-H loading dipole fundamental + low harmonics
        // (odd-symmetric around blade passage so monopole negative thickness/HSI peaks reinforce cleanly).
        const H_AMPS: [f64; LOADING_HARMONICS] = [1.0, 0.52, 0.27, 0.14, 0.075, 0.04];
        const H_PHASES: [f64; LOADING_HARMONICS] = [0.0, -0.15, -0.28, -0.38, -0.45, -0.50];

        for (sample_idx, out_sample) in out[..frames].iter_mut().enumerate() {
            let rpm = self.rpm_sm.next_sample();
            let pitch_deg = self.pitch_sm.next_sample();
            let airspeed = self.airspeed_sm.next_sample();
            let descent = self.descent_sm.next_sample();
            let bvi_int = self.bvi_sm.next_sample();

            if sample_idx % COEFF_UPDATE_STRIDE == 0 {
                self.update_wake_filters(rpm, airspeed, pitch_deg);
            }

            let f_shaft = rpm / 60.0;
            let f_bpf = b_f64 * f_shaft;
            let t_bpf = 1.0 / f_bpf.max(1.0e-3);

            // Advancing-tip Mach and smooth transonic HSI activation (0.70..0.96+ steepening).
            let v_tip_rot = TAU * radius_m * f_shaft;
            let m_tip = (v_tip_rot + airspeed) / c_sound;
            let hsi_u = smoothstep(0.68, 0.96, m_tip);
            let hsi_excess = if m_tip > 0.96 {
                0.35 * tanh((m_tip - 0.96) * 2.5)
            } else {
                0.0
            };
            let hsi_level = hsi_u + hsi_excess;

            // Acoustic dipole/monopole pressure scaling with tip Mach (bounded cleanly at extreme RPM/R).
            let m_eff = clamp(m_tip, 0.02, 1.6);
            let speed_scale =
                8.0 * radius_scale * pow(m_eff / 0.64, 2.15) / sqrt(1.0 + pow(m_eff / 1.15, 4.0));

            // Collective pitch thrust loading factor (nonzero baseline for blade thickness/drag even at 0 deg).
            let pitch_norm = clamp(pitch_deg / 12.0, 0.0, 2.2);
            let loading_gain = 0.25 + 0.95 * pitch_norm + 0.20 * clamp(airspeed / 60.0, 0.0, 1.5);

            // 1. Band-limited FW-H loading harmonics locked to shaft phase (strong BPF peak!).
            let theta = self.shaft_phase;
            let bpf_phase = b_f64 * theta;
            let shaft_asym = 1.0 + 0.09 * sin(TAU * theta + 0.35);
            let mut loading_sum = 0.0f64;
            for h_idx in 0..LOADING_HARMONICS {
                let h = (h_idx + 1) as f64;
                let fh = h * f_bpf;
                let fade = nyquist_fade(fh, sr);
                if fade > 0.0 {
                    // HSI slightly boosts upper loading harmonics as well.
                    let hsi_boost = 1.0 + hsi_level * 0.25 * (h - 1.0);
                    loading_sum += fade
                        * H_AMPS[h_idx]
                        * hsi_boost
                        * sin(TAU * h * bpf_phase + H_PHASES[h_idx]);
                }
            }
            let loading_pa = loading_gain * shaft_asym * loading_sum;

            // 2. FW-H Thickness + Transonic HSI negative shock pulse & 3. Descent-coupled BVI slap.
            // Pulse width narrows sharply as m_tip approaches transonic HSI, always bounded safely
            // above 2.6 / sr (Nyquist-safe Gaussian band-limit) and below 0.14 * t_bpf (wrap-safe).
            let min_sigma_s = 2.6 * dt;
            let max_sigma_s = (0.14 * t_bpf).max(min_sigma_s);
            let sigma_subsonic = clamp(0.082 * t_bpf, min_sigma_s, max_sigma_s);
            let sigma_hsi = clamp(0.014 * t_bpf, min_sigma_s, max_sigma_s);
            let sigma_thick = lerp(sigma_subsonic, sigma_hsi, clamp(hsi_u, 0.0, 1.0));
            let inv_sigma_thick = 1.0 / sigma_thick;
            let thick_amp = 0.45 + 3.40 * pow(hsi_level, 1.40);
            let shock_skew_amp = 0.16 * loading_gain + 0.45 * hsi_level;

            // Descent-coupled BVI activation: zero in climb/level (<= 0 m/s), peaking in 2..10 m/s.
            let bvi_act = if descent > 0.0 && bvi_int > 0.0 {
                let d = clamp(descent, 0.0, 30.0);
                let rise = d / (d + 2.0);
                let vrs_bell = 0.65 + 0.55 * exp(-0.5 * ((d - 6.0) / 4.5) * ((d - 6.0) / 4.5));
                bvi_int * clamp(rise * vrs_bell, 0.0, 1.25)
            } else {
                0.0
            };

            // Characteristic BVI vortex-core slap center frequency (mid-high impulsive slap).
            let f_bvi_base = clamp(
                1.65 * (v_tip_rot + 0.5 * airspeed).max(30.0) / chord_m,
                320.0,
                sr * 0.28,
            );
            let sigma_bvi = clamp(1.35 / f_bvi_base, 3.0 * dt, (0.09 * t_bpf).max(3.0 * dt));
            let inv_sigma_bvi = 1.0 / sigma_bvi;
            let bvi_doublet_lag_s = clamp(0.065 * t_bpf, 1.8 * sigma_bvi, 0.18 * t_bpf);

            let mut thickness_hsi_sum = 0.0f64;
            let mut bvi_sum = 0.0f64;

            for blade in self.blades.iter().take(b_count) {
                let raw_d = theta - blade.phase_offset;
                let wrapped_d = raw_d - round(raw_d);
                let dt_blade = wrapped_d / f_shaft;

                // FW-H inverted Ricker thickness wavelet (sharp negative peak at dt = 0, zero DC)
                // + asymmetric dipole shock derivative.
                let u = dt_blade * inv_sigma_thick;
                if u * u < 28.0 {
                    let e = exp(-0.5 * u * u);
                    let ricker_neg = (u * u - 1.0) * e;
                    let dipole_skew = -u * e;
                    thickness_hsi_sum +=
                        blade.amp_scale * (thick_amp * ricker_neg + shock_skew_amp * dipole_skew);
                }

                // Descent BVI impulsive mid-high slap doublet (leading vortex hit + secondary wake hit).
                if bvi_act > 1.0e-6 {
                    let f_b = f_bvi_base * blade.bvi_freq_ratio;
                    let fade1 = nyquist_fade(f_b, sr);
                    let fade2 = nyquist_fade(1.85 * f_b, sr);

                    let dt1 = dt_blade + bvi_doublet_lag_s;
                    let ub1 = dt1 * inv_sigma_bvi;
                    if ub1 * ub1 < 25.0 {
                        let env1 = exp(-0.5 * ub1 * ub1);
                        let burst1 = fade1 * sin(TAU * f_b * dt1)
                            + 0.45 * fade2 * sin(TAU * 1.85 * f_b * dt1 + 0.55);
                        bvi_sum += blade.bvi_scale * env1 * burst1;
                    }

                    let dt2 = dt_blade + 0.25 * bvi_doublet_lag_s;
                    let ub2 = dt2 * inv_sigma_bvi;
                    if ub2 * ub2 < 25.0 {
                        let env2 = exp(-0.5 * ub2 * ub2);
                        let burst2 = fade1 * sin(TAU * (1.12 * f_b) * dt2 + 0.4)
                            + 0.40 * fade2 * sin(TAU * 2.05 * f_b * dt2 + 1.1);
                        bvi_sum += 0.65 * blade.bvi_scale * env2 * burst2;
                    }
                }
            }

            // Normalize multi-blade pulse contributions slightly so 2..12 blades stay well-calibrated.
            // Subtle slow atmospheric wind-gust turbulence adds organic cycle-to-cycle life.
            let n_gust = self.rng.next_bipolar_f64();
            self.gust_state = flush_denormal_f64(
                self.gust_coeff * self.gust_state + (1.0 - self.gust_coeff) * n_gust * 4.5,
            );
            let gust_mod = clamp(1.0 + 0.14 * self.gust_state, 0.78, 1.24);

            let blade_norm = 1.0 / sqrt(b_f64 * 0.25);
            let pulse_pa =
                blade_norm * (1.18 * thickness_hsi_sum + 2.35 * bvi_act * gust_mod * bvi_sum);

            // 4. Strouhal trailing-edge vortex broadband noise deeply chopped at BPF ("THUP-wshh").
            let n_lo = self.rng.next_bipolar_f64();
            let n_hi = self.rng.next_bipolar_f64();
            let wash_lo = self.wash_lo_bp.process_sample(n_lo) * self.wash_lo_gain;
            let wash_hi = self.wash_hi_bp.process_sample(n_hi) * self.wash_hi_gain;

            let chop = pow(0.5 * (1.0 + cos(TAU * bpf_phase - 0.55)), 1.55);
            let am_floor = clamp(0.28 - 0.08 * pitch_norm, 0.14, 0.32);
            let bpf_am = am_floor + (1.55 - am_floor) * chop;
            let descent_turb_boost = 1.0 + 0.45 * bvi_act;
            let wake_pa = bpf_am * shaft_asym * gust_mod * descent_turb_boost * (wash_lo + wash_hi);

            let total_pa = speed_scale * (1.12 * loading_pa + pulse_pa + wake_pa);
            *out_sample = flush_denormal_f64(total_pa) as f32;

            // Advance shaft phase deterministically in [0.0, 1.0).
            self.shaft_phase += f_shaft * dt;
            if self.shaft_phase >= 1.0 {
                self.shaft_phase -= physfx_core::math::floor(self.shaft_phase);
            }
        }

        if let Err(sample_offset) = validate_block_finite(&out[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "rpm" => Some(0),
            "collective_pitch_deg" => Some(1),
            "airspeed_mps" => Some(2),
            "descent_rate_mps" => Some(3),
            "bvi_intensity" => Some(4),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        let meta = ROTOR_BLADE_BANK_PARAMS
            .get(id)
            .ok_or(DspError::UnknownParam("unknown RotorBladeBank param id"))?;
        let valid = meta.validate(value)?;
        match id {
            0 => {
                self.params.rpm = valid;
                self.rpm_sm.set_target(valid);
            }
            1 => {
                self.params.collective_pitch_deg = valid;
                self.pitch_sm.set_target(valid);
            }
            2 => {
                self.params.airspeed_mps = valid;
                self.airspeed_sm.set_target(valid);
            }
            3 => {
                self.params.descent_rate_mps = valid;
                self.descent_sm.set_target(valid);
            }
            4 => {
                self.params.bvi_intensity = valid;
                self.bvi_sm.set_target(valid);
            }
            _ => return Err(DspError::UnknownParam("unknown RotorBladeBank param id")),
        }
        Ok(())
    }

    fn as_periodic(&self) -> Option<&dyn PeriodicSource> {
        Some(self)
    }
}
