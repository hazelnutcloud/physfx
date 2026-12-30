//! Strouhal vortex-shedding and dipole aeroacoustic flow synthesizer (`AeolianWhoosh`).
//!
//! Models wind gusts, sword/melee swings, cables, and projectile flybys via:
//! - Exact Strouhal vortex-shedding tone $f_s = \text{St} \cdot v / d$ driving cascaded resonant
//!   `ZdfSvf` bandpass resonators with subtle turbulence-modulated pitch drift.
//! - Optional Helmholtz cavity whistle (`CavityMode::Helmholtz`) resonant at `cavity_freq_hz`.
//! - Curle dipole velocity-scaled broadband flow turbulence ($p \propto v^3$, acoustic intensity
//!   $\propto v^6$, smoothly bounded at extreme speeds) in calibrated Pascals.

use serde::{Deserialize, Serialize};

use physfx_core::dsp::{SvfMode, ZdfSvf, validate_block_finite};
use physfx_core::math::{TAU, clamp, exp, flush_denormal_f64, lerp, sqrt};
use physfx_core::prelude::{
    AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, NodeRng, OnePoleSmoother,
    PortDirection, PortSpec, PortType, PrepareContext, ProcessContext, SampleRate, SignalDomain,
};

use crate::ParamMeta;

/// Reference airspeed ($15\text{ m/s}$) at which the Curle dipole velocity scaling equals `~1.0`.
const REF_AIRSPEED_MPS: f64 = 15.0;

/// Control-rate sub-block interval (samples) for updating `ZdfSvf` filter coefficients smoothly.
const COEFF_UPDATE_STRIDE: usize = 8;

/// Optional cavity resonator mode for [`AeolianWhoosh`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CavityMode {
    /// Pure cylinder/blade vortex shedding + broadband dipole turbulence.
    #[default]
    None,
    /// Adds a high-Q Helmholtz cavity whistle resonator at `cavity_freq_hz`.
    Helmholtz,
}

fn default_strouhal_number() -> f64 {
    0.20
}

/// Init-time structural configuration for [`AeolianWhoosh`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AeolianWhooshConfig {
    /// Cavity resonance mode (`None` or `Helmholtz`, default `None`).
    pub cavity_mode: CavityMode,
    /// Dimensionless Strouhal vortex-shedding number (`0.05..=0.50`, default `0.20`).
    #[serde(default = "default_strouhal_number")]
    pub strouhal_number: f64,
}

impl Default for AeolianWhooshConfig {
    fn default() -> Self {
        Self {
            cavity_mode: CavityMode::None,
            strouhal_number: 0.20,
        }
    }
}

impl AeolianWhooshConfig {
    pub fn validate(&self) -> Result<(), DspError> {
        if !self.strouhal_number.is_finite()
            || self.strouhal_number < 0.05
            || self.strouhal_number > 0.50
        {
            return Err(DspError::InvalidConfig(
                "strouhal_number must be finite and in 0.05..=0.50",
            ));
        }
        Ok(())
    }
}

/// Runtime modulatable parameters for [`AeolianWhoosh`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AeolianWhooshParams {
    /// Relative airspeed $v$ in m/s (`0.0..=300.0`, default `15.0`).
    pub airspeed_mps: f64,
    /// Characteristic bluff-body diameter/thickness $d$ in meters (`0.001..=5.0`, default `0.04`).
    pub object_diameter_m: f64,
    /// Flow turbulence intensity (`0.0..=1.0`, default `0.35`).
    pub turbulence: f64,
    /// Helmholtz cavity resonance frequency in Hz (`20.0..=15000.0`, default `650.0`).
    pub cavity_freq_hz: f64,
    /// Calibrated acoustic pressure scale at reference airspeed (`0.0..=10000.0`, default `2.0`).
    pub pressure_scale_pa: f64,
}

impl Default for AeolianWhooshParams {
    fn default() -> Self {
        Self {
            airspeed_mps: 15.0,
            object_diameter_m: 0.04,
            turbulence: 0.35,
            cavity_freq_hz: 650.0,
            pressure_scale_pa: 2.0,
        }
    }
}

impl AeolianWhooshParams {
    pub fn validate(&self) -> Result<(), DspError> {
        AEOLIAN_WHOOSH_PARAMS[0].validate(self.airspeed_mps)?;
        AEOLIAN_WHOOSH_PARAMS[1].validate(self.object_diameter_m)?;
        AEOLIAN_WHOOSH_PARAMS[2].validate(self.turbulence)?;
        AEOLIAN_WHOOSH_PARAMS[3].validate(self.cavity_freq_hz)?;
        AEOLIAN_WHOOSH_PARAMS[4].validate(self.pressure_scale_pa)?;
        Ok(())
    }
}

/// Physical parameter metadata table for [`AeolianWhoosh`].
pub static AEOLIAN_WHOOSH_PARAMS: [ParamMeta; 5] = [
    ParamMeta {
        id: 0,
        name: "airspeed_mps",
        default: 15.0,
        min: 0.0,
        max: 300.0,
        unit: "m/s",
        description: "Relative airflow speed v governing Strouhal frequency f_s = St * v / d and dipole pressure scaling.",
    },
    ParamMeta {
        id: 1,
        name: "object_diameter_m",
        default: 0.04,
        min: 0.001,
        max: 5.0,
        unit: "m",
        description: "Characteristic object diameter/width d (halving d doubles vortex-shedding frequency).",
    },
    ParamMeta {
        id: 2,
        name: "turbulence",
        default: 0.35,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Broadband flow turbulence intensity and eddy shedding jitter.",
    },
    ParamMeta {
        id: 3,
        name: "cavity_freq_hz",
        default: 650.0,
        min: 20.0,
        max: 15_000.0,
        unit: "Hz",
        description: "Helmholtz cavity resonance frequency when cavity_mode is Helmholtz.",
    },
    ParamMeta {
        id: 4,
        name: "pressure_scale_pa",
        default: 2.0,
        min: 0.0,
        max: 10_000.0,
        unit: "Pa",
        description: "Calibrated acoustic pressure scale in Pascals at reference airspeed (15 m/s).",
    },
];

static AEOLIAN_WHOOSH_PORTS: [PortSpec; 1] = [PortSpec {
    name: "out",
    port_type: PortType::AudioMono,
    direction: PortDirection::Output,
    domain: SignalDomain::PressurePa,
}];

/// Static node descriptor for [`AeolianWhoosh`].
pub static AEOLIAN_WHOOSH_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "AeolianWhoosh",
    category: NodeCategory::FluidsWindElectrical,
    summary: "Strouhal vortex-shedding aeroacoustic tone, optional Helmholtz cavity whistle, and dipole velocity-scaled flow turbulence in calibrated Pascals.",
    ports: &AEOLIAN_WHOOSH_PORTS,
};

/// Computes the exact Strouhal vortex-shedding frequency $f_s = \text{St} \cdot v / d$ in Hz.
#[inline]
pub fn strouhal_frequency_hz(
    strouhal_number: f64,
    airspeed_mps: f64,
    object_diameter_m: f64,
) -> f64 {
    if !strouhal_number.is_finite()
        || !airspeed_mps.is_finite()
        || !object_diameter_m.is_finite()
        || object_diameter_m <= 0.0
        || airspeed_mps <= 0.0
    {
        return 0.0;
    }
    strouhal_number * airspeed_mps / object_diameter_m
}

/// Strouhal vortex-shedding & aeroacoustic flow generator (`AudioMono`, calibrated `PressurePa`).
#[derive(Clone, Debug)]
pub struct AeolianWhoosh {
    config: AeolianWhooshConfig,
    params: AeolianWhooshParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    rng_seed: [u8; 32],
    rng: NodeRng,
    // Parameter smoothers
    airspeed_sm: OnePoleSmoother,
    diameter_sm: OnePoleSmoother,
    turbulence_sm: OnePoleSmoother,
    cavity_freq_sm: OnePoleSmoother,
    pressure_sm: OnePoleSmoother,
    // Primary Strouhal vortex-shedding cascaded bandpass + 2nd harmonic
    vortex_bp1: ZdfSvf,
    vortex_bp2: ZdfSvf,
    vortex_h2_bp: ZdfSvf,
    // Optional Helmholtz cavity whistle resonator
    cavity_bp: ZdfSvf,
    // Dipole broadband turbulence shaping filters (body swoosh + trailing-edge air-cut shear)
    turb_lp: ZdfSvf,
    turb_hp: ZdfSvf,
    edge_bp: ZdfSvf,
    air_cut_bp: ZdfSvf,
    // Multi-timescale turbulent eddy modulation states (pitch drift, gust swell & fast shear flutter)
    eddy_pitch_state: f64,
    eddy_gust_state: f64,
    eddy_flutter_state: f64,
    eddy_coeff: f64,
    flutter_coeff: f64,
    // Cached per-sub-block gains
    vortex_gain: f64,
    h2_gain: f64,
    cavity_gain: f64,
    turb_gain: f64,
    edge_gain: f64,
    air_cut_gain: f64,
}

impl AeolianWhoosh {
    /// Creates a new [`AeolianWhoosh`] after validating `config` and `params`.
    pub fn new(config: AeolianWhooshConfig, params: AeolianWhooshParams) -> Result<Self, DspError> {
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
            airspeed_sm: OnePoleSmoother::new(params.airspeed_mps, 5.0, sr),
            diameter_sm: OnePoleSmoother::new(params.object_diameter_m, 5.0, sr),
            turbulence_sm: OnePoleSmoother::new(params.turbulence, 5.0, sr),
            cavity_freq_sm: OnePoleSmoother::new(params.cavity_freq_hz, 5.0, sr),
            pressure_sm: OnePoleSmoother::new(params.pressure_scale_pa, 5.0, sr),
            vortex_bp1: ZdfSvf::new(),
            vortex_bp2: ZdfSvf::new(),
            vortex_h2_bp: ZdfSvf::new(),
            cavity_bp: ZdfSvf::new(),
            turb_lp: ZdfSvf::new(),
            turb_hp: ZdfSvf::new(),
            edge_bp: ZdfSvf::new(),
            air_cut_bp: ZdfSvf::new(),
            eddy_pitch_state: 0.0,
            eddy_gust_state: 0.0,
            eddy_flutter_state: 0.0,
            eddy_coeff: 0.999,
            flutter_coeff: 0.995,
            vortex_gain: 0.0,
            h2_gain: 0.0,
            cavity_gain: 0.0,
            turb_gain: 0.0,
            edge_gain: 0.0,
            air_cut_gain: 0.0,
        })
    }

    /// Returns static parameter metadata for schema generation and validation.
    pub fn param_meta() -> &'static [ParamMeta] {
        &AEOLIAN_WHOOSH_PARAMS
    }

    pub fn config(&self) -> &AeolianWhooshConfig {
        &self.config
    }

    pub fn params(&self) -> &AeolianWhooshParams {
        &self.params
    }

    /// Returns the nominal Strouhal vortex-shedding frequency for current config & params.
    pub fn nominal_strouhal_hz(&self) -> f64 {
        strouhal_frequency_hz(
            self.config.strouhal_number,
            self.params.airspeed_mps,
            self.params.object_diameter_m,
        )
    }

    fn update_filters(&mut self, airspeed: f64, diameter: f64, turbulence: f64, cavity_freq: f64) {
        let sr = self.sample_rate.as_f64();
        let nyq_safe = sr * 0.45;
        let f_st = strouhal_frequency_hz(self.config.strouhal_number, airspeed, diameter);

        // Mild symmetric turbulence pitch modulation around exact mean f_st.
        let pitch_mod = 1.0 + 0.025 * turbulence * clamp(self.eddy_pitch_state, -1.5, 1.5);
        let f_vortex = f_st * pitch_mod;

        // Smooth fade-out if vortex frequency approaches/exceeds Nyquist (prevents aliasing pileup).
        let vortex_vis = if f_vortex <= 5.0 || f_vortex >= nyq_safe {
            0.0
        } else if f_vortex > sr * 0.38 {
            clamp((nyq_safe - f_vortex) / (sr * 0.07), 0.0, 1.0)
        } else {
            1.0
        };

        let f_v_clamped = clamp(f_vortex, 15.0, nyq_safe);
        // Breathier, organic vortex-shedding Q: clear Strouhal pitch peak without sounding
        // like an artificial narrow-Q synth flute/sine sweep!
        let q_vortex = lerp(11.5, 4.2, turbulence);
        self.vortex_bp1.set_params(
            SvfMode::BandPass,
            f_v_clamped,
            q_vortex,
            0.0,
            self.sample_rate,
        );
        self.vortex_bp2.set_params(
            SvfMode::BandPass,
            f_v_clamped,
            q_vortex * 0.78,
            0.0,
            self.sample_rate,
        );

        // Constant-RMS normalization for cascaded 2nd-order SVF bandpass driven by white noise.
        let bw_v = sqrt(clamp(f_v_clamped / (q_vortex * sr), 1.0e-6, 0.5));
        let q_prod = q_vortex * (q_vortex * 0.78);
        self.vortex_gain = vortex_vis * 0.72 / (q_prod * bw_v).max(1.0e-4);

        // Organic 2nd harmonic of wake shedding adds metallic blade shimmer.
        let f_h2 = 2.0 * f_vortex;
        let h2_vis = if f_h2 > 15.0 && f_h2 < sr * 0.42 {
            1.0
        } else {
            0.0
        };
        let f_h2_clamped = clamp(f_h2, 30.0, nyq_safe);
        let q_h2 = lerp(8.5, 3.5, turbulence);
        self.vortex_h2_bp
            .set_params(SvfMode::BandPass, f_h2_clamped, q_h2, 0.0, self.sample_rate);
        let bw_h2 = sqrt(clamp(f_h2_clamped * q_h2 / sr, 1.0e-5, 100.0));
        self.h2_gain = h2_vis * 0.22 / bw_h2.max(1.0e-3);

        // Optional Helmholtz cavity whistle resonator.
        if self.config.cavity_mode == CavityMode::Helmholtz && cavity_freq < nyq_safe {
            let f_cav = clamp(cavity_freq, 20.0, nyq_safe);
            let q_cav = lerp(34.0, 18.0, turbulence);
            self.cavity_bp
                .set_params(SvfMode::BandPass, f_cav, q_cav, 0.0, self.sample_rate);
            // Rossiter-style lock-in boost when shedding frequency approaches cavity resonance.
            let ratio = if f_cav > 0.0 { f_st / f_cav } else { 0.0 };
            let lock_in = 0.7 + 0.6 * exp(-2.0 * (ratio - 1.0) * (ratio - 1.0));
            let bw_c = sqrt(clamp(f_cav * q_cav / sr, 1.0e-5, 100.0));
            self.cavity_gain = 0.78 * lock_in / bw_c.max(1.0e-3);
        } else {
            self.cavity_gain = 0.0;
        }

        // Dipole broadband air-displacement body swoosh tracking airflow scale.
        let f_turb_hi = clamp(f_st * 3.0 + 380.0, 240.0, sr * 0.42);
        let f_turb_lo = clamp(f_st * 0.22, 28.0, (f_turb_hi * 0.35).max(28.0));
        self.turb_lp
            .set_params(SvfMode::LowPass, f_turb_hi, 0.707, 0.0, self.sample_rate);
        self.turb_hp
            .set_params(SvfMode::HighPass, f_turb_lo, 0.707, 0.0, self.sample_rate);
        let bw_t = sqrt(clamp((f_turb_hi - f_turb_lo) / sr, 1.0e-4, 0.5));
        self.turb_gain = (0.18 + 0.65 * turbulence) / bw_t.max(1.0e-3);

        // Trailing-edge boundary-layer aerodynamic shear hiss (1.4..4.5 kHz & 4.2..11 kHz):
        // gives real blade/whip swings crisp air-slicing bite instead of a dull bandpass sweep!
        let f_edge = clamp(f_st * 4.5 + 1_350.0, 1_100.0, sr * 0.36);
        let q_edge = 0.70;
        self.edge_bp
            .set_params(SvfMode::BandPass, f_edge, q_edge, 0.0, self.sample_rate);
        let bw_edge = sqrt(clamp(f_edge * q_edge / sr, 1.0e-4, 10.0));
        self.edge_gain = (0.10 + 0.52 * turbulence) / bw_edge.max(1.0e-3);

        let f_cut = clamp(f_st * 7.5 + 3_800.0, 3_200.0, sr * 0.42);
        let q_cut = 0.65;
        self.air_cut_bp
            .set_params(SvfMode::BandPass, f_cut, q_cut, 0.0, self.sample_rate);
        let bw_cut = sqrt(clamp(f_cut * q_cut / sr, 1.0e-4, 10.0));
        self.air_cut_gain = (0.04 + 0.32 * turbulence) / bw_cut.max(1.0e-3);
    }
}

impl DspNode for AeolianWhoosh {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &AEOLIAN_WHOOSH_DESCRIPTOR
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
        self.rng = NodeRng::from_seed(self.rng_seed);

        self.airspeed_sm = OnePoleSmoother::new(self.params.airspeed_mps, 5.0, ctx.sample_rate);
        self.diameter_sm =
            OnePoleSmoother::new(self.params.object_diameter_m, 5.0, ctx.sample_rate);
        self.turbulence_sm = OnePoleSmoother::new(self.params.turbulence, 5.0, ctx.sample_rate);
        self.cavity_freq_sm =
            OnePoleSmoother::new(self.params.cavity_freq_hz, 5.0, ctx.sample_rate);
        self.pressure_sm =
            OnePoleSmoother::new(self.params.pressure_scale_pa, 5.0, ctx.sample_rate);

        // Multi-timescale turbulent gust (~4 Hz) & boundary-layer flutter (~16 Hz) filters.
        self.eddy_coeff = exp(-TAU * 4.0 * ctx.sample_rate.inv_f64());
        self.flutter_coeff = exp(-TAU * 16.0 * ctx.sample_rate.inv_f64());
        self.reset();
        Ok(())
    }

    fn reset(&mut self) {
        self.rng = NodeRng::from_seed(self.rng_seed);
        self.airspeed_sm.reset(self.params.airspeed_mps);
        self.diameter_sm.reset(self.params.object_diameter_m);
        self.turbulence_sm.reset(self.params.turbulence);
        self.cavity_freq_sm.reset(self.params.cavity_freq_hz);
        self.pressure_sm.reset(self.params.pressure_scale_pa);
        self.vortex_bp1.reset();
        self.vortex_bp2.reset();
        self.vortex_h2_bp.reset();
        self.cavity_bp.reset();
        self.turb_lp.reset();
        self.turb_hp.reset();
        self.edge_bp.reset();
        self.air_cut_bp.reset();
        self.eddy_pitch_state = 0.0;
        self.eddy_gust_state = 0.0;
        self.eddy_flutter_state = 0.0;
        self.update_filters(
            self.params.airspeed_mps,
            self.params.object_diameter_m,
            self.params.turbulence,
            self.params.cavity_freq_hz,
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
                node: AEOLIAN_WHOOSH_DESCRIPTOR.type_name,
            })?;
        if out.len() < frames {
            return Err(DspError::PortMismatch {
                node: AEOLIAN_WHOOSH_DESCRIPTOR.type_name,
            });
        }
        if frames == 0 {
            return Ok(());
        }

        let has_cavity = self.config.cavity_mode == CavityMode::Helmholtz;
        let eddy_c = self.eddy_coeff;
        let one_minus_eddy = 1.0 - eddy_c;
        let flutter_c = self.flutter_coeff;
        let one_minus_flutter = 1.0 - flutter_c;

        for (sample_idx, out_sample) in out[..frames].iter_mut().enumerate() {
            let airspeed = self.airspeed_sm.next_sample();
            let diameter = self.diameter_sm.next_sample();
            let turbulence = self.turbulence_sm.next_sample();
            let cavity_freq = self.cavity_freq_sm.next_sample();
            let pressure_scale = self.pressure_sm.next_sample();

            // Update slow eddy pitch/gust & fast aerodynamic shear-flutter states.
            let n_pitch = self.rng.next_bipolar_f64();
            let n_gust = self.rng.next_bipolar_f64();
            let n_flut = self.rng.next_bipolar_f64();
            self.eddy_pitch_state =
                flush_denormal_f64(eddy_c * self.eddy_pitch_state + one_minus_eddy * n_pitch * 4.0);
            self.eddy_gust_state =
                flush_denormal_f64(eddy_c * self.eddy_gust_state + one_minus_eddy * n_gust * 4.0);
            self.eddy_flutter_state = flush_denormal_f64(
                flutter_c * self.eddy_flutter_state + one_minus_flutter * n_flut * 3.5,
            );

            if sample_idx % COEFF_UPDATE_STRIDE == 0 {
                self.update_filters(airspeed, diameter, turbulence, cavity_freq);
            }

            // Curle aeroacoustic dipole pressure scaling: p ~ v^3 (intensity ~ v^6), smoothly bounded.
            let u_v = airspeed / REF_AIRSPEED_MPS;
            let u_v2 = u_v * u_v;
            let u_v3 = u_v2 * u_v;
            let u_bound = u_v / 8.0;
            let u_bound4 = u_bound * u_bound * u_bound * u_bound;
            let dipole_scale = u_v3 / sqrt(1.0 + u_bound4);

            let gust_mod = clamp(1.0 + 0.32 * turbulence * self.eddy_gust_state, 0.35, 1.85);
            let flutter_mod =
                clamp(1.0 + 0.24 * turbulence * self.eddy_flutter_state, 0.55, 1.55);
            let master_amp = pressure_scale * dipole_scale * gust_mod;

            if master_amp <= 1.0e-12 {
                // Keep filters draining cleanly to zero when airflow ceases.
                let _ = self.vortex_bp1.process_sample(0.0);
                let _ = self.vortex_bp2.process_sample(0.0);
                let _ = self.vortex_h2_bp.process_sample(0.0);
                if has_cavity {
                    let _ = self.cavity_bp.process_sample(0.0);
                }
                let _ = self
                    .turb_hp
                    .process_sample(self.turb_lp.process_sample(0.0));
                let _ = self.edge_bp.process_sample(0.0);
                let _ = self.air_cut_bp.process_sample(0.0);
                *out_sample = 0.0;
                continue;
            }

            let src_vortex = self.rng.next_bipolar_f64();
            let v1 = self.vortex_bp1.process_sample(src_vortex);
            let v2 = self.vortex_bp2.process_sample(v1) * self.vortex_gain;
            let h2 = self.vortex_h2_bp.process_sample(src_vortex) * self.h2_gain;

            let cav = if has_cavity && self.cavity_gain > 0.0 {
                let src_cav = self.rng.next_bipolar_f64();
                self.cavity_bp.process_sample(src_cav) * self.cavity_gain
            } else {
                0.0
            };

            let src_turb = self.rng.next_bipolar_f64();
            let turb_f = self
                .turb_hp
                .process_sample(self.turb_lp.process_sample(src_turb));
            let turb = turb_f * self.turb_gain;

            let src_edge = self.rng.next_bipolar_f64();
            let edge_shear = (self.edge_bp.process_sample(src_edge) * self.edge_gain
                + self.air_cut_bp.process_sample(src_edge) * self.air_cut_gain)
                * flutter_mod;

            let sample_pa = master_amp * (v2 + h2 + cav + turb + edge_shear);
            *out_sample = flush_denormal_f64(sample_pa) as f32;
        }

        if let Err(sample_offset) = validate_block_finite(&out[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "airspeed_mps" => Some(0),
            "object_diameter_m" => Some(1),
            "turbulence" => Some(2),
            "cavity_freq_hz" => Some(3),
            "pressure_scale_pa" => Some(4),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        let meta = AEOLIAN_WHOOSH_PARAMS
            .get(id)
            .ok_or(DspError::UnknownParam("unknown AeolianWhoosh param id"))?;
        let valid = meta.validate(value)?;
        match id {
            0 => {
                self.params.airspeed_mps = valid;
                self.airspeed_sm.set_target(valid);
            }
            1 => {
                self.params.object_diameter_m = valid;
                self.diameter_sm.set_target(valid);
            }
            2 => {
                self.params.turbulence = valid;
                self.turbulence_sm.set_target(valid);
            }
            3 => {
                self.params.cavity_freq_hz = valid;
                self.cavity_freq_sm.set_target(valid);
            }
            4 => {
                self.params.pressure_scale_pa = valid;
                self.pressure_sm.set_target(valid);
            }
            _ => return Err(DspError::UnknownParam("unknown AeolianWhoosh param id")),
        }
        Ok(())
    }
}
