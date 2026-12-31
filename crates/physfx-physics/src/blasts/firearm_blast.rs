//! First-principles firearm muzzle blast & suppressor acoustics synthesizer (`FirearmBlast`).
//!
//! Models the coupled intermediate-ballistic acoustic phenomena of a firing weapon in calibrated
//! acoustic pressure (`PressurePa`, 1.0 m reference distance):
//! 1. **Precursor air-column shock** (~0.3–0.7 ms ahead of main uncorking) pushed out of the
//!    bore ahead of the accelerating projectile.
//! 2. **Geometry-derived uncorking Friedlander shock + supersonic propellant jet turbulence**
//!    driven by `caliber_mm`, `barrel_length_m`, and `muzzle_pressure_mpa` (shorter barrel =
//!    higher uncorking pressure & harsher snap; longer barrel = lower pressure & longer positive
//!    phase; larger caliber = bigger gas volume & deeper low-end body).
//! 3. **Cooling hot-gas quarter-wave barrel tube resonator**:
//!    $f_n(t) = (2n - 1)\,c_{\text{gas}}(t) / (4 L_{\text{eff}})$ ($n = 1, 2, 3$) chirping smoothly
//!    downward as ~800 m/s hot propellant gas vents and cools (`bore_resonance_mix`).
//! 4. **Muzzle device directivity & acoustics** (`muzzle_device`, runtime-modulatable without
//!    graph recompile):
//!    - `0` = Bare / A2 flash hider (forward cardioid lobe).
//!    - `1` = Muzzle Brake (reshaped lateral/rearward concussion lobe peaking around ±90°–125° +
//!      high-frequency port-shearing bark controlled by `brake_port_redirect`).
//!    - `2` = Suppressor (multi-stage coupled expansion-chamber baffle cascade `baffle_count`
//!      attenuating shock ~22–34 dB, broadening shock rise, stretching pressurized turbulent
//!      bleed, exciting subtle high-Q metallic baffle-can micro-ping, PLUS stateful internal
//!      oxygen fraction `o2_fraction` producing a hotter/sharper **First-Round Pop** on shot #1,
//!      depleting toward ~0.05 per suppressed shot, recovering exponentially with $\tau = 15\text{ s}$
//!      during silence, and silently resetting to `1.0` on `tag == 1` purge events).
//! 5. **Semi-auto ejection-port blowback pop** (`port_pop_mix`) when suppressed, venting ~2 ms
//!    post-ignition preferentially toward shooter rear azimuth (130°–180°).
//! 6. **Deterministic per-shot stochastic micro-variation** via [`NodeRng`] (`shot_variance`).

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use physfx_core::dsp::{SvfMode, ZdfSvf, validate_block_finite};
use physfx_core::math::{
    DENORMAL_THRESHOLD_F64, PI, TAU, clamp, cos, db_to_lin, exp, fabs, flush_denormal_f64, lerp,
    ln, pow, round, sin, tanh,
};
use physfx_core::prelude::{
    AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, NodeRng, PortDirection,
    PortSpec, PortType, PrepareContext, ProcessContext, SampleRate, SignalDomain,
};

use crate::ParamMeta;

/// Pre-allocated fixed voice pool capacity for rapid bursts up to 3,000+ RPM without voice stealing.
pub const FIREARM_BLAST_MAX_VOICES: usize = 24;

/// Minimum and maximum configurable suppressor expansion baffle stages.
pub const MIN_BAFFLE_COUNT: usize = 1;
pub const MAX_BAFFLE_COUNT: usize = 12;

/// Minimum and maximum configurable bore caliber in millimeters.
pub const MIN_CALIBER_MM: f64 = 2.0;
pub const MAX_CALIBER_MM: f64 = 50.0;

/// Minimum shock rise duration in samples for Nyquist-safe $C^2$ Hann-integral band-limiting
/// (~46 us at 48 kHz: crisp small-arms shock front with strong Nyquist suppression).
const MIN_RISE_SAMPLES: f64 = 2.2;

/// Exponential cutoff beyond which blast/envelope tails drop below `-240 dB`.
const DECAY_CUTOFF_EXP: f64 = 28.0;

/// Asymptotic depleted oxygen fraction inside suppressor baffles during sustained rapid fire.
const O2_DEPLETED_FLOOR: f64 = 0.05;

/// Fraction of excess O2 retained after each suppressed shot (`1.0 -> ~0.164 -> ~0.064 -> ~0.05`).
const O2_SHOT_RETENTION: f64 = 0.12;

/// Exponential atmospheric oxygen recovery time constant during silence (seconds).
const O2_RECOVERY_TAU_S: f64 = 15.0;

/// Reference M4A1 physical baseline constants for geometry-derived scaling.
const REF_CALIBER_MM: f64 = 5.56;
const REF_BARREL_M: f64 = 0.368;
const REF_PRESSURE_MPA: f64 = 68.0;
/// Reference bare on-axis 1.0 m peak uncorking overpressure (~171.9 dB SPL at 1 m on-axis,
/// ~168.1 dB at 1 m 90° side, ~161.4 dB at 1 m 170° rear -> ~163.8 dB / ~3,100 Pa at 0.75 m ear).
const BASE_ON_AXIS_1M_PA: f64 = 7_850.0;

/// Forward cardioid directivity asymmetry parameter calibrated to Beck/Rasmussen rifle muzzle
/// curves (`-3.8 dB` at `90°`, `-10.3 dB` at `170°`, `-10.5 dB` at `180°`).
const BARE_DIRECTIVITY_KAPPA: f64 = 0.54;

/// Open-end damped quarter-wave bore mode quality factors (`n = 1, 2, 3`).
const BORE_MODE_QS: [f64; 3] = [2.6, 2.2, 1.8];

fn default_caliber_mm() -> f64 {
    5.56
}

fn default_baffle_count() -> usize {
    7
}

/// Init-time structural configuration for [`FirearmBlast`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FirearmBlastConfig {
    /// Bore diameter (caliber) in millimeters (`2.0..=50.0`, default `5.56`).
    #[serde(default = "default_caliber_mm")]
    pub caliber_mm: f64,
    /// Number of coupled expansion-chamber suppressor baffle stages (`1..=12`, default `7`).
    #[serde(default = "default_baffle_count")]
    pub baffle_count: usize,
}

impl Default for FirearmBlastConfig {
    fn default() -> Self {
        Self {
            caliber_mm: default_caliber_mm(),
            baffle_count: default_baffle_count(),
        }
    }
}

impl FirearmBlastConfig {
    pub fn validate(&self) -> Result<(), DspError> {
        if !self.caliber_mm.is_finite()
            || self.caliber_mm < MIN_CALIBER_MM
            || self.caliber_mm > MAX_CALIBER_MM
        {
            return Err(DspError::InvalidConfig(
                "caliber_mm must be finite and in 2.0..=50.0",
            ));
        }
        if self.baffle_count < MIN_BAFFLE_COUNT || self.baffle_count > MAX_BAFFLE_COUNT {
            return Err(DspError::InvalidConfig("baffle_count must be in 1..=12"));
        }
        Ok(())
    }
}

/// Runtime modulatable parameters for [`FirearmBlast`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FirearmBlastParams {
    /// Barrel length in meters (`0.08..=1.5`, default `0.368` = 14.5").
    pub barrel_length_m: f64,
    /// Baseline uncorking muzzle gas pressure in MPa (`10.0..=180.0`, default `68.0`).
    pub muzzle_pressure_mpa: f64,
    /// Discrete rounded muzzle device selector (`0.0` = Bare/A2, `1.0` = Muzzle Brake, `2.0` = Suppressor).
    pub muzzle_device: f64,
    /// Observer azimuth off muzzle axis in degrees (`-180.0..=180.0`, `0` = downrange, `90` = side, `170` = shooter ear).
    pub azimuth_deg: f64,
    /// Lateral/rearward concussion redirect and port-shear bark intensity for Muzzle Brake (`0.0..=1.0`, default `0.65`).
    pub brake_port_redirect: f64,
    /// Suppressor baffle shock attenuation, rise broadening, and gas-bleed damping (`0.0..=1.0`, default `0.78`).
    pub suppressor_damping: f64,
    /// First-Round Pop (FRP) flash-ignition intensity coupled to internal suppressor `o2_fraction` (`0.0..=1.0`, default `0.75`).
    pub frp_intensity: f64,
    /// Semi-auto suppressed ejection-port blowback pop level (`0.0..=1.0`, default `0.55`).
    pub port_pop_mix: f64,
    /// Cooling hot-gas quarter-wave barrel tube resonator blend (`0.0..=1.0`, default `0.65`).
    pub bore_resonance_mix: f64,
    /// Supersonic propellant jet turbulence bark & low-end roar gain (`0.0..=2.0`, default `0.85`).
    pub gas_turbulence: f64,
    /// Deterministic per-shot stochastic micro-variation depth via `NodeRng` (`0.0..=0.25`, default `0.06`).
    pub shot_variance: f64,
}

impl Default for FirearmBlastParams {
    fn default() -> Self {
        Self {
            barrel_length_m: 0.368,
            muzzle_pressure_mpa: 68.0,
            muzzle_device: 0.0,
            azimuth_deg: 0.0,
            brake_port_redirect: 0.65,
            suppressor_damping: 0.78,
            frp_intensity: 0.75,
            port_pop_mix: 0.55,
            bore_resonance_mix: 0.65,
            gas_turbulence: 0.85,
            shot_variance: 0.06,
        }
    }
}

impl FirearmBlastParams {
    /// Validates every parameter against its physical [`FIREARM_BLAST_PARAMS`] bounds.
    pub fn validate(&self) -> Result<(), DspError> {
        FIREARM_BLAST_PARAMS[0].validate(self.barrel_length_m)?;
        FIREARM_BLAST_PARAMS[1].validate(self.muzzle_pressure_mpa)?;
        FIREARM_BLAST_PARAMS[2].validate(self.muzzle_device)?;
        FIREARM_BLAST_PARAMS[3].validate(self.azimuth_deg)?;
        FIREARM_BLAST_PARAMS[4].validate(self.brake_port_redirect)?;
        FIREARM_BLAST_PARAMS[5].validate(self.suppressor_damping)?;
        FIREARM_BLAST_PARAMS[6].validate(self.frp_intensity)?;
        FIREARM_BLAST_PARAMS[7].validate(self.port_pop_mix)?;
        FIREARM_BLAST_PARAMS[8].validate(self.bore_resonance_mix)?;
        FIREARM_BLAST_PARAMS[9].validate(self.gas_turbulence)?;
        FIREARM_BLAST_PARAMS[10].validate(self.shot_variance)?;
        Ok(())
    }
}

/// Physical parameter metadata table for [`FirearmBlast`].
pub static FIREARM_BLAST_PARAMS: [ParamMeta; 11] = [
    ParamMeta {
        id: 0,
        name: "barrel_length_m",
        default: 0.368,
        min: 0.08,
        max: 1.5,
        unit: "m",
        description: "Barrel length scaling uncorking pressure, positive phase duration, precursor separation, and cooling quarter-wave bore resonance pitch.",
    },
    ParamMeta {
        id: 1,
        name: "muzzle_pressure_mpa",
        default: 68.0,
        min: 10.0,
        max: 180.0,
        unit: "MPa",
        description: "Baseline uncorking muzzle gas pressure driving Friedlander shock overpressure, jet velocity, and hot-gas sound speed.",
    },
    ParamMeta {
        id: 2,
        name: "muzzle_device",
        default: 0.0,
        min: 0.0,
        max: 2.0,
        unit: "mode",
        description: "Discrete rounded muzzle attachment selector (0 = Bare/A2 Flash Hider, 1 = Muzzle Brake, 2 = Suppressor).",
    },
    ParamMeta {
        id: 3,
        name: "azimuth_deg",
        default: 0.0,
        min: -180.0,
        max: 180.0,
        unit: "deg",
        description: "Observer azimuth off muzzle axis (0 deg = downrange on-axis, 90 deg = side bystander, 170 deg = shooter ear).",
    },
    ParamMeta {
        id: 4,
        name: "brake_port_redirect",
        default: 0.65,
        min: 0.0,
        max: 1.0,
        unit: "ratio",
        description: "Muzzle brake lateral/rearward concussion lobe redirect (+/-90-125 deg) and high-frequency port-shear bark intensity.",
    },
    ParamMeta {
        id: 5,
        name: "suppressor_damping",
        default: 0.78,
        min: 0.0,
        max: 1.0,
        unit: "ratio",
        description: "Multi-stage suppressor baffle shock attenuation (~22-34 dB), rise broadening, stretched gas bleed, and baffle-can micro-ping.",
    },
    ParamMeta {
        id: 6,
        name: "frp_intensity",
        default: 0.75,
        min: 0.0,
        max: 1.0,
        unit: "ratio",
        description: "Cold-bore First-Round Pop intensity coupled to stateful internal suppressor O2 fraction (tag == 1 event resets O2 to 1.0).",
    },
    ParamMeta {
        id: 7,
        name: "port_pop_mix",
        default: 0.55,
        min: 0.0,
        max: 1.0,
        unit: "ratio",
        description: "Semi-auto suppressed ejection-port backpressure blowback pop (~2 ms post-ignition, radiating toward rear shooter azimuth).",
    },
    ParamMeta {
        id: 8,
        name: "bore_resonance_mix",
        default: 0.65,
        min: 0.0,
        max: 1.0,
        unit: "ratio",
        description: "Cooling hot-gas quarter-wave barrel tube resonator blend f_n(t) = (2n-1)*c_gas(t)/(4*L).",
    },
    ParamMeta {
        id: 9,
        name: "gas_turbulence",
        default: 0.85,
        min: 0.0,
        max: 2.0,
        unit: "ratio",
        description: "Underexpanded supersonic propellant jet turbulence broadband bark and pressure body level.",
    },
    ParamMeta {
        id: 10,
        name: "shot_variance",
        default: 0.06,
        min: 0.0,
        max: 0.25,
        unit: "ratio",
        description: "Deterministic per-shot stochastic micro-variation depth on pressure, duration, timing, and jet timbre via NodeRng.",
    },
];

static FIREARM_BLAST_PORTS: [PortSpec; 2] = [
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

/// Static node descriptor for [`FirearmBlast`].
pub static FIREARM_BLAST_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "FirearmBlast",
    category: NodeCategory::BlastsBallistics,
    summary: "First-principles firearm muzzle blast synthesizer modeling precursor shock, geometry-derived uncorking blast, cooling quarter-wave barrel resonance, bare/brake/suppressor baffle physics with stateful O2 First-Round Pop, and ejection-port blowback in calibrated Pascals.",
    ports: &FIREARM_BLAST_PORTS,
};

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let denom = edge1 - edge0;
    if denom <= 0.0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = clamp((x - edge0) / denom, 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Evaluates the quarter-wave barrel tube fundamental resonance frequency $f_1 = c_{\text{gas}} / (4 L_{\text{eff}})$
/// including flanged open-muzzle acoustic end-correction ($0.6 \cdot r_{\text{bore}}$).
#[inline]
pub fn bore_fundamental_hz(barrel_length_m: f64, caliber_mm: f64, gas_speed_mps: f64) -> f64 {
    let l_safe = barrel_length_m.max(0.02);
    let r_bore = 0.5 * caliber_mm.max(0.5) * 1.0e-3;
    let l_eff = l_safe + 0.6 * r_bore;
    gas_speed_mps.max(100.0) / (4.0 * l_eff)
}

/// Evaluates the directional muzzle blast radiation gain for the selected muzzle device:
/// - `0` (Bare/A2): forward cardioid peaking at `0°`, `-3.8 dB` at `90°`, `-10.3 dB` at `170°`, `-10.5 dB` at `180°`.
/// - `1` (Muzzle Brake): reshaped lateral/rearward concussion lobe peaking around `±90°–125°`.
/// - `2` (Suppressor): nearly omnidirectional low-Mach subsonic/transonic gas radiation.
#[inline]
pub fn firearm_directivity(device_code: u8, azimuth_deg: f64, brake_port_redirect: f64) -> f64 {
    let rad = azimuth_deg * (PI / 180.0);
    let abs_az = fabs(azimuth_deg);
    let d_bare = (1.0 + BARE_DIRECTIVITY_KAPPA * cos(rad)) / (1.0 + BARE_DIRECTIVITY_KAPPA);
    match device_code {
        0 => d_bare,
        1 => {
            let r = clamp(brake_port_redirect, 0.0, 1.0);
            let lobe = brake_lateral_lobe(abs_az);
            let rear_spill = smoothstep(105.0, 175.0, abs_az);
            d_bare * (1.0 - 0.22 * r) + r * (0.95 * lobe + 0.18 * rear_spill)
        }
        _ => (1.0 + 0.18 * cos(rad)) / 1.18,
    }
}

/// Smooth Gaussian lateral/rearward brake concussion lobe centered at `±105°` (strong across `90°–125°`).
#[inline]
fn brake_lateral_lobe(abs_azimuth_deg: f64) -> f64 {
    let delta = (abs_azimuth_deg - 105.0) / 34.0;
    exp(-0.5 * delta * delta)
}

/// Evaluates rear-biased directional radiation of the semi-auto ejection-port blowback pop,
/// peaking at shooter ear azimuths (`130°–180°`).
#[inline]
pub fn ejection_port_directivity(azimuth_deg: f64) -> f64 {
    let abs_az = fabs(azimuth_deg);
    0.06 + 0.94 * smoothstep(95.0, 155.0, abs_az)
}

/// Evaluates a band-limited $C^2$ Hann-integral Friedlander overpressure pulse at local time `t >= 0`.
/// Returns `(pressure_pa, still_alive)`.
#[inline]
fn eval_friedlander(t: f64, peak_pa: f64, rise_s: f64, t_pos_s: f64, alpha: f64) -> (f64, bool) {
    if t < 0.0 || peak_pa <= 0.0 {
        return (0.0, t < 0.0 && peak_pa > 0.0);
    }
    if t < rise_s {
        let u = t / rise_s;
        let ramp = u - sin(TAU * u) / TAU;
        (flush_denormal_f64(peak_pa * ramp), true)
    } else {
        let t_decay = t - rise_s;
        let u = t_decay / t_pos_s;
        let exp_arg = alpha * u;
        if exp_arg >= DECAY_CUTOFF_EXP {
            (0.0, false)
        } else {
            let val = peak_pa * (1.0 - u) * exp(-exp_arg);
            let flushed = flush_denormal_f64(val);
            if u > 1.0 && fabs(val) < DENORMAL_THRESHOLD_F64 {
                (0.0, false)
            } else {
                (flushed, true)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct FirearmVoice {
    active: bool,
    sample_age: u64,
    device_code: u8,

    // (a) Precursor air-column shock (starts at t = 0, leads main uncorking by precursor_lead_s)
    precursor_peak_pa: f64,
    precursor_rise_s: f64,
    precursor_t_pos_s: f64,
    precursor_lead_s: f64,

    // (b) Geometry-derived uncorking Friedlander shock
    shock_peak_pa: f64,
    shock_rise_s: f64,
    shock_t_pos_s: f64,
    shock_alpha: f64,

    // Supersonic propellant jet turbulence (3 ZDF SVF bands + ultra-short upper-snap presence band)
    gas_amp_pa: f64,
    crack_weight: f64,
    body_weight: f64,
    rumble_weight: f64,
    snap_weight: f64,
    crack_tau_s: f64,
    body_tau_s: f64,
    rumble_tau_s: f64,
    snap_tau_s: f64,
    crack_svf: ZdfSvf,
    body_svf: ZdfSvf,
    rumble_svf: ZdfSvf,
    snap_svf: ZdfSvf,
    plume_lp: f64,
    snap_lp: f64,
    plume_lp_coeff: f64,

    // (c) Cooling hot-gas quarter-wave barrel tube resonator (n = 1, 2, 3 odd modes)
    bore_amp_pa: f64,
    bore_length_m: f64,
    caliber_mm: f64,
    bore_c_hot: f64,
    bore_c_cool: f64,
    bore_cool_tau_s: f64,
    bore_env_tau_s: f64,
    bore_svf: [ZdfSvf; 3],
    bore_update_ctr: u32,

    // (d1) Muzzle brake lateral port-shear bark + dual-chamber micro-reflection
    brake_shear_pa: f64,
    brake_shear_tau_s: f64,
    brake_shear_svf: ZdfSvf,
    brake_refl_pa: f64,
    brake_refl_delay_s: f64,

    // (d2) Multi-stage suppressor baffle cascade + FRP flash pop + gas bleed + baffle micro-ping
    baffle_count: usize,
    baffle_alpha: f64,
    baffle_states: [f64; MAX_BAFFLE_COUNT],
    frp_pop_pa: f64,
    frp_pop_rise_s: f64,
    frp_pop_t_pos_s: f64,
    bleed_pa: f64,
    bleed_tau_s: f64,
    bleed_svf: ZdfSvf,
    ping_pa: f64,
    ping_tau_s: f64,
    ping_svf1: ZdfSvf,
    ping_svf2: ZdfSvf,

    // (e) Semi-auto suppressed ejection-port blowback pop (~2 ms post-ignition)
    port_pop_delay_s: f64,
    port_pop_pa: f64,
    port_pop_rise_s: f64,
    port_pop_t_pos_s: f64,
    port_pop_hiss_tau_s: f64,
    port_pop_svf: ZdfSvf,
}

impl Default for FirearmVoice {
    fn default() -> Self {
        Self::inactive()
    }
}

impl FirearmVoice {
    const fn inactive() -> Self {
        Self {
            active: false,
            sample_age: 0,
            device_code: 0,
            precursor_peak_pa: 0.0,
            precursor_rise_s: 1.0e-4,
            precursor_t_pos_s: 2.2e-4,
            precursor_lead_s: 4.5e-4,
            shock_peak_pa: 0.0,
            shock_rise_s: 1.0e-4,
            shock_t_pos_s: 9.5e-4,
            shock_alpha: 1.65,
            gas_amp_pa: 0.0,
            crack_weight: 0.74,
            body_weight: 0.92,
            rumble_weight: 0.95,
            snap_weight: 0.95,
            crack_tau_s: 0.0028,
            body_tau_s: 0.0085,
            rumble_tau_s: 0.019,
            snap_tau_s: 0.0018,
            crack_svf: ZdfSvf::new(),
            body_svf: ZdfSvf::new(),
            rumble_svf: ZdfSvf::new(),
            snap_svf: ZdfSvf::new(),
            plume_lp: 0.0,
            snap_lp: 0.0,
            plume_lp_coeff: 0.5,
            bore_amp_pa: 0.0,
            bore_length_m: REF_BARREL_M,
            caliber_mm: REF_CALIBER_MM,
            bore_c_hot: 800.0,
            bore_c_cool: 355.0,
            bore_cool_tau_s: 0.0055,
            bore_env_tau_s: 0.0065,
            bore_svf: [ZdfSvf::new(), ZdfSvf::new(), ZdfSvf::new()],
            bore_update_ctr: 0,
            brake_shear_pa: 0.0,
            brake_shear_tau_s: 0.0085,
            brake_shear_svf: ZdfSvf::new(),
            brake_refl_pa: 0.0,
            brake_refl_delay_s: 1.1e-4,
            baffle_count: 7,
            baffle_alpha: 0.3,
            baffle_states: [0.0; MAX_BAFFLE_COUNT],
            frp_pop_pa: 0.0,
            frp_pop_rise_s: 8.5e-5,
            frp_pop_t_pos_s: 5.5e-4,
            bleed_pa: 0.0,
            bleed_tau_s: 0.095,
            bleed_svf: ZdfSvf::new(),
            ping_pa: 0.0,
            ping_tau_s: 0.028,
            ping_svf1: ZdfSvf::new(),
            ping_svf2: ZdfSvf::new(),
            port_pop_delay_s: 2.45e-3,
            port_pop_pa: 0.0,
            port_pop_rise_s: 8.5e-5,
            port_pop_t_pos_s: 3.8e-4,
            port_pop_hiss_tau_s: 0.012,
            port_pop_svf: ZdfSvf::new(),
        }
    }

    #[inline]
    fn next_sample(&mut self, dt: f64, sample_rate: SampleRate, rng: &mut NodeRng) -> f64 {
        if !self.active {
            return 0.0;
        }
        // Sample at interval midpoint so trigger at sample_offset is strictly causal and smooth.
        let t = (self.sample_age as f64 + 0.5) * dt;
        self.sample_age += 1;

        // (a) Weak precursor air-column shock starting at t = 0 (~0.3-0.7 ms before main blast).
        let (precursor, prec_alive) = eval_friedlander(
            t,
            self.precursor_peak_pa,
            self.precursor_rise_s,
            self.precursor_t_pos_s,
            2.4,
        );

        // (b) Main uncorking Friedlander shock starting at t = precursor_lead_s.
        let t_main = t - self.precursor_lead_s;
        let (shock, shock_alive) = eval_friedlander(
            t_main,
            self.shock_peak_pa,
            self.shock_rise_s,
            self.shock_t_pos_s,
            self.shock_alpha,
        );

        // Supersonic propellant jet turbulence right behind the uncorking shock front.
        let mut gas_alive = false;
        let mut gas = 0.0;
        let td_gas = t_main - self.shock_rise_s;
        if self.gas_amp_pa > 1.0e-9 && td_gas >= 0.0 {
            if td_gas / self.rumble_tau_s < 15.0 {
                gas_alive = true;
                let onset_tau = clamp(0.35 * self.shock_t_pos_s, 0.00035, 0.005);
                let onset = 1.0 - exp(-td_gas / onset_tau);

                let e_crack = onset * exp(-td_gas / self.crack_tau_s);
                let e_body = onset * exp(-td_gas / self.body_tau_s);
                let e_rumble = onset * exp(-td_gas / self.rumble_tau_s);

                let w1 = rng.next_bipolar_f64();
                let w2 = rng.next_bipolar_f64();
                let w3 = rng.next_bipolar_f64();
                let w4 = rng.next_bipolar_f64();
                self.plume_lp =
                    flush_denormal_f64(self.plume_lp + self.plume_lp_coeff * (w1 - self.plume_lp));
                self.snap_lp =
                    flush_denormal_f64(self.snap_lp + self.plume_lp_coeff * (w4 - self.snap_lp));

                let crack_s = self.crack_svf.process_sample(self.plume_lp) * e_crack;
                let body_s = self.body_svf.process_sample(w2) * e_body;
                let rumble_s = self.rumble_svf.process_sample(w3) * e_rumble;

                let raw_plume = self.crack_weight * crack_s
                    + self.body_weight * body_s
                    + self.rumble_weight * rumble_s;
                let shaped = tanh(1.65 * raw_plume) / 1.45;

                // Crisp 8-16 kHz upper-snap presence band summed linearly post-tanh so high-frequency
                // bite stays free of nonlinear intermodulation and Nyquist foldover.
                let snap_s = if self.snap_weight > 1.0e-9 && td_gas / self.snap_tau_s < 14.0 {
                    let snap_onset = 1.0 - exp(-td_gas / 0.00012);
                    let e_snap = snap_onset * exp(-td_gas / self.snap_tau_s);
                    self.snap_weight * self.snap_svf.process_sample(self.snap_lp) * e_snap
                } else {
                    0.0
                };

                gas = flush_denormal_f64(self.gas_amp_pa * (shaped + snap_s));
            }
        } else if self.gas_amp_pa > 1.0e-9 && td_gas < 0.0 {
            gas_alive = true;
        }

        // (c) Cooling hot-gas quarter-wave barrel tube resonator f_n(t) = (2n-1)*c_gas(t)/(4*L).
        let mut bore_alive = false;
        let mut bore = 0.0;
        if self.bore_amp_pa > 1.0e-9 {
            if t_main < 0.0 {
                bore_alive = true;
            } else if t_main / self.bore_env_tau_s < 14.0 {
                bore_alive = true;
                if (self.bore_update_ctr & 7) == 0 {
                    let c_gas = self.bore_c_cool
                        + (self.bore_c_hot - self.bore_c_cool) * exp(-t_main / self.bore_cool_tau_s);
                    let f1 = bore_fundamental_hz(self.bore_length_m, self.caliber_mm, c_gas);
                    let sr_max = sample_rate.as_f64() * 0.42;
                    for (idx, q) in BORE_MODE_QS.iter().enumerate() {
                        let harm = (2 * idx + 1) as f64;
                        let fc = clamp(f1 * harm, 40.0, sr_max);
                        self.bore_svf[idx].set_params(SvfMode::BandPass, fc, *q, 0.0, sample_rate);
                    }
                }
                self.bore_update_ctr = self.bore_update_ctr.wrapping_add(1);

                // Excited by initial uncorking gas-column pressure step + decaying venting turbulence.
                let onset = 1.0 - exp(-t_main / 0.00025);
                let step_drive = onset * exp(-t_main / 0.0014);
                let turb_drive = onset * exp(-t_main / self.bore_env_tau_s) * rng.next_bipolar_f64();
                let drive = 0.85 * step_drive + 0.65 * turb_drive;
                let decay_gate = exp(-t_main / (1.35 * self.bore_env_tau_s));

                let m1 = self.bore_svf[0].process_sample(drive);
                let m2 = self.bore_svf[1].process_sample(drive);
                let m3 = self.bore_svf[2].process_sample(drive);
                bore = flush_denormal_f64(
                    self.bore_amp_pa * decay_gate * (1.0 * m1 + 0.46 * m2 + 0.22 * m3),
                );
            }
        }

        // Device-specific acoustic stages.
        let mut device_extra_alive = false;
        let out_pa = match self.device_code {
            // Device 0: Bare / A2 flash hider
            0 => precursor + shock + gas + bore,

            // Device 1: Muzzle Brake (lateral concussion lobe + high-freq port-shear bark)
            1 => {
                let mut brake_add = 0.0;
                // Crisp dual-chamber port micro-reflection ~0.11 ms behind uncorking shock.
                let (refl, refl_alive) = eval_friedlander(
                    t_main - self.brake_refl_delay_s,
                    self.brake_refl_pa,
                    self.shock_rise_s,
                    self.shock_t_pos_s * 0.55,
                    2.2,
                );
                brake_add += refl;
                if refl_alive {
                    device_extra_alive = true;
                }

                // High-frequency turbulent gas shearing through sharp lateral brake ports.
                if self.brake_shear_pa > 1.0e-9 {
                    if t_main < 0.0 {
                        device_extra_alive = true;
                    } else if t_main / self.brake_shear_tau_s < 14.0 {
                        device_extra_alive = true;
                        let onset = 1.0 - exp(-t_main / 0.00022);
                        let env = onset * exp(-t_main / self.brake_shear_tau_s);
                        let shear = self.brake_shear_svf.process_sample(rng.next_bipolar_f64());
                        brake_add += flush_denormal_f64(self.brake_shear_pa * env * shear);
                    }
                }
                precursor + shock + gas + bore + brake_add
            }

            // Device 2: Suppressor (multi-stage baffle cascade + FRP + bleed + baffle micro-ping + port pop)
            _ => {
                // Feed precursor + uncorking shock + propellant jet + bore tube through N-stage baffle stack.
                let mut x = precursor + shock + gas + bore;
                let mut max_baffle = 0.0f64;
                let a = self.baffle_alpha;
                for st in self.baffle_states[..self.baffle_count].iter_mut() {
                    let next = flush_denormal_f64(*st + a * (x - *st));
                    *st = next;
                    x = next;
                    let mag = fabs(next);
                    if mag > max_baffle {
                        max_baffle = mag;
                    }
                }
                if max_baffle > 1.0e-8 {
                    device_extra_alive = true;
                }

                // Secondary O2 First-Round Pop flash ignition near front baffles (bypasses full stack,
                // timed ~0.18 ms after uncorking to constructively sharpen the suppressed attack).
                let (frp_pop, frp_alive) = eval_friedlander(
                    t_main - 0.00018,
                    self.frp_pop_pa,
                    self.frp_pop_rise_s,
                    self.frp_pop_t_pos_s,
                    2.0,
                );
                if frp_alive {
                    device_extra_alive = true;
                }

                // Stretched pressurized turbulent gas bleed exhaling out of the suppressor bore.
                let mut bleed = 0.0;
                if self.bleed_pa > 1.0e-9 {
                    if t_main < 0.0 {
                        device_extra_alive = true;
                    } else if t_main / self.bleed_tau_s < 14.0 {
                        device_extra_alive = true;
                        let onset = 1.0 - exp(-t_main / 0.0022);
                        let env = onset * exp(-t_main / self.bleed_tau_s);
                        let n = rng.next_bipolar_f64();
                        bleed = flush_denormal_f64(
                            self.bleed_pa * env * self.bleed_svf.process_sample(n),
                        );
                    }
                }

                // Subtle high-Q metallic baffle-can micro-ping excited by the uncorking blast wave.
                let mut ping = 0.0;
                if self.ping_pa > 1.0e-9 {
                    if t_main < 0.0 {
                        device_extra_alive = true;
                    } else if t_main / self.ping_tau_s < 14.0 {
                        device_extra_alive = true;
                        let imp = exp(-t_main / 0.00035) * (0.7 + 0.3 * rng.next_bipolar_f64());
                        let gate = exp(-t_main / self.ping_tau_s);
                        let p1 = self.ping_svf1.process_sample(imp);
                        let p2 = self.ping_svf2.process_sample(imp);
                        ping = flush_denormal_f64(self.ping_pa * gate * (0.65 * p1 + 0.35 * p2));
                    }
                }

                // (e) Semi-auto ejection-port blowback pop (~2 ms post-ignition, rear-directed).
                let mut port_out = 0.0;
                let t_port = t - self.port_pop_delay_s;
                let in_port_hiss = t_port >= 0.0 && t_port / self.port_pop_hiss_tau_s < 13.0;
                let n_port = if in_port_hiss {
                    rng.next_bipolar_f64()
                } else {
                    0.0
                };
                if self.port_pop_pa > 1.0e-9 {
                    let (port_shock, ps_alive) = eval_friedlander(
                        t_port,
                        self.port_pop_pa,
                        self.port_pop_rise_s,
                        self.port_pop_t_pos_s,
                        2.3,
                    );
                    port_out += port_shock;
                    if ps_alive {
                        device_extra_alive = true;
                    }
                    if in_port_hiss {
                        device_extra_alive = true;
                        let onset = 1.0 - exp(-t_port / 0.0004);
                        let env = onset * exp(-t_port / self.port_pop_hiss_tau_s);
                        let hiss = self.port_pop_svf.process_sample(n_port);
                        port_out += flush_denormal_f64(self.port_pop_pa * 0.42 * env * hiss);
                    }
                }

                x + frp_pop + bleed + ping + port_out
            }
        };

        if !prec_alive && !shock_alive && !gas_alive && !bore_alive && !device_extra_alive {
            self.active = false;
        }
        flush_denormal_f64(out_pa)
    }
}

/// First-principles firearm muzzle blast & suppressor synthesizer (`AudioMono`, calibrated `PressurePa`).
#[derive(Clone, Debug)]
pub struct FirearmBlast {
    config: FirearmBlastConfig,
    params: FirearmBlastParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    voices: Vec<FirearmVoice>,
    /// Stateful internal suppressor atmospheric oxygen fraction (`1.0` cold-bore -> `~0.05` depleted).
    o2_fraction: f64,
    /// Per-sample exponential O2 recovery factor (`1 - exp(-dt / 15.0)`).
    o2_recover_alpha: f64,
    rng_seed: [u8; 32],
    rng: NodeRng,
}

impl FirearmBlast {
    /// Creates a new [`FirearmBlast`] after validating `config` and `params`.
    pub fn new(config: FirearmBlastConfig, params: FirearmBlastParams) -> Result<Self, DspError> {
        config.validate()?;
        params.validate()?;
        let sr = SampleRate::HZ_48000;
        Ok(Self {
            config,
            params,
            sample_rate: sr,
            max_block_size: 0,
            voices: Vec::new(),
            o2_fraction: 1.0,
            o2_recover_alpha: 1.0 - exp(-sr.inv_f64() / O2_RECOVERY_TAU_S),
            rng_seed: [0u8; 32],
            rng: NodeRng::from_seed([0u8; 32]),
        })
    }

    /// Returns static parameter metadata for schema generation and validation.
    pub fn param_meta() -> &'static [ParamMeta] {
        &FIREARM_BLAST_PARAMS
    }

    pub fn config(&self) -> &FirearmBlastConfig {
        &self.config
    }

    pub fn params(&self) -> &FirearmBlastParams {
        &self.params
    }

    /// Returns the current internal suppressor oxygen fraction in `[0.05, 1.0]`.
    pub fn o2_fraction(&self) -> f64 {
        self.o2_fraction
    }

    /// Returns the pre-allocated voice pool capacity (`24`).
    pub fn voice_capacity(&self) -> usize {
        self.voices.len()
    }

    /// Spawns a new firearm blast voice in the fixed pool (zero heap allocations).
    fn spawn_voice(&mut self, velocity: f64, sample_rate: SampleRate) {
        if self.voices.is_empty() {
            return;
        }
        let vel = clamp(if velocity.is_finite() { velocity } else { 0.0 }, 0.0, 10.0);
        if vel <= 0.0 {
            return;
        }

        // Deterministic per-shot stochastic micro-variation via NodeRng.
        let r_p = self.rng.next_bipolar_f64();
        let r_t = self.rng.next_bipolar_f64();
        let r_f = self.rng.next_bipolar_f64();
        let r_lead = self.rng.next_bipolar_f64();
        let sv = self.params.shot_variance;
        let v_p = 1.0 + sv * r_p;
        let v_t = 1.0 + sv * 0.8 * r_t;
        let v_f = 1.0 + sv * 0.5 * r_f;
        let v_lead = 1.0 + sv * 0.4 * r_lead;

        let dt = sample_rate.inv_f64();
        let sr_f = sample_rate.as_f64();
        let min_rise_s = MIN_RISE_SAMPLES * dt;

        // Geometry-derived interior/intermediate ballistic scaling.
        let barrel_m = self.params.barrel_length_m;
        let caliber_mm = self.config.caliber_mm;
        let l_ratio = barrel_m / REF_BARREL_M;
        let cal_ratio = caliber_mm / REF_CALIBER_MM;

        // Shorter barrel -> less expansion -> higher uncorking pressure & harsher snap;
        // longer barrel -> fuller expansion -> lower uncorking pressure & longer positive phase.
        let p_eff_mpa = self.params.muzzle_pressure_mpa * pow(l_ratio, -0.42);
        let base_peak_pa = BASE_ON_AXIS_1M_PA
            * pow(cal_ratio, 1.05)
            * pow(p_eff_mpa / REF_PRESSURE_MPA, 0.65)
            * vel
            * v_p;

        let base_t_pos_s = clamp(
            0.00095
                * pow(cal_ratio, 0.75)
                * pow(l_ratio, 0.30)
                * pow(p_eff_mpa / REF_PRESSURE_MPA, 0.15)
                * v_t,
            0.00025,
            0.025,
        );
        let base_alpha = clamp(
            1.65 * pow(p_eff_mpa / REF_PRESSURE_MPA, 0.20) * pow(l_ratio, -0.15),
            0.70,
            4.5,
        );

        // (a) Precursor air-column shock ~0.3-0.7 ms ahead of main uncorking blast.
        let precursor_lead_s = clamp(
            (0.00030 + 0.00028 * (barrel_m / 0.5)) * v_lead,
            0.00030,
            0.00070,
        );
        let precursor_t_pos_s = clamp(0.00022 * pow(cal_ratio, 0.55), 0.00012, 0.0012);
        let precursor_rise_s = min_rise_s.max(32.0e-6);

        // Device mode & directivity.
        let device_code = round(clamp(self.params.muzzle_device, 0.0, 2.0)) as u8;
        let abs_az = fabs(self.params.azimuth_deg);
        let dir_gain = firearm_directivity(
            device_code,
            self.params.azimuth_deg,
            self.params.brake_port_redirect,
        );
        let az_rise_mult = 1.0 + 0.45 * (abs_az / 180.0);

        let mut voice = FirearmVoice::inactive();
        voice.active = true;
        voice.device_code = device_code;
        voice.precursor_lead_s = precursor_lead_s;
        voice.precursor_t_pos_s = precursor_t_pos_s;
        voice.precursor_rise_s = precursor_rise_s;
        voice.bore_length_m = barrel_m;
        voice.caliber_mm = caliber_mm;

        // Device-specific acoustic configuration.
        let is_suppressed = device_code == 2;
        match device_code {
            0 => {
                // Bare / A2 flash hider: Rankine-Hugoniot shock fronts stay razor-sharp across
                // calibers (larger bores lengthen positive phase `t_pos`, not a mushy rise time).
                voice.shock_peak_pa = base_peak_pa * dir_gain;
                voice.precursor_peak_pa = voice.shock_peak_pa * 0.055;
                voice.shock_rise_s = min_rise_s.max(clamp(
                    38.0e-6 * pow(cal_ratio, 0.05) * pow(l_ratio, 0.04) * az_rise_mult,
                    25.0e-6,
                    220.0e-6,
                ));
                voice.shock_t_pos_s = base_t_pos_s;
                voice.shock_alpha = base_alpha;
            }
            1 => {
                // Muzzle Brake: lateral/rearward concussion lobe + high-freq port-shear bark.
                // Swept tank/breacher brakes also project controlled rear-spill bite toward shooter.
                let r_brk = self.params.brake_port_redirect;
                let lobe = brake_lateral_lobe(abs_az);
                let rear_spill = smoothstep(105.0, 175.0, abs_az);
                let port_pres = (lobe + 0.20 * rear_spill).min(1.0);
                voice.shock_peak_pa = base_peak_pa * dir_gain;
                voice.precursor_peak_pa = voice.shock_peak_pa * 0.05;
                voice.shock_rise_s = min_rise_s.max(clamp(
                    32.0e-6
                        * pow(cal_ratio, 0.06)
                        * pow(l_ratio, 0.05)
                        * (1.0 - 0.20 * r_brk * port_pres),
                    22.0e-6,
                    180.0e-6,
                ));
                voice.shock_t_pos_s = base_t_pos_s * (1.0 - 0.10 * r_brk);
                voice.shock_alpha = clamp(base_alpha * (1.0 + 0.14 * r_brk), 0.70, 5.0);

                // Dual-chamber brake port micro-reflection & turbulent port shear burst.
                voice.brake_refl_pa = voice.shock_peak_pa * (0.24 * r_brk * port_pres);
                voice.brake_refl_delay_s = clamp(0.00011 * v_lead, 0.00008, 0.00018);

                voice.brake_shear_pa = base_peak_pa * r_brk * (0.28 + 0.72 * port_pres) * 0.34;
                voice.brake_shear_tau_s = clamp(0.0085 * pow(cal_ratio, 0.45), 0.005, 0.025);
                let shear_fc = clamp(
                    4400.0 * pow(cal_ratio, -0.28) * pow(l_ratio, -0.10) * v_f,
                    1800.0,
                    (sr_f * 0.32).min(7800.0),
                );
                voice
                    .brake_shear_svf
                    .set_params(SvfMode::BandPass, shear_fc, 1.15, 0.0, sample_rate);
            }
            _ => {
                // Suppressor: multi-stage baffle cascade + stateful O2 First-Round Pop + port pop
                let current_o2 = self.o2_fraction;
                self.o2_fraction =
                    O2_DEPLETED_FLOOR + (self.o2_fraction - O2_DEPLETED_FLOOR) * O2_SHOT_RETENTION;

                let excess_o2 = clamp(
                    (current_o2 - O2_DEPLETED_FLOOR) / (1.0 - O2_DEPLETED_FLOOR),
                    0.0,
                    1.0,
                );
                let frp_factor = excess_o2 * self.params.frp_intensity;

                let baffle_n = self.config.baffle_count;
                let baffle_eff = clamp(ln(1.0 + baffle_n as f64) / ln(8.0), 0.33, 1.24);
                let damp = self.params.suppressor_damping;

                // Coupled baffle attenuation: ~22-34 dB steady-state at default 7 baffles & damp 0.5-1.0
                // (combining static chamber loss + multi-stage low-pass transient smoothing).
                let base_atten_db = clamp(14.0 + 19.5 * damp * baffle_eff, 10.0, 40.0);
                let eff_atten_db = (base_atten_db - 8.2 * frp_factor).max(6.0);
                let supp_gain = db_to_lin(-eff_atten_db);

                voice.shock_peak_pa = base_peak_pa * dir_gain * supp_gain;
                voice.precursor_peak_pa = voice.shock_peak_pa * 0.04;

                let broaden = 1.0 + (1.4 + 2.2 * damp) * baffle_eff * (1.0 - 0.35 * frp_factor);
                voice.shock_rise_s = min_rise_s.max(clamp(120.0e-6 * broaden, 90.0e-6, 1.4e-3));
                voice.shock_t_pos_s =
                    clamp(base_t_pos_s * (1.35 + 1.15 * damp * baffle_eff), 0.0006, 0.045);
                voice.shock_alpha = clamp(base_alpha * 0.72, 0.50, 3.0);

                // Multi-stage coupled expansion-chamber 1-pole cascade (baffle_count stages).
                voice.baffle_count = baffle_n;
                let stage_fc = clamp(
                    lerp(6200.0, 1900.0, damp)
                        * (1.0 + 0.55 * frp_factor)
                        * pow((baffle_n as f64) / 7.0, 0.35),
                    800.0,
                    sr_f * 0.35,
                );
                voice.baffle_alpha = 1.0 - exp(-TAU * stage_fc * dt);

                // Secondary First-Round Pop flash ignition near front baffles.
                if frp_factor > 1.0e-4 {
                    voice.frp_pop_pa = voice.shock_peak_pa * (0.68 * frp_factor);
                    voice.frp_pop_t_pos_s = clamp(0.00062 * pow(cal_ratio, 0.50), 0.00028, 0.003);
                    voice.frp_pop_rise_s = min_rise_s.max(48.0e-6);
                }

                // Stretched pressurized turbulent gas bleed tail.
                voice.bleed_pa = voice.shock_peak_pa
                    * (0.48 + 0.42 * damp)
                    * (0.65 + 0.35 * self.params.gas_turbulence);
                voice.bleed_tau_s = clamp(
                    0.055 * (1.0 + 1.6 * damp * baffle_eff) * pow(cal_ratio, 0.45),
                    0.035,
                    0.28,
                );
                let bleed_fc = clamp(
                    2400.0 * (1.0 - 0.35 * damp) * v_f,
                    900.0,
                    (sr_f * 0.28).min(4500.0),
                );
                voice
                    .bleed_svf
                    .set_params(SvfMode::BandPass, bleed_fc, 0.85, 0.0, sample_rate);

                // Subtle high-Q metallic baffle-can micro-ping.
                voice.ping_pa = voice.shock_peak_pa * (0.09 + 0.06 * damp);
                voice.ping_tau_s = clamp(0.022 + 0.014 * damp, 0.012, 0.055);
                let ping_f1 = clamp(
                    3850.0 * pow(cal_ratio, -0.35) * pow(7.0 / (baffle_n as f64), 0.18) * v_f,
                    1400.0,
                    sr_f * 0.36,
                );
                let ping_f2 = clamp(ping_f1 * 1.64, 2200.0, sr_f * 0.41);
                voice
                    .ping_svf1
                    .set_params(SvfMode::BandPass, ping_f1, 28.0, 0.0, sample_rate);
                voice
                    .ping_svf2
                    .set_params(SvfMode::BandPass, ping_f2, 34.0, 0.0, sample_rate);

                // (e) Semi-auto ejection-port blowback pop (~2 ms post-ignition, rear shooter azimuth).
                voice.port_pop_delay_s =
                    precursor_lead_s + clamp(0.0020 * v_lead, 0.0016, 0.0025);
                voice.port_pop_hiss_tau_s = clamp(0.012 * pow(cal_ratio, 0.35), 0.007, 0.030);
                if self.params.port_pop_mix > 1.0e-6 {
                    let port_dir = ejection_port_directivity(self.params.azimuth_deg);
                    voice.port_pop_pa = base_peak_pa
                        * db_to_lin(-base_atten_db)
                        * port_dir
                        * self.params.port_pop_mix
                        * 0.72;
                    voice.port_pop_rise_s = min_rise_s.max(55.0e-6);
                    voice.port_pop_t_pos_s = clamp(0.00038 * pow(cal_ratio, 0.45), 0.00018, 0.002);
                    let port_fc = clamp(2350.0 * v_f, 1100.0, (sr_f * 0.30).min(4800.0));
                    voice
                        .port_pop_svf
                        .set_params(SvfMode::BandPass, port_fc, 1.15, 0.0, sample_rate);
                }
            }
        }

        // Propellant jet turbulence scaled physically with caliber & barrel length.
        // Larger caliber produces deeper low-end fireball rumble and lower jet shear frequencies
        // (preserving monotonic spectral centroid shift with caliber) while retaining strong
        // 1.8-9 kHz supersonic bark & crisp shock-front snap on big-bore calibers (12ga, .50 BMG).
        voice.gas_amp_pa = voice.shock_peak_pa * self.params.gas_turbulence * 0.36;
        let scale_ref = clamp(pow(base_t_pos_s / 0.0010, 0.55), 0.45, 8.0);
        let crack_fc = clamp(
            3400.0 * pow(cal_ratio, -0.18) * pow(l_ratio, -0.08) * v_f,
            900.0,
            (sr_f * 0.25).min(5600.0),
        );
        let body_fc = clamp(
            560.0 * pow(cal_ratio, -0.48) * pow(l_ratio, -0.12) * v_f,
            85.0,
            (sr_f * 0.20).min(1100.0),
        );
        let rumble_fc = clamp(155.0 * pow(cal_ratio, -0.35), 42.0, 260.0);

        voice.crack_weight = clamp(0.74 * pow(cal_ratio, 0.45), 0.55, 1.55);
        voice.body_weight = clamp(0.92 * pow(cal_ratio, 0.08), 0.70, 1.35);
        voice.rumble_weight =
            clamp(0.95 * pow(cal_ratio, 0.16) * pow(155.0 / rumble_fc, 0.25), 0.65, 1.85);

        voice
            .crack_svf
            .set_params(SvfMode::BandPass, crack_fc, 0.78, 0.0, sample_rate);
        voice
            .body_svf
            .set_params(SvfMode::BandPass, body_fc, 0.88, 0.0, sample_rate);
        voice
            .rumble_svf
            .set_params(SvfMode::LowPass, rumble_fc, 0.75, 0.0, sample_rate);

        let snap_hi = sr_f * 0.36;
        let snap_fc = clamp(
            9800.0 * pow(cal_ratio, -0.42) * v_f,
            (4200.0_f64).min(snap_hi),
            snap_hi,
        );
        let snap_q = clamp(0.72 * pow(cal_ratio, -0.18), 0.48, 0.85);
        voice
            .snap_svf
            .set_params(SvfMode::BandPass, snap_fc, snap_q, 0.0, sample_rate);
        voice.snap_tau_s = clamp(
            0.0018 * scale_ref * pow(cal_ratio.max(1.0), 0.25),
            0.0010,
            0.012,
        );
        let base_snap_weight = clamp(1.60 * pow(cal_ratio, 0.32), 0.90, 2.60);
        voice.snap_weight = match device_code {
            0 => base_snap_weight,
            1 => {
                let r_brk = self.params.brake_port_redirect;
                let lobe = brake_lateral_lobe(abs_az);
                let rear_spill = smoothstep(105.0, 175.0, abs_az);
                let port_pres = (lobe + 0.20 * rear_spill).min(1.0);
                base_snap_weight * (1.0 + 0.20 * r_brk * port_pres)
            }
            _ => base_snap_weight * (1.0 - 0.90 * self.params.suppressor_damping),
        };

        voice.crack_tau_s = clamp(0.0028 * scale_ref, 0.0018, 0.032);
        voice.body_tau_s = clamp(0.0085 * scale_ref, 0.0045, 0.085);
        voice.rumble_tau_s = clamp(0.019 * scale_ref, 0.009, 0.160);

        let pre_lp_hi = sr_f * 0.38;
        let pre_lp_fc = clamp(17_000.0, (4000.0_f64).min(pre_lp_hi), pre_lp_hi);
        voice.plume_lp_coeff = 1.0 - exp(-TAU * pre_lp_fc * dt);

        // (c) Cooling hot-gas quarter-wave barrel tube resonator (damped open-end radiation loss).
        voice.bore_amp_pa = voice.shock_peak_pa * self.params.bore_resonance_mix * 0.13;
        voice.bore_c_hot = clamp(
            720.0 + 80.0 * pow(p_eff_mpa / REF_PRESSURE_MPA, 0.25),
            680.0,
            880.0,
        ) * v_f;
        voice.bore_c_cool = 355.0;
        voice.bore_cool_tau_s = clamp(
            0.0055 * pow(l_ratio, 0.70) * if is_suppressed { 1.45 } else { 1.0 },
            0.003,
            0.025,
        );
        voice.bore_env_tau_s = clamp(
            0.0065 * pow(l_ratio, 0.55) * pow(cal_ratio, 0.25),
            0.0035,
            0.030,
        );
        let f1_init = bore_fundamental_hz(barrel_m, caliber_mm, voice.bore_c_hot);
        let sr_max = sr_f * 0.42;
        for (idx, q) in BORE_MODE_QS.iter().enumerate() {
            let harm = (2 * idx + 1) as f64;
            let fc = clamp(f1_init * harm, 40.0, sr_max);
            voice.bore_svf[idx].set_params(SvfMode::BandPass, fc, *q, 0.0, sample_rate);
        }

        // Select first inactive voice, or steal the oldest active voice.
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
        self.voices[slot] = voice;
    }
}

impl DspNode for FirearmBlast {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &FIREARM_BLAST_DESCRIPTOR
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
        self.o2_fraction = 1.0;
        self.o2_recover_alpha = 1.0 - exp(-ctx.sample_rate.inv_f64() / O2_RECOVERY_TAU_S);
        self.voices = vec![FirearmVoice::inactive(); FIREARM_BLAST_MAX_VOICES];
        self.rng_seed =
            NodeRng::derive_seed(ctx.global_seed, "node", &ctx.node_id, ctx.variation_index);
        self.rng = NodeRng::from_seed(self.rng_seed);
        Ok(())
    }

    fn reset(&mut self) {
        for v in self.voices.iter_mut() {
            *v = FirearmVoice::inactive();
        }
        self.o2_fraction = 1.0;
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
                node: FIREARM_BLAST_DESCRIPTOR.type_name,
            })?;
        if out.len() < frames {
            return Err(DspError::PortMismatch {
                node: FIREARM_BLAST_DESCRIPTOR.type_name,
            });
        }

        let dt = ctx.sample_rate.inv_f64();
        let o2_alpha = self.o2_recover_alpha;
        let has_events = !ctx.events.is_empty();

        for (sample_idx, out_sample) in out[..frames].iter_mut().enumerate() {
            // Exponential atmospheric oxygen recovery during silence (tau = 15 s).
            if self.o2_fraction < 1.0 {
                self.o2_fraction = clamp(
                    self.o2_fraction + (1.0 - self.o2_fraction) * o2_alpha,
                    O2_DEPLETED_FLOOR,
                    1.0,
                );
            }

            if has_events {
                for ev in ctx.events.iter() {
                    if ev.sample_offset == sample_idx {
                        if ev.payload.tag == 1 {
                            // Tag 1: silent Cold Bore / Purge O2 reset without spawning a blast voice.
                            self.o2_fraction = 1.0;
                        } else if ev.payload.tag == 0 {
                            self.spawn_voice(ev.payload.velocity, ctx.sample_rate);
                        }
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
            "barrel_length_m" => Some(0),
            "muzzle_pressure_mpa" => Some(1),
            "muzzle_device" => Some(2),
            "azimuth_deg" => Some(3),
            "brake_port_redirect" => Some(4),
            "suppressor_damping" => Some(5),
            "frp_intensity" => Some(6),
            "port_pop_mix" => Some(7),
            "bore_resonance_mix" => Some(8),
            "gas_turbulence" => Some(9),
            "shot_variance" => Some(10),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        let meta = FIREARM_BLAST_PARAMS
            .get(id)
            .ok_or(DspError::UnknownParam("unknown FirearmBlast param id"))?;
        let valid = meta.validate(value)?;
        match id {
            0 => self.params.barrel_length_m = valid,
            1 => self.params.muzzle_pressure_mpa = valid,
            2 => self.params.muzzle_device = valid,
            3 => self.params.azimuth_deg = valid,
            4 => self.params.brake_port_redirect = valid,
            5 => self.params.suppressor_damping = valid,
            6 => self.params.frp_intensity = valid,
            7 => self.params.port_pop_mix = valid,
            8 => self.params.bore_resonance_mix = valid,
            9 => self.params.gas_turbulence = valid,
            10 => self.params.shot_variance = valid,
            _ => return Err(DspError::UnknownParam("unknown FirearmBlast param id")),
        }
        Ok(())
    }
}
