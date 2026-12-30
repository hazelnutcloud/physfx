//! 1D digital waveguide combustion piston engine synthesizer (`PistonEngine1D`).
//!
//! Executes in `f64` inside a localized polyphase half-band [`Oversampler`] substep loop
//! (default `X4`, reporting exact PDC latency via [`DspNode::latency_samples`]) and implements
//! [`PeriodicSource`] (`fundamental_period_s() == Some(30.0 * cycle_strokes / rpm)`):
//! - `120.0 / rpm` for 4-stroke engines (`cycle_strokes == 4`, 720° cycle),
//! - `60.0 / rpm` for 2-stroke engines (`cycle_strokes == 2`, 360° cycle).
//!
//! Synthesizes six coupled physical acoustic subsystems in calibrated Pascals (`PressurePa`):
//! 1. **Hot-gas exhaust speed of sound** $c(T) = \sqrt{1.33 \cdot 287.0 \cdot T}$
//!    (~570 m/s at 850 K, ~618 m/s at 1000 K) driving dynamic fractional waveguide delays
//!    and Helmholtz chamber tuning.
//! 2. **Crankshaft kinematics & combustion blowdown impulses:** smooth band-limited asymmetric
//!    blowdown waves across each cylinder's exhaust valve window scaled by per-cylinder
//!    displacement, `throttle`, and `load`, with crossplane V8 bank scavenging asymmetry,
//!    exhaust-port nonlinear steepening, and subtle deterministic `NodeRng` cycle-to-cycle
//!    combustion energy jitter.
//! 3. **1D Digital Waveguide Exhaust Manifold with strictly passive Kelly-Lochbaum / Wave Digital
//!    scattering junctions ($|\Gamma| \le 1$):** bidirectional primary header runners per cylinder
//!    meeting at an energy-conserving $N$-to-$1$ collector junction feeding a tailpipe waveguide
//!    with passive thermo-viscous cylinder-end and Levine-Schwinger open-end radiation boundaries.
//! 4. **Helmholtz Muffler Chambers (`muffler_volumes_l[]`):** up to 4 cascaded expansion/Helmholtz
//!    chambers with temperature-tracking shunt attenuation $f_H \propto c_{\text{gas}} / \sqrt{V}$
//!    and passive low-pass chamber damping controlled by `muffler_damping`.
//! 5. **Intake Induction (`intake_mix`) & Mechanical Valvetrain (`mech_mix`):** intake-stroke
//!    pulses exciting an ambient-air Helmholtz plenum + throttle-body airflow hiss, paired with
//!    valve-event cam/tappet resonant micro-impulses and timing/gear whine.
//! 6. **Off-Throttle Overrun Pops (`overrun_pops`):** deceleration / closed-throttle high-RPM
//!    afterfire detector injecting stochastic band-limited unburned-fuel explosion pulses directly
//!    into the collector waveguide so pops naturally resonate through the tailpipe and muffler.

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use physfx_core::dsp::{DelayLine64, SvfMode, ZdfSvf, validate_block_finite};
use physfx_core::math::{
    PI, TAU, ceil, clamp, cos, exp, floor, flush_denormal_f64, lerp, pow, sin, sqrt, tanh,
};
use physfx_core::prelude::{
    AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, NodeRng, OnePoleSmoother,
    OversampleFactor, Oversampler, PeriodicSource, PortDirection, PortSpec, PortType,
    PrepareContext, ProcessContext, SampleRate, SignalDomain,
};

use crate::{ParamMeta, serde_oversample};

/// Minimum and maximum configurable cylinder counts.
pub const MIN_CYLINDERS: usize = 1;
pub const MAX_CYLINDERS: usize = 16;

/// Maximum number of cascaded Helmholtz muffler chambers.
pub const MAX_MUFFLER_CHAMBERS: usize = 4;

/// Physical bounds for engine displacement in cubic centimeters.
pub const MIN_DISPLACEMENT_CC: f64 = 50.0;
pub const MAX_DISPLACEMENT_CC: f64 = 25_000.0;

/// Physical bounds for primary exhaust header runner lengths in meters.
pub const MIN_HEADER_LENGTH_M: f64 = 0.05;
pub const MAX_HEADER_LENGTH_M: f64 = 5.0;

/// Physical bounds for Helmholtz muffler chamber volumes in liters.
pub const MIN_MUFFLER_VOLUME_L: f64 = 0.2;
pub const MAX_MUFFLER_VOLUME_L: f64 = 100.0;

/// Exhaust gas specific heat ratio ($\gamma \approx 1.33$ for hot combustion products).
const EXHAUST_GAMMA: f64 = 1.33;

/// Specific gas constant for hot exhaust gas ($R \approx 287.0\text{ J/(kg}\cdot\text{K)}$).
const EXHAUST_GAS_R: f64 = 287.0;

/// Minimum/maximum exhaust gas temperature bounds in Kelvin.
const MIN_EXHAUST_TEMP_K: f64 = 350.0;
const MAX_EXHAUST_TEMP_K: f64 = 1_400.0;

/// Control-rate substep stride for updating SVF filter coefficients cleanly without zipper noise.
const COEFF_UPDATE_STRIDE: usize = 16;

/// Canonical crossplane V8 (firing order 1-8-4-3-6-5-7-2) left/right bank assignment
/// mapped in firing-order sequence (`0, 90, 180, 270, 360, 450, 540, 630` deg).
/// Bank L (`true`): `{0, 3, 5, 6}` (0°, 270°, 450°, 540° -> gaps 180°, 270°, 180°, 90°).
/// Bank R (`false`): `{1, 2, 4, 7}` (90°, 180°, 360°, 630° -> gaps 180°, 90°, 180°, 270°).
const V8_CROSSPLANE_BANK_L: [bool; 8] = [true, false, false, true, false, true, true, false];

/// Default realistic primary header runner lengths (m) for a crossplane V8 (in `0.48..=0.72 m`):
/// Bank L runs slightly shorter (`0.49..0.56 m`) and Bank R runs slightly longer (`0.63..0.71 m`).
const V8_DEFAULT_HEADER_LENGTHS_M: [f64; 8] = [0.49, 0.63, 0.67, 0.53, 0.71, 0.56, 0.51, 0.65];

/// Computes the ideal hot exhaust gas speed of sound in m/s:
/// $c(T) = \sqrt{1.33 \cdot 287.0 \cdot \text{clamp}(T, 350, 1400)}$.
///
/// Yields ~569.6 m/s at 850 K and ~617.8 m/s at 1000 K.
#[inline]
pub fn exhaust_speed_of_sound_mps(exhaust_temp_k: f64) -> f64 {
    let t_k = if exhaust_temp_k.is_finite() {
        clamp(exhaust_temp_k, MIN_EXHAUST_TEMP_K, MAX_EXHAUST_TEMP_K)
    } else {
        850.0
    };
    sqrt(EXHAUST_GAMMA * EXHAUST_GAS_R * t_k)
}

/// Computes the nominal physical Helmholtz chamber resonance frequency $f_H(V_L, T)$ in Hz
/// scaling linearly with `exhaust_speed_of_sound_mps(exhaust_temp_k)` and inversely with
/// $\sqrt{V_L}$.
#[inline]
pub fn helmholtz_chamber_freq_hz(volume_l: f64, exhaust_temp_k: f64) -> f64 {
    let v_m3 = clamp(volume_l, MIN_MUFFLER_VOLUME_L, MAX_MUFFLER_VOLUME_L) * 1.0e-3;
    let c_gas = exhaust_speed_of_sound_mps(exhaust_temp_k);
    // Typical automotive muffler baffle neck ratio S / l_eff ~= 0.032 m (55 mm pipe, 75 mm eff neck).
    const NECK_AREA_OVER_LEN_M: f64 = 0.032;
    (c_gas / TAU) * sqrt(NECK_AREA_OVER_LEN_M / v_m3)
}

fn default_cycle_strokes() -> u8 {
    4
}

fn default_cylinders() -> usize {
    8
}

fn default_displacement_cc() -> f64 {
    5_000.0
}

fn default_muffler_volumes_l() -> Vec<f64> {
    vec![6.0, 10.0]
}

fn default_oversample_x4() -> OversampleFactor {
    OversampleFactor::X4
}

/// Init-time structural configuration for [`PistonEngine1D`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PistonEngine1DConfig {
    /// Engine operating cycle (`2` for 2-stroke 360° cycle, `4` for 4-stroke 720° cycle; default `4`).
    #[serde(default = "default_cycle_strokes")]
    pub cycle_strokes: u8,
    /// Number of cylinders (`1..=16`, default `8`).
    #[serde(default = "default_cylinders")]
    pub cylinders: usize,
    /// Optional per-cylinder combustion/exhaust firing angles in degrees across `0.0..cycle_deg`.
    /// When empty, canonical firing angles are auto-generated for `cylinders` and `cycle_strokes`.
    #[serde(default)]
    pub firing_angles_deg: Vec<f64>,
    /// Total engine swept displacement in cubic centimeters (`50.0..=25000.0`, default `5000.0`).
    #[serde(default = "default_displacement_cc")]
    pub displacement_cc: f64,
    /// Optional per-cylinder primary exhaust header runner lengths in meters (`0.05..=5.0`).
    /// When empty, realistic primary runner lengths in `0.48..=0.72 m` are auto-generated.
    #[serde(default)]
    pub header_lengths_m: Vec<f64>,
    /// Cascaded Helmholtz muffler chamber volumes in liters (`len <= 4`, each in `0.2..=100.0`;
    /// default `[6.0, 10.0]`, empty = straight pipe).
    #[serde(default = "default_muffler_volumes_l")]
    pub muffler_volumes_l: Vec<f64>,
    /// Localized substep oversampling factor (`1`, `2`, `4`, `8`, or `"X1"`..`"X8"`, default `X4`).
    #[serde(default = "default_oversample_x4", with = "serde_oversample")]
    pub oversample_factor: OversampleFactor,
}

impl Default for PistonEngine1DConfig {
    fn default() -> Self {
        Self {
            cycle_strokes: default_cycle_strokes(),
            cylinders: default_cylinders(),
            firing_angles_deg: Vec::new(),
            displacement_cc: default_displacement_cc(),
            header_lengths_m: Vec::new(),
            muffler_volumes_l: default_muffler_volumes_l(),
            oversample_factor: default_oversample_x4(),
        }
    }
}

impl PistonEngine1DConfig {
    /// Returns the full thermodynamic cycle angle in degrees (`720.0` for 4-stroke, `360.0` for 2-stroke).
    #[inline]
    pub fn cycle_deg(&self) -> f64 {
        360.0 * ((self.cycle_strokes as f64) * 0.5)
    }

    /// Validates all structural bounds and array length invariants.
    pub fn validate(&self) -> Result<(), DspError> {
        if self.cycle_strokes != 2 && self.cycle_strokes != 4 {
            return Err(DspError::InvalidConfig("cycle_strokes must be 2 or 4"));
        }
        if self.cylinders < MIN_CYLINDERS || self.cylinders > MAX_CYLINDERS {
            return Err(DspError::InvalidConfig("cylinders must be in 1..=16"));
        }
        let cycle_deg = self.cycle_deg();
        if !self.firing_angles_deg.is_empty() {
            if self.firing_angles_deg.len() != self.cylinders {
                return Err(DspError::InvalidConfig(
                    "firing_angles_deg length must match cylinders",
                ));
            }
            for &ang in &self.firing_angles_deg {
                if !ang.is_finite() || ang < 0.0 || ang >= cycle_deg {
                    return Err(DspError::InvalidConfig(
                        "firing_angles_deg entries must be finite and in 0.0..cycle_deg",
                    ));
                }
            }
        }
        if !self.displacement_cc.is_finite()
            || self.displacement_cc < MIN_DISPLACEMENT_CC
            || self.displacement_cc > MAX_DISPLACEMENT_CC
        {
            return Err(DspError::InvalidConfig(
                "displacement_cc must be finite and in 50.0..=25000.0",
            ));
        }
        if !self.header_lengths_m.is_empty() {
            if self.header_lengths_m.len() != self.cylinders {
                return Err(DspError::InvalidConfig(
                    "header_lengths_m length must match cylinders",
                ));
            }
            for &len in &self.header_lengths_m {
                if !len.is_finite() || len < MIN_HEADER_LENGTH_M || len > MAX_HEADER_LENGTH_M {
                    return Err(DspError::InvalidConfig(
                        "header_lengths_m entries must be finite and in 0.05..=5.0",
                    ));
                }
            }
        }
        if self.muffler_volumes_l.len() > MAX_MUFFLER_CHAMBERS {
            return Err(DspError::InvalidConfig(
                "muffler_volumes_l length must be <= 4",
            ));
        }
        for &vol in &self.muffler_volumes_l {
            if !vol.is_finite() || vol < MIN_MUFFLER_VOLUME_L || vol > MAX_MUFFLER_VOLUME_L {
                return Err(DspError::InvalidConfig(
                    "muffler_volumes_l entries must be finite and in 0.2..=100.0",
                ));
            }
        }
        Ok(())
    }

    /// Resolves explicit or canonical auto-generated firing angles in `0.0..cycle_deg`.
    pub fn resolved_firing_angles_deg(&self) -> Vec<f64> {
        if !self.firing_angles_deg.is_empty() {
            return self.firing_angles_deg.clone();
        }
        let n = self.cylinders.clamp(MIN_CYLINDERS, MAX_CYLINDERS);
        let cycle_deg = self.cycle_deg();
        let step = cycle_deg / (n as f64);
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            out.push((k as f64) * step);
        }
        out
    }

    /// Resolves explicit or auto-generated realistic primary header runner lengths in meters.
    pub fn resolved_header_lengths_m(&self) -> Vec<f64> {
        if !self.header_lengths_m.is_empty() {
            return self.header_lengths_m.clone();
        }
        let n = self.cylinders.clamp(MIN_CYLINDERS, MAX_CYLINDERS);
        if n == 8 && self.cycle_strokes == 4 {
            return V8_DEFAULT_HEADER_LENGTHS_M.to_vec();
        }
        if n == 1 {
            return vec![0.60];
        }
        let mut out = Vec::with_capacity(n);
        let denom = (n - 1) as f64;
        for i in 0..n {
            let frac = (i as f64) / denom;
            // Deterministic slight front-to-rear & bank stagger strictly within 0.48..=0.72 m.
            let stagger = if i.is_multiple_of(2) { -0.02 } else { 0.02 };
            let len = clamp(0.51 + 0.18 * frac + stagger, 0.48, 0.72);
            out.push(len);
        }
        out
    }
}

/// Runtime modulatable parameters for [`PistonEngine1D`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PistonEngine1DParams {
    /// Crankshaft rotational speed in RPM (`400.0..=20000.0`, default `1200.0`).
    pub rpm: f64,
    /// Throttle plate opening (`0.0..=1.0`, default `0.35`).
    pub throttle: f64,
    /// Engine mechanical torque load (`0.0..=1.0`, default `0.30`).
    pub load: f64,
    /// Exhaust gas temperature in Kelvin (`350.0..=1400.0`, default `850.0`).
    pub exhaust_temp_k: f64,
    /// Helmholtz muffler acoustic damping (`0.05..=1.0`, default `0.45`).
    pub muffler_damping: f64,
    /// Intake plenum induction & throttle-body airflow mix (`0.0..=1.0`, default `0.30`).
    pub intake_mix: f64,
    /// Valvetrain / cam / timing gear mechanical noise mix (`0.0..=1.0`, default `0.20`).
    pub mech_mix: f64,
    /// Off-throttle deceleration exhaust afterfire overrun pop intensity (`0.0..=1.0`, default `0.25`).
    pub overrun_pops: f64,
}

impl Default for PistonEngine1DParams {
    fn default() -> Self {
        Self {
            rpm: 1_200.0,
            throttle: 0.35,
            load: 0.30,
            exhaust_temp_k: 850.0,
            muffler_damping: 0.45,
            intake_mix: 0.30,
            mech_mix: 0.20,
            overrun_pops: 0.25,
        }
    }
}

impl PistonEngine1DParams {
    pub fn validate(&self) -> Result<(), DspError> {
        PISTON_ENGINE_1D_PARAMS[0].validate(self.rpm)?;
        PISTON_ENGINE_1D_PARAMS[1].validate(self.throttle)?;
        PISTON_ENGINE_1D_PARAMS[2].validate(self.load)?;
        PISTON_ENGINE_1D_PARAMS[3].validate(self.exhaust_temp_k)?;
        PISTON_ENGINE_1D_PARAMS[4].validate(self.muffler_damping)?;
        PISTON_ENGINE_1D_PARAMS[5].validate(self.intake_mix)?;
        PISTON_ENGINE_1D_PARAMS[6].validate(self.mech_mix)?;
        PISTON_ENGINE_1D_PARAMS[7].validate(self.overrun_pops)?;
        Ok(())
    }
}

/// Physical parameter metadata table for [`PistonEngine1D`].
pub static PISTON_ENGINE_1D_PARAMS: [ParamMeta; 8] = [
    ParamMeta {
        id: 0,
        name: "rpm",
        default: 1_200.0,
        min: 400.0,
        max: 20_000.0,
        unit: "rpm",
        description: "Crankshaft rotational speed governing firing order frequency and PeriodicSource cycle period.",
    },
    ParamMeta {
        id: 1,
        name: "throttle",
        default: 0.35,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Throttle opening scaling combustion blowdown pressure, intake plenum growl, and overrun detection.",
    },
    ParamMeta {
        id: 2,
        name: "load",
        default: 0.30,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Engine torque load deepening exhaust blowdown impulse strength and port wave steepening.",
    },
    ParamMeta {
        id: 3,
        name: "exhaust_temp_k",
        default: 850.0,
        min: 350.0,
        max: 1_400.0,
        unit: "K",
        description: "Hot exhaust gas temperature governing acoustic wave speed c(T) and waveguide/Helmholtz resonance tuning.",
    },
    ParamMeta {
        id: 4,
        name: "muffler_damping",
        default: 0.45,
        min: 0.05,
        max: 1.0,
        unit: "dimensionless",
        description: "Acoustic damping and high-frequency absorption across the cascaded Helmholtz muffler chambers.",
    },
    ParamMeta {
        id: 5,
        name: "intake_mix",
        default: 0.30,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Mix level of the Helmholtz intake induction plenum and throttle-body broadband airflow hiss.",
    },
    ParamMeta {
        id: 6,
        name: "mech_mix",
        default: 0.20,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Mix level of valvetrain cam/tappet metallic micro-impulses and timing/gear whine.",
    },
    ParamMeta {
        id: 7,
        name: "overrun_pops",
        default: 0.25,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Intensity of stochastic off-throttle deceleration exhaust afterfire pops injected into the collector.",
    },
];

static PISTON_ENGINE_1D_PORTS: [PortSpec; 1] = [PortSpec {
    name: "out",
    port_type: PortType::AudioMono,
    direction: PortDirection::Output,
    domain: SignalDomain::PressurePa,
}];

/// Static node descriptor for [`PistonEngine1D`].
pub static PISTON_ENGINE_1D_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "PistonEngine1D",
    category: NodeCategory::EnginesRotors,
    summary: "Oversampled 1D digital waveguide combustion piston engine with passive Kelly-Lochbaum exhaust manifold junctions, hot-gas wave speed c(T), Helmholtz muffler chambers, intake induction, valvetrain mechanics, and off-throttle overrun pops in calibrated Pascals.",
    ports: &PISTON_ENGINE_1D_PORTS,
};

/// Smooth cubic Hermite ramp on `[edge0, edge1]`.
#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let u = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Smooth anti-aliasing gain rolloff reaching strictly `0.0` at `0.46 * sr`.
#[inline]
fn nyquist_fade(freq_hz: f64, sr: f64) -> f64 {
    let f_lo = sr * 0.40;
    let f_hi = sr * 0.46;
    if freq_hz <= 0.0 || freq_hz >= f_hi {
        0.0
    } else if freq_hz <= f_lo {
        1.0
    } else {
        let u = (f_hi - freq_hz) / (f_hi - f_lo);
        u * u * (3.0 - 2.0 * u)
    }
}

/// Per-cylinder primary exhaust runner waveguide and kinematic state (zero-alloc after `prepare`).
#[derive(Clone, Debug)]
struct CylinderRunner {
    firing_angle_deg: f64,
    intake_angle_deg: f64,
    length_m: f64,
    admittance: f64,
    scav_gain: f64,
    wall_atten: f64,
    fwd: DelayLine64,
    bwd: DelayLine64,
    cyl_lp_state: f64,
    /// Previous wrapped angle from firing angle (used to detect exact cycle crossings).
    prev_phi_deg: f64,
    /// Previous wrapped angle from intake angle (for valve-event clicks).
    prev_intake_phi_deg: f64,
    /// Deterministic per-cycle combustion energy jitter factor (~0.90..1.10).
    cycle_jitter: f64,
    /// Subtle per-cycle EVO timing micro-jitter in crank degrees.
    evo_jitter_deg: f64,
    /// Remaining cylinder blowdown pressure state (decays smoothly as exhaust valve opens).
    blowdown_pressure: f64,
}

impl CylinderRunner {
    fn new(
        firing_angle_deg: f64,
        cycle_deg: f64,
        length_m: f64,
        admittance: f64,
        scav_gain: f64,
        max_delay_samples: usize,
    ) -> Self {
        let mut intake_angle_deg = firing_angle_deg + 0.5 * cycle_deg;
        if intake_angle_deg >= cycle_deg {
            intake_angle_deg -= cycle_deg;
        }
        // Strictly passive thermo-viscous pipe wall attenuation per transit (0.94..0.996).
        let wall_atten = clamp(exp(-0.014 * length_m), 0.90, 0.996);
        let init_phi = if firing_angle_deg <= 1.0e-9 {
            cycle_deg
        } else {
            cycle_deg - firing_angle_deg
        };
        let init_intake_phi = if intake_angle_deg <= 1.0e-9 {
            cycle_deg
        } else {
            cycle_deg - intake_angle_deg
        };
        Self {
            firing_angle_deg,
            intake_angle_deg,
            length_m,
            admittance,
            scav_gain,
            wall_atten,
            fwd: DelayLine64::new(max_delay_samples),
            bwd: DelayLine64::new(max_delay_samples),
            cyl_lp_state: 0.0,
            prev_phi_deg: init_phi,
            prev_intake_phi_deg: init_intake_phi,
            cycle_jitter: 1.0,
            evo_jitter_deg: 0.0,
            blowdown_pressure: 0.0,
        }
    }

    fn reset(&mut self, cycle_deg: f64) {
        self.fwd.reset();
        self.bwd.reset();
        self.cyl_lp_state = 0.0;
        self.prev_phi_deg = if self.firing_angle_deg <= 1.0e-9 {
            cycle_deg
        } else {
            cycle_deg - self.firing_angle_deg
        };
        self.prev_intake_phi_deg = if self.intake_angle_deg <= 1.0e-9 {
            cycle_deg
        } else {
            cycle_deg - self.intake_angle_deg
        };
        self.cycle_jitter = 1.0;
        self.evo_jitter_deg = 0.0;
        self.blowdown_pressure = 0.0;
    }
}

/// Passive Helmholtz / expansion muffler chamber stage (shunt notch + expansion LP).
#[derive(Clone, Copy, Debug)]
struct MufflerChamber {
    volume_l: f64,
    shunt_dip: ZdfSvf,
    expansion_lp: ZdfSvf,
}

impl MufflerChamber {
    fn new(volume_l: f64) -> Self {
        Self {
            volume_l,
            shunt_dip: ZdfSvf::new(),
            expansion_lp: ZdfSvf::new(),
        }
    }

    fn reset(&mut self) {
        self.shunt_dip.reset();
        self.expansion_lp.reset();
    }

    fn update_coeffs(&mut self, temp_k: f64, muffler_damping: f64, sub_sr: SampleRate) {
        let sr = sub_sr.as_f64();
        let nyq_safe = sr * 0.42;
        let c_gas = exhaust_speed_of_sound_mps(temp_k);
        let f_h = clamp(
            helmholtz_chamber_freq_hz(self.volume_l, temp_k),
            35.0,
            nyq_safe * 0.85,
        );
        // Strictly passive shunt attenuation dip (gain_db <= 0.0 => |H(w)| <= 1.0 everywhere).
        let dip_db = -lerp(1.5, 7.5, muffler_damping);
        let dip_q = lerp(3.2, 2.2, muffler_damping);
        self.shunt_dip
            .set_params(SvfMode::Peak, f_h, dip_q, dip_db, sub_sr);

        // Passive Butterworth expansion/packing lowpass scaling with c_gas / sqrt(V) and
        // exponential acoustic damping: preserves throaty 200..1400 Hz exhaust growl while
        // rolling off harsh upper buzz cleanly as muffler_damping rises.
        let vol_scale = sqrt(self.volume_l);
        let damp_factor = 2.25 * pow(0.15, muffler_damping);
        let f_lp = clamp(
            (c_gas * 6.0 / vol_scale) * damp_factor,
            240.0,
            nyq_safe * 0.88,
        );
        self.expansion_lp
            .set_params(SvfMode::LowPass, f_lp, 0.707, 0.0, sub_sr);
    }

    #[inline]
    fn process_sample(&mut self, x: f64) -> f64 {
        let notched = self.shunt_dip.process_sample(x);
        self.expansion_lp.process_sample(notched)
    }
}

/// Inner `f64` substep core owned by [`PistonEngine1D`] so [`Oversampler::process_block`]
/// borrows cleanly with strictly zero heap allocations.
#[derive(Clone, Debug)]
struct PistonEngineCore {
    cycle_strokes: u8,
    cycle_deg: f64,
    cylinders: usize,
    displacement_cc: f64,
    substep_rate: SampleRate,
    base_sr: f64,
    // Pre-allocated waveguide manifold state
    runners: Vec<CylinderRunner>,
    col_fwd: DelayLine64,
    col_bwd: DelayLine64,
    collector_length_m: f64,
    collector_admittance: f64,
    inv_y_total: f64,
    col_wall_atten: f64,
    // Passive boundary low-pass states & coefficients
    cyl_lp_alpha: f64,
    tail_rad_state: f64,
    tail_rad_alpha: f64,
    // Passive straight-pipe fallback high-frequency ceiling + gentle DC blocker
    straight_pipe_lp: ZdfSvf,
    // Deep engine-block & chassis/exhaust body resonance filters (~95..220 Hz chest muscle)
    block_lp1: f64,
    block_lp2: f64,
    block_lp_alpha: f64,
    rush_bp: ZdfSvf,
    rush_gain: f64,
    body_bp: ZdfSvf,
    exhaust_warm_lp: ZdfSvf,
    // Subtle slow thermal wave-speed drift (keeps waveguide comb alive without breaking loops)
    thermal_drift: f64,
    thermal_drift_coeff: f64,
    dc_x1: f64,
    dc_y1: f64,
    dc_r: f64,
    // Cascaded Helmholtz muffler chambers (0..=4)
    mufflers: Vec<MufflerChamber>,
    // Crankshaft kinematics
    crank_deg: f64,
    substep_counter: usize,
    // Intake induction plenum & throttle-body airflow filters
    intake_plenum_bp: ZdfSvf,
    intake_plenum_lp: ZdfSvf,
    intake_hiss_bp: ZdfSvf,
    intake_hiss_gain: f64,
    // Valvetrain / mechanical cam-tappet resonators & timing-gear whine
    mech_mode1_bp: ZdfSvf,
    mech_mode2_bp: ZdfSvf,
    mech_rustle_hp: ZdfSvf,
    gear_phase: f64,
    // Off-throttle overrun afterfire detector & realistic clustered crackle+whump pop state
    fuel_film: f64,
    prev_throttle: f64,
    throttle_drop_env: f64,
    pop_countdown_s: f64,
    pop_cluster_rem: u8,
    pop_active: bool,
    pop_age_s: f64,
    pop_dur_s: f64,
    pop_amp_pa: f64,
    pop_whump_hz: f64,
    pop_crack_bp: ZdfSvf,
    pop_duck_env: f64,
    // Substep-rate parameter smoothers
    rpm_sm: OnePoleSmoother,
    throttle_sm: OnePoleSmoother,
    load_sm: OnePoleSmoother,
    temp_sm: OnePoleSmoother,
    muffler_damp_sm: OnePoleSmoother,
    intake_mix_sm: OnePoleSmoother,
    mech_mix_sm: OnePoleSmoother,
    overrun_pops_sm: OnePoleSmoother,
    // Deterministic PRNG
    rng_seed: [u8; 32],
    rng: NodeRng,
}

impl PistonEngineCore {
    fn new(config: &PistonEngine1DConfig, params: &PistonEngine1DParams) -> Self {
        let sub_sr = SampleRate::HZ_48000;
        Self {
            cycle_strokes: config.cycle_strokes,
            cycle_deg: config.cycle_deg(),
            cylinders: config.cylinders,
            displacement_cc: config.displacement_cc,
            substep_rate: sub_sr,
            base_sr: 48_000.0,
            runners: Vec::new(),
            col_fwd: DelayLine64::new(16),
            col_bwd: DelayLine64::new(16),
            collector_length_m: 0.75,
            collector_admittance: 2.0,
            inv_y_total: 0.1,
            col_wall_atten: 0.985,
            cyl_lp_alpha: 0.2,
            tail_rad_state: 0.0,
            tail_rad_alpha: 0.15,
            straight_pipe_lp: ZdfSvf::new(),
            block_lp1: 0.0,
            block_lp2: 0.0,
            block_lp_alpha: 0.01,
            rush_bp: ZdfSvf::new(),
            rush_gain: 0.0,
            body_bp: ZdfSvf::new(),
            exhaust_warm_lp: ZdfSvf::new(),
            thermal_drift: 0.0,
            thermal_drift_coeff: 0.9999,
            dc_x1: 0.0,
            dc_y1: 0.0,
            dc_r: 0.9999,
            mufflers: Vec::new(),
            crank_deg: 0.0,
            substep_counter: 0,
            intake_plenum_bp: ZdfSvf::new(),
            intake_plenum_lp: ZdfSvf::new(),
            intake_hiss_bp: ZdfSvf::new(),
            intake_hiss_gain: 0.0,
            mech_mode1_bp: ZdfSvf::new(),
            mech_mode2_bp: ZdfSvf::new(),
            mech_rustle_hp: ZdfSvf::new(),
            gear_phase: 0.0,
            fuel_film: params.throttle,
            prev_throttle: params.throttle,
            throttle_drop_env: 0.0,
            pop_countdown_s: 0.02,
            pop_cluster_rem: 0,
            pop_active: false,
            pop_age_s: 0.0,
            pop_dur_s: 0.014,
            pop_amp_pa: 0.0,
            pop_whump_hz: 95.0,
            pop_crack_bp: ZdfSvf::new(),
            pop_duck_env: 0.0,
            rpm_sm: OnePoleSmoother::new(params.rpm, 6.0, sub_sr),
            throttle_sm: OnePoleSmoother::new(params.throttle, 5.0, sub_sr),
            load_sm: OnePoleSmoother::new(params.load, 6.0, sub_sr),
            temp_sm: OnePoleSmoother::new(params.exhaust_temp_k, 12.0, sub_sr),
            muffler_damp_sm: OnePoleSmoother::new(params.muffler_damping, 8.0, sub_sr),
            intake_mix_sm: OnePoleSmoother::new(params.intake_mix, 6.0, sub_sr),
            mech_mix_sm: OnePoleSmoother::new(params.mech_mix, 6.0, sub_sr),
            overrun_pops_sm: OnePoleSmoother::new(params.overrun_pops, 6.0, sub_sr),
            rng_seed: [0u8; 32],
            rng: NodeRng::from_seed([0u8; 32]),
        }
    }

    fn prepare(
        &mut self,
        config: &PistonEngine1DConfig,
        params: &PistonEngine1DParams,
        base_sr: SampleRate,
        sub_sr: SampleRate,
        rng_seed: [u8; 32],
    ) {
        self.cycle_strokes = config.cycle_strokes;
        self.cycle_deg = config.cycle_deg();
        self.cylinders = config.cylinders;
        self.displacement_cc = config.displacement_cc;
        self.substep_rate = sub_sr;
        self.base_sr = base_sr.as_f64();
        self.rng_seed = rng_seed;

        let angles = config.resolved_firing_angles_deg();
        let lengths = config.resolved_header_lengths_m();
        let c_min = exhaust_speed_of_sound_mps(MIN_EXHAUST_TEMP_K);
        let sr_sub_f = sub_sr.as_f64();

        let is_crossplane_v8 =
            self.cylinders == 8 && self.cycle_strokes == 4 && config.firing_angles_deg.is_empty();

        self.runners.clear();
        self.runners.reserve(self.cylinders);

        let mut sum_y = 0.0f64;
        let mut sum_len = 0.0f64;

        for i in 0..self.cylinders {
            let len_m = lengths[i];
            sum_len += len_m;

            let (admittance, scav_gain) = if is_crossplane_v8 {
                // Authentic crossplane V8 bank-asymmetry & same-bank scavenging pattern:
                // - Bank L ({0,3,5,6}) vs Bank R ({1,2,4,7}) acoustic coupling asymmetry
                //   generates authentic 0.5x (10 Hz @ 1200 RPM) & 1.5x (30 Hz) V8 burble.
                // - Same-bank 90° double-hits (cyls 2,6) vs 270° clear-scavenging strokes
                //   (cyls 3,7) repeat every 360° and generate authentic 1x crank (20 Hz) character.
                let bank_l = V8_CROSSPLANE_BANK_L[i];
                let y = if bank_l { 1.12 } else { 0.88 };
                let bank_trim = if bank_l { 1.15 } else { 0.85 };
                let scav_trim = match i {
                    2 | 6 => 0.84, // 90° same-bank backpressure overlap
                    3 | 7 => 1.16, // 270° wide scavenging clearance
                    _ => 1.0,
                };
                (y, bank_trim * scav_trim)
            } else if self.cylinders == 1 {
                (1.0, 1.0)
            } else {
                let fi = (i as f64) + 1.0;
                let y = 1.0 + 0.04 * sin(1.7 * fi);
                let g = 1.0 + 0.04 * cos(2.1 * fi + 0.3);
                (y, g)
            };

            sum_y += admittance;
            let max_d = (ceil((len_m / c_min) * sr_sub_f) as usize).saturating_add(8);
            self.runners.push(CylinderRunner::new(
                angles[i],
                self.cycle_deg,
                len_m,
                admittance,
                scav_gain,
                max_d,
            ));
        }

        // Collector / tailpipe waveguide length scales proportionally with primary runners so
        // all header + collector resonant modes shift cleanly together with c_gas(T).
        let mean_len = sum_len / (self.cylinders as f64);
        self.collector_length_m = clamp(0.85 * mean_len, 0.12, 2.5);
        // Positive collector admittance matched gently to N primaries (strictly passive junction).
        self.collector_admittance = 1.45 * sqrt(self.cylinders as f64);
        self.inv_y_total = 1.0 / (sum_y + self.collector_admittance);
        self.col_wall_atten = clamp(exp(-0.012 * self.collector_length_m), 0.90, 0.996);

        let max_col_d =
            (ceil((self.collector_length_m / c_min) * sr_sub_f) as usize).saturating_add(8);
        self.col_fwd = DelayLine64::new(max_col_d);
        self.col_bwd = DelayLine64::new(max_col_d);

        // Passive thermo-viscous cylinder-end lowpass (~4.2 kHz) & gentle 1.5 Hz DC blocker.
        let dt_sub = sub_sr.inv_f64();
        let cyl_fc = clamp(4_200.0, 400.0, sr_sub_f * 0.28);
        self.cyl_lp_alpha = clamp(1.0 - exp(-TAU * cyl_fc * dt_sub), 0.01, 0.95);
        self.block_lp_alpha = clamp(1.0 - exp(-TAU * 135.0 * dt_sub), 0.0005, 0.5);
        self.thermal_drift_coeff = exp(-TAU * 0.35 * dt_sub);
        self.dc_r = clamp(exp(-TAU * 1.5 * dt_sub), 0.99, 0.99999);

        // Pre-allocate cascaded Helmholtz muffler chambers (0..=4).
        self.mufflers.clear();
        self.mufflers.reserve(config.muffler_volumes_l.len());
        for &vol_l in &config.muffler_volumes_l {
            self.mufflers.push(MufflerChamber::new(vol_l));
        }

        // Substep-rate smoothers.
        self.rpm_sm = OnePoleSmoother::new(params.rpm, 6.0, sub_sr);
        self.throttle_sm = OnePoleSmoother::new(params.throttle, 5.0, sub_sr);
        self.load_sm = OnePoleSmoother::new(params.load, 6.0, sub_sr);
        self.temp_sm = OnePoleSmoother::new(params.exhaust_temp_k, 12.0, sub_sr);
        self.muffler_damp_sm = OnePoleSmoother::new(params.muffler_damping, 8.0, sub_sr);
        self.intake_mix_sm = OnePoleSmoother::new(params.intake_mix, 6.0, sub_sr);
        self.mech_mix_sm = OnePoleSmoother::new(params.mech_mix, 6.0, sub_sr);
        self.overrun_pops_sm = OnePoleSmoother::new(params.overrun_pops, 6.0, sub_sr);

        self.reset(params);
    }

    fn reset(&mut self, params: &PistonEngine1DParams) {
        self.rng = NodeRng::from_seed(self.rng_seed);
        self.crank_deg = 0.0;
        self.substep_counter = 0;

        for runner in &mut self.runners {
            runner.reset(self.cycle_deg);
        }
        self.col_fwd.reset();
        self.col_bwd.reset();
        self.tail_rad_state = 0.0;
        self.block_lp1 = 0.0;
        self.block_lp2 = 0.0;
        self.rush_bp.reset();
        self.body_bp.reset();
        self.exhaust_warm_lp.reset();
        self.thermal_drift = 0.0;
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
        self.straight_pipe_lp.reset();

        for chamber in &mut self.mufflers {
            chamber.reset();
        }
        self.intake_plenum_bp.reset();
        self.intake_plenum_lp.reset();
        self.intake_hiss_bp.reset();
        self.mech_mode1_bp.reset();
        self.mech_mode2_bp.reset();
        self.mech_rustle_hp.reset();
        self.gear_phase = 0.0;

        self.fuel_film = clamp(params.throttle, 0.0, 1.0);
        self.prev_throttle = params.throttle;
        self.throttle_drop_env = 0.0;
        self.pop_countdown_s = 0.02;
        self.pop_cluster_rem = 0;
        self.pop_active = false;
        self.pop_age_s = 0.0;
        self.pop_dur_s = 0.014;
        self.pop_amp_pa = 0.0;
        self.pop_whump_hz = 95.0;
        self.pop_crack_bp.reset();
        self.pop_duck_env = 0.0;

        self.rpm_sm.reset(params.rpm);
        self.throttle_sm.reset(params.throttle);
        self.load_sm.reset(params.load);
        self.temp_sm.reset(params.exhaust_temp_k);
        self.muffler_damp_sm.reset(params.muffler_damping);
        self.intake_mix_sm.reset(params.intake_mix);
        self.mech_mix_sm.reset(params.mech_mix);
        self.overrun_pops_sm.reset(params.overrun_pops);

        self.update_dynamic_filters(
            params.rpm,
            params.throttle,
            params.exhaust_temp_k,
            params.muffler_damping,
        );
    }

    fn update_dynamic_filters(
        &mut self,
        rpm: f64,
        throttle: f64,
        temp_k: f64,
        muffler_damping: f64,
    ) {
        let sub_sr = self.substep_rate;
        let sr = sub_sr.as_f64();
        let dt_sub = sub_sr.inv_f64();
        let nyq_safe = sr * 0.40;
        let c_gas = exhaust_speed_of_sound_mps(temp_k);

        // Levine-Schwinger open-end tailpipe radiation reflection lowpass (scales with c_gas).
        // Below f_rad waves reflect back into the pipe; above f_rad they radiate efficiently.
        let disp_rad_scale = pow(5_000.0 / self.displacement_cc, 0.25);
        let f_rad = clamp(
            (0.80 * c_gas / (TAU * 0.028)) * disp_rad_scale,
            800.0,
            nyq_safe * 0.80,
        );
        self.tail_rad_alpha = clamp(1.0 - exp(-TAU * f_rad * dt_sub), 0.01, 0.95);

        // Update each configured Helmholtz muffler chamber.
        for chamber in &mut self.mufflers {
            chamber.update_coeffs(temp_k, muffler_damping, sub_sr);
        }

        // Mild tailpipe exit damping used when muffler_volumes_l is empty (straight pipe).
        let f_straight = clamp(
            lerp(10_500.0, 2_000.0, muffler_damping),
            600.0,
            nyq_safe * 0.92,
        );
        self.straight_pipe_lp
            .set_params(SvfMode::LowPass, f_straight, 0.707, 0.0, sub_sr);

        // Warm exhaust body/tailpipe resonance (~120..260 Hz scaling with displacement & c_gas) and
        // smooth open-air radiation rolloff to prevent nasal chainsaw buzz.
        let disp_body = clamp(pow(5_000.0 / self.displacement_cc, 0.28), 0.55, 1.9);
        let temp_scale = c_gas / 570.0;
        let rush_fc = clamp(720.0 * temp_scale, 320.0, nyq_safe * 0.45);
        self.rush_bp
            .set_params(SvfMode::BandPass, rush_fc, 0.85, 0.0, sub_sr);
        let bw_rush = sqrt(clamp(rush_fc * 0.85 / sr, 1.0e-5, 10.0));
        self.rush_gain = 0.09 / bw_rush.max(1.0e-3);
        self.body_bp.set_params(
            SvfMode::BandPass,
            clamp(245.0 * disp_body * temp_scale, 110.0, 520.0),
            0.85,
            0.0,
            sub_sr,
        );
        let warm_fc = clamp(
            lerp(5_800.0, 1_550.0, muffler_damping) * temp_scale,
            800.0,
            nyq_safe * 0.88,
        );
        self.exhaust_warm_lp
            .set_params(SvfMode::LowPass, warm_fc, 0.707, 0.0, sub_sr);
        self.pop_crack_bp.set_params(
            SvfMode::BandPass,
            clamp(1_150.0 * disp_body, 450.0, 2_600.0),
            0.95,
            0.0,
            sub_sr,
        );

        // Ambient-air Helmholtz intake plenum resonance + smooth throttle-body airflow roar.
        let size_scale = pow(5_000.0 / self.displacement_cc, 0.35);
        let f_plenum = clamp(
            215.0 * size_scale * (0.80 + 0.38 * throttle),
            80.0,
            nyq_safe * 0.45,
        );
        self.intake_plenum_bp
            .set_params(SvfMode::BandPass, f_plenum, 1.9, 0.0, sub_sr);
        self.intake_plenum_lp.set_params(
            SvfMode::LowPass,
            clamp(f_plenum * 3.0, 280.0, nyq_safe * 0.70),
            0.707,
            0.0,
            sub_sr,
        );

        let rpm_norm = clamp((rpm - 400.0) / 10_000.0, 0.0, 1.5);
        let f_hiss = clamp(
            (1_350.0 + 1_100.0 * throttle + 850.0 * rpm_norm) * clamp(size_scale, 0.6, 1.6),
            700.0,
            nyq_safe * 0.75,
        );
        let q_hiss = 1.05;
        self.intake_hiss_bp
            .set_params(SvfMode::BandPass, f_hiss, q_hiss, 0.0, sub_sr);
        let bw_hiss = sqrt(clamp(f_hiss * q_hiss / sr, 1.0e-5, 10.0));
        self.intake_hiss_gain = 0.20 / bw_hiss.max(1.0e-3);

        // Valvetrain / engine-block metallic cam & tappet resonant modes (warmed & tamed).
        let mech_size = clamp(pow(5_000.0 / self.displacement_cc, 0.20), 0.65, 1.6);
        let f_m1 = clamp(1_950.0 * mech_size, 850.0, nyq_safe * 0.65);
        let f_m2 = clamp(3_600.0 * mech_size, 1_500.0, nyq_safe * 0.80);
        self.mech_mode1_bp
            .set_params(SvfMode::BandPass, f_m1, 3.8, 0.0, sub_sr);
        self.mech_mode2_bp
            .set_params(SvfMode::BandPass, f_m2, 4.2, 0.0, sub_sr);
        self.mech_rustle_hp.set_params(
            SvfMode::BandPass,
            clamp(2_800.0 * mech_size, 1_200.0, nyq_safe * 0.75),
            0.95,
            0.0,
            sub_sr,
        );
    }

    /// Computes instantaneous weighted acoustic wave energy stored inside all waveguide delay lines.
    fn waveguide_energy(&self) -> f64 {
        let c_gas = exhaust_speed_of_sound_mps(self.temp_sm.current());
        let sr_over_c = self.substep_rate.as_f64() / c_gas;
        let mut energy = 0.0f64;

        for runner in &self.runners {
            let d = (ceil(runner.length_m * sr_over_c) as usize).clamp(2, runner.fwd.max_delay());
            let mut e_r = 0.0f64;
            for k in 0..d {
                let pf = runner.fwd.read_int(k);
                let pb = runner.bwd.read_int(k);
                e_r += pf * pf + pb * pb;
            }
            energy += runner.admittance * e_r;
        }

        let d_c =
            (ceil(self.collector_length_m * sr_over_c) as usize).clamp(2, self.col_fwd.max_delay());
        let mut e_c = 0.0f64;
        for k in 0..d_c {
            let pf = self.col_fwd.read_int(k);
            let pb = self.col_bwd.read_int(k);
            e_c += pf * pf + pb * pb;
        }
        energy += self.collector_admittance * e_c;
        energy
    }

    /// Injects a test pressure impulse into the primary runners and collector for free-decay
    /// passivity verification.
    fn excite_waveguide_impulse(&mut self, pressure_pa: f64) {
        if !pressure_pa.is_finite() {
            return;
        }
        for runner in &mut self.runners {
            runner.fwd.push(pressure_pa);
        }
        self.col_fwd.push(pressure_pa);
    }

    /// Executes a single strictly passive waveguide + muffler substep with zero excitation
    /// (`blowdown = 0`, `pop = 0`, `intake = 0`, `mech = 0`).
    #[inline]
    fn step_waveguide_passive_substep(&mut self) -> f64 {
        let temp_k = self.temp_sm.next_sample();
        let muffler_damping = self.muffler_damp_sm.next_sample();

        if self.substep_counter.is_multiple_of(COEFF_UPDATE_STRIDE) {
            self.update_dynamic_filters(
                self.rpm_sm.current(),
                self.throttle_sm.current(),
                temp_k,
                muffler_damping,
            );
        }
        self.substep_counter = self.substep_counter.wrapping_add(1);

        let c_gas = exhaust_speed_of_sound_mps(temp_k);
        let sr_over_c = self.substep_rate.as_f64() / c_gas;

        let mut p_arr_junc = [0.0f64; MAX_CYLINDERS];
        let mut p_arr_cyl = [0.0f64; MAX_CYLINDERS];
        let mut junc_num = 0.0f64;

        let n_cyl = self.runners.len();
        for i in 0..n_cyl {
            let runner = &self.runners[i];
            let d = clamp(
                runner.length_m * sr_over_c - 1.0,
                1.5,
                runner.fwd.max_delay() as f64 - 2.0,
            );
            let pf = runner.fwd.read_hermite(d);
            let pb = runner.bwd.read_hermite(d);
            p_arr_junc[i] = pf;
            p_arr_cyl[i] = pb;
            junc_num += runner.admittance * pf;
        }

        let d_col = clamp(
            self.collector_length_m * sr_over_c - 1.0,
            1.5,
            self.col_fwd.max_delay() as f64 - 2.0,
        );
        let p_col_tail = self.col_fwd.read_hermite(d_col);
        let p_col_junc = self.col_bwd.read_hermite(d_col);

        // Lossless Kelly-Lochbaum / Wave Digital N-to-1 collector scattering junction.
        let p_junc = 2.0 * (junc_num + self.collector_admittance * p_col_junc) * self.inv_y_total;
        let p_col_to_tail = p_junc - p_col_junc;

        let cyl_alpha = self.cyl_lp_alpha;
        for i in 0..n_cyl {
            let runner = &mut self.runners[i];
            let p_to_cyl = p_junc - p_arr_junc[i];
            runner.cyl_lp_state = flush_denormal_f64(
                runner.cyl_lp_state + cyl_alpha * (p_arr_cyl[i] - runner.cyl_lp_state),
            );
            let p_to_junc = flush_denormal_f64(0.80 * runner.cyl_lp_state);
            runner.fwd.push(p_to_junc);
            runner
                .bwd
                .push(flush_denormal_f64(runner.wall_atten * p_to_cyl));
        }

        self.tail_rad_state = flush_denormal_f64(
            self.tail_rad_state + self.tail_rad_alpha * (p_col_tail - self.tail_rad_state),
        );
        let p_col_reflected = flush_denormal_f64(-0.76 * self.tail_rad_state);
        self.col_fwd
            .push(flush_denormal_f64(self.col_wall_atten * p_col_to_tail));
        self.col_bwd.push(p_col_reflected);

        let mut exhaust_pa = p_col_tail + p_col_reflected;
        if self.mufflers.is_empty() {
            exhaust_pa = self.straight_pipe_lp.process_sample(exhaust_pa);
        } else {
            for chamber in &mut self.mufflers {
                exhaust_pa = chamber.process_sample(exhaust_pa);
            }
        }
        flush_denormal_f64(exhaust_pa)
    }

    /// Executes one full coupled physics substep in `f64` with zero heap allocations.
    #[inline]
    fn step_substep(&mut self) -> f64 {
        let dt_sub = self.substep_rate.inv_f64();
        let sr_sub = self.substep_rate.as_f64();

        let rpm = self.rpm_sm.next_sample();
        let throttle = self.throttle_sm.next_sample();
        let load = self.load_sm.next_sample();
        let temp_k = self.temp_sm.next_sample();
        let muffler_damping = self.muffler_damp_sm.next_sample();
        let intake_mix = self.intake_mix_sm.next_sample();
        let mech_mix = self.mech_mix_sm.next_sample();
        let overrun_pops = self.overrun_pops_sm.next_sample();

        if self.substep_counter.is_multiple_of(COEFF_UPDATE_STRIDE) {
            self.update_dynamic_filters(rpm, throttle, temp_k, muffler_damping);
        }
        self.substep_counter = self.substep_counter.wrapping_add(1);

        let c_gas_nom = exhaust_speed_of_sound_mps(temp_k);
        // Subtle slow hot-gas thermal speed-of-sound wander (~+-0.3%) keeps waveguide resonances
        // organic and alive without perturbing PeriodicSource loop coherence.
        let td_in = self.rng.next_bipolar_f64();
        self.thermal_drift = flush_denormal_f64(
            self.thermal_drift_coeff * self.thermal_drift
                + (1.0 - self.thermal_drift_coeff) * td_in * 4.0,
        );
        let c_gas = c_gas_nom * clamp(1.0 + 0.003 * self.thermal_drift, 0.995, 1.005);
        let sr_over_c = sr_sub / c_gas;
        let cycle_deg = self.cycle_deg;
        let n_cyl = self.runners.len();
        let n_cyl_f = n_cyl as f64;

        // Per-cylinder displacement & combustion pressure calibration (in Pascals).
        let v_cyl_cc = self.displacement_cc / n_cyl_f;
        let disp_scale = pow(v_cyl_cc / 625.0, 0.50);
        let cyl_norm = 1.0 / sqrt(n_cyl_f * 0.25);

        // Combustion drive increases strongly with throttle & load; idle maintains realistic lope.
        let comb_drive = 0.26 + 0.95 * throttle + 0.72 * load + 0.45 * throttle * load;
        let rpm_breath = clamp(0.85 + 0.35 * smoothstep(800.0, 5_500.0, rpm), 0.75, 1.30);
        let blowdown_base_pa = 14.5 * disp_scale * cyl_norm * comb_drive * rpm_breath;

        // Exhaust valve opening (EVO) blowdown window in crank degrees (crisp onset + meaty body).
        let base_win_deg = if self.cycle_strokes == 2 {
            clamp(0.64 * cycle_deg / n_cyl_f, 34.0, 74.0)
        } else {
            clamp(0.80 * cycle_deg / n_cyl_f, 40.0, 84.0)
        };
        let min_win_deg = 6.0 * rpm * (3.5 * dt_sub);
        let window_deg = base_win_deg.max(min_win_deg);
        let inv_window_deg = 1.0 / window_deg;

        // Intake stroke window (wider, smooth suction pulse).
        let intake_win_deg = (base_win_deg * 1.25).max(min_win_deg);
        let inv_intake_win_deg = 1.0 / intake_win_deg;

        // Higher throttle/load sharpens exhaust blowdown skewness & port choked-flow steepening.
        let wiebe_alpha = lerp(2.25, 4.15, clamp(0.55 * throttle + 0.45 * load, 0.0, 1.0));
        let port_nl_drive = lerp(1.15, 4.6, clamp(0.6 * throttle + 0.4 * load, 0.0, 1.0));
        // Natural breathy combustion lope at low idle; tight cycle-to-cycle stability above idle.
        let jitter_depth = lerp(0.058, 0.005, smoothstep(750.0, 5_500.0, rpm));
        let evo_jit_max = lerp(0.80, 0.0, smoothstep(650.0, 1_350.0, rpm));
        let k_blow = 1.0 - exp(-dt_sub / clamp(9.0 / rpm.max(400.0), 0.0005, 0.010));
        // Band-limited (~680 Hz * c_gas/c0 bandpass) turbulent hot exhaust gas rush.
        let rush_white = self.rng.next_bipolar_f64();
        let rush_norm = self.rush_bp.process_sample(rush_white) * self.rush_gain;
        let rush_rpm_fade = lerp(1.0, 0.0, smoothstep(3_000.0, 8_500.0, rpm));

        // 1. Read delayed waves arriving at junctions & evaluate EVO blowdown / intake / valve events.
        let mut p_arr_junc = [0.0f64; MAX_CYLINDERS];
        let mut p_arr_cyl = [0.0f64; MAX_CYLINDERS];
        let mut blowdown_pa = [0.0f64; MAX_CYLINDERS];
        let mut r_cyl_arr = [0.80f64; MAX_CYLINDERS];
        let mut junc_num = 0.0f64;
        let mut block_comb_sum = 0.0f64;
        let mut intake_pulse_sum = 0.0f64;
        let mut valve_impulse_sum = 0.0f64;

        let crank = self.crank_deg;

        for i in 0..n_cyl {
            let runner = &mut self.runners[i];
            let d = clamp(
                runner.length_m * sr_over_c - 1.0,
                1.5,
                runner.fwd.max_delay() as f64 - 2.0,
            );
            let pf = runner.fwd.read_hermite(d);
            let pb = runner.bwd.read_hermite(d);
            p_arr_junc[i] = pf;
            p_arr_cyl[i] = pb;
            junc_num += runner.admittance * pf;

            // Wrapped crank angle since this cylinder's exhaust blowdown start.
            let mut phi = crank - runner.firing_angle_deg;
            if phi < 0.0 {
                phi += cycle_deg;
            }
            // Detect start of new firing cycle -> refresh combustion jitter, EVO timing, and cylinder pressure.
            if phi < runner.prev_phi_deg && phi < 0.25 * cycle_deg {
                runner.cycle_jitter = 1.0 + jitter_depth * self.rng.next_bipolar_f64();
                runner.evo_jitter_deg = evo_jit_max * self.rng.next_bipolar_f64();
                runner.blowdown_pressure = 1.0;
                valve_impulse_sum += 1.0 + 0.15 * self.rng.next_bipolar_f64();
            }
            runner.prev_phi_deg = phi;

            let phi_eff = phi - runner.evo_jitter_deg;
            if phi_eff >= 0.0 && phi_eff < window_deg {
                let u = phi_eff * inv_window_deg;
                // Smooth exhaust-valve lift envelope (fast ramp open, smooth seating) + blowdown decay.
                let s = sin(PI * u);
                let valve_lift = s * s;
                let blow = runner.blowdown_pressure * valve_lift;
                runner.blowdown_pressure =
                    flush_denormal_f64((runner.blowdown_pressure - blow * k_blow).max(0.0));

                // Combined asymmetric EVO blowdown + exhaust-stroke pumping wave + turbulent gas rush.
                let wiebe = valve_lift * exp(-wiebe_alpha * u);
                let base_pulse = 0.78 * wiebe + 0.28 * blow;
                let steep_in = base_pulse * (1.0 + 1.05 * (throttle + load) * sin(TAU * u));
                let shaped = base_pulse
                    + 0.52 * tanh(port_nl_drive * steep_in * 2.9) / (1.0 + 0.30 * port_nl_drive);
                // Valve-gated band-limited turbulent hot exhaust gas rush gives real throaty rasp without mud.
                let gas_rush = rush_norm * rush_rpm_fade * valve_lift * (0.32 * blow + 0.05);
                let cyl_p =
                    blowdown_base_pa * runner.scav_gain * runner.cycle_jitter * (shaped + gas_rush);
                blowdown_pa[i] = cyl_p;
                block_comb_sum += blowdown_base_pa * runner.scav_gain * runner.cycle_jitter * wiebe;
                // Exhaust valve open lowers cylinder-end reflection impedance passively (0.58..0.80).
                r_cyl_arr[i] = lerp(0.80, 0.58, valve_lift);
            } else {
                r_cyl_arr[i] = 0.80;
            }

            // Intake-stroke pulse (offset by 360° for 4-stroke, 180° for 2-stroke) + IVO tap.
            let mut phi_in = crank - runner.intake_angle_deg;
            if phi_in < 0.0 {
                phi_in += cycle_deg;
            }
            if phi_in < runner.prev_intake_phi_deg && phi_in < 0.25 * cycle_deg {
                valve_impulse_sum += 0.72 + 0.12 * self.rng.next_bipolar_f64();
            }
            runner.prev_intake_phi_deg = phi_in;

            if phi_in < intake_win_deg {
                let u_in = phi_in * inv_intake_win_deg;
                let s_in = sin(PI * u_in);
                intake_pulse_sum += runner.scav_gain * (s_in * s_in);
            }
        }

        // 2. Off-throttle overrun afterfire detector -> realistic clustered burble/pop explosions!
        let throttle_delta = self.prev_throttle - throttle;
        self.prev_throttle = throttle;
        if throttle >= 0.18 {
            let charge_target = throttle.max(0.55 * load);
            let a_charge = 1.0 - exp(-dt_sub / 0.08);
            self.fuel_film =
                flush_denormal_f64(self.fuel_film + a_charge * (charge_target - self.fuel_film));
        } else {
            let a_decay = exp(-dt_sub / 1.45);
            self.fuel_film = flush_denormal_f64(self.fuel_film * a_decay);
        }
        let drop_decay = exp(-dt_sub / 0.42);
        if throttle_delta > 0.0 {
            self.throttle_drop_env = clamp(
                self.throttle_drop_env * drop_decay + throttle_delta * 6.5,
                0.0,
                2.0,
            );
        } else {
            self.throttle_drop_env = flush_denormal_f64(self.throttle_drop_env * drop_decay);
        }

        let rpm_overrun = smoothstep(1_800.0, 4_000.0, rpm);
        let closed_overrun = 1.0 - smoothstep(0.02, 0.16, throttle);
        let temp_overrun = 0.40 + 0.60 * smoothstep(500.0, 820.0, temp_k);
        let fuel_drive = clamp(
            0.18 + 1.15 * self.fuel_film + 1.40 * self.throttle_drop_env,
            0.0,
            2.0,
        );
        let overrun_activity =
            overrun_pops * rpm_overrun * closed_overrun * temp_overrun * fuel_drive;

        let mut pop_pa = 0.0f64;
        if overrun_activity > 1.0e-4 {
            self.pop_countdown_s -= dt_sub;
            if self.pop_countdown_s <= 0.0 && !self.pop_active {
                self.pop_active = true;
                self.pop_age_s = 0.0;
                // Natural 1..3 rapid sub-pop cluster spaced 24..68 ms apart (real exhaust burble!).
                if self.pop_cluster_rem == 0 {
                    let u_cl = self.rng.next_f64();
                    self.pop_cluster_rem = if u_cl < 0.35 {
                        1
                    } else if u_cl < 0.78 {
                        2
                    } else {
                        3
                    };
                }
                let u_dur = self.rng.next_f64();
                let u_amp = self.rng.next_f64();
                // Realistic pipe-resonance backfire duration (12..26 ms, NOT a 2 ms needle click).
                self.pop_dur_s = lerp(0.012, 0.026, u_dur);
                self.pop_whump_hz = lerp(78.0, 125.0, self.rng.next_f64());
                let is_first = self.pop_cluster_rem >= 2;
                let bang_mult = if is_first {
                    0.85 + 1.15 * u_amp * u_amp
                } else {
                    0.45 + 0.75 * u_amp
                };
                self.pop_amp_pa =
                    38.0 * disp_scale * bang_mult * clamp(overrun_activity, 0.25, 1.55);
                self.pop_cluster_rem = self.pop_cluster_rem.saturating_sub(1);
                if self.pop_cluster_rem > 0 {
                    self.pop_countdown_s = lerp(0.026, 0.068, self.rng.next_f64());
                } else {
                    let rate_hz = clamp(7.5 * overrun_activity, 1.2, 14.0);
                    let next_wait = self.rng.next_exponential_f64(rate_hz);
                    self.pop_countdown_s = clamp(next_wait, 0.065, 0.42);
                }
            }
        } else {
            self.pop_cluster_rem = 0;
            if self.pop_countdown_s > 0.030 {
                self.pop_countdown_s = 0.018;
            }
        }

        if self.pop_active {
            let u = self.pop_age_s / self.pop_dur_s;
            if u >= 1.0 {
                self.pop_active = false;
            } else {
                // Physical exhaust backfire: smooth attack + exponential tail combining
                // saturated turbulent crackle noise + damped ~95 Hz low-end exhaust whump!
                let onset = smoothstep(0.0, 0.08, u);
                let crack_env = onset * exp(-4.8 * u);
                let whump_env = onset * exp(-3.0 * u);
                let n_crack = self.rng.next_bipolar_f64();
                let bp_crack = self.pop_crack_bp.process_sample(n_crack);
                let crack = tanh(2.6 * bp_crack * crack_env);
                let whump = sin(TAU * self.pop_whump_hz * self.pop_age_s) * whump_env;
                pop_pa = self.pop_amp_pa * (0.62 * crack + 0.72 * whump);
                self.pop_duck_env = self.pop_duck_env.max(clamp(0.45 * crack_env, 0.0, 0.45));
                self.pop_age_s += dt_sub;
            }
        } else {
            let _ = self.pop_crack_bp.process_sample(0.0);
        }
        self.pop_duck_env = flush_denormal_f64(self.pop_duck_env * exp(-dt_sub / 0.055));

        // 3. Strictly Passive N-to-1 Kelly-Lochbaum / Wave Digital Collector Scattering Junction.
        let d_col = clamp(
            self.collector_length_m * sr_over_c - 1.0,
            1.5,
            self.col_fwd.max_delay() as f64 - 2.0,
        );
        let p_col_tail = self.col_fwd.read_hermite(d_col);
        let p_col_junc = self.col_bwd.read_hermite(d_col);

        let p_junc = 2.0 * (junc_num + self.collector_admittance * p_col_junc) * self.inv_y_total;
        // Inject unburned-fuel afterfire pop directly into collector forward wave!
        let p_col_to_tail = (p_junc - p_col_junc) + pop_pa;

        // 4. Passive Cylinder-End Boundary Reflections & Waveguide Push.
        let cyl_alpha = self.cyl_lp_alpha;
        for i in 0..n_cyl {
            let runner = &mut self.runners[i];
            let p_to_cyl = p_junc - p_arr_junc[i];
            runner.cyl_lp_state = flush_denormal_f64(
                runner.cyl_lp_state + cyl_alpha * (p_arr_cyl[i] - runner.cyl_lp_state),
            );
            let p_to_junc = flush_denormal_f64(r_cyl_arr[i] * runner.cyl_lp_state + blowdown_pa[i]);
            runner.fwd.push(p_to_junc);
            runner
                .bwd
                .push(flush_denormal_f64(runner.wall_atten * p_to_cyl));
        }

        // 5. Passive Tailpipe Open-End Radiation Reflection & Acoustic Radiation.
        self.tail_rad_state = flush_denormal_f64(
            self.tail_rad_state + self.tail_rad_alpha * (p_col_tail - self.tail_rad_state),
        );
        let p_col_reflected = flush_denormal_f64(-0.76 * self.tail_rad_state);
        self.col_fwd
            .push(flush_denormal_f64(self.col_wall_atten * p_col_to_tail));
        self.col_bwd.push(p_col_reflected);

        let mut exhaust_pa = p_col_tail + p_col_reflected;

        // Soft physical high-pressure exhaust-exit acoustic saturation (bounded at extreme corners,
        // linear in normal operation, anti-aliased inside the substep loop).
        const EXHAUST_SAT_PA: f64 = 240.0;
        exhaust_pa = EXHAUST_SAT_PA * tanh(exhaust_pa / EXHAUST_SAT_PA);

        // 6. Cascaded Passive Helmholtz Muffler Chambers (`muffler_volumes_l[]`).
        if self.mufflers.is_empty() {
            exhaust_pa = self.straight_pipe_lp.process_sample(exhaust_pa);
        } else {
            for chamber in &mut self.mufflers {
                exhaust_pa = chamber.process_sample(exhaust_pa);
            }
            // Gentle open-air tailpipe radiation smoothing keeps upper exhaust throaty, not buzzy.
            exhaust_pa = self.exhaust_warm_lp.process_sample(exhaust_pa);
        }

        // Add warm low-frequency engine-block & chassis body radiation (~60..220 Hz chest muscle)
        // plus subtle pop ducking so exhaust pops breathe naturally with the continuous note.
        self.block_lp1 = flush_denormal_f64(
            self.block_lp1 + self.block_lp_alpha * (block_comb_sum - self.block_lp1),
        );
        self.block_lp2 = flush_denormal_f64(
            self.block_lp2 + self.block_lp_alpha * (self.block_lp1 - self.block_lp2),
        );
        let body_warmth = self.body_bp.process_sample(exhaust_pa);
        let duck_scale = 1.0 - self.pop_duck_env;
        let has_muffler = !self.mufflers.is_empty();
        let body_gain = if has_muffler { 0.34 } else { 0.0 };
        let block_gain = if has_muffler { 0.16 } else { 0.0 };
        exhaust_pa = exhaust_pa * duck_scale + body_gain * body_warmth + block_gain * self.block_lp2;

        // Gentle 1.5 Hz DC blocker on exhaust path (preserves 3.33 Hz+ fundamentals & 10 Hz V8 cycle).
        let dc_out = flush_denormal_f64(exhaust_pa - self.dc_x1 + self.dc_r * self.dc_y1);
        self.dc_x1 = flush_denormal_f64(exhaust_pa);
        self.dc_y1 = dc_out;
        exhaust_pa = dc_out;

        // 7. Intake Induction Layer (`intake_mix`): throaty Helmholtz airbox + smooth airflow rush.
        let intake_pa = if intake_mix > 1.0e-6 {
            let throttle_open = 0.22 + 1.15 * throttle;
            let plenum_exc = 5.0 * disp_scale * cyl_norm * throttle_open * intake_pulse_sum;
            let plenum_res = self.intake_plenum_bp.process_sample(plenum_exc);
            let plenum_body = self.intake_plenum_lp.process_sample(plenum_exc);

            let n_hiss = self.rng.next_bipolar_f64();
            let hiss_f = self.intake_hiss_bp.process_sample(n_hiss) * self.intake_hiss_gain;
            let flow_mod = 0.40 + 0.60 * clamp(intake_pulse_sum * cyl_norm, 0.0, 2.0);
            let rpm_air = 0.28 + 0.72 * clamp(rpm / 6_000.0, 0.0, 1.8);
            // Smooth non-zero idle bypass airflow prevents abrupt light-switch cutoff on throttle lift.
            let throttle_air = 0.14 + 0.86 * throttle;
            let hiss_pa = 1.45 * disp_scale * throttle_air * rpm_air * flow_mod * hiss_f;

            intake_mix * (0.85 * plenum_res + 0.45 * plenum_body + hiss_pa)
        } else {
            let _ = self.intake_plenum_bp.process_sample(0.0);
            let _ = self.intake_plenum_lp.process_sample(0.0);
            let _ = self.intake_hiss_bp.process_sample(0.0);
            0.0
        };

        // 8. Mechanical / Valvetrain Layer (`mech_mix`): natural subtle tappet ticks & engine-bay whir.
        let f_crank = rpm / 60.0;
        self.gear_phase += f_crank * dt_sub;
        if self.gear_phase >= 1.0 {
            self.gear_phase -= floor(self.gear_phase);
        }

        let mech_pa = if mech_mix > 1.0e-6 {
            let rpm_mech = clamp(pow(rpm / 1_200.0, 0.55), 0.45, 3.2);
            let tick_exc = 1.45 * cyl_norm * rpm_mech * valve_impulse_sum;
            let m1 = self.mech_mode1_bp.process_sample(tick_exc);
            let m2 = self.mech_mode2_bp.process_sample(tick_exc);

            // Very subtle turbulence-modulated timing-chain / accessory whir (no raw synth sine).
            let f_gear1 = 12.0 * f_crank;
            let fade1 = nyquist_fade(f_gear1, self.base_sr);
            let n_rustle = self.rng.next_bipolar_f64();
            let whir_mod = 0.70 + 0.30 * n_rustle;
            let whine = 0.065 * fade1 * sin(TAU * 12.0 * self.gear_phase) * rpm_mech * whir_mod;

            let rustle = 0.14 * rpm_mech * self.mech_rustle_hp.process_sample(n_rustle);

            mech_mix * (0.48 * m1 + 0.32 * m2 + whine + rustle)
        } else {
            let _ = self.mech_mode1_bp.process_sample(0.0);
            let _ = self.mech_mode2_bp.process_sample(0.0);
            let _ = self.mech_rustle_hp.process_sample(0.0);
            0.0
        };

        // 9. Advance crankshaft cycle angle deterministically in [0.0, cycle_deg).
        self.crank_deg += 6.0 * rpm * dt_sub;
        if self.crank_deg >= cycle_deg {
            self.crank_deg -= cycle_deg * floor(self.crank_deg / cycle_deg);
        }

        flush_denormal_f64(exhaust_pa + intake_pa + mech_pa)
    }
}

/// Oversampled 1D digital waveguide combustion piston engine synthesizer
/// (`AudioMono`, calibrated `PressurePa`, implements [`PeriodicSource`]).
#[derive(Clone, Debug)]
pub struct PistonEngine1D {
    config: PistonEngine1DConfig,
    params: PistonEngine1DParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    oversampler: Oversampler,
    zero_in: Vec<f32>,
    core: PistonEngineCore,
}

impl PistonEngine1D {
    /// Creates a new [`PistonEngine1D`] after validating `config` and `params`.
    pub fn new(
        config: PistonEngine1DConfig,
        params: PistonEngine1DParams,
    ) -> Result<Self, DspError> {
        config.validate()?;
        params.validate()?;
        let core = PistonEngineCore::new(&config, &params);
        let oversampler = Oversampler::new(config.oversample_factor, 0);
        Ok(Self {
            config,
            params,
            sample_rate: SampleRate::HZ_48000,
            max_block_size: 0,
            oversampler,
            zero_in: Vec::new(),
            core,
        })
    }

    /// Returns static parameter metadata for schema generation and validation.
    pub fn param_meta() -> &'static [ParamMeta] {
        &PISTON_ENGINE_1D_PARAMS
    }

    pub fn config(&self) -> &PistonEngine1DConfig {
        &self.config
    }

    pub fn params(&self) -> &PistonEngine1DParams {
        &self.params
    }

    /// Returns the instantaneous exhaust gas speed of sound $c(T)$ in m/s at current `exhaust_temp_k`.
    #[inline]
    pub fn exhaust_speed_of_sound_mps(&self) -> f64 {
        exhaust_speed_of_sound_mps(self.params.exhaust_temp_k)
    }

    /// Returns the nominal firing frequency in Hz:
    /// $f_{\text{fire}} = N_{\text{cyl}} \cdot \text{RPM} / (30 \cdot \text{cycle\_strokes})$.
    #[inline]
    pub fn firing_frequency_hz(&self) -> f64 {
        (self.config.cylinders as f64) * self.params.rpm
            / (30.0 * (self.config.cycle_strokes as f64))
    }

    /// Returns instantaneous weighted acoustic wave energy stored in all waveguide delay lines
    /// (for passivity & stability diagnostics).
    pub fn waveguide_energy(&self) -> f64 {
        self.core.waveguide_energy()
    }

    /// Injects a calibrated test pressure impulse directly into the primary runners and collector
    /// so waveguide free-decay passivity can be verified independently of combustion excitation.
    pub fn excite_waveguide_impulse(&mut self, pressure_pa: f64) {
        self.core.excite_waveguide_impulse(pressure_pa);
    }

    /// Processes a block of strictly passive unforced waveguide + muffler free decay
    /// (zero combustion, intake, mechanical, or overrun excitation).
    pub fn process_waveguide_free_decay(&mut self, out: &mut [f32]) -> Result<(), DspError> {
        let frames = out.len();
        if self.max_block_size > 0 && frames > self.max_block_size {
            return Err(DspError::BlockTooLarge {
                actual: frames,
                max: self.max_block_size,
            });
        }
        if frames == 0 {
            return Ok(());
        }
        let core = &mut self.core;
        self.oversampler
            .process_block(&self.zero_in[..frames], out, |sub_buf| {
                for s in sub_buf.iter_mut() {
                    *s = core.step_waveguide_passive_substep();
                }
            });
        if let Err(sample_offset) = validate_block_finite(out) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }
}

impl PeriodicSource for PistonEngine1D {
    fn fundamental_period_s(&self) -> Option<f64> {
        let rpm = self.params.rpm;
        if rpm.is_finite() && rpm > 0.0 {
            Some(30.0 * (self.config.cycle_strokes as f64) / rpm)
        } else {
            None
        }
    }
}

impl DspNode for PistonEngine1D {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &PISTON_ENGINE_1D_DESCRIPTOR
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
        self.oversampler = Oversampler::new(self.config.oversample_factor, ctx.max_block_size);
        self.zero_in = vec![0.0f32; ctx.max_block_size];

        let factor = self.config.oversample_factor.factor() as u32;
        let sub_sr = SampleRate(ctx.sample_rate.as_u32().saturating_mul(factor));
        let rng_seed =
            NodeRng::derive_seed(ctx.global_seed, "node", &ctx.node_id, ctx.variation_index);

        self.core.prepare(
            &self.config,
            &self.params,
            ctx.sample_rate,
            sub_sr,
            rng_seed,
        );
        self.oversampler.reset();
        Ok(())
    }

    fn reset(&mut self) {
        self.oversampler.reset();
        self.core.reset(&self.params);
    }

    fn latency_samples(&self) -> usize {
        self.oversampler.latency_samples()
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
                node: PISTON_ENGINE_1D_DESCRIPTOR.type_name,
            })?;
        if out.len() < frames {
            return Err(DspError::PortMismatch {
                node: PISTON_ENGINE_1D_DESCRIPTOR.type_name,
            });
        }
        if frames == 0 {
            return Ok(());
        }

        let core = &mut self.core;
        self.oversampler
            .process_block(&self.zero_in[..frames], &mut out[..frames], |sub_buf| {
                for s in sub_buf.iter_mut() {
                    *s = core.step_substep();
                }
            });

        if let Err(sample_offset) = validate_block_finite(&out[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "rpm" => Some(0),
            "throttle" => Some(1),
            "load" => Some(2),
            "exhaust_temp_k" => Some(3),
            "muffler_damping" => Some(4),
            "intake_mix" => Some(5),
            "mech_mix" => Some(6),
            "overrun_pops" => Some(7),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        let meta = PISTON_ENGINE_1D_PARAMS
            .get(id)
            .ok_or(DspError::UnknownParam("unknown PistonEngine1D param id"))?;
        let valid = meta.validate(value)?;
        match id {
            0 => {
                self.params.rpm = valid;
                self.core.rpm_sm.set_target(valid);
            }
            1 => {
                self.params.throttle = valid;
                self.core.throttle_sm.set_target(valid);
            }
            2 => {
                self.params.load = valid;
                self.core.load_sm.set_target(valid);
            }
            3 => {
                self.params.exhaust_temp_k = valid;
                self.core.temp_sm.set_target(valid);
            }
            4 => {
                self.params.muffler_damping = valid;
                self.core.muffler_damp_sm.set_target(valid);
            }
            5 => {
                self.params.intake_mix = valid;
                self.core.intake_mix_sm.set_target(valid);
            }
            6 => {
                self.params.mech_mix = valid;
                self.core.mech_mix_sm.set_target(valid);
            }
            7 => {
                self.params.overrun_pops = valid;
                self.core.overrun_pops_sm.set_target(valid);
            }
            _ => return Err(DspError::UnknownParam("unknown PistonEngine1D param id")),
        }
        Ok(())
    }

    fn as_periodic(&self) -> Option<&dyn PeriodicSource> {
        Some(self)
    }
}
