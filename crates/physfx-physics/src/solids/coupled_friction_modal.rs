//! Two-way coupled LuGre/Stribeck nonlinear stick-slip friction + modal resonator bank
//! (`CoupledFrictionModal`).
//!
//! Executes inside an [`Oversampler`] substep loop with **sample-accurate, zero-block-delay
//! two-way coupling** between the dynamic LuGre bristle friction law and an internal bank of
//! up to 64 trapezoidal-integrated passive `f64` physical vibration modes:
//! - Each modal resonator uses the symplectic/passive trapezoidal (Tustin) update, collapsing
//!   all modes to a single instantaneous surface admittance $Y_{\text{total}}$ and free velocity
//!   $v_{\text{free}}$ (exact K-method contact coupling).
//! - The LuGre bristle state $z$ uses an unconditionally stable exact exponential integrator
//!   paired with safeguarded bracketed Newton-bisection to solve the implicit nonlinear contact
//!   velocity equation $v_{\text{rel}} + Y_{\text{total}} F_f(v_{\text{rel}}) = v_{\text{slide}} - v_{\text{free}}$
//!   in bounded $O(1)$ iterations per substep.
//! - Subtle deterministic `NodeRng` micro-asperity breaks symmetry from rest, naturally seeding
//!   self-sustained stick-slip squeals and bowed resonance while remaining strictly passive and
//!   energy-bounded over long horizons (60+ seconds).

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use physfx_core::dsp::{SvfMode, ZdfSvf, validate_block_finite};
use physfx_core::math::{TAU, clamp, exp, fabs, flush_denormal_f64, sin, sqrt};
use physfx_core::prelude::{
    AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, NodeRng, OnePoleSmoother,
    OversampleFactor, Oversampler, PortDirection, PortSpec, PortType, PrepareContext,
    ProcessContext, SampleRate, SignalDomain,
};

use crate::ParamMeta;
use crate::serde_oversample;
use crate::solids::materials::{MaterialKind, ModeSpec, expand_preset_modes, material_preset};

/// Maximum supported coupled modes in [`CoupledFrictionModal`].
pub const MAX_COUPLED_MODES: usize = 64;

/// Default coupled mode count.
const DEFAULT_COUPLED_MODES: usize = 16;

/// Normalized LuGre bristle stiffness $\sigma_0$ ($\text{m}^{-1}$).
const LUGRE_SIGMA0: f64 = 1.5e5;

/// Normalized LuGre bristle micro-damping $\sigma_1$ ($\text{s}/\text{m}$).
const LUGRE_SIGMA1: f64 = 0.02;

/// Normalized viscous sliding damping $\sigma_2$ ($\text{s}/\text{m}$).
const LUGRE_SIGMA2: f64 = 0.01;

/// Fast micro-asperity roughness modulation depth (surface pad/rotor grit irregularity).
const ASPERITY_FAST_DEPTH: f64 = 0.22;

/// Slow macroscopic rotor-warp / pad-chatter modulation depth (organic warble & squeal breakup).
const ASPERITY_SLOW_DEPTH: f64 = 0.24;

/// Calibrated acoustic radiation impedance factor ($\text{Pa} / (\text{m}/\text{s})$) converting
/// vibrating modal surface velocity into acoustic pressure at 1 m.
const ACOUSTIC_RADIATION_PA_PER_MPS: f64 = 12.0;

/// Maximum safeguarded root-finder iterations per substep (strict O(1) bounded work).
const MAX_SOLVER_ITERS: usize = 10;

fn default_coupled_mode_count() -> usize {
    DEFAULT_COUPLED_MODES
}

fn default_oversample_x4() -> OversampleFactor {
    OversampleFactor::X4
}

/// Init-time structural configuration for [`CoupledFrictionModal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CoupledFrictionModalConfig {
    /// Canonical material preset governing modal ratios and Rayleigh damping.
    pub material: MaterialKind,
    /// Number of coupled internal vibration modes (`1..=64`, default `16`).
    #[serde(default = "default_coupled_mode_count")]
    pub mode_count: usize,
    /// Localized substep oversampling factor (`1`, `2`, `4`, `8`, or `"X1"`..`"X8"`, default `X4`).
    #[serde(default = "default_oversample_x4", with = "serde_oversample")]
    pub oversample_factor: OversampleFactor,
}

impl Default for CoupledFrictionModalConfig {
    fn default() -> Self {
        Self {
            material: MaterialKind::Steel,
            mode_count: DEFAULT_COUPLED_MODES,
            oversample_factor: OversampleFactor::X4,
        }
    }
}

impl CoupledFrictionModalConfig {
    pub fn validate(&self) -> Result<(), DspError> {
        if self.mode_count == 0 || self.mode_count > MAX_COUPLED_MODES {
            return Err(DspError::InvalidConfig("mode_count must be in 1..=64"));
        }
        Ok(())
    }
}

/// Runtime modulatable parameters for [`CoupledFrictionModal`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CoupledFrictionModalParams {
    /// Macroscopic relative sliding velocity in m/s (`0.0..=50.0`, default `0.35`).
    pub slide_velocity_mps: f64,
    /// Contact normal load force in Newtons (`0.0..=10000.0`, default `40.0`).
    pub normal_force_n: f64,
    /// Static friction coefficient $\mu_s$ (`0.01..=3.0`, default `0.65`).
    pub mu_static: f64,
    /// Kinetic sliding friction coefficient $\mu_k$ (`0.01..=3.0`, default `0.35`).
    pub mu_kinetic: f64,
    /// Characteristic Stribeck transition velocity $v_s$ in m/s (`0.001..=10.0`, default `0.15`).
    pub stribeck_vel_mps: f64,
    /// Object size multiplier scaling modal frequencies inversely (`0.05..=20.0`, default `1.0`).
    pub size_scale: f64,
    /// Global multiplier on Rayleigh modal damping rates (`0.05..=50.0`, default `1.0`).
    pub damping_scale: f64,
}

impl Default for CoupledFrictionModalParams {
    fn default() -> Self {
        Self {
            slide_velocity_mps: 0.35,
            normal_force_n: 40.0,
            mu_static: 0.65,
            mu_kinetic: 0.35,
            stribeck_vel_mps: 0.15,
            size_scale: 1.0,
            damping_scale: 1.0,
        }
    }
}

impl CoupledFrictionModalParams {
    pub fn validate(&self) -> Result<(), DspError> {
        COUPLED_FRICTION_MODAL_PARAMS[0].validate(self.slide_velocity_mps)?;
        COUPLED_FRICTION_MODAL_PARAMS[1].validate(self.normal_force_n)?;
        COUPLED_FRICTION_MODAL_PARAMS[2].validate(self.mu_static)?;
        COUPLED_FRICTION_MODAL_PARAMS[3].validate(self.mu_kinetic)?;
        COUPLED_FRICTION_MODAL_PARAMS[4].validate(self.stribeck_vel_mps)?;
        COUPLED_FRICTION_MODAL_PARAMS[5].validate(self.size_scale)?;
        COUPLED_FRICTION_MODAL_PARAMS[6].validate(self.damping_scale)?;
        Ok(())
    }
}

/// Physical parameter metadata table for [`CoupledFrictionModal`].
pub static COUPLED_FRICTION_MODAL_PARAMS: [ParamMeta; 7] = [
    ParamMeta {
        id: 0,
        name: "slide_velocity_mps",
        default: 0.35,
        min: 0.0,
        max: 50.0,
        unit: "m/s",
        description: "Macroscopic sliding velocity driving two-way stick-slip contact excitation.",
    },
    ParamMeta {
        id: 1,
        name: "normal_force_n",
        default: 40.0,
        min: 0.0,
        max: 10_000.0,
        unit: "N",
        description: "Normal contact load force scaling LuGre friction torque and coupling stiffness.",
    },
    ParamMeta {
        id: 2,
        name: "mu_static",
        default: 0.65,
        min: 0.01,
        max: 3.0,
        unit: "dimensionless",
        description: "Static Coulomb friction coefficient mu_s (mu_static > mu_kinetic enables stick-slip).",
    },
    ParamMeta {
        id: 3,
        name: "mu_kinetic",
        default: 0.35,
        min: 0.01,
        max: 3.0,
        unit: "dimensionless",
        description: "Dynamic kinetic sliding friction coefficient mu_k.",
    },
    ParamMeta {
        id: 4,
        name: "stribeck_vel_mps",
        default: 0.15,
        min: 0.001,
        max: 10.0,
        unit: "m/s",
        description: "Stribeck characteristic velocity controlling transition from static to kinetic friction.",
    },
    ParamMeta {
        id: 5,
        name: "size_scale",
        default: 1.0,
        min: 0.05,
        max: 20.0,
        unit: "dimensionless",
        description: "Object size multiplier scaling modal frequencies inversely (f_k ~ 1 / size_scale).",
    },
    ParamMeta {
        id: 6,
        name: "damping_scale",
        default: 1.0,
        min: 0.05,
        max: 50.0,
        unit: "dimensionless",
        description: "Multiplier on frequency-dependent Rayleigh modal damping rates.",
    },
];

static COUPLED_FRICTION_MODAL_PORTS: [PortSpec; 1] = [PortSpec {
    name: "out",
    port_type: PortType::AudioMono,
    direction: PortDirection::Output,
    domain: SignalDomain::PressurePa,
}];

/// Static node descriptor for [`CoupledFrictionModal`].
pub static COUPLED_FRICTION_MODAL_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "CoupledFrictionModal",
    category: NodeCategory::SolidsContacts,
    summary: "Oversampled two-way coupled LuGre/Stribeck nonlinear stick-slip friction and passive f64 modal bank in calibrated Pascals.",
    ports: &COUPLED_FRICTION_MODAL_PORTS,
};

/// Single trapezoidal-integrated passive physical vibration mode coupled at the contact point.
#[derive(Clone, Copy, Debug, Default)]
struct CoupledMode {
    q: f64,          // modal displacement [m]
    u: f64,          // modal velocity [m/s]
    omega_sq: f64,   // omega_k^2 [rad^2/s^2]
    mass: f64,       // modal mass m_k [kg]
    phi: f64,        // contact participation / radiation gain
    rad_weight: f64, // acoustic radiation efficiency weight
    // Precomputed trapezoidal coefficients for current substep h:
    c_u: f64, // (1 - h*gamma - h^2*omega^2/4) / D
    c_q: f64, // (-h*omega^2) / D
    c_f: f64, // (h * phi) / (2 * mass * D)
    active: bool,
}

impl CoupledMode {
    #[inline]
    fn reset(&mut self) {
        self.q = 0.0;
        self.u = 0.0;
    }

    #[inline]
    fn mechanical_energy(&self) -> f64 {
        0.5 * self.mass * (self.u * self.u + self.omega_sq * self.q * self.q)
    }
}

/// Inner state executed inside the [`Oversampler`] substep loop so closure borrowing stays clean
/// and strictly zero-alloc.
#[derive(Clone, Debug)]
struct CoupledFrictionCore {
    material: MaterialKind,
    substep_rate: SampleRate,
    base_modes: Vec<ModeSpec>,
    modes: Vec<CoupledMode>,
    y_total: f64,
    // LuGre dynamic bristle state & previous step force/velocity
    bristle_z: f64,
    prev_force: f64,
    prev_v_rel: f64,
    // Smoothers (substep rate)
    slide_vel_sm: OnePoleSmoother,
    normal_force_sm: OnePoleSmoother,
    // Deterministic multi-scale micro-asperity + rotor-chatter + dry-friction scrape radiation
    rng_seed: [u8; 32],
    rng: NodeRng,
    asperity_fast: f64,
    asperity_fast_coeff: f64,
    asperity_slow: f64,
    asperity_slow_coeff: f64,
    chatter_phase: f64,
    scrape_lo_svf: ZdfSvf,
    scrape_mid_svf: ZdfSvf,
    scrape_hi_svf: ZdfSvf,
}

impl CoupledFrictionCore {
    fn new(material: MaterialKind) -> Self {
        Self {
            material,
            substep_rate: SampleRate::HZ_48000,
            base_modes: Vec::new(),
            modes: Vec::new(),
            y_total: 0.0,
            bristle_z: 0.0,
            prev_force: 0.0,
            prev_v_rel: 0.0,
            slide_vel_sm: OnePoleSmoother::new(0.35, 5.0, SampleRate::HZ_48000),
            normal_force_sm: OnePoleSmoother::new(40.0, 5.0, SampleRate::HZ_48000),
            rng_seed: [0u8; 32],
            rng: NodeRng::from_seed([0u8; 32]),
            asperity_fast: 0.0,
            asperity_fast_coeff: 0.9,
            asperity_slow: 0.0,
            asperity_slow_coeff: 0.999,
            chatter_phase: 0.0,
            scrape_lo_svf: ZdfSvf::new(),
            scrape_mid_svf: ZdfSvf::new(),
            scrape_hi_svf: ZdfSvf::new(),
        }
    }

    fn update_modal_coeffs(&mut self, params: &CoupledFrictionModalParams) {
        let sr_sub = self.substep_rate.as_f64();
        let h = self.substep_rate.inv_f64();
        let nyquist_safe = sr_sub * 0.42;
        let preset = material_preset(self.material);
        let inv_size = 1.0 / params.size_scale;
        let damp_scale = params.damping_scale;
        let base_mass = 0.25 * clamp(params.size_scale, 0.25, 4.0);

        let mut y_total = 0.0f64;
        for (idx, m_spec) in self.base_modes.iter().enumerate() {
            let mode = &mut self.modes[idx];
            // Subtle doublet/asymmetry splitting on rotating disc/pad modes produces authentic
            // ragged multi-partial brake-squeal beating instead of a pure single-sine whistle.
            let doublet_detune = if idx % 2 == 1 {
                1.0 + 0.0085 * (((idx / 2) % 3) as f64 + 1.0) * 0.5
            } else {
                1.0
            };
            let freq_hz = m_spec.freq_hz * inv_size * doublet_detune;
            if freq_hz >= nyquist_safe || freq_hz < 5.0 {
                mode.active = false;
                mode.q = 0.0;
                mode.u = 0.0;
                mode.c_u = 0.0;
                mode.c_q = 0.0;
                mode.c_f = 0.0;
                continue;
            }
            mode.active = true;
            let omega = TAU * freq_hz;
            let omega_sq = omega * omega;
            // High-Q disc/rotor friction resonance: scale recalibrated impact alpha0 gently
            // so stick-slip reliably self-excites at realistic brake loads and decays cleanly on stop.
            let gamma_base = 0.28 * preset.rayleigh_alpha0 + preset.rayleigh_beta * omega_sq;
            // Strictly positive damping bounded below critical damping for resonant squeal.
            let gamma = clamp(gamma_base * damp_scale, 0.25, 0.45 * omega);

            // Slightly increasing effective modal mass for higher bending modes keeps modal
            // participation realistic across the spectrum.
            let mass = base_mass * (1.0 + 0.05 * (idx as f64));
            // Emphasize upper-mid squeal modes (modes 2..10) slightly so multiple inharmonic
            // disc bending modes compete rather than locking purely onto mode 0.
            let mode_boost = if (1..=9).contains(&idx) { 1.18 } else { 1.0 };
            let phi = m_spec.gain * mode_boost;

            let half_h_omega_sq = 0.25 * h * h * omega_sq;
            let denom = 1.0 + h * gamma + half_h_omega_sq;
            let inv_denom = 1.0 / denom;

            mode.omega_sq = omega_sq;
            mode.mass = mass;
            mode.phi = phi;
            // Radiation efficiency rises smoothly with frequency above 150 Hz.
            mode.rad_weight = phi * (omega / (omega + TAU * 150.0));
            mode.c_u = (1.0 - h * gamma - half_h_omega_sq) * inv_denom;
            mode.c_q = (-h * omega_sq) * inv_denom;
            mode.c_f = (0.5 * h * phi / mass) * inv_denom;

            y_total += phi * mode.c_f;
        }
        self.y_total = y_total;

        // Configure dry-friction pad/rotor broadband scraping filters scaled by size_scale.
        let scrape_scale = clamp(inv_size, 0.35, 3.5);
        self.scrape_lo_svf.set_params(
            SvfMode::BandPass,
            clamp(280.0 * scrape_scale, 90.0, 900.0),
            0.9,
            0.0,
            self.substep_rate,
        );
        self.scrape_mid_svf.set_params(
            SvfMode::BandPass,
            clamp(1950.0 * scrape_scale, 600.0, sr_sub * 0.25),
            1.15,
            0.0,
            self.substep_rate,
        );
        self.scrape_hi_svf.set_params(
            SvfMode::BandPass,
            clamp(5200.0 * scrape_scale, 1800.0, sr_sub * 0.32),
            0.95,
            0.0,
            self.substep_rate,
        );
    }

    /// Evaluates the exact exponential-integrated LuGre bristle state and passive friction force
    /// at trial relative velocity `v_rel`, returning `(force_n, z_new)`.
    #[inline]
    fn eval_lugre_force(
        &self,
        v_rel: f64,
        f_n: f64,
        params: &CoupledFrictionModalParams,
        asperity_factor: f64,
        h: f64,
    ) -> (f64, f64) {
        if f_n <= 0.0 {
            return (0.0, self.bristle_z);
        }
        let mu_s = params.mu_static;
        let mu_k = params.mu_kinetic;
        let v_s = params.stribeck_vel_mps;
        let abs_v = fabs(v_rel);
        // Stribeck curve: mu_ss(v) = mu_k + (mu_s - mu_k) * exp(-|v| / v_s), modulated by micro-asperity.
        let stribeck = exp(-clamp(abs_v / v_s, 0.0, 60.0));
        let mu_ss = clamp(
            (mu_k + (mu_s - mu_k) * stribeck) * asperity_factor,
            1.0e-4,
            4.0,
        );

        let z_new = if abs_v > 1.0e-14 {
            let sign_v = if v_rel >= 0.0 { 1.0 } else { -1.0 };
            let z_ss = sign_v * (mu_ss / LUGRE_SIGMA0);
            let rate = LUGRE_SIGMA0 * abs_v / mu_ss;
            let decay = exp(-clamp(rate * h, 0.0, 60.0));
            z_ss + (self.bristle_z - z_ss) * decay
        } else {
            self.bristle_z
        };

        // Passive bristle damping factor: strictly non-negative so v_rel * F_damp >= 0 always.
        let sign_v = if v_rel >= 0.0 { 1.0 } else { -1.0 };
        let r_z = (LUGRE_SIGMA0 * z_new * sign_v) / mu_ss;
        let damp_factor = clamp(1.0 - r_z, 0.0, 2.0);

        let force =
            f_n * (LUGRE_SIGMA0 * z_new + (LUGRE_SIGMA1 * damp_factor + LUGRE_SIGMA2) * v_rel);
        (force, z_new)
    }

    #[inline]
    fn step_substep(&mut self, params: &CoupledFrictionModalParams) -> f64 {
        let h = self.substep_rate.inv_f64();
        let v_slide = self.slide_vel_sm.next_sample();
        let f_n = self.normal_force_sm.next_sample();

        // Update two-timescale stochastic pad/rotor surface roughness + wheel-runout chatter
        // (strictly vanishes when stationary or unloaded so passive decay & zero-force silence hold).
        let asp_n1 = self.rng.next_bipolar_f64();
        let asp_n2 = self.rng.next_bipolar_f64();
        self.asperity_fast = flush_denormal_f64(
            self.asperity_fast_coeff * self.asperity_fast
                + (1.0 - self.asperity_fast_coeff) * asp_n1,
        );
        self.asperity_slow = flush_denormal_f64(
            self.asperity_slow_coeff * self.asperity_slow
                + (1.0 - self.asperity_slow_coeff) * asp_n2,
        );
        // Wheel rotation runout modulation (~5..25 Hz proportional to slide speed).
        let runout_hz = clamp(2.8 * fabs(v_slide) / params.size_scale.max(0.2), 0.0, 35.0);
        self.chatter_phase += TAU * runout_hz * h;
        if self.chatter_phase >= TAU {
            self.chatter_phase -= TAU;
        }
        let slide_activity = clamp(fabs(v_slide) / 0.02, 0.0, 1.0);
        let runout_mod = 0.14 * sin(self.chatter_phase);
        let asperity_factor = clamp(
            1.0 + slide_activity
                * (ASPERITY_FAST_DEPTH * self.asperity_fast
                    + ASPERITY_SLOW_DEPTH * self.asperity_slow
                    + runout_mod),
            0.55,
            1.55,
        );
        let f_n_eff = f_n * clamp(1.0 + slide_activity * (0.16 * self.asperity_slow + runout_mod), 0.65, 1.40);

        // 1. Compute instantaneous free surface velocity v_free from current modal state & F^n.
        let mut v_free = 0.0f64;
        for mode in self.modes.iter() {
            if mode.active {
                let u_free = mode.c_u * mode.u + mode.c_q * mode.q + mode.c_f * self.prev_force;
                v_free += mode.phi * u_free;
            }
        }

        // 2. Solve implicit two-way coupled contact equation:
        //      R(v_rel) = v_rel + Y_total * F_f(v_rel) - (v_slide - v_free) = 0
        let v_rhs = v_slide - v_free;
        let y_tot = self.y_total;

        let (v_rel_sol, force_sol, z_sol) = if f_n_eff <= 0.0 || y_tot <= 0.0 {
            let (f0, z0) = self.eval_lugre_force(v_rhs, f_n_eff, params, asperity_factor, h);
            (v_rhs, f0, z0)
        } else {
            let f_max_elastic = f_n_eff * params.mu_static.max(params.mu_kinetic) * 1.6;
            let mut lo = (v_rhs - y_tot * f_max_elastic).min(0.0) - 1.0;
            let mut hi = (v_rhs + y_tot * f_max_elastic).max(0.0) + 1.0;

            let eval_r = |v: f64| -> (f64, f64, f64) {
                let (f, z) = self.eval_lugre_force(v, f_n_eff, params, asperity_factor, h);
                (v + y_tot * f - v_rhs, f, z)
            };

            let mut v = clamp(self.prev_v_rel, lo, hi);
            let (mut r, mut f_cur, mut z_cur) = eval_r(v);

            for _ in 0..MAX_SOLVER_ITERS {
                if fabs(r) <= 1.0e-10 * (1.0 + fabs(v_rhs)) || (hi - lo) <= 1.0e-12 {
                    break;
                }
                if r < 0.0 {
                    lo = v;
                } else {
                    hi = v;
                }

                // Safeguarded Newton step using local finite-difference slope; fallback to bisection.
                let dv = 1.0e-6 * (1.0 + fabs(v));
                let (r_plus, _, _) = eval_r(v + dv);
                let dr_dv = (r_plus - r) / dv;
                let v_next = if dr_dv > 1.0e-9 {
                    let cand = v - r / dr_dv;
                    if cand > lo && cand < hi {
                        cand
                    } else {
                        0.5 * (lo + hi)
                    }
                } else {
                    0.5 * (lo + hi)
                };

                v = v_next;
                let (r_n, f_n_val, z_n) = eval_r(v);
                r = r_n;
                f_cur = f_n_val;
                z_cur = z_n;
            }
            (v, f_cur, z_cur)
        };

        self.bristle_z = flush_denormal_f64(z_sol);
        self.prev_v_rel = flush_denormal_f64(v_rel_sol);

        // 3. Advance all modal states with exact trapezoidal rule using F^{n+1} = force_sol.
        let mut rad_vel = 0.0f64;
        for mode in self.modes.iter_mut() {
            if mode.active {
                let u_prev = mode.u;
                let u_new = flush_denormal_f64(
                    mode.c_u * u_prev
                        + mode.c_q * mode.q
                        + mode.c_f * (self.prev_force + force_sol),
                );
                let q_new = flush_denormal_f64(mode.q + 0.5 * h * (u_new + u_prev));
                mode.u = u_new;
                mode.q = q_new;
                rad_vel += mode.rad_weight * u_new;
            }
        }
        self.prev_force = flush_denormal_f64(force_sol);

        // 4. Direct broadband dry-friction pad/rotor scraping & grinding radiation
        // strictly coupled to active slip speed & normal load (zero when stopped or unloaded).
        let scrape_drive = if f_n_eff > 0.0 && slide_activity > 1.0e-6 {
            let slip = fabs(v_rel_sol).min(8.0);
            let load_scale = sqrt(f_n_eff.min(2000.0) / 40.0);
            slide_activity * load_scale * sqrt(slip) * (0.65 + 0.55 * fabs(self.asperity_fast))
        } else {
            0.0
        };
        let sn = self.rng.next_bipolar_f64() * scrape_drive;
        let scrape_pa = 0.55 * self.scrape_lo_svf.process_sample(sn)
            + 0.85 * self.scrape_mid_svf.process_sample(sn)
            + 0.50 * self.scrape_hi_svf.process_sample(sn);

        flush_denormal_f64(ACOUSTIC_RADIATION_PA_PER_MPS * rad_vel + scrape_pa)
    }

    fn total_energy(&self) -> f64 {
        let mut e = 0.0f64;
        for mode in self.modes.iter() {
            if mode.active {
                e += mode.mechanical_energy();
            }
        }
        e
    }
}

/// Oversampled two-way coupled LuGre/Stribeck nonlinear stick-slip friction + modal resonator bank
/// (`AudioMono`, calibrated `PressurePa`).
#[derive(Clone, Debug)]
pub struct CoupledFrictionModal {
    config: CoupledFrictionModalConfig,
    params: CoupledFrictionModalParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    oversampler: Oversampler,
    zero_in: Vec<f32>,
    core: CoupledFrictionCore,
    coeffs_dirty: bool,
}

impl CoupledFrictionModal {
    /// Creates a new [`CoupledFrictionModal`] after validating `config` and `params`.
    pub fn new(
        config: CoupledFrictionModalConfig,
        params: CoupledFrictionModalParams,
    ) -> Result<Self, DspError> {
        config.validate()?;
        params.validate()?;
        Ok(Self {
            config,
            params,
            sample_rate: SampleRate::HZ_48000,
            max_block_size: 0,
            oversampler: Oversampler::new(config.oversample_factor, 0),
            zero_in: Vec::new(),
            core: CoupledFrictionCore::new(config.material),
            coeffs_dirty: true,
        })
    }

    /// Returns static parameter metadata for schema generation and validation.
    pub fn param_meta() -> &'static [ParamMeta] {
        &COUPLED_FRICTION_MODAL_PARAMS
    }

    pub fn config(&self) -> &CoupledFrictionModalConfig {
        &self.config
    }

    pub fn params(&self) -> &CoupledFrictionModalParams {
        &self.params
    }

    /// Returns instantaneous total modal mechanical energy (Joules) for passivity checks.
    pub fn total_modal_energy(&self) -> f64 {
        self.core.total_energy()
    }
}

impl DspNode for CoupledFrictionModal {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &COUPLED_FRICTION_MODAL_DESCRIPTOR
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
        self.core.substep_rate = sub_sr;
        self.core.material = self.config.material;

        let preset = material_preset(self.config.material);
        self.core.base_modes = expand_preset_modes(preset, self.config.mode_count);
        self.core.modes = vec![CoupledMode::default(); self.core.base_modes.len()];
        self.core.update_modal_coeffs(&self.params);

        self.core.slide_vel_sm = OnePoleSmoother::new(self.params.slide_velocity_mps, 5.0, sub_sr);
        self.core.normal_force_sm = OnePoleSmoother::new(self.params.normal_force_n, 5.0, sub_sr);

        self.core.rng_seed =
            NodeRng::derive_seed(ctx.global_seed, "node", &ctx.node_id, ctx.variation_index);
        self.core.rng = NodeRng::from_seed(self.core.rng_seed);
        // Two-timescale roughness: ~650 Hz pad grit + ~12 Hz macroscopic rotor chatter.
        self.core.asperity_fast_coeff = exp(-TAU * 650.0 * sub_sr.inv_f64());
        self.core.asperity_slow_coeff = exp(-TAU * 12.0 * sub_sr.inv_f64());
        self.core.asperity_fast = 0.0;
        self.core.asperity_slow = 0.0;
        self.core.chatter_phase = 0.0;
        self.core.scrape_lo_svf.reset();
        self.core.scrape_mid_svf.reset();
        self.core.scrape_hi_svf.reset();
        self.core.bristle_z = 0.0;
        self.core.prev_force = 0.0;
        self.core.prev_v_rel = self.params.slide_velocity_mps;
        self.coeffs_dirty = false;
        Ok(())
    }

    fn reset(&mut self) {
        self.oversampler.reset();
        for mode in self.core.modes.iter_mut() {
            mode.reset();
        }
        self.core.bristle_z = 0.0;
        self.core.prev_force = 0.0;
        self.core.prev_v_rel = self.params.slide_velocity_mps;
        self.core.asperity_fast = 0.0;
        self.core.asperity_slow = 0.0;
        self.core.chatter_phase = 0.0;
        self.core.scrape_lo_svf.reset();
        self.core.scrape_mid_svf.reset();
        self.core.scrape_hi_svf.reset();
        self.core.rng = NodeRng::from_seed(self.core.rng_seed);
        self.core.slide_vel_sm.reset(self.params.slide_velocity_mps);
        self.core.normal_force_sm.reset(self.params.normal_force_n);
        self.core.update_modal_coeffs(&self.params);
        self.coeffs_dirty = false;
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
                node: COUPLED_FRICTION_MODAL_DESCRIPTOR.type_name,
            })?;
        if out.len() < frames {
            return Err(DspError::PortMismatch {
                node: COUPLED_FRICTION_MODAL_DESCRIPTOR.type_name,
            });
        }
        if frames == 0 {
            return Ok(());
        }

        if self.coeffs_dirty {
            self.core.update_modal_coeffs(&self.params);
            self.coeffs_dirty = false;
        }

        let params = self.params;
        let core = &mut self.core;
        self.oversampler
            .process_block(&self.zero_in[..frames], &mut out[..frames], |sub_buf| {
                for s in sub_buf.iter_mut() {
                    *s = core.step_substep(&params);
                }
            });

        if let Err(sample_offset) = validate_block_finite(&out[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "slide_velocity_mps" => Some(0),
            "normal_force_n" => Some(1),
            "mu_static" => Some(2),
            "mu_kinetic" => Some(3),
            "stribeck_vel_mps" => Some(4),
            "size_scale" => Some(5),
            "damping_scale" => Some(6),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        let meta = COUPLED_FRICTION_MODAL_PARAMS
            .get(id)
            .ok_or(DspError::UnknownParam(
                "unknown CoupledFrictionModal param id",
            ))?;
        let valid = meta.validate(value)?;
        match id {
            0 => {
                self.params.slide_velocity_mps = valid;
                self.core.slide_vel_sm.set_target(valid);
            }
            1 => {
                self.params.normal_force_n = valid;
                self.core.normal_force_sm.set_target(valid);
            }
            2 => self.params.mu_static = valid,
            3 => self.params.mu_kinetic = valid,
            4 => self.params.stribeck_vel_mps = valid,
            5 => {
                self.params.size_scale = valid;
                self.coeffs_dirty = true;
            }
            6 => {
                self.params.damping_scale = valid;
                self.coeffs_dirty = true;
            }
            _ => {
                return Err(DspError::UnknownParam(
                    "unknown CoupledFrictionModal param id",
                ));
            }
        }
        Ok(())
    }
}
