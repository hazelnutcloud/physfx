//! Parallel damped modal resonator bank (`ModalBank`) supporting up to 256 strictly passive
//! `f64` 2nd-order coupled-form resonators processed in 4-wide chunks, with Rayleigh/viscoelastic
//! frequency-dependent damping, spatial modal participation $\phi_k(x)$, and optional broadband
//! high-frequency contact residual.

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use physfx_core::dsp::{SvfMode, ZdfSvf, validate_block_finite};
use physfx_core::math::{PI, TAU, clamp, cos, exp, fabs, flush_denormal_f64, sin, sqrt};
use physfx_core::prelude::{
    AudioSlice, AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, NodeRng,
    PortDirection, PortSpec, PortType, PrepareContext, ProcessContext, SampleRate, SignalDomain,
};

use crate::ParamMeta;
use crate::solids::materials::{MaterialKind, ModeSpec, expand_preset_modes, material_preset};

/// Maximum supported number of parallel modal resonators.
pub const MAX_MODAL_MODES: usize = 256;

/// Default mode count when `mode_count` is omitted from configuration.
const DEFAULT_MODE_COUNT: usize = 32;

/// Strict upper bound on discrete pole radius guaranteeing unconditional passivity ($r_k < 1$).
const MAX_POLE_RADIUS: f64 = 1.0 - 1.0e-7;

/// Minimum continuous-time damping rate ($\text{s}^{-1}$).
const MIN_DAMPING_RATE: f64 = 0.01;

/// Natural log of 1000 ($60\text{ dB}$ decay constant $\ln(1000)$).
const LN_1000: f64 = 6.907_755_278_982_137;

/// Reference angular coupling frequency ($\omega_{\text{norm}} = 2\pi \cdot 500\text{ Hz}$)
/// providing sample-rate-invariant Pascal coupling from continuous excitation inputs.
const INPUT_COUPLING_OMEGA_NORM: f64 = TAU * 500.0;

/// Calibrated acoustic strike reference pressure in Pascals for discrete `trigger` velocity `1.0`.
const TRIGGER_REF_PA: f64 = 20.0;

fn default_mode_count() -> usize {
    DEFAULT_MODE_COUNT
}

/// Init-time structural configuration for [`ModalBank`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModalBankConfig {
    pub material: MaterialKind,
    #[serde(default = "default_mode_count")]
    pub mode_count: usize,
    /// Optional custom modal table overriding the canonical material preset frequencies/gains.
    #[serde(default)]
    pub modes: Vec<ModeSpec>,
}

impl Default for ModalBankConfig {
    fn default() -> Self {
        Self {
            material: MaterialKind::Steel,
            mode_count: DEFAULT_MODE_COUNT,
            modes: Vec::new(),
        }
    }
}

impl ModalBankConfig {
    pub fn validate(&self) -> Result<(), DspError> {
        if self.mode_count == 0 || self.mode_count > MAX_MODAL_MODES {
            return Err(DspError::InvalidConfig("mode_count must be in 1..=256"));
        }
        if self.modes.len() > MAX_MODAL_MODES {
            return Err(DspError::InvalidConfig(
                "custom modes count must not exceed 256",
            ));
        }
        for mode in self.modes.iter() {
            mode.validate()?;
        }
        Ok(())
    }
}

/// Runtime modulatable parameters for [`ModalBank`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModalBankParams {
    /// Characteristic object size multiplier (scales all modal frequencies inversely as $1/\text{size\_scale}$).
    pub size_scale: f64,
    /// Global multiplier on Rayleigh/viscoelastic damping rates $\gamma_k$.
    pub damping_scale: f64,
    /// Stiffness dispersion stretching upper modal frequencies upward.
    pub inharmonicity: f64,
    /// Normalized strike location in `0.0..=1.0` driving spatial participation $\phi_k(x)$.
    pub strike_position: f64,
    /// Mix gain (`0.0..=1.0`) for optional high-frequency broadband contact residual burst.
    pub residual_mix: f64,
}

impl Default for ModalBankParams {
    fn default() -> Self {
        Self {
            size_scale: 1.0,
            damping_scale: 1.0,
            inharmonicity: 0.0,
            strike_position: 0.35,
            residual_mix: 0.0,
        }
    }
}

impl ModalBankParams {
    pub fn validate(&self) -> Result<(), DspError> {
        MODAL_BANK_PARAMS[0].validate(self.size_scale)?;
        MODAL_BANK_PARAMS[1].validate(self.damping_scale)?;
        MODAL_BANK_PARAMS[2].validate(self.inharmonicity)?;
        MODAL_BANK_PARAMS[3].validate(self.strike_position)?;
        MODAL_BANK_PARAMS[4].validate(self.residual_mix)?;
        Ok(())
    }
}

/// Physical parameter metadata table for [`ModalBank`].
pub static MODAL_BANK_PARAMS: [ParamMeta; 5] = [
    ParamMeta {
        id: 0,
        name: "size_scale",
        default: 1.0,
        min: 0.05,
        max: 20.0,
        unit: "dimensionless",
        description: "Characteristic object size multiplier (inverse frequency scale: f_k ~ 1 / size_scale).",
    },
    ParamMeta {
        id: 1,
        name: "damping_scale",
        default: 1.0,
        min: 0.05,
        max: 50.0,
        unit: "dimensionless",
        description: "Multiplier on frequency-dependent Rayleigh/viscoelastic damping rates gamma_k.",
    },
    ParamMeta {
        id: 2,
        name: "inharmonicity",
        default: 0.0,
        min: 0.0,
        max: 5.0,
        unit: "dimensionless",
        description: "Dispersion stiffness parameter stretching upper modal partials upward.",
    },
    ParamMeta {
        id: 3,
        name: "strike_position",
        default: 0.35,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Normalized strike position along the body driving spatial participation phi_k(x).",
    },
    ParamMeta {
        id: 4,
        name: "residual_mix",
        default: 0.0,
        min: 0.0,
        max: 1.0,
        unit: "dimensionless",
        description: "Mix amount for optional high-frequency broadband contact residual burst.",
    },
];

static MODAL_BANK_PORTS: [PortSpec; 3] = [
    PortSpec {
        name: "in",
        port_type: PortType::AudioMono,
        direction: PortDirection::Input,
        domain: SignalDomain::PressurePa,
    },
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

/// Static node descriptor for [`ModalBank`].
pub static MODAL_BANK_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "ModalBank",
    category: NodeCategory::SolidsContacts,
    summary: "Up to 256 strictly passive 4-wide f64 damped modal resonators with material presets, Rayleigh damping, and strike-position spatial weighting.",
    ports: &MODAL_BANK_PORTS,
};

/// 4-wide SoA resonator chunk for cache-local auto-vectorizable `f64` modal updates.
///
/// Uses coupled-form complex rotation state `(u, v)`:
/// - `u[n] = rc * u[n-1] - rs * v[n-1] + b * x[n]`
/// - `v[n] = rs * u[n-1] + rc * v[n-1]`
///
/// Because `rc^2 + rs^2 = r^2 < 1` (and any convex linear ramp between two passive poles remains
/// strictly inside the unit disk), the Lyapunov energy `u^2 + v^2` is strictly passive even under
/// rapid real-time modulation.
#[derive(Clone, Copy, Debug, Default)]
struct ModalChunk4 {
    u: [f64; 4],
    v: [f64; 4],
    rc: [f64; 4],
    rs: [f64; 4],
    in_gain: [f64; 4],
    trig_gain: [f64; 4],
    target_rc: [f64; 4],
    target_rs: [f64; 4],
    target_in_gain: [f64; 4],
    target_trig_gain: [f64; 4],
}

/// Parallel damped modal bank (`in` + `trigger` -> `out`, calibrated `PressurePa`).
#[derive(Clone, Debug)]
pub struct ModalBank {
    config: ModalBankConfig,
    params: ModalBankParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    base_modes: Vec<ModeSpec>,
    base_fundamental_hz: f64,
    chunks: Vec<ModalChunk4>,
    coeffs_dirty: bool,
    // Broadband contact residual state (zero-alloc after prepare): dual-band clack + crunch.
    rng_seed: [u8; 32],
    rng: NodeRng,
    residual_env: f64,
    residual_decay_coeff: f64,
    residual_filter: ZdfSvf,
    residual_body_filter: ZdfSvf,
    prev_in_sample: f64,
}

impl ModalBank {
    /// Creates a new [`ModalBank`] after validating `config` and `params`.
    pub fn new(config: ModalBankConfig, params: ModalBankParams) -> Result<Self, DspError> {
        config.validate()?;
        params.validate()?;
        Ok(Self {
            config,
            params,
            sample_rate: SampleRate::HZ_48000,
            max_block_size: 0,
            base_modes: Vec::new(),
            base_fundamental_hz: 440.0,
            chunks: Vec::new(),
            coeffs_dirty: true,
            rng_seed: [0u8; 32],
            rng: NodeRng::from_seed([0u8; 32]),
            residual_env: 0.0,
            residual_decay_coeff: 0.0,
            residual_filter: ZdfSvf::new(),
            residual_body_filter: ZdfSvf::new(),
            prev_in_sample: 0.0,
        })
    }

    /// Returns static parameter metadata for schema generation and validation.
    pub fn param_meta() -> &'static [ParamMeta] {
        &MODAL_BANK_PARAMS
    }

    pub fn config(&self) -> &ModalBankConfig {
        &self.config
    }

    pub fn params(&self) -> &ModalBankParams {
        &self.params
    }

    /// Returns the active number of configured modes (`1..=256`).
    pub fn active_mode_count(&self) -> usize {
        self.base_modes.len()
    }

    /// Returns the instantaneous total modal state energy $\sum_k (u_k^2 + v_k^2)$.
    ///
    /// Useful for passivity verification: during free decay (`in == 0`, no triggers),
    /// this quantity is strictly monotonically non-increasing on every sample.
    pub fn total_modal_energy(&self) -> f64 {
        let mut energy = 0.0f64;
        for chunk in self.chunks.iter() {
            for lane in 0..4 {
                energy += chunk.u[lane] * chunk.u[lane] + chunk.v[lane] * chunk.v[lane];
            }
        }
        energy
    }

    /// Computes target coefficients for all active modes (zero heap allocations).
    fn compute_target_coeffs(&mut self, snap_immediately: bool) {
        let sr = self.sample_rate.as_f64();
        let dt = self.sample_rate.inv_f64();
        let nyquist_safe = sr * 0.485;
        let preset = material_preset(self.config.material);

        let inv_size = 1.0 / self.params.size_scale;
        let damp_scale = self.params.damping_scale;
        let inharm = self.params.inharmonicity;
        // Map strike_position [0, 1] -> [0.05, 0.95] preserving exact center 0.50 -> 0.50
        // (so center strikes cancel even eigenmodes while edge strikes remain energetic).
        let x_eff = 0.05 + 0.90 * self.params.strike_position;
        let f0_base = if self.base_fundamental_hz > 0.0 {
            self.base_fundamental_hz
        } else {
            preset.base_freq_hz
        };

        // Update broadband contact residual filters (crisp HF contact transient + mid-high body grit).
        let res_cutoff = clamp(preset.residual_cutoff_hz * inv_size, 400.0, sr * 0.36);
        self.residual_filter.set_params(
            SvfMode::BandPass,
            clamp(res_cutoff * 1.45, 800.0, sr * 0.38),
            0.75,
            0.0,
            self.sample_rate,
        );
        self.residual_body_filter.set_params(
            SvfMode::BandPass,
            clamp(res_cutoff * 0.55, 280.0, sr * 0.25),
            0.90,
            0.0,
            self.sample_rate,
        );
        let res_tau_s = clamp(
            (preset.residual_decay_ms * 1.0e-3) / sqrt(damp_scale),
            5.0e-4,
            0.05,
        );
        self.residual_decay_coeff = exp(-dt / res_tau_s);

        let active_count = self.base_modes.len();
        for (chunk_idx, chunk) in self.chunks.iter_mut().enumerate() {
            for lane in 0..4 {
                let mode_idx = chunk_idx * 4 + lane;
                if mode_idx >= active_count {
                    chunk.target_rc[lane] = 0.0;
                    chunk.target_rs[lane] = 0.0;
                    chunk.target_in_gain[lane] = 0.0;
                    chunk.target_trig_gain[lane] = 0.0;
                    if snap_immediately {
                        chunk.rc[lane] = 0.0;
                        chunk.rs[lane] = 0.0;
                        chunk.in_gain[lane] = 0.0;
                        chunk.trig_gain[lane] = 0.0;
                    }
                    continue;
                }

                let m = &self.base_modes[mode_idx];
                let ratio_to_f0 = m.freq_hz / f0_base;
                let stretch_term = if ratio_to_f0 > 1.0 {
                    ratio_to_f0 * ratio_to_f0 - 1.0
                } else {
                    0.0
                };
                let freq_hz = m.freq_hz * inv_size * sqrt(1.0 + 0.02 * inharm * stretch_term);

                let (rc, rs, gain_eff) = if freq_hz >= nyquist_safe {
                    // Mute modes above safe Nyquist threshold while keeping pole safely damped.
                    (0.0, 0.0, 0.0)
                } else {
                    let f_clamped = clamp(freq_hz, 1.0, nyquist_safe);
                    let omega = TAU * f_clamped;

                    // Frequency-dependent Rayleigh/viscoelastic damping:
                    // Scale beta sublinearly with sqrt(damp_scale) when damping_scale > 1 so
                    // increasing damping shortens body sustain without wiping out metallic HF shimmer.
                    let gamma = if let Some(zeta) = m.damping_ratio {
                        clamp(zeta * omega * damp_scale, MIN_DAMPING_RATE, 1.0e8)
                    } else if let Some(t60) = m.t60_s {
                        clamp((LN_1000 / t60) * damp_scale, MIN_DAMPING_RATE, 1.0e8)
                    } else {
                        let beta_scale = if damp_scale > 1.0 {
                            sqrt(damp_scale)
                        } else {
                            damp_scale
                        };
                        clamp(
                            preset.rayleigh_alpha0 * damp_scale
                                + preset.rayleigh_beta * omega * omega * beta_scale,
                            MIN_DAMPING_RATE,
                            1.0e8,
                        )
                    };

                    // Strictly passive pole radius r < 1.
                    let r = clamp(exp(-gamma * dt), 0.0, MAX_POLE_RADIUS);
                    let omega_d = if gamma < omega {
                        sqrt(omega * omega - gamma * gamma)
                    } else {
                        0.0
                    };
                    let theta = clamp(omega_d * dt, 0.0, PI * 0.97);
                    (r * cos(theta), r * sin(theta), m.gain)
                };

                // Spatial modal participation factor phi_k(x):
                // Reduces to sin(pi * (k + 1) * x_eff) at default shape_pos = 0.5.
                let phase_shift = PI * (m.shape_pos - 0.5);
                let phi = sin(PI * ((mode_idx + 1) as f64) * x_eff + phase_shift);

                let mode_amp = gain_eff * phi;
                chunk.target_rc[lane] = rc;
                chunk.target_rs[lane] = rs;
                chunk.target_in_gain[lane] = mode_amp * (INPUT_COUPLING_OMEGA_NORM * dt);
                chunk.target_trig_gain[lane] = mode_amp * TRIGGER_REF_PA;

                if snap_immediately {
                    chunk.rc[lane] = rc;
                    chunk.rs[lane] = rs;
                    chunk.in_gain[lane] = chunk.target_in_gain[lane];
                    chunk.trig_gain[lane] = chunk.target_trig_gain[lane];
                }
            }
        }
        self.coeffs_dirty = false;
    }
}

impl DspNode for ModalBank {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &MODAL_BANK_DESCRIPTOR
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

        let preset = material_preset(self.config.material);
        self.base_modes = if self.config.modes.is_empty() {
            expand_preset_modes(preset, self.config.mode_count)
        } else {
            self.config.modes.clone()
        };

        self.base_fundamental_hz = self
            .base_modes
            .iter()
            .map(|m| m.freq_hz)
            .fold(f64::INFINITY, f64::min);
        if !self.base_fundamental_hz.is_finite() || self.base_fundamental_hz <= 0.0 {
            self.base_fundamental_hz = preset.base_freq_hz;
        }

        let num_chunks = self.base_modes.len().div_ceil(4);
        self.chunks = vec![ModalChunk4::default(); num_chunks];

        self.rng_seed =
            NodeRng::derive_seed(ctx.global_seed, "node", &ctx.node_id, ctx.variation_index);
        self.rng = NodeRng::from_seed(self.rng_seed);
        self.residual_env = 0.0;
        self.prev_in_sample = 0.0;
        self.residual_filter.reset();
        self.residual_body_filter.reset();

        self.compute_target_coeffs(true);
        Ok(())
    }

    fn reset(&mut self) {
        for chunk in self.chunks.iter_mut() {
            chunk.u = [0.0; 4];
            chunk.v = [0.0; 4];
        }
        self.rng = NodeRng::from_seed(self.rng_seed);
        self.residual_env = 0.0;
        self.prev_in_sample = 0.0;
        self.residual_filter.reset();
        self.residual_body_filter.reset();
        self.compute_target_coeffs(true);
    }

    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let frames = ctx.block_frames;
        if self.max_block_size > 0 && frames > self.max_block_size {
            return Err(DspError::BlockTooLarge {
                actual: frames,
                max: self.max_block_size,
            });
        }
        let in_slice: Option<&[f32]> = match ctx.audio_in.first() {
            None => None,
            Some(AudioSlice::Mono(s)) => {
                if s.len() < frames {
                    return Err(DspError::PortMismatch {
                        node: MODAL_BANK_DESCRIPTOR.type_name,
                    });
                }
                Some(&s[..frames])
            }
            Some(AudioSlice::Stereo(_, _)) => {
                return Err(DspError::PortMismatch {
                    node: MODAL_BANK_DESCRIPTOR.type_name,
                });
            }
        };
        let out = ctx
            .audio_out
            .first_mut()
            .and_then(AudioSliceMut::as_mono_mut)
            .ok_or(DspError::PortMismatch {
                node: MODAL_BANK_DESCRIPTOR.type_name,
            })?;
        if out.len() < frames {
            return Err(DspError::PortMismatch {
                node: MODAL_BANK_DESCRIPTOR.type_name,
            });
        }

        if frames == 0 {
            return Ok(());
        }

        let mut ramp_coeffs = false;
        if self.coeffs_dirty {
            // If resonators are silent, snap immediately so initial trigger sees exact target;
            // if actively ringing, ramp linearly across this block (convexity preserves r < 1).
            let silent = self.total_modal_energy() == 0.0;
            self.compute_target_coeffs(silent);
            ramp_coeffs = !silent;
        }

        let inv_frames = 1.0 / (frames as f64);
        let has_events = !ctx.events.is_empty();
        let residual_mix = self.params.residual_mix;
        let res_decay = self.residual_decay_coeff;

        for (sample_idx, out_sample) in out[..frames].iter_mut().enumerate() {
            let x_in = match in_slice {
                Some(s) => s[sample_idx] as f64,
                None => 0.0,
            };

            let mut trig_vel = 0.0f64;
            if has_events {
                for ev in ctx.events.iter() {
                    if ev.sample_offset == sample_idx {
                        let v = if ev.payload.velocity.is_finite() {
                            clamp(ev.payload.velocity, 0.0, 10.0)
                        } else {
                            0.0
                        };
                        trig_vel += v;
                    }
                }
            }

            let mut modal_sum = 0.0f64;
            let ramp_t = if ramp_coeffs {
                ((sample_idx + 1) as f64) * inv_frames
            } else {
                1.0
            };

            // Process 4-wide chunks in deterministic sequential order.
            for chunk in self.chunks.iter_mut() {
                for lane in 0..4 {
                    let (rc, rs, in_g, trig_g) = if ramp_coeffs {
                        let rc = chunk.rc[lane] + (chunk.target_rc[lane] - chunk.rc[lane]) * ramp_t;
                        let rs = chunk.rs[lane] + (chunk.target_rs[lane] - chunk.rs[lane]) * ramp_t;
                        let in_g = chunk.in_gain[lane]
                            + (chunk.target_in_gain[lane] - chunk.in_gain[lane]) * ramp_t;
                        let trig_g = chunk.trig_gain[lane]
                            + (chunk.target_trig_gain[lane] - chunk.trig_gain[lane]) * ramp_t;
                        (rc, rs, in_g, trig_g)
                    } else {
                        (
                            chunk.rc[lane],
                            chunk.rs[lane],
                            chunk.in_gain[lane],
                            chunk.trig_gain[lane],
                        )
                    };

                    let u_prev = chunk.u[lane];
                    let v_prev = chunk.v[lane];
                    let excite = in_g * x_in + trig_g * trig_vel;
                    let u_new = flush_denormal_f64(rc * u_prev - rs * v_prev + excite);
                    let v_new = flush_denormal_f64(rs * u_prev + rc * v_prev);
                    chunk.u[lane] = u_new;
                    chunk.v[lane] = v_new;
                    modal_sum += u_new;
                }
            }

            // Optional high-frequency broadband contact residual driven by discrete triggers
            // and input transient slopes.
            let dx_in = fabs(x_in - self.prev_in_sample);
            self.prev_in_sample = x_in;
            if residual_mix > 0.0 {
                let excite_res = trig_vel * TRIGGER_REF_PA * 0.45 + dx_in * 0.45;
                if excite_res > self.residual_env {
                    self.residual_env = excite_res;
                }
                let n1 = self.rng.next_bipolar_f64();
                let n2 = self.rng.next_bipolar_f64();
                let hi_snap = self.residual_filter.process_sample(n1 * self.residual_env);
                let body_clack = self
                    .residual_body_filter
                    .process_sample(n2 * self.residual_env);
                self.residual_env = flush_denormal_f64(self.residual_env * res_decay);
                modal_sum += residual_mix * (0.95 * hi_snap + 0.65 * body_clack);
            } else {
                self.residual_env = 0.0;
            }

            *out_sample = flush_denormal_f64(modal_sum) as f32;
        }

        // Finalize block-end target coefficients after ramping.
        if ramp_coeffs {
            for chunk in self.chunks.iter_mut() {
                chunk.rc = chunk.target_rc;
                chunk.rs = chunk.target_rs;
                chunk.in_gain = chunk.target_in_gain;
                chunk.trig_gain = chunk.target_trig_gain;
            }
        }

        if let Err(sample_offset) = validate_block_finite(&out[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "size_scale" => Some(0),
            "damping_scale" => Some(1),
            "inharmonicity" => Some(2),
            "strike_position" => Some(3),
            "residual_mix" => Some(4),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        let meta = MODAL_BANK_PARAMS
            .get(id)
            .ok_or(DspError::UnknownParam("unknown ModalBank param id"))?;
        let valid = meta.validate(value)?;
        match id {
            0 => self.params.size_scale = valid,
            1 => self.params.damping_scale = valid,
            2 => self.params.inharmonicity = valid,
            3 => self.params.strike_position = valid,
            4 => self.params.residual_mix = valid,
            _ => return Err(DspError::UnknownParam("unknown ModalBank param id")),
        }
        self.coeffs_dirty = true;
        Ok(())
    }
}
