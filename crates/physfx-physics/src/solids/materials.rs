//! Canonical physical material modal preset tables for [`super::ModalBank`],
//! `presets/`, and JSON Schema discovery.

use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use physfx_core::math::{pow, sin, sqrt};
use physfx_core::prelude::DspError;

/// Canonical solid material presets for [`super::ModalBank`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialKind {
    #[default]
    Steel,
    Aluminum,
    Concrete,
    Glass,
    Wood,
    Brass,
}

impl MaterialKind {
    pub const ALL: [Self; 6] = [
        Self::Steel,
        Self::Aluminum,
        Self::Concrete,
        Self::Glass,
        Self::Wood,
        Self::Brass,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Steel => "steel",
            Self::Aluminum => "aluminum",
            Self::Concrete => "concrete",
            Self::Glass => "glass",
            Self::Wood => "wood",
            Self::Brass => "brass",
        }
    }
}

fn default_shape_pos() -> f64 {
    0.5
}

/// Specification of a single custom resonant mode for [`super::ModalBankConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModeSpec {
    /// Base modal resonant frequency in Hz at `size_scale = 1.0`.
    pub freq_hz: f64,
    /// Relative modal amplitude gain (`>= 0.0`).
    pub gain: f64,
    /// Optional viscous damping ratio $\zeta_k$ (`gamma_k = zeta_k * omega_k`).
    #[serde(default)]
    pub damping_ratio: Option<f64>,
    /// Optional decay time $T_{60}$ in seconds (`gamma_k = ln(1000) / t60_s`, used when
    /// `damping_ratio` is `None`).
    #[serde(default)]
    pub t60_s: Option<f64>,
    /// Spatial modal phase offset coordinate in `0.0..=1.0` (default `0.5` = standard eigenmode).
    #[serde(default = "default_shape_pos")]
    pub shape_pos: f64,
}

impl ModeSpec {
    pub fn validate(&self) -> Result<(), DspError> {
        if !self.freq_hz.is_finite() || self.freq_hz <= 0.0 {
            return Err(DspError::InvalidConfig(
                "mode freq_hz must be finite and > 0",
            ));
        }
        if !self.gain.is_finite() || self.gain < 0.0 {
            return Err(DspError::InvalidConfig("mode gain must be finite and >= 0"));
        }
        if let Some(zeta) = self.damping_ratio
            && (!zeta.is_finite() || zeta <= 0.0)
        {
            return Err(DspError::InvalidConfig(
                "mode damping_ratio must be finite and > 0",
            ));
        }
        if let Some(t60) = self.t60_s
            && (!t60.is_finite() || t60 <= 0.0)
        {
            return Err(DspError::InvalidConfig("mode t60_s must be finite and > 0"));
        }
        if !self.shape_pos.is_finite() || self.shape_pos < 0.0 || self.shape_pos > 1.0 {
            return Err(DspError::InvalidConfig(
                "mode shape_pos must be finite and in 0.0..=1.0",
            ));
        }
        Ok(())
    }
}

/// Canonical physical material modal metadata table entry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialPreset {
    pub material: MaterialKind,
    pub name: &'static str,
    pub description: &'static str,
    /// Characteristic fundamental frequency in Hz at `size_scale = 1.0`.
    pub base_freq_hz: f64,
    /// Mass-proportional Rayleigh damping coefficient $\alpha_0$ ($\text{s}^{-1}$).
    pub rayleigh_alpha0: f64,
    /// Stiffness-proportional viscoelastic damping coefficient $\beta$ ($\text{s}/\text{rad}^2$).
    pub rayleigh_beta: f64,
    /// High-frequency modal gain rolloff exponent for modes above the anchor table.
    pub gain_rolloff_exp: f64,
    /// Weyl asymptotic modal spacing exponent for higher-order modes.
    pub mode_density_exp: f64,
    /// High-frequency contact residual decay time constant in milliseconds.
    pub residual_decay_ms: f64,
    /// High-frequency contact residual cutoff frequency in Hz at `size_scale = 1.0`.
    pub residual_cutoff_hz: f64,
    /// Canonical anchor frequency ratios $f_k / f_0$.
    pub anchor_ratios: &'static [f64],
    /// Canonical anchor relative gains.
    pub anchor_gains: &'static [f64],
}

static STEEL_RATIOS: [f64; 16] = [
    1.000, 1.593, 2.135, 2.295, 2.653, 2.917, 3.155, 3.501, 3.854, 4.192, 4.623, 5.087, 5.541,
    6.120, 6.742, 7.385,
];
static STEEL_GAINS: [f64; 16] = [
    1.00, 0.86, 0.78, 0.72, 0.65, 0.60, 0.56, 0.50, 0.45, 0.41, 0.37, 0.34, 0.30, 0.27, 0.24, 0.21,
];

static ALUMINUM_RATIOS: [f64; 16] = [
    1.000, 1.662, 2.248, 2.710, 3.184, 3.695, 4.212, 4.780, 5.316, 5.940, 6.512, 7.185, 7.824,
    8.510, 9.215, 9.940,
];
static ALUMINUM_GAINS: [f64; 16] = [
    1.00, 0.88, 0.80, 0.70, 0.62, 0.55, 0.49, 0.43, 0.38, 0.34, 0.30, 0.26, 0.23, 0.20, 0.18, 0.16,
];

static CONCRETE_RATIOS: [f64; 16] = [
    1.000, 1.382, 1.768, 2.194, 2.612, 3.076, 3.510, 3.984, 4.462, 4.970, 5.495, 6.038, 6.612,
    7.195, 7.810, 8.435,
];
static CONCRETE_GAINS: [f64; 16] = [
    1.00, 0.82, 0.68, 0.56, 0.46, 0.39, 0.33, 0.28, 0.24, 0.20, 0.17, 0.15, 0.13, 0.11, 0.095, 0.08,
];

static GLASS_RATIOS: [f64; 16] = [
    1.000, 2.318, 2.756, 3.914, 4.462, 5.404, 6.215, 7.182, 8.145, 9.280, 10.420, 11.615, 12.840,
    14.120, 15.480, 16.860,
];
static GLASS_GAINS: [f64; 16] = [
    1.00, 0.90, 0.76, 0.68, 0.58, 0.50, 0.44, 0.38, 0.33, 0.28, 0.24, 0.21, 0.18, 0.15, 0.13, 0.11,
];

static WOOD_RATIOS: [f64; 16] = [
    1.000, 1.856, 2.712, 3.584, 4.320, 5.148, 6.015, 6.890, 7.785, 8.690, 9.640, 10.580, 11.550,
    12.540, 13.560, 14.610,
];
static WOOD_GAINS: [f64; 16] = [
    1.00, 0.78, 0.62, 0.48, 0.38, 0.30, 0.24, 0.19, 0.15, 0.12, 0.10, 0.08, 0.065, 0.055, 0.045,
    0.038,
];

static BRASS_RATIOS: [f64; 16] = [
    1.000, 1.504, 2.002, 2.418, 2.762, 3.014, 3.402, 3.888, 4.295, 4.742, 5.218, 5.710, 6.235,
    6.790, 7.365, 7.980,
];
static BRASS_GAINS: [f64; 16] = [
    1.00, 0.92, 0.85, 0.74, 0.66, 0.60, 0.52, 0.46, 0.41, 0.36, 0.32, 0.28, 0.25, 0.22, 0.19, 0.17,
];

static MATERIAL_PRESETS: [MaterialPreset; 6] = [
    MaterialPreset {
        material: MaterialKind::Steel,
        name: "steel",
        description: "Dense isotropic steel plate/bar modal distribution with realistic everyday metallic damping and crisp upper-band sheen.",
        base_freq_hz: 440.0,
        rayleigh_alpha0: 5.2,
        rayleigh_beta: 1.8e-9,
        gain_rolloff_exp: 0.58,
        mode_density_exp: 1.15,
        residual_decay_ms: 4.5,
        residual_cutoff_hz: 2800.0,
        anchor_ratios: &STEEL_RATIOS,
        anchor_gains: &STEEL_GAINS,
    },
    MaterialPreset {
        material: MaterialKind::Aluminum,
        name: "aluminum",
        description: "Lightweight bright aluminum alloy with elevated fundamental, crisp transient ping, and natural upper-band damping.",
        base_freq_hz: 520.0,
        rayleigh_alpha0: 6.5,
        rayleigh_beta: 2.6e-9,
        gain_rolloff_exp: 0.62,
        mode_density_exp: 1.18,
        residual_decay_ms: 4.2,
        residual_cutoff_hz: 3200.0,
        anchor_ratios: &ALUMINUM_RATIOS,
        anchor_gains: &ALUMINUM_GAINS,
    },
    MaterialPreset {
        material: MaterialKind::Concrete,
        name: "concrete",
        description: "Porous mineral masonry with dense clustered low modes, stony crunch, and heavy viscoelastic attenuation.",
        base_freq_hz: 195.0,
        rayleigh_alpha0: 36.0,
        rayleigh_beta: 9.0e-7,
        gain_rolloff_exp: 1.05,
        mode_density_exp: 1.05,
        residual_decay_ms: 11.0,
        residual_cutoff_hz: 1200.0,
        anchor_ratios: &CONCRETE_RATIOS,
        anchor_gains: &CONCRETE_GAINS,
    },
    MaterialPreset {
        material: MaterialKind::Glass,
        name: "glass",
        description: "Crystalline silicate modes with wide frequency spacing, sparkling high partials, and clean realistic ring.",
        base_freq_hz: 780.0,
        rayleigh_alpha0: 4.8,
        rayleigh_beta: 1.4e-9,
        gain_rolloff_exp: 0.55,
        mode_density_exp: 1.25,
        residual_decay_ms: 3.0,
        residual_cutoff_hz: 4200.0,
        anchor_ratios: &GLASS_RATIOS,
        anchor_gains: &GLASS_GAINS,
    },
    MaterialPreset {
        material: MaterialKind::Wood,
        name: "wood",
        description: "Orthotropic hardwood resonance with dry woody knock, warm mid-low modes, and rapid high-frequency viscoelastic loss.",
        base_freq_hz: 260.0,
        rayleigh_alpha0: 24.0,
        rayleigh_beta: 4.2e-7,
        gain_rolloff_exp: 1.15,
        mode_density_exp: 1.12,
        residual_decay_ms: 9.0,
        residual_cutoff_hz: 1400.0,
        anchor_ratios: &WOOD_RATIOS,
        anchor_gains: &WOOD_GAINS,
    },
    MaterialPreset {
        material: MaterialKind::Brass,
        name: "brass",
        description: "Warm bell-like copper-zinc alloy with quasi-harmonic lower partials and rich golden sustain.",
        base_freq_hz: 340.0,
        rayleigh_alpha0: 2.8,
        rayleigh_beta: 2.2e-9,
        gain_rolloff_exp: 0.65,
        mode_density_exp: 1.14,
        residual_decay_ms: 4.5,
        residual_cutoff_hz: 2600.0,
        anchor_ratios: &BRASS_RATIOS,
        anchor_gains: &BRASS_GAINS,
    },
];

/// Returns canonical physical material modal preset tables for `presets/` and schema discovery.
pub fn material_presets() -> &'static [MaterialPreset] {
    &MATERIAL_PRESETS
}

/// Looks up the canonical [`MaterialPreset`] for a given [`MaterialKind`].
pub fn material_preset(kind: MaterialKind) -> &'static MaterialPreset {
    match kind {
        MaterialKind::Steel => &MATERIAL_PRESETS[0],
        MaterialKind::Aluminum => &MATERIAL_PRESETS[1],
        MaterialKind::Concrete => &MATERIAL_PRESETS[2],
        MaterialKind::Glass => &MATERIAL_PRESETS[3],
        MaterialKind::Wood => &MATERIAL_PRESETS[4],
        MaterialKind::Brass => &MATERIAL_PRESETS[5],
    }
}

/// Deterministically expands a [`MaterialPreset`] into `mode_count` L2-normalized [`ModeSpec`]s.
pub(crate) fn expand_preset_modes(preset: &MaterialPreset, mode_count: usize) -> Vec<ModeSpec> {
    let mut specs = Vec::with_capacity(mode_count);
    let anchor_len = preset.anchor_ratios.len();
    let r_last = preset.anchor_ratios[anchor_len - 1];
    let g_last = preset.anchor_gains[anchor_len - 1];
    let mut sum_sq = 0.0f64;

    // Golden angle in radians (~137.5 deg) for deterministic non-periodic modal spacing above anchor table.
    const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;

    for k in 0..mode_count {
        let (ratio, gain) = if k < anchor_len {
            (preset.anchor_ratios[k], preset.anchor_gains[k])
        } else {
            let order_ratio = ((k + 1) as f64) / (anchor_len as f64);
            let jitter = 1.0 + 0.025 * sin((k as f64) * GOLDEN_ANGLE);
            let r = r_last * pow(order_ratio, preset.mode_density_exp) * jitter;
            let g = g_last * pow(r_last / r, preset.gain_rolloff_exp);
            (r, g)
        };
        sum_sq += gain * gain;
        specs.push(ModeSpec {
            freq_hz: preset.base_freq_hz * ratio,
            gain,
            damping_ratio: None,
            t60_s: None,
            shape_pos: 0.5,
        });
    }

    // Normalize preset bank to unit L2 modal norm so overall acoustic level stays calibrated
    // across mode_count choices (e.g., 16 vs 32 vs 256).
    let inv_norm = if sum_sq > 0.0 {
        1.0 / sqrt(sum_sq)
    } else {
        1.0
    };
    for m in specs.iter_mut() {
        m.gain *= inv_norm;
    }

    specs
}
