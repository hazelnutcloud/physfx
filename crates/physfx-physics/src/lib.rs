#![no_std]
#![forbid(unsafe_code)]

//! `physfx-physics`: Deterministic `#![no_std]` physical sound synthesis modules.
//!
//! Domain module layout (frozen for parallel Phase 1–3 implementation):
//! - `blasts`: `FriedlanderBlast`, `BallisticNWave`, `FireballTurbulence`
//! - `engines`: `PistonEngine1D`, `RotorBladeBank`, `TurbineSpool`
//! - `solids`: `ModalBank`, `ContactExciter`, `CoupledFrictionModal`
//! - `fluids_wind_electric`: `AeolianWhoosh`, `ElectricArc`, `MinnaertBubbleStream`
//!
//! # Contract Guarantees
//! - Pure-Rust `libm` transcendentals via `physfx_core::math::*` (zero `std` float math).
//! - `f64` internal physics state with deterministic software denormal flushing.
//! - Zero heap allocations in [`physfx_core::node::DspNode::process`] and parameter updates.
//! - Calibrated acoustic pressure outputs in Pascals (`1.0 == 1.0 Pa`, `1 kPa = 1000 Pa`).

extern crate alloc;

pub mod blasts;
pub mod engines {}
pub mod fluids_wind_electric {}
pub mod solids;

use physfx_core::prelude::{DspError, NodeDescriptor};

/// Static physical parameter metadata exposed by every physics module for schema generation,
/// validation, and agent discovery (`physfx schema --node <Name>`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParamMeta {
    /// Compiled parameter ID matching [`physfx_core::node::DspNode::param_id`] and
    /// [`physfx_core::node::DspNode::set_param_by_id`].
    pub id: usize,
    /// Exact JSON/TOML parameter field name.
    pub name: &'static str,
    /// Default physical value.
    pub default: f64,
    /// Minimum valid physical bound (inclusive).
    pub min: f64,
    /// Maximum valid physical bound (inclusive).
    pub max: f64,
    /// Physical unit label (e.g. `"kPa"`, `"ms"`, `"m/s"`, `"dimensionless"`).
    pub unit: &'static str,
    /// Concise human/agent-readable physical description.
    pub description: &'static str,
}

impl ParamMeta {
    /// Validates that `value` is finite and lies within `[self.min, self.max]`.
    #[inline]
    pub fn validate(&self, value: f64) -> Result<f64, DspError> {
        if !value.is_finite() || value < self.min || value > self.max {
            Err(DspError::ParamOutOfRange {
                param: self.name,
                value,
            })
        } else {
            Ok(value)
        }
    }
}

static DESCRIPTORS: [&NodeDescriptor; 3] = [
    &blasts::FRIEDLANDER_BLAST_DESCRIPTOR,
    &solids::MODAL_BANK_DESCRIPTOR,
    &solids::CONTACT_EXCITER_DESCRIPTOR,
];

/// Returns static descriptors for all implemented Phase 1 physics modules.
pub fn descriptors() -> &'static [&'static NodeDescriptor] {
    &DESCRIPTORS
}
