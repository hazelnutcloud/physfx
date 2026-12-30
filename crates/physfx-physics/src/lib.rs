#![no_std]
#![forbid(unsafe_code)]

//! `physfx-physics`: Deterministic `#![no_std]` physical sound synthesis modules.
//!
//! Domain module layout (frozen for parallel Phase 1–3 implementation):
//! - `blasts`: `FriedlanderBlast`, `BallisticNWave`, `FireballTurbulence`
//! - `engines`: `PistonEngine1D`, `RotorBladeBank`, `TurbineSpool`
//! - `solids`: `ModalBank`, `ContactExciter`, `CoupledFrictionModal`
//! - `fluids_wind_electric`: `AeolianWhoosh`, `ElectricArc`, `MinnaertBubbleStream`

extern crate alloc;

pub mod blasts {}
pub mod engines {}
pub mod fluids_wind_electric {}
pub mod solids {}

use physfx_core::prelude::NodeDescriptor;

/// Returns static descriptors for all implemented physics modules.
pub fn descriptors() -> &'static [&'static NodeDescriptor] {
    &[]
}
