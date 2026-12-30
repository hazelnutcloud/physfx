#![no_std]
#![forbid(unsafe_code)]

//! `physfx-fx`: Deterministic `#![no_std]` environment, spatial, causal mastering, and utility nodes.
//!
//! Module layout (frozen for parallel Phase 1–2 implementation):
//! - `propagation`: `AtmosphericPropagation` (ISO 9613-1, Doppler, Delany-Bazley ground reflection)
//! - `space`: `AcousticSpace` (`IndoorShoebox` + `OutdoorTerrain`)
//! - `spatial`: `SpatialPanner`
//! - `mastering`: `GameFeelMaster` (strictly causal virtual mic + sub-punch + lookahead limiter)
//! - `utility`: `Oscillator`, `Noise`, `Filter`, `Envelope`, `Waveshaper`, `ControlMix`

extern crate alloc;

pub mod mastering {}
pub mod propagation {}
pub mod space {}
pub mod spatial {}
pub mod utility {}

use physfx_core::prelude::NodeDescriptor;

/// Returns static descriptors for all implemented FX and utility modules.
pub fn descriptors() -> &'static [&'static NodeDescriptor] {
    &[]
}
