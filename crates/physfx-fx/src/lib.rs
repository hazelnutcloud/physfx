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

pub mod mastering;
pub mod meta;
pub mod propagation;
pub mod space;
pub mod spatial;
pub mod utility;

pub use meta::ParamMeta;

use physfx_core::prelude::NodeDescriptor;

static DESCRIPTORS: &[&NodeDescriptor] = &[
    &mastering::GAME_FEEL_MASTER_DESCRIPTOR,
    &utility::OSCILLATOR_DESCRIPTOR,
    &utility::NOISE_DESCRIPTOR,
    &utility::FILTER_DESCRIPTOR,
    &utility::ENVELOPE_DESCRIPTOR,
    &utility::WAVESHAPER_DESCRIPTOR,
    &utility::CONTROL_MIX_DESCRIPTOR,
    &propagation::ATMOSPHERIC_PROPAGATION_DESCRIPTOR,
    &space::ACOUSTIC_SPACE_DESCRIPTOR,
    &spatial::SPATIAL_PANNER_DESCRIPTOR,
];

/// Returns static descriptors for all implemented FX and utility modules.
pub fn descriptors() -> &'static [&'static NodeDescriptor] {
    DESCRIPTORS
}

/// Looks up the static modulatable parameter metadata table for a node type name.
pub fn params_meta_for(type_name: &str) -> Option<&'static [ParamMeta]> {
    match type_name {
        "GameFeelMaster" => Some(mastering::GAME_FEEL_MASTER_PARAMS),
        "utility.Oscillator" => Some(utility::OSCILLATOR_PARAMS),
        "utility.Noise" => Some(utility::NOISE_PARAMS),
        "utility.Filter" => Some(utility::FILTER_PARAMS),
        "utility.Envelope" => Some(utility::ENVELOPE_PARAMS),
        "utility.Waveshaper" => Some(utility::WAVESHAPER_PARAMS),
        "utility.ControlMix" => Some(utility::CONTROL_MIX_PARAMS),
        "AtmosphericPropagation" => Some(propagation::ATMOSPHERIC_PROPAGATION_PARAMS),
        "AcousticSpace" => Some(space::ACOUSTIC_SPACE_PARAMS),
        "SpatialPanner" => Some(spatial::SPATIAL_PANNER_PARAMS),
        _ => None,
    }
}
