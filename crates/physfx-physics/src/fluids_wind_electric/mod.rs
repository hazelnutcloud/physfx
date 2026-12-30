//! Fluids, wind, and electrical physical synthesis modules.
//!
//! Phase 2 implements [`AeolianWhoosh`] and [`ElectricArc`].

mod aeolian_whoosh;
mod electric_arc;

pub use aeolian_whoosh::{
    AEOLIAN_WHOOSH_DESCRIPTOR, AEOLIAN_WHOOSH_PARAMS, AeolianWhoosh, AeolianWhooshConfig,
    AeolianWhooshParams, CavityMode, strouhal_frequency_hz,
};
pub use electric_arc::{
    ArcMode, ELECTRIC_ARC_DESCRIPTOR, ELECTRIC_ARC_PARAMS, ElectricArc, ElectricArcConfig,
    ElectricArcParams,
};
