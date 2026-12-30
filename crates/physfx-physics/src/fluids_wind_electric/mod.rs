//! Fluids, wind, and electrical physical synthesis modules.
//!
//! Phase 2 implements [`AeolianWhoosh`] and [`ElectricArc`].
//! Phase 3A adds [`MinnaertBubbleStream`].

mod aeolian_whoosh;
mod electric_arc;
mod minnaert_bubble_stream;

pub use aeolian_whoosh::{
    AEOLIAN_WHOOSH_DESCRIPTOR, AEOLIAN_WHOOSH_PARAMS, AeolianWhoosh, AeolianWhooshConfig,
    AeolianWhooshParams, CavityMode, strouhal_frequency_hz,
};
pub use electric_arc::{
    ArcMode, ELECTRIC_ARC_DESCRIPTOR, ELECTRIC_ARC_PARAMS, ElectricArc, ElectricArcConfig,
    ElectricArcParams,
};
pub use minnaert_bubble_stream::{
    MAX_BUBBLE_VOICES, MINNAERT_BUBBLE_STREAM_DESCRIPTOR, MINNAERT_BUBBLE_STREAM_PARAMS,
    MinnaertBubbleStream, MinnaertBubbleStreamConfig, MinnaertBubbleStreamParams,
    minnaert_frequency_hz,
};
