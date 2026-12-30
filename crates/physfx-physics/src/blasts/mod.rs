//! Blasts and ballistics physical synthesis modules.
//!
//! Phase 1 implements [`FriedlanderBlast`].

mod friedlander;

pub use friedlander::{
    FRIEDLANDER_BLAST_DESCRIPTOR, FRIEDLANDER_BLAST_PARAMS, FriedlanderBlast,
    FriedlanderBlastConfig, FriedlanderBlastParams, FriedlanderMode, KinneyGrahamBlast,
    kinney_graham_tnt, muzzle_directivity,
};
