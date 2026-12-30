//! Blasts and ballistics physical synthesis modules.
//!
//! Phase 1 implements [`FriedlanderBlast`].
//! Phase 2 adds [`BallisticNWave`] and [`FireballTurbulence`].

mod ballistic_nwave;
mod fireball_turbulence;
mod friedlander;

pub use ballistic_nwave::{
    BALLISTIC_NWAVE_DESCRIPTOR, BALLISTIC_NWAVE_PARAMS, BallisticNWave, BallisticNWaveConfig,
    BallisticNWaveParams, WhithamNWave, compute_arrival_time_s, whitham_nwave_terms,
};
pub use fireball_turbulence::{
    FIREBALL_TURBULENCE_DESCRIPTOR, FIREBALL_TURBULENCE_PARAMS, FireballTurbulence,
    FireballTurbulenceConfig, FireballTurbulenceParams, MAX_TURBULENCE_BANDS, MIN_TURBULENCE_BANDS,
};
pub use friedlander::{
    FRIEDLANDER_BLAST_DESCRIPTOR, FRIEDLANDER_BLAST_PARAMS, FriedlanderBlast,
    FriedlanderBlastConfig, FriedlanderBlastParams, FriedlanderMode, KinneyGrahamBlast,
    kinney_graham_tnt, muzzle_directivity,
};
