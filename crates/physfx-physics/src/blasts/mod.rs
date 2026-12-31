//! Blasts and ballistics physical synthesis modules.
//!
//! Includes [`FriedlanderBlast`], [`BallisticNWave`], [`FireballTurbulence`],
//! and [`FirearmBlast`].

mod ballistic_nwave;
mod firearm_blast;
mod fireball_turbulence;
mod friedlander;

pub use ballistic_nwave::{
    BALLISTIC_NWAVE_DESCRIPTOR, BALLISTIC_NWAVE_PARAMS, BallisticNWave, BallisticNWaveConfig,
    BallisticNWaveParams, WhithamNWave, compute_arrival_time_s, compute_subsonic_passby_time_s,
    whitham_nwave_terms,
};
pub use firearm_blast::{
    FIREARM_BLAST_DESCRIPTOR, FIREARM_BLAST_MAX_VOICES, FIREARM_BLAST_PARAMS, FirearmBlast,
    FirearmBlastConfig, FirearmBlastParams, MAX_BAFFLE_COUNT, MAX_CALIBER_MM, MIN_BAFFLE_COUNT,
    MIN_CALIBER_MM, bore_fundamental_hz, ejection_port_directivity, firearm_directivity,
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
