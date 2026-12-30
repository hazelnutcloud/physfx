//! Engines, rotors, and turbomachinery physical synthesis modules.
//!
//! Phase 3A implements [`RotorBladeBank`] and [`TurbineSpool`], and Phase 3B implements
//! [`PistonEngine1D`] (all three implementing [`physfx_core::node::PeriodicSource`] for
//! cycle-locked seamless looping).

mod piston_engine_1d;
mod rotor_blade_bank;
mod turbine_spool;

pub use piston_engine_1d::{
    MAX_CYLINDERS, MAX_DISPLACEMENT_CC, MAX_HEADER_LENGTH_M, MAX_MUFFLER_CHAMBERS,
    MAX_MUFFLER_VOLUME_L, MIN_CYLINDERS, MIN_DISPLACEMENT_CC, MIN_HEADER_LENGTH_M,
    MIN_MUFFLER_VOLUME_L, PISTON_ENGINE_1D_DESCRIPTOR, PISTON_ENGINE_1D_PARAMS, PistonEngine1D,
    PistonEngine1DConfig, PistonEngine1DParams, exhaust_speed_of_sound_mps,
    helmholtz_chamber_freq_hz,
};
pub use rotor_blade_bank::{
    MAX_ROTOR_BLADES, MIN_ROTOR_BLADES, ROTOR_BLADE_BANK_DESCRIPTOR, ROTOR_BLADE_BANK_PARAMS,
    RotorBladeBank, RotorBladeBankConfig, RotorBladeBankParams, rotor_advancing_tip_mach,
    rotor_bpf_hz,
};
pub use turbine_spool::{
    MAX_FAN_BLADES, MIN_FAN_BLADES, N2_COMPRESSOR_BLADES, TURBINE_SPOOL_DESCRIPTOR,
    TURBINE_SPOOL_PARAMS, TurbineSpool, TurbineSpoolConfig, TurbineSpoolParams,
    turbine_fan_tip_mach,
};
