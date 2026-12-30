//! Engines, rotors, and turbomachinery physical synthesis modules.
//!
//! Phase 3A implements [`RotorBladeBank`] and [`TurbineSpool`] (both implementing
//! [`physfx_core::node::PeriodicSource`] for cycle-locked seamless looping).

mod rotor_blade_bank;
mod turbine_spool;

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
