#![no_std]
#![forbid(unsafe_code)]

//! `physfx-physics`: Deterministic `#![no_std]` physical sound synthesis modules.
//!
//! Domain module layout (frozen for parallel Phase 1–3 implementation):
//! - `blasts`: `FriedlanderBlast`, `BallisticNWave`, `FireballTurbulence`, `FirearmBlast`
//! - `engines`: `PistonEngine1D`, `RotorBladeBank`, `TurbineSpool`
//! - `solids`: `ModalBank`, `ContactExciter`, `CoupledFrictionModal`
//! - `fluids_wind_electric`: `AeolianWhoosh`, `ElectricArc`, `MinnaertBubbleStream`
//!
//! # Contract Guarantees
//! - Pure-Rust `libm` transcendentals via `physfx_core::math::*` (zero `std` float math).
//! - `f64` internal physics state with deterministic software denormal flushing.
//! - Zero heap allocations in [`physfx_core::node::DspNode::process`] and parameter updates.
//! - Calibrated acoustic pressure outputs in Pascals (`1.0 == 1.0 Pa`, `1 kPa = 1000 Pa`).

extern crate alloc;

pub mod blasts;
pub mod engines;
pub mod fluids_wind_electric;
pub mod solids;

use core::fmt;
use physfx_core::prelude::{DspError, NodeDescriptor, OversampleFactor};
use serde::de::{self, Visitor};
use serde::{Deserializer, Serializer};

/// Serde adapter for [`OversampleFactor`] that serializes as an integer (`1`, `2`, `4`, `8`)
/// and accepts either integer `1 | 2 | 4 | 8` or string `"X1" | "X2" | "X4" | "X8"` when
/// deserializing (matching `physfx-fx`).
pub mod serde_oversample {
    use super::*;

    pub fn serialize<S>(factor: &OversampleFactor, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_u8(factor.factor() as u8)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<OversampleFactor, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct OversampleVisitor;

        impl<'de> Visitor<'de> for OversampleVisitor {
            type Value = OversampleFactor;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("oversample factor 1, 2, 4, or 8 (or \"X1\"..\"X8\")")
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                match v {
                    1 => Ok(OversampleFactor::X1),
                    2 => Ok(OversampleFactor::X2),
                    4 => Ok(OversampleFactor::X4),
                    8 => Ok(OversampleFactor::X8),
                    _ => Err(E::custom("oversample_factor must be 1, 2, 4, or 8")),
                }
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                if v < 0 {
                    return Err(E::custom("oversample_factor must be 1, 2, 4, or 8"));
                }
                self.visit_u64(v as u64)
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                match v {
                    "X1" | "x1" | "1" => Ok(OversampleFactor::X1),
                    "X2" | "x2" | "2" => Ok(OversampleFactor::X2),
                    "X4" | "x4" | "4" => Ok(OversampleFactor::X4),
                    "X8" | "x8" | "8" => Ok(OversampleFactor::X8),
                    _ => Err(E::custom(
                        "oversample_factor must be 1, 2, 4, 8, or \"X1\"..\"X8\"",
                    )),
                }
            }
        }

        deserializer.deserialize_any(OversampleVisitor)
    }
}

/// Static physical parameter metadata exposed by every physics module for schema generation,
/// validation, and agent discovery (`physfx schema --node <Name>`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParamMeta {
    /// Compiled parameter ID matching [`physfx_core::node::DspNode::param_id`] and
    /// [`physfx_core::node::DspNode::set_param_by_id`].
    pub id: usize,
    /// Exact JSON/TOML parameter field name.
    pub name: &'static str,
    /// Default physical value.
    pub default: f64,
    /// Minimum valid physical bound (inclusive).
    pub min: f64,
    /// Maximum valid physical bound (inclusive).
    pub max: f64,
    /// Physical unit label (e.g. `"kPa"`, `"ms"`, `"m/s"`, `"dimensionless"`).
    pub unit: &'static str,
    /// Concise human/agent-readable physical description.
    pub description: &'static str,
}

impl ParamMeta {
    /// Validates that `value` is finite and lies within `[self.min, self.max]`.
    #[inline]
    pub fn validate(&self, value: f64) -> Result<f64, DspError> {
        if !value.is_finite() || value < self.min || value > self.max {
            Err(DspError::ParamOutOfRange {
                param: self.name,
                value,
            })
        } else {
            Ok(value)
        }
    }
}

static DESCRIPTORS: [&NodeDescriptor; 13] = [
    &blasts::FRIEDLANDER_BLAST_DESCRIPTOR,
    &solids::MODAL_BANK_DESCRIPTOR,
    &solids::CONTACT_EXCITER_DESCRIPTOR,
    &blasts::BALLISTIC_NWAVE_DESCRIPTOR,
    &blasts::FIREBALL_TURBULENCE_DESCRIPTOR,
    &solids::COUPLED_FRICTION_MODAL_DESCRIPTOR,
    &fluids_wind_electric::AEOLIAN_WHOOSH_DESCRIPTOR,
    &fluids_wind_electric::ELECTRIC_ARC_DESCRIPTOR,
    &engines::ROTOR_BLADE_BANK_DESCRIPTOR,
    &engines::TURBINE_SPOOL_DESCRIPTOR,
    &fluids_wind_electric::MINNAERT_BUBBLE_STREAM_DESCRIPTOR,
    &engines::PISTON_ENGINE_1D_DESCRIPTOR,
    &blasts::FIREARM_BLAST_DESCRIPTOR,
];

/// Returns static descriptors for all implemented physics modules.
pub fn descriptors() -> &'static [&'static NodeDescriptor] {
    &DESCRIPTORS
}
