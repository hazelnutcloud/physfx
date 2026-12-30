//! Parameter metadata, range validation, and `#![no_std]` serde helpers for `physfx-fx`.

use core::fmt;

use physfx_core::prelude::{DspError, OversampleFactor};
use serde::de::{self, Visitor};
use serde::{Deserializer, Serializer};

/// Static metadata describing a single modulatable `f64` node parameter for schema generation
/// and patch validation (`physfx-graph`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParamMeta {
    pub name: &'static str,
    pub default: f64,
    pub min: f64,
    pub max: f64,
    pub unit: &'static str,
    pub description: &'static str,
}

/// Validates that `value` is finite and within `[min, max]`.
#[inline]
pub(crate) fn validate_range(
    param: &'static str,
    value: f64,
    min: f64,
    max: f64,
) -> Result<f64, DspError> {
    if !value.is_finite() || value < min || value > max {
        return Err(DspError::ParamOutOfRange { param, value });
    }
    Ok(value)
}

/// Serde adapter for [`OversampleFactor`] that serializes as an integer (`1`, `2`, `4`, `8`)
/// and accepts either integer `1 | 2 | 4 | 8` or string `"X1" | "X2" | "X4" | "X8"` when
/// deserializing.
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

/// Serde adapter enforcing `slope_db_oct` is strictly `12` or `24`.
pub mod serde_slope {
    use super::*;

    pub fn serialize<S>(slope: &u8, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_u8(*slope)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<u8, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct SlopeVisitor;

        impl<'de> Visitor<'de> for SlopeVisitor {
            type Value = u8;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("filter slope 12 or 24 dB/oct")
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                match v {
                    12 => Ok(12),
                    24 => Ok(24),
                    _ => Err(E::custom("slope_db_oct must be 12 or 24")),
                }
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                if v < 0 {
                    return Err(E::custom("slope_db_oct must be 12 or 24"));
                }
                self.visit_u64(v as u64)
            }
        }

        deserializer.deserialize_u64(SlopeVisitor)
    }
}

/// Serde adapter enforcing `input_count` is strictly in `1..=4`.
pub mod serde_input_count {
    use super::*;

    pub fn serialize<S>(count: &usize, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_u64(*count as u64)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<usize, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct InputCountVisitor;

        impl<'de> Visitor<'de> for InputCountVisitor {
            type Value = usize;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("input_count integer in 1..=4")
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                match v {
                    1..=4 => Ok(v as usize),
                    _ => Err(E::custom("input_count must be in 1..=4")),
                }
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                if v < 0 {
                    return Err(E::custom("input_count must be in 1..=4"));
                }
                self.visit_u64(v as u64)
            }
        }

        deserializer.deserialize_u64(InputCountVisitor)
    }
}
