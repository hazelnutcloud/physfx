//! Explicit single-writer `ControlRate` combiner (`utility.ControlMix`).
//!
//! Combines up to 4 control inputs (`in_0`..`in_3`) using `Sum`, `Multiply`, `Clamp`, or `Lerp`
//! with per-input weights, bias, and output range clamping.

use physfx_core::math::{clamp, lerp};
use physfx_core::prelude::{
    DspError, DspNode, NodeCategory, NodeDescriptor, PortDirection, PortSpec, PortType,
    PrepareContext, ProcessContext, SignalDomain,
};
use serde::{Deserialize, Serialize};

use crate::meta::{ParamMeta, serde_input_count, validate_range};

/// Static port table for [`ControlMix`].
pub const CONTROL_MIX_PORTS: &[PortSpec] = &[
    PortSpec {
        name: "in_0",
        port_type: PortType::ControlRate,
        direction: PortDirection::Input,
        domain: SignalDomain::Control,
    },
    PortSpec {
        name: "in_1",
        port_type: PortType::ControlRate,
        direction: PortDirection::Input,
        domain: SignalDomain::Control,
    },
    PortSpec {
        name: "in_2",
        port_type: PortType::ControlRate,
        direction: PortDirection::Input,
        domain: SignalDomain::Control,
    },
    PortSpec {
        name: "in_3",
        port_type: PortType::ControlRate,
        direction: PortDirection::Input,
        domain: SignalDomain::Control,
    },
    PortSpec {
        name: "out",
        port_type: PortType::ControlRate,
        direction: PortDirection::Output,
        domain: SignalDomain::Control,
    },
];

/// Static descriptor for [`ControlMix`].
pub const CONTROL_MIX_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "utility.ControlMix",
    category: NodeCategory::Utility,
    summary: "Explicit single-writer combiner (Sum, Multiply, Clamp, Lerp) for ControlRate modulators",
    ports: CONTROL_MIX_PORTS,
};

const CONTROL_BOUND: f64 = 1.0e9;

/// Parameter metadata table for [`ControlMix`].
pub const CONTROL_MIX_PARAMS: &[ParamMeta] = &[
    ParamMeta {
        name: "weight_0",
        default: 1.0,
        min: -CONTROL_BOUND,
        max: CONTROL_BOUND,
        unit: "ratio",
        description: "Scalar weight applied to control input in_0",
    },
    ParamMeta {
        name: "weight_1",
        default: 1.0,
        min: -CONTROL_BOUND,
        max: CONTROL_BOUND,
        unit: "ratio",
        description: "Scalar weight applied to control input in_1",
    },
    ParamMeta {
        name: "weight_2",
        default: 1.0,
        min: -CONTROL_BOUND,
        max: CONTROL_BOUND,
        unit: "ratio",
        description: "Scalar weight applied to control input in_2",
    },
    ParamMeta {
        name: "weight_3",
        default: 1.0,
        min: -CONTROL_BOUND,
        max: CONTROL_BOUND,
        unit: "ratio",
        description: "Scalar weight applied to control input in_3",
    },
    ParamMeta {
        name: "bias",
        default: 0.0,
        min: -CONTROL_BOUND,
        max: CONTROL_BOUND,
        unit: "unitless",
        description: "Additive bias (or interpolation factor t for 2-input Lerp)",
    },
    ParamMeta {
        name: "min_out",
        default: -1.0e6,
        min: -CONTROL_BOUND,
        max: CONTROL_BOUND,
        unit: "unitless",
        description: "Lower output clamp bound",
    },
    ParamMeta {
        name: "max_out",
        default: 1.0e6,
        min: -CONTROL_BOUND,
        max: CONTROL_BOUND,
        unit: "unitless",
        description: "Upper output clamp bound",
    },
];

const PARAM_WEIGHT_0: usize = 0;
const PARAM_WEIGHT_1: usize = 1;
const PARAM_WEIGHT_2: usize = 2;
const PARAM_WEIGHT_3: usize = 3;
const PARAM_BIAS: usize = 4;
const PARAM_MIN_OUT: usize = 5;
const PARAM_MAX_OUT: usize = 6;

/// Control combination operation for [`ControlMix`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ControlMixOp {
    #[default]
    Sum,
    Multiply,
    Clamp,
    Lerp,
}

/// Init-time structural configuration for [`ControlMix`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ControlMixConfig {
    pub op: ControlMixOp,
    /// Number of active control inputs (`1..=4`, default `2`).
    #[serde(with = "serde_input_count")]
    pub input_count: usize,
}

impl Default for ControlMixConfig {
    fn default() -> Self {
        Self {
            op: ControlMixOp::Sum,
            input_count: 2,
        }
    }
}

/// Real-time modulatable parameters for [`ControlMix`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ControlMixParams {
    pub weight_0: f64,
    pub weight_1: f64,
    pub weight_2: f64,
    pub weight_3: f64,
    pub bias: f64,
    pub min_out: f64,
    pub max_out: f64,
}

impl Default for ControlMixParams {
    fn default() -> Self {
        Self {
            weight_0: 1.0,
            weight_1: 1.0,
            weight_2: 1.0,
            weight_3: 1.0,
            bias: 0.0,
            min_out: -1.0e6,
            max_out: 1.0e6,
        }
    }
}

impl ControlMixParams {
    /// Returns `[weight_0, weight_1, weight_2, weight_3]`.
    #[inline]
    pub const fn weights(&self) -> [f64; 4] {
        [self.weight_0, self.weight_1, self.weight_2, self.weight_3]
    }

    fn validate(&self) -> Result<(), DspError> {
        validate_range("weight_0", self.weight_0, -CONTROL_BOUND, CONTROL_BOUND)?;
        validate_range("weight_1", self.weight_1, -CONTROL_BOUND, CONTROL_BOUND)?;
        validate_range("weight_2", self.weight_2, -CONTROL_BOUND, CONTROL_BOUND)?;
        validate_range("weight_3", self.weight_3, -CONTROL_BOUND, CONTROL_BOUND)?;
        validate_range("bias", self.bias, -CONTROL_BOUND, CONTROL_BOUND)?;
        validate_range("min_out", self.min_out, -CONTROL_BOUND, CONTROL_BOUND)?;
        validate_range("max_out", self.max_out, -CONTROL_BOUND, CONTROL_BOUND)?;
        if self.min_out > self.max_out {
            return Err(DspError::InvalidConfig("min_out must be <= max_out"));
        }
        Ok(())
    }
}

/// Explicit single-writer `ControlRate` combiner node (`utility.ControlMix`).
#[derive(Clone, Debug)]
pub struct ControlMix {
    config: ControlMixConfig,
    params: ControlMixParams,
    max_block_size: usize,
}

impl ControlMix {
    pub fn new(config: ControlMixConfig, params: ControlMixParams) -> Result<Self, DspError> {
        if config.input_count == 0 || config.input_count > 4 {
            return Err(DspError::InvalidConfig("input_count must be in 1..=4"));
        }
        params.validate()?;
        Ok(Self {
            config,
            params,
            max_block_size: 0,
        })
    }

    pub fn config(&self) -> &ControlMixConfig {
        &self.config
    }

    pub fn params(&self) -> &ControlMixParams {
        &self.params
    }

    pub fn params_meta() -> &'static [ParamMeta] {
        CONTROL_MIX_PARAMS
    }
}

impl DspNode for ControlMix {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &CONTROL_MIX_DESCRIPTOR
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<(), DspError> {
        if ctx.sample_rate.as_u32() == 0 {
            return Err(DspError::InvalidConfig("sample_rate must be > 0"));
        }
        self.max_block_size = ctx.max_block_size;
        Ok(())
    }

    fn reset(&mut self) {}

    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let frames = ctx.block_frames;
        if frames > self.max_block_size {
            return Err(DspError::BlockTooLarge {
                actual: frames,
                max: self.max_block_size,
            });
        }
        let out_slice = ctx.control_out.first_mut().ok_or(DspError::PortMismatch {
            node: CONTROL_MIX_DESCRIPTOR.type_name,
        })?;
        if out_slice.len() < frames {
            return Err(DspError::PortMismatch {
                node: CONTROL_MIX_DESCRIPTOR.type_name,
            });
        }

        let k = self.config.input_count;
        for ch in 0..k {
            if let Some(s) = ctx.control_in.get(ch)
                && s.len() < frames
            {
                return Err(DspError::PortMismatch {
                    node: CONTROL_MIX_DESCRIPTOR.type_name,
                });
            }
        }

        let w = self.params.weights();
        let bias = self.params.bias;
        let lo = self.params.min_out.min(self.params.max_out);
        let hi = self.params.min_out.max(self.params.max_out);

        for i in 0..frames {
            let mut x = [0.0f64; 4];
            for (ch, slot) in x.iter_mut().enumerate().take(k) {
                *slot = ctx.control_in.get(ch).map_or(0.0, |s| s[i]);
            }

            let raw = match self.config.op {
                ControlMixOp::Sum | ControlMixOp::Clamp => {
                    let mut acc = bias;
                    for ch in 0..k {
                        acc += w[ch] * x[ch];
                    }
                    acc
                }
                ControlMixOp::Multiply => {
                    let mut prod = 1.0;
                    for ch in 0..k {
                        prod *= w[ch] * x[ch];
                    }
                    prod + bias
                }
                ControlMixOp::Lerp => {
                    let a = w[0] * x[0];
                    let b = if k >= 2 { w[1] * x[1] } else { w[1] };
                    let t = if k >= 3 {
                        clamp(w[2] * x[2] + bias, 0.0, 1.0)
                    } else {
                        clamp(bias, 0.0, 1.0)
                    };
                    lerp(a, b, t)
                }
            };

            if !raw.is_finite() {
                return Err(DspError::NumericalInstability { sample_offset: i });
            }
            out_slice[i] = clamp(raw, lo, hi);
        }

        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "weight_0" => Some(PARAM_WEIGHT_0),
            "weight_1" => Some(PARAM_WEIGHT_1),
            "weight_2" => Some(PARAM_WEIGHT_2),
            "weight_3" => Some(PARAM_WEIGHT_3),
            "bias" => Some(PARAM_BIAS),
            "min_out" => Some(PARAM_MIN_OUT),
            "max_out" => Some(PARAM_MAX_OUT),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        match id {
            PARAM_WEIGHT_0 => {
                self.params.weight_0 =
                    validate_range("weight_0", value, -CONTROL_BOUND, CONTROL_BOUND)?;
                Ok(())
            }
            PARAM_WEIGHT_1 => {
                self.params.weight_1 =
                    validate_range("weight_1", value, -CONTROL_BOUND, CONTROL_BOUND)?;
                Ok(())
            }
            PARAM_WEIGHT_2 => {
                self.params.weight_2 =
                    validate_range("weight_2", value, -CONTROL_BOUND, CONTROL_BOUND)?;
                Ok(())
            }
            PARAM_WEIGHT_3 => {
                self.params.weight_3 =
                    validate_range("weight_3", value, -CONTROL_BOUND, CONTROL_BOUND)?;
                Ok(())
            }
            PARAM_BIAS => {
                self.params.bias = validate_range("bias", value, -CONTROL_BOUND, CONTROL_BOUND)?;
                Ok(())
            }
            PARAM_MIN_OUT => {
                self.params.min_out =
                    validate_range("min_out", value, -CONTROL_BOUND, CONTROL_BOUND)?;
                Ok(())
            }
            PARAM_MAX_OUT => {
                self.params.max_out =
                    validate_range("max_out", value, -CONTROL_BOUND, CONTROL_BOUND)?;
                Ok(())
            }
            _ => Err(DspError::UnknownParam("unknown ControlMix param id")),
        }
    }
}
