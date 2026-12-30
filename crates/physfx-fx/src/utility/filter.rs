//! Zero-delay-feedback `f64` State Variable Filter (`utility.Filter`).
//!
//! Supports 7 filter topologies (`LowPass`, `HighPass`, `BandPass`, `Notch`, `Peak`,
//! `LowShelf`, `HighShelf`) at 12 dB/oct (1 stage) or 24 dB/oct (2 cascaded `ZdfSvf` stages)
//! with smoothed parameter modulation.

use physfx_core::math::{FRAC_1_SQRT_2, fabs};
use physfx_core::prelude::{
    AudioSlice, AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, OnePoleSmoother,
    PortDirection, PortSpec, PortType, PrepareContext, ProcessContext, SampleRate, SignalDomain,
    SvfMode, ZdfSvf, validate_block_finite,
};
use serde::{Deserialize, Serialize};

use crate::meta::{ParamMeta, serde_slope, validate_range};

/// Static port table for [`Filter`].
pub const FILTER_PORTS: &[PortSpec] = &[
    PortSpec {
        name: "in",
        port_type: PortType::AudioMono,
        direction: PortDirection::Input,
        domain: SignalDomain::PressurePa,
    },
    PortSpec {
        name: "out",
        port_type: PortType::AudioMono,
        direction: PortDirection::Output,
        domain: SignalDomain::PressurePa,
    },
];

/// Static descriptor for [`Filter`].
pub const FILTER_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "utility.Filter",
    category: NodeCategory::Utility,
    summary: "Zero-delay-feedback f64 State Variable Filter (12 or 24 dB/oct) with smoothed modulation",
    ports: FILTER_PORTS,
};

/// Parameter metadata table for [`Filter`].
pub const FILTER_PARAMS: &[ParamMeta] = &[
    ParamMeta {
        name: "cutoff_hz",
        default: 1000.0,
        min: 10.0,
        max: 24000.0,
        unit: "Hz",
        description: "Filter cutoff or center frequency in Hz",
    },
    ParamMeta {
        name: "q",
        default: FRAC_1_SQRT_2,
        min: 0.1,
        max: 50.0,
        unit: "Q",
        description: "Resonance / quality factor (0.7071 = Butterworth)",
    },
    ParamMeta {
        name: "gain_db",
        default: 0.0,
        min: -36.0,
        max: 36.0,
        unit: "dB",
        description: "Boost/cut gain in dB for Peak, LowShelf, and HighShelf modes",
    },
];

const PARAM_CUTOFF_HZ: usize = 0;
const PARAM_Q: usize = 1;
const PARAM_GAIN_DB: usize = 2;

/// Filter response mode for [`Filter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FilterType {
    #[default]
    LowPass,
    HighPass,
    BandPass,
    Notch,
    Peak,
    LowShelf,
    HighShelf,
}

impl FilterType {
    #[inline]
    const fn to_svf_mode(self) -> SvfMode {
        match self {
            Self::LowPass => SvfMode::LowPass,
            Self::HighPass => SvfMode::HighPass,
            Self::BandPass => SvfMode::BandPass,
            Self::Notch => SvfMode::Notch,
            Self::Peak => SvfMode::Peak,
            Self::LowShelf => SvfMode::LowShelf,
            Self::HighShelf => SvfMode::HighShelf,
        }
    }

    #[inline]
    const fn uses_gain(self) -> bool {
        matches!(self, Self::Peak | Self::LowShelf | Self::HighShelf)
    }
}

/// Init-time structural configuration for [`Filter`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FilterConfig {
    pub filter_type: FilterType,
    /// Filter slope in dB/oct (`12` or `24`, default `12`).
    #[serde(with = "serde_slope")]
    pub slope_db_oct: u8,
}

impl Default for FilterConfig {
    fn default() -> Self {
        Self {
            filter_type: FilterType::LowPass,
            slope_db_oct: 12,
        }
    }
}

/// Real-time modulatable parameters for [`Filter`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FilterParams {
    pub cutoff_hz: f64,
    pub q: f64,
    pub gain_db: f64,
}

impl Default for FilterParams {
    fn default() -> Self {
        Self {
            cutoff_hz: 1000.0,
            q: FRAC_1_SQRT_2,
            gain_db: 0.0,
        }
    }
}

impl FilterParams {
    fn validate(&self) -> Result<(), DspError> {
        validate_range("cutoff_hz", self.cutoff_hz, 10.0, 24000.0)?;
        validate_range("q", self.q, 0.1, 50.0)?;
        validate_range("gain_db", self.gain_db, -36.0, 36.0)?;
        Ok(())
    }
}

/// Zero-delay-feedback State Variable Filter node (`utility.Filter`).
#[derive(Clone, Debug)]
pub struct Filter {
    config: FilterConfig,
    params: FilterParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    stage1: ZdfSvf,
    stage2: ZdfSvf,
    cutoff_smooth: OnePoleSmoother,
    q_smooth: OnePoleSmoother,
    gain_smooth: OnePoleSmoother,
}

impl Filter {
    pub fn new(config: FilterConfig, params: FilterParams) -> Result<Self, DspError> {
        if config.slope_db_oct != 12 && config.slope_db_oct != 24 {
            return Err(DspError::InvalidConfig("slope_db_oct must be 12 or 24"));
        }
        params.validate()?;
        let sr = SampleRate::HZ_48000;
        let mut node = Self {
            cutoff_smooth: OnePoleSmoother::new(params.cutoff_hz, 3.0, sr),
            q_smooth: OnePoleSmoother::new(params.q, 3.0, sr),
            gain_smooth: OnePoleSmoother::new(params.gain_db, 3.0, sr),
            config,
            params,
            sample_rate: sr,
            max_block_size: 0,
            stage1: ZdfSvf::new(),
            stage2: ZdfSvf::new(),
        };
        node.apply_coeffs(node.params.cutoff_hz, node.params.q, node.params.gain_db);
        Ok(node)
    }

    pub fn config(&self) -> &FilterConfig {
        &self.config
    }

    pub fn params(&self) -> &FilterParams {
        &self.params
    }

    pub fn params_meta() -> &'static [ParamMeta] {
        FILTER_PARAMS
    }

    #[inline]
    fn apply_coeffs(&mut self, cutoff_hz: f64, q: f64, gain_db: f64) {
        let mode = self.config.filter_type.to_svf_mode();
        if self.config.slope_db_oct == 24 {
            let stage_gain = if self.config.filter_type.uses_gain() {
                gain_db * 0.5
            } else {
                gain_db
            };
            self.stage1
                .set_params(mode, cutoff_hz, q, stage_gain, self.sample_rate);
            self.stage2
                .set_params(mode, cutoff_hz, q, stage_gain, self.sample_rate);
        } else {
            self.stage1
                .set_params(mode, cutoff_hz, q, gain_db, self.sample_rate);
        }
    }

    #[inline]
    fn smoothers_active(&self) -> bool {
        fabs(self.cutoff_smooth.target() - self.cutoff_smooth.current()) > 0.0
            || fabs(self.q_smooth.target() - self.q_smooth.current()) > 0.0
            || fabs(self.gain_smooth.target() - self.gain_smooth.current()) > 0.0
    }
}

impl DspNode for Filter {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &FILTER_DESCRIPTOR
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<(), DspError> {
        if ctx.sample_rate.as_u32() == 0 {
            return Err(DspError::InvalidConfig("sample_rate must be > 0"));
        }
        self.sample_rate = ctx.sample_rate;
        self.max_block_size = ctx.max_block_size;
        self.cutoff_smooth.set_time_ms(3.0, ctx.sample_rate);
        self.q_smooth.set_time_ms(3.0, ctx.sample_rate);
        self.gain_smooth.set_time_ms(3.0, ctx.sample_rate);
        self.reset();
        Ok(())
    }

    fn reset(&mut self) {
        self.stage1.reset();
        self.stage2.reset();
        self.cutoff_smooth.reset(self.params.cutoff_hz);
        self.q_smooth.reset(self.params.q);
        self.gain_smooth.reset(self.params.gain_db);
        self.apply_coeffs(self.params.cutoff_hz, self.params.q, self.params.gain_db);
    }

    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let frames = ctx.block_frames;
        if frames > self.max_block_size {
            return Err(DspError::BlockTooLarge {
                actual: frames,
                max: self.max_block_size,
            });
        }
        let in_slice =
            ctx.audio_in
                .first()
                .and_then(AudioSlice::as_mono)
                .ok_or(DspError::PortMismatch {
                    node: FILTER_DESCRIPTOR.type_name,
                })?;
        let out_slice = ctx
            .audio_out
            .first_mut()
            .and_then(AudioSliceMut::as_mono_mut)
            .ok_or(DspError::PortMismatch {
                node: FILTER_DESCRIPTOR.type_name,
            })?;
        if in_slice.len() < frames || out_slice.len() < frames {
            return Err(DspError::PortMismatch {
                node: FILTER_DESCRIPTOR.type_name,
            });
        }

        let is_24 = self.config.slope_db_oct == 24;
        if self.smoothers_active() {
            for i in 0..frames {
                let fc = self.cutoff_smooth.next_sample();
                let q = self.q_smooth.next_sample();
                let g = self.gain_smooth.next_sample();
                self.apply_coeffs(fc, q, g);
                let mut y = self.stage1.process_sample(in_slice[i] as f64);
                if is_24 {
                    y = self.stage2.process_sample(y);
                }
                out_slice[i] = y as f32;
            }
        } else {
            for i in 0..frames {
                let mut y = self.stage1.process_sample(in_slice[i] as f64);
                if is_24 {
                    y = self.stage2.process_sample(y);
                }
                out_slice[i] = y as f32;
            }
        }

        if let Err(sample_offset) = validate_block_finite(&out_slice[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "cutoff_hz" => Some(PARAM_CUTOFF_HZ),
            "q" => Some(PARAM_Q),
            "gain_db" => Some(PARAM_GAIN_DB),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        match id {
            PARAM_CUTOFF_HZ => {
                let v = validate_range("cutoff_hz", value, 10.0, 24000.0)?;
                self.params.cutoff_hz = v;
                self.cutoff_smooth.set_target(v);
                Ok(())
            }
            PARAM_Q => {
                let v = validate_range("q", value, 0.1, 50.0)?;
                self.params.q = v;
                self.q_smooth.set_target(v);
                Ok(())
            }
            PARAM_GAIN_DB => {
                let v = validate_range("gain_db", value, -36.0, 36.0)?;
                self.params.gain_db = v;
                self.gain_smooth.set_target(v);
                Ok(())
            }
            _ => Err(DspError::UnknownParam("unknown Filter param id")),
        }
    }
}
