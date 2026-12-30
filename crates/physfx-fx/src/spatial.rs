//! Stereo spatial panner (`SpatialPanner`) converting `AudioMono` to `AudioStereo`.
//!
//! Combines:
//! 1. Equal-power azimuth pan law (`-90 deg` = left, `0 deg` = center at `-3.01 dB` L==R,
//!    `+90 deg` = right).
//! 2. Smooth Woodworth spherical-head interaural time difference (ITD) micro-delay
//!    ($\text{ITD}(\phi) = \frac{a}{c}(\phi + \sin\phi) \le 0.66\text{ ms}$) via
//!    `DelayLine64::read_hermite` when `enable_itd: true`.
//! 3. Subtle passive contralateral high-shelf interaural level difference (ILD) head shadow
//!    (`ZdfSvf`).
//! 4. Mid/Side stereo `width` control (`0.0` = mono, `1.0` = nominal, `2.0` = wide).

use physfx_core::math::{
    FRAC_1_SQRT_2, PI, asin, ceil, clamp, equal_power_pan, fabs, flush_denormal_f64, sin,
    speed_of_sound_mps,
};
use physfx_core::prelude::{
    AudioSlice, AudioSliceMut, DelayLine64, DspError, DspNode, NodeCategory, NodeDescriptor,
    OnePoleSmoother, PortDirection, PortSpec, PortType, PrepareContext, ProcessContext, SampleRate,
    SignalDomain, SvfMode, ZdfSvf, validate_block_finite,
};
use serde::{Deserialize, Serialize};

use crate::meta::{ParamMeta, validate_range};

/// Static port table for [`SpatialPanner`].
pub const SPATIAL_PANNER_PORTS: &[PortSpec] = &[
    PortSpec {
        name: "in",
        port_type: PortType::AudioMono,
        direction: PortDirection::Input,
        domain: SignalDomain::PressurePa,
    },
    PortSpec {
        name: "out",
        port_type: PortType::AudioStereo,
        direction: PortDirection::Output,
        domain: SignalDomain::PressurePa,
    },
];

/// Static descriptor for [`SpatialPanner`].
pub const SPATIAL_PANNER_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "SpatialPanner",
    category: NodeCategory::EnvironmentSpace,
    summary: "Equal-power mono-to-stereo azimuth panner with Woodworth spherical-head ITD micro-delay, contralateral high-shelf ILD shadow, and Mid/Side width",
    ports: SPATIAL_PANNER_PORTS,
};

/// Parameter metadata table for [`SpatialPanner`].
pub const SPATIAL_PANNER_PARAMS: &[ParamMeta] = &[
    ParamMeta {
        name: "azimuth_deg",
        default: 0.0,
        min: -180.0,
        max: 180.0,
        unit: "deg",
        description: "Horizontal azimuth angle in degrees (-90 = left, 0 = center, +90 = right)",
    },
    ParamMeta {
        name: "width",
        default: 1.0,
        min: 0.0,
        max: 2.0,
        unit: "ratio",
        description: "Mid/Side stereo width scaling (0.0 = mono, 1.0 = natural, 2.0 = widened)",
    },
];

const PARAM_AZIMUTH_DEG: usize = 0;
const PARAM_WIDTH: usize = 1;

/// Standard spherical head radius in meters (8.75 cm -> max Woodworth ITD ~ 0.655 ms at 20 C).
const HEAD_RADIUS_M: f64 = 0.0875;
/// Maximum contralateral ILD high-shelf shadow attenuation in dB at +/-90 degrees.
const ILD_MAX_CUT_DB: f64 = -6.0;
const ILD_SHELF_FC_HZ: f64 = 1800.0;
/// Equal-power pan span when ITD is active so the contralateral ear retains audible
/// diffracted energy carrying the Woodworth ITD micro-delay (~-18.6 dB at +/-90 deg).
const ITD_PAN_SCALE: f64 = 0.85;

/// Init-time structural configuration for [`SpatialPanner`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SpatialPannerConfig {
    /// Enables Woodworth spherical-head ITD micro-delay on the contralateral ear (`<= 0.7 ms`).
    pub enable_itd: bool,
}

impl Default for SpatialPannerConfig {
    fn default() -> Self {
        Self { enable_itd: true }
    }
}

/// Real-time modulatable parameters for [`SpatialPanner`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SpatialPannerParams {
    pub azimuth_deg: f64,
    pub width: f64,
}

impl Default for SpatialPannerParams {
    fn default() -> Self {
        Self {
            azimuth_deg: 0.0,
            width: 1.0,
        }
    }
}

impl SpatialPannerParams {
    fn validate(&self) -> Result<(), DspError> {
        validate_range("azimuth_deg", self.azimuth_deg, -180.0, 180.0)?;
        validate_range("width", self.width, 0.0, 2.0)?;
        Ok(())
    }
}

/// Computes Woodworth spherical-head ITD magnitude in seconds for lateral projection
/// `abs_sin_az = |sin(azimuth_rad)|` in `[0.0, 1.0]`.
#[inline]
fn woodworth_itd_s(abs_sin_az: f64) -> f64 {
    let s = clamp(abs_sin_az, 0.0, 1.0);
    let phi = asin(s);
    let c = speed_of_sound_mps(20.0);
    let itd = (HEAD_RADIUS_M / c) * (phi + s);
    clamp(itd, 0.0, 0.0007)
}

#[inline]
fn read_delay_smooth(line: &DelayLine64, delay_samples: f64) -> f64 {
    if delay_samples <= 0.0 {
        line.read_int(0)
    } else if delay_samples < 1.0 {
        line.read_linear(delay_samples)
    } else {
        line.read_hermite(delay_samples)
    }
}

/// Mono-to-stereo azimuth panner with Woodworth ITD, ILD shadow, and Mid/Side width (`SpatialPanner`).
#[derive(Clone, Debug)]
pub struct SpatialPanner {
    config: SpatialPannerConfig,
    params: SpatialPannerParams,
    sample_rate: SampleRate,
    max_block_size: usize,

    delay_line: DelayLine64,
    ild_l: ZdfSvf,
    ild_r: ZdfSvf,
    last_ild_gain_l: f64,
    last_ild_gain_r: f64,

    azimuth_smooth: OnePoleSmoother,
    width_smooth: OnePoleSmoother,
}

impl SpatialPanner {
    pub fn new(config: SpatialPannerConfig, params: SpatialPannerParams) -> Result<Self, DspError> {
        params.validate()?;
        let sr = SampleRate::HZ_48000;
        let mut node = Self {
            azimuth_smooth: OnePoleSmoother::new(params.azimuth_deg, 4.0, sr),
            width_smooth: OnePoleSmoother::new(params.width, 4.0, sr),
            config,
            params,
            sample_rate: sr,
            max_block_size: 0,
            delay_line: DelayLine64::new(64),
            ild_l: ZdfSvf::new(),
            ild_r: ZdfSvf::new(),
            last_ild_gain_l: f64::NAN,
            last_ild_gain_r: f64::NAN,
        };
        node.reset();
        Ok(node)
    }

    pub fn config(&self) -> &SpatialPannerConfig {
        &self.config
    }

    pub fn params(&self) -> &SpatialPannerParams {
        &self.params
    }

    pub fn params_meta() -> &'static [ParamMeta] {
        SPATIAL_PANNER_PARAMS
    }

    #[inline]
    fn update_ild_filters(&mut self, pan: f64) {
        let gain_l = if pan > 0.0 { ILD_MAX_CUT_DB * pan } else { 0.0 };
        let gain_r = if pan < 0.0 {
            ILD_MAX_CUT_DB * (-pan)
        } else {
            0.0
        };

        if fabs(gain_l - self.last_ild_gain_l) > 1.0e-6 || !self.last_ild_gain_l.is_finite() {
            self.ild_l.set_params(
                SvfMode::HighShelf,
                ILD_SHELF_FC_HZ,
                FRAC_1_SQRT_2,
                gain_l,
                self.sample_rate,
            );
            self.last_ild_gain_l = gain_l;
        }
        if fabs(gain_r - self.last_ild_gain_r) > 1.0e-6 || !self.last_ild_gain_r.is_finite() {
            self.ild_r.set_params(
                SvfMode::HighShelf,
                ILD_SHELF_FC_HZ,
                FRAC_1_SQRT_2,
                gain_r,
                self.sample_rate,
            );
            self.last_ild_gain_r = gain_r;
        }
    }

    #[inline]
    fn azimuth_to_pan(azimuth_deg: f64) -> f64 {
        let raw = sin(azimuth_deg * (PI / 180.0));
        if fabs(raw) < 1.0e-12 {
            0.0
        } else {
            clamp(raw, -1.0, 1.0)
        }
    }
}

impl DspNode for SpatialPanner {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &SPATIAL_PANNER_DESCRIPTOR
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<(), DspError> {
        if ctx.sample_rate.as_u32() == 0 {
            return Err(DspError::InvalidConfig("sample_rate must be > 0"));
        }
        self.sample_rate = ctx.sample_rate;
        self.max_block_size = ctx.max_block_size;

        // Allocate delay headroom for max 0.7 ms Woodworth ITD + Hermite taps.
        let max_itd_samples = ceil(0.001 * ctx.sample_rate.as_f64()) as usize + 8;
        self.delay_line = DelayLine64::new(max_itd_samples);

        self.azimuth_smooth.set_time_ms(4.0, ctx.sample_rate);
        self.width_smooth.set_time_ms(4.0, ctx.sample_rate);
        self.reset();
        Ok(())
    }

    fn reset(&mut self) {
        self.delay_line.reset();
        self.ild_l.reset();
        self.ild_r.reset();
        self.last_ild_gain_l = f64::NAN;
        self.last_ild_gain_r = f64::NAN;

        self.azimuth_smooth.reset(self.params.azimuth_deg);
        self.width_smooth.reset(self.params.width);
        let pan = Self::azimuth_to_pan(self.params.azimuth_deg);
        self.update_ild_filters(pan);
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
                    node: SPATIAL_PANNER_DESCRIPTOR.type_name,
                })?;
        let (out_l, out_r) = ctx
            .audio_out
            .first_mut()
            .and_then(AudioSliceMut::as_stereo_mut)
            .ok_or(DspError::PortMismatch {
                node: SPATIAL_PANNER_DESCRIPTOR.type_name,
            })?;
        if in_slice.len() < frames || out_l.len() < frames || out_r.len() < frames {
            return Err(DspError::PortMismatch {
                node: SPATIAL_PANNER_DESCRIPTOR.type_name,
            });
        }
        if frames == 0 {
            return Ok(());
        }

        let sr_f64 = self.sample_rate.as_f64();
        let enable_itd = self.config.enable_itd;
        let pan_scale = if enable_itd { ITD_PAN_SCALE } else { 1.0 };

        for i in 0..frames {
            let x = flush_denormal_f64(in_slice[i] as f64);
            let az = self.azimuth_smooth.next_sample();
            let width = self.width_smooth.next_sample();

            let pan = Self::azimuth_to_pan(az);
            let (g_l, g_r) = equal_power_pan(pan * pan_scale);

            self.delay_line.push(x);

            let (sig_l, sig_r) = if enable_itd && pan != 0.0 {
                let itd_samples = woodworth_itd_s(fabs(pan)) * sr_f64;
                if pan > 0.0 {
                    // Source on right: left ear delayed by Woodworth ITD.
                    (read_delay_smooth(&self.delay_line, itd_samples), x)
                } else {
                    // Source on left: right ear delayed by Woodworth ITD.
                    (x, read_delay_smooth(&self.delay_line, itd_samples))
                }
            } else {
                (x, x)
            };

            self.update_ild_filters(pan);
            let pre_l = self.ild_l.process_sample(sig_l * g_l);
            let pre_r = self.ild_r.process_sample(sig_r * g_r);

            // Mid/Side stereo width control (width == 1.0 is exact identity).
            let mid = 0.5 * (pre_l + pre_r);
            let side = 0.5 * (pre_l - pre_r);
            let y_l = mid + width * side;
            let y_r = mid - width * side;

            out_l[i] = flush_denormal_f64(y_l) as f32;
            out_r[i] = flush_denormal_f64(y_r) as f32;
        }

        if let Err(sample_offset) = validate_block_finite(&out_l[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        if let Err(sample_offset) = validate_block_finite(&out_r[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "azimuth_deg" => Some(PARAM_AZIMUTH_DEG),
            "width" => Some(PARAM_WIDTH),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        match id {
            PARAM_AZIMUTH_DEG => {
                let v = validate_range("azimuth_deg", value, -180.0, 180.0)?;
                self.params.azimuth_deg = v;
                self.azimuth_smooth.set_target(v);
                Ok(())
            }
            PARAM_WIDTH => {
                let v = validate_range("width", value, 0.0, 2.0)?;
                self.params.width = v;
                self.width_smooth.set_target(v);
                Ok(())
            }
            _ => Err(DspError::UnknownParam("unknown SpatialPanner param id")),
        }
    }
}
