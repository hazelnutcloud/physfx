//! Oversampled nonlinear waveshaper (`utility.Waveshaper`) with exact PDC latency reporting.

use physfx_core::math::{FRAC_PI_2, PI, db_to_lin, fabs, lerp, sin, tanh};
use physfx_core::prelude::{
    AudioSlice, AudioSliceMut, DspError, DspNode, NodeCategory, NodeDescriptor, OnePoleSmoother,
    OversampleFactor, Oversampler, PortDirection, PortSpec, PortType, PrepareContext,
    ProcessContext, SampleRate, SignalDomain, validate_block_finite,
};
use serde::{Deserialize, Serialize};

use crate::meta::{ParamMeta, serde_oversample, validate_range};

/// Static port table for [`Waveshaper`].
pub const WAVESHAPER_PORTS: &[PortSpec] = &[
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

/// Static descriptor for [`Waveshaper`].
pub const WAVESHAPER_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "utility.Waveshaper",
    category: NodeCategory::Utility,
    summary: "Oversampled nonlinear waveshaper (Tanh, AsymmetricClip, Wavefold, RingMod) with exact PDC latency",
    ports: WAVESHAPER_PORTS,
};

/// Parameter metadata table for [`Waveshaper`].
pub const WAVESHAPER_PARAMS: &[ParamMeta] = &[
    ParamMeta {
        name: "drive_db",
        default: 0.0,
        min: -24.0,
        max: 60.0,
        unit: "dB",
        description: "Pre-shaper input drive gain in dB",
    },
    ParamMeta {
        name: "asymmetry",
        default: 0.0,
        min: -1.0,
        max: 1.0,
        unit: "ratio",
        description: "Polarity asymmetry bias (-1.0..=1.0) introducing even harmonics",
    },
    ParamMeta {
        name: "mix",
        default: 1.0,
        min: 0.0,
        max: 1.0,
        unit: "ratio",
        description: "Phase-coherent dry/wet blend (0.0 = dry, 1.0 = wet)",
    },
];

const PARAM_DRIVE_DB: usize = 0;
const PARAM_ASYMMETRY: usize = 1;
const PARAM_MIX: usize = 2;

/// Nonlinear transfer curve mode for [`Waveshaper`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShapeMode {
    #[default]
    Tanh,
    AsymmetricClip,
    Wavefold,
    RingMod,
}

/// Init-time structural configuration for [`Waveshaper`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WaveshaperConfig {
    pub shape_mode: ShapeMode,
    #[serde(with = "serde_oversample")]
    pub oversample_factor: OversampleFactor,
}

impl Default for WaveshaperConfig {
    fn default() -> Self {
        Self {
            shape_mode: ShapeMode::Tanh,
            oversample_factor: OversampleFactor::X4,
        }
    }
}

/// Real-time modulatable parameters for [`Waveshaper`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WaveshaperParams {
    pub drive_db: f64,
    pub asymmetry: f64,
    pub mix: f64,
}

impl Default for WaveshaperParams {
    fn default() -> Self {
        Self {
            drive_db: 0.0,
            asymmetry: 0.0,
            mix: 1.0,
        }
    }
}

impl WaveshaperParams {
    fn validate(&self) -> Result<(), DspError> {
        validate_range("drive_db", self.drive_db, -24.0, 60.0)?;
        validate_range("asymmetry", self.asymmetry, -1.0, 1.0)?;
        validate_range("mix", self.mix, 0.0, 1.0)?;
        Ok(())
    }
}

#[inline]
fn apply_shape(mode: ShapeMode, u: f64, asym: f64) -> f64 {
    match mode {
        ShapeMode::Tanh => {
            if fabs(asym) < 1.0e-9 {
                tanh(u)
            } else {
                let b = asym * 0.75;
                tanh(u + b) - tanh(b)
            }
        }
        ShapeMode::AsymmetricClip => {
            let pos_lim = 0.85 * (1.0 - 0.45 * asym);
            let neg_lim = 1.15 * (1.0 + 0.45 * asym);
            if u >= 0.0 {
                pos_lim * tanh(u / pos_lim)
            } else {
                neg_lim * tanh(u / neg_lim)
            }
        }
        ShapeMode::Wavefold => {
            let b = asym * 0.5;
            sin(FRAC_PI_2 * (u + b)) - sin(FRAC_PI_2 * b)
        }
        ShapeMode::RingMod => tanh(u) * sin(PI * (u + asym * 0.5)),
    }
}

/// Anti-aliased nonlinear waveshaper node (`utility.Waveshaper`).
#[derive(Clone, Debug)]
pub struct Waveshaper {
    config: WaveshaperConfig,
    params: WaveshaperParams,
    sample_rate: SampleRate,
    max_block_size: usize,
    oversampler: Oversampler,
    drive_smooth: OnePoleSmoother,
    asym_smooth: OnePoleSmoother,
    mix_smooth: OnePoleSmoother,
}

impl Waveshaper {
    pub fn new(config: WaveshaperConfig, params: WaveshaperParams) -> Result<Self, DspError> {
        params.validate()?;
        let sr = SampleRate::HZ_48000;
        let os_sr = SampleRate(sr.as_u32() * (config.oversample_factor.factor() as u32));
        Ok(Self {
            oversampler: Oversampler::new(config.oversample_factor, 0),
            drive_smooth: OnePoleSmoother::new(params.drive_db, 2.0, os_sr),
            asym_smooth: OnePoleSmoother::new(params.asymmetry, 2.0, os_sr),
            mix_smooth: OnePoleSmoother::new(params.mix, 2.0, os_sr),
            config,
            params,
            sample_rate: sr,
            max_block_size: 0,
        })
    }

    pub fn config(&self) -> &WaveshaperConfig {
        &self.config
    }

    pub fn params(&self) -> &WaveshaperParams {
        &self.params
    }

    pub fn params_meta() -> &'static [ParamMeta] {
        WAVESHAPER_PARAMS
    }
}

impl DspNode for Waveshaper {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &WAVESHAPER_DESCRIPTOR
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<(), DspError> {
        if ctx.sample_rate.as_u32() == 0 {
            return Err(DspError::InvalidConfig("sample_rate must be > 0"));
        }
        self.sample_rate = ctx.sample_rate;
        self.max_block_size = ctx.max_block_size;
        self.oversampler = Oversampler::new(self.config.oversample_factor, ctx.max_block_size);
        let os_sr =
            SampleRate(ctx.sample_rate.as_u32() * (self.config.oversample_factor.factor() as u32));
        self.drive_smooth.set_time_ms(2.0, os_sr);
        self.asym_smooth.set_time_ms(2.0, os_sr);
        self.mix_smooth.set_time_ms(2.0, os_sr);
        self.reset();
        Ok(())
    }

    fn reset(&mut self) {
        self.oversampler.reset();
        self.drive_smooth.reset(self.params.drive_db);
        self.asym_smooth.reset(self.params.asymmetry);
        self.mix_smooth.reset(self.params.mix);
    }

    fn latency_samples(&self) -> usize {
        self.oversampler.latency_samples()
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
                    node: WAVESHAPER_DESCRIPTOR.type_name,
                })?;
        let out_slice = ctx
            .audio_out
            .first_mut()
            .and_then(AudioSliceMut::as_mono_mut)
            .ok_or(DspError::PortMismatch {
                node: WAVESHAPER_DESCRIPTOR.type_name,
            })?;
        if in_slice.len() < frames || out_slice.len() < frames {
            return Err(DspError::PortMismatch {
                node: WAVESHAPER_DESCRIPTOR.type_name,
            });
        }
        if frames == 0 {
            return Ok(());
        }

        let mode = self.config.shape_mode;
        let drive_sm = &mut self.drive_smooth;
        let asym_sm = &mut self.asym_smooth;
        let mix_sm = &mut self.mix_smooth;

        // Dry/wet blending runs inside the oversampled domain so dry and wet share identical
        // linear-phase latency with zero comb filtering.
        self.oversampler
            .process_block(&in_slice[..frames], &mut out_slice[..frames], |buf| {
                for s in buf.iter_mut() {
                    let dry = *s;
                    let drive = db_to_lin(drive_sm.next_sample());
                    let asym = asym_sm.next_sample();
                    let mix = mix_sm.next_sample();
                    let wet = apply_shape(mode, dry * drive, asym);
                    *s = lerp(dry, wet, mix);
                }
            });

        if let Err(sample_offset) = validate_block_finite(&out_slice[..frames]) {
            return Err(DspError::NumericalInstability { sample_offset });
        }
        Ok(())
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "drive_db" => Some(PARAM_DRIVE_DB),
            "asymmetry" => Some(PARAM_ASYMMETRY),
            "mix" => Some(PARAM_MIX),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        match id {
            PARAM_DRIVE_DB => {
                let v = validate_range("drive_db", value, -24.0, 60.0)?;
                self.params.drive_db = v;
                self.drive_smooth.set_target(v);
                Ok(())
            }
            PARAM_ASYMMETRY => {
                let v = validate_range("asymmetry", value, -1.0, 1.0)?;
                self.params.asymmetry = v;
                self.asym_smooth.set_target(v);
                Ok(())
            }
            PARAM_MIX => {
                let v = validate_range("mix", value, 0.0, 1.0)?;
                self.params.mix = v;
                self.mix_smooth.set_target(v);
                Ok(())
            }
            _ => Err(DspError::UnknownParam("unknown Waveshaper param id")),
        }
    }
}
