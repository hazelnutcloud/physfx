//! General-purpose DSP utility primitives (`utility.*`).
//!
//! All audio-generating utilities (`Oscillator`, `Noise`) expose calibrated `amplitude_pa`
//! (default `1.0 Pa`, ~94 dB SPL RMS) so they mix directly onto physical acoustic buses.

pub mod control_mix;
pub mod envelope;
pub mod filter;
pub mod noise;
pub mod oscillator;
pub mod waveshaper;

pub use control_mix::{
    CONTROL_MIX_DESCRIPTOR, CONTROL_MIX_PARAMS, CONTROL_MIX_PORTS, ControlMix, ControlMixConfig,
    ControlMixOp, ControlMixParams,
};
pub use envelope::{
    ENVELOPE_DESCRIPTOR, ENVELOPE_PARAMS, ENVELOPE_PORTS, EVENT_TAG_RELEASE, EVENT_TAG_TRIGGER,
    Envelope, EnvelopeConfig, EnvelopeCurve, EnvelopeParams,
};
pub use filter::{
    FILTER_DESCRIPTOR, FILTER_PARAMS, FILTER_PORTS, Filter, FilterConfig, FilterParams, FilterType,
};
pub use noise::{
    NOISE_DESCRIPTOR, NOISE_PARAMS, NOISE_PORTS, Noise, NoiseColor, NoiseConfig, NoiseParams,
};
pub use oscillator::{
    OSCILLATOR_DESCRIPTOR, OSCILLATOR_PARAMS, OSCILLATOR_PORTS, Oscillator, OscillatorConfig,
    OscillatorParams, Waveform,
};
pub use waveshaper::{
    ShapeMode, WAVESHAPER_DESCRIPTOR, WAVESHAPER_PARAMS, WAVESHAPER_PORTS, Waveshaper,
    WaveshaperConfig, WaveshaperParams,
};
