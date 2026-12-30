//! Core audio buffers, calibrated signal domains, port descriptors, and block events.

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

/// Default outer signal-graph processing block size (samples).
pub const DEFAULT_BLOCK_SIZE: usize = 64;

/// Maximum supported outer signal-graph block size (samples).
pub const MAX_BLOCK_SIZE: usize = 256;

/// Sample rate in Hz.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SampleRate(pub u32);

impl SampleRate {
    pub const HZ_44100: Self = Self(44_100);
    pub const HZ_48000: Self = Self(48_000);
    pub const HZ_96000: Self = Self(96_000);

    #[inline]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn as_f64(self) -> f64 {
        self.0 as f64
    }

    #[inline]
    pub fn inv_f64(self) -> f64 {
        1.0 / (self.0 as f64)
    }

    #[inline]
    pub fn nyquist_f64(self) -> f64 {
        0.5 * (self.0 as f64)
    }
}

/// Supported channel layouts for audio ports and buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChannelCount {
    Mono = 1,
    Stereo = 2,
}

impl ChannelCount {
    #[inline]
    pub const fn as_usize(self) -> usize {
        self as usize
    }
}

/// Physical/logical signal calibration domain for graph ports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SignalDomain {
    /// Calibrated acoustic pressure in Pascals (`1.0 == 1.0 Pa`, ~94 dB SPL RMS).
    PressurePa,
    /// Normalized line-level digital audio (`[-1.0, 1.0]` corresponding to `0 dBFS`).
    LineDbfs,
    /// Unitless or parameter-specific control signal (`f64`).
    Control,
    /// Discrete sample-accurate event triggers.
    Event,
}

/// Typed signal port kinds in the DAG.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PortType {
    AudioMono,
    AudioStereo,
    ControlRate,
    EventTrigger,
}

/// Port direction on a DSP node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PortDirection {
    Input,
    Output,
}

/// Static specification of a single node port.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortSpec {
    pub name: &'static str,
    pub port_type: PortType,
    pub direction: PortDirection,
    pub domain: SignalDomain,
}

/// High-level taxonomy category for agent discovery (`physfx schema --list`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeCategory {
    BlastsBallistics,
    EnginesRotors,
    SolidsContacts,
    FluidsWindElectrical,
    EnvironmentSpace,
    Mastering,
    Utility,
}

/// Static descriptor exposed by every [`crate::node::DspNode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeDescriptor {
    pub type_name: &'static str,
    pub category: NodeCategory,
    pub summary: &'static str,
    pub ports: &'static [PortSpec],
}

/// Event trigger payload delivered to nodes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EventPayload {
    /// Normalized intensity/velocity (typically `0.0..=1.0`, though physical nodes may accept `> 1.0`).
    pub velocity: f64,
    /// Optional user/event tag for multi-articulation nodes.
    pub tag: u32,
}

/// Sample-accurate event relative to the start of the current processing block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockEvent {
    /// Sample offset within `0..block_frames`.
    pub sample_offset: usize,
    pub payload: EventPayload,
}

/// Owned planar mono or stereo audio block buffer (allocated in `prepare()`, zero-alloc in `process()`).
#[derive(Clone, Debug)]
pub struct AudioBuf {
    channels: ChannelCount,
    left: Vec<f32>,
    right: Vec<f32>,
}

impl AudioBuf {
    /// Allocates a zero-initialized planar buffer for `max_frames`.
    pub fn new(channels: ChannelCount, max_frames: usize) -> Self {
        let left = vec![0.0f32; max_frames];
        let right = match channels {
            ChannelCount::Mono => Vec::new(),
            ChannelCount::Stereo => vec![0.0f32; max_frames],
        };
        Self {
            channels,
            left,
            right,
        }
    }

    #[inline]
    pub fn channels(&self) -> ChannelCount {
        self.channels
    }

    #[inline]
    pub fn capacity_frames(&self) -> usize {
        self.left.len()
    }

    /// Zeroes the first `frames` samples without reallocating.
    #[inline]
    pub fn clear(&mut self, frames: usize) {
        self.left[..frames].fill(0.0);
        if self.channels == ChannelCount::Stereo {
            self.right[..frames].fill(0.0);
        }
    }

    /// Borrows an immutable view of the first `frames` samples.
    #[inline]
    pub fn as_slice(&self, frames: usize) -> AudioSlice<'_> {
        match self.channels {
            ChannelCount::Mono => AudioSlice::Mono(&self.left[..frames]),
            ChannelCount::Stereo => AudioSlice::Stereo(&self.left[..frames], &self.right[..frames]),
        }
    }

    /// Borrows a mutable view of the first `frames` samples.
    #[inline]
    pub fn as_slice_mut(&mut self, frames: usize) -> AudioSliceMut<'_> {
        match self.channels {
            ChannelCount::Mono => AudioSliceMut::Mono(&mut self.left[..frames]),
            ChannelCount::Stereo => {
                AudioSliceMut::Stereo(&mut self.left[..frames], &mut self.right[..frames])
            }
        }
    }

    /// Accumulates `src` scaled by linear `gain` into `self`.
    ///
    /// Mono-to-stereo upmixing follows the `-3.01 dB` equal-power center pan law (`1 / sqrt(2)`).
    #[inline]
    pub fn add_scaled_from(&mut self, src: AudioSlice<'_>, gain: f32) {
        match (self.channels, src) {
            (ChannelCount::Mono, AudioSlice::Mono(s)) => {
                for (d, &x) in self.left[..s.len()].iter_mut().zip(s.iter()) {
                    *d += x * gain;
                }
            }
            (ChannelCount::Stereo, AudioSlice::Mono(s)) => {
                let g = gain * (crate::math::FRAC_1_SQRT_2 as f32);
                for ((dl, dr), &x) in self.left[..s.len()]
                    .iter_mut()
                    .zip(self.right[..s.len()].iter_mut())
                    .zip(s.iter())
                {
                    let v = x * g;
                    *dl += v;
                    *dr += v;
                }
            }
            (ChannelCount::Stereo, AudioSlice::Stereo(sl, sr)) => {
                for ((dl, dr), (&xl, &xr)) in self.left[..sl.len()]
                    .iter_mut()
                    .zip(self.right[..sr.len()].iter_mut())
                    .zip(sl.iter().zip(sr.iter()))
                {
                    *dl += xl * gain;
                    *dr += xr * gain;
                }
            }
            (ChannelCount::Mono, AudioSlice::Stereo(sl, sr)) => {
                // Downmix stereo to mono preserving energy: 0.5 * (L + R).
                let g = gain * 0.5;
                for (d, (&xl, &xr)) in self.left[..sl.len()]
                    .iter_mut()
                    .zip(sl.iter().zip(sr.iter()))
                {
                    *d += (xl + xr) * g;
                }
            }
        }
    }
}

/// Borrowed immutable planar audio block view.
#[derive(Clone, Copy, Debug)]
pub enum AudioSlice<'a> {
    Mono(&'a [f32]),
    Stereo(&'a [f32], &'a [f32]),
}

impl<'a> AudioSlice<'a> {
    #[inline]
    pub fn frames(&self) -> usize {
        match self {
            Self::Mono(l) | Self::Stereo(l, _) => l.len(),
        }
    }

    #[inline]
    pub fn channels(&self) -> ChannelCount {
        match self {
            Self::Mono(_) => ChannelCount::Mono,
            Self::Stereo(_, _) => ChannelCount::Stereo,
        }
    }

    #[inline]
    pub fn as_mono(&self) -> Option<&'a [f32]> {
        match self {
            Self::Mono(l) => Some(l),
            Self::Stereo(_, _) => None,
        }
    }

    #[inline]
    pub fn as_stereo(&self) -> Option<(&'a [f32], &'a [f32])> {
        match self {
            Self::Stereo(l, r) => Some((l, r)),
            Self::Mono(_) => None,
        }
    }
}

/// Borrowed mutable planar audio block view.
#[derive(Debug)]
pub enum AudioSliceMut<'a> {
    Mono(&'a mut [f32]),
    Stereo(&'a mut [f32], &'a mut [f32]),
}

impl<'a> AudioSliceMut<'a> {
    #[inline]
    pub fn frames(&self) -> usize {
        match self {
            Self::Mono(l) | Self::Stereo(l, _) => l.len(),
        }
    }

    #[inline]
    pub fn channels(&self) -> ChannelCount {
        match self {
            Self::Mono(_) => ChannelCount::Mono,
            Self::Stereo(_, _) => ChannelCount::Stereo,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        match self {
            Self::Mono(l) => l.fill(0.0),
            Self::Stereo(l, r) => {
                l.fill(0.0);
                r.fill(0.0);
            }
        }
    }

    #[inline]
    pub fn as_mono_mut(&mut self) -> Option<&mut [f32]> {
        match self {
            Self::Mono(l) => Some(l),
            Self::Stereo(_, _) => None,
        }
    }

    #[inline]
    pub fn as_stereo_mut(&mut self) -> Option<(&mut [f32], &mut [f32])> {
        match self {
            Self::Stereo(l, r) => Some((l, r)),
            Self::Mono(_) => None,
        }
    }
}
