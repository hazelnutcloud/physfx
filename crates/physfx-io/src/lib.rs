#![forbid(unsafe_code)]

//! `physfx-io`: Custom RIFF/WAV writer (`fmt `, `data`, `smpl`, `bext`, `cue `),
//! unified audio decoding (`symphonia`) + offline SRC (`rubato`), and `manifest.json` export.

use std::collections::BTreeMap;

use physfx_core::signal::{ChannelCount, SampleRate};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum IoError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("unsupported format: {0}")]
    UnsupportedFormat(String),
    #[error("decode error: {0}")]
    Decode(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WavBitDepth {
    Pcm16,
    Pcm24,
    F32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoopRegion {
    pub start_sample: u32,
    pub end_sample: u32,
    pub midi_unity_note: u32,
    pub midi_pitch_fraction: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CueMarker {
    pub id: u32,
    pub sample_offset: u32,
    pub label: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BextMetadata {
    pub description: String,
    pub originator: String,
    pub originator_reference: String,
    pub patch_sha256: String,
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct WavWriteOptions {
    pub sample_rate: SampleRate,
    pub channels: ChannelCount,
    pub bit_depth: WavBitDepth,
    pub loop_region: Option<LoopRegion>,
    pub cue_markers: Vec<CueMarker>,
    pub bext: Option<BextMetadata>,
}

/// Game-engine variation/sweep manifest entry (`manifest.json`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ManifestEntry {
    pub file: String,
    pub stem: String,
    pub variation_index: u32,
    pub seed: u64,
    pub patch_sha256: String,
    pub resolved_macros: BTreeMap<String, f64>,
    pub original_peak_time_s: f64,
    pub trimmed_peak_time_s: f64,
    pub physical_arrival_delay_s: Option<f64>,
    pub momentary_max_lufs: Option<f64>,
    pub integrated_lufs: Option<f64>,
    pub fundamental_hz: Option<f64>,
    pub loop_region: Option<LoopRegion>,
}
