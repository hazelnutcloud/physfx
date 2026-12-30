#![forbid(unsafe_code)]

//! `physfx-analysis`: Acoustic telemetry and closed-loop agent feedback contract.

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AnalysisError {
    #[error("empty audio buffer")]
    EmptyBuffer,
    #[error("invalid sample rate: {0}")]
    InvalidSampleRate(u32),
    #[error("loudness metering error: {0}")]
    Loudness(String),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TelemetryReport {
    pub status: String,
    pub output_path: Option<String>,
    pub render_time_ms: f64,
    pub duration_s: f64,
    pub pdc_total_latency_samples: usize,
    pub sanity: SanityMetrics,
    pub loudness: LoudnessMetrics,
    pub temporal: TemporalMetrics,
    pub spectral: SpectralMetrics,
    pub reference_diff: ReferenceDiff,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SanityMetrics {
    pub has_nan_or_inf: bool,
    pub is_silent: bool,
    pub clipped_samples: u64,
    pub dc_offset: f64,
    pub loop_seam_click_db: Option<f64>,
    pub physical_arrival_delay_s: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoudnessMetrics {
    pub momentary_max_lufs: Option<f64>,
    pub peak_rms_50ms_dbfs: f64,
    pub integrated_lufs: Option<f64>,
    pub short_term_max_lufs: Option<f64>,
    pub true_peak_dbtp: f64,
    pub crest_factor_db: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TemporalMetrics {
    pub attack_10_to_90_ms: f64,
    pub peak_time_ms: f64,
    pub trimmed_peak_time_ms: f64,
    pub effective_decay_t60_ms: Option<f64>,
    pub pressure_derivative_skewness: f64,
    pub envelope_rms_db_100ms_bins: Vec<f64>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BandEnergyRatio {
    pub sub: f64,
    pub bass: f64,
    pub mid: f64,
    pub high: f64,
    pub air: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SegmentSpectral {
    pub centroid_hz: f64,
    pub rolloff_85_hz: f64,
    pub flatness: f64,
    pub band_energy_ratio: BandEnergyRatio,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SpectralSegments {
    pub onset_0_50ms: SegmentSpectral,
    pub body_50_250ms: SegmentSpectral,
    pub tail_250ms_plus: SegmentSpectral,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SpectralMetrics {
    pub fundamental_hz: Option<f64>,
    pub harmonicity: f64,
    pub segments: SpectralSegments,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BandDeltaDb {
    pub sub: f64,
    pub bass: f64,
    pub mid: f64,
    pub high: f64,
    pub air: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SignedDeltas {
    pub momentary_lufs_delta: f64,
    pub attack_ms_delta: f64,
    pub decay_t60_ms_delta: f64,
    pub onset_band_delta_db: BandDeltaDb,
    pub body_band_delta_db: BandDeltaDb,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ReferenceDiff {
    pub enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub onset_alignment_offset_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mr_stft_loss: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log_mel_distance: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub envelope_l1_db: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signed_deltas: Option<SignedDeltas>,
}
