#![forbid(unsafe_code)]

//! `physfx-analysis`: Acoustic telemetry and closed-loop agent feedback contract.

mod loudness;
mod plot;
mod reference;
mod sanity;
mod spectral;
mod temporal;

use physfx_core::signal::SampleRate;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::loudness::measure_loudness;
pub use crate::plot::{
    PlotOptions, render_diff_spectrogram_png, render_spectrogram_png, write_diff_spectrogram_png,
    write_spectrogram_png,
};
pub use crate::reference::{analyze_with_reference, compute_reference_diff};
pub use crate::sanity::{MIN_LOOP_SEAM_FRAMES, SILENCE_THRESHOLD_LIN, measure_loop_seam_click_db};

#[derive(Debug, Error)]
pub enum AnalysisError {
    #[error("empty audio buffer")]
    EmptyBuffer,
    #[error("invalid sample rate: {0}")]
    InvalidSampleRate(u32),
    #[error(
        "mismatched channel lengths: channel {channel} has {actual} frames, expected {expected}"
    )]
    MismatchedChannelLengths {
        channel: usize,
        expected: usize,
        actual: usize,
    },
    #[error("loudness metering error: {0}")]
    Loudness(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("plot rendering error: {0}")]
    Plot(String),
}

/// Configuration options for [`analyze_buffer`].
#[derive(Clone, Debug, Default)]
pub struct AnalyzeOptions {
    pub output_path: Option<String>,
    pub render_time_ms: f64,
    pub pdc_total_latency_samples: usize,
    pub trimmed_peak_time_ms: Option<f64>,
    pub physical_arrival_delay_s: Option<f64>,
    pub measure_loop_seam: bool,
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

/// Analyzes a planar multi-channel audio buffer and produces a Section 7 [`TelemetryReport`].
///
/// Validates non-empty audio, matching channel lengths, and a positive sample rate.
/// Never panics on silent, 1-sample, NaN/Inf-containing, DC-only, or ultra-short buffers.
pub fn analyze_buffer(
    channels: &[&[f32]],
    sample_rate: SampleRate,
    opts: &AnalyzeOptions,
) -> Result<TelemetryReport, AnalysisError> {
    let num_frames = validate_buffer(channels, sample_rate)?;
    let sanitized = sanitize_buffer(channels);
    let clean = sanitized.as_slices();
    let energies = frame_energies(&clean, num_frames);

    let sanity = sanity::compute_sanity(
        channels,
        &clean,
        num_frames,
        opts.measure_loop_seam,
        opts.physical_arrival_delay_s,
    );
    let loudness = loudness::compute_loudness(&clean, &energies, num_frames, sample_rate)?;
    let temporal =
        temporal::compute_temporal(&clean, &energies, sample_rate, opts.trimmed_peak_time_ms);
    let spectral = spectral::compute_spectral(&clean, &energies, sample_rate);

    let render_time_ms = if opts.render_time_ms.is_finite() {
        opts.render_time_ms
    } else {
        0.0
    };
    let duration_s = (num_frames as f64) / sample_rate.as_f64();

    Ok(TelemetryReport {
        status: String::from("ok"),
        output_path: opts.output_path.clone(),
        render_time_ms,
        duration_s,
        pdc_total_latency_samples: opts.pdc_total_latency_samples,
        sanity,
        loudness,
        temporal,
        spectral,
        reference_diff: ReferenceDiff {
            enabled: false,
            ..Default::default()
        },
    })
}

/// Validates sample rate (> 0), non-empty channels/frames, and matching channel lengths.
pub(crate) fn validate_buffer(
    channels: &[&[f32]],
    sample_rate: SampleRate,
) -> Result<usize, AnalysisError> {
    if sample_rate.as_u32() == 0 {
        return Err(AnalysisError::InvalidSampleRate(0));
    }
    if channels.is_empty() {
        return Err(AnalysisError::EmptyBuffer);
    }
    let expected = channels[0].len();
    for (idx, ch) in channels.iter().enumerate().skip(1) {
        if ch.len() != expected {
            return Err(AnalysisError::MismatchedChannelLengths {
                channel: idx,
                expected,
                actual: ch.len(),
            });
        }
    }
    if expected == 0 {
        return Err(AnalysisError::EmptyBuffer);
    }
    Ok(expected)
}

/// Holds either a zero-copy view of already-finite audio or a sanitized finite copy.
pub(crate) enum SanitizedAudio<'a> {
    Borrowed(&'a [&'a [f32]]),
    Owned(Vec<Vec<f32>>),
}

impl<'a> SanitizedAudio<'a> {
    pub(crate) fn as_slices(&self) -> Vec<&[f32]> {
        match self {
            Self::Borrowed(ch) => ch.to_vec(),
            Self::Owned(owned) => owned.iter().map(Vec::as_slice).collect(),
        }
    }
}

/// Returns a zero-copy view if all samples are finite, or a sanitized copy with non-finite
/// samples replaced by `0.0`.
pub(crate) fn sanitize_buffer<'a>(channels: &'a [&'a [f32]]) -> SanitizedAudio<'a> {
    let any_non_finite = channels.iter().any(|ch| ch.iter().any(|&s| !s.is_finite()));
    if !any_non_finite {
        return SanitizedAudio::Borrowed(channels);
    }

    let owned = channels
        .iter()
        .map(|ch| {
            ch.iter()
                .map(|&s| if s.is_finite() { s } else { 0.0 })
                .collect()
        })
        .collect();
    SanitizedAudio::Owned(owned)
}

/// Computes per-frame channel-averaged instantaneous energy `(1/C) * sum_c x_c[n]^2`.
pub(crate) fn frame_energies(clean_channels: &[&[f32]], num_frames: usize) -> Vec<f64> {
    let mut energies = vec![0.0f64; num_frames];
    if clean_channels.is_empty() || num_frames == 0 {
        return energies;
    }

    let inv_c = 1.0 / (clean_channels.len() as f64);
    for &ch in clean_channels {
        for (dst, &sample) in energies.iter_mut().zip(ch.iter()) {
            let v = sample as f64;
            *dst += v * v;
        }
    }
    for e in &mut energies {
        *e *= inv_c;
    }
    energies
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_buffer_borrows_when_clean_and_copies_when_non_finite() {
        let clean = [0.1f32, -0.2, 0.3];
        let clean_channels: [&[f32]; 1] = [&clean];
        let borrowed = sanitize_buffer(&clean_channels);
        assert!(matches!(borrowed, SanitizedAudio::Borrowed(_)));

        let dirty = [0.1f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        let dirty_channels: [&[f32]; 1] = [&dirty];
        let owned = sanitize_buffer(&dirty_channels);
        assert!(matches!(owned, SanitizedAudio::Owned(_)));
        let slices = owned.as_slices();
        assert_eq!(slices[0], &[0.1f32, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn frame_energies_averages_channel_power() {
        let left = [0.5f32, 1.0, 0.0];
        let right = [-0.5f32, 0.0, 0.0];
        let e = frame_energies(&[&left, &right], 3);
        assert!((e[0] - 0.25).abs() < 1.0e-12);
        assert!((e[1] - 0.50).abs() < 1.0e-12);
        assert_eq!(e[2], 0.0);
    }

    #[test]
    fn validate_buffer_rejects_invalid_inputs() {
        assert!(matches!(
            validate_buffer(&[&[0.0]], SampleRate(0)),
            Err(AnalysisError::InvalidSampleRate(0))
        ));
        let empty: &[&[f32]] = &[];
        assert!(matches!(
            validate_buffer(empty, SampleRate::HZ_48000),
            Err(AnalysisError::EmptyBuffer)
        ));
        assert!(matches!(
            validate_buffer(&[&[], &[]], SampleRate::HZ_48000),
            Err(AnalysisError::EmptyBuffer)
        ));
        assert!(matches!(
            validate_buffer(&[&[0.0], &[0.0, 0.0]], SampleRate::HZ_48000),
            Err(AnalysisError::MismatchedChannelLengths {
                channel: 1,
                expected: 1,
                actual: 2
            })
        ));
    }
}
