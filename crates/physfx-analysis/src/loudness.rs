//! Transient-safe EBU R128 loudness, 50ms sliding RMS, true peak, and crest factor metering.

use ebur128::{EbuR128, Mode};
use physfx_core::math::{fabs, lin_to_db, log10, round, sqrt};
use physfx_core::signal::SampleRate;

use crate::sanity::SILENCE_THRESHOLD_LIN;
use crate::{AnalysisError, LoudnessMetrics, frame_energies, sanitize_buffer, validate_buffer};

/// Standalone EBU R128 + transient-safe loudness measurement helper.
///
/// Exposed publicly for offline normalization in `physfx-engine` as well as telemetry reporting.
/// Handles mono/stereo/multi-channel planar buffers and sanitizes non-finite samples without
/// panicking.
pub fn measure_loudness(
    channels: &[&[f32]],
    sample_rate: SampleRate,
) -> Result<LoudnessMetrics, AnalysisError> {
    let num_frames = validate_buffer(channels, sample_rate)?;
    let sanitized = sanitize_buffer(channels);
    let clean = sanitized.as_slices();
    let energies = frame_energies(&clean, num_frames);
    compute_loudness(&clean, &energies, num_frames, sample_rate)
}

/// Internal loudness computation on pre-validated, sanitized planar buffers and per-frame energies.
pub(crate) fn compute_loudness(
    clean_channels: &[&[f32]],
    energies: &[f64],
    num_frames: usize,
    sample_rate: SampleRate,
) -> Result<LoudnessMetrics, AnalysisError> {
    let num_channels = clean_channels.len();
    let rate = sample_rate.as_u32();
    let duration_s = (num_frames as f64) / sample_rate.as_f64();

    // EBU R128 instance configured for M, S, I, and True Peak.
    let mode = Mode::M | Mode::S | Mode::I | Mode::TRUE_PEAK;
    let mut ebu = EbuR128::new(num_channels as u32, rate, mode)
        .map_err(|e| AnalysisError::Loudness(e.to_string()))?;

    // Match ebur128's internal 100ms block size calculation so window boundaries align cleanly.
    let samples_in_100ms = ((rate as usize) + 5) / 10;
    let samples_in_400ms = samples_in_100ms * 4;
    let samples_in_3000ms = samples_in_100ms * 30;

    let allow_momentary = num_frames >= samples_in_400ms && duration_s >= 0.4 - 1.0e-12;
    let allow_short_term = num_frames >= samples_in_3000ms && duration_s >= 3.0 - 1.0e-12;

    // Feed in 50ms chunks for 20 Hz momentary peak tracking and 10 Hz short-term peak tracking.
    let chunk_frames = (samples_in_100ms / 2).max(1);
    let mut chunk_slices: Vec<&[f32]> = Vec::with_capacity(num_channels);

    let mut momentary_max: Option<f64> = None;
    let mut short_term_max: Option<f64> = None;
    let mut next_short_term_at = samples_in_3000ms;

    let mut offset = 0usize;
    while offset < num_frames {
        let end = (offset + chunk_frames).min(num_frames);
        chunk_slices.clear();
        for &ch in clean_channels {
            chunk_slices.push(&ch[offset..end]);
        }
        ebu.add_frames_planar_f32(&chunk_slices)
            .map_err(|e| AnalysisError::Loudness(e.to_string()))?;

        let is_last = end == num_frames;

        if allow_momentary && end >= samples_in_400ms {
            let m = ebu
                .loudness_momentary()
                .map_err(|e| AnalysisError::Loudness(e.to_string()))?;
            if m.is_finite() {
                momentary_max = Some(match momentary_max {
                    Some(prev) if prev > m => prev,
                    _ => m,
                });
            }
        }

        if allow_short_term && end >= samples_in_3000ms && (end >= next_short_term_at || is_last) {
            let s = ebu
                .loudness_shortterm()
                .map_err(|e| AnalysisError::Loudness(e.to_string()))?;
            if s.is_finite() {
                short_term_max = Some(match short_term_max {
                    Some(prev) if prev > s => prev,
                    _ => s,
                });
            }
            next_short_term_at = end.saturating_add(samples_in_100ms);
        }

        offset = end;
    }

    let integrated_raw = ebu
        .loudness_global()
        .map_err(|e| AnalysisError::Loudness(e.to_string()))?;
    let integrated_lufs = if integrated_raw.is_finite() {
        Some(integrated_raw)
    } else {
        None
    };

    let mut max_true_peak = 0.0f64;
    for ch_idx in 0..num_channels {
        let tp = ebu
            .true_peak(ch_idx as u32)
            .map_err(|e| AnalysisError::Loudness(e.to_string()))?;
        if tp.is_finite() && tp > max_true_peak {
            max_true_peak = tp;
        }
    }
    let true_peak_dbtp = lin_to_db(max_true_peak);

    let peak_rms_50ms_dbfs = compute_peak_rms_50ms_dbfs(energies, sample_rate);
    let crest_factor_db = compute_crest_factor_db(clean_channels, energies);

    Ok(LoudnessMetrics {
        momentary_max_lufs: momentary_max,
        peak_rms_50ms_dbfs,
        integrated_lufs,
        short_term_max_lufs: short_term_max,
        true_peak_dbtp,
        crest_factor_db,
    })
}

/// Computes the maximum RMS level (in dBFS) over a sliding 50ms window using channel-averaged
/// per-frame energy.
fn compute_peak_rms_50ms_dbfs(energies: &[f64], sample_rate: SampleRate) -> f64 {
    let n = energies.len();
    if n == 0 {
        return lin_to_db(0.0);
    }

    let target_win = (round(sample_rate.as_f64() * 0.050) as usize).max(1);
    let win = target_win.min(n);

    let mut window_sum: f64 = energies[..win].iter().copied().sum();
    let mut max_sum = window_sum;

    for end in win..n {
        let start = end + 1 - win;
        if start.is_multiple_of(win) {
            // Recompute periodically so running subtraction cannot accumulate float drift.
            window_sum = energies[start..=end].iter().copied().sum();
        } else {
            window_sum += energies[end] - energies[start - 1];
            if window_sum < 0.0 {
                window_sum = 0.0;
            }
        }
        if window_sum > max_sum {
            max_sum = window_sum;
        }
    }

    let peak_rms = sqrt(max_sum / (win as f64));
    lin_to_db(peak_rms)
}

/// Computes crest factor `20 * log10(peak_abs / overall_rms)` (`0.0` when silent).
fn compute_crest_factor_db(clean_channels: &[&[f32]], energies: &[f64]) -> f64 {
    if energies.is_empty() {
        return 0.0;
    }

    let mut peak_abs = 0.0f64;
    for &ch in clean_channels {
        for &s in ch {
            let mag = fabs(s as f64);
            if mag > peak_abs {
                peak_abs = mag;
            }
        }
    }

    if peak_abs < SILENCE_THRESHOLD_LIN {
        return 0.0;
    }

    let mean_energy = energies.iter().copied().sum::<f64>() / (energies.len() as f64);
    let overall_rms = sqrt(mean_energy);
    if overall_rms <= 1.0e-15 {
        return 0.0;
    }

    let ratio = peak_abs / overall_rms;
    if ratio <= 0.0 || !ratio.is_finite() {
        return 0.0;
    }

    20.0 * log10(ratio)
}
