//! Temporal envelope, attack time, Schroeder T60 decay, and shock-front skewness metrics.

use physfx_core::math::{clamp, lin_to_db, log10, round, sqrt};
use physfx_core::signal::SampleRate;

use crate::TemporalMetrics;
use crate::sanity::SILENCE_THRESHOLD_LIN;

/// Computes temporal telemetry metrics from sanitized planar audio and precomputed per-frame
/// channel-averaged energies.
pub(crate) fn compute_temporal(
    clean_channels: &[&[f32]],
    energies: &[f64],
    sample_rate: SampleRate,
    trimmed_peak_time_override_ms: Option<f64>,
) -> TemporalMetrics {
    let n = energies.len();
    let sr = sample_rate.as_f64();

    // Global peak on mono energy envelope.
    let mut peak_idx = 0usize;
    let mut peak_energy = 0.0f64;
    for (i, &en) in energies.iter().enumerate() {
        if en > peak_energy {
            peak_energy = en;
            peak_idx = i;
        }
    }
    let peak_amp = sqrt(peak_energy);

    let peak_time_ms = if peak_amp < SILENCE_THRESHOLD_LIN {
        0.0
    } else {
        (peak_idx as f64 / sr) * 1000.0
    };

    let trimmed_peak_time_ms = trimmed_peak_time_override_ms
        .filter(|v| v.is_finite())
        .unwrap_or(peak_time_ms);

    let attack_10_to_90_ms = compute_attack_10_to_90_ms(energies, peak_idx, peak_amp, sr);
    let effective_decay_t60_ms = compute_schroeder_t60_ms(energies, peak_idx, peak_amp, sr);
    let pressure_derivative_skewness = compute_pressure_derivative_skewness(clean_channels, n);
    let envelope_rms_db_100ms_bins = compute_envelope_rms_bins(energies, sr);

    TemporalMetrics {
        attack_10_to_90_ms,
        peak_time_ms,
        trimmed_peak_time_ms,
        effective_decay_t60_ms,
        pressure_derivative_skewness,
        envelope_rms_db_100ms_bins,
    }
}

/// Computes the 10%-to-90% amplitude rise time leading up to `peak_idx` in milliseconds,
/// using linear sub-sample threshold crossing interpolation.
fn compute_attack_10_to_90_ms(energies: &[f64], peak_idx: usize, peak_amp: f64, sr: f64) -> f64 {
    if peak_amp < SILENCE_THRESHOLD_LIN || peak_idx == 0 {
        return 0.0;
    }

    let thresh_10 = 0.1 * peak_amp;
    let thresh_90 = 0.9 * peak_amp;

    let (idx_10, pos_10) = find_first_crossing(energies, 0, peak_idx, thresh_10);
    let (_, pos_90) = find_first_crossing(energies, idx_10, peak_idx, thresh_90);

    let delta_samples = (pos_90 - pos_10).max(0.0);
    (delta_samples / sr) * 1000.0
}

/// Finds the first sample in `start..=end` where `sqrt(energies[i]) >= thresh` and returns
/// `(integer_index, interpolated_sample_position)`.
fn find_first_crossing(energies: &[f64], start: usize, end: usize, thresh: f64) -> (usize, f64) {
    let thresh_sq = thresh * thresh;
    for (i, &en) in energies.iter().enumerate().take(end + 1).skip(start) {
        if en >= thresh_sq {
            let amp_cur = sqrt(en);
            if i == 0 {
                return (0, 0.0);
            }
            let amp_prev = sqrt(energies[i - 1]);
            if amp_prev >= thresh {
                return (i, i as f64);
            }
            let denom = amp_cur - amp_prev;
            if denom > 1.0e-30 {
                let frac = clamp((thresh - amp_prev) / denom, 0.0, 1.0);
                return (i, (i - 1) as f64 + frac);
            }
            return (i, i as f64);
        }
    }
    (end, end as f64)
}

/// Estimates `T60` decay time in milliseconds after `peak_idx` via Schroeder backward energy
/// integration (ISO 3382 T30 `-5..-35 dB` when clean dynamic range permits, falling back to
/// T20 `-5..-25 dB`).
///
/// Returns `None` if the signal is silent, too short, non-decaying (e.g., a steady tone), or
/// does not exhibit a clean exponential decay curve.
fn compute_schroeder_t60_ms(
    energies: &[f64],
    peak_idx: usize,
    peak_amp: f64,
    sr: f64,
) -> Option<f64> {
    if peak_amp < SILENCE_THRESHOLD_LIN {
        return None;
    }

    let post = &energies[peak_idx..];
    let len = post.len();
    if len < 16 {
        return None;
    }

    // Verify genuine level decay between the post-peak initial region and the clip tail so
    // finite-length steady tones (whose Schroeder integral artificially plunges at the buffer
    // end) are cleanly rejected.
    let half_len = (len / 2).max(1);
    let max_probe = (round(sr * 0.050) as usize).max(16).min(half_len);
    let min_probe = 16.min(half_len);
    let probe_len = (len / 10).clamp(min_probe, max_probe);
    let start_rms = sqrt(post[..probe_len].iter().copied().sum::<f64>() / (probe_len as f64));
    let end_rms = sqrt(post[(len - probe_len)..].iter().copied().sum::<f64>() / (probe_len as f64));
    let level_drop_db = lin_to_db(start_rms) - lin_to_db(end_rms);
    if level_drop_db < 10.0 {
        return None;
    }

    // Schroeder backward cumulative energy integration (summed from tail to peak for tail precision).
    let mut edc = vec![0.0f64; len];
    let mut running = 0.0f64;
    for i in (0..len).rev() {
        running += post[i];
        edc[i] = running;
    }

    let total_energy = edc[0];
    if total_energy <= 1.0e-30 || !total_energy.is_finite() {
        return None;
    }

    let mut edc_db = Vec::with_capacity(len);
    for &e in &edc {
        let ratio = (e / total_energy).max(1.0e-30);
        edc_db.push(10.0 * log10(ratio));
    }

    let idx_5 = edc_db.iter().position(|&v| v <= -5.0)?;

    // Prefer T30 (-5 dB to -35 dB) when the signal decayed at least 40 dB and fits cleanly.
    if level_drop_db >= 40.0
        && let Some(rel_35) = edc_db[idx_5..].iter().position(|&v| v <= -35.0)
    {
        let idx_35 = idx_5 + rel_35;
        if let Some((slope_db_per_s, r2)) = linear_fit_edc(&edc_db[idx_5..=idx_35], sr)
            && r2 >= 0.95
            && slope_db_per_s < -1.0e-9
        {
            let t60_ms = -60_000.0 / slope_db_per_s;
            if t60_ms.is_finite() && t60_ms > 0.0 {
                return Some(t60_ms);
            }
        }
    }

    // Fallback to T20 (-5 dB to -25 dB).
    let rel_25 = edc_db[idx_5..].iter().position(|&v| v <= -25.0)?;
    let idx_25 = idx_5 + rel_25;
    let (slope_db_per_s, r2) = linear_fit_edc(&edc_db[idx_5..=idx_25], sr)?;
    if r2 < 0.90 || slope_db_per_s >= -1.0e-9 {
        return None;
    }

    let t60_ms = -60_000.0 / slope_db_per_s;
    if t60_ms.is_finite() && t60_ms > 0.0 {
        Some(t60_ms)
    } else {
        None
    }
}

/// Ordinary least-squares linear fit of `y` (dB) vs sample time `k / sr`.
/// Returns `Some((slope_db_per_sec, r_squared))` when at least 8 points are available.
fn linear_fit_edc(y: &[f64], sr: f64) -> Option<(f64, f64)> {
    let m = y.len();
    if m < 8 {
        return None;
    }

    let mf = m as f64;
    let inv_sr = 1.0 / sr;
    let mean_t = 0.5 * ((m - 1) as f64) * inv_sr;
    let mean_y = y.iter().copied().sum::<f64>() / mf;

    let mut s_tt = 0.0f64;
    let mut s_ty = 0.0f64;
    let mut s_yy = 0.0f64;
    for (k, &yk) in y.iter().enumerate() {
        let dt = (k as f64) * inv_sr - mean_t;
        let dy = yk - mean_y;
        s_tt += dt * dt;
        s_ty += dt * dy;
        s_yy += dy * dy;
    }

    if s_tt <= 1.0e-30 || s_yy <= 1.0e-30 {
        return None;
    }

    let slope = s_ty / s_tt;
    let r2 = clamp((s_ty * s_ty) / (s_tt * s_yy), 0.0, 1.0);
    Some((slope, r2))
}

/// Computes the standardized 3rd central moment (skewness) of the first finite difference
/// `d[n] = x[n] - x[n-1]` on the signed mono mean waveform.
///
/// Positive skewness indicates asymmetric shock fronts / Ffowcs Williams crackle (fast
/// compression rises followed by slower rarefaction).
fn compute_pressure_derivative_skewness(clean_channels: &[&[f32]], num_frames: usize) -> f64 {
    if clean_channels.is_empty() || num_frames < 4 {
        return 0.0;
    }

    let inv_c = 1.0 / (clean_channels.len() as f64);
    let count = num_frames - 1;
    let count_f = count as f64;

    // Pass 1: mean of first differences (equals (x[N-1] - x[0]) / (N-1), computed explicitly for
    // consistency with two-pass moment estimation).
    let mono_at = |idx: usize| -> f64 {
        let mut s = 0.0f64;
        for &ch in clean_channels {
            s += ch[idx] as f64;
        }
        s * inv_c
    };

    let mut prev = mono_at(0);
    let mut sum_d = 0.0f64;
    for i in 1..num_frames {
        let cur = mono_at(i);
        sum_d += cur - prev;
        prev = cur;
    }
    let mean_d = sum_d / count_f;

    // Pass 2: central 2nd and 3rd moments (numerically stable against catastrophic cancellation).
    let mut prev = mono_at(0);
    let mut m2_sum = 0.0f64;
    let mut m3_sum = 0.0f64;
    for i in 1..num_frames {
        let cur = mono_at(i);
        let centered = (cur - prev) - mean_d;
        let c2 = centered * centered;
        m2_sum += c2;
        m3_sum += c2 * centered;
        prev = cur;
    }

    let m2 = m2_sum / count_f;
    if m2 <= 1.0e-30 || !m2.is_finite() {
        return 0.0;
    }

    let m3 = m3_sum / count_f;
    let denom = m2 * sqrt(m2);
    if denom <= 1.0e-45 {
        return 0.0;
    }

    let skew = m3 / denom;
    if skew.is_finite() { skew } else { 0.0 }
}

/// Computes the RMS level in dBFS for each 100ms bin across the buffer.
fn compute_envelope_rms_bins(energies: &[f64], sr: f64) -> Vec<f64> {
    if energies.is_empty() {
        return Vec::new();
    }

    let bin_frames = (round(sr * 0.100) as usize).max(1);
    let mut bins = Vec::with_capacity(energies.len().div_ceil(bin_frames));

    for chunk in energies.chunks(bin_frames) {
        let mean_e = chunk.iter().copied().sum::<f64>() / (chunk.len() as f64);
        bins.push(lin_to_db(sqrt(mean_e)));
    }

    bins
}
