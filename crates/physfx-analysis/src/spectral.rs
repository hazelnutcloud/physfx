//! Phase-segmented FFT spectral telemetry (`realfft`) and McLeod/YIN pitch & harmonicity estimation.

use physfx_core::math::{TAU, clamp, cos, exp, fabs, floor, ln, round, sqrt};
use physfx_core::signal::SampleRate;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;

use crate::sanity::SILENCE_THRESHOLD_LIN;
use crate::{BandEnergyRatio, SegmentSpectral, SpectralMetrics, SpectralSegments};

/// Minimum fundamental frequency tracked by the pitch estimator (Hz).
const PITCH_MIN_HZ: f64 = 30.0;

/// Maximum fundamental frequency tracked by the pitch estimator (Hz).
const PITCH_MAX_HZ: f64 = 8000.0;

/// Minimum harmonicity required to report a periodic `fundamental_hz`.
const HARMONICITY_PITCH_THRESHOLD: f64 = 0.50;

/// McLeod Pitch Method relative key-maximum cutoff to select the true fundamental over subharmonics.
const MPM_KEY_MAX_RATIO: f64 = 0.90;

/// Computes phase-segmented spectra (`onset_0_50ms`, `body_50_250ms`, `tail_250ms_plus`) and
/// pitch/harmonicity over the active body.
pub(crate) fn compute_spectral(
    clean_channels: &[&[f32]],
    energies: &[f64],
    sample_rate: SampleRate,
) -> SpectralMetrics {
    let n = energies.len();
    if clean_channels.is_empty() || n == 0 {
        return SpectralMetrics::default();
    }

    let sr = sample_rate.as_f64();

    // Locate global peak and onset (first sample >= -40 dB of peak, i.e., 0.01 * peak_amp).
    let mut peak_energy = 0.0f64;
    for &en in energies {
        if en > peak_energy {
            peak_energy = en;
        }
    }
    let peak_amp = sqrt(peak_energy);

    let onset_idx = if peak_amp < SILENCE_THRESHOLD_LIN {
        0
    } else {
        let onset_thresh_sq = (0.01 * peak_amp) * (0.01 * peak_amp);
        energies
            .iter()
            .position(|&en| en >= onset_thresh_sq)
            .unwrap_or(0)
    };

    let ms_50 = round(0.050 * sr) as usize;
    let ms_250 = round(0.250 * sr) as usize;

    let s0 = onset_idx.min(n);
    let s1 = onset_idx.saturating_add(ms_50).min(n);
    let s2 = onset_idx.saturating_add(ms_250).min(n);

    // Choose a power-of-two FFT size giving ~11-12 Hz resolution across 44.1 / 48 / 96 kHz.
    let fft_size = ((round(0.085 * sr) as usize).next_power_of_two()).clamp(512, 8192);
    let mut planner = RealFftPlanner::<f64>::new();

    let onset_0_50ms = analyze_segment(clean_channels, s0, s1, sr, fft_size, &mut planner);
    let body_50_250ms = analyze_segment(clean_channels, s1, s2, sr, fft_size, &mut planner);
    let tail_250ms_plus = analyze_segment(clean_channels, s2, n, sr, fft_size, &mut planner);

    let (fundamental_hz, harmonicity) = if peak_amp < SILENCE_THRESHOLD_LIN {
        (None, 0.0)
    } else {
        estimate_pitch_and_harmonicity(
            clean_channels,
            energies,
            onset_idx,
            s1,
            s2,
            peak_energy,
            sr,
            &mut planner,
        )
    };

    SpectralMetrics {
        fundamental_hz,
        harmonicity,
        segments: SpectralSegments {
            onset_0_50ms,
            body_50_250ms,
            tail_250ms_plus,
        },
    }
}

/// Computes averaged Hann-windowed power spectrum and spectral descriptors for `[start..end)`.
fn analyze_segment(
    clean_channels: &[&[f32]],
    start: usize,
    end: usize,
    sr: f64,
    fft_size: usize,
    planner: &mut RealFftPlanner<f64>,
) -> SegmentSpectral {
    if end <= start {
        return SegmentSpectral::default();
    }

    let seg_len = end - start;
    let r2c = planner.plan_fft_forward(fft_size);
    let num_bins = r2c.complex_len();

    let mut input = r2c.make_input_vec();
    let mut spectrum = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let mut avg_power = vec![0.0f64; num_bins];

    let win_len = seg_len.min(fft_size);
    let window = make_hann_window(win_len);

    // Build deterministic list of frame offsets within [start..end).
    let mut frame_starts = Vec::new();
    if seg_len <= fft_size {
        frame_starts.push(start);
    } else {
        let hop = (fft_size / 2).max(1);
        let mut pos = start;
        while pos + fft_size <= end {
            frame_starts.push(pos);
            pos += hop;
        }
        let last_aligned = end - fft_size;
        if frame_starts.last().copied() != Some(last_aligned) {
            frame_starts.push(last_aligned);
        }
    }

    let mut frames_accumulated: u64 = 0;
    for &f_start in &frame_starts {
        for &ch in clean_channels {
            input.fill(0.0);
            for (i, &w) in window.iter().enumerate() {
                input[i] = (ch[f_start + i] as f64) * w;
            }
            if r2c
                .process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                .is_ok()
            {
                for (acc, c) in avg_power.iter_mut().zip(spectrum.iter()) {
                    *acc += c.re * c.re + c.im * c.im;
                }
                frames_accumulated += 1;
            }
        }
    }

    if frames_accumulated == 0 {
        return SegmentSpectral::default();
    }

    let inv_frames = 1.0 / (frames_accumulated as f64);
    for p in &mut avg_power {
        *p *= inv_frames;
    }

    // Use AC bins (k = 1..num_bins) for spectral shape metrics.
    if num_bins <= 1 {
        return SegmentSpectral::default();
    }

    let ac_power = &avg_power[1..];
    let total_power: f64 = ac_power.iter().copied().sum();
    if total_power <= 1.0e-24 || !total_power.is_finite() {
        return SegmentSpectral::default();
    }

    let df = sr / (fft_size as f64);

    let mut weighted_freq_sum = 0.0f64;
    let mut sub_e = 0.0f64;
    let mut bass_e = 0.0f64;
    let mut mid_e = 0.0f64;
    let mut high_e = 0.0f64;
    let mut air_e = 0.0f64;

    for (idx, &p) in ac_power.iter().enumerate() {
        let freq = ((idx + 1) as f64) * df;
        weighted_freq_sum += freq * p;

        if freq < 60.0 {
            sub_e += p;
        } else if freq < 250.0 {
            bass_e += p;
        } else if freq < 2000.0 {
            mid_e += p;
        } else if freq < 8000.0 {
            high_e += p;
        } else {
            air_e += p;
        }
    }

    let centroid_hz = weighted_freq_sum / total_power;

    // 85% cumulative power rolloff frequency with linear bin interpolation.
    let target_cum = 0.85 * total_power;
    let mut cum = 0.0f64;
    let mut rolloff_85_hz = ((ac_power.len()) as f64) * df;
    for (idx, &p) in ac_power.iter().enumerate() {
        let prev_cum = cum;
        cum += p;
        if cum >= target_cum {
            let f_hi = ((idx + 1) as f64) * df;
            let f_lo = (idx as f64) * df;
            if p > 1.0e-30 {
                let frac = clamp((target_cum - prev_cum) / p, 0.0, 1.0);
                rolloff_85_hz = f_lo + frac * (f_hi - f_lo);
            } else {
                rolloff_85_hz = f_hi;
            }
            break;
        }
    }

    // Scale-invariant spectral flatness (geometric mean / arithmetic mean of power spectrum).
    let bin_count = ac_power.len() as f64;
    let arith_mean = total_power / bin_count;
    let rel_floor = (1.0e-20 * arith_mean).max(1.0e-300);
    let mut log_sum = 0.0f64;
    for &p in ac_power {
        log_sum += ln(if p > rel_floor { p } else { rel_floor });
    }
    let geom_mean = exp(log_sum / bin_count);
    let flatness = clamp(geom_mean / arith_mean, 0.0, 1.0);

    let inv_total = 1.0 / total_power;
    let band_energy_ratio = BandEnergyRatio {
        sub: sub_e * inv_total,
        bass: bass_e * inv_total,
        mid: mid_e * inv_total,
        high: high_e * inv_total,
        air: air_e * inv_total,
    };

    SegmentSpectral {
        centroid_hz,
        rolloff_85_hz,
        flatness,
        band_energy_ratio,
    }
}

/// Generates a deterministic periodic Hann window (or unity window for `len < 4`).
pub(crate) fn make_hann_window(len: usize) -> Vec<f64> {
    if len < 4 {
        return vec![1.0; len];
    }
    let denom = len as f64;
    let mut win = Vec::with_capacity(len);
    for i in 0..len {
        let phase = TAU * (i as f64) / denom;
        win.push(0.5 * (1.0 - cos(phase)));
    }
    win
}

/// Estimates fundamental frequency `f0` and harmonicity (`0.0..=1.0`) over the active body using
/// FFT-accelerated Normalized Square Difference Function (McLeod / YIN-family correlation).
#[allow(clippy::too_many_arguments)]
fn estimate_pitch_and_harmonicity(
    clean_channels: &[&[f32]],
    energies: &[f64],
    onset_idx: usize,
    body_start: usize,
    body_end: usize,
    peak_energy: f64,
    sr: f64,
    planner: &mut RealFftPlanner<f64>,
) -> (Option<f64>, f64) {
    let n = energies.len();
    let max_window_frames = (round(0.100 * sr) as usize).clamp(1024, 16384);

    // Prefer the body region `[onset + 50ms ..]` when it contains active energy (>= -30 dB of
    // peak energy, i.e., `1e-3 * peak_energy`) and has sufficient samples, otherwise anchor at
    // `onset_idx` so ultra-short or fast-decaying signals are analyzed cleanly.
    let body_active = if body_end > body_start && n.saturating_sub(body_start) >= 256 {
        let body_mean_e = energies[body_start..body_end].iter().copied().sum::<f64>()
            / ((body_end - body_start) as f64);
        body_mean_e >= 1.0e-3 * peak_energy
    } else {
        false
    };

    let win_start = if body_active { body_start } else { onset_idx };
    let avail = n.saturating_sub(win_start);
    let analysis_len = avail.min(max_window_frames);
    if analysis_len < 16 {
        return (None, 0.0);
    }

    let w_len = analysis_len / 2;
    let max_freq = PITCH_MAX_HZ.min(0.25 * sr);
    if max_freq <= PITCH_MIN_HZ {
        return (None, 0.0);
    }

    let tau_min = (floor(sr / max_freq) as usize).max(2);
    let tau_max_freq = round(sr / PITCH_MIN_HZ) as usize;
    let tau_max = tau_max_freq.min(analysis_len - w_len);
    if tau_max <= tau_min + 2 {
        return (None, 0.0);
    }

    // FFT size >= analysis_len + w_len guarantees linear cross-correlation with zero circular wrap
    // for all lags tau in [0..=analysis_len - w_len].
    let fft_len = (analysis_len + w_len).next_power_of_two();
    let r2c = planner.plan_fft_forward(fft_len);
    let c2r = planner.plan_fft_inverse(fft_len);

    let mut a_buf = r2c.make_input_vec();
    let mut b_buf = r2c.make_input_vec();
    let mut a_spec = r2c.make_output_vec();
    let mut b_spec = r2c.make_output_vec();
    let mut r2c_scratch = r2c.make_scratch_vec();
    let mut c2r_scratch = c2r.make_scratch_vec();
    let mut cross_spec = c2r.make_input_vec();
    let mut corr_out = c2r.make_output_vec();

    let mut sum_corr = vec![0.0f64; tau_max + 1];
    let mut sum_energy = vec![0.0f64; tau_max + 1];
    let mut centered = vec![0.0f64; analysis_len];
    let mut sq_prefix = vec![0.0f64; analysis_len + 1];

    let inv_fft_len = 1.0 / (fft_len as f64);

    for &ch in clean_channels {
        let slice = &ch[win_start..(win_start + analysis_len)];

        // Subtract per-channel window mean so DC offsets do not masquerade as periodicity.
        let mean = slice.iter().map(|&x| x as f64).sum::<f64>() / (analysis_len as f64);
        sq_prefix[0] = 0.0;
        for i in 0..analysis_len {
            let v = (slice[i] as f64) - mean;
            centered[i] = v;
            sq_prefix[i + 1] = sq_prefix[i] + v * v;
        }

        let e0 = sq_prefix[w_len];
        if e0 <= 1.0e-24 {
            continue;
        }

        a_buf.fill(0.0);
        a_buf[..w_len].copy_from_slice(&centered[..w_len]);
        b_buf.fill(0.0);
        b_buf[..analysis_len].copy_from_slice(&centered[..analysis_len]);

        if r2c
            .process_with_scratch(&mut a_buf, &mut a_spec, &mut r2c_scratch)
            .is_err()
        {
            continue;
        }
        if r2c
            .process_with_scratch(&mut b_buf, &mut b_spec, &mut r2c_scratch)
            .is_err()
        {
            continue;
        }

        // Cross-correlation r(tau) = sum_{j=0..w_len-1} a[j] * b[j + tau]
        // computed via IFFT(conj(FFT(a)) * FFT(b)) / fft_len.
        for ((dst, &ca), &cb) in cross_spec.iter_mut().zip(a_spec.iter()).zip(b_spec.iter()) {
            *dst = Complex::new(ca.re * cb.re + ca.im * cb.im, ca.re * cb.im - ca.im * cb.re);
        }
        if let Some(dc) = cross_spec.first_mut() {
            dc.im = 0.0;
        }
        if let Some(nyq) = cross_spec.last_mut() {
            nyq.im = 0.0;
        }

        if c2r
            .process_with_scratch(&mut cross_spec, &mut corr_out, &mut c2r_scratch)
            .is_err()
        {
            continue;
        }

        for tau in 0..=tau_max {
            let e_tau = sq_prefix[tau + w_len] - sq_prefix[tau];
            sum_corr[tau] += corr_out[tau] * inv_fft_len;
            sum_energy[tau] += e0 + e_tau;
        }
    }

    // Normalized Square Difference Function: NSDF(tau) = 2 * r(tau) / (E_0 + E_tau) in [-1, 1].
    let mut nsdf = vec![0.0f64; tau_max + 1];
    for tau in 0..=tau_max {
        let denom = sum_energy[tau];
        if denom > 1.0e-24 {
            nsdf[tau] = clamp((2.0 * sum_corr[tau]) / denom, -1.0, 1.0);
        }
    }

    // Skip the initial positive lobe around tau = 0 by advancing past the first <= 0 crossing.
    let mut search_start = 1usize;
    while search_start < tau_max && nsdf[search_start] > 0.0 {
        search_start += 1;
    }
    search_start = search_start.max(tau_min);
    if search_start >= tau_max {
        return (None, 0.0);
    }

    // Collect key maxima: the highest peak within each positive lobe of NSDF.
    let mut key_maxima: Vec<(usize, f64)> = Vec::new();
    let mut in_positive_lobe = false;
    let mut best_tau = 0usize;
    let mut best_val = f64::NEG_INFINITY;

    for (tau, &val) in nsdf.iter().enumerate().take(tau_max).skip(search_start) {
        if val > 0.0 {
            if !in_positive_lobe || val > best_val {
                in_positive_lobe = true;
                best_tau = tau;
                best_val = val;
            }
        } else if in_positive_lobe {
            key_maxima.push((best_tau, best_val));
            in_positive_lobe = false;
            best_val = f64::NEG_INFINITY;
        }
    }
    if in_positive_lobe && best_tau > 0 && best_tau < tau_max {
        // Include a trailing positive lobe only if it actually turned over (local peak).
        if nsdf[best_tau] >= nsdf[best_tau - 1] && nsdf[best_tau] >= nsdf[best_tau + 1] {
            key_maxima.push((best_tau, best_val));
        }
    }

    if key_maxima.is_empty() {
        return (None, 0.0);
    }

    let mut max_nsdf = 0.0f64;
    for &(_, val) in &key_maxima {
        if val > max_nsdf {
            max_nsdf = val;
        }
    }
    let harmonicity = clamp(max_nsdf, 0.0, 1.0);

    if harmonicity < HARMONICITY_PITCH_THRESHOLD {
        return (None, harmonicity);
    }

    // McLeod selection rule: first key maximum >= 0.90 * max_nsdf gives the fundamental period.
    let threshold = MPM_KEY_MAX_RATIO * max_nsdf;
    let Some(chosen_tau) = key_maxima
        .iter()
        .find(|&&(_, val)| val >= threshold)
        .map(|&(tau, _)| tau)
    else {
        return (None, harmonicity);
    };

    // Parabolic sub-sample peak interpolation.
    let refined_tau = if chosen_tau > 0 && chosen_tau < tau_max {
        let y_prev = nsdf[chosen_tau - 1];
        let y_curr = nsdf[chosen_tau];
        let y_next = nsdf[chosen_tau + 1];
        let denom = 2.0 * (y_prev - 2.0 * y_curr + y_next);
        if fabs(denom) > 1.0e-18 {
            let delta = clamp((y_prev - y_next) / denom, -0.5, 0.5);
            (chosen_tau as f64) + delta
        } else {
            chosen_tau as f64
        }
    } else {
        chosen_tau as f64
    };

    if refined_tau <= 0.0 || !refined_tau.is_finite() {
        return (None, harmonicity);
    }

    let f0 = sr / refined_tau;
    if f0.is_finite() && (PITCH_MIN_HZ..=PITCH_MAX_HZ).contains(&f0) {
        (Some(f0), harmonicity)
    } else {
        (None, harmonicity)
    }
}
