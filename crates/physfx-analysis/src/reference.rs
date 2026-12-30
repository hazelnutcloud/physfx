//! Onset-aligned reference diff metrics (MR-STFT, Log-Mel, Envelope L1, Signed Deltas).

use physfx_core::math::{clamp, fabs, floor, lin_to_db, ln, log10, pow, round, sqrt};
use physfx_core::signal::SampleRate;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;

use crate::sanity::SILENCE_THRESHOLD_LIN;
use crate::spectral::make_hann_window;
use crate::{
    AnalysisError, AnalyzeOptions, BandDeltaDb, BandEnergyRatio, ReferenceDiff, SignedDeltas,
    TelemetryReport, analyze_buffer, frame_energies, sanitize_buffer, validate_buffer,
};

/// Multi-resolution STFT FFT sizes per Section 7 of the `physfx` specification.
const MR_STFT_FFT_SIZES: [usize; 3] = [256, 1024, 4096];

/// FFT size used for the 64-band Log-Mel distance calculation.
const MEL_FFT_SIZE: usize = 1024;

/// Number of triangular Mel filterbank bands.
const NUM_MEL_BANDS: usize = 64;

/// Numerical floor epsilon for spectral convergence and log-magnitude losses.
const LOSS_EPS: f64 = 1.0e-7;

/// Numerical floor epsilon for signed band energy ratio deltas.
const BAND_RATIO_EPS: f64 = 1.0e-9;

/// dBFS floor for 10 ms RMS envelope comparison.
const ENVELOPE_FLOOR_DB: f64 = -90.0;

/// Active frame threshold (dBFS) for 10 ms RMS envelope L1 comparison.
const ENVELOPE_ACTIVE_THRESHOLD_DB: f64 = -80.0;

/// Result of aligning two buffers onto a common onset-aligned sample grid.
pub(crate) struct AlignmentInfo {
    /// Signed integer offset in samples: `target_onset_samples - ref_onset_samples`.
    /// Positive means `target` arrives later than `reference`.
    pub(crate) offset_samples: isize,
    /// Leading zero-pad applied to `target`.
    pub(crate) target_pad_left: usize,
    /// Leading zero-pad applied to `reference`.
    pub(crate) ref_pad_left: usize,
    /// Total matched length of the aligned frame grid.
    pub(crate) aligned_len: usize,
}

/// Computes onset-aligned acoustic reference diff metrics between `target` and `reference`
/// audio buffers along with signed directional deltas (`target - reference`) derived from
/// their [`TelemetryReport`]s.
pub fn compute_reference_diff(
    target: &[&[f32]],
    reference: &[&[f32]],
    sample_rate: SampleRate,
    target_report: &TelemetryReport,
    reference_report: &TelemetryReport,
) -> Result<ReferenceDiff, AnalysisError> {
    let target_len = validate_buffer(target, sample_rate)?;
    let ref_len = validate_buffer(reference, sample_rate)?;

    let sanitized_target = sanitize_buffer(target);
    let sanitized_ref = sanitize_buffer(reference);
    let clean_target = sanitized_target.as_slices();
    let clean_ref = sanitized_ref.as_slices();

    let target_energies = frame_energies(&clean_target, target_len);
    let ref_energies = frame_energies(&clean_ref, ref_len);

    let mut planner = RealFftPlanner::<f64>::new();
    let alignment =
        compute_onset_alignment(&target_energies, &ref_energies, sample_rate, &mut planner);

    let sr = sample_rate.as_f64();
    let onset_alignment_offset_ms = (alignment.offset_samples as f64) * 1000.0 / sr;

    let (mr_stft_loss, log_mel_distance) = compute_mr_stft_and_log_mel(
        &clean_target,
        &clean_ref,
        &alignment,
        sample_rate,
        &mut planner,
    );

    let envelope_l1_db =
        compute_envelope_l1_db(&target_energies, &ref_energies, &alignment, sample_rate);

    let signed_deltas = compute_signed_deltas(target_report, reference_report);

    Ok(ReferenceDiff {
        enabled: true,
        onset_alignment_offset_ms: Some(onset_alignment_offset_ms),
        mr_stft_loss: Some(mr_stft_loss),
        log_mel_distance: Some(log_mel_distance),
        envelope_l1_db: Some(envelope_l1_db),
        signed_deltas: Some(signed_deltas),
    })
}

/// Runs [`analyze_buffer`] on `target` (using `opts`) and `reference`, then computes and
/// attaches the onset-aligned [`ReferenceDiff`] (`enabled: true`) to the returned report.
pub fn analyze_with_reference(
    target: &[&[f32]],
    reference: &[&[f32]],
    sample_rate: SampleRate,
    opts: &AnalyzeOptions,
) -> Result<TelemetryReport, AnalysisError> {
    let mut target_report = analyze_buffer(target, sample_rate, opts)?;
    let reference_report = analyze_buffer(reference, sample_rate, &AnalyzeOptions::default())?;
    let diff = compute_reference_diff(
        target,
        reference,
        sample_rate,
        &target_report,
        &reference_report,
    )?;
    target_report.reference_diff = diff;
    Ok(target_report)
}

/// Computes onset alignment between two sanitized multi-channel buffers (shared with `plot.rs`).
pub(crate) fn align_clean_buffers(
    clean_target: &[&[f32]],
    clean_ref: &[&[f32]],
    sample_rate: SampleRate,
    planner: &mut RealFftPlanner<f64>,
) -> AlignmentInfo {
    let target_len = clean_target.first().map_or(0, |ch| ch.len());
    let ref_len = clean_ref.first().map_or(0, |ch| ch.len());
    let target_energies = frame_energies(clean_target, target_len);
    let ref_energies = frame_energies(clean_ref, ref_len);
    compute_onset_alignment(&target_energies, &ref_energies, sample_rate, planner)
}

/// Two-stage onset alignment:
/// 1. Locate primary onset rising edges on a 5 ms causal RMS envelope (shift-invariant).
/// 2. Refine the offset within ±20 ms via FFT cross-correlation of normalized 1 ms amplitude
///    envelope + positive onset flux around the primary onset.
fn compute_onset_alignment(
    target_energies: &[f64],
    ref_energies: &[f64],
    sample_rate: SampleRate,
    planner: &mut RealFftPlanner<f64>,
) -> AlignmentInfo {
    let target_len = target_energies.len();
    let ref_len = ref_energies.len();

    let target_peak = sqrt(max_slice(target_energies));
    let ref_peak = sqrt(max_slice(ref_energies));

    if target_len == 0
        || ref_len == 0
        || target_peak < SILENCE_THRESHOLD_LIN
        || ref_peak < SILENCE_THRESHOLD_LIN
    {
        return build_alignment_info(0, target_len, ref_len);
    }

    let sr = sample_rate.as_f64();

    // Stage 1: coarse primary onset anchor using 5 ms causal RMS envelope.
    let coarse_win = (round(0.005 * sr) as usize).max(1);
    let target_coarse = causal_rms_envelope(target_energies, coarse_win);
    let ref_coarse = causal_rms_envelope(ref_energies, coarse_win);

    let anchor_t = locate_primary_onset(&target_coarse);
    let anchor_r = locate_primary_onset(&ref_coarse);
    let coarse_shift = (anchor_t as isize) - (anchor_r as isize);

    // Stage 2: refine offset around coarse_shift using 1 ms envelope + positive onset flux.
    let fine_win = (round(0.001 * sr) as usize).max(1);
    let mut target_fine = causal_rms_envelope(target_energies, fine_win);
    let mut ref_fine = causal_rms_envelope(ref_energies, fine_win);
    normalize_in_place(&mut target_fine);
    normalize_in_place(&mut ref_fine);

    let flux_step = fine_win;
    let mut target_flux = positive_flux(&target_fine, flux_step);
    let mut ref_flux = positive_flux(&ref_fine, flux_step);
    normalize_in_place(&mut target_flux);
    normalize_in_place(&mut ref_flux);

    let max_len = target_len.max(ref_len);
    let pre = (round(0.015 * sr) as usize).min(max_len);
    let post = (round(0.065 * sr) as usize).clamp(1, max_len);
    let win_len = (pre + post).max(1);
    let max_refine = (round(0.020 * sr) as usize).min(win_len.saturating_sub(1));

    let delta = if max_refine == 0 || win_len < 4 {
        0isize
    } else {
        let env_r = extract_centered_window(&ref_fine, anchor_r, pre, win_len);
        let env_t = extract_centered_window(&target_fine, anchor_t, pre, win_len);
        let flx_r = extract_centered_window(&ref_flux, anchor_r, pre, win_len);
        let flx_t = extract_centered_window(&target_flux, anchor_t, pre, win_len);

        let corr_env = linear_cross_correlation(&env_r, &env_t, max_refine, planner);
        let corr_flx = linear_cross_correlation(&flx_r, &flx_t, max_refine, planner);

        let env_scale = sqrt(sum_sq(&env_r) * sum_sq(&env_t));
        let flx_scale = sqrt(sum_sq(&flx_r) * sum_sq(&flx_t));

        let mut best_delta = 0isize;
        let mut best_score = f64::NEG_INFINITY;
        let max_r = max_refine as isize;

        for (idx, (&ce, &cf)) in corr_env.iter().zip(corr_flx.iter()).enumerate() {
            let d = (idx as isize) - max_r;
            let s_env = if env_scale > 1.0e-24 {
                ce / env_scale
            } else {
                0.0
            };
            let s_flx = if flx_scale > 1.0e-24 {
                cf / flx_scale
            } else {
                0.0
            };
            let score = if flx_scale > 1.0e-24 {
                0.5 * s_env + 0.5 * s_flx
            } else {
                s_env
            };

            let better = if score > best_score + 1.0e-12 {
                true
            } else if fabs(score - best_score) <= 1.0e-12 {
                d.unsigned_abs() < best_delta.unsigned_abs()
            } else {
                false
            };
            if better {
                best_score = score;
                best_delta = d;
            }
        }
        best_delta
    };

    let raw_shift = coarse_shift + delta;
    let clamped_shift = raw_shift.clamp(-(ref_len as isize), target_len as isize);
    build_alignment_info(clamped_shift, target_len, ref_len)
}

fn build_alignment_info(offset_samples: isize, target_len: usize, ref_len: usize) -> AlignmentInfo {
    let (target_pad_left, ref_pad_left) = if offset_samples >= 0 {
        (0usize, offset_samples as usize)
    } else {
        (offset_samples.unsigned_abs(), 0usize)
    };
    let aligned_len = (target_pad_left + target_len).max(ref_pad_left + ref_len);
    AlignmentInfo {
        offset_samples,
        target_pad_left,
        ref_pad_left,
        aligned_len,
    }
}

/// Computes shift-invariant causal sliding RMS amplitude envelope with fixed denominator `win`.
fn causal_rms_envelope(energies: &[f64], win: usize) -> Vec<f64> {
    let n = energies.len();
    let w = win.max(1);
    let inv_w = 1.0 / (w as f64);
    let mut env = Vec::with_capacity(n);
    let mut running = 0.0f64;

    for i in 0..n {
        if i > 0 && i.is_multiple_of(w * 16) {
            let start = i.saturating_sub(w - 1);
            running = energies[start..=i].iter().copied().sum();
        } else {
            running += energies[i];
            if i >= w {
                running -= energies[i - w];
                if running < 0.0 {
                    running = 0.0;
                }
            }
        }
        env.push(sqrt(running * inv_w));
    }

    env
}

/// Locates the primary onset rising edge by finding the first envelope peak reaching `>= 99%`
/// of the global maximum, then walking backward to the `10%` onset edge of that transient.
fn locate_primary_onset(env: &[f64]) -> usize {
    let max_val = max_slice(env);
    if max_val <= 1.0e-30 {
        return 0;
    }

    let peak_thresh = 0.99 * max_val;
    let peak_idx = env.iter().position(|&v| v >= peak_thresh).unwrap_or(0);

    let onset_thresh = 0.10 * max_val;
    let mut onset_idx = peak_idx;
    while onset_idx > 0 && env[onset_idx - 1] >= onset_thresh {
        onset_idx -= 1;
    }
    onset_idx
}

/// Computes shift-invariant half-wave rectified positive envelope derivative `max(0, env[i] - env[i - step])`.
fn positive_flux(env: &[f64], step: usize) -> Vec<f64> {
    let s = step.max(1);
    let mut flux = Vec::with_capacity(env.len());
    for (i, &cur) in env.iter().enumerate() {
        let prev = if i >= s { env[i - s] } else { 0.0 };
        let diff = cur - prev;
        flux.push(if diff > 0.0 { diff } else { 0.0 });
    }
    flux
}

fn normalize_in_place(buf: &mut [f64]) {
    let max_val = max_slice(buf);
    if max_val > 1.0e-30 {
        let inv = 1.0 / max_val;
        for v in buf.iter_mut() {
            *v *= inv;
        }
    }
}

fn extract_centered_window(src: &[f64], anchor: usize, pre: usize, len: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; len];
    let n = src.len() as isize;
    let start = (anchor as isize) - (pre as isize);
    for (j, dst) in out.iter_mut().enumerate() {
        let idx = start + (j as isize);
        if idx >= 0 && idx < n {
            *dst = src[idx as usize];
        }
    }
    out
}

/// Computes linear cross-correlation `C(delta) = sum_j b[j + delta] * a[j]` for
/// `delta in [-max_lag ..= +max_lag]`, returning a vector of length `2 * max_lag + 1`
/// indexed by `(delta + max_lag) as usize`.
fn linear_cross_correlation(
    a: &[f64],
    b: &[f64],
    max_lag: usize,
    planner: &mut RealFftPlanner<f64>,
) -> Vec<f64> {
    let len = a.len().min(b.len());
    let out_len = 2 * max_lag + 1;
    if len == 0 {
        return vec![0.0; out_len];
    }

    let fft_len = (len + max_lag + 1).next_power_of_two().max(4);
    let r2c = planner.plan_fft_forward(fft_len);
    let c2r = planner.plan_fft_inverse(fft_len);

    let mut a_buf = r2c.make_input_vec();
    let mut b_buf = r2c.make_input_vec();
    a_buf[..len].copy_from_slice(&a[..len]);
    b_buf[..len].copy_from_slice(&b[..len]);

    let mut a_spec = r2c.make_output_vec();
    let mut b_spec = r2c.make_output_vec();
    let mut r2c_scratch = r2c.make_scratch_vec();

    if r2c
        .process_with_scratch(&mut a_buf, &mut a_spec, &mut r2c_scratch)
        .is_err()
        || r2c
            .process_with_scratch(&mut b_buf, &mut b_spec, &mut r2c_scratch)
            .is_err()
    {
        return vec![0.0; out_len];
    }

    let mut cross_spec = c2r.make_input_vec();
    for ((dst, &ca), &cb) in cross_spec.iter_mut().zip(a_spec.iter()).zip(b_spec.iter()) {
        // conj(A) * B -> IFFT gives r[m] = sum_j a[j] * b[(j + m) mod M]
        *dst = Complex::new(ca.re * cb.re + ca.im * cb.im, ca.re * cb.im - ca.im * cb.re);
    }
    if let Some(dc) = cross_spec.first_mut() {
        dc.im = 0.0;
    }
    if let Some(nyq) = cross_spec.last_mut() {
        nyq.im = 0.0;
    }

    let mut corr_out = c2r.make_output_vec();
    let mut c2r_scratch = c2r.make_scratch_vec();
    if c2r
        .process_with_scratch(&mut cross_spec, &mut corr_out, &mut c2r_scratch)
        .is_err()
    {
        return vec![0.0; out_len];
    }

    let inv_fft_len = 1.0 / (fft_len as f64);
    let mut result = vec![0.0f64; out_len];
    for (idx, dst) in result.iter_mut().enumerate() {
        let delta = (idx as isize) - (max_lag as isize);
        let m = if delta >= 0 {
            delta as usize
        } else {
            fft_len - delta.unsigned_abs()
        };
        *dst = corr_out[m] * inv_fft_len;
    }
    result
}

/// Computes Multi-Resolution STFT Loss across `[256, 1024, 4096]` (`hop = N / 4`) and
/// 64-band Log-Mel Distance on the 1024-pt STFT frames in one unified pass.
fn compute_mr_stft_and_log_mel(
    clean_target: &[&[f32]],
    clean_ref: &[&[f32]],
    alignment: &AlignmentInfo,
    sample_rate: SampleRate,
    planner: &mut RealFftPlanner<f64>,
) -> (f64, f64) {
    if alignment.aligned_len == 0 {
        return (0.0, 0.0);
    }

    let mel_bank = build_mel_filterbank(sample_rate.as_f64(), MEL_FFT_SIZE, NUM_MEL_BANDS);
    let mut mr_loss_sum = 0.0f64;
    let mut log_mel_distance = 0.0f64;

    for &fft_size in &MR_STFT_FFT_SIZES {
        let hop = (fft_size / 4).max(1);
        let pad = fft_size / 2;
        let num_frames = alignment.aligned_len.div_ceil(hop).max(1);
        let window = make_hann_window(fft_size);
        let hann_sum: f64 = window.iter().copied().sum();
        // Normalize single-sided FFT magnitudes so a 0 dBFS sinusoid has |S| = 1.0
        // consistently across all resolutions (making LOSS_EPS = 1e-7 a consistent -140 dBFS floor).
        let mag_scale = if hann_sum > 1.0e-12 {
            2.0 / hann_sum
        } else {
            1.0
        };

        let r2c = planner.plan_fft_forward(fft_size);
        let num_bins = r2c.complex_len();
        let mut input = r2c.make_input_vec();
        let mut spectrum = r2c.make_output_vec();
        let mut scratch = r2c.make_scratch_vec();

        let mut mag_t = vec![0.0f64; num_bins];
        let mut mag_r = vec![0.0f64; num_bins];

        let mut diff_sq_sum = 0.0f64;
        let mut ref_sq_sum = 0.0f64;
        let mut log_l1_sum = 0.0f64;
        let mut total_bins_counted: u64 = 0;

        let compute_mel = fft_size == MEL_FFT_SIZE;
        let mut mel_l1_sum = 0.0f64;
        let mut mel_count: u64 = 0;

        for frame_idx in 0..num_frames {
            let frame_start = (frame_idx * hop) as isize - (pad as isize);

            compute_rms_channel_stft_mag(
                clean_target,
                alignment.target_pad_left,
                frame_start,
                &window,
                r2c.as_ref(),
                &mut input,
                &mut spectrum,
                &mut scratch,
                &mut mag_t,
            );
            compute_rms_channel_stft_mag(
                clean_ref,
                alignment.ref_pad_left,
                frame_start,
                &window,
                r2c.as_ref(),
                &mut input,
                &mut spectrum,
                &mut scratch,
                &mut mag_r,
            );

            for (mt, mr) in mag_t.iter_mut().zip(mag_r.iter_mut()) {
                *mt *= mag_scale;
                *mr *= mag_scale;
                let d = *mt - *mr;
                diff_sq_sum += d * d;
                ref_sq_sum += *mr * *mr;
                log_l1_sum += fabs(ln(*mt + LOSS_EPS) - ln(*mr + LOSS_EPS));
            }
            total_bins_counted += num_bins as u64;

            if compute_mel {
                for band in &mel_bank {
                    let mut mt_mel = 0.0f64;
                    let mut mr_mel = 0.0f64;
                    for &(bin, w) in band {
                        mt_mel += w * mag_t[bin];
                        mr_mel += w * mag_r[bin];
                    }
                    mel_l1_sum += fabs(ln(mt_mel + LOSS_EPS) - ln(mr_mel + LOSS_EPS));
                }
                mel_count += mel_bank.len() as u64;
            }
        }

        let sc = sqrt(diff_sq_sum) / (sqrt(ref_sq_sum) + LOSS_EPS);
        let log_l1 = if total_bins_counted > 0 {
            log_l1_sum / (total_bins_counted as f64)
        } else {
            0.0
        };
        mr_loss_sum += sc + log_l1;

        if compute_mel && mel_count > 0 {
            log_mel_distance = mel_l1_sum / (mel_count as f64);
        }
    }

    let mr_stft_loss = mr_loss_sum / (MR_STFT_FFT_SIZES.len() as f64);
    (mr_stft_loss, log_mel_distance)
}

/// Computes channel-RMS STFT magnitude `sqrt((1/C) * sum_c |FFT(w * x_c)|^2)` for one
/// aligned frame starting at `frame_start` on the common aligned grid.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_rms_channel_stft_mag(
    clean_channels: &[&[f32]],
    pad_left: usize,
    frame_start: isize,
    window: &[f64],
    r2c: &dyn realfft::RealToComplex<f64>,
    input: &mut [f64],
    spectrum: &mut [Complex<f64>],
    scratch: &mut [Complex<f64>],
    out_mag: &mut [f64],
) {
    out_mag.fill(0.0);
    if clean_channels.is_empty() {
        return;
    }

    let pad_left_i = pad_left as isize;
    let inv_c = 1.0 / (clean_channels.len() as f64);

    for &ch in clean_channels {
        let ch_len_i = ch.len() as isize;
        for (i, (&w, dst)) in window.iter().zip(input.iter_mut()).enumerate() {
            let aligned_idx = frame_start + (i as isize);
            let src_idx = aligned_idx - pad_left_i;
            let sample = if src_idx >= 0 && src_idx < ch_len_i {
                ch[src_idx as usize] as f64
            } else {
                0.0
            };
            *dst = sample * w;
        }
        if r2c.process_with_scratch(input, spectrum, scratch).is_ok() {
            for (acc, c) in out_mag.iter_mut().zip(spectrum.iter()) {
                *acc += c.re * c.re + c.im * c.im;
            }
        }
    }

    for v in out_mag.iter_mut() {
        *v = sqrt(*v * inv_c);
    }
}

/// Builds a sparse 64-band triangular Mel filterbank spanning `[20 Hz .. Nyquist]`.
/// Each band's weights are normalized to sum to `1.0`.
fn build_mel_filterbank(sr: f64, fft_size: usize, num_mels: usize) -> Vec<Vec<(usize, f64)>> {
    let num_bins = fft_size / 2 + 1;
    let nyquist = 0.5 * sr;
    let f_min = 20.0_f64.min(0.5 * nyquist);
    let f_max = nyquist.max(f_min + 1.0e-6);

    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);

    let num_edges = num_mels + 2;
    let mut edge_hz = Vec::with_capacity(num_edges);
    for i in 0..num_edges {
        let frac = (i as f64) / ((num_edges - 1) as f64);
        edge_hz.push(mel_to_hz(mel_min + frac * (mel_max - mel_min)));
    }

    let df = sr / (fft_size as f64);
    let mut bands = Vec::with_capacity(num_mels);

    for m in 0..num_mels {
        let f_left = edge_hz[m];
        let f_center = edge_hz[m + 1];
        let f_right = edge_hz[m + 2];

        let mut weights: Vec<(usize, f64)> = Vec::new();
        let mut weight_sum = 0.0f64;

        let bin_start = (floor(f_left / df) as usize).min(num_bins - 1);
        let bin_end = ((floor(f_right / df) as usize) + 1).min(num_bins - 1);

        for bin in bin_start..=bin_end {
            let f = (bin as f64) * df;
            let w = if f > f_left && f < f_center && f_center > f_left {
                (f - f_left) / (f_center - f_left)
            } else if f >= f_center && f < f_right && f_right > f_center {
                (f_right - f) / (f_right - f_center)
            } else {
                0.0
            };
            if w > 0.0 {
                weights.push((bin, w));
                weight_sum += w;
            }
        }

        if weight_sum <= 1.0e-30 {
            let nearest = (round(f_center / df) as usize).min(num_bins - 1);
            weights.push((nearest, 1.0));
        } else {
            let inv_sum = 1.0 / weight_sum;
            for (_, w) in &mut weights {
                *w *= inv_sum;
            }
        }

        bands.push(weights);
    }

    bands
}

#[inline]
fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * log10(1.0 + hz / 700.0)
}

#[inline]
fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (pow(10.0, mel / 2595.0) - 1.0)
}

/// Computes the 10 ms RMS envelope L1 difference (in dB, floored at -90 dBFS) over active
/// aligned frames where either target or reference exceeds -80 dBFS.
fn compute_envelope_l1_db(
    target_energies: &[f64],
    ref_energies: &[f64],
    alignment: &AlignmentInfo,
    sample_rate: SampleRate,
) -> f64 {
    if alignment.aligned_len == 0 {
        return 0.0;
    }

    let win = (round(0.010 * sample_rate.as_f64()) as usize).max(1);
    let mut sum_abs_diff = 0.0f64;
    let mut active_frames: u64 = 0;

    let mut pos = 0usize;
    while pos < alignment.aligned_len {
        let end = (pos + win).min(alignment.aligned_len);
        let frame_len = (end - pos) as f64;

        let mean_e_t =
            aligned_energy_sum(target_energies, alignment.target_pad_left, pos, end) / frame_len;
        let mean_e_r =
            aligned_energy_sum(ref_energies, alignment.ref_pad_left, pos, end) / frame_len;

        let db_t = clamp(lin_to_db(sqrt(mean_e_t)), ENVELOPE_FLOOR_DB, 1000.0);
        let db_r = clamp(lin_to_db(sqrt(mean_e_r)), ENVELOPE_FLOOR_DB, 1000.0);

        if db_t > ENVELOPE_ACTIVE_THRESHOLD_DB || db_r > ENVELOPE_ACTIVE_THRESHOLD_DB {
            sum_abs_diff += fabs(db_t - db_r);
            active_frames += 1;
        }

        pos = end;
    }

    if active_frames == 0 {
        0.0
    } else {
        sum_abs_diff / (active_frames as f64)
    }
}

fn aligned_energy_sum(energies: &[f64], pad_left: usize, start: usize, end: usize) -> f64 {
    let valid_start = pad_left;
    let valid_end = pad_left.saturating_add(energies.len());
    let lo = start.max(valid_start);
    let hi = end.min(valid_end);
    if hi <= lo {
        return 0.0;
    }
    energies[(lo - pad_left)..(hi - pad_left)]
        .iter()
        .copied()
        .sum()
}

/// Computes signed directional deltas (`target - reference`) from precomputed telemetry reports.
fn compute_signed_deltas(
    target_report: &TelemetryReport,
    reference_report: &TelemetryReport,
) -> SignedDeltas {
    let momentary_lufs_delta = match (
        target_report.loudness.momentary_max_lufs,
        reference_report.loudness.momentary_max_lufs,
    ) {
        (Some(t), Some(r)) if t.is_finite() && r.is_finite() => t - r,
        _ => finite_diff(
            target_report.loudness.peak_rms_50ms_dbfs,
            reference_report.loudness.peak_rms_50ms_dbfs,
        ),
    };

    let attack_ms_delta = finite_diff(
        target_report.temporal.attack_10_to_90_ms,
        reference_report.temporal.attack_10_to_90_ms,
    );

    let decay_t60_ms_delta = match (
        target_report.temporal.effective_decay_t60_ms,
        reference_report.temporal.effective_decay_t60_ms,
    ) {
        (Some(t), Some(r)) if t.is_finite() && r.is_finite() => t - r,
        _ => 0.0,
    };

    let onset_band_delta_db = compute_band_delta_db(
        &target_report
            .spectral
            .segments
            .onset_0_50ms
            .band_energy_ratio,
        &reference_report
            .spectral
            .segments
            .onset_0_50ms
            .band_energy_ratio,
    );

    let body_band_delta_db = compute_band_delta_db(
        &target_report
            .spectral
            .segments
            .body_50_250ms
            .band_energy_ratio,
        &reference_report
            .spectral
            .segments
            .body_50_250ms
            .band_energy_ratio,
    );

    SignedDeltas {
        momentary_lufs_delta,
        attack_ms_delta,
        decay_t60_ms_delta,
        onset_band_delta_db,
        body_band_delta_db,
    }
}

fn compute_band_delta_db(target: &BandEnergyRatio, reference: &BandEnergyRatio) -> BandDeltaDb {
    BandDeltaDb {
        sub: ratio_delta_db(target.sub, reference.sub),
        bass: ratio_delta_db(target.bass, reference.bass),
        mid: ratio_delta_db(target.mid, reference.mid),
        high: ratio_delta_db(target.high, reference.high),
        air: ratio_delta_db(target.air, reference.air),
    }
}

#[inline]
fn ratio_delta_db(target_ratio: f64, ref_ratio: f64) -> f64 {
    let t = if target_ratio.is_finite() && target_ratio > 0.0 {
        target_ratio
    } else {
        0.0
    };
    let r = if ref_ratio.is_finite() && ref_ratio > 0.0 {
        ref_ratio
    } else {
        0.0
    };
    10.0 * log10((t + BAND_RATIO_EPS) / (r + BAND_RATIO_EPS))
}

#[inline]
fn finite_diff(a: f64, b: f64) -> f64 {
    if a.is_finite() && b.is_finite() {
        a - b
    } else {
        0.0
    }
}

fn max_slice(values: &[f64]) -> f64 {
    let mut best = 0.0f64;
    for &v in values {
        if v > best {
            best = v;
        }
    }
    best
}

fn sum_sq(values: &[f64]) -> f64 {
    values.iter().map(|&v| v * v).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_cross_correlation_detects_positive_zero_and_negative_lags() {
        let mut planner = RealFftPlanner::<f64>::new();
        let mut a = vec![0.0f64; 32];
        let mut b_pos = vec![0.0f64; 32];
        let mut b_neg = vec![0.0f64; 32];
        a[10] = 1.0;
        b_pos[15] = 1.0; // b_pos[j + 5] == a[j] -> delta = +5
        b_neg[6] = 1.0; // b_neg[j - 4] == a[j] -> delta = -4

        let max_lag = 10usize;
        let c_zero = linear_cross_correlation(&a, &a, max_lag, &mut planner);
        let c_pos = linear_cross_correlation(&a, &b_pos, max_lag, &mut planner);
        let c_neg = linear_cross_correlation(&a, &b_neg, max_lag, &mut planner);

        let argmax = |v: &[f64]| -> isize {
            let mut best_i = 0usize;
            let mut best_v = f64::NEG_INFINITY;
            for (i, &x) in v.iter().enumerate() {
                if x > best_v {
                    best_v = x;
                    best_i = i;
                }
            }
            (best_i as isize) - (max_lag as isize)
        };

        assert_eq!(argmax(&c_zero), 0);
        assert_eq!(argmax(&c_pos), 5);
        assert_eq!(argmax(&c_neg), -4);
    }

    #[test]
    fn mel_filterbank_covers_all_64_bands_normalized() {
        let bank = build_mel_filterbank(48000.0, 1024, 64);
        assert_eq!(bank.len(), 64);
        for band in &bank {
            assert!(!band.is_empty());
            let sum: f64 = band.iter().map(|&(_, w)| w).sum();
            assert!(fabs(sum - 1.0) < 1.0e-9);
        }
    }
}
