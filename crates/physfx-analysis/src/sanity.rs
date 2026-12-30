//! Sanity checks and circular loop seam click measurement.

use physfx_core::math::{fabs, lin_to_db, sqrt};

use crate::SanityMetrics;

/// Silence threshold in linear amplitude (`1e-6`, corresponding to `-120 dBFS`).
pub const SILENCE_THRESHOLD_LIN: f64 = 1.0e-6;

/// Minimum buffer length (samples) required to measure `loop_seam_click_db`.
pub const MIN_LOOP_SEAM_FRAMES: usize = 96;

/// Window length (samples) centered on the circular wrap boundary and used for interior windows.
const SEAM_WINDOW_LEN: usize = 32;

/// Half-window length (`16` samples before and `16` samples after the wrap seam).
const SEAM_HALF_WINDOW: usize = SEAM_WINDOW_LEN / 2;

/// Measures raw buffer sanity metrics (`has_nan_or_inf`, `is_silent`, `clipped_samples`,
/// `dc_offset`, optional `loop_seam_click_db`, and forwarded `physical_arrival_delay_s`).
///
/// `raw_channels` is scanned verbatim for non-finite values and clipping; `clean_channels`
/// (with non-finite values sanitized to `0.0`) is used for `loop_seam_click_db`.
pub(crate) fn compute_sanity(
    raw_channels: &[&[f32]],
    clean_channels: &[&[f32]],
    num_frames: usize,
    measure_loop_seam: bool,
    physical_arrival_delay_s: Option<f64>,
) -> SanityMetrics {
    let mut has_nan_or_inf = false;
    let mut clipped_samples: u64 = 0;
    let mut max_finite_abs: f64 = 0.0;
    let mut finite_sum: f64 = 0.0;
    let mut finite_count: u64 = 0;

    for &ch in raw_channels {
        for &sample in ch {
            let v = sample as f64;
            if v.is_finite() {
                let mag = fabs(v);
                if mag > max_finite_abs {
                    max_finite_abs = mag;
                }
                if mag >= 1.0 {
                    clipped_samples += 1;
                }
                finite_sum += v;
                finite_count += 1;
            } else {
                has_nan_or_inf = true;
                if v.is_infinite() {
                    clipped_samples += 1;
                }
            }
        }
    }

    let is_silent = !has_nan_or_inf && max_finite_abs < SILENCE_THRESHOLD_LIN;
    let dc_offset = if finite_count > 0 {
        finite_sum / (finite_count as f64)
    } else {
        0.0
    };

    let loop_seam_click_db = if measure_loop_seam {
        measure_loop_seam_click_db(clean_channels, num_frames)
    } else {
        None
    };

    SanityMetrics {
        has_nan_or_inf,
        is_silent,
        clipped_samples,
        dc_offset,
        loop_seam_click_db,
        physical_arrival_delay_s: physical_arrival_delay_s.filter(|v| v.is_finite()),
    }
}

/// Computes `loop_seam_click_db` per Section 7 of the `physfx` specification:
///
/// $$20 \log_{10}(E_{\text{seam}} / E_{\text{interior}})$$
///
/// where $E$ is the RMS of the 2nd finite difference $x[n] - 2x[n-1] + x[n-2]$ measured over
/// a 32-sample window centered on the circular wrap boundary (`[N-16..N)` followed by `[0..16)`)
/// compared against the median RMS of interior 32-sample windows in `[16..N-16)`.
///
/// Returns `None` if `channels` is empty or `num_frames < 96`.
pub fn measure_loop_seam_click_db(channels: &[&[f32]], num_frames: usize) -> Option<f64> {
    if channels.is_empty() || num_frames < MIN_LOOP_SEAM_FRAMES {
        return None;
    }

    let num_channels = channels.len() as f64;
    let d2_energy_at = |idx: usize| -> f64 {
        let prev1 = if idx == 0 { num_frames - 1 } else { idx - 1 };
        let prev2 = if prev1 == 0 {
            num_frames - 1
        } else {
            prev1 - 1
        };
        let mut sum_sq = 0.0f64;
        for &ch in channels {
            let x0 = finite_or_zero(ch[idx]);
            let x1 = finite_or_zero(ch[prev1]);
            let x2 = finite_or_zero(ch[prev2]);
            let d2 = x0 - 2.0 * x1 + x2;
            sum_sq += d2 * d2;
        }
        sum_sq / num_channels
    };

    // Precompute per-frame 2nd-finite-difference energy across channels.
    let mut d2_sq = Vec::with_capacity(num_frames);
    for idx in 0..num_frames {
        d2_sq.push(d2_energy_at(idx));
    }

    // 32-sample window centered on the circular wrap boundary: [N-16..N) U [0..16)
    let mut seam_sum_sq = 0.0f64;
    for &e in &d2_sq[(num_frames - SEAM_HALF_WINDOW)..num_frames] {
        seam_sum_sq += e;
    }
    for &e in &d2_sq[..SEAM_HALF_WINDOW] {
        seam_sum_sq += e;
    }
    let e_seam = sqrt(seam_sum_sq / (SEAM_WINDOW_LEN as f64));

    // Sliding 32-sample interior windows strictly inside [16..N-16) to eliminate phase-grid bias.
    let interior_start = SEAM_HALF_WINDOW;
    let interior_end = num_frames - SEAM_HALF_WINDOW;
    if interior_end < interior_start + SEAM_WINDOW_LEN {
        return None;
    }
    let num_interior_windows = interior_end - interior_start - SEAM_WINDOW_LEN + 1;
    let mut interior_rms = Vec::with_capacity(num_interior_windows);

    let mut win_sum: f64 = d2_sq[interior_start..(interior_start + SEAM_WINDOW_LEN)]
        .iter()
        .copied()
        .sum();
    interior_rms.push(sqrt(win_sum / (SEAM_WINDOW_LEN as f64)));

    for w in 1..num_interior_windows {
        let w_start = interior_start + w;
        let w_end = w_start + SEAM_WINDOW_LEN;
        if w.is_multiple_of(SEAM_WINDOW_LEN) {
            win_sum = d2_sq[w_start..w_end].iter().copied().sum();
        } else {
            win_sum += d2_sq[w_end - 1] - d2_sq[w_start - 1];
            if win_sum < 0.0 {
                win_sum = 0.0;
            }
        }
        interior_rms.push(sqrt(win_sum / (SEAM_WINDOW_LEN as f64)));
    }

    let mid = interior_rms.len() / 2;
    let e_interior = if interior_rms.len() % 2 == 1 {
        let (_, median, _) = interior_rms.select_nth_unstable_by(mid, f64::total_cmp);
        *median
    } else {
        let (lower, upper_mid, _) = interior_rms.select_nth_unstable_by(mid, f64::total_cmp);
        let lower_mid = lower
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .unwrap_or(*upper_mid);
        0.5 * (lower_mid + *upper_mid)
    };

    let click_db = if e_seam <= 1.0e-15 && e_interior <= 1.0e-15 {
        0.0
    } else {
        let denom = if e_interior < 1.0e-15 {
            1.0e-15
        } else {
            e_interior
        };
        lin_to_db(e_seam / denom)
    };

    Some(click_db)
}

#[inline]
fn finite_or_zero(x: f32) -> f64 {
    let v = x as f64;
    if v.is_finite() { v } else { 0.0 }
}
