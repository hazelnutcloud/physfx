//! Deterministic PNG spectrogram, waveform, and 3-panel aligned diff spectrogram plotter.

use std::path::Path;

use physfx_core::math::{ceil, clamp, exp, fabs, floor, lerp, lin_to_db, ln, round, sqrt};
use physfx_core::signal::SampleRate;
use realfft::RealFftPlanner;

use crate::reference::{align_clean_buffers, compute_rms_channel_stft_mag};
use crate::spectral::make_hann_window;
use crate::{AnalysisError, sanitize_buffer, validate_buffer};

/// STFT FFT size for spectrogram rendering (1024-pt Hann via `realfft`).
const PLOT_FFT_SIZE: usize = 1024;

/// Default STFT hop size for spectrogram rendering.
const PLOT_DEFAULT_HOP: usize = 256;

/// Upper bound on image width/height to prevent accidental OOM allocations.
const MAX_PLOT_DIMENSION: u32 = 16384;

/// Canonical audio frequency grid markers (Hz) rendered subtly on log-frequency spectrograms.
const FREQ_GRID_HZ: [f64; 5] = [100.0, 500.0, 1000.0, 4000.0, 10000.0];

/// Rendering options for spectrogram and waveform PNG exports.
#[derive(Clone, Debug, PartialEq)]
pub struct PlotOptions {
    pub width: u32,
    pub height: u32,
    pub min_db: f64,
    pub max_db: f64,
}

impl Default for PlotOptions {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 512,
            min_db: -90.0,
            max_db: 0.0,
        }
    }
}

/// Renders a deterministic RGB8 PNG containing a top waveform strip (22% height) and a bottom
/// log-frequency spectrogram (78% height, 20 Hz..Nyquist, 1024-pt Hann STFT, Inferno colormap).
pub fn render_spectrogram_png(
    channels: &[&[f32]],
    sample_rate: SampleRate,
    opts: &PlotOptions,
) -> Result<Vec<u8>, AnalysisError> {
    let num_frames = validate_buffer(channels, sample_rate)?;
    validate_plot_options(opts)?;

    let sanitized = sanitize_buffer(channels);
    let clean = sanitized.as_slices();

    let width = opts.width as usize;
    let height = opts.height as usize;
    let mut canvas = RgbCanvas::new(width, height, [10, 10, 16]);

    // Layout: top 22% waveform, divider bar, bottom 78% log-frequency spectrogram.
    let div_h = if height >= 16 {
        2
    } else if height >= 4 {
        1
    } else {
        0
    };
    let usable_h = height.saturating_sub(div_h);
    let wave_h = if usable_h <= 1 {
        0
    } else {
        let raw = round((height as f64) * 0.22) as usize;
        raw.clamp(1, usable_h.saturating_sub(1))
    };
    let spec_y0 = wave_h + div_h;
    let spec_h = height.saturating_sub(spec_y0);

    if wave_h > 0 {
        draw_waveform_strip(&mut canvas, &clean, num_frames, 0, wave_h);
    }
    if div_h > 0 {
        canvas.fill_rect(0, wave_h, width, div_h, [74, 80, 96]);
    }
    if spec_h > 0 {
        let mut planner = RealFftPlanner::<f64>::new();
        let spec = compute_stft_grid(
            &clean,
            0,
            num_frames,
            select_hop(num_frames, width),
            &mut planner,
        );
        draw_spectrogram_panel(
            &mut canvas,
            &spec,
            sample_rate.as_f64(),
            opts.min_db,
            opts.max_db,
            spec_y0,
            spec_h,
        );
    }

    encode_rgb8_png(&canvas)
}

/// Renders and writes a single-buffer waveform + spectrogram PNG to `path`.
pub fn write_spectrogram_png(
    path: &Path,
    channels: &[&[f32]],
    sample_rate: SampleRate,
    opts: &PlotOptions,
) -> Result<(), AnalysisError> {
    let bytes = render_spectrogram_png(channels, sample_rate, opts)?;
    std::fs::write(path, &bytes)?;
    Ok(())
}

/// Renders a deterministic RGB8 PNG containing an onset-aligned 3-panel vertical stack:
/// 1. Top panel: Target log-frequency spectrogram (Inferno colormap).
/// 2. Middle panel: Reference log-frequency spectrogram (Inferno colormap).
/// 3. Bottom panel: Signed difference (`target - reference`) diverging blue/black/orange heatmap.
pub fn render_diff_spectrogram_png(
    target: &[&[f32]],
    reference: &[&[f32]],
    sample_rate: SampleRate,
    opts: &PlotOptions,
) -> Result<Vec<u8>, AnalysisError> {
    let _target_len = validate_buffer(target, sample_rate)?;
    let _ref_len = validate_buffer(reference, sample_rate)?;
    validate_plot_options(opts)?;

    let sanitized_target = sanitize_buffer(target);
    let sanitized_ref = sanitize_buffer(reference);
    let clean_target = sanitized_target.as_slices();
    let clean_ref = sanitized_ref.as_slices();

    let width = opts.width as usize;
    let height = opts.height as usize;
    let mut canvas = RgbCanvas::new(width, height, [8, 8, 12]);

    let mut planner = RealFftPlanner::<f64>::new();
    let alignment = align_clean_buffers(&clean_target, &clean_ref, sample_rate, &mut planner);

    let hop = select_hop(alignment.aligned_len, width);
    let target_spec = compute_stft_grid(
        &clean_target,
        alignment.target_pad_left,
        alignment.aligned_len,
        hop,
        &mut planner,
    );
    let ref_spec = compute_stft_grid(
        &clean_ref,
        alignment.ref_pad_left,
        alignment.aligned_len,
        hop,
        &mut planner,
    );

    let div_h = if height >= 24 {
        2
    } else if height >= 6 {
        1
    } else {
        0
    };
    let usable_h = height.saturating_sub(2 * div_h);
    let p0_h = usable_h / 3;
    let p1_h = usable_h / 3;
    let p2_h = usable_h.saturating_sub(p0_h + p1_h);

    let y0 = 0;
    let d0_y = y0 + p0_h;
    let y1 = d0_y + div_h;
    let d1_y = y1 + p1_h;
    let y2 = d1_y + div_h;

    let sr = sample_rate.as_f64();
    if p0_h > 0 {
        draw_spectrogram_panel(
            &mut canvas,
            &target_spec,
            sr,
            opts.min_db,
            opts.max_db,
            y0,
            p0_h,
        );
    }
    if div_h > 0 && d0_y < height {
        canvas.fill_rect(0, d0_y, width, div_h.min(height - d0_y), [96, 104, 120]);
    }
    if p1_h > 0 {
        draw_spectrogram_panel(
            &mut canvas,
            &ref_spec,
            sr,
            opts.min_db,
            opts.max_db,
            y1,
            p1_h,
        );
    }
    if div_h > 0 && d1_y < height {
        canvas.fill_rect(0, d1_y, width, div_h.min(height - d1_y), [96, 104, 120]);
    }
    if p2_h > 0 {
        draw_diff_panel(
            &mut canvas,
            &target_spec,
            &ref_spec,
            sr,
            opts.min_db,
            opts.max_db,
            y2,
            p2_h,
        );
    }

    encode_rgb8_png(&canvas)
}

/// Renders and writes a 3-panel aligned diff spectrogram PNG to `path`.
pub fn write_diff_spectrogram_png(
    path: &Path,
    target: &[&[f32]],
    reference: &[&[f32]],
    sample_rate: SampleRate,
    opts: &PlotOptions,
) -> Result<(), AnalysisError> {
    let bytes = render_diff_spectrogram_png(target, reference, sample_rate, opts)?;
    std::fs::write(path, &bytes)?;
    Ok(())
}

fn validate_plot_options(opts: &PlotOptions) -> Result<(), AnalysisError> {
    if opts.width == 0 || opts.height == 0 {
        return Err(AnalysisError::Plot(format!(
            "invalid plot dimensions: {}x{}",
            opts.width, opts.height
        )));
    }
    if opts.width > MAX_PLOT_DIMENSION || opts.height > MAX_PLOT_DIMENSION {
        return Err(AnalysisError::Plot(format!(
            "plot dimensions {}x{} exceed maximum {}",
            opts.width, opts.height, MAX_PLOT_DIMENSION
        )));
    }
    if !opts.min_db.is_finite() || !opts.max_db.is_finite() || opts.max_db <= opts.min_db {
        return Err(AnalysisError::Plot(format!(
            "invalid dB range: min_db={}, max_db={}",
            opts.min_db, opts.max_db
        )));
    }
    Ok(())
}

/// Selects a bounded, deterministic STFT hop size so both ultra-short (<256 samples) and
/// long buffers render cleanly in bounded time.
fn select_hop(num_frames: usize, width: usize) -> usize {
    let max_stft_frames = width.saturating_mul(2).max(64);
    if num_frames / PLOT_DEFAULT_HOP > max_stft_frames {
        (num_frames / max_stft_frames).max(PLOT_DEFAULT_HOP)
    } else if num_frames < PLOT_DEFAULT_HOP * 16 {
        (num_frames / 64).clamp(1, PLOT_DEFAULT_HOP)
    } else {
        PLOT_DEFAULT_HOP
    }
}

/// Compact row-major `[frame][bin]` STFT magnitude grid normalized to `0 dBFS` for full-scale sines.
struct StftGrid {
    num_frames: usize,
    num_bins: usize,
    mags: Vec<f64>,
}

impl StftGrid {
    #[inline]
    fn get(&self, frame: usize, bin: usize) -> f64 {
        self.mags[frame * self.num_bins + bin]
    }
}

fn compute_stft_grid(
    clean_channels: &[&[f32]],
    pad_left: usize,
    aligned_len: usize,
    hop: usize,
    planner: &mut RealFftPlanner<f64>,
) -> StftGrid {
    let window = make_hann_window(PLOT_FFT_SIZE);
    let hann_sum: f64 = window.iter().copied().sum();
    // Single-sided AC bin normalization: a unit-amplitude sine wave yields magnitude 1.0 (0 dBFS).
    let inv_norm = if hann_sum > 1.0e-12 {
        2.0 / hann_sum
    } else {
        1.0
    };

    let r2c = planner.plan_fft_forward(PLOT_FFT_SIZE);
    let num_bins = r2c.complex_len();
    let num_frames = aligned_len.div_ceil(hop.max(1)).max(1);
    let pad = PLOT_FFT_SIZE / 2;

    let mut input = r2c.make_input_vec();
    let mut spectrum = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let mut frame_mag = vec![0.0f64; num_bins];
    let mut mags = vec![0.0f64; num_frames * num_bins];

    for frame_idx in 0..num_frames {
        let frame_start = (frame_idx * hop) as isize - (pad as isize);
        compute_rms_channel_stft_mag(
            clean_channels,
            pad_left,
            frame_start,
            &window,
            r2c.as_ref(),
            &mut input,
            &mut spectrum,
            &mut scratch,
            &mut frame_mag,
        );
        let row_offset = frame_idx * num_bins;
        for (bin, &m) in frame_mag.iter().enumerate() {
            // DC and Nyquist bins are unmirrored (half the scaling of interior AC bins).
            let scale = if bin == 0 || bin + 1 == num_bins {
                0.5 * inv_norm
            } else {
                inv_norm
            };
            mags[row_offset + bin] = m * scale;
        }
    }

    StftGrid {
        num_frames,
        num_bins,
        mags,
    }
}

/// Draws the top waveform panel with crisp peak envelope, RMS body overlay, subtle ±0.5 guides,
/// zero-axis line, and 1 px panel border.
fn draw_waveform_strip(
    canvas: &mut RgbCanvas,
    clean_channels: &[&[f32]],
    num_frames: usize,
    y0: usize,
    panel_h: usize,
) {
    let width = canvas.width;
    canvas.fill_rect(0, y0, width, panel_h, [12, 14, 22]);

    // Determine display scale: keep [-1.0, 1.0] for normal dBFS audio, or auto-scale up if > 1.0.
    let mut global_peak = 1.0f64;
    for &ch in clean_channels {
        for &s in ch {
            let a = fabs(s as f64);
            if a > global_peak {
                global_peak = a;
            }
        }
    }
    let inv_scale = 1.0 / global_peak;

    let mid_y = y0 + panel_h / 2;
    let usable_half = if panel_h > 4 {
        0.5 * ((panel_h - 4) as f64)
    } else {
        0.5 * (panel_h as f64)
    };

    // Subtle ±0.5 amplitude grid lines and vertical time divisions.
    if panel_h >= 16 {
        let q_offset = round(0.5 * usable_half) as usize;
        if mid_y >= y0 + q_offset {
            canvas.draw_hline(0, width, mid_y - q_offset, [26, 30, 42]);
        }
        if mid_y + q_offset < y0 + panel_h {
            canvas.draw_hline(0, width, mid_y + q_offset, [26, 30, 42]);
        }
    }
    draw_vertical_time_grid(canvas, y0, panel_h, 0.14);

    // Zero-axis baseline.
    canvas.draw_hline(0, width, mid_y.min(y0 + panel_h - 1), [76, 84, 102]);

    let inv_c = 1.0 / (clean_channels.len().max(1) as f64);
    let y_min_bound = y0;
    let y_max_bound = y0 + panel_h - 1;

    let val_to_y = |v: f64| -> usize {
        let clamped = clamp(v * inv_scale, -1.0, 1.0);
        let yf = (mid_y as f64) - clamped * usable_half;
        (round(yf) as isize).clamp(y_min_bound as isize, y_max_bound as isize) as usize
    };

    for x in 0..width {
        let s0 = ((x as u64) * (num_frames as u64) / (width as u64)) as usize;
        let s1 = ((((x + 1) as u64) * (num_frames as u64) / (width as u64)) as usize)
            .max(s0 + 1)
            .min(num_frames);

        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        let mut energy_sum = 0.0f64;

        for idx in s0..s1 {
            let mut mono = 0.0f64;
            let mut ch_energy = 0.0f64;
            for &ch in clean_channels {
                let s = ch[idx] as f64;
                mono += s;
                ch_energy += s * s;
            }
            mono *= inv_c;
            energy_sum += ch_energy * inv_c;
            if mono < min_v {
                min_v = mono;
            }
            if mono > max_v {
                max_v = mono;
            }
        }

        let rms = sqrt(energy_sum / ((s1 - s0) as f64));
        // Ensure anti-phase stereo signals (where mono sum cancels) still show full envelope.
        if max_v < rms {
            max_v = rms;
        }
        if min_v > -rms {
            min_v = -rms;
        }

        let py_top = val_to_y(max_v);
        let py_bot = val_to_y(min_v);
        for y in py_top..=py_bot {
            canvas.set_pixel(x, y, [72, 168, 238]);
        }

        let ry_top = val_to_y(rms);
        let ry_bot = val_to_y(-rms);
        for y in ry_top..=ry_bot {
            canvas.set_pixel(x, y, [168, 226, 255]);
        }
    }

    canvas.draw_border(0, y0, width, panel_h, [54, 60, 76]);
}

/// Renders a single log-frequency spectrogram panel (20 Hz..Nyquist) with Inferno colormap.
fn draw_spectrogram_panel(
    canvas: &mut RgbCanvas,
    spec: &StftGrid,
    sr: f64,
    min_db: f64,
    max_db: f64,
    y0: usize,
    panel_h: usize,
) {
    let width = canvas.width;
    let nyquist = 0.5 * sr;
    let f_min = 20.0_f64.min(0.5 * nyquist).max(1.0e-3);
    let f_max = nyquist.max(f_min * 1.01);
    let ln_min = ln(f_min);
    let ln_max = ln(f_max);
    let db_span = max_db - min_db;

    let row_bins = precompute_log_freq_rows(panel_h, sr, f_min, f_max, spec.num_bins);

    for (ry, &(b_lo, b_hi)) in row_bins.iter().enumerate() {
        let y = y0 + ry;
        for x in 0..width {
            let mag = sample_stft_cell(spec, x, width, b_lo, b_hi);
            let db = lin_to_db(mag);
            let t = clamp((db - min_db) / db_span, 0.0, 1.0);
            canvas.set_pixel(x, y, inferno_colormap(t));
        }
    }

    draw_frequency_grid(canvas, y0, panel_h, ln_min, ln_max);
    draw_vertical_time_grid(canvas, y0, panel_h, 0.14);
    canvas.draw_border(0, y0, width, panel_h, [54, 60, 76]);
}

/// Renders the signed difference spectrogram (`target - reference`) with a diverging
/// blue (target < ref) / black (equal) / orange (target > ref) heatmap.
#[allow(clippy::too_many_arguments)]
fn draw_diff_panel(
    canvas: &mut RgbCanvas,
    target_spec: &StftGrid,
    ref_spec: &StftGrid,
    sr: f64,
    min_db: f64,
    max_db: f64,
    y0: usize,
    panel_h: usize,
) {
    let width = canvas.width;
    let nyquist = 0.5 * sr;
    let f_min = 20.0_f64.min(0.5 * nyquist).max(1.0e-3);
    let f_max = nyquist.max(f_min * 1.01);
    let ln_min = ln(f_min);
    let ln_max = ln(f_max);

    let diff_range = clamp((max_db - min_db) / 3.0, 12.0, 36.0);
    let row_bins = precompute_log_freq_rows(panel_h, sr, f_min, f_max, target_spec.num_bins);

    for (ry, &(b_lo, b_hi)) in row_bins.iter().enumerate() {
        let y = y0 + ry;
        for x in 0..width {
            let mag_t = sample_stft_cell(target_spec, x, width, b_lo, b_hi);
            let mag_r = sample_stft_cell(ref_spec, x, width, b_lo, b_hi);

            let db_t = clamp(lin_to_db(mag_t), min_db, max_db);
            let db_r = clamp(lin_to_db(mag_r), min_db, max_db);
            let delta_db = db_t - db_r;

            let v = clamp(delta_db / diff_range, -1.0, 1.0);
            canvas.set_pixel(x, y, diverging_diff_colormap(v));
        }
    }

    draw_frequency_grid(canvas, y0, panel_h, ln_min, ln_max);
    draw_vertical_time_grid(canvas, y0, panel_h, 0.14);
    canvas.draw_border(0, y0, width, panel_h, [54, 60, 76]);
}

/// Maps each vertical pixel row `ry in 0..panel_h` (top = `f_max`, bottom = `f_min`)
/// to its continuous FFT bin interval `(b_lo, b_hi)` on a log-frequency axis.
fn precompute_log_freq_rows(
    panel_h: usize,
    sr: f64,
    f_min: f64,
    f_max: f64,
    num_bins: usize,
) -> Vec<(f64, f64)> {
    let ln_min = ln(f_min);
    let ln_max = ln(f_max);
    let ln_span = ln_max - ln_min;
    let max_bin = (num_bins.saturating_sub(1)) as f64;
    let freq_to_bin = (PLOT_FFT_SIZE as f64) / sr;

    let mut rows = Vec::with_capacity(panel_h);
    let h_f = panel_h.max(1) as f64;
    for ry in 0..panel_h {
        let frac_hi = 1.0 - (ry as f64) / h_f;
        let frac_lo = 1.0 - ((ry + 1) as f64) / h_f;
        let f_lo = exp(ln_min + frac_lo * ln_span);
        let f_hi = exp(ln_min + frac_hi * ln_span);
        let b_lo = clamp(f_lo * freq_to_bin, 0.0, max_bin);
        let b_hi = clamp(f_hi * freq_to_bin, 0.0, max_bin);
        rows.push((b_lo, b_hi));
    }
    rows
}

/// Samples the STFT magnitude grid at pixel column `x` and vertical bin interval `(b_lo, b_hi)`.
/// Uses linear interpolation when stretching and peak-preserving pooling when compressing.
fn sample_stft_cell(spec: &StftGrid, x: usize, width: usize, b_lo: f64, b_hi: f64) -> f64 {
    if spec.num_frames == 0 || spec.num_bins == 0 {
        return 0.0;
    }

    if spec.num_frames <= width {
        let t_pos = if width > 1 && spec.num_frames > 1 {
            (x as f64) * ((spec.num_frames - 1) as f64) / ((width - 1) as f64)
        } else {
            0.0
        };
        let f0 = (floor(t_pos) as usize).min(spec.num_frames - 1);
        let f1 = (f0 + 1).min(spec.num_frames - 1);
        let alpha = t_pos - (f0 as f64);
        let v0 = sample_freq_interval(spec, f0, b_lo, b_hi);
        let v1 = sample_freq_interval(spec, f1, b_lo, b_hi);
        lerp(v0, v1, alpha)
    } else {
        let f_start = ((x as u64) * (spec.num_frames as u64) / (width as u64)) as usize;
        let f_end = ((((x + 1) as u64) * (spec.num_frames as u64) / (width as u64)) as usize)
            .max(f_start + 1)
            .min(spec.num_frames);
        let mut peak = 0.0f64;
        for f in f_start..f_end {
            let v = sample_freq_interval(spec, f, b_lo, b_hi);
            if v > peak {
                peak = v;
            }
        }
        peak
    }
}

fn sample_freq_interval(spec: &StftGrid, frame: usize, b_lo: f64, b_hi: f64) -> f64 {
    if b_hi - b_lo <= 1.0 {
        let b_mid = 0.5 * (b_lo + b_hi);
        let k0 = (floor(b_mid) as usize).min(spec.num_bins - 1);
        let k1 = (k0 + 1).min(spec.num_bins - 1);
        let frac = b_mid - (k0 as f64);
        lerp(spec.get(frame, k0), spec.get(frame, k1), frac)
    } else {
        let k0 = (floor(b_lo) as usize).min(spec.num_bins - 1);
        let k1 = (ceil(b_hi) as usize).min(spec.num_bins - 1);
        let mut peak = 0.0f64;
        for k in k0..=k1 {
            let v = spec.get(frame, k);
            if v > peak {
                peak = v;
            }
        }
        peak
    }
}

fn draw_frequency_grid(
    canvas: &mut RgbCanvas,
    y0: usize,
    panel_h: usize,
    ln_min: f64,
    ln_max: f64,
) {
    if panel_h < 16 || ln_max <= ln_min {
        return;
    }
    let ln_span = ln_max - ln_min;
    for &freq in &FREQ_GRID_HZ {
        let lf = ln(freq);
        if lf <= ln_min || lf >= ln_max {
            continue;
        }
        let frac = (lf - ln_min) / ln_span;
        let ry = round((1.0 - frac) * ((panel_h - 1) as f64)) as usize;
        if ry > 0 && ry + 1 < panel_h {
            canvas.blend_hline(0, canvas.width, y0 + ry, [210, 220, 235], 0.16);
        }
    }
}

fn draw_vertical_time_grid(canvas: &mut RgbCanvas, y0: usize, panel_h: usize, alpha: f64) {
    if canvas.width < 32 || panel_h < 8 {
        return;
    }
    let divisions = 8usize;
    for i in 1..divisions {
        let x = (i * canvas.width) / divisions;
        if x > 0 && x + 1 < canvas.width {
            canvas.blend_vline(x, y0, panel_h, [210, 220, 235], alpha);
        }
    }
}

/// Perceptually uniform 9-stop Inferno colormap (`t in [0.0, 1.0]`).
fn inferno_colormap(t: f64) -> [u8; 3] {
    const STOPS: [(f64, [f64; 3]); 9] = [
        (0.000, [0.0, 0.0, 4.0]),
        (0.125, [27.0, 12.0, 65.0]),
        (0.250, [74.0, 12.0, 107.0]),
        (0.375, [120.0, 28.0, 109.0]),
        (0.500, [165.0, 44.0, 96.0]),
        (0.625, [207.0, 68.0, 70.0]),
        (0.750, [237.0, 105.0, 37.0]),
        (0.875, [251.0, 155.0, 6.0]),
        (1.000, [252.0, 255.0, 164.0]),
    ];
    sample_gradient(&STOPS, clamp(t, 0.0, 1.0))
}

/// Diverging blue (negative) / near-black (0) / orange (positive) colormap (`v in [-1.0, 1.0]`).
fn diverging_diff_colormap(v: f64) -> [u8; 3] {
    const STOPS: [(f64, [f64; 3]); 7] = [
        (-1.00, [120.0, 215.0, 255.0]),
        (-0.50, [24.0, 108.0, 224.0]),
        (-0.15, [10.0, 36.0, 92.0]),
        (0.00, [8.0, 8.0, 12.0]),
        (0.15, [96.0, 36.0, 8.0]),
        (0.50, [232.0, 108.0, 20.0]),
        (1.00, [255.0, 220.0, 130.0]),
    ];
    sample_gradient(&STOPS, clamp(v, -1.0, 1.0))
}

fn sample_gradient(stops: &[(f64, [f64; 3])], x: f64) -> [u8; 3] {
    for pair in stops.windows(2) {
        let (x0, c0) = pair[0];
        let (x1, c1) = pair[1];
        if x <= x1 {
            let t = if x1 > x0 {
                clamp((x - x0) / (x1 - x0), 0.0, 1.0)
            } else {
                0.0
            };
            return [
                round(lerp(c0[0], c1[0], t)) as u8,
                round(lerp(c0[1], c1[1], t)) as u8,
                round(lerp(c0[2], c1[2], t)) as u8,
            ];
        }
    }
    let last = stops[stops.len() - 1].1;
    [
        round(last[0]) as u8,
        round(last[1]) as u8,
        round(last[2]) as u8,
    ]
}

/// Simple RGB8 pixel buffer with safe bounds-checked drawing primitives.
struct RgbCanvas {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

impl RgbCanvas {
    fn new(width: usize, height: usize, bg: [u8; 3]) -> Self {
        let mut pixels = vec![0u8; width * height * 3];
        for pixel in pixels.as_chunks_mut::<3>().0 {
            *pixel = bg;
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    #[inline]
    fn set_pixel(&mut self, x: usize, y: usize, rgb: [u8; 3]) {
        if x < self.width && y < self.height {
            let idx = (y * self.width + x) * 3;
            self.pixels[idx] = rgb[0];
            self.pixels[idx + 1] = rgb[1];
            self.pixels[idx + 2] = rgb[2];
        }
    }

    #[inline]
    fn blend_pixel(&mut self, x: usize, y: usize, rgb: [u8; 3], alpha: f64) {
        if x < self.width && y < self.height {
            let idx = (y * self.width + x) * 3;
            let a = clamp(alpha, 0.0, 1.0);
            for c in 0..3 {
                let dst = self.pixels[idx + c] as f64;
                let src = rgb[c] as f64;
                self.pixels[idx + c] = round(lerp(dst, src, a)) as u8;
            }
        }
    }

    fn fill_rect(&mut self, x0: usize, y0: usize, w: usize, h: usize, rgb: [u8; 3]) {
        let x1 = x0.saturating_add(w).min(self.width);
        let y1 = y0.saturating_add(h).min(self.height);
        for y in y0..y1 {
            for x in x0..x1 {
                self.set_pixel(x, y, rgb);
            }
        }
    }

    fn draw_hline(&mut self, x0: usize, x1: usize, y: usize, rgb: [u8; 3]) {
        if y >= self.height {
            return;
        }
        let end = x1.min(self.width);
        for x in x0..end {
            self.set_pixel(x, y, rgb);
        }
    }

    fn blend_hline(&mut self, x0: usize, x1: usize, y: usize, rgb: [u8; 3], alpha: f64) {
        if y >= self.height {
            return;
        }
        let end = x1.min(self.width);
        for x in x0..end {
            self.blend_pixel(x, y, rgb, alpha);
        }
    }

    fn blend_vline(&mut self, x: usize, y0: usize, h: usize, rgb: [u8; 3], alpha: f64) {
        if x >= self.width {
            return;
        }
        let y1 = y0.saturating_add(h).min(self.height);
        for y in y0..y1 {
            self.blend_pixel(x, y, rgb, alpha);
        }
    }

    fn draw_border(&mut self, x0: usize, y0: usize, w: usize, h: usize, rgb: [u8; 3]) {
        if w < 2 || h < 2 {
            return;
        }
        let x1 = x0.saturating_add(w).min(self.width);
        let y1 = y0.saturating_add(h).min(self.height);
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        self.draw_hline(x0, x1, y0, rgb);
        self.draw_hline(x0, x1, y1 - 1, rgb);
        for y in y0..y1 {
            self.set_pixel(x0, y, rgb);
            self.set_pixel(x1 - 1, y, rgb);
        }
    }
}

/// Deterministically encodes an [`RgbCanvas`] into RGB8 PNG bytes with no ancillary timestamps.
fn encode_rgb8_png(canvas: &RgbCanvas) -> Result<Vec<u8>, AnalysisError> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, canvas.width as u32, canvas.height as u32);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder
            .write_header()
            .map_err(|e| AnalysisError::Plot(e.to_string()))?;
        writer
            .write_image_data(&canvas.pixels)
            .map_err(|e| AnalysisError::Plot(e.to_string()))?;
        writer
            .finish()
            .map_err(|e| AnalysisError::Plot(e.to_string()))?;
    }
    Ok(out)
}
