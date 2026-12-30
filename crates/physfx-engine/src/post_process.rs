//! Offline two-pass post-processing pipeline strictly outside the causal DSP graph.
//!
//! Performs deterministic leading/tail silence trimming, smooth half-cosine tail fade-out,
//! transient-safe loudness normalization (`ebur128` + 50 ms sliding RMS), and verified
//! true-peak ceiling enforcement using pure-Rust `libm` math via `physfx_core::math`.

use physfx_analysis::{AnalysisError, measure_loudness};
use physfx_core::math::{PI, cos, db_to_lin, fabs, round};
use physfx_core::signal::SampleRate;
use physfx_graph::{GraphError, NormalizeConfig, NormalizeMode, PostProcessConfig};

use crate::EngineError;

/// Fixed leading-silence detection threshold (`-72.0 dBFS`).
const LEADING_SILENCE_THRESHOLD_DB: f64 = -72.0;

/// Minimum true-peak level (dBTP) required to apply normalization gain; buffers at or below
/// this floor are treated as silent and left unscaled.
const SILENCE_FLOOR_DBTP: f64 = -120.0;

/// Default loudness/level targets per [`NormalizeMode`] when omitted from [`NormalizeConfig`].
const DEFAULT_TARGET_LUFS: f64 = -14.0;
const DEFAULT_TARGET_RMS_DBFS: f64 = -12.0;
const DEFAULT_TARGET_PEAK_DBTP: f64 = -1.0;

/// Maximum corrective trim iterations used to guarantee strict `true_peak_dbtp <= ceiling`
/// under `f32` quantization and 4x FIR true-peak interpolation.
const MAX_CEILING_VERIFY_ITERS: usize = 4;

/// Output of the offline post-processing pipeline.
#[derive(Clone, Debug, PartialEq)]
pub struct ProcessedAudio {
    pub channels: Vec<Vec<f32>>,
    pub original_peak_time_s: f64,
    pub trimmed_peak_time_s: f64,
    pub applied_gain_db: f64,
    pub trim_start_sample: usize,
    pub trim_end_sample: usize,
}

impl ProcessedAudio {
    /// Returns the number of sample frames per channel in the processed audio.
    #[inline]
    pub fn frames(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// Returns the number of channels in the processed audio.
    #[inline]
    pub fn channel_count(&self) -> usize {
        self.channels.len()
    }

    /// Borrows planar channel slices for analysis or WAV encoding.
    pub fn as_slices(&self) -> Vec<&[f32]> {
        self.channels.iter().map(Vec::as_slice).collect()
    }
}

/// Applies offline trimming, smooth half-cosine tail fade-out, and transient-safe loudness
/// normalization with strict true-peak ceiling verification.
pub fn apply_post_process(
    mut channels: Vec<Vec<f32>>,
    sample_rate: SampleRate,
    cfg: &PostProcessConfig,
) -> Result<ProcessedAudio, EngineError> {
    let total_frames = validate_audio_buffer(&channels, sample_rate)?;
    validate_post_process_config(cfg)?;

    let sr_f64 = sample_rate.as_f64();

    // 1. Locate global original peak across all channels before trimming.
    let (orig_peak_idx, _) = find_peak_sample(&channels);
    let original_peak_time_s = (orig_peak_idx as f64) / sr_f64;

    // 2. Optional leading-silence trim (-72 dBFS threshold with 1-sample pre-roll guard;
    //    never empties a completely silent buffer).
    let trim_start = if cfg.trim_leading_silence {
        let thresh = db_to_lin(LEADING_SILENCE_THRESHOLD_DB);
        find_first_above(&channels, 0, total_frames, thresh)
            .map(|idx| idx.saturating_sub(1))
            .unwrap_or(0)
    } else {
        0
    };

    // 3. Optional tail trim (`auto_trim_tail_db`), keeping at least 1 frame when non-empty.
    let trim_end = if let Some(thresh_db) = cfg.auto_trim_tail_db {
        let thresh = db_to_lin(thresh_db);
        match find_last_above(&channels, trim_start, total_frames, thresh) {
            Some(last_idx) => (last_idx + 1).min(total_frames),
            None => (trim_start + 1).min(total_frames),
        }
    } else {
        total_frames
    };

    debug_assert!(trim_start < trim_end && trim_end <= total_frames);

    if trim_start > 0 || trim_end < total_frames {
        for ch in &mut channels {
            *ch = ch[trim_start..trim_end].to_vec();
        }
    }

    // 4. Optional smooth half-cosine tail fade-out: 0.5 * (1 + cos(pi * t)).
    apply_tail_fade_out(&mut channels, sample_rate, cfg.tail_fade_out_ms);

    // 5. Optional offline loudness/peak normalization with strict true-peak ceiling enforcement.
    let applied_gain_db = if let Some(norm_cfg) = &cfg.normalize {
        apply_normalization(&mut channels, sample_rate, norm_cfg)?
    } else {
        0.0
    };

    // 6. Recompute final peak time after trimming, fade-out, and normalization.
    let (trimmed_peak_idx, _) = find_peak_sample(&channels);
    let trimmed_peak_time_s = (trimmed_peak_idx as f64) / sr_f64;

    Ok(ProcessedAudio {
        channels,
        original_peak_time_s,
        trimmed_peak_time_s,
        applied_gain_db,
        trim_start_sample: trim_start,
        trim_end_sample: trim_end,
    })
}

fn validate_audio_buffer(
    channels: &[Vec<f32>],
    sample_rate: SampleRate,
) -> Result<usize, EngineError> {
    if sample_rate.as_u32() == 0 {
        return Err(EngineError::Analysis(AnalysisError::InvalidSampleRate(0)));
    }
    if channels.is_empty() {
        return Err(EngineError::Analysis(AnalysisError::EmptyBuffer));
    }
    let frames = channels[0].len();
    for (idx, ch) in channels.iter().enumerate().skip(1) {
        if ch.len() != frames {
            return Err(EngineError::Analysis(
                AnalysisError::MismatchedChannelLengths {
                    channel: idx,
                    expected: frames,
                    actual: ch.len(),
                },
            ));
        }
    }
    if frames == 0 {
        return Err(EngineError::Analysis(AnalysisError::EmptyBuffer));
    }
    Ok(frames)
}

fn validate_post_process_config(cfg: &PostProcessConfig) -> Result<(), EngineError> {
    if let Some(db) = cfg.auto_trim_tail_db
        && !db.is_finite()
    {
        return Err(EngineError::Graph(GraphError::SchemaValidation {
            json_pointer: "/render/post_process/auto_trim_tail_db".to_string(),
            message: format!("auto_trim_tail_db must be finite, got {db}"),
            suggestion: None,
        }));
    }
    if let Some(ms) = cfg.tail_fade_out_ms
        && (!ms.is_finite() || ms < 0.0)
    {
        return Err(EngineError::Graph(GraphError::SchemaValidation {
            json_pointer: "/render/post_process/tail_fade_out_ms".to_string(),
            message: format!("tail_fade_out_ms must be finite and >= 0.0, got {ms}"),
            suggestion: None,
        }));
    }
    if let Some(norm) = &cfg.normalize {
        if let Some(v) = norm.target_lufs
            && !v.is_finite()
        {
            return Err(EngineError::Graph(GraphError::SchemaValidation {
                json_pointer: "/render/post_process/normalize/target_lufs".to_string(),
                message: format!("target_lufs must be finite, got {v}"),
                suggestion: None,
            }));
        }
        if let Some(v) = norm.target_dbfs
            && !v.is_finite()
        {
            return Err(EngineError::Graph(GraphError::SchemaValidation {
                json_pointer: "/render/post_process/normalize/target_dbfs".to_string(),
                message: format!("target_dbfs must be finite, got {v}"),
                suggestion: None,
            }));
        }
        if let Some(v) = norm.true_peak_ceiling_dbtp
            && !v.is_finite()
        {
            return Err(EngineError::Graph(GraphError::SchemaValidation {
                json_pointer: "/render/post_process/normalize/true_peak_ceiling_dbtp".to_string(),
                message: format!("true_peak_ceiling_dbtp must be finite, got {v}"),
                suggestion: None,
            }));
        }
    }
    Ok(())
}

/// Finds the frame index with maximum `|x|` across all channels.
pub(crate) fn find_peak_sample(channels: &[Vec<f32>]) -> (usize, f64) {
    let frames = channels.first().map_or(0, Vec::len);
    let mut peak_idx = 0usize;
    let mut peak_abs = 0.0f64;

    for i in 0..frames {
        let mut frame_max = 0.0f64;
        for ch in channels {
            let v = ch[i] as f64;
            if v.is_finite() {
                let mag = fabs(v);
                if mag > frame_max {
                    frame_max = mag;
                }
            }
        }
        if frame_max > peak_abs {
            peak_abs = frame_max;
            peak_idx = i;
        }
    }

    (peak_idx, peak_abs)
}

fn frame_max_abs(channels: &[Vec<f32>], frame_idx: usize) -> f64 {
    let mut max_abs = 0.0f64;
    for ch in channels {
        let v = ch[frame_idx] as f64;
        if v.is_finite() {
            let mag = fabs(v);
            if mag > max_abs {
                max_abs = mag;
            }
        }
    }
    max_abs
}

fn find_first_above(channels: &[Vec<f32>], start: usize, end: usize, thresh: f64) -> Option<usize> {
    (start..end).find(|&i| frame_max_abs(channels, i) >= thresh)
}

fn find_last_above(channels: &[Vec<f32>], start: usize, end: usize, thresh: f64) -> Option<usize> {
    (start..end)
        .rev()
        .find(|&i| frame_max_abs(channels, i) >= thresh)
}

/// Applies the optional smooth half-cosine tail fade-out (`0.5 * (1 + cos(pi * t))`)
/// over the final `tail_fade_out_ms` milliseconds of a planar audio buffer.
pub(crate) fn apply_tail_fade_out(
    channels: &mut [Vec<f32>],
    sample_rate: SampleRate,
    tail_fade_out_ms: Option<f64>,
) {
    if let Some(fade_ms) = tail_fade_out_ms
        && fade_ms > 0.0
        && let Some(trimmed_len) = channels.first().map(Vec::len)
        && trimmed_len > 0
    {
        let requested_samples = round(fade_ms * 1.0e-3 * sample_rate.as_f64()) as usize;
        let fade_samples = requested_samples.max(1).min(trimmed_len);
        apply_half_cosine_fade_out(channels, fade_samples);
    }
}

fn apply_half_cosine_fade_out(channels: &mut [Vec<f32>], fade_samples: usize) {
    if fade_samples == 0 || channels.is_empty() {
        return;
    }
    let len = channels[0].len();
    let fade_samples = fade_samples.min(len);
    let start = len - fade_samples;

    if fade_samples == 1 {
        for ch in channels {
            ch[start] = 0.0;
        }
        return;
    }

    let denom = (fade_samples - 1) as f64;
    for k in 0..fade_samples {
        let t = (k as f64) / denom;
        let gain = 0.5 * (1.0 + cos(PI * t));
        let idx = start + k;
        for ch in channels.iter_mut() {
            ch[idx] = ((ch[idx] as f64) * gain) as f32;
        }
    }
}

pub(crate) fn apply_linear_gain(channels: &mut [Vec<f32>], gain_lin: f64) {
    for ch in channels {
        for sample in ch.iter_mut() {
            *sample = ((*sample as f64) * gain_lin) as f32;
        }
    }
}

fn apply_normalization(
    channels: &mut [Vec<f32>],
    sample_rate: SampleRate,
    norm_cfg: &NormalizeConfig,
) -> Result<f64, EngineError> {
    let initial = {
        let slices: Vec<&[f32]> = channels.iter().map(Vec::as_slice).collect();
        measure_loudness(&slices, sample_rate)?
    };

    if !initial.true_peak_dbtp.is_finite() || initial.true_peak_dbtp <= SILENCE_FLOOR_DBTP {
        return Ok(0.0);
    }

    let (target_db, current_db) = match norm_cfg.mode {
        NormalizeMode::MomentaryMaxLufs => (
            norm_cfg.target_lufs.unwrap_or(DEFAULT_TARGET_LUFS),
            initial
                .momentary_max_lufs
                .unwrap_or(initial.peak_rms_50ms_dbfs),
        ),
        NormalizeMode::MaxRms50msDbfs => (
            norm_cfg.target_dbfs.unwrap_or(DEFAULT_TARGET_RMS_DBFS),
            initial.peak_rms_50ms_dbfs,
        ),
        NormalizeMode::IntegratedLufs => (
            norm_cfg.target_lufs.unwrap_or(DEFAULT_TARGET_LUFS),
            initial
                .integrated_lufs
                .or(initial.momentary_max_lufs)
                .unwrap_or(initial.peak_rms_50ms_dbfs),
        ),
        NormalizeMode::PeakDbtp => (
            norm_cfg
                .target_dbfs
                .or(norm_cfg.true_peak_ceiling_dbtp)
                .unwrap_or(DEFAULT_TARGET_PEAK_DBTP),
            initial.true_peak_dbtp,
        ),
    };

    if !current_db.is_finite() {
        return Ok(0.0);
    }

    let mut gain_db = target_db - current_db;

    // Pre-clamp gain against true-peak ceiling before scaling.
    if let Some(ceiling) = norm_cfg.true_peak_ceiling_dbtp {
        let max_gain_db = ceiling - initial.true_peak_dbtp;
        if gain_db > max_gain_db {
            gain_db = max_gain_db;
        }
    }

    if !gain_db.is_finite() {
        return Ok(0.0);
    }

    if fabs(gain_db) > 0.0 {
        apply_linear_gain(channels, db_to_lin(gain_db));
    }

    // Re-verify true-peak ceiling strictly via `measure_loudness` so f32 rounding or
    // oversampled FIR interpolation can never overshoot `true_peak_ceiling_dbtp`.
    if let Some(ceiling) = norm_cfg.true_peak_ceiling_dbtp {
        let mut margin_db = 1.0e-4;
        for _ in 0..MAX_CEILING_VERIFY_ITERS {
            let verified = {
                let slices: Vec<&[f32]> = channels.iter().map(Vec::as_slice).collect();
                measure_loudness(&slices, sample_rate)?
            };
            if !verified.true_peak_dbtp.is_finite() || verified.true_peak_dbtp <= ceiling {
                break;
            }
            let excess_db = verified.true_peak_dbtp - ceiling;
            let trim_db = -(excess_db + margin_db);
            apply_linear_gain(channels, db_to_lin(trim_db));
            gain_db += trim_db;
            margin_db *= 4.0;
        }
    }

    Ok(gain_db)
}

#[cfg(test)]
mod tests {
    use super::*;
    use physfx_core::math::{TAU, sin};

    fn sine_buffer(freq_hz: f64, amp: f32, frames: usize, sr: SampleRate) -> Vec<Vec<f32>> {
        let mut ch = Vec::with_capacity(frames);
        for i in 0..frames {
            let t = (i as f64) / sr.as_f64();
            ch.push((sin(TAU * freq_hz * t) * f64::from(amp)) as f32);
        }
        vec![ch]
    }

    #[test]
    fn fade_out_hits_exact_endpoints() {
        let sr = SampleRate::HZ_48000;
        let channels = vec![vec![1.0f32; 480]];
        let cfg = PostProcessConfig {
            trim_leading_silence: false,
            auto_trim_tail_db: None,
            tail_fade_out_ms: Some(5.0), // 240 samples
            normalize: None,
        };
        let out = apply_post_process(channels, sr, &cfg).expect("post_process");
        assert_eq!(out.frames(), 480);
        // Untouched region before fade start
        assert!((out.channels[0][0] - 1.0).abs() < 1e-6);
        assert!((out.channels[0][240] - 1.0).abs() < 1e-6);
        // Midpoint of half-cosine fade is ~0.5
        assert!((out.channels[0][360] - 0.5).abs() < 0.02);
        // Final sample hits exact 0.0
        assert!(out.channels[0][479].abs() < 1e-6);
    }

    #[test]
    fn silent_buffer_never_amplifies_or_empties() {
        let sr = SampleRate::HZ_48000;
        let channels = vec![vec![0.0f32; 1024], vec![0.0f32; 1024]];
        let cfg = PostProcessConfig {
            trim_leading_silence: true,
            auto_trim_tail_db: Some(-72.0),
            tail_fade_out_ms: Some(15.0),
            normalize: Some(NormalizeConfig {
                mode: NormalizeMode::MomentaryMaxLufs,
                target_lufs: Some(-14.0),
                target_dbfs: None,
                true_peak_ceiling_dbtp: Some(-1.0),
            }),
        };
        let out = apply_post_process(channels, sr, &cfg).expect("silent buffer safe");
        assert_eq!(out.frames(), 1);
        assert_eq!(out.applied_gain_db, 0.0);
        assert_eq!(out.original_peak_time_s, 0.0);
        assert_eq!(out.trimmed_peak_time_s, 0.0);
        assert_eq!(out.channels[0][0], 0.0);
        assert_eq!(out.channels[1][0], 0.0);
    }

    #[test]
    fn peak_dbtp_normalization_reaches_target_without_overshoot() {
        let sr = SampleRate::HZ_48000;
        let channels = sine_buffer(440.0, 0.2, 24_000, sr);
        let cfg = PostProcessConfig {
            trim_leading_silence: false,
            auto_trim_tail_db: None,
            tail_fade_out_ms: None,
            normalize: Some(NormalizeConfig {
                mode: NormalizeMode::PeakDbtp,
                target_lufs: None,
                target_dbfs: Some(-1.0),
                true_peak_ceiling_dbtp: Some(-1.0),
            }),
        };
        let out = apply_post_process(channels, sr, &cfg).expect("normalize");
        let slices = out.as_slices();
        let measured = measure_loudness(&slices, sr).expect("measure");
        assert!(
            measured.true_peak_dbtp <= -1.0,
            "true peak exceeded ceiling: {}",
            measured.true_peak_dbtp
        );
        assert!(
            (measured.true_peak_dbtp - (-1.0)).abs() < 0.05,
            "expected ~-1.0 dBTP, got {}",
            measured.true_peak_dbtp
        );
    }
}
