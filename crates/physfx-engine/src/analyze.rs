//! File-based acoustic telemetry analysis with automatic cross-sample-rate reference SRC
//! (`rubato`) and deterministic PNG spectrogram / 3-panel diff exports.

use std::path::PathBuf;

use physfx_analysis::{AnalyzeOptions, PlotOptions, TelemetryReport};

use crate::EngineError;

/// Request contract for analyzing an audio file on disk with optional reference comparison
/// and PNG spectrogram output (`physfx analyze`).
#[derive(Clone, Debug, Default)]
pub struct AnalyzeFileRequest {
    pub target_path: PathBuf,
    pub reference_path: Option<PathBuf>,
    pub plot_path: Option<PathBuf>,
    pub plot_options: PlotOptions,
}

impl AnalyzeFileRequest {
    /// Constructs an [`AnalyzeFileRequest`] for `target_path` with default [`PlotOptions`].
    pub fn new(target_path: impl Into<PathBuf>) -> Self {
        Self {
            target_path: target_path.into(),
            reference_path: None,
            plot_path: None,
            plot_options: PlotOptions::default(),
        }
    }
}

/// Decodes `req.target_path` (WAV/FLAC/OGG via `symphonia`), computes Section 7 acoustic
/// telemetry, optionally decodes and resamples `req.reference_path` to match the target's
/// sample rate via `rubato` for onset-aligned MR-STFT / Log-Mel / signed-delta comparison,
/// and optionally writes a single or 3-panel diff spectrogram PNG to `req.plot_path`.
pub fn analyze_audio_file(req: &AnalyzeFileRequest) -> Result<TelemetryReport, EngineError> {
    let target_audio = physfx_io::read_audio_file(&req.target_path)?;
    let target_slices = target_audio.as_slices();

    let analyze_opts = AnalyzeOptions {
        output_path: Some(req.target_path.display().to_string()),
        render_time_ms: 0.0,
        pdc_total_latency_samples: 0,
        trimmed_peak_time_ms: None,
        physical_arrival_delay_s: None,
        measure_loop_seam: false,
    };

    if let Some(ref_path) = &req.reference_path {
        let mut ref_audio = physfx_io::read_audio_file(ref_path)?;
        if ref_audio.sample_rate != target_audio.sample_rate {
            ref_audio = physfx_io::resample_audio(&ref_audio, target_audio.sample_rate)?;
        }
        let ref_slices = ref_audio.as_slices();

        let report = physfx_analysis::analyze_with_reference(
            &target_slices,
            &ref_slices,
            target_audio.sample_rate,
            &analyze_opts,
        )?;

        if let Some(plot_path) = &req.plot_path {
            physfx_analysis::write_diff_spectrogram_png(
                plot_path,
                &target_slices,
                &ref_slices,
                target_audio.sample_rate,
                &req.plot_options,
            )?;
        }

        Ok(report)
    } else {
        let report = physfx_analysis::analyze_buffer(
            &target_slices,
            target_audio.sample_rate,
            &analyze_opts,
        )?;

        if let Some(plot_path) = &req.plot_path {
            physfx_analysis::write_spectrogram_png(
                plot_path,
                &target_slices,
                target_audio.sample_rate,
                &req.plot_options,
            )?;
        }

        Ok(report)
    }
}
