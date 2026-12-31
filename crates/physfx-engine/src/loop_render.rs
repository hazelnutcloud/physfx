//! Cycle-locked seamless loop rendering (`physfx loop`): warmup + PDC drain,
//! `PeriodicSource` cycle snapping, deterministic FFT autocorrelation lag search,
//! correlation-adaptive phase-coherent splicing, `loop_seam_click_db` verification,
//! and `smpl` WAV loop-region embedding.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

use physfx_analysis::AnalyzeOptions;
use physfx_core::math::{
    FRAC_PI_2, PI, TAU, ceil, clamp, cos, db_to_lin, floor, lerp, log2, round, sin, spl_to_pa, sqrt,
};
use physfx_core::signal::{DEFAULT_BLOCK_SIZE, SignalDomain};
use physfx_graph::{
    CompileOptions, GraphError, NodeRegistry, Patch, PostProcessConfig, ValidatedPatch,
};
use physfx_io::{IoError, LoopRegion};
use serde::{Deserialize, Serialize};

use crate::post_process::apply_post_process;
use crate::render::{
    RenderOutput, WrittenRenderFiles, append_slice_converted, append_slice_raw,
    calibrate_pressure_stem, compute_patch_sha256, compute_physical_arrival_delay_s,
    map_runtime_error, resolve_output_domain, resolve_reference_mic_sensitivity_spl_db,
    validate_requested_stems, write_render_outputs_with_loop,
};
use crate::{EngineError, ResourceLimits};

/// Minimum window length (samples) for deterministic autocorrelation lag search.
const AUTOCORR_MIN_WINDOW: usize = 2048;

/// Relative search band around `req.duration_s` (`±15%`) for autocorrelation lag snapping.
const AUTOCORR_SEARCH_FRACTION: f64 = 0.15;

/// Minimum normalized phase correlation required to accept an autocorrelation lag snap.
const AUTOCORR_ACCEPT_THRESHOLD: f64 = 0.25;

/// Gentle quadratic proximity preference toward `req.duration_s` so identical periodic peaks
/// break ties toward the user's requested loop length without overriding genuine correlation gains.
const AUTOCORR_PROXIMITY_WEIGHT: f64 = 1.0e-2;

/// Default MIDI unity note (`C4 = 60`) embedded in WAV `smpl` chunks for unpitched loops.
const DEFAULT_UNPITCHED_MIDI_NOTE: u32 = 60;

/// Maximum phase-alignment search window (samples) used to place the loop wrap seam on a
/// low-curvature trough rather than a periodic transient crest or sawtooth flyback reset.
const CALM_SEAM_MAX_SEARCH_FRAMES: usize = 4096;

/// Half-window length matching `physfx_analysis::measure_loop_seam_click_db`'s 32-sample seam window.
const CALM_SEAM_HALF_WIN: usize = 16;

/// Scale factor (`2^32`) mapping fractional semitones in `[0, 1)` to `smpl` `dwMIDIPitchFraction`.
const MIDI_PITCH_FRACTION_SCALE: f64 = 4_294_967_296.0;

/// Provenance of the final loop duration chosen by [`render_loop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopCycleSource {
    /// Snapped to an integer multiple of an upstream [`physfx_core::node::PeriodicSource`] period.
    PeriodicSource,
    /// Snapped via deterministic autocorrelation lag search around `duration_s`.
    Autocorrelation,
    /// Kept at the requested `duration_s` (either `snap_cycles == false` or stochastic source).
    Unsnapped,
}

/// Request contract for cycle-locked seamless loop rendering (`physfx loop`).
#[derive(Clone, Debug)]
pub struct LoopRequest {
    pub duration_s: f64,
    pub warmup_s: f64,
    pub crossfade_ms: f64,
    pub snap_cycles: bool,
    pub macro_overrides: BTreeMap<String, f64>,
    pub stems: Vec<String>,
    pub seed_override: Option<u64>,
    pub analyze: bool,
    pub limits: ResourceLimits,
}

impl Default for LoopRequest {
    fn default() -> Self {
        Self {
            duration_s: 4.0,
            warmup_s: 1.0,
            crossfade_ms: 60.0,
            snap_cycles: true,
            macro_overrides: BTreeMap::new(),
            stems: Vec::new(),
            seed_override: None,
            analyze: false,
            limits: ResourceLimits::default(),
        }
    }
}

/// Complete in-memory result of rendering a seamless loop.
#[derive(Clone, Debug)]
pub struct LoopOutput {
    pub render: RenderOutput,
    pub loop_region: LoopRegion,
    pub fundamental_hz: Option<f64>,
    pub snapped_cycles: Option<u32>,
    pub cycle_source: LoopCycleSource,
    pub actual_duration_s: f64,
    pub loop_seam_click_db: Option<f64>,
}

/// Computes standard RIFF/WAV `smpl` `(midi_unity_note, midi_pitch_fraction)` from a
/// fundamental frequency in Hz (`69 + 12 * log2(f0 / 440.0)`), defaulting to `(60, 0)`
/// when unpitched or non-positive/non-finite.
pub fn midi_note_and_pitch_fraction_from_hz(fundamental_hz: Option<f64>) -> (u32, u32) {
    let Some(f0) = fundamental_hz.filter(|f| f.is_finite() && *f > 0.0) else {
        return (DEFAULT_UNPITCHED_MIDI_NOTE, 0);
    };

    let midi_float = 69.0 + 12.0 * log2(f0 / 440.0);
    if !midi_float.is_finite() {
        return (DEFAULT_UNPITCHED_MIDI_NOTE, 0);
    }
    if midi_float <= 0.0 {
        return (0, 0);
    }
    if midi_float >= 127.0 {
        return (127, 0);
    }

    let note_floor = floor(midi_float);
    let mut note = note_floor as u32;
    let frac = clamp(midi_float - note_floor, 0.0, 1.0);
    let scaled = round(frac * MIDI_PITCH_FRACTION_SCALE);
    if scaled >= MIDI_PITCH_FRACTION_SCALE {
        if note < 127 {
            note += 1;
            (note, 0)
        } else {
            (127, 0)
        }
    } else {
        (note, scaled as u32)
    }
}

/// Validates loop timing parameters (Exit Code 3) and enforces [`ResourceLimits`] (Exit Code 6).
pub(crate) fn validate_loop_params_and_limits(
    sample_rate_hz: u32,
    duration_s: f64,
    warmup_s: f64,
    crossfade_ms: f64,
    limits: &ResourceLimits,
) -> Result<(), EngineError> {
    if !duration_s.is_finite() || duration_s <= 0.0 {
        return Err(EngineError::Graph(GraphError::SchemaValidation {
            json_pointer: "/loop/duration_s".to_string(),
            message: format!("loop duration_s must be finite and > 0.0, got {duration_s}"),
            suggestion: None,
        }));
    }
    if !warmup_s.is_finite() || warmup_s < 0.0 {
        return Err(EngineError::Graph(GraphError::SchemaValidation {
            json_pointer: "/loop/warmup_s".to_string(),
            message: format!("loop warmup_s must be finite and >= 0.0, got {warmup_s}"),
            suggestion: None,
        }));
    }
    if !crossfade_ms.is_finite() || crossfade_ms < 0.0 {
        return Err(EngineError::Graph(GraphError::SchemaValidation {
            json_pointer: "/loop/crossfade_ms".to_string(),
            message: format!("loop crossfade_ms must be finite and >= 0.0, got {crossfade_ms}"),
            suggestion: None,
        }));
    }
    let crossfade_s = crossfade_ms * 1.0e-3;
    if crossfade_s >= duration_s {
        return Err(EngineError::Graph(GraphError::SchemaValidation {
            json_pointer: "/loop/crossfade_ms".to_string(),
            message: format!(
                "loop crossfade ({crossfade_ms} ms = {crossfade_s} s) must be strictly less than duration_s ({duration_s} s)"
            ),
            suggestion: None,
        }));
    }

    if sample_rate_hz > limits.max_sample_rate {
        return Err(EngineError::ResourceLimit(format!(
            "sample_rate ({sample_rate_hz}) exceeds maximum allowed limit ({} Hz)",
            limits.max_sample_rate
        )));
    }
    let total_budget_s = warmup_s + duration_s + crossfade_s;
    if total_budget_s > limits.max_duration_s {
        return Err(EngineError::ResourceLimit(format!(
            "loop total duration warmup_s ({warmup_s}) + duration_s ({duration_s}) + crossfade_s ({crossfade_s}) = {total_budget_s} s exceeds maximum allowed limit ({} s)",
            limits.max_duration_s
        )));
    }

    Ok(())
}

/// Renders a continuous [`Patch`] into a phase-coherent seamless loop using the default
/// built-in [`NodeRegistry`].
pub fn render_loop(
    patch: &Patch,
    raw_source: Option<&[u8]>,
    req: &LoopRequest,
) -> Result<LoopOutput, EngineError> {
    let registry = physfx_graph::default_registry();
    render_loop_with_registry(patch, raw_source, &registry, req)
}

/// Renders a continuous [`Patch`] into a phase-coherent seamless loop against an explicit
/// [`NodeRegistry`] following the exact Section 6 seamless loop algorithm.
pub fn render_loop_with_registry(
    patch: &Patch,
    raw_source: Option<&[u8]>,
    registry: &NodeRegistry,
    req: &LoopRequest,
) -> Result<LoopOutput, EngineError> {
    // 1. Validate loop request inputs (Exit 3) and ResourceLimits (Exit 6).
    validate_loop_params_and_limits(
        patch.render.sample_rate,
        req.duration_s,
        req.warmup_s,
        req.crossfade_ms,
        &req.limits,
    )?;

    // 2. Validate patch, macro overrides, DAG topology, and requested stems.
    let validated = physfx_graph::validate_patch(patch, registry, &req.macro_overrides)?;
    let requested_stems = validate_requested_stems(patch, &req.stems)?;
    let patch_sha256 = compute_patch_sha256(patch, raw_source)?;

    render_loop_validated(
        patch,
        &validated,
        &requested_stems,
        patch_sha256,
        registry,
        req,
    )
}

/// Renders a seamless loop from an already-validated [`ValidatedPatch`], shared by
/// [`render_loop_with_registry`] and parallel `rayon` RTPC loop sweeps in `batch.rs`.
pub(crate) fn render_loop_validated(
    patch: &Patch,
    validated: &ValidatedPatch,
    requested_stems: &BTreeSet<String>,
    patch_sha256: String,
    registry: &NodeRegistry,
    req: &LoopRequest,
) -> Result<LoopOutput, EngineError> {
    validate_loop_params_and_limits(
        validated.sample_rate.as_u32(),
        req.duration_s,
        req.warmup_s,
        req.crossfade_ms,
        &req.limits,
    )?;

    let start_instant = Instant::now();

    // 2. Compile graph cleanly (`apply_jitter: false`, `seed_override`).
    let compile_opts = CompileOptions {
        macro_overrides: req.macro_overrides.clone(),
        variation_index: 0,
        apply_jitter: false,
        seed_override: req.seed_override,
        sample_rate_override: None,
        max_block_size: DEFAULT_BLOCK_SIZE,
    };
    let mut graph =
        physfx_graph::compile_validated_graph(patch, validated, registry, &compile_opts)?;

    let sample_rate = graph.sample_rate();
    let sr_f64 = sample_rate.as_f64();
    let target_channels = graph.channels();
    let pdc_total_latency_samples = graph.total_pdc_latency_samples();
    let effective_seed = graph.effective_seed();
    let resolved_macros = graph.resolved_macros().clone();
    let resolved_jitter_values = graph.resolved_jitter_values().clone();
    let physical_arrival_delay_s =
        compute_physical_arrival_delay_s(patch, graph.resolved_node_params());

    // 3. Warm up the graph for `warmup_frames + pdc_total_latency_samples` frames,
    //    discarding startup transients and PDC latency so steady state is reached at frame 0.
    let warmup_frames = checked_frame_count(req.warmup_s * sr_f64, "loop warmup")?;
    let discard_frames = warmup_frames
        .checked_add(pdc_total_latency_samples)
        .ok_or_else(|| {
            EngineError::ResourceLimit("loop warmup + PDC latency overflow".to_string())
        })?;

    let mut drained = 0usize;
    while drained < discard_frames {
        let block_frames = DEFAULT_BLOCK_SIZE.min(discard_frames - drained);
        graph
            .process_block(block_frames)
            .map_err(map_runtime_error)?;
        drained += block_frames;
    }

    // 4 & 5. Compute loop length D (frames) and render `D + xfade_frames` steady-state frames
    //        for main and all requested stems without double-rendering when autocorrelation runs.
    let target_frames = checked_frame_count(req.duration_s * sr_f64, "loop duration")?.max(1);
    let crossfade_s = req.crossfade_ms * 1.0e-3;
    let xfade_frames = if req.crossfade_ms == 0.0 {
        0usize
    } else {
        checked_frame_count(crossfade_s * sr_f64, "loop crossfade")?
            .max(1)
            .min(target_frames.saturating_sub(1))
    };

    let max_steady_s = (req.limits.max_duration_s - req.warmup_s).max(0.0);
    let max_steady_frames = (floor(max_steady_s * sr_f64) as usize)
        .max(target_frames.saturating_add(xfade_frames))
        .min(u32::MAX as usize);
    let max_loop_frames = max_steady_frames
        .saturating_sub(xfade_frames)
        .max(target_frames);

    let periodic_period_s = graph.fundamental_period_s();

    let mut main_channels: Vec<Vec<f32>>;
    let mut stem_collectors: Vec<(String, usize, Vec<Vec<f32>>)>;

    let (loop_frames, start_offset, mut fundamental_hz, mut snapped_cycles, cycle_source) = if req
        .snap_cycles
        && let Some(period_s) = periodic_period_s
    {
        let f0 = 1.0 / period_s;
        let period_frames = period_s * sr_f64;
        let snapped = snap_periodic_frames(
            req.duration_s,
            period_s,
            period_frames,
            xfade_frames,
            max_loop_frames,
        );
        let (d, cycles, source) = match snapped {
            Some((d, k)) => (d, Some(k), LoopCycleSource::PeriodicSource),
            None => (target_frames, None, LoopCycleSource::Unsnapped),
        };
        let core_frames = d.checked_add(xfade_frames).ok_or_else(|| {
            EngineError::ResourceLimit("loop render frame count overflow".to_string())
        })?;
        let desired_search = (round(period_frames) as usize).clamp(1, CALM_SEAM_MAX_SEARCH_FRAMES);
        let (pre_pad, search_span) =
            calm_seam_search_budget(core_frames, max_steady_frames, desired_search);
        let render_frames = core_frames
            .checked_add(pre_pad + search_span)
            .ok_or_else(|| {
                EngineError::ResourceLimit("loop render frame count overflow".to_string())
            })?;
        let (m, s) = render_steady_state(
            &mut graph,
            validated,
            requested_stems,
            target_channels,
            render_frames,
        )?;
        let s0 = if search_span > 0 {
            find_calm_loop_start(&m, pre_pad, search_span)
        } else {
            0
        };
        main_channels = m;
        stem_collectors = s;
        (d, s0, Some(f0), cycles, source)
    } else if req.snap_cycles {
        // Deterministic autocorrelation lag search within ±15% of `req.duration_s`.
        let max_headroom_for_window = max_steady_frames.saturating_sub(target_frames);
        let window_len = xfade_frames
            .max(AUTOCORR_MIN_WINDOW)
            .min(target_frames)
            .min(max_headroom_for_window.max(xfade_frames))
            .max(1);
        let tail_needed = window_len.max(xfade_frames);
        let min_lag = (round(req.duration_s * (1.0 - AUTOCORR_SEARCH_FRACTION) * sr_f64) as usize)
            .max(xfade_frames.saturating_add(1));
        let max_lag_raw =
            round(req.duration_s * (1.0 + AUTOCORR_SEARCH_FRACTION) * sr_f64) as usize;
        let max_lag = max_lag_raw.min(max_steady_frames.saturating_sub(tail_needed));

        if min_lag <= max_lag && window_len >= 4 {
            let core_frames = max_lag
                .checked_add(tail_needed)
                .ok_or_else(|| {
                    EngineError::ResourceLimit(
                        "autocorrelation buffer frame count overflow".to_string(),
                    )
                })?
                .max(target_frames.saturating_add(xfade_frames));
            // Allow up to ~50 ms (covers >= 20 Hz full cycle) to align seam on a calm trough.
            let desired_search =
                (round(0.050 * sr_f64) as usize).clamp(1, CALM_SEAM_MAX_SEARCH_FRAMES);
            let (pre_pad, search_span) =
                calm_seam_search_budget(core_frames, max_steady_frames, desired_search);
            let render_frames =
                core_frames
                    .checked_add(pre_pad + search_span)
                    .ok_or_else(|| {
                        EngineError::ResourceLimit(
                            "autocorrelation buffer frame count overflow".to_string(),
                        )
                    })?;
            let (m, s) = render_steady_state(
                &mut graph,
                validated,
                requested_stems,
                target_channels,
                render_frames,
            )?;
            let s0 = if search_span > 0 {
                find_calm_loop_start(&m, pre_pad, search_span)
            } else {
                0
            };
            main_channels = m;
            stem_collectors = s;

            match find_best_autocorrelation_lag(
                &main_channels,
                s0,
                window_len,
                min_lag,
                max_lag,
                target_frames,
            ) {
                Some((best_lag, corr)) if corr > AUTOCORR_ACCEPT_THRESHOLD => {
                    (best_lag, s0, None, None, LoopCycleSource::Autocorrelation)
                }
                _ => (target_frames, s0, None, None, LoopCycleSource::Unsnapped),
            }
        } else {
            let render_frames = target_frames.checked_add(xfade_frames).ok_or_else(|| {
                EngineError::ResourceLimit("loop render frame count overflow".to_string())
            })?;
            let (m, s) = render_steady_state(
                &mut graph,
                validated,
                requested_stems,
                target_channels,
                render_frames,
            )?;
            main_channels = m;
            stem_collectors = s;
            (target_frames, 0, None, None, LoopCycleSource::Unsnapped)
        }
    } else {
        let core_frames = target_frames.checked_add(xfade_frames).ok_or_else(|| {
            EngineError::ResourceLimit("loop render frame count overflow".to_string())
        })?;
        // Allow a small (~20 ms) calm-seam search window when headroom permits so impulsive
        // stochastic beds (e.g. droplet streams or velvet noise) never splice across a transient spike.
        let desired_search = (round(0.020 * sr_f64) as usize).clamp(1, CALM_SEAM_MAX_SEARCH_FRAMES);
        let (pre_pad, search_span) =
            calm_seam_search_budget(core_frames, max_steady_frames, desired_search);
        let render_frames = core_frames
            .checked_add(pre_pad + search_span)
            .ok_or_else(|| {
                EngineError::ResourceLimit("loop render frame count overflow".to_string())
            })?;
        let (m, s) = render_steady_state(
            &mut graph,
            validated,
            requested_stems,
            target_channels,
            render_frames,
        )?;
        let s0 = if search_span > 0 {
            find_calm_loop_start(&m, pre_pad, search_span)
        } else {
            0
        };
        main_channels = m;
        stem_collectors = s;
        let f0 = periodic_period_s.map(|p| 1.0 / p);
        (target_frames, s0, f0, None, LoopCycleSource::Unsnapped)
    };

    let splice_xfade = xfade_frames.min(loop_frames.saturating_sub(1));

    // Align main and every stem buffer onto the chosen calm start offset `start_offset`.
    if start_offset > 0 {
        let keep_len = loop_frames + splice_xfade;
        shift_channels_left(&mut main_channels, start_offset, keep_len);
        for (_, _, stem_bufs) in &mut stem_collectors {
            shift_channels_left(stem_bufs, start_offset, keep_len);
        }
    }

    // 6. Phase-coherent seamless splice wrapping `[D .. D + X)` onto `[0 .. X)` for main and stems.
    apply_phase_coherent_splice(&mut main_channels, loop_frames, splice_xfade);

    let pp_cfg = patch.render.post_process.as_ref();
    let mic_sensitivity_spl_db =
        resolve_reference_mic_sensitivity_spl_db(patch, graph.resolved_node_params());
    let ref_pa = spl_to_pa(mic_sensitivity_spl_db);
    let ceiling_db = pp_cfg
        .and_then(|pp| pp.normalize.as_ref())
        .and_then(|n| n.true_peak_ceiling_dbtp)
        .unwrap_or(-1.0);
    let ceiling_lin = clamp(db_to_lin(ceiling_db), 1.0e-12, 1.0);

    let mut stems = BTreeMap::new();
    for (stem_name, _, mut stem_bufs) in stem_collectors {
        apply_phase_coherent_splice(&mut stem_bufs, loop_frames, splice_xfade);
        if resolve_output_domain(patch, registry, &stem_name) == Some(SignalDomain::PressurePa) {
            calibrate_pressure_stem(&mut stem_bufs, ref_pa, ceiling_lin);
        }
        stems.insert(stem_name, stem_bufs);
    }

    // 7. Apply offline `post_process.normalize` ONLY (never silence-trim or tail-fade a loop!).
    let loop_pp_cfg = PostProcessConfig {
        trim_leading_silence: false,
        auto_trim_tail_db: None,
        tail_fade_out_ms: None,
        normalize: pp_cfg.and_then(|pp| pp.normalize.clone()),
    };
    let main = apply_post_process(main_channels, sample_rate, &loop_pp_cfg)?;

    let render_time_ms = start_instant.elapsed().as_secs_f64() * 1000.0;
    let actual_duration_s = (loop_frames as f64) / sr_f64;

    // 8. Measure `loop_seam_click_db` and run analysis when requested (or for autocorrelation pitch).
    let main_slices = main.as_slices();
    let (telemetry, loop_seam_click_db) = if req.analyze {
        let analyze_opts = AnalyzeOptions {
            output_path: None,
            render_time_ms,
            pdc_total_latency_samples,
            trimmed_peak_time_ms: Some(main.trimmed_peak_time_s * 1000.0),
            physical_arrival_delay_s,
            measure_loop_seam: true,
        };
        let report = physfx_analysis::analyze_buffer(&main_slices, sample_rate, &analyze_opts)?;
        let seam = report.sanity.loop_seam_click_db;
        if fundamental_hz.is_none() {
            fundamental_hz = report.spectral.fundamental_hz;
        }
        (Some(report), seam)
    } else if cycle_source == LoopCycleSource::Autocorrelation {
        let analyze_opts = AnalyzeOptions {
            output_path: None,
            render_time_ms,
            pdc_total_latency_samples,
            trimmed_peak_time_ms: Some(main.trimmed_peak_time_s * 1000.0),
            physical_arrival_delay_s,
            measure_loop_seam: true,
        };
        let report = physfx_analysis::analyze_buffer(&main_slices, sample_rate, &analyze_opts)?;
        let seam = report.sanity.loop_seam_click_db;
        if fundamental_hz.is_none() {
            fundamental_hz = report.spectral.fundamental_hz;
        }
        (None, seam)
    } else {
        let seam = physfx_analysis::measure_loop_seam_click_db(&main_slices, loop_frames);
        (None, seam)
    };

    if snapped_cycles.is_none()
        && cycle_source == LoopCycleSource::Autocorrelation
        && let Some(f0) = fundamental_hz.filter(|f| f.is_finite() && *f > 0.0)
    {
        let est_cycles = round(actual_duration_s * f0);
        if est_cycles >= 1.0 && est_cycles <= (u32::MAX as f64) {
            snapped_cycles = Some(est_cycles as u32);
        }
    }

    let end_sample = u32::try_from(loop_frames.saturating_sub(1)).map_err(|_| {
        EngineError::Io(IoError::InvalidInput(
            "loop end_sample exceeds WAV u32 limit".to_string(),
        ))
    })?;
    let (midi_unity_note, midi_pitch_fraction) =
        midi_note_and_pitch_fraction_from_hz(fundamental_hz);
    let loop_region = LoopRegion {
        start_sample: 0,
        end_sample,
        midi_unity_note,
        midi_pitch_fraction,
    };

    let render = RenderOutput {
        main,
        stems,
        sample_rate,
        bit_depth: patch.render.bit_depth,
        pdc_total_latency_samples,
        render_time_ms,
        patch_sha256,
        seed: effective_seed,
        resolved_macros,
        resolved_jitter_values,
        physical_arrival_delay_s,
        telemetry,
    };

    Ok(LoopOutput {
        render,
        loop_region,
        fundamental_hz,
        snapped_cycles,
        cycle_source,
        actual_duration_s,
        loop_seam_click_db,
    })
}

/// Writes the rendered seamless loop WAV (and every requested stem WAV) with exact `smpl`
/// ([`LoopRegion`]), `bext`, and `"peak"` `cue ` chunks, updating
/// `output.render.telemetry.output_path`.
pub fn write_loop_outputs(
    patch: &Patch,
    output: &mut LoopOutput,
    output_path: &Path,
) -> Result<WrittenRenderFiles, EngineError> {
    write_render_outputs_with_loop(
        patch,
        &mut output.render,
        output_path,
        Some(&output.loop_region),
    )
}

fn checked_frame_count(raw_frames: f64, label: &str) -> Result<usize, EngineError> {
    let rounded = round(raw_frames);
    if !rounded.is_finite() || rounded < 0.0 || rounded > (usize::MAX as f64) {
        return Err(EngineError::ResourceLimit(format!(
            "{label} frame count overflows platform limit"
        )));
    }
    Ok(rounded as usize)
}

fn snap_periodic_frames(
    requested_duration_s: f64,
    period_s: f64,
    period_frames: f64,
    xfade_frames: usize,
    max_loop_frames: usize,
) -> Option<(usize, u32)> {
    if !period_s.is_finite()
        || period_s <= 0.0
        || !period_frames.is_finite()
        || period_frames <= 0.0
    {
        return None;
    }

    let k_target_f = round(requested_duration_s / period_s);
    if !k_target_f.is_finite() {
        return None;
    }
    let mut k = if k_target_f < 1.0 {
        1u64
    } else if k_target_f > (u32::MAX as f64) {
        u64::from(u32::MAX)
    } else {
        k_target_f as u64
    };

    let min_frames = xfade_frames.saturating_add(1);
    let k_min_f = ceil((min_frames as f64) / period_frames);
    if !k_min_f.is_finite() || k_min_f > (u32::MAX as f64) {
        return None;
    }
    let k_min = (k_min_f as u64).max(1);
    if k < k_min {
        k = k_min;
    }

    let k_max_f = floor((max_loop_frames as f64) / period_frames);
    if !k_max_f.is_finite() || k_max_f < 1.0 {
        return None;
    }
    let k_max = (k_max_f as u64).min(u64::from(u32::MAX));
    if k_max < k_min {
        return None;
    }
    if k > k_max {
        k = k_max;
    }

    let mut d = round((k as f64) * period_frames) as usize;
    while d <= xfade_frames && k < k_max {
        k += 1;
        d = round((k as f64) * period_frames) as usize;
    }
    while d > max_loop_frames && k > k_min {
        k -= 1;
        d = round((k as f64) * period_frames) as usize;
    }

    if d <= xfade_frames || d > max_loop_frames || d == 0 {
        return None;
    }
    let cycles = u32::try_from(k).ok()?;
    Some((d, cycles))
}

#[allow(clippy::type_complexity)]
fn render_steady_state(
    graph: &mut physfx_graph::CompiledGraph,
    validated: &ValidatedPatch,
    requested_stems: &BTreeSet<String>,
    target_channels: physfx_core::signal::ChannelCount,
    total_frames: usize,
) -> Result<(Vec<Vec<f32>>, Vec<(String, usize, Vec<Vec<f32>>)>), EngineError> {
    let mut main_channels: Vec<Vec<f32>> = (0..target_channels.as_usize())
        .map(|_| Vec::with_capacity(total_frames))
        .collect();

    let mut stem_collectors: Vec<(String, usize, Vec<Vec<f32>>)> =
        Vec::with_capacity(requested_stems.len());
    for stem_name in requested_stems {
        let out_idx = graph
            .output_index(stem_name)
            .expect("validated stem output index exists");
        let ch_count = validated
            .outputs
            .get(stem_name)
            .expect("validated stem output spec exists")
            .channels
            .as_usize();
        let bufs = (0..ch_count)
            .map(|_| Vec::with_capacity(total_frames))
            .collect();
        stem_collectors.push((stem_name.clone(), out_idx, bufs));
    }

    let mut rendered = 0usize;
    while rendered < total_frames {
        let block_frames = DEFAULT_BLOCK_SIZE.min(total_frames - rendered);
        graph
            .process_block(block_frames)
            .map_err(map_runtime_error)?;

        append_slice_converted(
            &mut main_channels,
            target_channels,
            graph.main_output(),
            0,
            block_frames,
        );
        for (_, stem_idx, stem_bufs) in &mut stem_collectors {
            let slice = graph
                .output_by_index(*stem_idx)
                .expect("validated stem output index exists");
            append_slice_raw(stem_bufs, slice, 0, block_frames);
        }

        rendered += block_frames;
    }

    Ok((main_channels, stem_collectors))
}

/// Computes normalized phase correlation `r` between `head = [0..xfade)` and
/// `tail = [loop_frames..loop_frames + xfade)` and wraps `tail` onto `head` using
/// a correlation-blended constant-amplitude / equal-power law, then truncates to `loop_frames`.
fn apply_phase_coherent_splice(channels: &mut [Vec<f32>], loop_frames: usize, xfade_frames: usize) {
    if channels.is_empty() {
        return;
    }
    if xfade_frames == 0 {
        for ch in channels.iter_mut() {
            ch.truncate(loop_frames);
        }
        return;
    }

    let r = normalized_window_correlation(channels, 0, loop_frames, xfade_frames);
    let p = clamp(r, 0.0, 1.0);
    let inv_x = 1.0 / (xfade_frames as f64);

    for n in 0..xfade_frames {
        let u = (n as f64) * inv_x;
        let (w_tail, w_head) = blended_crossfade_weights(u, p);
        for ch in channels.iter_mut() {
            let head = f64::from(ch[n]);
            let tail = f64::from(ch[loop_frames + n]);
            ch[n] = (w_tail * tail + w_head * head) as f32;
        }
    }

    for ch in channels.iter_mut() {
        ch.truncate(loop_frames);
    }
}

/// Computes exact correlation-blended crossfade weights `(w_tail, w_head)` for normalized
/// progress `u in [0, 1]` and correlation blend factor `p = clamp(r, 0.0, 1.0)`:
/// - `p = 1.0`: raised-cosine constant-amplitude law (`w_tail + w_head == 1.0`)
/// - `p = 0.0`: equal-power cosine/sine law (`w_tail^2 + w_head^2 == 1.0`)
/// - `0 < p < 1`: interpolated and renormalized to exact constant expected power
///   `w_tail^2 + w_head^2 + 2*p*w_tail*w_head == 1.0`.
#[inline]
fn blended_crossfade_weights(u: f64, p: f64) -> (f64, f64) {
    let w_tail_amp = 0.5 * (1.0 + cos(PI * u));
    let w_head_amp = 0.5 * (1.0 - cos(PI * u));
    let w_tail_pow = cos(FRAC_PI_2 * u);
    let w_head_pow = sin(FRAC_PI_2 * u);

    let wt_raw = lerp(w_tail_pow, w_tail_amp, p);
    let wh_raw = lerp(w_head_pow, w_head_amp, p);
    let power = wt_raw * wt_raw + wh_raw * wh_raw + 2.0 * p * wt_raw * wh_raw;
    let norm = sqrt(if power > 1.0e-30 { power } else { 1.0e-30 });
    (wt_raw / norm, wh_raw / norm)
}

/// Computes the exact `f64` normalized dot product between `[offset_a..offset_a+len)`
/// and `[offset_b..offset_b+len)` across all channels.
fn normalized_window_correlation(
    channels: &[Vec<f32>],
    offset_a: usize,
    offset_b: usize,
    len: usize,
) -> f64 {
    let mut dot = 0.0f64;
    let mut energy_a = 0.0f64;
    let mut energy_b = 0.0f64;

    for ch in channels {
        let a = &ch[offset_a..offset_a + len];
        let b = &ch[offset_b..offset_b + len];
        for (&va, &vb) in a.iter().zip(b.iter()) {
            let fa = f64::from(va);
            let fb = f64::from(vb);
            dot += fa * fb;
            energy_a += fa * fa;
            energy_b += fb * fb;
        }
    }

    if energy_a <= 1.0e-24 || energy_b <= 1.0e-24 || !dot.is_finite() {
        return 0.0;
    }
    clamp(dot / sqrt(energy_a * energy_b), -1.0, 1.0)
}

/// Returns `(pre_pad, search_span)` fitting strictly inside `max_steady_frames - core_frames`.
fn calm_seam_search_budget(
    core_frames: usize,
    max_steady_frames: usize,
    desired_search: usize,
) -> (usize, usize) {
    let headroom = max_steady_frames.saturating_sub(core_frames);
    let min_pre = CALM_SEAM_HALF_WIN + 2; // need i-2 for 2nd finite difference across [s0-16..s0+16)
    if headroom <= min_pre + 1 {
        return (0, 0);
    }
    let search_span = desired_search.min(headroom - min_pre);
    (min_pre, search_span)
}

/// Selects the steady-state start offset `s0 in pre_pad .. pre_pad + search_span` with
/// minimum 32-sample 2nd-finite-difference energy centered on `s0`, ensuring the loop wrap
/// seam lands on a smooth low-curvature trough rather than a blade-slap impulse or sawtooth reset.
fn find_calm_loop_start(channels: &[Vec<f32>], pre_pad: usize, search_span: usize) -> usize {
    if channels.is_empty() || search_span == 0 {
        return 0;
    }
    let total_len = channels[0].len();
    let max_center = pre_pad + search_span - 1;
    if pre_pad < CALM_SEAM_HALF_WIN + 2 || max_center + CALM_SEAM_HALF_WIN > total_len {
        return 0;
    }

    let win_len = 2 * CALM_SEAM_HALF_WIN;
    let d2_start = pre_pad - CALM_SEAM_HALF_WIN;
    let d2_end = max_center + CALM_SEAM_HALF_WIN; // exclusive
    let d2_len = d2_end - d2_start;
    let inv_c = 1.0 / (channels.len() as f64);

    let mut d2_sq = Vec::with_capacity(d2_len);
    for idx in d2_start..d2_end {
        let mut sum_sq = 0.0f64;
        for ch in channels {
            let x0 = f64::from(ch[idx]);
            let x1 = f64::from(ch[idx - 1]);
            let x2 = f64::from(ch[idx - 2]);
            let d2 = x0 - 2.0 * x1 + x2;
            sum_sq += d2 * d2;
        }
        d2_sq.push(sum_sq * inv_c);
    }

    let mut win_sum: f64 = d2_sq[..win_len].iter().copied().sum();
    let mut best_k = 0usize;
    let mut best_sum = win_sum;

    for k in 1..search_span {
        if k.is_multiple_of(win_len) {
            win_sum = d2_sq[k..k + win_len].iter().copied().sum();
        } else {
            win_sum += d2_sq[k + win_len - 1] - d2_sq[k - 1];
            if win_sum < 0.0 {
                win_sum = 0.0;
            }
        }
        if win_sum < best_sum {
            best_sum = win_sum;
            best_k = k;
        }
    }

    pre_pad + best_k
}

fn shift_channels_left(channels: &mut [Vec<f32>], offset: usize, keep_len: usize) {
    for ch in channels.iter_mut() {
        ch.copy_within(offset..offset + keep_len, 0);
        ch.truncate(keep_len);
    }
}

/// Computes exact `f64` zero-mean (Pearson) normalized correlation between
/// `[offset_a..offset_a+len)` and `[offset_b..offset_b+len)` across all channels.
fn normalized_ac_window_correlation(
    channels: &[Vec<f32>],
    offset_a: usize,
    offset_b: usize,
    len: usize,
) -> f64 {
    if len == 0 {
        return 0.0;
    }
    let inv_len = 1.0 / (len as f64);
    let mut dot = 0.0f64;
    let mut var_a = 0.0f64;
    let mut var_b = 0.0f64;

    for ch in channels {
        let a = &ch[offset_a..offset_a + len];
        let b = &ch[offset_b..offset_b + len];
        let mean_a: f64 = a.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_len;
        let mean_b: f64 = b.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_len;
        for (&va, &vb) in a.iter().zip(b.iter()) {
            let da = f64::from(va) - mean_a;
            let db = f64::from(vb) - mean_b;
            dot += da * db;
            var_a += da * da;
            var_b += db * db;
        }
    }

    if var_a <= 1.0e-24 || var_b <= 1.0e-24 || !dot.is_finite() {
        return 0.0;
    }
    clamp(dot / sqrt(var_a * var_b), -1.0, 1.0)
}

/// Deterministic $O(N \log N)$ autocorrelation lag search across `min_lag..=max_lag`
/// starting from `base_offset`, using pure-Rust radix-2 FFT (`physfx_core::math`) and
/// zero-mean (Pearson) normalization so DC offsets / sub-20 Hz drift cannot cause false
/// periodic locks, returning `(best_lag, exact_correlation)`.
fn find_best_autocorrelation_lag(
    channels: &[Vec<f32>],
    base_offset: usize,
    window_len: usize,
    min_lag: usize,
    max_lag: usize,
    target_frames: usize,
) -> Option<(usize, f64)> {
    if channels.is_empty() || window_len == 0 || min_lag > max_lag {
        return None;
    }

    let num_lags = max_lag - min_lag + 1;
    let search_len = (max_lag - min_lag) + window_len;
    let search_start = base_offset + min_lag;
    let inv_w = 1.0 / (window_len as f64);

    // Precompute per-channel head means and total AC head variance.
    let mut head_means = Vec::with_capacity(channels.len());
    let mut head_var = 0.0f64;
    for ch in channels {
        if ch.len() < base_offset + max_lag + window_len {
            return None;
        }
        let mean_a: f64 = ch[base_offset..base_offset + window_len]
            .iter()
            .map(|&s| f64::from(s))
            .sum::<f64>()
            * inv_w;
        head_means.push(mean_a);
        for &s in &ch[base_offset..base_offset + window_len] {
            let da = f64::from(s) - mean_a;
            head_var += da * da;
        }
    }
    if !head_var.is_finite() || head_var <= 1.0e-24 {
        return None;
    }

    // Per-lag AC tail variance: sum_c (sum b_c^2 - (sum b_c)^2 / W), computed with
    // periodic-recompute sliding sums so float drift never accumulates.
    let mut tail_vars = vec![0.0f64; num_lags];
    for ch in channels {
        let seg = &ch[search_start..search_start + search_len];
        let mut sum_v = 0.0f64;
        let mut sum_sq = 0.0f64;
        for &s in &seg[..window_len] {
            let v = f64::from(s);
            sum_v += v;
            sum_sq += v * v;
        }
        tail_vars[0] += (sum_sq - (sum_v * sum_v) * inv_w).max(0.0);

        for k in 1..num_lags {
            if k.is_multiple_of(window_len) {
                sum_v = 0.0;
                sum_sq = 0.0;
                for &s in &seg[k..k + window_len] {
                    let v = f64::from(s);
                    sum_v += v;
                    sum_sq += v * v;
                }
            } else {
                let add_v = f64::from(seg[k + window_len - 1]);
                let sub_v = f64::from(seg[k - 1]);
                sum_v += add_v - sub_v;
                sum_sq += add_v * add_v - sub_v * sub_v;
                if sum_sq < 0.0 {
                    sum_sq = 0.0;
                }
            }
            tail_vars[k] += (sum_sq - (sum_v * sum_v) * inv_w).max(0.0);
        }
    }

    // Compute exact linear AC cross-correlation sum_c sum_{n=0}^{W-1} (a_c[n]-mean_a_c) * b_c[k+n]
    // for all `k in 0..num_lags` using pure-Rust radix-2 FFT (`n_fft >= search_len` guarantees
    // zero circular wrap-around for every `0 <= k < num_lags`). Since sum(a'_c) == 0,
    // subtracting mean_b_c cancels identically!
    let n_fft = search_len.next_power_of_two().max(4);
    let twiddles = FftTwiddles::new(n_fft);
    let mut dots = vec![0.0f64; num_lags];
    let mut a_re = vec![0.0f64; n_fft];
    let mut a_im = vec![0.0f64; n_fft];
    let mut b_re = vec![0.0f64; n_fft];
    let mut b_im = vec![0.0f64; n_fft];

    for (ch, &mean_a) in channels.iter().zip(head_means.iter()) {
        a_re.fill(0.0);
        a_im.fill(0.0);
        b_re.fill(0.0);
        b_im.fill(0.0);

        for (dst, &s) in a_re[..window_len]
            .iter_mut()
            .zip(ch[base_offset..base_offset + window_len].iter())
        {
            *dst = f64::from(s) - mean_a;
        }
        for (dst, &s) in b_re[..search_len]
            .iter_mut()
            .zip(ch[search_start..search_start + search_len].iter())
        {
            *dst = f64::from(s);
        }

        fft_radix2(&mut a_re, &mut a_im, &twiddles, false);
        fft_radix2(&mut b_re, &mut b_im, &twiddles, false);

        // C[m] = conj(A[m]) * B[m] -> IFFT(C)[k] = sum_n a'[n] * b[(n + k) mod N]
        for m in 0..n_fft {
            let ar = a_re[m];
            let ai = a_im[m];
            let br = b_re[m];
            let bi = b_im[m];
            a_re[m] = ar * br + ai * bi;
            a_im[m] = ar * bi - ai * br;
        }

        fft_radix2(&mut a_re, &mut a_im, &twiddles, true);

        for (dst, &val) in dots.iter_mut().zip(a_re[..num_lags].iter()) {
            *dst += val;
        }
    }

    let target_f64 = (target_frames.max(1)) as f64;
    let mut best_lag = target_frames.clamp(min_lag, max_lag);
    let mut best_score = f64::NEG_INFINITY;

    for (k, (&dot, &tail_var)) in dots.iter().zip(tail_vars.iter()).enumerate() {
        let lag = min_lag + k;
        let corr = if tail_var > 1.0e-24 {
            clamp(dot / sqrt(head_var * tail_var), -1.0, 1.0)
        } else {
            0.0
        };
        let rel_dist = ((lag as f64) - target_f64) / target_f64;
        let score = corr - AUTOCORR_PROXIMITY_WEIGHT * rel_dist * rel_dist;

        let is_better = if score > best_score + 1.0e-12 {
            true
        } else if (score - best_score) >= -1.0e-12 {
            let cur_dist = lag.abs_diff(target_frames);
            let best_dist = best_lag.abs_diff(target_frames);
            cur_dist < best_dist || (cur_dist == best_dist && lag < best_lag)
        } else {
            false
        };
        if is_better {
            best_score = score;
            best_lag = lag;
        }
    }

    // Re-verify exact AC correlation at `best_lag` via direct `f64` dot product.
    let exact_corr =
        normalized_ac_window_correlation(channels, base_offset, base_offset + best_lag, window_len);
    Some((best_lag, exact_corr))
}

struct FftTwiddles {
    cos: Vec<f64>,
    sin: Vec<f64>,
}

impl FftTwiddles {
    fn new(n: usize) -> Self {
        let half = n / 2;
        let mut cos_tbl = Vec::with_capacity(half);
        let mut sin_tbl = Vec::with_capacity(half);
        let step = TAU / (n as f64);
        for k in 0..half {
            let angle = step * (k as f64);
            cos_tbl.push(cos(angle));
            sin_tbl.push(sin(angle));
        }
        Self {
            cos: cos_tbl,
            sin: sin_tbl,
        }
    }
}

/// Deterministic in-place radix-2 Cooley-Tukey FFT using pure-Rust `physfx_core::math`.
fn fft_radix2(re: &mut [f64], im: &mut [f64], twiddles: &FftTwiddles, inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let stride = n / len;
        let mut start = 0usize;
        while start < n {
            for k in 0..half {
                let tw_idx = k * stride;
                let wr = twiddles.cos[tw_idx];
                let wi = if inverse {
                    twiddles.sin[tw_idx]
                } else {
                    -twiddles.sin[tw_idx]
                };

                let u = start + k;
                let v = u + half;
                let tr = wr * re[v] - wi * im[v];
                let ti = wr * im[v] + wi * re[v];

                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
            }
            start += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r *= inv_n;
            *i *= inv_n;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use physfx_core::math::fabs;

    #[test]
    fn midi_note_and_pitch_fraction_matches_standard_tuning() {
        assert_eq!(midi_note_and_pitch_fraction_from_hz(None), (60, 0));
        assert_eq!(midi_note_and_pitch_fraction_from_hz(Some(0.0)), (60, 0));
        assert_eq!(midi_note_and_pitch_fraction_from_hz(Some(-100.0)), (60, 0));
        assert_eq!(midi_note_and_pitch_fraction_from_hz(Some(440.0)), (69, 0));
        assert_eq!(midi_note_and_pitch_fraction_from_hz(Some(110.0)), (45, 0));
        assert_eq!(midi_note_and_pitch_fraction_from_hz(Some(880.0)), (81, 0));

        // 120 Hz -> ~46.506370585 MIDI notes (~50.64 cents above note 46)
        let (note, frac) = midi_note_and_pitch_fraction_from_hz(Some(120.0));
        assert_eq!(note, 46);
        let cents = (frac as f64) / MIDI_PITCH_FRACTION_SCALE * 100.0;
        assert!(
            fabs(cents - 50.6370585) < 0.01,
            "expected ~50.637 cents, got {cents}"
        );
    }

    #[test]
    fn blended_crossfade_weights_preserve_constant_power_across_correlation_range() {
        for p in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let (wt0, wh0) = blended_crossfade_weights(0.0, p);
            assert!(fabs(wt0 - 1.0) < 1.0e-12 && fabs(wh0) < 1.0e-12);
            let (wt1, wh1) = blended_crossfade_weights(1.0, p);
            assert!(fabs(wt1) < 1.0e-12 && fabs(wh1 - 1.0) < 1.0e-12);

            for k in 0..=100 {
                let u = (k as f64) / 100.0;
                let (wt, wh) = blended_crossfade_weights(u, p);
                let expected_power = wt * wt + wh * wh + 2.0 * p * wt * wh;
                assert!(
                    fabs(expected_power - 1.0) < 1.0e-12,
                    "p={p}, u={u}: expected unit power, got {expected_power}"
                );
            }
        }

        // Exact raised-cosine at p=1.0 and equal-power at p=0.0 at midpoint u=0.5.
        let (wt_coh, wh_coh) = blended_crossfade_weights(0.5, 1.0);
        assert!(fabs(wt_coh - 0.5) < 1.0e-12 && fabs(wh_coh - 0.5) < 1.0e-12);
        let (wt_inc, wh_inc) = blended_crossfade_weights(0.5, 0.0);
        let inv_sqrt2 = physfx_core::math::FRAC_1_SQRT_2;
        assert!(fabs(wt_inc - inv_sqrt2) < 1.0e-12 && fabs(wh_inc - inv_sqrt2) < 1.0e-12);
    }

    #[test]
    fn fft_autocorrelation_matches_brute_force_and_snaps_exact_period() {
        // 120 Hz harmonic signal at 48 kHz (exact period = 400 samples).
        let sr = 48_000.0;
        let len = 6000usize;
        let mut ch = Vec::with_capacity(len);
        for i in 0..len {
            let t = (i as f64) / sr;
            let v = 0.6 * sin(TAU * 120.0 * t) + 0.3 * sin(TAU * 240.0 * t + 0.4);
            ch.push(v as f32);
        }
        let channels = vec![ch];

        // Target 3050 samples (not a multiple of 400) -> nearest multiple is 3200 (8 cycles).
        let (best_lag, corr) =
            find_best_autocorrelation_lag(&channels, 0, 600, 2600, 3500, 3050).expect("lag found");
        assert_eq!(best_lag, 3200, "expected exact cycle multiple 3200");
        assert!(corr > 0.9999, "expected near-unity correlation, got {corr}");
    }
}
