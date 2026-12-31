//! Single-patch render orchestrator, exact PDC latency drain, multi-stem capture,
//! telemetry generation, and RIFF/WAV output writer.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use physfx_analysis::{AnalyzeOptions, PlotOptions, TelemetryReport};
use physfx_core::math::{FRAC_1_SQRT_2, clamp, db_to_lin, round, spl_to_pa};
use physfx_core::node::DspError;
use physfx_core::signal::{
    AudioSlice, ChannelCount, DEFAULT_BLOCK_SIZE, PortDirection, SampleRate, SignalDomain,
};
use physfx_fx::mastering::{GAME_FEEL_MASTER_DESCRIPTOR, GameFeelMasterParams};
use physfx_fx::propagation::{
    ATMOSPHERIC_PROPAGATION_DESCRIPTOR, AtmosphericPropagationParams, compute_arrival_delay_s,
};
use physfx_graph::{
    BitDepth, CompileOptions, GraphError, NodeRegistry, Patch, PostProcessConfig, RuntimeError,
    ValidatedPatch, escape_json_pointer, suggest_nearest,
};
use physfx_io::{
    BextMetadata, CueMarker, IoError, LoopRegion, WavBitDepth, WavWriteOptions, sha256_hex,
};
use serde::{Deserialize, Serialize};

use crate::post_process::{
    ProcessedAudio, apply_linear_gain, apply_post_process, apply_tail_fade_out, find_peak_sample,
};
use crate::validate::check_resource_limits;
use crate::{EngineError, RenderRequest};

/// Deterministic salt mixed with `patch.render.seed` to derive WAV PCM16 TPDF dither seed.
pub(crate) const WAV_DITHER_SEED_SALT: u64 = 0x517c_c1b7_2722_0a95;

/// Complete in-memory result of rendering a single patch.
#[derive(Clone, Debug)]
pub struct RenderOutput {
    pub main: ProcessedAudio,
    pub stems: BTreeMap<String, Vec<Vec<f32>>>,
    pub sample_rate: SampleRate,
    pub bit_depth: BitDepth,
    pub pdc_total_latency_samples: usize,
    pub render_time_ms: f64,
    pub patch_sha256: String,
    pub seed: u64,
    pub resolved_macros: BTreeMap<String, f64>,
    pub resolved_jitter_values: BTreeMap<String, f64>,
    pub physical_arrival_delay_s: Option<f64>,
    pub telemetry: Option<TelemetryReport>,
}

/// File paths written to disk by [`write_render_outputs`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrittenRenderFiles {
    pub main_path: PathBuf,
    pub stem_paths: BTreeMap<String, PathBuf>,
}

/// Renders a [`Patch`] using the default built-in [`NodeRegistry`].
pub fn render_patch(
    patch: &Patch,
    raw_source: Option<&[u8]>,
    req: &RenderRequest,
) -> Result<RenderOutput, EngineError> {
    let registry = physfx_graph::default_registry();
    render_patch_with_registry(patch, raw_source, &registry, req)
}

/// Renders a [`Patch`] against an explicit [`NodeRegistry`] with exact PDC latency drain,
/// offline post-processing, requested stem extraction, and optional acoustic telemetry.
pub fn render_patch_with_registry(
    patch: &Patch,
    raw_source: Option<&[u8]>,
    registry: &NodeRegistry,
    req: &RenderRequest,
) -> Result<RenderOutput, EngineError> {
    // 1. Enforce ResourceLimits before validation/compilation.
    check_resource_limits(patch, &req.limits)?;

    // 2. Validate patch, macro overrides, and DAG topology.
    let validated = physfx_graph::validate_patch(patch, registry, &req.macro_overrides)?;

    // 3. Validate requested stem names against `patch.outputs` (Exit Code 3 on unknown stem).
    let requested_stems = validate_requested_stems(patch, &req.stems)?;

    // 4. Compute deterministic patch SHA-256 hash.
    let patch_sha256 = compute_patch_sha256(patch, raw_source)?;

    render_validated_patch(
        patch,
        &validated,
        &requested_stems,
        patch_sha256,
        registry,
        req,
    )
}

/// Validates requested stem names against `patch.outputs` (returning Exit Code 3 with nearest
/// typo suggestion on any unknown stem) and deduplicates them in deterministic sorted order.
pub(crate) fn validate_requested_stems(
    patch: &Patch,
    stems: &[String],
) -> Result<BTreeSet<String>, EngineError> {
    let mut requested_stems: BTreeSet<String> = BTreeSet::new();
    for stem_name in stems {
        if !patch.outputs.contains_key(stem_name) {
            let suggestion = suggest_nearest(stem_name, patch.outputs.keys().map(String::as_str));
            return Err(EngineError::Graph(GraphError::SchemaValidation {
                json_pointer: format!("/outputs/{}", escape_json_pointer(stem_name)),
                message: format!("requested stem `{stem_name}` is not declared in patch outputs"),
                suggestion,
            }));
        }
        requested_stems.insert(stem_name.clone());
    }
    Ok(requested_stems)
}

/// Renders an already-validated [`Patch`] against an explicit [`NodeRegistry`], shared by
/// single renders and parallel `rayon` batch variation workers.
pub(crate) fn render_validated_patch(
    patch: &Patch,
    validated: &ValidatedPatch,
    requested_stems: &BTreeSet<String>,
    patch_sha256: String,
    registry: &NodeRegistry,
    req: &RenderRequest,
) -> Result<RenderOutput, EngineError> {
    let start_instant = Instant::now();

    // 5. Compile graph with exact PDC latency alignment, seed override, and optional jitter.
    let compile_opts = CompileOptions {
        macro_overrides: req.macro_overrides.clone(),
        variation_index: req.variation_index,
        apply_jitter: req.apply_jitter,
        seed_override: req.seed_override,
        sample_rate_override: None,
        max_block_size: DEFAULT_BLOCK_SIZE,
    };
    let mut graph =
        physfx_graph::compile_validated_graph(patch, validated, registry, &compile_opts)?;

    let sample_rate = graph.sample_rate();
    let target_channels = graph.channels();
    let pdc_total_latency_samples = graph.total_pdc_latency_samples();
    let effective_seed = graph.effective_seed();
    let resolved_macros = graph.resolved_macros().clone();
    let resolved_jitter_values = graph.resolved_jitter_values().clone();
    let physical_arrival_delay_s =
        compute_physical_arrival_delay_s(patch, graph.resolved_node_params());

    // 6. Compute exact target frame count and PDC warmup-drain frame count.
    let target_frames_f64 = round(patch.render.duration_s * sample_rate.as_f64());
    if !target_frames_f64.is_finite()
        || target_frames_f64 < 0.0
        || target_frames_f64 > (usize::MAX as f64)
    {
        return Err(EngineError::ResourceLimit(
            "computed render frame count overflows platform limit".to_string(),
        ));
    }
    let target_frames = (target_frames_f64 as usize).max(1);
    let total_render_frames = target_frames
        .checked_add(pdc_total_latency_samples)
        .ok_or_else(|| {
            EngineError::ResourceLimit("render frame count + PDC latency overflow".to_string())
        })?;

    // 7. Pre-allocate planar output buffers for main and requested stems.
    let mut main_channels: Vec<Vec<f32>> = (0..target_channels.as_usize())
        .map(|_| Vec::with_capacity(target_frames))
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
            .map(|_| Vec::with_capacity(target_frames))
            .collect();
        stem_collectors.push((stem_name.clone(), out_idx, bufs));
    }

    // 8. Render `target_frames + pdc` frames in `DEFAULT_BLOCK_SIZE` chunks, discarding the first
    //    `pdc` latency-drain frames so sample 0 aligns precisely to `t = 0.0 s`.
    let mut rendered = 0usize;
    while rendered < total_render_frames {
        let block_frames = DEFAULT_BLOCK_SIZE.min(total_render_frames - rendered);

        graph
            .process_block(block_frames)
            .map_err(map_runtime_error)?;

        let block_start = rendered;
        let block_end = rendered + block_frames;

        if block_end > pdc_total_latency_samples {
            let keep_start = pdc_total_latency_samples.saturating_sub(block_start);
            let keep_end = block_frames;

            append_slice_converted(
                &mut main_channels,
                target_channels,
                graph.main_output(),
                keep_start,
                keep_end,
            );

            for (_, stem_idx, stem_bufs) in &mut stem_collectors {
                let slice = graph
                    .output_by_index(*stem_idx)
                    .expect("validated stem output index exists");
                append_slice_raw(stem_bufs, slice, keep_start, keep_end);
            }
        }

        rendered = block_end;
    }

    // 9. Apply offline post-processing strictly outside the DSP graph.
    let pp_cfg = patch
        .render
        .post_process
        .clone()
        .unwrap_or(PostProcessConfig {
            trim_leading_silence: false,
            auto_trim_tail_db: None,
            tail_fade_out_ms: None,
            normalize: None,
        });
    let main = apply_post_process(main_channels, sample_rate, &pp_cfg)?;

    // 10. Keep all requested stems sample-aligned with main's trim window, apply the same
    //     smooth half-cosine tail fade-out, and convert `PressurePa` stems to peak-safe `LineDbfs`.
    let mic_sensitivity_spl_db =
        resolve_reference_mic_sensitivity_spl_db(patch, graph.resolved_node_params());
    let ref_pa = spl_to_pa(mic_sensitivity_spl_db);
    let ceiling_db = pp_cfg
        .normalize
        .as_ref()
        .and_then(|n| n.true_peak_ceiling_dbtp)
        .unwrap_or(-1.0);
    let ceiling_lin = clamp(db_to_lin(ceiling_db), 1.0e-12, 1.0);

    let mut stems = BTreeMap::new();
    for (stem_name, _, stem_bufs) in stem_collectors {
        let mut aligned = if main.trim_start_sample == 0 && main.trim_end_sample == target_frames {
            stem_bufs
        } else {
            stem_bufs
                .into_iter()
                .map(|ch| ch[main.trim_start_sample..main.trim_end_sample].to_vec())
                .collect()
        };
        apply_tail_fade_out(&mut aligned, sample_rate, pp_cfg.tail_fade_out_ms);
        if resolve_output_domain(patch, registry, &stem_name) == Some(SignalDomain::PressurePa) {
            calibrate_pressure_stem(&mut aligned, ref_pa, ceiling_lin);
        }
        stems.insert(stem_name, aligned);
    }

    let render_time_ms = start_instant.elapsed().as_secs_f64() * 1000.0;

    // 11. Optional Section 7 acoustic telemetry.
    let telemetry = if req.analyze {
        let main_slices = main.as_slices();
        let analyze_opts = AnalyzeOptions {
            output_path: None,
            render_time_ms,
            pdc_total_latency_samples,
            trimmed_peak_time_ms: Some(main.trimmed_peak_time_s * 1000.0),
            physical_arrival_delay_s,
            measure_loop_seam: false,
        };
        Some(physfx_analysis::analyze_buffer(
            &main_slices,
            sample_rate,
            &analyze_opts,
        )?)
    } else {
        None
    };

    Ok(RenderOutput {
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
    })
}

/// Converts a schema [`BitDepth`] into a WAV container [`WavBitDepth`].
#[inline]
pub const fn to_wav_bit_depth(bit_depth: BitDepth) -> WavBitDepth {
    match bit_depth {
        BitDepth::Pcm16 => WavBitDepth::Pcm16,
        BitDepth::Pcm24 => WavBitDepth::Pcm24,
        BitDepth::F32 => WavBitDepth::F32,
    }
}

/// Derives a stem output path `<output_stem>_<stem_name>.<ext>` alongside `main_path`.
pub fn stem_output_path(main_path: &Path, stem_name: &str) -> PathBuf {
    let file_stem = main_path
        .file_stem()
        .map(|s| s.to_string_lossy())
        .unwrap_or(Cow::Borrowed("output"));
    let file_name = match main_path.extension() {
        Some(ext) => format!("{file_stem}_{stem_name}.{}", ext.to_string_lossy()),
        None => format!("{file_stem}_{stem_name}"),
    };
    match main_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(file_name),
        _ => PathBuf::from(file_name),
    }
}

/// Writes the rendered main WAV file and every requested stem WAV file with deterministic
/// `bext` and `cue ` (`"peak"`) metadata, updating `output.telemetry.output_path`.
pub fn write_render_outputs(
    patch: &Patch,
    output: &mut RenderOutput,
    output_path: &Path,
) -> Result<WrittenRenderFiles, EngineError> {
    write_render_outputs_with_loop(patch, output, output_path, None)
}

/// Shared WAV writer supporting optional `smpl` [`LoopRegion`] embedding on both main and stem WAVs.
pub(crate) fn write_render_outputs_with_loop(
    patch: &Patch,
    output: &mut RenderOutput,
    output_path: &Path,
    loop_region: Option<&LoopRegion>,
) -> Result<WrittenRenderFiles, EngineError> {
    let wav_bit_depth = to_wav_bit_depth(output.bit_depth);
    let dither_seed = output.seed ^ WAV_DITHER_SEED_SALT;

    let bext = BextMetadata {
        description: patch.meta.description.clone(),
        originator: "physfx".to_string(),
        originator_reference: patch.meta.name.clone(),
        patch_sha256: output.patch_sha256.clone(),
        seed: output.seed,
    };

    let main_frames = output.main.frames();
    let main_peak_sample = compute_peak_sample_offset(
        output.main.trimmed_peak_time_s,
        output.sample_rate,
        main_frames,
    )?;
    let main_channels = channel_count_from_len(output.main.channel_count())?;

    let main_opts = WavWriteOptions {
        sample_rate: output.sample_rate,
        channels: main_channels,
        bit_depth: wav_bit_depth,
        loop_region: loop_region.cloned(),
        cue_markers: vec![CueMarker {
            id: 1,
            sample_offset: main_peak_sample,
            label: "peak".to_string(),
        }],
        bext: Some(bext.clone()),
    };

    let main_slices = output.main.as_slices();
    physfx_io::write_wav_file(output_path, &main_slices, &main_opts, dither_seed)?;

    let mut stem_paths = BTreeMap::new();
    for (stem_name, stem_bufs) in &output.stems {
        let stem_path = stem_output_path(output_path, stem_name);
        let stem_channels = channel_count_from_len(stem_bufs.len())?;
        let stem_frames = stem_bufs.first().map_or(0, Vec::len);
        let (stem_peak_idx, _) = find_peak_sample(stem_bufs);
        let stem_peak_sample = u32::try_from(stem_peak_idx.min(stem_frames.saturating_sub(1)))
            .map_err(|_| {
                EngineError::Io(IoError::InvalidInput(
                    "cue marker peak sample offset exceeds WAV u32 limit".to_string(),
                ))
            })?;

        let stem_opts = WavWriteOptions {
            sample_rate: output.sample_rate,
            channels: stem_channels,
            bit_depth: wav_bit_depth,
            loop_region: loop_region.cloned(),
            cue_markers: vec![CueMarker {
                id: 1,
                sample_offset: stem_peak_sample,
                label: "peak".to_string(),
            }],
            bext: Some(bext.clone()),
        };

        let stem_slices: Vec<&[f32]> = stem_bufs.iter().map(Vec::as_slice).collect();
        physfx_io::write_wav_file(&stem_path, &stem_slices, &stem_opts, dither_seed)?;
        stem_paths.insert(stem_name.clone(), stem_path);
    }

    if let Some(telemetry) = output.telemetry.as_mut() {
        telemetry.output_path = Some(output_path.to_string_lossy().into_owned());
    }

    Ok(WrittenRenderFiles {
        main_path: output_path.to_path_buf(),
        stem_paths,
    })
}

/// Renders a deterministic waveform + log-frequency spectrogram PNG in memory for a
/// completed [`RenderOutput`] using explicit [`PlotOptions`] (used by `physfx mcp` image payloads).
pub fn render_plot_png_bytes(
    output: &RenderOutput,
    options: &PlotOptions,
) -> Result<Vec<u8>, EngineError> {
    let slices = output.main.as_slices();
    let bytes = physfx_analysis::render_spectrogram_png(&slices, output.sample_rate, options)?;
    Ok(bytes)
}

/// Renders and writes a deterministic waveform + log-frequency spectrogram PNG for a
/// completed [`RenderOutput`] using default [`PlotOptions`].
pub fn write_render_plot(output: &RenderOutput, path: &Path) -> Result<(), EngineError> {
    write_render_plot_with_options(output, path, &PlotOptions::default())
}

/// Renders and writes a deterministic waveform + log-frequency spectrogram PNG for a
/// completed [`RenderOutput`] using explicit [`PlotOptions`].
pub fn write_render_plot_with_options(
    output: &RenderOutput,
    path: &Path,
    options: &PlotOptions,
) -> Result<(), EngineError> {
    let slices = output.main.as_slices();
    physfx_analysis::write_spectrogram_png(path, &slices, output.sample_rate, options)?;
    Ok(())
}

pub(crate) fn resolve_output_domain(
    patch: &Patch,
    registry: &NodeRegistry,
    output_name: &str,
) -> Option<SignalDomain> {
    let endpoint = patch.outputs.get(output_name)?;
    let (node_id, port_name) = endpoint.split_once('.')?;
    let node = patch.nodes.get(node_id)?;
    let info = registry.schema_info(&node.node_type)?;
    info.descriptor
        .ports
        .iter()
        .find(|p| p.name == port_name && p.direction == PortDirection::Output)
        .map(|p| p.domain)
}

pub(crate) fn resolve_reference_mic_sensitivity_spl_db(
    patch: &Patch,
    resolved_node_params: &BTreeMap<String, BTreeMap<String, f64>>,
) -> f64 {
    let default_spl_db = GameFeelMasterParams::default().mic_sensitivity_spl_db;

    let main_master_id = patch
        .outputs
        .get("main")
        .and_then(|endpoint| endpoint.split_once('.'))
        .map(|(node_id, _)| node_id)
        .filter(|&node_id| {
            patch
                .nodes
                .get(node_id)
                .is_some_and(|n| n.node_type == GAME_FEEL_MASTER_DESCRIPTOR.type_name)
        });

    let master_node_id = main_master_id.or_else(|| {
        patch
            .nodes
            .iter()
            .find(|(_, inst)| inst.node_type == GAME_FEEL_MASTER_DESCRIPTOR.type_name)
            .map(|(node_id, _)| node_id.as_str())
    });

    let spl_db = master_node_id
        .and_then(|node_id| resolved_node_params.get(node_id))
        .and_then(|params| params.get("mic_sensitivity_spl_db"))
        .copied()
        .unwrap_or(default_spl_db);

    if spl_db.is_finite() {
        spl_db
    } else {
        default_spl_db
    }
}

/// Converts a calibrated `SignalDomain::PressurePa` stem buffer to `LineDbfs` using `1 / ref_pa`
/// and applies an attenuate-only peak-safe headroom guard against `ceiling_lin` so integer PCM
/// exports never hard-clip while naturally quieter stems retain their exact mic-calibrated level.
pub(crate) fn calibrate_pressure_stem(channels: &mut [Vec<f32>], ref_pa: f64, ceiling_lin: f64) {
    if channels.is_empty() || !ref_pa.is_finite() || ref_pa <= 0.0 {
        return;
    }

    let inv_ref_pa = 1.0 / ref_pa;
    let (_, max_pa) = find_peak_sample(channels);
    if !max_pa.is_finite() || max_pa == 0.0 {
        return;
    }

    let scaled_peak = max_pa * inv_ref_pa;
    let gain = if scaled_peak > ceiling_lin {
        ceiling_lin / max_pa
    } else {
        inv_ref_pa
    };
    apply_linear_gain(channels, gain);
}

pub(crate) fn compute_physical_arrival_delay_s(
    patch: &Patch,
    resolved_node_params: &BTreeMap<String, BTreeMap<String, f64>>,
) -> Option<f64> {
    let defaults = AtmosphericPropagationParams::default();
    let mut max_delay: Option<f64> = None;

    for (node_id, inst) in &patch.nodes {
        if inst.node_type != ATMOSPHERIC_PROPAGATION_DESCRIPTOR.type_name {
            continue;
        }
        let params = resolved_node_params.get(node_id);
        let distance_m = params
            .and_then(|p| p.get("distance_m"))
            .copied()
            .unwrap_or(defaults.distance_m);
        let source_height_m = params
            .and_then(|p| p.get("source_height_m"))
            .copied()
            .unwrap_or(defaults.source_height_m);
        let listener_height_m = params
            .and_then(|p| p.get("listener_height_m"))
            .copied()
            .unwrap_or(defaults.listener_height_m);
        let temp_c = params
            .and_then(|p| p.get("temp_c"))
            .copied()
            .unwrap_or(defaults.temp_c);

        let delay_s =
            compute_arrival_delay_s(distance_m, source_height_m, listener_height_m, temp_c);
        if delay_s.is_finite() {
            max_delay = Some(match max_delay {
                Some(prev) if prev >= delay_s => prev,
                _ => delay_s,
            });
        }
    }

    max_delay
}

pub(crate) fn compute_patch_sha256(
    patch: &Patch,
    raw_source: Option<&[u8]>,
) -> Result<String, EngineError> {
    match raw_source {
        Some(bytes) => Ok(sha256_hex(bytes)),
        None => {
            let canonical = serde_json::to_vec(patch).map_err(IoError::Serialize)?;
            Ok(sha256_hex(&canonical))
        }
    }
}

fn compute_peak_sample_offset(
    peak_time_s: f64,
    sample_rate: SampleRate,
    frames: usize,
) -> Result<u32, EngineError> {
    let max_offset = frames.saturating_sub(1);
    let raw = if peak_time_s.is_finite() && peak_time_s > 0.0 {
        round(peak_time_s * sample_rate.as_f64()) as usize
    } else {
        0
    };
    let clamped = raw.min(max_offset);
    u32::try_from(clamped).map_err(|_| {
        EngineError::Io(IoError::InvalidInput(
            "cue marker peak sample offset exceeds WAV u32 limit".to_string(),
        ))
    })
}

fn channel_count_from_len(len: usize) -> Result<ChannelCount, EngineError> {
    match len {
        1 => Ok(ChannelCount::Mono),
        2 => Ok(ChannelCount::Stereo),
        other => Err(EngineError::Io(IoError::InvalidInput(format!(
            "unsupported channel count {other}; WAV export supports 1 (mono) or 2 (stereo)"
        )))),
    }
}

pub(crate) fn append_slice_converted(
    dst: &mut [Vec<f32>],
    target_channels: ChannelCount,
    src: AudioSlice<'_>,
    start: usize,
    end: usize,
) {
    match (target_channels, src) {
        (ChannelCount::Mono, AudioSlice::Mono(l)) => {
            dst[0].extend_from_slice(&l[start..end]);
        }
        (ChannelCount::Stereo, AudioSlice::Stereo(l, r)) => {
            dst[0].extend_from_slice(&l[start..end]);
            dst[1].extend_from_slice(&r[start..end]);
        }
        (ChannelCount::Stereo, AudioSlice::Mono(l)) => {
            // Equal-power -3.01 dB center pan law (1 / sqrt(2)).
            let g = FRAC_1_SQRT_2 as f32;
            for &x in &l[start..end] {
                let v = x * g;
                dst[0].push(v);
                dst[1].push(v);
            }
        }
        (ChannelCount::Mono, AudioSlice::Stereo(l, r)) => {
            // Energy-preserving stereo-to-mono downmix: 0.5 * (L + R).
            for (&xl, &xr) in l[start..end].iter().zip(r[start..end].iter()) {
                dst[0].push(0.5 * (xl + xr));
            }
        }
    }
}

pub(crate) fn append_slice_raw(
    dst: &mut [Vec<f32>],
    src: AudioSlice<'_>,
    start: usize,
    end: usize,
) {
    match src {
        AudioSlice::Mono(l) => {
            dst[0].extend_from_slice(&l[start..end]);
        }
        AudioSlice::Stereo(l, r) => {
            dst[0].extend_from_slice(&l[start..end]);
            dst[1].extend_from_slice(&r[start..end]);
        }
    }
}

pub(crate) fn map_runtime_error(err: RuntimeError) -> EngineError {
    match err {
        RuntimeError::NumericalInstability {
            node_id,
            sample_index,
        } => EngineError::NumericalInstability {
            node_id,
            sample_index,
        },
        RuntimeError::Dsp { source, .. } => EngineError::Dsp(source),
        RuntimeError::BlockTooLarge { actual, max } => {
            EngineError::Dsp(DspError::BlockTooLarge { actual, max })
        }
        RuntimeError::ExpressionEval { node_id, source } => {
            EngineError::Graph(GraphError::Expression {
                json_pointer: format!("/nodes/{}", escape_json_pointer(&node_id)),
                message: source.to_string(),
            })
        }
        RuntimeError::InvalidMacroUpdate { slot, message } => {
            EngineError::Graph(GraphError::SchemaValidation {
                json_pointer: "/macros".to_string(),
                message: format!("invalid macro update for slot {slot}: {message}"),
                suggestion: None,
            })
        }
        RuntimeError::InvalidParamUpdate { handle, message } => {
            EngineError::Graph(GraphError::SchemaValidation {
                json_pointer: "/nodes".to_string(),
                message: format!("invalid node param update for handle {handle}: {message}"),
                suggestion: None,
            })
        }
        RuntimeError::InvalidNodeIndex { node_index } => EngineError::Graph(
            GraphError::Topology(format!("invalid node index {node_index}")),
        ),
        RuntimeError::InvalidEventPayload { message } => {
            EngineError::Graph(GraphError::SchemaValidation {
                json_pointer: "/events".to_string(),
                message,
                suggestion: None,
            })
        }
        RuntimeError::EventQueueFull {
            node_index,
            capacity,
        } => EngineError::ResourceLimit(format!(
            "live event queue full for node index {node_index} (capacity {capacity})"
        )),
    }
}
