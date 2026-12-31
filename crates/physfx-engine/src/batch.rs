//! Parallel batch variation and phase-aligned RTPC sweep orchestrator (`rayon`) with
//! deterministic `manifest.json` export.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use physfx_analysis::AnalyzeOptions;
use physfx_core::math::{fabs, round};
use physfx_graph::{GraphError, NodeRegistry, Patch, escape_json_pointer, suggest_nearest};
use physfx_io::{IoError, LoopRegion, ManifestEntry};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::loop_render::{LoopRequest, render_loop_validated, validate_loop_params_and_limits};
use crate::post_process::find_peak_sample;
use crate::render::{
    RenderOutput, compute_patch_sha256, render_validated_patch, validate_requested_stems,
    write_render_outputs, write_render_outputs_with_loop,
};
use crate::validate::check_resource_limits;
use crate::{EngineError, ExecutionControl, RenderRequest, ResourceLimits};

/// A single RTPC sweep axis over a declared patch macro (`--sweep param=v1,v2,...`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SweepAxis {
    pub param: String,
    pub values: Vec<f64>,
}

/// Seamless loop configuration for phase-aligned RTPC loop sweeps (`--sweep ... --loop`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoopSweepConfig {
    pub duration_s: f64,
    pub warmup_s: f64,
    pub crossfade_ms: f64,
    pub snap_cycles: bool,
}

impl Default for LoopSweepConfig {
    fn default() -> Self {
        Self {
            duration_s: 4.0,
            warmup_s: 1.0,
            crossfade_ms: 60.0,
            snap_cycles: true,
        }
    }
}

/// Request contract for parallel batch variation rendering or RTPC sweeps (`physfx batch`).
#[derive(Clone, Debug)]
pub struct BatchRequest {
    pub count: u32,
    pub seed_override: Option<u64>,
    pub macro_overrides: BTreeMap<String, f64>,
    pub stems: Vec<String>,
    pub write_manifest: bool,
    pub sweep: Vec<SweepAxis>,
    pub loop_mode: Option<LoopSweepConfig>,
    pub limits: ResourceLimits,
}

impl Default for BatchRequest {
    fn default() -> Self {
        Self {
            count: 4,
            seed_override: None,
            macro_overrides: BTreeMap::new(),
            stems: Vec::new(),
            write_manifest: false,
            sweep: Vec::new(),
            loop_mode: None,
            limits: ResourceLimits::default(),
        }
    }
}

/// Deterministic summary for a single rendered variation or RTPC sweep point within a [`BatchReport`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatchVariationSummary {
    pub variation_index: u32,
    pub seed: u64,
    pub main_file: String,
    pub stem_files: BTreeMap<String, String>,
    pub duration_s: f64,
    pub render_time_ms: f64,
    pub resolved_macros: BTreeMap<String, f64>,
    pub resolved_jitter_values: BTreeMap<String, f64>,
    pub original_peak_time_s: f64,
    pub trimmed_peak_time_s: f64,
    pub physical_arrival_delay_s: Option<f64>,
    pub momentary_max_lufs: Option<f64>,
    pub integrated_lufs: Option<f64>,
    pub fundamental_hz: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_region: Option<LoopRegion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_seam_click_db: Option<f64>,
}

/// Structured report returned by [`render_batch`] and [`render_batch_with_registry`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatchReport {
    pub status: String,
    pub out_dir: String,
    pub count: u32,
    pub seed: u64,
    pub patch_sha256: String,
    pub manifest_path: Option<String>,
    pub variations: Vec<BatchVariationSummary>,
    pub entries: Vec<ManifestEntry>,
}

struct StemAnalysisSummary {
    original_peak_time_s: f64,
    trimmed_peak_time_s: f64,
    momentary_max_lufs: Option<f64>,
    integrated_lufs: Option<f64>,
    fundamental_hz: Option<f64>,
}

struct LoopWorkMeta {
    loop_region: LoopRegion,
    fundamental_hz: Option<f64>,
    loop_seam_click_db: Option<f64>,
}

struct VariationWorkOutput {
    output: RenderOutput,
    stem_metrics: BTreeMap<String, StemAnalysisSummary>,
    loop_meta: Option<LoopWorkMeta>,
}

/// Converts a patch name into a safe, portable filename stem component (`[A-Za-z0-9_-]`),
/// preventing path separators or traversal sequences.
pub fn sanitize_filename_stem(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_underscore = false;

    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' {
            out.push(ch);
            prev_underscore = false;
        } else if !prev_underscore && !out.is_empty() {
            out.push('_');
            prev_underscore = true;
        }
    }

    while out.ends_with('_') || out.ends_with('-') {
        out.pop();
    }
    while out.starts_with('-') {
        out.remove(0);
    }

    if out.is_empty() {
        "patch".to_string()
    } else {
        out
    }
}

/// Formats a finite sweep value into a portable, dot-free, collision-safe filename token.
fn format_sweep_value_token(value: f64) -> String {
    let v = if value == 0.0 { 0.0 } else { value };
    let rounded = round(v);
    if fabs(v - rounded) < 1.0e-9 && fabs(rounded) < 1.0e15 {
        return format!("{}", rounded as i64);
    }
    let formatted = format!("{v:.6}");
    let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
    trimmed.replace('.', "p")
}

/// Renders `req.count` deterministic variations (or an RTPC parameter sweep when `!req.sweep.is_empty()`)
/// in parallel (`rayon`) using the default built-in [`NodeRegistry`], writing WAV files (and optional
/// `manifest.json`) into `out_dir`.
pub fn render_batch(
    patch: &Patch,
    raw_source: Option<&[u8]>,
    out_dir: &Path,
    req: &BatchRequest,
) -> Result<BatchReport, EngineError> {
    let registry = physfx_graph::default_registry();
    render_batch_with_registry(patch, raw_source, &registry, out_dir, req)
}

/// Renders `req.count` deterministic variations (or an RTPC parameter sweep when `!req.sweep.is_empty()`)
/// in parallel (`rayon`) against an explicit [`NodeRegistry`], writing deterministic WAV files
/// (with `bext`, `cue ` peak markers, and `smpl` loop chunks when `loop_mode` is set) and optional
/// `manifest.json` into `out_dir`.
pub fn render_batch_with_registry(
    patch: &Patch,
    raw_source: Option<&[u8]>,
    registry: &NodeRegistry,
    out_dir: &Path,
    req: &BatchRequest,
) -> Result<BatchReport, EngineError> {
    render_batch_with_control(
        patch,
        raw_source,
        registry,
        out_dir,
        req,
        &ExecutionControl::default(),
    )
}

/// Same as [`render_batch_with_registry`], with cooperative cancellation and progress callbacks
/// (`ExecutionControl`) for long-running MCP or GUI invocations.
pub fn render_batch_with_control(
    patch: &Patch,
    raw_source: Option<&[u8]>,
    registry: &NodeRegistry,
    out_dir: &Path,
    req: &BatchRequest,
    control: &ExecutionControl,
) -> Result<BatchReport, EngineError> {
    if control.is_cancelled() {
        return Err(EngineError::Cancelled);
    }

    if !req.sweep.is_empty() {
        return render_sweep_with_control(patch, raw_source, registry, out_dir, req, control);
    }

    // 1. Validate batch count and resource limits before any heavy work or filesystem writes.
    if req.count == 0 {
        return Err(EngineError::Graph(GraphError::SchemaValidation {
            json_pointer: "/variations".to_string(),
            message: "batch count must be >= 1, got 0".to_string(),
            suggestion: None,
        }));
    }
    if req.count > req.limits.max_batch_count {
        return Err(EngineError::ResourceLimit(format!(
            "batch count ({}) exceeds maximum allowed limit ({})",
            req.count, req.limits.max_batch_count
        )));
    }
    if let Some(loop_cfg) = &req.loop_mode {
        validate_loop_params_and_limits(
            patch.render.sample_rate,
            loop_cfg.duration_s,
            loop_cfg.warmup_s,
            loop_cfg.crossfade_ms,
            &req.limits,
        )?;
    } else {
        check_resource_limits(patch, &req.limits)?;
    }

    // 2. Validate patch, macro overrides, DAG topology, and requested stems ONCE up front.
    let validated = physfx_graph::validate_patch(patch, registry, &req.macro_overrides)?;
    let mut requested_stems = validate_requested_stems(patch, &req.stems)?;
    // `"main"` is always written as the primary variation file; avoid duplicate manifest entries.
    requested_stems.remove("main");

    // 3. Compute deterministic patch SHA-256 hash and effective global seed once up front.
    let patch_sha256 = compute_patch_sha256(patch, raw_source)?;
    let effective_seed = req.seed_override.unwrap_or(patch.render.seed);

    let total_items = u64::from(req.count);
    let completed = AtomicU64::new(0);
    control.report(
        0,
        total_items,
        Some(format!("Starting batch render of {total_items} variations")),
    );

    // 4. Render variations 0..req.count in parallel with `rayon`.
    let mut rendered_results: Vec<(u32, Result<VariationWorkOutput, EngineError>)> = (0..req.count)
        .into_par_iter()
        .map(|variation_index| {
            if control.is_cancelled() {
                return (variation_index, Err(EngineError::Cancelled));
            }
            let res = render_single_variation(
                patch,
                &validated,
                &requested_stems,
                patch_sha256.clone(),
                registry,
                req,
                variation_index,
            );
            if res.is_ok() {
                let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
                control.report(
                    done,
                    total_items,
                    Some(format!("Rendered variation {done}/{total_items}")),
                );
            }
            (variation_index, res)
        })
        .collect();

    if control.is_cancelled() {
        return Err(EngineError::Cancelled);
    }

    // 5. Sort strictly by `variation_index` BEFORE checking errors or writing files so both
    //    error diagnostics and disk artifacts are 100% independent of rayon thread scheduling.
    rendered_results.sort_by_key(|(idx, _)| *idx);

    let mut variations_data = Vec::with_capacity(rendered_results.len());
    for (variation_index, res) in rendered_results {
        variations_data.push((variation_index, res?));
    }

    if control.is_cancelled() {
        return Err(EngineError::Cancelled);
    }

    // 6. Create output directory and write deterministic WAV files + manifest entries.
    std::fs::create_dir_all(out_dir).map_err(IoError::Io)?;

    let safe_name = sanitize_filename_stem(&patch.meta.name);
    let pad_width = req.count.to_string().len().max(3);

    let mut summaries = Vec::with_capacity(variations_data.len());
    let mut entries = Vec::with_capacity(variations_data.len() * (1 + requested_stems.len()));

    for (variation_index, work) in variations_data {
        let display_index = variation_index + 1;
        let main_file = format!("{safe_name}_v{display_index:0pad_width$}.wav");
        write_work_item_and_record(
            patch,
            out_dir,
            variation_index,
            main_file,
            work,
            &mut summaries,
            &mut entries,
        )?;
    }

    let manifest_path = if req.write_manifest {
        let path = out_dir.join("manifest.json");
        physfx_io::write_manifest(&path, &entries)?;
        Some(path.to_string_lossy().into_owned())
    } else {
        None
    };

    Ok(BatchReport {
        status: "ok".to_string(),
        out_dir: out_dir.to_string_lossy().into_owned(),
        count: req.count,
        seed: effective_seed,
        patch_sha256,
        manifest_path,
        variations: summaries,
        entries,
    })
}

/// Validates sweep axes, expands deterministic ordered Cartesian product, enforces
/// `max_batch_count`, renders all sweep points in parallel (`rayon`), and writes
/// deterministic WAVs + optional `manifest.json`.
fn render_sweep_with_control(
    patch: &Patch,
    raw_source: Option<&[u8]>,
    registry: &NodeRegistry,
    out_dir: &Path,
    req: &BatchRequest,
    control: &ExecutionControl,
) -> Result<BatchReport, EngineError> {
    if control.is_cancelled() {
        return Err(EngineError::Cancelled);
    }

    // 1. Validate every sweep axis against `patch.macros` (Exit 3 with Levenshtein typo hint).
    validate_sweep_axes(patch, &req.sweep)?;

    // 2. Enforce Cartesian product size <= `req.limits.max_batch_count` (Exit 6).
    let total_combinations = count_sweep_combinations(&req.sweep, req.limits.max_batch_count)?;

    // 3. Validate loop parameters / resource limits before heavy work or disk writes.
    if let Some(loop_cfg) = &req.loop_mode {
        validate_loop_params_and_limits(
            patch.render.sample_rate,
            loop_cfg.duration_s,
            loop_cfg.warmup_s,
            loop_cfg.crossfade_ms,
            &req.limits,
        )?;
    } else {
        check_resource_limits(patch, &req.limits)?;
    }

    // 4. Validate base patch, base macro overrides, and requested stems up front.
    let _base_validated = physfx_graph::validate_patch(patch, registry, &req.macro_overrides)?;
    let mut requested_stems = validate_requested_stems(patch, &req.stems)?;
    requested_stems.remove("main");

    let patch_sha256 = compute_patch_sha256(patch, raw_source)?;
    let effective_seed = req.seed_override.unwrap_or(patch.render.seed);

    // 5. Build deterministic ordered Cartesian product of sweep points.
    let combinations = build_sweep_cartesian_product(&req.sweep, total_combinations);

    let total_items = combinations.len() as u64;
    let completed = AtomicU64::new(0);
    control.report(
        0,
        total_items,
        Some(format!("Starting RTPC sweep of {total_items} points")),
    );

    // 6. Execute all sweep points in parallel via `rayon` (with `apply_jitter: false`).
    let mut rendered_results: Vec<(usize, Result<VariationWorkOutput, EngineError>)> = combinations
        .par_iter()
        .enumerate()
        .map(|(step_index, point)| {
            if control.is_cancelled() {
                return (step_index, Err(EngineError::Cancelled));
            }
            let res = render_single_sweep_point(
                patch,
                &requested_stems,
                patch_sha256.clone(),
                registry,
                req,
                point,
            );
            if res.is_ok() {
                let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
                control.report(
                    done,
                    total_items,
                    Some(format!("Rendered sweep point {done}/{total_items}")),
                );
            }
            (step_index, res)
        })
        .collect();

    if control.is_cancelled() {
        return Err(EngineError::Cancelled);
    }

    // 7. Sort strictly by `step_index` BEFORE checking errors or writing files for 100% determinism.
    rendered_results.sort_by_key(|(idx, _)| *idx);

    let mut steps_data = Vec::with_capacity(rendered_results.len());
    for (step_index, res) in rendered_results {
        steps_data.push((step_index, res?));
    }

    if control.is_cancelled() {
        return Err(EngineError::Cancelled);
    }

    // 8. Create output directory and write deterministic WAV files + manifest entries.
    std::fs::create_dir_all(out_dir).map_err(IoError::Io)?;

    let safe_name = sanitize_filename_stem(&patch.meta.name);
    let mut used_names: BTreeSet<String> = BTreeSet::new();
    let mut summaries = Vec::with_capacity(steps_data.len());
    let mut entries = Vec::with_capacity(steps_data.len() * (1 + requested_stems.len()));

    for (step_index, work) in steps_data {
        let base_stem = build_sweep_filename_stem(&safe_name, &combinations[step_index]);
        let unique_stem = if used_names.insert(base_stem.clone()) {
            base_stem
        } else {
            let disambiguated = format!("{base_stem}_s{step_index}");
            used_names.insert(disambiguated.clone());
            disambiguated
        };
        let main_file = format!("{unique_stem}.wav");

        write_work_item_and_record(
            patch,
            out_dir,
            step_index as u32,
            main_file,
            work,
            &mut summaries,
            &mut entries,
        )?;
    }

    let manifest_path = if req.write_manifest {
        let path = out_dir.join("manifest.json");
        physfx_io::write_manifest(&path, &entries)?;
        Some(path.to_string_lossy().into_owned())
    } else {
        None
    };

    Ok(BatchReport {
        status: "ok".to_string(),
        out_dir: out_dir.to_string_lossy().into_owned(),
        count: combinations.len() as u32,
        seed: effective_seed,
        patch_sha256,
        manifest_path,
        variations: summaries,
        entries,
    })
}

fn validate_sweep_axes(patch: &Patch, axes: &[SweepAxis]) -> Result<(), EngineError> {
    let mut seen_params: BTreeSet<&str> = BTreeSet::new();

    for (axis_idx, axis) in axes.iter().enumerate() {
        let Some(macro_spec) = patch.macros.get(&axis.param) else {
            let suggestion = suggest_nearest(&axis.param, patch.macros.keys().map(String::as_str));
            return Err(EngineError::Graph(GraphError::SchemaValidation {
                json_pointer: format!("/macros/{}", escape_json_pointer(&axis.param)),
                message: format!("unknown sweep macro `{}`", axis.param),
                suggestion,
            }));
        };

        if !seen_params.insert(axis.param.as_str()) {
            return Err(EngineError::Graph(GraphError::SchemaValidation {
                json_pointer: format!("/sweep/{axis_idx}/param"),
                message: format!("duplicate sweep axis for macro `{}`", axis.param),
                suggestion: None,
            }));
        }

        if axis.values.is_empty() {
            return Err(EngineError::Graph(GraphError::SchemaValidation {
                json_pointer: format!("/sweep/{axis_idx}/values"),
                message: format!(
                    "sweep axis `{}` must contain at least one value",
                    axis.param
                ),
                suggestion: None,
            }));
        }

        for (val_idx, &v) in axis.values.iter().enumerate() {
            if !v.is_finite() || v < macro_spec.min || v > macro_spec.max {
                return Err(EngineError::Graph(GraphError::SchemaValidation {
                    json_pointer: format!("/macros/{}", escape_json_pointer(&axis.param)),
                    message: format!(
                        "sweep value #{val_idx} ({v}) for macro `{}` is outside bounds [{}..={}]",
                        axis.param, macro_spec.min, macro_spec.max
                    ),
                    suggestion: None,
                }));
            }
        }
    }

    Ok(())
}

fn count_sweep_combinations(
    axes: &[SweepAxis],
    max_batch_count: u32,
) -> Result<usize, EngineError> {
    let cap = u64::from(max_batch_count);
    let mut total: u64 = 1;
    for axis in axes {
        let len = axis.values.len() as u64;
        total = match total.checked_mul(len) {
            Some(prod) if prod <= cap => prod,
            Some(prod) => {
                return Err(EngineError::ResourceLimit(format!(
                    "sweep produces {prod} combinations, exceeding maximum allowed limit ({max_batch_count})"
                )));
            }
            None => {
                return Err(EngineError::ResourceLimit(format!(
                    "sweep combination count overflows limit ({max_batch_count})"
                )));
            }
        };
    }
    Ok(total as usize)
}

fn build_sweep_cartesian_product(
    axes: &[SweepAxis],
    total_combinations: usize,
) -> Vec<Vec<(String, f64)>> {
    let mut combos: Vec<Vec<(String, f64)>> = Vec::with_capacity(total_combinations);
    combos.push(Vec::with_capacity(axes.len()));

    for axis in axes {
        let mut next = Vec::with_capacity(combos.len() * axis.values.len());
        for prefix in &combos {
            for &val in &axis.values {
                let mut row = prefix.clone();
                row.push((axis.param.clone(), val));
                next.push(row);
            }
        }
        combos = next;
    }

    combos
}

fn build_sweep_filename_stem(safe_patch_name: &str, point: &[(String, f64)]) -> String {
    let mut stem = String::from(safe_patch_name);
    for (param, val) in point {
        let safe_axis = sanitize_filename_stem(param);
        let val_token = format_sweep_value_token(*val);
        stem.push('_');
        stem.push_str(&safe_axis);
        stem.push('_');
        stem.push_str(&val_token);
    }
    stem
}

fn write_work_item_and_record(
    patch: &Patch,
    out_dir: &Path,
    variation_index: u32,
    main_file: String,
    mut work: VariationWorkOutput,
    summaries: &mut Vec<BatchVariationSummary>,
    entries: &mut Vec<ManifestEntry>,
) -> Result<(), EngineError> {
    let main_path = out_dir.join(&main_file);
    let loop_region_opt = work.loop_meta.as_ref().map(|m| m.loop_region.clone());

    let written = if let Some(loop_region) = loop_region_opt.as_ref() {
        write_render_outputs_with_loop(patch, &mut work.output, &main_path, Some(loop_region))?
    } else {
        write_render_outputs(patch, &mut work.output, &main_path)?
    };

    let mut manifest_resolved_macros = work.output.resolved_macros.clone();
    for (target, &val) in &work.output.resolved_jitter_values {
        manifest_resolved_macros.insert(target.clone(), val);
    }

    let telemetry = work
        .output
        .telemetry
        .as_ref()
        .expect("batch/sweep render always enables telemetry");
    let main_fundamental_hz = work
        .loop_meta
        .as_ref()
        .and_then(|m| m.fundamental_hz)
        .or(telemetry.spectral.fundamental_hz);
    let main_seam_click_db = work.loop_meta.as_ref().and_then(|m| m.loop_seam_click_db);

    entries.push(ManifestEntry {
        file: main_file.clone(),
        stem: "main".to_string(),
        variation_index,
        seed: work.output.seed,
        patch_sha256: work.output.patch_sha256.clone(),
        resolved_macros: manifest_resolved_macros.clone(),
        original_peak_time_s: work.output.main.original_peak_time_s,
        trimmed_peak_time_s: work.output.main.trimmed_peak_time_s,
        physical_arrival_delay_s: work.output.physical_arrival_delay_s,
        momentary_max_lufs: telemetry.loudness.momentary_max_lufs,
        integrated_lufs: telemetry.loudness.integrated_lufs,
        fundamental_hz: main_fundamental_hz,
        loop_region: loop_region_opt.clone(),
    });

    let mut stem_files = BTreeMap::new();
    for (stem_name, stem_path) in &written.stem_paths {
        let stem_file = stem_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| format!("{main_file}_{stem_name}.wav"));
        stem_files.insert(stem_name.clone(), stem_file.clone());

        let stem_metrics = work
            .stem_metrics
            .get(stem_name)
            .expect("stem analysis computed for every requested stem");

        entries.push(ManifestEntry {
            file: stem_file,
            stem: stem_name.clone(),
            variation_index,
            seed: work.output.seed,
            patch_sha256: work.output.patch_sha256.clone(),
            resolved_macros: manifest_resolved_macros.clone(),
            original_peak_time_s: stem_metrics.original_peak_time_s,
            trimmed_peak_time_s: stem_metrics.trimmed_peak_time_s,
            physical_arrival_delay_s: work.output.physical_arrival_delay_s,
            momentary_max_lufs: stem_metrics.momentary_max_lufs,
            integrated_lufs: stem_metrics.integrated_lufs,
            fundamental_hz: stem_metrics.fundamental_hz,
            loop_region: loop_region_opt.clone(),
        });
    }

    let duration_s = (work.output.main.frames() as f64) / work.output.sample_rate.as_f64();

    summaries.push(BatchVariationSummary {
        variation_index,
        seed: work.output.seed,
        main_file,
        stem_files,
        duration_s,
        render_time_ms: work.output.render_time_ms,
        resolved_macros: work.output.resolved_macros,
        resolved_jitter_values: work.output.resolved_jitter_values,
        original_peak_time_s: work.output.main.original_peak_time_s,
        trimmed_peak_time_s: work.output.main.trimmed_peak_time_s,
        physical_arrival_delay_s: work.output.physical_arrival_delay_s,
        momentary_max_lufs: telemetry.loudness.momentary_max_lufs,
        integrated_lufs: telemetry.loudness.integrated_lufs,
        fundamental_hz: main_fundamental_hz,
        loop_region: loop_region_opt,
        loop_seam_click_db: main_seam_click_db,
    });

    Ok(())
}

fn render_single_variation(
    patch: &Patch,
    validated: &physfx_graph::ValidatedPatch,
    requested_stems: &BTreeSet<String>,
    patch_sha256: String,
    registry: &NodeRegistry,
    req: &BatchRequest,
    variation_index: u32,
) -> Result<VariationWorkOutput, EngineError> {
    if let Some(loop_cfg) = &req.loop_mode {
        let loop_req = LoopRequest {
            duration_s: loop_cfg.duration_s,
            warmup_s: loop_cfg.warmup_s,
            crossfade_ms: loop_cfg.crossfade_ms,
            snap_cycles: loop_cfg.snap_cycles,
            macro_overrides: req.macro_overrides.clone(),
            stems: Vec::new(),
            seed_override: Some(
                req.seed_override
                    .unwrap_or(patch.render.seed)
                    .wrapping_add(u64::from(variation_index)),
            ),
            analyze: true,
            limits: req.limits.clone(),
        };
        let loop_out = render_loop_validated(
            patch,
            validated,
            requested_stems,
            patch_sha256,
            registry,
            &loop_req,
        )?;
        let stem_metrics = compute_stem_metrics(&loop_out.render, true)?;
        return Ok(VariationWorkOutput {
            output: loop_out.render,
            stem_metrics,
            loop_meta: Some(LoopWorkMeta {
                loop_region: loop_out.loop_region,
                fundamental_hz: loop_out.fundamental_hz,
                loop_seam_click_db: loop_out.loop_seam_click_db,
            }),
        });
    }

    let var_req = RenderRequest {
        macro_overrides: req.macro_overrides.clone(),
        stems: Vec::new(),
        analyze: true,
        seed_override: req.seed_override,
        variation_index,
        apply_jitter: true,
        limits: req.limits.clone(),
    };

    let output = render_validated_patch(
        patch,
        validated,
        requested_stems,
        patch_sha256,
        registry,
        &var_req,
    )?;

    let stem_metrics = compute_stem_metrics(&output, false)?;

    Ok(VariationWorkOutput {
        output,
        stem_metrics,
        loop_meta: None,
    })
}

fn render_single_sweep_point(
    patch: &Patch,
    requested_stems: &BTreeSet<String>,
    patch_sha256: String,
    registry: &NodeRegistry,
    req: &BatchRequest,
    point: &[(String, f64)],
) -> Result<VariationWorkOutput, EngineError> {
    let mut step_macros = req.macro_overrides.clone();
    for (param, val) in point {
        step_macros.insert(param.clone(), *val);
    }

    // Re-validate patch against this step's exact macro overrides so dependent expressions
    // and node cross-parameter validators resolve cleanly to this sweep point.
    let step_validated = physfx_graph::validate_patch(patch, registry, &step_macros)?;

    if let Some(loop_cfg) = &req.loop_mode {
        let loop_req = LoopRequest {
            duration_s: loop_cfg.duration_s,
            warmup_s: loop_cfg.warmup_s,
            crossfade_ms: loop_cfg.crossfade_ms,
            snap_cycles: loop_cfg.snap_cycles,
            macro_overrides: step_macros,
            stems: Vec::new(),
            seed_override: req.seed_override,
            analyze: true,
            limits: req.limits.clone(),
        };
        let loop_out = render_loop_validated(
            patch,
            &step_validated,
            requested_stems,
            patch_sha256,
            registry,
            &loop_req,
        )?;
        let stem_metrics = compute_stem_metrics(&loop_out.render, true)?;
        Ok(VariationWorkOutput {
            output: loop_out.render,
            stem_metrics,
            loop_meta: Some(LoopWorkMeta {
                loop_region: loop_out.loop_region,
                fundamental_hz: loop_out.fundamental_hz,
                loop_seam_click_db: loop_out.loop_seam_click_db,
            }),
        })
    } else {
        let step_req = RenderRequest {
            macro_overrides: step_macros,
            stems: Vec::new(),
            analyze: true,
            seed_override: req.seed_override,
            variation_index: 0,
            apply_jitter: false,
            limits: req.limits.clone(),
        };
        let output = render_validated_patch(
            patch,
            &step_validated,
            requested_stems,
            patch_sha256,
            registry,
            &step_req,
        )?;
        let stem_metrics = compute_stem_metrics(&output, false)?;
        Ok(VariationWorkOutput {
            output,
            stem_metrics,
            loop_meta: None,
        })
    }
}

fn compute_stem_metrics(
    output: &RenderOutput,
    measure_loop_seam: bool,
) -> Result<BTreeMap<String, StemAnalysisSummary>, EngineError> {
    let sr = output.sample_rate;
    let sr_f64 = sr.as_f64();
    let mut stem_metrics = BTreeMap::new();

    for (stem_name, stem_bufs) in &output.stems {
        let (stem_peak_idx, _) = find_peak_sample(stem_bufs);
        let stem_trimmed_peak_time_s = (stem_peak_idx as f64) / sr_f64;
        let stem_original_peak_time_s =
            ((output.main.trim_start_sample + stem_peak_idx) as f64) / sr_f64;
        let stem_slices: Vec<&[f32]> = stem_bufs.iter().map(Vec::as_slice).collect();
        let stem_opts = AnalyzeOptions {
            output_path: None,
            render_time_ms: 0.0,
            pdc_total_latency_samples: output.pdc_total_latency_samples,
            trimmed_peak_time_ms: Some(stem_trimmed_peak_time_s * 1000.0),
            physical_arrival_delay_s: output.physical_arrival_delay_s,
            measure_loop_seam,
        };
        let stem_report = physfx_analysis::analyze_buffer(&stem_slices, sr, &stem_opts)?;

        stem_metrics.insert(
            stem_name.clone(),
            StemAnalysisSummary {
                original_peak_time_s: stem_original_peak_time_s,
                trimmed_peak_time_s: stem_trimmed_peak_time_s,
                momentary_max_lufs: stem_report.loudness.momentary_max_lufs,
                integrated_lufs: stem_report.loudness.integrated_lufs,
                fundamental_hz: stem_report.spectral.fundamental_hz,
            },
        );
    }

    Ok(stem_metrics)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_filename_stem_handles_paths_and_punctuation() {
        assert_eq!(
            sanitize_filename_stem("steel_blast_shot"),
            "steel_blast_shot"
        );
        assert_eq!(sanitize_filename_stem("my-rifle-556"), "my-rifle-556");
        assert_eq!(
            sanitize_filename_stem("../evil/Rifle Shot 5.56!"),
            "evil_Rifle_Shot_5_56"
        );
        assert_eq!(sanitize_filename_stem("   ...///   "), "patch");
        assert_eq!(sanitize_filename_stem(""), "patch");
        assert_eq!(
            sanitize_filename_stem("---lead_and_trail---"),
            "lead_and_trail"
        );
    }

    #[test]
    fn sweep_value_tokens_and_cartesian_product_are_deterministic() {
        assert_eq!(format_sweep_value_token(1000.0), "1000");
        assert_eq!(format_sweep_value_token(-0.0), "0");
        assert_eq!(format_sweep_value_token(0.25), "0p25");
        assert_eq!(format_sweep_value_token(-3.5), "-3p5");

        let axes = vec![
            SweepAxis {
                param: "rpm".to_string(),
                values: vec![1000.0, 2000.0],
            },
            SweepAxis {
                param: "load".to_string(),
                values: vec![0.25, 0.75],
            },
        ];
        let combos = build_sweep_cartesian_product(&axes, 4);
        assert_eq!(combos.len(), 4);
        assert_eq!(
            build_sweep_filename_stem("engine", &combos[0]),
            "engine_rpm_1000_load_0p25"
        );
        assert_eq!(
            build_sweep_filename_stem("engine", &combos[1]),
            "engine_rpm_1000_load_0p75"
        );
        assert_eq!(
            build_sweep_filename_stem("engine", &combos[2]),
            "engine_rpm_2000_load_0p25"
        );
        assert_eq!(
            build_sweep_filename_stem("engine", &combos[3]),
            "engine_rpm_2000_load_0p75"
        );
    }
}
