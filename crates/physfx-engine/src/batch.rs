//! Parallel batch variation orchestrator (`rayon`) and deterministic `manifest.json` writer.

use std::collections::BTreeMap;
use std::path::Path;

use physfx_analysis::AnalyzeOptions;
use physfx_graph::{GraphError, NodeRegistry, Patch};
use physfx_io::{IoError, ManifestEntry};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::post_process::find_peak_sample;
use crate::render::{
    RenderOutput, compute_patch_sha256, render_validated_patch, validate_requested_stems,
    write_render_outputs,
};
use crate::validate::check_resource_limits;
use crate::{EngineError, RenderRequest, ResourceLimits};

/// Request contract for parallel batch variation rendering (`physfx batch`).
#[derive(Clone, Debug)]
pub struct BatchRequest {
    pub count: u32,
    pub seed_override: Option<u64>,
    pub macro_overrides: BTreeMap<String, f64>,
    pub stems: Vec<String>,
    pub write_manifest: bool,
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
            limits: ResourceLimits::default(),
        }
    }
}

/// Deterministic summary for a single rendered variation within a [`BatchReport`].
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

struct VariationWorkOutput {
    output: RenderOutput,
    stem_metrics: BTreeMap<String, StemAnalysisSummary>,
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

/// Renders `req.count` deterministic variations in parallel (`rayon`) using the default
/// built-in [`NodeRegistry`], writing WAV files (and optional `manifest.json`) into `out_dir`.
pub fn render_batch(
    patch: &Patch,
    raw_source: Option<&[u8]>,
    out_dir: &Path,
    req: &BatchRequest,
) -> Result<BatchReport, EngineError> {
    let registry = physfx_graph::default_registry();
    render_batch_with_registry(patch, raw_source, &registry, out_dir, req)
}

/// Renders `req.count` deterministic variations in parallel (`rayon`) against an explicit
/// [`NodeRegistry`], writing deterministic WAV files (with `bext` + `cue ` peak markers)
/// and optional `manifest.json` into `out_dir`.
pub fn render_batch_with_registry(
    patch: &Patch,
    raw_source: Option<&[u8]>,
    registry: &NodeRegistry,
    out_dir: &Path,
    req: &BatchRequest,
) -> Result<BatchReport, EngineError> {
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
    check_resource_limits(patch, &req.limits)?;

    // 2. Validate patch, macro overrides, DAG topology, and requested stems ONCE up front.
    let validated = physfx_graph::validate_patch(patch, registry, &req.macro_overrides)?;
    let mut requested_stems = validate_requested_stems(patch, &req.stems)?;
    // `"main"` is always written as the primary variation file; avoid duplicate manifest entries.
    requested_stems.remove("main");

    // 3. Compute deterministic patch SHA-256 hash and effective global seed once up front.
    let patch_sha256 = compute_patch_sha256(patch, raw_source)?;
    let effective_seed = req.seed_override.unwrap_or(patch.render.seed);

    // 4. Render variations 0..req.count in parallel with `rayon`.
    let mut rendered_results: Vec<(u32, Result<VariationWorkOutput, EngineError>)> = (0..req.count)
        .into_par_iter()
        .map(|variation_index| {
            let res = render_single_variation(
                patch,
                &validated,
                &requested_stems,
                patch_sha256.clone(),
                registry,
                req,
                variation_index,
            );
            (variation_index, res)
        })
        .collect();

    // 5. Sort strictly by `variation_index` BEFORE checking errors or writing files so both
    //    error diagnostics and disk artifacts are 100% independent of rayon thread scheduling.
    rendered_results.sort_by_key(|(idx, _)| *idx);

    let mut variations_data = Vec::with_capacity(rendered_results.len());
    for (variation_index, res) in rendered_results {
        variations_data.push((variation_index, res?));
    }

    // 6. Create output directory and write deterministic WAV files + manifest entries.
    std::fs::create_dir_all(out_dir).map_err(IoError::Io)?;

    let safe_name = sanitize_filename_stem(&patch.meta.name);
    let pad_width = req.count.to_string().len().max(3);

    let mut summaries = Vec::with_capacity(variations_data.len());
    let mut entries = Vec::with_capacity(variations_data.len() * (1 + requested_stems.len()));

    for (variation_index, mut work) in variations_data {
        let display_index = variation_index + 1;
        let main_file = format!("{safe_name}_v{display_index:0pad_width$}.wav");
        let main_path = out_dir.join(&main_file);

        let written = write_render_outputs(patch, &mut work.output, &main_path)?;

        let mut manifest_resolved_macros = work.output.resolved_macros.clone();
        for (target, &val) in &work.output.resolved_jitter_values {
            manifest_resolved_macros.insert(target.clone(), val);
        }

        let telemetry = work
            .output
            .telemetry
            .as_ref()
            .expect("batch variation render always enables telemetry");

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
            fundamental_hz: telemetry.spectral.fundamental_hz,
            loop_region: None,
        });

        let mut stem_files = BTreeMap::new();
        for (stem_name, stem_path) in &written.stem_paths {
            let stem_file = stem_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| {
                    format!("{safe_name}_v{display_index:0pad_width$}_{stem_name}.wav")
                });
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
                loop_region: None,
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
            fundamental_hz: telemetry.spectral.fundamental_hz,
        });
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

fn render_single_variation(
    patch: &Patch,
    validated: &physfx_graph::ValidatedPatch,
    requested_stems: &std::collections::BTreeSet<String>,
    patch_sha256: String,
    registry: &NodeRegistry,
    req: &BatchRequest,
    variation_index: u32,
) -> Result<VariationWorkOutput, EngineError> {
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
            measure_loop_seam: false,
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

    Ok(VariationWorkOutput {
        output,
        stem_metrics,
    })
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
}
