#![forbid(unsafe_code)]

//! `physfx`: Deterministic, agent-first procedural physics audio CLI.

mod io_patch;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::error::ErrorKind;
use clap::{ArgAction, Parser, Subcommand};
use physfx_analysis::TelemetryReport;
use physfx_engine::presets;
use physfx_engine::{
    AnalyzeFileRequest, BatchRequest, EngineError, ExitStatusCode, LoopRequest, LoopSweepConfig,
    OptimizeRequest, RenderRequest, ResourceLimits,
};
use physfx_graph::GraphError;
use physfx_io::IoError;
use serde_json::{Value, json};

use crate::io_patch::{CliError, load_patch, parse_macro_overrides, parse_stems, parse_sweep_axes};

#[derive(Debug, Parser)]
#[command(
    name = "physfx",
    version,
    about = "Deterministic, agent-first procedural physics audio engine"
)]
struct Cli {
    /// Emit machine-readable JSON on stdout
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Render a single patch to audio with optional stems, telemetry, and spectrogram plot
    Render {
        /// Path to `.physfx.json` / `.toml` patch, or `-` to read from stdin
        patch: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long = "set")]
        set_macros: Vec<String>,
        #[arg(long, value_delimiter = ',')]
        stems: Vec<String>,
        #[arg(long)]
        analyze: bool,
        #[arg(long)]
        plot: Option<PathBuf>,
    },
    /// Generate randomized variations or RTPC sweeps in parallel
    Batch {
        /// Path to `.physfx.json` / `.toml` patch, or `-` to read from stdin
        patch: PathBuf,
        #[arg(short = 'n', long, default_value_t = 4)]
        count: u32,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long, value_delimiter = ',')]
        stems: Vec<String>,
        #[arg(long = "set")]
        set_macros: Vec<String>,
        #[arg(long)]
        manifest: bool,
        /// RTPC macro sweep axis (`<macro>=v1,v2,...`; repeatable for Cartesian sweeps)
        #[arg(long = "sweep")]
        sweep: Vec<String>,
        /// Render variations or RTPC sweep points as phase-aligned seamless loops
        #[arg(long = "loop")]
        loop_mode: bool,
        /// Target loop duration in seconds (used when `--loop` is enabled)
        #[arg(long, default_value_t = 4.0)]
        duration: f64,
        /// Warmup duration in seconds discarded before loop capture (used when `--loop` is enabled)
        #[arg(long, default_value_t = 1.0)]
        warmup: f64,
        /// Equal-power crossfade duration in milliseconds (used when `--loop` is enabled)
        #[arg(long, default_value_t = 60.0)]
        crossfade_ms: f64,
        /// Snap loop duration to integer cycles of upstream PeriodicSource nodes (default: enabled)
        #[arg(
            long = "snap-cycles",
            action = ArgAction::SetTrue,
            overrides_with = "no_snap_cycles"
        )]
        snap_cycles: bool,
        /// Disable cycle snapping for stochastic sources (used when `--loop` is enabled)
        #[arg(
            long = "no-snap-cycles",
            action = ArgAction::SetTrue,
            overrides_with = "snap_cycles"
        )]
        no_snap_cycles: bool,
    },
    /// Render continuous sources into phase-coherent seamless loops
    Loop {
        /// Path to `.physfx.json` / `.toml` patch, or `-` to read from stdin
        patch: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value_t = 4.0)]
        duration: f64,
        #[arg(long, default_value_t = 1.0)]
        warmup: f64,
        #[arg(long, default_value_t = 60.0)]
        crossfade_ms: f64,
        /// Snap loop duration to integer cycles of upstream PeriodicSource nodes (default: enabled)
        #[arg(
            long = "snap-cycles",
            action = ArgAction::SetTrue,
            overrides_with = "no_snap_cycles"
        )]
        snap_cycles: bool,
        /// Disable cycle snapping for stochastic sources such as water, wind, or fire
        #[arg(
            long = "no-snap-cycles",
            action = ArgAction::SetTrue,
            overrides_with = "snap_cycles"
        )]
        no_snap_cycles: bool,
        #[arg(long, value_delimiter = ',')]
        stems: Vec<String>,
        #[arg(long = "set")]
        set_macros: Vec<String>,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long)]
        analyze: bool,
        #[arg(long)]
        plot: Option<PathBuf>,
    },
    /// Validate patch syntax, bounds, expressions, and DAG topology without rendering
    Validate {
        /// Path to `.physfx.json` / `.toml` patch, or `-` to read from stdin
        patch: PathBuf,
        #[arg(long = "set")]
        set_macros: Vec<String>,
    },
    /// Run acoustic telemetry (and optional MR-STFT reference diff) on any audio file
    Analyze {
        target: PathBuf,
        #[arg(long)]
        reference: Option<PathBuf>,
        #[arg(long)]
        plot: Option<PathBuf>,
    },
    /// Optimize patch macros/params against a reference audio file via deterministic CMA-ES
    Optimize {
        /// Path to `.physfx.json` / `.toml` patch, or `-` to read from stdin
        patch: PathBuf,
        #[arg(long)]
        reference: PathBuf,
        /// Parameter patterns to optimize (repeatable and comma-delimited, e.g. `macros.*`)
        #[arg(long, value_delimiter = ',')]
        params: Vec<String>,
        #[arg(long, default_value_t = 200)]
        budget: u32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Emit compact node catalog (--list) or JSON Schema Draft 2020-12
    Schema {
        #[arg(long)]
        list: bool,
        #[arg(long)]
        node: Option<String>,
        #[arg(long)]
        all: bool,
    },
    /// List or scaffold starter patches and physical material modal tables
    Preset {
        #[command(subcommand)]
        action: PresetCommand,
    },
    /// Start sandboxed stdio MCP server
    Mcp {
        /// Directory confining all file writes (created if absent)
        #[arg(long)]
        sandbox_dir: PathBuf,
        /// Optional additional read-only directory for patches and reference audio (repeatable)
        #[arg(long = "allow-read-dir")]
        allow_read_dir: Vec<PathBuf>,
        /// Maximum allowed render/loop duration in seconds
        #[arg(long, default_value_t = 60.0)]
        max_duration_s: f64,
        /// Maximum allowed sample rate in Hz
        #[arg(long, default_value_t = 192_000)]
        max_sample_rate: u32,
        /// Maximum allowed batch variations or RTPC sweep combinations
        #[arg(long, default_value_t = 128)]
        max_batch: u32,
        /// Maximum allowed CMA-ES optimization evaluations
        #[arg(long, default_value_t = 1_000)]
        max_optimize_budget: u32,
    },
}

#[derive(Debug, Subcommand)]
enum PresetCommand {
    /// List built-in starter patches and canonical physical material tables
    List,
    /// Emit a starter patch or canonical material table to stdout or a file
    Init {
        /// Preset name (see `physfx preset list`)
        name: String,
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(err) => {
            if matches!(
                err.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            ) {
                let _ = err.print();
                return ExitCode::from(ExitStatusCode::Success as u8);
            }
            let json_mode = std::env::args_os().any(|arg| arg == "--json");
            if json_mode {
                emit_invalid_args_error(&err.to_string(), true);
            } else {
                let _ = err.print();
            }
            return ExitCode::from(ExitStatusCode::InvalidArgs as u8);
        }
    };

    let json_mode = cli.json;
    let result = match cli.command {
        Command::Render {
            patch,
            output,
            set_macros,
            stems,
            analyze,
            plot,
        } => cmd_render(patch, output, set_macros, stems, analyze, plot, json_mode),
        Command::Validate { patch, set_macros } => cmd_validate(patch, set_macros, json_mode),
        Command::Schema { list, node, all } => cmd_schema(list, node, all),
        Command::Analyze {
            target,
            reference,
            plot,
        } => cmd_analyze(target, reference, plot, json_mode),
        Command::Preset { action } => cmd_preset(action, json_mode),
        Command::Batch {
            patch,
            count,
            out_dir,
            seed,
            stems,
            set_macros,
            manifest,
            sweep,
            loop_mode,
            duration,
            warmup,
            crossfade_ms,
            snap_cycles: _,
            no_snap_cycles,
        } => cmd_batch(
            patch,
            count,
            out_dir,
            seed,
            stems,
            set_macros,
            manifest,
            sweep,
            loop_mode,
            duration,
            warmup,
            crossfade_ms,
            !no_snap_cycles,
            json_mode,
        ),
        Command::Loop {
            patch,
            output,
            duration,
            warmup,
            crossfade_ms,
            snap_cycles: _,
            no_snap_cycles,
            stems,
            set_macros,
            seed,
            analyze,
            plot,
        } => cmd_loop(
            patch,
            output,
            duration,
            warmup,
            crossfade_ms,
            !no_snap_cycles,
            stems,
            set_macros,
            seed,
            analyze,
            plot,
            json_mode,
        ),
        Command::Optimize {
            patch,
            reference,
            params,
            budget,
            seed,
            output,
        } => cmd_optimize(patch, reference, params, budget, seed, output, json_mode),
        Command::Mcp {
            sandbox_dir,
            allow_read_dir,
            max_duration_s,
            max_sample_rate,
            max_batch,
            max_optimize_budget,
        } => {
            let cfg = physfx_mcp::McpServerConfig {
                sandbox_dir,
                allow_read_dirs: allow_read_dir,
                limits: ResourceLimits {
                    max_duration_s,
                    max_sample_rate,
                    max_batch_count: max_batch,
                    max_optimize_budget,
                },
            };
            physfx_mcp::run_stdio_blocking(cfg).map_err(CliError::Engine)
        }
    };

    match result {
        Ok(()) => ExitCode::from(ExitStatusCode::Success as u8),
        Err(CliError::InvalidArgs(message)) => {
            emit_invalid_args_error(&message, json_mode);
            ExitCode::from(ExitStatusCode::InvalidArgs as u8)
        }
        Err(CliError::Engine(err)) => {
            emit_engine_error(&err, json_mode);
            ExitCode::from(err.exit_code() as u8)
        }
    }
}

fn cmd_render(
    patch_path: PathBuf,
    output_path: PathBuf,
    set_macros: Vec<String>,
    raw_stems: Vec<String>,
    analyze: bool,
    plot: Option<PathBuf>,
    json_mode: bool,
) -> Result<(), CliError> {
    let macro_overrides = parse_macro_overrides(&set_macros)?;
    let stems = parse_stems(&raw_stems)?;
    let loaded = load_patch(&patch_path)?;

    let req = RenderRequest {
        macro_overrides,
        stems,
        analyze,
        limits: ResourceLimits::default(),
        ..RenderRequest::default()
    };

    let mut rendered = physfx_engine::render_patch(&loaded.patch, Some(&loaded.raw_bytes), &req)?;
    let written = physfx_engine::write_render_outputs(&loaded.patch, &mut rendered, &output_path)?;
    if let Some(plot_path) = &plot {
        physfx_engine::write_render_plot(&rendered, plot_path)?;
    }

    if json_mode {
        if analyze {
            let telemetry = rendered.telemetry.as_ref().ok_or_else(|| {
                CliError::Engine(EngineError::Io(IoError::InvalidInput(
                    "telemetry report missing despite --analyze".to_string(),
                )))
            })?;
            write_pretty_json_str(serde_json::to_string_pretty(telemetry))?;
        } else {
            let stem_map: BTreeMap<String, String> = written
                .stem_paths
                .iter()
                .map(|(k, p)| (k.clone(), p.to_string_lossy().into_owned()))
                .collect();
            let duration_s = (rendered.main.frames() as f64) / rendered.sample_rate.as_f64();
            let mut payload = json!({
                "status": "ok",
                "output_path": written.main_path.to_string_lossy(),
                "stems": stem_map,
                "duration_s": duration_s,
                "render_time_ms": rendered.render_time_ms,
                "pdc_total_latency_samples": rendered.pdc_total_latency_samples,
                "patch_sha256": rendered.patch_sha256,
                "seed": rendered.seed,
                "resolved_macros": rendered.resolved_macros,
            });
            if let Some(plot_path) = &plot
                && let Some(obj) = payload.as_object_mut()
            {
                obj.insert("plot_path".to_string(), json!(plot_path.to_string_lossy()));
            }
            write_pretty_json_str(serde_json::to_string_pretty(&payload))?;
        }
    } else {
        let duration_s = (rendered.main.frames() as f64) / rendered.sample_rate.as_f64();
        println!(
            "Rendered {} ({:.3} s, {} Hz, {}ch, PDC {} samples) in {:.2} ms",
            written.main_path.display(),
            duration_s,
            rendered.sample_rate.as_u32(),
            rendered.main.channel_count(),
            rendered.pdc_total_latency_samples,
            rendered.render_time_ms,
        );
        if !written.stem_paths.is_empty() {
            let stems_summary = written
                .stem_paths
                .iter()
                .map(|(name, path)| format!("{name}={}", path.display()))
                .collect::<Vec<_>>()
                .join(", ");
            println!("  stems: {stems_summary}");
        }
        if let Some(plot_path) = &plot {
            println!("  plot: {}", plot_path.display());
        }
        if let Some(telemetry) = &rendered.telemetry {
            print_human_telemetry(telemetry);
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_loop(
    patch_path: PathBuf,
    output_path: PathBuf,
    duration_s: f64,
    warmup_s: f64,
    crossfade_ms: f64,
    snap_cycles: bool,
    raw_stems: Vec<String>,
    set_macros: Vec<String>,
    seed: Option<u64>,
    analyze: bool,
    plot: Option<PathBuf>,
    json_mode: bool,
) -> Result<(), CliError> {
    let macro_overrides = parse_macro_overrides(&set_macros)?;
    let stems = parse_stems(&raw_stems)?;
    let loaded = load_patch(&patch_path)?;

    let req = LoopRequest {
        duration_s,
        warmup_s,
        crossfade_ms,
        snap_cycles,
        macro_overrides,
        stems,
        seed_override: seed,
        analyze,
        limits: ResourceLimits::default(),
    };

    let mut loop_out = physfx_engine::render_loop(&loaded.patch, Some(&loaded.raw_bytes), &req)?;
    let written = physfx_engine::write_loop_outputs(&loaded.patch, &mut loop_out, &output_path)?;
    if let Some(plot_path) = &plot {
        physfx_engine::write_render_plot(&loop_out.render, plot_path)?;
    }

    if json_mode {
        if analyze {
            let telemetry = loop_out.render.telemetry.as_ref().ok_or_else(|| {
                CliError::Engine(EngineError::Io(IoError::InvalidInput(
                    "telemetry report missing despite --analyze".to_string(),
                )))
            })?;
            write_pretty_json_str(serde_json::to_string_pretty(telemetry))?;
        } else {
            let stem_map: BTreeMap<String, String> = written
                .stem_paths
                .iter()
                .map(|(k, p)| (k.clone(), p.to_string_lossy().into_owned()))
                .collect();
            let mut payload = json!({
                "status": "ok",
                "output_path": written.main_path.to_string_lossy(),
                "stems": stem_map,
                "actual_duration_s": loop_out.actual_duration_s,
                "loop_region": loop_out.loop_region,
                "fundamental_hz": loop_out.fundamental_hz,
                "snapped_cycles": loop_out.snapped_cycles,
                "cycle_source": loop_out.cycle_source,
                "loop_seam_click_db": loop_out.loop_seam_click_db,
                "pdc_total_latency_samples": loop_out.render.pdc_total_latency_samples,
                "render_time_ms": loop_out.render.render_time_ms,
                "patch_sha256": loop_out.render.patch_sha256,
                "seed": loop_out.render.seed,
                "resolved_macros": loop_out.render.resolved_macros,
            });
            if let Some(plot_path) = &plot
                && let Some(obj) = payload.as_object_mut()
            {
                obj.insert("plot_path".to_string(), json!(plot_path.to_string_lossy()));
            }
            write_pretty_json_str(serde_json::to_string_pretty(&payload))?;
        }
    } else {
        let seam_str = loop_out
            .loop_seam_click_db
            .map_or_else(|| "n/a".to_string(), |db| format!("{db:.2} dB"));
        let f0_str = loop_out
            .fundamental_hz
            .map_or_else(|| "n/a".to_string(), |hz| format!("{hz:.2} Hz"));
        println!(
            "Rendered loop {} ({:.4} s, {} Hz, {}ch, source={:?}, f0={}, seam={}, PDC {} samples) in {:.2} ms",
            written.main_path.display(),
            loop_out.actual_duration_s,
            loop_out.render.sample_rate.as_u32(),
            loop_out.render.main.channel_count(),
            loop_out.cycle_source,
            f0_str,
            seam_str,
            loop_out.render.pdc_total_latency_samples,
            loop_out.render.render_time_ms,
        );
        if !written.stem_paths.is_empty() {
            let stems_summary = written
                .stem_paths
                .iter()
                .map(|(name, path)| format!("{name}={}", path.display()))
                .collect::<Vec<_>>()
                .join(", ");
            println!("  stems: {stems_summary}");
        }
        if let Some(plot_path) = &plot {
            println!("  plot: {}", plot_path.display());
        }
        if let Some(telemetry) = &loop_out.render.telemetry {
            print_human_telemetry(telemetry);
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_batch(
    patch_path: PathBuf,
    count: u32,
    out_dir: PathBuf,
    seed: Option<u64>,
    raw_stems: Vec<String>,
    set_macros: Vec<String>,
    manifest: bool,
    raw_sweep: Vec<String>,
    enable_loop_mode: bool,
    duration_s: f64,
    warmup_s: f64,
    crossfade_ms: f64,
    snap_cycles: bool,
    json_mode: bool,
) -> Result<(), CliError> {
    let macro_overrides = parse_macro_overrides(&set_macros)?;
    let stems = parse_stems(&raw_stems)?;
    let sweep = parse_sweep_axes(&raw_sweep)?;
    let loaded = load_patch(&patch_path)?;

    let loop_mode = if enable_loop_mode {
        Some(LoopSweepConfig {
            duration_s,
            warmup_s,
            crossfade_ms,
            snap_cycles,
        })
    } else {
        None
    };

    let is_sweep = !sweep.is_empty();
    let batch_req = BatchRequest {
        count,
        seed_override: seed,
        macro_overrides,
        stems,
        write_manifest: manifest,
        sweep,
        loop_mode,
        limits: ResourceLimits::default(),
    };

    let report =
        physfx_engine::render_batch(&loaded.patch, Some(&loaded.raw_bytes), &out_dir, &batch_req)?;

    if json_mode {
        write_pretty_json_str(serde_json::to_string_pretty(&report))?;
    } else {
        let kind_label = match (is_sweep, enable_loop_mode) {
            (true, true) => "loop sweep points",
            (true, false) => "sweep points",
            (false, true) => "loop variations",
            (false, false) => "variations",
        };
        println!(
            "Rendered {} {} ({} files) to {} (seed={}, patch_sha256={})",
            report.count,
            kind_label,
            report.entries.len(),
            report.out_dir,
            report.seed,
            &report.patch_sha256[..12.min(report.patch_sha256.len())],
        );
        if let Some(manifest_path) = &report.manifest_path {
            println!("  manifest: {manifest_path}");
        }
    }

    Ok(())
}

fn cmd_optimize(
    patch_path: PathBuf,
    reference_path: PathBuf,
    params: Vec<String>,
    budget: u32,
    seed: u64,
    output_path: PathBuf,
    json_mode: bool,
) -> Result<(), CliError> {
    let loaded = load_patch(&patch_path)?;

    let req = OptimizeRequest {
        reference_path,
        param_patterns: params,
        budget,
        seed,
        limits: ResourceLimits::default(),
    };

    let (tuned_patch, mut report) =
        physfx_engine::optimize_patch(&loaded.patch, Some(&loaded.raw_bytes), &req)?;

    let mut patch_json = serde_json::to_string_pretty(&tuned_patch)
        .map_err(|e| CliError::Engine(EngineError::Io(IoError::Serialize(e))))?;
    patch_json.push('\n');
    std::fs::write(&output_path, patch_json.as_bytes())
        .map_err(|e| CliError::Engine(EngineError::Io(IoError::Io(e))))?;

    let output_str = output_path.to_string_lossy().into_owned();
    report.output_path = Some(output_str);

    if json_mode {
        write_pretty_json_str(serde_json::to_string_pretty(&report))?;
    } else {
        println!(
            "Optimized patch written to {} ({} evals, {} gens, loss {:.4} -> {:.4}) in {:.2} ms",
            output_path.display(),
            report.evaluations,
            report.generations,
            report.initial_loss,
            report.best_loss,
            report.elapsed_ms,
        );
        for (key, val) in &report.tuned_params {
            println!("  {key} = {val:.6}");
        }
        if report.reference_diff.enabled {
            println!(
                "  ref_diff: onset_offset={:.2} ms, mr_stft={:.4}, log_mel={:.4}, env_l1={:.2} dB",
                report
                    .reference_diff
                    .onset_alignment_offset_ms
                    .unwrap_or(0.0),
                report.reference_diff.mr_stft_loss.unwrap_or(0.0),
                report.reference_diff.log_mel_distance.unwrap_or(0.0),
                report.reference_diff.envelope_l1_db.unwrap_or(0.0),
            );
        }
    }

    Ok(())
}

fn cmd_validate(
    patch_path: PathBuf,
    set_macros: Vec<String>,
    json_mode: bool,
) -> Result<(), CliError> {
    let macro_overrides = parse_macro_overrides(&set_macros)?;
    let loaded = load_patch(&patch_path)?;
    let report =
        physfx_engine::validate_patch(&loaded.patch, &macro_overrides, &ResourceLimits::default())?;

    if json_mode {
        write_pretty_json_str(serde_json::to_string_pretty(&report))?;
    } else {
        println!(
            "Valid patch `{}` (v{}, {} Hz, {}ch, {:.3} s, {} nodes, PDC {} samples, outputs: {})",
            report.patch_name,
            report.schema_version,
            report.sample_rate,
            report.channels,
            report.duration_s,
            report.node_count,
            report.pdc_total_latency_samples,
            report.outputs.join(", "),
        );
    }
    Ok(())
}

fn cmd_schema(list: bool, node: Option<String>, all: bool) -> Result<(), CliError> {
    let selected_count = usize::from(list) + usize::from(node.is_some()) + usize::from(all);
    if selected_count == 0 {
        return Err(CliError::InvalidArgs(
            "missing schema mode: specify one of --list, --node <NAME>, or --all".to_string(),
        ));
    }
    if selected_count > 1 {
        return Err(CliError::InvalidArgs(
            "conflicting schema flags: specify only one of --list, --node <NAME>, or --all"
                .to_string(),
        ));
    }

    let registry = physfx_graph::default_registry();

    if list {
        let entries: Vec<Value> = registry
            .descriptors()
            .into_iter()
            .map(|d| {
                let ports: Vec<Value> = d
                    .ports
                    .iter()
                    .map(|p| {
                        json!({
                            "name": p.name,
                            "port_type": p.port_type,
                            "direction": p.direction,
                            "domain": p.domain,
                        })
                    })
                    .collect();
                json!({
                    "type": d.type_name,
                    "category": d.category,
                    "summary": d.summary,
                    "ports": ports,
                })
            })
            .collect();
        write_pretty_json_str(serde_json::to_string_pretty(&entries))?;
        return Ok(());
    }

    if let Some(name) = node {
        if let Some(schema) = registry.node_json_schema(&name) {
            write_pretty_json_str(serde_json::to_string_pretty(&schema))?;
            return Ok(());
        }
        let suggestion = registry.suggest_node_type(&name);
        return Err(CliError::Engine(EngineError::Graph(
            GraphError::SchemaValidation {
                json_pointer: "/nodes".to_string(),
                message: format!("unknown node type `{name}`"),
                suggestion,
            },
        )));
    }

    let bundle = physfx_graph::full_schema_bundle(&registry);
    write_pretty_json_str(serde_json::to_string_pretty(&bundle))?;
    Ok(())
}

fn cmd_analyze(
    target: PathBuf,
    reference: Option<PathBuf>,
    plot: Option<PathBuf>,
    json_mode: bool,
) -> Result<(), CliError> {
    let req = AnalyzeFileRequest {
        target_path: target.clone(),
        reference_path: reference,
        plot_path: plot.clone(),
        ..AnalyzeFileRequest::default()
    };
    let report = physfx_engine::analyze_audio_file(&req)?;

    if json_mode {
        write_pretty_json_str(serde_json::to_string_pretty(&report))?;
    } else {
        println!("Analyzed {} ({:.3} s)", target.display(), report.duration_s,);
        if let Some(plot_path) = &plot {
            println!("  plot: {}", plot_path.display());
        }
        print_human_telemetry(&report);
    }

    Ok(())
}

fn cmd_preset(action: PresetCommand, json_mode: bool) -> Result<(), CliError> {
    match action {
        PresetCommand::List => {
            if json_mode {
                let catalog = presets::list_presets_json();
                write_pretty_json_str(serde_json::to_string_pretty(&catalog))?;
            } else {
                println!("Starter patches:");
                for p in presets::starter_patches() {
                    println!("  {:<28} [{}] {}", p.name, p.category, p.description);
                }
                println!("Material tables:");
                println!(
                    "  {:<28} Canonical physical material modal tables (steel, aluminum, concrete, glass, wood, brass)",
                    presets::CANONICAL_MATERIALS_PRESET_NAME
                );
            }
            Ok(())
        }
        PresetCommand::Init { name, output } => {
            let resolved = presets::resolve_preset(&name)?;
            match output {
                Some(path) => {
                    std::fs::write(&path, resolved.contents.as_bytes())
                        .map_err(|e| EngineError::Io(IoError::Io(e)))?;
                    if json_mode {
                        let payload = json!({
                            "status": "ok",
                            "preset": resolved.name,
                            "kind": resolved.kind,
                            "output_path": path.to_string_lossy(),
                        });
                        write_pretty_json_str(serde_json::to_string_pretty(&payload))?;
                    } else {
                        println!("Wrote preset `{}` to {}", resolved.name, path.display());
                    }
                }
                None => {
                    if resolved.contents.ends_with('\n') {
                        print!("{}", resolved.contents);
                    } else {
                        println!("{}", resolved.contents);
                    }
                }
            }
            Ok(())
        }
    }
}

fn write_pretty_json_str(res: Result<String, serde_json::Error>) -> Result<(), CliError> {
    let text = res.map_err(|e| CliError::Engine(EngineError::Io(IoError::Serialize(e))))?;
    println!("{text}");
    Ok(())
}

fn print_human_telemetry(report: &TelemetryReport) {
    let momentary = report
        .loudness
        .momentary_max_lufs
        .map_or_else(|| "n/a".to_string(), |v| format!("{v:.2} LUFS"));
    let t60 = report
        .temporal
        .effective_decay_t60_ms
        .map_or_else(|| "n/a".to_string(), |v| format!("{v:.1} ms"));
    println!(
        "  loudness: true_peak={:.2} dBTP, momentary_max={}, peak_rms_50ms={:.2} dBFS, crest={:.2} dB",
        report.loudness.true_peak_dbtp,
        momentary,
        report.loudness.peak_rms_50ms_dbfs,
        report.loudness.crest_factor_db,
    );
    println!(
        "  temporal: attack_10_90={:.2} ms, peak={:.2} ms, t60={}, skewness={:.2}",
        report.temporal.attack_10_to_90_ms,
        report.temporal.peak_time_ms,
        t60,
        report.temporal.pressure_derivative_skewness,
    );
    println!(
        "  sanity:   nan_or_inf={}, silent={}, clipped={}, dc_offset={:.6}",
        report.sanity.has_nan_or_inf,
        report.sanity.is_silent,
        report.sanity.clipped_samples,
        report.sanity.dc_offset,
    );
    if let Some(seam_db) = report.sanity.loop_seam_click_db {
        println!("  loop:     loop_seam_click_db={seam_db:.2} dB");
    }
    if let Some(delay_s) = report.sanity.physical_arrival_delay_s {
        println!("  arrival:  physical_arrival_delay_s={delay_s:.6}");
    }
    if report.reference_diff.enabled {
        println!(
            "  ref_diff: onset_offset={:.2} ms, mr_stft={:.4}, log_mel={:.4}, env_l1={:.2} dB",
            report
                .reference_diff
                .onset_alignment_offset_ms
                .unwrap_or(0.0),
            report.reference_diff.mr_stft_loss.unwrap_or(0.0),
            report.reference_diff.log_mel_distance.unwrap_or(0.0),
            report.reference_diff.envelope_l1_db.unwrap_or(0.0),
        );
    }
}

fn emit_engine_error(err: &EngineError, json_mode: bool) {
    let payload = physfx_engine::error_to_json(err);
    let formatted = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
    if json_mode {
        println!("{formatted}");
    } else {
        eprintln!("{formatted}");
    }
}

fn emit_invalid_args_error(message: &str, json_mode: bool) {
    let payload = json!({
        "status": "error",
        "exit_code": ExitStatusCode::InvalidArgs as u8,
        "code": "invalid_args",
        "message": message,
    });
    let formatted = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
    if json_mode {
        println!("{formatted}");
    } else {
        eprintln!("{formatted}");
    }
}
