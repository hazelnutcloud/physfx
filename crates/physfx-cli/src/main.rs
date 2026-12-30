#![forbid(unsafe_code)]

//! `physfx`: Deterministic, agent-first procedural physics audio CLI.

mod io_patch;
mod presets;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::error::ErrorKind;
use clap::{Parser, Subcommand};
use physfx_analysis::TelemetryReport;
use physfx_engine::{
    AnalyzeFileRequest, BatchRequest, EngineError, ExitStatusCode, RenderRequest, ResourceLimits,
};
use physfx_graph::GraphError;
use physfx_io::IoError;
use serde_json::{Value, json};

use crate::io_patch::{CliError, load_patch, parse_macro_overrides, parse_stems};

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
    },
    /// Render continuous sources into phase-coherent seamless loops
    Loop {
        patch: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value_t = 4.0)]
        duration: f64,
        #[arg(long, default_value_t = 1.0)]
        warmup: f64,
        #[arg(long, default_value_t = 60.0)]
        crossfade_ms: f64,
        #[arg(long, default_value_t = true)]
        snap_cycles: bool,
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
    /// Optimize patch macros/params against a reference audio file via CMA-ES / Powell
    Optimize {
        patch: PathBuf,
        #[arg(long)]
        reference: PathBuf,
        #[arg(long)]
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
        #[arg(long)]
        sandbox_dir: PathBuf,
        #[arg(long, default_value_t = 60.0)]
        max_duration_s: f64,
        #[arg(long, default_value_t = 128)]
        max_batch: u32,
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
        } => cmd_batch(
            patch, count, out_dir, seed, stems, set_macros, manifest, json_mode,
        ),
        Command::Loop { .. } => Err(CliError::Engine(EngineError::NotImplemented(
            "seamless loop rendering is scheduled for Phase 3A",
        ))),
        Command::Optimize { .. } => Err(CliError::Engine(EngineError::NotImplemented(
            "reference parameter optimization is scheduled for Phase 3A",
        ))),
        Command::Mcp {
            sandbox_dir,
            max_duration_s,
            max_batch,
        } => {
            let _cfg = physfx_mcp::McpServerConfig {
                sandbox_dir,
                limits: ResourceLimits {
                    max_duration_s,
                    max_batch_count: max_batch,
                    ..ResourceLimits::default()
                },
            };
            Err(CliError::Engine(EngineError::NotImplemented(
                "MCP server is scheduled for Phase 4",
            )))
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
fn cmd_batch(
    patch_path: PathBuf,
    count: u32,
    out_dir: PathBuf,
    seed: Option<u64>,
    raw_stems: Vec<String>,
    set_macros: Vec<String>,
    manifest: bool,
    json_mode: bool,
) -> Result<(), CliError> {
    let macro_overrides = parse_macro_overrides(&set_macros)?;
    let stems = parse_stems(&raw_stems)?;
    let loaded = load_patch(&patch_path)?;

    let batch_req = BatchRequest {
        count,
        seed_override: seed,
        macro_overrides,
        stems,
        write_manifest: manifest,
        limits: ResourceLimits::default(),
    };

    let report =
        physfx_engine::render_batch(&loaded.patch, Some(&loaded.raw_bytes), &out_dir, &batch_req)?;

    if json_mode {
        write_pretty_json_str(serde_json::to_string_pretty(&report))?;
    } else {
        println!(
            "Rendered {} variations ({} files) to {} (seed={}, patch_sha256={})",
            report.count,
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
