#![forbid(unsafe_code)]

//! `physfx` CLI entry point (Phase 0 skeleton with standardized exit codes & subcommands).

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use physfx_engine::ExitStatusCode;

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
        patch: PathBuf,
        #[arg(short = 'n', long, default_value_t = 4)]
        count: u32,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        seed: Option<u64>,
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
    Validate { patch: PathBuf },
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
        action: String,
        name: Option<String>,
        #[arg(short, long)]
        output: Option<PathBuf>,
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

fn main() -> ExitCode {
    let cli = Cli::parse();
    let code = match cli.command {
        Command::Schema { list: true, .. } => {
            let entries: Vec<_> = physfx_graph::all_node_descriptors()
                .into_iter()
                .map(|d| {
                    serde_json::json!({
                        "type": d.type_name,
                        "category": d.category,
                        "summary": d.summary,
                    })
                })
                .collect();
            match serde_json::to_string_pretty(&entries) {
                Ok(s) => {
                    println!("{s}");
                    ExitStatusCode::Success
                }
                Err(e) => {
                    eprintln!("schema list serialization error: {e}");
                    ExitStatusCode::IoOrRuntime
                }
            }
        }
        Command::Schema { all: true, .. } => {
            let schema = physfx_graph::patch_json_schema();
            match serde_json::to_string_pretty(&schema) {
                Ok(s) => {
                    println!("{s}");
                    ExitStatusCode::Success
                }
                Err(e) => {
                    eprintln!("schema serialization error: {e}");
                    ExitStatusCode::IoOrRuntime
                }
            }
        }
        Command::Mcp {
            sandbox_dir,
            max_duration_s,
            max_batch,
        } => {
            let _cfg = physfx_mcp::McpServerConfig {
                sandbox_dir,
                limits: physfx_engine::ResourceLimits {
                    max_duration_s,
                    max_batch_count: max_batch,
                    ..physfx_engine::ResourceLimits::default()
                },
            };
            if cli.json {
                println!(
                    "{{\"status\":\"error\",\"code\":\"not_implemented\",\"message\":\"MCP server is scheduled for Phase 4\"}}"
                );
            } else {
                eprintln!("MCP server is scheduled for Phase 4");
            }
            ExitStatusCode::IoOrRuntime
        }
        _ => {
            if cli.json {
                println!(
                    "{{\"status\":\"error\",\"code\":\"not_implemented\",\"message\":\"Phase 0 skeleton: command implementation starts in Phase 1\"}}"
                );
            } else {
                eprintln!("Phase 0 skeleton: command implementation starts in Phase 1");
            }
            ExitStatusCode::IoOrRuntime
        }
    };
    ExitCode::from(code as u8)
}
