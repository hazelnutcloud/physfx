#![forbid(unsafe_code)]

//! `physfx-engine`: High-level orchestrator facade shared by `physfx-cli` and `physfx-mcp`.

pub mod analyze;
pub mod batch;
pub mod loop_render;
pub mod optimize;
pub mod post_process;
pub mod presets;
pub mod render;
pub mod validate;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use physfx_analysis::AnalysisError;
use physfx_core::node::DspError;
use physfx_graph::GraphError;
use physfx_io::IoError;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

pub use analyze::{
    AnalyzeFileRequest, analyze_audio_file, analyze_audio_file_with_plot_bytes,
};
pub use batch::{
    BatchReport, BatchRequest, BatchVariationSummary, LoopSweepConfig, SweepAxis, render_batch,
    render_batch_with_control, render_batch_with_registry, sanitize_filename_stem,
};
pub use loop_render::{
    LoopCycleSource, LoopOutput, LoopRequest, midi_note_and_pitch_fraction_from_hz, render_loop,
    render_loop_with_registry, write_loop_outputs,
};
pub use optimize::{
    OptimizeReport, OptimizeRequest, optimize_patch, optimize_patch_with_control,
    optimize_patch_with_registry,
};
pub use physfx_analysis::{PlotOptions, ReferenceDiff};
pub use physfx_io::LoopRegion;
pub use post_process::{ProcessedAudio, apply_post_process};
pub use presets::{
    CANONICAL_MATERIALS_FILE, CANONICAL_MATERIALS_PRESET_NAME, ResolvedPreset, StarterPatchMeta,
    canonical_materials_pretty, list_presets_json, resolve_preset, starter_patches,
};
pub use render::{
    RenderOutput, WrittenRenderFiles, render_patch, render_patch_with_registry,
    render_plot_png_bytes, stem_output_path, to_wav_bit_depth, write_render_outputs,
    write_render_plot, write_render_plot_with_options,
};
pub use validate::{
    ValidationReport, check_resource_limits, validate_patch, validate_patch_with_registry,
};

/// Standardized CLI & MCP error codes defined in Section 6 of the specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ExitStatusCode {
    Success = 0,
    IoOrRuntime = 1,
    InvalidArgs = 2,
    SchemaValidation = 3,
    GraphTopology = 4,
    NumericalInstability = 5,
    ResourceLimitExceeded = 6,
}

/// Resource limits preventing runaway renders or path traversal (especially under `physfx mcp`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResourceLimits {
    pub max_duration_s: f64,
    pub max_sample_rate: u32,
    pub max_batch_count: u32,
    pub max_optimize_budget: u32,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            max_duration_s: 60.0,
            max_sample_rate: 192_000,
            max_batch_count: 128,
            max_optimize_budget: 1_000,
        }
    }
}

/// Progress snapshot emitted during long-running parallel `batch` and `optimize` operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgressUpdate {
    pub completed: u64,
    pub total: u64,
    pub message: Option<String>,
}

/// Thread-safe callback receiving [`ProgressUpdate`] notifications from parallel workers.
pub type ProgressCallback = Arc<dyn Fn(ProgressUpdate) + Send + Sync>;

/// Cooperative cancellation flag and optional progress reporter passed into long-running
/// engine operations (`batch`, `optimize`), primarily for `physfx mcp` progress notifications
/// and cancellation tokens.
#[derive(Clone, Default)]
pub struct ExecutionControl {
    pub cancel_flag: Option<Arc<AtomicBool>>,
    pub on_progress: Option<ProgressCallback>,
}

impl std::fmt::Debug for ExecutionControl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExecutionControl")
            .field(
                "cancelled",
                &self
                    .cancel_flag
                    .as_ref()
                    .map(|flag| flag.load(Ordering::Relaxed)),
            )
            .field("has_progress_callback", &self.on_progress.is_some())
            .finish()
    }
}

impl ExecutionControl {
    /// Returns `true` if cooperative cancellation has been requested.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    /// Emits a progress update if a callback is registered.
    pub fn report(&self, completed: u64, total: u64, message: Option<String>) {
        if let Some(cb) = &self.on_progress {
            cb(ProgressUpdate {
                completed,
                total,
                message,
            });
        }
    }
}

/// Top-level engine error mapped cleanly to [`ExitStatusCode`].
#[derive(Debug, Error)]
pub enum EngineError {
    #[error(transparent)]
    Graph(#[from] GraphError),
    #[error("numerical instability in node `{node_id}` at sample {sample_index}")]
    NumericalInstability { node_id: String, sample_index: u64 },
    #[error(transparent)]
    Dsp(#[from] DspError),
    #[error(transparent)]
    Analysis(#[from] AnalysisError),
    #[error(transparent)]
    Io(#[from] IoError),
    #[error("resource limit exceeded: {0}")]
    ResourceLimit(String),
    #[error("operation cancelled")]
    Cancelled,
    #[error("not yet implemented: {0}")]
    NotImplemented(&'static str),
}

impl EngineError {
    pub fn exit_code(&self) -> ExitStatusCode {
        match self {
            Self::Graph(GraphError::SchemaValidation { .. } | GraphError::Expression { .. }) => {
                ExitStatusCode::SchemaValidation
            }
            Self::Graph(GraphError::Topology(_)) => ExitStatusCode::GraphTopology,
            Self::NumericalInstability { .. }
            | Self::Dsp(DspError::NumericalInstability { .. }) => {
                ExitStatusCode::NumericalInstability
            }
            Self::ResourceLimit(_) => ExitStatusCode::ResourceLimitExceeded,
            Self::Dsp(_)
            | Self::Analysis(_)
            | Self::Io(_)
            | Self::Cancelled
            | Self::NotImplemented(_) => ExitStatusCode::IoOrRuntime,
        }
    }
}

/// Request contract for rendering a single patch (with optional macro overrides, stems,
/// seed override, variation index, and deterministic jitter application).
#[derive(Clone, Debug, Default)]
pub struct RenderRequest {
    pub macro_overrides: BTreeMap<String, f64>,
    pub stems: Vec<String>,
    pub analyze: bool,
    pub seed_override: Option<u64>,
    pub variation_index: u32,
    pub apply_jitter: bool,
    pub limits: ResourceLimits,
}

/// Formats an [`EngineError`] into a structured machine-readable JSON payload shared across
/// `physfx-cli` (`--json`) and `physfx-mcp`.
pub fn error_to_json(err: &EngineError) -> Value {
    let exit_code = err.exit_code() as u8;
    match err {
        EngineError::Graph(GraphError::SchemaValidation {
            json_pointer,
            message,
            suggestion,
        }) => json!({
            "status": "error",
            "exit_code": exit_code,
            "code": "schema_validation",
            "message": message,
            "json_pointer": json_pointer,
            "suggestion": suggestion,
        }),
        EngineError::Graph(GraphError::Expression {
            json_pointer,
            message,
        }) => json!({
            "status": "error",
            "exit_code": exit_code,
            "code": "expression_error",
            "message": message,
            "json_pointer": json_pointer,
        }),
        EngineError::Graph(GraphError::Topology(message)) => json!({
            "status": "error",
            "exit_code": exit_code,
            "code": "graph_topology",
            "message": message,
        }),
        EngineError::NumericalInstability {
            node_id,
            sample_index,
        } => json!({
            "status": "error",
            "exit_code": exit_code,
            "code": "numerical_instability",
            "message": err.to_string(),
            "node_id": node_id,
            "sample_index": sample_index,
        }),
        EngineError::Dsp(DspError::NumericalInstability { sample_offset }) => json!({
            "status": "error",
            "exit_code": exit_code,
            "code": "numerical_instability",
            "message": err.to_string(),
            "node_id": Value::Null,
            "sample_index": *sample_offset as u64,
        }),
        EngineError::ResourceLimit(message) => json!({
            "status": "error",
            "exit_code": exit_code,
            "code": "resource_limit_exceeded",
            "message": message,
        }),
        EngineError::Dsp(_) => json!({
            "status": "error",
            "exit_code": exit_code,
            "code": "dsp_error",
            "message": err.to_string(),
        }),
        EngineError::Analysis(_) => json!({
            "status": "error",
            "exit_code": exit_code,
            "code": "analysis_error",
            "message": err.to_string(),
        }),
        EngineError::Io(_) => json!({
            "status": "error",
            "exit_code": exit_code,
            "code": "io_error",
            "message": err.to_string(),
        }),
        EngineError::Cancelled => json!({
            "status": "error",
            "exit_code": exit_code,
            "code": "cancelled",
            "message": err.to_string(),
        }),
        EngineError::NotImplemented(_) => json!({
            "status": "error",
            "exit_code": exit_code,
            "code": "not_implemented",
            "message": err.to_string(),
        }),
    }
}
