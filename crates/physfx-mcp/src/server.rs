//! `rmcp` MCP stdio server exposing all `physfx` capabilities (`schema`, `preset`, `validate`,
//! `render`, `batch`, `loop`, `analyze`, `optimize`) with strict directory sandboxing,
//! resource limits, cooperative cancellation, progress notifications, and optional PNG
//! spectrogram image payloads.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use physfx_engine::{
    AnalyzeFileRequest, BatchRequest, EngineError, ExecutionControl, ExitStatusCode, LoopRequest,
    LoopSweepConfig, OptimizeRequest, PlotOptions, ProgressUpdate, RenderRequest, ResourceLimits,
    SweepAxis, error_to_json, presets,
};
use physfx_graph::{GraphError, NodeRegistry, Patch};
use physfx_io::IoError;
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{
    CallToolResult, ContentBlock, Implementation, ProgressNotificationParam, ServerCapabilities,
    ServerConfig,
};
use rmcp::service::RequestContext;
use rmcp::{ErrorData, RoleServer, ServerHandler, tool, tool_handler, tool_router};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::McpServerConfig;
use crate::sandbox::SandboxPolicy;

/// Compact default spectrogram dimensions when attaching PNG images to MCP tool responses.
const MCP_DEFAULT_PLOT_WIDTH: u32 = 768;
const MCP_DEFAULT_PLOT_HEIGHT: u32 = 384;
/// Upper dimension cap for MCP inline PNG responses to avoid runaway payloads.
const MCP_MAX_PLOT_DIMENSION: u32 = 2048;

fn default_true() -> bool {
    true
}

fn default_batch_count() -> u32 {
    4
}

fn default_loop_duration_s() -> f64 {
    4.0
}

fn default_loop_warmup_s() -> f64 {
    1.0
}

fn default_loop_crossfade_ms() -> f64 {
    60.0
}

fn default_optimize_budget() -> u32 {
    200
}

// ============================================================================
// Tool Parameter Schemas (Draft 2020-12 via schemars 1.0)
// ============================================================================

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SchemaMode {
    /// Return compact catalog of all 22 built-in DSP nodes (`type`, `category`, `summary`, `ports`).
    #[default]
    List,
    /// Return full Draft 2020-12 JSON Schema for a single DSP node (`node` required).
    Node,
    /// Return the complete Draft 2020-12 Patch v2.0 + all-nodes + materials schema bundle.
    All,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SchemaToolParams {
    /// Discovery mode: `"list"` (default), `"node"`, or `"all"`.
    #[serde(default)]
    pub mode: SchemaMode,
    /// Node type name (e.g., `"FriedlanderBlast"`, `"PistonEngine1D"`). Required when `mode == "node"`.
    #[serde(default)]
    pub node: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PresetAction {
    /// List all built-in starter patches and canonical physical material modal tables.
    #[default]
    List,
    /// Return (or write inside `sandbox_dir`) a starter patch or `canonical_materials`.
    Init,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PresetToolParams {
    /// Action: `"list"` (default) or `"init"`.
    #[serde(default)]
    pub action: PresetAction,
    /// Preset name (required when `action == "init"`, e.g. `"explosion_artillery"`, `"v8_muscle_loop"`, `"canonical_materials"`).
    #[serde(default)]
    pub name: Option<String>,
    /// Optional relative or sandboxed output file path inside `sandbox_dir` to write the preset JSON.
    #[serde(default)]
    pub output_path: Option<String>,
}

/// Flexible patch input: specify exactly ONE of `patch`, `patch_json`, `patch_toml`, or `patch_path`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, JsonSchema)]
pub struct PatchSourceFields {
    /// Inline patch object (JSON). Mutually exclusive with `patch_json`, `patch_toml`, and `patch_path`.
    #[serde(default)]
    pub patch: Option<Value>,
    /// Inline `.physfx.json` string. Mutually exclusive with `patch`, `patch_toml`, and `patch_path`.
    #[serde(default)]
    pub patch_json: Option<String>,
    /// Inline `.toml` patch string. Mutually exclusive with `patch`, `patch_json`, and `patch_path`.
    #[serde(default)]
    pub patch_toml: Option<String>,
    /// Path to a `.json` or `.toml` patch file inside `sandbox_dir` or `allow_read_dirs`.
    #[serde(default)]
    pub patch_path: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ValidateToolParams {
    #[serde(flatten)]
    pub source: PatchSourceFields,
    /// Optional macro overrides (`macro_name -> value`) validated against declared `[min, max]` bounds.
    #[serde(default)]
    pub set_macros: BTreeMap<String, f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RenderToolParams {
    #[serde(flatten)]
    pub source: PatchSourceFields,
    /// Output `.wav` file path strictly inside `sandbox_dir` (relative paths are anchored at `sandbox_dir`).
    pub output_path: String,
    /// Optional macro overrides (`macro_name -> value`).
    #[serde(default)]
    pub set_macros: BTreeMap<String, f64>,
    /// Optional additional named stem outputs declared in `patch.outputs` (e.g. `["dry", "tail"]`).
    #[serde(default)]
    pub stems: Vec<String>,
    /// Compute Section 7 phase-segmented acoustic telemetry (default: `true`).
    #[serde(default = "default_true")]
    pub analyze: bool,
    /// Optional PNG spectrogram output file path strictly inside `sandbox_dir`.
    #[serde(default)]
    pub plot_path: Option<String>,
    /// When `true`, attach a compact PNG waveform + log-frequency spectrogram as MCP image content.
    #[serde(default)]
    pub include_spectrogram_image: bool,
    /// Optional spectrogram width in pixels (default 768, max 2048).
    #[serde(default)]
    pub plot_width: Option<u32>,
    /// Optional spectrogram height in pixels (default 384, max 2048).
    #[serde(default)]
    pub plot_height: Option<u32>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SweepAxisParam {
    /// Declared macro name to sweep.
    pub param: String,
    /// Ordered list of finite macro values.
    pub values: Vec<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LoopSweepParam {
    #[serde(default = "default_loop_duration_s")]
    pub duration_s: f64,
    #[serde(default = "default_loop_warmup_s")]
    pub warmup_s: f64,
    #[serde(default = "default_loop_crossfade_ms")]
    pub crossfade_ms: f64,
    #[serde(default = "default_true")]
    pub snap_cycles: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BatchToolParams {
    #[serde(flatten)]
    pub source: PatchSourceFields,
    /// Output directory strictly inside `sandbox_dir` where WAV files and optional `manifest.json` are written.
    pub out_dir: String,
    /// Number of randomized variations to generate when `sweep` is empty (default: `4`).
    #[serde(default = "default_batch_count")]
    pub count: u32,
    /// Optional global seed override.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Optional named stem outputs to export alongside each variation/sweep point.
    #[serde(default)]
    pub stems: Vec<String>,
    /// Optional base macro overrides.
    #[serde(default)]
    pub set_macros: BTreeMap<String, f64>,
    /// Write `manifest.json` alongside rendered files (default: `true`).
    #[serde(default = "default_true")]
    pub manifest: bool,
    /// Optional RTPC sweep axes (Cartesian product rendered instead of randomized jitter variations).
    #[serde(default)]
    pub sweep: Vec<SweepAxisParam>,
    /// Optional seamless loop configuration for phase-aligned RTPC loop sweeps or loop variations.
    #[serde(default)]
    pub loop_mode: Option<LoopSweepParam>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LoopToolParams {
    #[serde(flatten)]
    pub source: PatchSourceFields,
    /// Output `.wav` file path strictly inside `sandbox_dir`.
    pub output_path: String,
    /// Target loop duration in seconds before cycle snapping (default: `4.0`).
    #[serde(default = "default_loop_duration_s")]
    pub duration_s: f64,
    /// Warmup duration in seconds discarded before loop capture (default: `1.0`).
    #[serde(default = "default_loop_warmup_s")]
    pub warmup_s: f64,
    /// Equal-power/phase-coherent splice crossfade duration in milliseconds (default: `60.0`).
    #[serde(default = "default_loop_crossfade_ms")]
    pub crossfade_ms: f64,
    /// Snap loop duration to integer cycles of upstream `PeriodicSource` nodes or autocorrelation (default: `true`).
    #[serde(default = "default_true")]
    pub snap_cycles: bool,
    /// Optional named stem outputs.
    #[serde(default)]
    pub stems: Vec<String>,
    /// Optional macro overrides.
    #[serde(default)]
    pub set_macros: BTreeMap<String, f64>,
    /// Optional global seed override.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Compute full Section 7 telemetry (default: `true`).
    #[serde(default = "default_true")]
    pub analyze: bool,
    /// Optional PNG spectrogram output path strictly inside `sandbox_dir`.
    #[serde(default)]
    pub plot_path: Option<String>,
    /// When `true`, attach a compact PNG spectrogram as MCP image content.
    #[serde(default)]
    pub include_spectrogram_image: bool,
    /// Optional spectrogram width in pixels (default 768, max 2048).
    #[serde(default)]
    pub plot_width: Option<u32>,
    /// Optional spectrogram height in pixels (default 384, max 2048).
    #[serde(default)]
    pub plot_height: Option<u32>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnalyzeToolParams {
    /// Target audio file path (`.wav`/`.flac`/`.ogg`) inside `sandbox_dir` or `allow_read_dirs`.
    pub target_path: String,
    /// Optional reference audio file path inside `sandbox_dir` or `allow_read_dirs` for onset-aligned MR-STFT & directional deltas.
    #[serde(default)]
    pub reference_path: Option<String>,
    /// Optional PNG spectrogram (or 3-panel diff spectrogram) output path strictly inside `sandbox_dir`.
    #[serde(default)]
    pub plot_path: Option<String>,
    /// When `true`, attach the PNG spectrogram (or 3-panel reference diff) as MCP image content.
    #[serde(default)]
    pub include_spectrogram_image: bool,
    /// Optional spectrogram width in pixels (default 768, max 2048).
    #[serde(default)]
    pub plot_width: Option<u32>,
    /// Optional spectrogram height in pixels (default 384, max 2048).
    #[serde(default)]
    pub plot_height: Option<u32>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OptimizeToolParams {
    #[serde(flatten)]
    pub source: PatchSourceFields,
    /// Reference audio file path inside `sandbox_dir` or `allow_read_dirs`.
    pub reference_path: String,
    /// Parameter patterns to optimize (e.g., `["macros.*"]` or `["nodes.blast.params.decay_alpha"]`).
    pub params: Vec<String>,
    /// Maximum total render evaluations (default: `200`, capped by `max_optimize_budget`).
    #[serde(default = "default_optimize_budget")]
    pub budget: u32,
    /// Deterministic CMA-ES PRNG seed (default: `0`).
    #[serde(default)]
    pub seed: u64,
    /// Output tuned `.physfx.json` patch file path strictly inside `sandbox_dir`.
    pub output_path: String,
}

// ============================================================================
// MCP Server Implementation
// ============================================================================

/// Sandboxed MCP server exposing all `physfx` procedural physics audio tools.
#[derive(Clone)]
pub struct PhysfxMcpServer {
    sandbox: Arc<SandboxPolicy>,
    limits: ResourceLimits,
    registry: Arc<NodeRegistry>,
    tool_router: ToolRouter<Self>,
}

impl PhysfxMcpServer {
    /// Creates a new sandboxed MCP server from `config`, validating and canonicalizing
    /// `sandbox_dir` and all `allow_read_dirs` up front.
    pub fn new(config: McpServerConfig) -> Result<Self, EngineError> {
        validate_limits_config(&config.limits)?;
        let sandbox = Arc::new(SandboxPolicy::new(
            &config.sandbox_dir,
            &config.allow_read_dirs,
        )?);
        let registry = Arc::new(physfx_graph::default_registry());
        Ok(Self {
            sandbox,
            limits: config.limits,
            registry,
            tool_router: Self::tool_router(),
        })
    }

    /// Returns the active canonicalized [`SandboxPolicy`].
    pub fn sandbox(&self) -> &SandboxPolicy {
        &self.sandbox
    }

    /// Returns the active [`ResourceLimits`].
    pub fn limits(&self) -> &ResourceLimits {
        &self.limits
    }
}

#[tool_router]
impl PhysfxMcpServer {
    /// Inspect the built-in DSP node catalog (`mode="list"`), a single node's Draft 2020-12
    /// JSON Schema (`mode="node"`), or the complete Patch v2.0 schema bundle (`mode="all"`).
    #[tool(
        name = "schema",
        description = "Inspect physfx node catalog (mode='list'), per-node Draft 2020-12 JSON Schema (mode='node', node='<Name>'), or complete Patch v2.0 schema bundle (mode='all').",
        annotations(read_only_hint = true, idempotent_hint = true, open_world_hint = false)
    )]
    async fn schema(
        &self,
        Parameters(params): Parameters<SchemaToolParams>,
    ) -> Result<CallToolResult, ErrorData> {
        let value = match params.mode {
            SchemaMode::List => {
                let entries: Vec<Value> = self
                    .registry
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
                Value::Array(entries)
            }
            SchemaMode::Node => {
                let Some(node_name) = params.node.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
                    return Ok(invalid_args_result(
                        "`node` is required when schema mode is `node`",
                    ));
                };
                match self.registry.node_json_schema(node_name) {
                    Some(schema) => schema,
                    None => {
                        let suggestion = self.registry.suggest_node_type(node_name);
                        let err = EngineError::Graph(GraphError::SchemaValidation {
                            json_pointer: "/nodes".to_string(),
                            message: format!("unknown node type `{node_name}`"),
                            suggestion,
                        });
                        return Ok(engine_error_result(&err));
                    }
                }
            }
            SchemaMode::All => physfx_graph::full_schema_bundle(&self.registry),
        };
        Ok(json_success_result(&value, None))
    }

    /// List built-in starter patches and canonical material tables (`action="list"`), or
    /// retrieve / write one to `sandbox_dir` (`action="init"`).
    #[tool(
        name = "preset",
        description = "List built-in starter patches and canonical physical material modal tables (action='list'), or initialize a starter patch/material table inline or to a sandboxed output_path (action='init').",
        annotations(open_world_hint = false)
    )]
    async fn preset(
        &self,
        Parameters(params): Parameters<PresetToolParams>,
    ) -> Result<CallToolResult, ErrorData> {
        match params.action {
            PresetAction::List => {
                let catalog = presets::list_presets_json();
                Ok(json_success_result(&catalog, None))
            }
            PresetAction::Init => {
                let Some(name) = params.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
                    return Ok(invalid_args_result(
                        "`name` is required when preset action is `init`",
                    ));
                };
                let resolved = match presets::resolve_preset(name) {
                    Ok(res) => res,
                    Err(err) => return Ok(engine_error_result(&err)),
                };
                if let Some(raw_out) = params.output_path.as_deref() {
                    let out_path = match self.sandbox.resolve_write_file(raw_out, "output_path") {
                        Ok(p) => p,
                        Err(err) => return Ok(engine_error_result(&err)),
                    };
                    if let Err(err) = self
                        .sandbox
                        .ensure_write_parent_dir(&out_path, "output_path")
                    {
                        return Ok(engine_error_result(&err));
                    }
                    if let Err(e) = std::fs::write(&out_path, resolved.contents.as_bytes()) {
                        return Ok(engine_error_result(&EngineError::Io(IoError::Io(e))));
                    }
                    let payload = json!({
                        "status": "ok",
                        "preset": resolved.name,
                        "kind": resolved.kind,
                        "output_path": out_path.to_string_lossy(),
                    });
                    Ok(json_success_result(&payload, None))
                } else {
                    let parsed_doc: Value = serde_json::from_str(&resolved.contents)
                        .unwrap_or_else(|_| Value::String(resolved.contents.clone()));
                    let payload = json!({
                        "status": "ok",
                        "preset": resolved.name,
                        "kind": resolved.kind,
                        "document": parsed_doc,
                    });
                    Ok(json_success_result(&payload, None))
                }
            }
        }
    }

    /// Validate patch syntax (`deny_unknown_fields`), bounds, macro expressions, DAG topology,
    /// and PDC latency without rendering audio.
    #[tool(
        name = "validate",
        description = "Strictly validate a patch (inline JSON/TOML or sandboxed file) for schema, bounds, expressions, DAG acyclicity, port types, resource limits, and PDC latency without rendering.",
        annotations(read_only_hint = true, idempotent_hint = true, open_world_hint = false)
    )]
    async fn validate(
        &self,
        Parameters(params): Parameters<ValidateToolParams>,
    ) -> Result<CallToolResult, ErrorData> {
        if let Err(msg) = validate_macro_override_values(&params.set_macros) {
            return Ok(invalid_args_result(&msg));
        }
        let loaded = match load_patch_source(&params.source, &self.sandbox) {
            Ok(loaded) => loaded,
            Err(res) => return Ok(res),
        };
        let registry = Arc::clone(&self.registry);
        let limits = self.limits.clone();
        let macros = params.set_macros;

        let res = tokio::task::spawn_blocking(move || {
            physfx_engine::validate_patch_with_registry(&loaded.patch, &registry, &macros, &limits)
        })
        .await
        .map_err(|e| ErrorData::internal_error(format!("validate worker failed: {e}"), None))?;

        match res {
            Ok(report) => Ok(json_success_result(&json!(report), None)),
            Err(err) => Ok(engine_error_result(&err)),
        }
    }

    /// Render a patch to WAV (with optional stems, acoustic telemetry, PNG plot file, and inline
    /// PNG spectrogram image attachment).
    #[tool(
        name = "render",
        description = "Render a declarative patch (inline JSON/TOML or sandboxed file) to WAV inside sandbox_dir, with optional stems, Section 7 acoustic telemetry, PNG spectrogram file, and inline MCP image payload.",
        annotations(open_world_hint = false)
    )]
    async fn render(
        &self,
        Parameters(params): Parameters<RenderToolParams>,
    ) -> Result<CallToolResult, ErrorData> {
        if let Err(msg) = validate_macro_override_values(&params.set_macros) {
            return Ok(invalid_args_result(&msg));
        }
        let plot_opts = match build_plot_options(params.plot_width, params.plot_height) {
            Ok(opts) => opts,
            Err(msg) => return Ok(invalid_args_result(&msg)),
        };

        let out_path = match self
            .sandbox
            .resolve_write_file(&params.output_path, "output_path")
        {
            Ok(p) => p,
            Err(err) => return Ok(engine_error_result(&err)),
        };
        let plot_path = match &params.plot_path {
            Some(raw) => match self.sandbox.resolve_write_file(raw, "plot_path") {
                Ok(p) => Some(p),
                Err(err) => return Ok(engine_error_result(&err)),
            },
            None => None,
        };
        // Pre-validate every derived stem output path before rendering.
        for stem in &params.stems {
            let trimmed = stem.trim();
            if trimmed.is_empty() {
                return Ok(invalid_args_result("empty stem name in `stems`"));
            }
            let stem_path = physfx_engine::stem_output_path(&out_path, trimmed);
            if let Err(err) = self
                .sandbox
                .validate_derived_write_file(&stem_path, "stem output_path")
            {
                return Ok(engine_error_result(&err));
            }
        }

        let loaded = match load_patch_source(&params.source, &self.sandbox) {
            Ok(loaded) => loaded,
            Err(res) => return Ok(res),
        };

        let sandbox = Arc::clone(&self.sandbox);
        let registry = Arc::clone(&self.registry);
        let limits = self.limits.clone();
        let stems: Vec<String> = params
            .stems
            .into_iter()
            .map(|s| s.trim().to_string())
            .collect();
        let set_macros = params.set_macros;
        let analyze = params.analyze;
        let include_img = params.include_spectrogram_image;

        let res = tokio::task::spawn_blocking(move || -> Result<(Value, Option<Vec<u8>>), EngineError> {
            let req = RenderRequest {
                macro_overrides: set_macros,
                stems,
                analyze,
                limits,
                ..RenderRequest::default()
            };
            let mut rendered = physfx_engine::render_patch_with_registry(
                &loaded.patch,
                Some(&loaded.raw_bytes),
                &registry,
                &req,
            )?;

            sandbox.ensure_write_parent_dir(&out_path, "output_path")?;
            let written =
                physfx_engine::write_render_outputs(&loaded.patch, &mut rendered, &out_path)?;

            let png_bytes = if include_img || plot_path.is_some() {
                let bytes = physfx_engine::render_plot_png_bytes(&rendered, &plot_opts)?;
                if let Some(pp) = &plot_path {
                    sandbox.ensure_write_parent_dir(pp, "plot_path")?;
                    std::fs::write(pp, &bytes).map_err(IoError::Io)?;
                }
                include_img.then_some(bytes)
            } else {
                None
            };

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
            if let Some(pp) = &plot_path
                && let Some(obj) = payload.as_object_mut()
            {
                obj.insert("plot_path".to_string(), json!(pp.to_string_lossy()));
            }
            if let Some(telemetry) = &rendered.telemetry
                && let Some(obj) = payload.as_object_mut()
            {
                obj.insert("telemetry".to_string(), json!(telemetry));
            }

            Ok((payload, png_bytes))
        })
        .await
        .map_err(|e| ErrorData::internal_error(format!("render worker failed: {e}"), None))?;

        match res {
            Ok((payload, png)) => Ok(json_success_result(&payload, png.as_deref())),
            Err(err) => Ok(engine_error_result(&err)),
        }
    }

    /// Generate N deterministic jitter variations or phase-aligned RTPC sweeps in parallel
    /// (`rayon`) with MCP progress notifications and cancellation support.
    #[tool(
        name = "batch",
        description = "Generate N randomized variations or Cartesian RTPC sweeps (with optional seamless loop mode and manifest.json) into a sandboxed out_dir. Emits MCP progress notifications and honors cancellation tokens.",
        annotations(open_world_hint = false)
    )]
    async fn batch(
        &self,
        Parameters(params): Parameters<BatchToolParams>,
        ctx: RequestContext<RoleServer>,
    ) -> Result<CallToolResult, ErrorData> {
        if let Err(msg) = validate_macro_override_values(&params.set_macros) {
            return Ok(invalid_args_result(&msg));
        }
        for axis in &params.sweep {
            if axis.param.trim().is_empty() {
                return Ok(invalid_args_result("sweep axis `param` must not be empty"));
            }
            if axis.values.iter().any(|v| !v.is_finite()) {
                return Ok(invalid_args_result(&format!(
                    "sweep axis `{}` contains non-finite value",
                    axis.param
                )));
            }
        }
        let out_dir = match self.sandbox.resolve_write_dir(&params.out_dir, "out_dir") {
            Ok(p) => p,
            Err(err) => return Ok(engine_error_result(&err)),
        };

        let loaded = match load_patch_source(&params.source, &self.sandbox) {
            Ok(loaded) => loaded,
            Err(res) => return Ok(res),
        };

        let stems: Vec<String> = params
            .stems
            .into_iter()
            .map(|s| s.trim().to_string())
            .collect();
        if stems.iter().any(String::is_empty) {
            return Ok(invalid_args_result("empty stem name in `stems`"));
        }

        let sweep: Vec<SweepAxis> = params
            .sweep
            .into_iter()
            .map(|a| SweepAxis {
                param: a.param.trim().to_string(),
                values: a.values,
            })
            .collect();
        let loop_mode = params.loop_mode.map(|l| LoopSweepConfig {
            duration_s: l.duration_s,
            warmup_s: l.warmup_s,
            crossfade_ms: l.crossfade_ms,
            snap_cycles: l.snap_cycles,
        });

        let batch_req = BatchRequest {
            count: params.count,
            seed_override: params.seed,
            macro_overrides: params.set_macros,
            stems,
            write_manifest: params.manifest,
            sweep,
            loop_mode,
            limits: self.limits.clone(),
        };

        let registry = Arc::clone(&self.registry);
        let res = run_blocking_with_progress_and_cancel(ctx, move |control| {
            physfx_engine::render_batch_with_control(
                &loaded.patch,
                Some(&loaded.raw_bytes),
                &registry,
                &out_dir,
                &batch_req,
                &control,
            )
        })
        .await?;

        match res {
            Ok(report) => Ok(json_success_result(&json!(report), None)),
            Err(err) => Ok(engine_error_result(&err)),
        }
    }

    /// Render a continuous patch into a phase-coherent seamless loop with cycle snapping,
    /// `loop_seam_click_db` check, `smpl` WAV chunk embedding, and optional spectrogram image.
    #[tool(
        name = "loop",
        description = "Render continuous physics sources into phase-coherent, click-free seamless loops with PeriodicSource/autocorrelation cycle snapping, WAV smpl chunk embedding, optional telemetry, and optional inline PNG spectrogram.",
        annotations(open_world_hint = false)
    )]
    async fn render_loop(
        &self,
        Parameters(params): Parameters<LoopToolParams>,
    ) -> Result<CallToolResult, ErrorData> {
        if let Err(msg) = validate_macro_override_values(&params.set_macros) {
            return Ok(invalid_args_result(&msg));
        }
        let plot_opts = match build_plot_options(params.plot_width, params.plot_height) {
            Ok(opts) => opts,
            Err(msg) => return Ok(invalid_args_result(&msg)),
        };

        let out_path = match self
            .sandbox
            .resolve_write_file(&params.output_path, "output_path")
        {
            Ok(p) => p,
            Err(err) => return Ok(engine_error_result(&err)),
        };
        let plot_path = match &params.plot_path {
            Some(raw) => match self.sandbox.resolve_write_file(raw, "plot_path") {
                Ok(p) => Some(p),
                Err(err) => return Ok(engine_error_result(&err)),
            },
            None => None,
        };
        for stem in &params.stems {
            let trimmed = stem.trim();
            if trimmed.is_empty() {
                return Ok(invalid_args_result("empty stem name in `stems`"));
            }
            let stem_path = physfx_engine::stem_output_path(&out_path, trimmed);
            if let Err(err) = self
                .sandbox
                .validate_derived_write_file(&stem_path, "stem output_path")
            {
                return Ok(engine_error_result(&err));
            }
        }

        let loaded = match load_patch_source(&params.source, &self.sandbox) {
            Ok(loaded) => loaded,
            Err(res) => return Ok(res),
        };

        let sandbox = Arc::clone(&self.sandbox);
        let registry = Arc::clone(&self.registry);
        let limits = self.limits.clone();
        let stems: Vec<String> = params
            .stems
            .into_iter()
            .map(|s| s.trim().to_string())
            .collect();
        let include_img = params.include_spectrogram_image;

        let req = LoopRequest {
            duration_s: params.duration_s,
            warmup_s: params.warmup_s,
            crossfade_ms: params.crossfade_ms,
            snap_cycles: params.snap_cycles,
            macro_overrides: params.set_macros,
            stems,
            seed_override: params.seed,
            analyze: params.analyze,
            limits,
        };

        let res = tokio::task::spawn_blocking(move || -> Result<(Value, Option<Vec<u8>>), EngineError> {
            let mut loop_out = physfx_engine::render_loop_with_registry(
                &loaded.patch,
                Some(&loaded.raw_bytes),
                &registry,
                &req,
            )?;

            sandbox.ensure_write_parent_dir(&out_path, "output_path")?;
            let written =
                physfx_engine::write_loop_outputs(&loaded.patch, &mut loop_out, &out_path)?;

            let png_bytes = if include_img || plot_path.is_some() {
                let bytes = physfx_engine::render_plot_png_bytes(&loop_out.render, &plot_opts)?;
                if let Some(pp) = &plot_path {
                    sandbox.ensure_write_parent_dir(pp, "plot_path")?;
                    std::fs::write(pp, &bytes).map_err(IoError::Io)?;
                }
                include_img.then_some(bytes)
            } else {
                None
            };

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
            if let Some(pp) = &plot_path
                && let Some(obj) = payload.as_object_mut()
            {
                obj.insert("plot_path".to_string(), json!(pp.to_string_lossy()));
            }
            if let Some(telemetry) = &loop_out.render.telemetry
                && let Some(obj) = payload.as_object_mut()
            {
                obj.insert("telemetry".to_string(), json!(telemetry));
            }

            Ok((payload, png_bytes))
        })
        .await
        .map_err(|e| ErrorData::internal_error(format!("loop worker failed: {e}"), None))?;

        match res {
            Ok((payload, png)) => Ok(json_success_result(&payload, png.as_deref())),
            Err(err) => Ok(engine_error_result(&err)),
        }
    }

    /// Analyze any audio file (`.wav`/`.flac`/`.ogg`) inside allowed read directories with
    /// optional onset-aligned `--reference` MR-STFT diff and optional PNG spectrogram image.
    #[tool(
        name = "analyze",
        description = "Compute Section 7 acoustic telemetry on a sandboxed/readable audio file, with optional cross-sample-rate reference diff (MR-STFT, Log-Mel, signed directional deltas) and optional PNG spectrogram / 3-panel diff image.",
        annotations(open_world_hint = false)
    )]
    async fn analyze(
        &self,
        Parameters(params): Parameters<AnalyzeToolParams>,
    ) -> Result<CallToolResult, ErrorData> {
        let plot_opts = match build_plot_options(params.plot_width, params.plot_height) {
            Ok(opts) => opts,
            Err(msg) => return Ok(invalid_args_result(&msg)),
        };

        let target_path = match self
            .sandbox
            .resolve_read_file(&params.target_path, "target_path")
        {
            Ok(p) => p,
            Err(err) => return Ok(engine_error_result(&err)),
        };
        let reference_path = match &params.reference_path {
            Some(raw) => match self.sandbox.resolve_read_file(raw, "reference_path") {
                Ok(p) => Some(p),
                Err(err) => return Ok(engine_error_result(&err)),
            },
            None => None,
        };
        let plot_path = match &params.plot_path {
            Some(raw) => match self.sandbox.resolve_write_file(raw, "plot_path") {
                Ok(p) => Some(p),
                Err(err) => return Ok(engine_error_result(&err)),
            },
            None => None,
        };

        let sandbox = Arc::clone(&self.sandbox);
        let include_img = params.include_spectrogram_image;

        let res = tokio::task::spawn_blocking(move || -> Result<(Value, Option<Vec<u8>>), EngineError> {
            if let Some(pp) = &plot_path {
                sandbox.ensure_write_parent_dir(pp, "plot_path")?;
            }
            let req = AnalyzeFileRequest {
                target_path,
                reference_path,
                plot_path: plot_path.clone(),
                plot_options: plot_opts,
            };
            let (report, png_bytes) =
                physfx_engine::analyze_audio_file_with_plot_bytes(&req, include_img)?;
            let mut payload = json!(report);
            if let Some(pp) = &plot_path
                && let Some(obj) = payload.as_object_mut()
            {
                obj.insert("plot_path".to_string(), json!(pp.to_string_lossy()));
            }
            Ok((payload, png_bytes))
        })
        .await
        .map_err(|e| ErrorData::internal_error(format!("analyze worker failed: {e}"), None))?;

        match res {
            Ok((payload, png)) => Ok(json_success_result(&payload, png.as_deref())),
            Err(err) => Ok(engine_error_result(&err)),
        }
    }

    /// Optimize patch macros or node parameters against a reference audio file via deterministic
    /// parallel CMA-ES (`rayon`), emitting MCP progress notifications and honoring cancellation.
    #[tool(
        name = "optimize",
        description = "Tune specified macros or node params via deterministic parallel CMA-ES to minimize perceptual MR-STFT + Log-Mel + envelope loss against a reference audio file, writing the tuned patch inside sandbox_dir. Emits MCP progress notifications and honors cancellation tokens.",
        annotations(open_world_hint = false)
    )]
    async fn optimize(
        &self,
        Parameters(params): Parameters<OptimizeToolParams>,
        ctx: RequestContext<RoleServer>,
    ) -> Result<CallToolResult, ErrorData> {
        let reference_path = match self
            .sandbox
            .resolve_read_file(&params.reference_path, "reference_path")
        {
            Ok(p) => p,
            Err(err) => return Ok(engine_error_result(&err)),
        };
        let output_path = match self
            .sandbox
            .resolve_write_file(&params.output_path, "output_path")
        {
            Ok(p) => p,
            Err(err) => return Ok(engine_error_result(&err)),
        };

        let loaded = match load_patch_source(&params.source, &self.sandbox) {
            Ok(loaded) => loaded,
            Err(res) => return Ok(res),
        };

        let req = OptimizeRequest {
            reference_path,
            param_patterns: params.params,
            budget: params.budget,
            seed: params.seed,
            limits: self.limits.clone(),
        };

        let sandbox = Arc::clone(&self.sandbox);
        let registry = Arc::clone(&self.registry);

        let res = run_blocking_with_progress_and_cancel(ctx, move |control| {
            let (tuned_patch, mut report) = physfx_engine::optimize_patch_with_control(
                &loaded.patch,
                Some(&loaded.raw_bytes),
                &registry,
                &req,
                &control,
            )?;

            if control.is_cancelled() {
                return Err(EngineError::Cancelled);
            }

            sandbox.ensure_write_parent_dir(&output_path, "output_path")?;
            let mut patch_json =
                serde_json::to_string_pretty(&tuned_patch).map_err(IoError::Serialize)?;
            patch_json.push('\n');
            std::fs::write(&output_path, patch_json.as_bytes()).map_err(IoError::Io)?;
            report.output_path = Some(output_path.to_string_lossy().into_owned());

            Ok(report)
        })
        .await?;

        match res {
            Ok(report) => Ok(json_success_result(&json!(report), None)),
            Err(err) => Ok(engine_error_result(&err)),
        }
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for PhysfxMcpServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("physfx", env!("CARGO_PKG_VERSION")))
            .with_instructions(
                "Deterministic procedural physics audio engine (`physfx`). Use `schema` (mode='list' or 'node') and `preset` to discover nodes and starter patches, `validate` to verify patches, `render` / `loop` / `batch` to generate WAV assets inside sandbox_dir, `analyze` to inspect acoustic telemetry and reference diffs, and `optimize` for CMA-ES parameter fitting.",
            )
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

struct LoadedMcpPatch {
    patch: Patch,
    raw_bytes: Vec<u8>,
}

fn load_patch_source(
    src: &PatchSourceFields,
    sandbox: &SandboxPolicy,
) -> Result<LoadedMcpPatch, CallToolResult> {
    let specified = usize::from(src.patch.is_some())
        + usize::from(src.patch_json.is_some())
        + usize::from(src.patch_toml.is_some())
        + usize::from(src.patch_path.is_some());

    if specified == 0 {
        return Err(invalid_args_result(
            "missing patch input: specify exactly one of `patch`, `patch_json`, `patch_toml`, or `patch_path`",
        ));
    }
    if specified > 1 {
        return Err(invalid_args_result(
            "conflicting patch inputs: specify only one of `patch`, `patch_json`, `patch_toml`, or `patch_path`",
        ));
    }

    if let Some(val) = &src.patch {
        let json_text = match serde_json::to_string(val) {
            Ok(s) => s,
            Err(e) => return Err(engine_error_result(&EngineError::Io(IoError::Serialize(e)))),
        };
        let patch = physfx_graph::parse_patch_json(&json_text)
            .map_err(|e| engine_error_result(&EngineError::Graph(e)))?;
        return Ok(LoadedMcpPatch {
            patch,
            raw_bytes: json_text.into_bytes(),
        });
    }

    if let Some(json_text) = &src.patch_json {
        let patch = physfx_graph::parse_patch_json(json_text)
            .map_err(|e| engine_error_result(&EngineError::Graph(e)))?;
        return Ok(LoadedMcpPatch {
            patch,
            raw_bytes: json_text.as_bytes().to_vec(),
        });
    }

    if let Some(toml_text) = &src.patch_toml {
        let patch = physfx_graph::parse_patch_toml(toml_text)
            .map_err(|e| engine_error_result(&EngineError::Graph(e)))?;
        return Ok(LoadedMcpPatch {
            patch,
            raw_bytes: toml_text.as_bytes().to_vec(),
        });
    }

    let raw_path = src.patch_path.as_deref().expect("checked specified == 1");
    let resolved: PathBuf = sandbox
        .resolve_read_file(raw_path, "patch_path")
        .map_err(|e| engine_error_result(&e))?;
    let raw_bytes = std::fs::read(&resolved)
        .map_err(|e| engine_error_result(&EngineError::Io(IoError::Io(e))))?;
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| {
        engine_error_result(&EngineError::Io(IoError::InvalidInput(format!(
            "patch file is not valid UTF-8: {e}"
        ))))
    })?;

    let ext = resolved
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    let patch = match ext.as_deref() {
        Some("toml") => physfx_graph::parse_patch_toml(text),
        Some("json") => physfx_graph::parse_patch_json(text),
        _ => {
            let trimmed = text.trim_start_matches('\u{feff}').trim_start();
            if trimmed.starts_with('{') {
                physfx_graph::parse_patch_json(text)
            } else {
                physfx_graph::parse_patch_toml(text)
            }
        }
    }
    .map_err(|e| engine_error_result(&EngineError::Graph(e)))?;

    Ok(LoadedMcpPatch { patch, raw_bytes })
}

fn validate_limits_config(limits: &ResourceLimits) -> Result<(), EngineError> {
    if !limits.max_duration_s.is_finite() || limits.max_duration_s <= 0.0 {
        return Err(EngineError::ResourceLimit(format!(
            "max_duration_s must be finite and > 0.0, got {}",
            limits.max_duration_s
        )));
    }
    if limits.max_sample_rate == 0 {
        return Err(EngineError::ResourceLimit(
            "max_sample_rate must be > 0".to_string(),
        ));
    }
    if limits.max_batch_count == 0 {
        return Err(EngineError::ResourceLimit(
            "max_batch_count must be > 0".to_string(),
        ));
    }
    if limits.max_optimize_budget == 0 {
        return Err(EngineError::ResourceLimit(
            "max_optimize_budget must be > 0".to_string(),
        ));
    }
    Ok(())
}

fn validate_macro_override_values(macros: &BTreeMap<String, f64>) -> Result<(), String> {
    for (k, v) in macros {
        if k.trim().is_empty() || k.chars().any(char::is_whitespace) {
            return Err(format!("invalid macro name `{k}` in `set_macros`"));
        }
        if !v.is_finite() {
            return Err(format!(
                "non-finite value for macro `{k}` in `set_macros` (NaN/Inf disallowed)"
            ));
        }
    }
    Ok(())
}

fn build_plot_options(width: Option<u32>, height: Option<u32>) -> Result<PlotOptions, String> {
    let w = width.unwrap_or(MCP_DEFAULT_PLOT_WIDTH);
    let h = height.unwrap_or(MCP_DEFAULT_PLOT_HEIGHT);
    if w == 0 || h == 0 {
        return Err(format!("invalid plot dimensions {w}x{h}: must be > 0"));
    }
    if w > MCP_MAX_PLOT_DIMENSION || h > MCP_MAX_PLOT_DIMENSION {
        return Err(format!(
            "plot dimensions {w}x{h} exceed MCP maximum {MCP_MAX_PLOT_DIMENSION}x{MCP_MAX_PLOT_DIMENSION}"
        ));
    }
    Ok(PlotOptions {
        width: w,
        height: h,
        ..PlotOptions::default()
    })
}

fn json_success_result(payload: &Value, png_bytes: Option<&[u8]>) -> CallToolResult {
    let text = serde_json::to_string_pretty(payload).unwrap_or_else(|_| payload.to_string());
    let mut blocks = Vec::with_capacity(if png_bytes.is_some() { 2 } else { 1 });
    blocks.push(ContentBlock::text(text));
    if let Some(png) = png_bytes {
        let b64 = BASE64_STANDARD.encode(png);
        blocks.push(ContentBlock::image(b64, "image/png"));
    }
    CallToolResult::success(blocks)
}

fn engine_error_result(err: &EngineError) -> CallToolResult {
    let payload = error_to_json(err);
    let text = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
    CallToolResult::error(vec![ContentBlock::text(text)])
}

fn invalid_args_result(message: &str) -> CallToolResult {
    let payload = json!({
        "status": "error",
        "exit_code": ExitStatusCode::InvalidArgs as u8,
        "code": "invalid_args",
        "message": message,
    });
    let text = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
    CallToolResult::error(vec![ContentBlock::text(text)])
}

/// Runs a blocking parallel `physfx-engine` operation off the async runtime thread while
/// forwarding cooperative cancellation from `ctx.ct` and streaming MCP `notifications/progress`
/// updates whenever the client supplied a `progressToken` in request `_meta`.
async fn run_blocking_with_progress_and_cancel<T, F>(
    ctx: RequestContext<RoleServer>,
    work: F,
) -> Result<Result<T, EngineError>, ErrorData>
where
    T: Send + 'static,
    F: FnOnce(ExecutionControl) -> Result<T, EngineError> + Send + 'static,
{
    let cancel_flag = Arc::new(AtomicBool::new(ctx.ct.is_cancelled()));
    let cancel_flag_watcher = Arc::clone(&cancel_flag);
    let ct_watcher = ctx.ct.clone();
    let cancel_watcher = tokio::spawn(async move {
        ct_watcher.cancelled().await;
        cancel_flag_watcher.store(true, Ordering::SeqCst);
    });

    let progress_token = ctx.meta.get_progress_token();
    let peer = ctx.peer.clone();

    let (on_progress, progress_task) = if let Some(token) = progress_token {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ProgressUpdate>();
        let cb: physfx_engine::ProgressCallback = Arc::new(move |update| {
            let _ = tx.send(update);
        });
        let forwarder = tokio::spawn(async move {
            while let Some(update) = rx.recv().await {
                let mut param = ProgressNotificationParam::new(token.clone(), update.completed as f64)
                    .with_total(update.total as f64);
                if let Some(msg) = update.message {
                    param = param.with_message(msg);
                }
                let _ = peer.notify_progress(param).await;
            }
        });
        (Some(cb), Some(forwarder))
    } else {
        (None, None)
    };

    let control = ExecutionControl {
        cancel_flag: Some(cancel_flag),
        on_progress,
    };

    let join_res = tokio::task::spawn_blocking(move || work(control))
        .await
        .map_err(|e| ErrorData::internal_error(format!("worker task panicked: {e}"), None));

    cancel_watcher.abort();
    if let Some(task) = progress_task {
        // Blocking closure dropped `control` (and `tx`), so `rx` closes cleanly once flushed.
        let _ = task.await;
    }

    join_res
}
