#![forbid(unsafe_code)]

//! `physfx-engine`: High-level orchestrator facade shared by `physfx-cli` and `physfx-mcp`.

use std::collections::BTreeMap;

use physfx_analysis::AnalysisError;
use physfx_core::node::DspError;
use physfx_graph::GraphError;
use physfx_io::IoError;
use serde::{Deserialize, Serialize};
use thiserror::Error;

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
            Self::Dsp(_) | Self::Analysis(_) | Self::Io(_) | Self::NotImplemented(_) => {
                ExitStatusCode::IoOrRuntime
            }
        }
    }
}

/// Request contract for rendering a single patch (with optional macro overrides and stems).
#[derive(Clone, Debug, Default)]
pub struct RenderRequest {
    pub macro_overrides: BTreeMap<String, f64>,
    pub stems: Vec<String>,
    pub analyze: bool,
    pub limits: ResourceLimits,
}
