#![forbid(unsafe_code)]

//! `physfx-mcp`: Sandboxed stdio MCP server facade over `physfx-engine` (Phase 4).

use std::path::PathBuf;

use physfx_engine::ResourceLimits;
use serde::{Deserialize, Serialize};

/// Operational security & resource guardrails for `physfx mcp`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub sandbox_dir: PathBuf,
    pub limits: ResourceLimits,
}
