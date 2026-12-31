#![forbid(unsafe_code)]

//! `physfx-mcp`: Sandboxed stdio MCP server facade over `physfx-engine` (Phase 4).
//!
//! Isolates `rmcp` and `tokio` inside this crate while exposing deterministic procedural
//! audio synthesis, telemetry, seamless looping, batch variations, RTPC sweeps, and CMA-ES
//! optimization to AI agents over JSON-RPC stdio.

pub mod sandbox;
pub mod server;

use std::path::PathBuf;

use physfx_engine::{EngineError, ResourceLimits};
use rmcp::ServiceExt;
use serde::{Deserialize, Serialize};

pub use sandbox::SandboxPolicy;
pub use server::PhysfxMcpServer;

/// Operational security & resource guardrails for `physfx mcp`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct McpServerConfig {
    /// Directory confining all file writes (created if absent, canonicalized at startup).
    pub sandbox_dir: PathBuf,
    /// Optional additional read-only directories allowed for reading patches and reference audio.
    #[serde(default)]
    pub allow_read_dirs: Vec<PathBuf>,
    /// Operational resource caps preventing OOMs or runaway CPU usage.
    pub limits: ResourceLimits,
}

/// Runs the sandboxed MCP server over stdio on an existing Tokio runtime until EOF or shutdown.
pub async fn serve_stdio(config: McpServerConfig) -> Result<(), EngineError> {
    let server = PhysfxMcpServer::new(config)?;
    let transport = rmcp::transport::io::stdio_pipes();
    let running = server.serve(transport).await.map_err(|e| {
        EngineError::Io(physfx_io::IoError::InvalidInput(format!(
            "failed to initialize MCP stdio transport: {e}"
        )))
    })?;
    running.waiting().await.map_err(|e| {
        EngineError::Io(physfx_io::IoError::InvalidInput(format!(
            "MCP stdio server terminated abnormally: {e}"
        )))
    })?;
    Ok(())
}

/// Synchronous entry point used by `physfx-cli` so `tokio` and `rmcp` remain strictly isolated
/// inside `physfx-mcp`.
pub fn run_stdio_blocking(config: McpServerConfig) -> Result<(), EngineError> {
    // Validate sandbox and limits eagerly before building the Tokio runtime.
    let server = PhysfxMcpServer::new(config)?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(physfx_io::IoError::Io)?;
    rt.block_on(async move {
        let transport = rmcp::transport::io::stdio_pipes();
        let running = server.serve(transport).await.map_err(|e| {
            EngineError::Io(physfx_io::IoError::InvalidInput(format!(
                "failed to initialize MCP stdio transport: {e}"
            )))
        })?;
        running.waiting().await.map_err(|e| {
            EngineError::Io(physfx_io::IoError::InvalidInput(format!(
                "MCP stdio server terminated abnormally: {e}"
            )))
        })?;
        Ok(())
    })
}
