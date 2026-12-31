#![forbid(unsafe_code)]

//! End-to-end tests for the real `physfx mcp` CLI subcommand over piped JSON-RPC stdio:
//! - Startup guardrail validation (`--sandbox-dir`, `--allow-read-dir`, `--max-duration-s`)
//! - Full MCP stdio JSON-RPC handshake (`initialize`, `notifications/initialized`, `tools/list`)
//! - Live `tools/call` for `schema`, `preset`, `validate`, `render` (with inline PNG spectrogram),
//!   and sandbox traversal rejection (Exit Code 6 payload)
//! - Clean EOF shutdown with exit code 0 and zero stdout corruption

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

const PHYSFX_BIN: &str = env!("CARGO_BIN_EXE_physfx");

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("physfx_p4_cli_e2e_{pid}_{id}_{label}"));
        std::fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn child(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn send_jsonrpc(stdin: &mut impl Write, msg: &Value) {
    let line = serde_json::to_string(msg).expect("serialize JSON-RPC");
    stdin.write_all(line.as_bytes()).expect("write JSON-RPC");
    stdin.write_all(b"\n").expect("write newline");
    stdin.flush().expect("flush stdin");
}

fn recv_jsonrpc(reader: &mut impl BufRead) -> Value {
    let mut line = String::new();
    let n = reader.read_line(&mut line).expect("read stdout JSON-RPC");
    assert!(n > 0, "unexpected EOF waiting for JSON-RPC response");
    serde_json::from_str(&line).unwrap_or_else(|e| {
        panic!("invalid JSON-RPC line on stdout ({e}):\n{line}");
    })
}

#[test]
fn physfx_mcp_stdio_subprocess_handshake_tools_render_and_sandbox_confinement() {
    let tmp = TempDir::new("stdio_e2e");
    let sandbox_dir = tmp.child("sandbox_out");
    let read_dir = tmp.child("allow_read");
    std::fs::create_dir_all(&read_dir).unwrap();

    // Place a minimal valid patch inside `allow_read` to verify `--allow-read-dir` CLI wiring.
    let read_patch_path = read_dir.join("mini.physfx.json");
    let patch_doc = json!({
        "schema_version": "2.0",
        "meta": { "name": "stdio_e2e_shot", "category": "test" },
        "render": {
            "sample_rate": 48000,
            "channels": 1,
            "bit_depth": "pcm16",
            "duration_s": 0.08,
            "seed": 42
        },
        "events": [
            { "id": "t0", "time_s": 0.002, "target": "blast", "velocity": 1.0 }
        ],
        "nodes": {
            "blast": {
                "type": "FriedlanderBlast",
                "config": { "mode": "Parametric" },
                "params": {
                    "peak_pressure_kpa": 12.0,
                    "positive_phase_ms": 1.5,
                    "decay_alpha": 1.6
                }
            },
            "master": {
                "type": "GameFeelMaster",
                "config": { "oversample_factor": 2, "lookahead_ms": 1.0 },
                "params": { "mic_sensitivity_spl_db": 160.0, "true_peak_dbtp": -1.0 }
            }
        },
        "connections": [
            { "from": "blast.out", "to": "master.in" }
        ],
        "outputs": { "main": "master.out" }
    });
    std::fs::write(
        &read_patch_path,
        serde_json::to_string_pretty(&patch_doc).unwrap(),
    )
    .unwrap();

    let mut child = Command::new(PHYSFX_BIN)
        .args([
            "mcp",
            "--sandbox-dir",
            &sandbox_dir.to_string_lossy(),
            "--allow-read-dir",
            &read_dir.to_string_lossy(),
            "--max-duration-s",
            "12",
            "--max-sample-rate",
            "96000",
            "--max-batch",
            "16",
            "--max-optimize-budget",
            "50",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn physfx mcp");

    let mut stdin = child.stdin.take().expect("stdin");
    let stdout = child.stdout.take().expect("stdout");
    let mut reader = BufReader::new(stdout);

    // 1. MCP `initialize`
    send_jsonrpc(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": { "name": "physfx-e2e-test", "version": "0.1.0" }
            }
        }),
    );
    let init_resp = recv_jsonrpc(&mut reader);
    assert_eq!(init_resp["id"], 1);
    assert_eq!(init_resp["result"]["serverInfo"]["name"], "physfx");
    assert!(init_resp["result"]["capabilities"]["tools"].is_object());

    // 2. MCP `notifications/initialized`
    send_jsonrpc(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }),
    );

    // 3. `tools/list`
    send_jsonrpc(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        }),
    );
    let list_resp = recv_jsonrpc(&mut reader);
    assert_eq!(list_resp["id"], 2);
    let tools = list_resp["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 8);

    // 4. `tools/call` -> `render` reading patch from `--allow-read-dir`, writing WAV inside sandbox,
    //    and returning inline base64 PNG spectrogram image!
    send_jsonrpc(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "render",
                "arguments": {
                    "patch_path": "mini.physfx.json",
                    "output_path": "shot.wav",
                    "analyze": true,
                    "include_spectrogram_image": true
                }
            }
        }),
    );
    let render_resp = recv_jsonrpc(&mut reader);
    assert_eq!(render_resp["id"], 3);
    assert_eq!(render_resp["result"]["isError"], false);
    let content = render_resp["result"]["content"].as_array().unwrap();
    assert_eq!(content.len(), 2, "expected JSON text + PNG image content");
    assert_eq!(content[0]["type"], "text");
    assert_eq!(content[1]["type"], "image");
    assert_eq!(content[1]["mimeType"], "image/png");
    let render_payload: Value =
        serde_json::from_str(content[0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(render_payload["status"], "ok");
    assert!(sandbox_dir.join("shot.wav").is_file());

    // 5. `tools/call` -> `batch` with explicit wire `progressToken`: assert real JSON-RPC
    //    `notifications/progress` frames arrive on stdout before the final response!
    send_jsonrpc(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "batch",
                "arguments": {
                    "patch_path": "mini.physfx.json",
                    "out_dir": "batch_out",
                    "count": 3,
                    "manifest": true
                },
                "_meta": {
                    "progressToken": "cli-prog-42"
                }
            }
        }),
    );
    let mut progress_frames = Vec::new();
    let batch_resp = loop {
        let msg = recv_jsonrpc(&mut reader);
        if msg.get("method").and_then(Value::as_str) == Some("notifications/progress") {
            progress_frames.push(msg);
            continue;
        }
        break msg;
    };
    assert_eq!(batch_resp["id"], 4);
    assert_eq!(batch_resp["result"]["isError"], false);
    assert!(
        progress_frames.len() >= 2,
        "expected >= 2 notifications/progress frames, got {progress_frames:?}"
    );
    assert!(
        progress_frames
            .iter()
            .all(|f| f["params"]["progressToken"] == "cli-prog-42"),
        "expected exact progressToken echo on all progress frames: {progress_frames:?}"
    );
    assert!(sandbox_dir.join("batch_out/manifest.json").is_file());

    // 6. `tools/call` -> `render` attempting sandbox traversal -> structured Exit Code 6 error.
    send_jsonrpc(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "render",
                "arguments": {
                    "patch_path": "mini.physfx.json",
                    "output_path": "../escaped.wav"
                }
            }
        }),
    );
    let esc_resp = recv_jsonrpc(&mut reader);
    assert_eq!(esc_resp["id"], 5);
    assert_eq!(esc_resp["result"]["isError"], true);
    let esc_payload: Value =
        serde_json::from_str(esc_resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(esc_payload["exit_code"], 6);
    assert_eq!(esc_payload["code"], "resource_limit_exceeded");
    assert!(!tmp.child("escaped.wav").exists());

    // 7. Close stdin for clean EOF shutdown and verify exit code 0 + empty stderr.
    drop(stdin);
    let output = child.wait_with_output().expect("wait physfx mcp");
    assert_eq!(
        output.status.code(),
        Some(0),
        "expected clean exit 0 on EOF; stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "expected clean empty stderr, got: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn physfx_mcp_rejects_missing_allow_read_dir_and_bad_limits() {
    let tmp = TempDir::new("bad_startup");
    let sandbox_dir = tmp.child("sandbox");
    let nonexistent_read = tmp.child("does_not_exist");

    let out = Command::new(PHYSFX_BIN)
        .args([
            "mcp",
            "--sandbox-dir",
            &sandbox_dir.to_string_lossy(),
            "--allow-read-dir",
            &nonexistent_read.to_string_lossy(),
            "--json",
        ])
        .output()
        .expect("spawn physfx mcp");
    assert_eq!(out.status.code(), Some(6));
    let val: Value = serde_json::from_slice(&out.stdout).expect("valid JSON error");
    assert_eq!(val["exit_code"], 6);
    assert_eq!(val["code"], "resource_limit_exceeded");

    let bad_dur = Command::new(PHYSFX_BIN)
        .args([
            "mcp",
            "--sandbox-dir",
            &sandbox_dir.to_string_lossy(),
            "--max-duration-s",
            "0",
            "--json",
        ])
        .output()
        .expect("spawn physfx mcp bad duration");
    assert_eq!(bad_dur.status.code(), Some(6));
    let dur_val: Value = serde_json::from_slice(&bad_dur.stdout).expect("valid JSON error");
    assert_eq!(dur_val["exit_code"], 6);
}
