#![forbid(unsafe_code)]

//! Comprehensive integration and security test suite for `physfx-mcp`:
//! - Airtight write confinement to `--sandbox-dir` (lexical traversal, absolute escape, symlink escape)
//! - Read confinement to `--sandbox-dir` + `--allow-read-dir` (including symlink escape defense)
//! - All 8 MCP tools (`schema`, `preset`, `validate`, `render`, `batch`, `loop`, `analyze`, `optimize`)
//! - Multimodal base64 PNG spectrogram / 3-panel reference diff image attachments
//! - Real MCP `notifications/progress` streaming during `batch` and `optimize`
//! - Real MCP cooperative cancellation (`notifications/cancelled`) aborting long runs cleanly

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use physfx_engine::{ExitStatusCode, ResourceLimits};
use physfx_mcp::{McpServerConfig, PhysfxMcpServer, SandboxPolicy};
use rmcp::handler::client::ClientHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResult, NumberOrString, ProgressNotificationParam,
    ProgressToken, RequestMetaObject,
};
use rmcp::service::{NotificationContext, RoleClient, RunningService, ServiceExt};
use serde_json::{Value, json};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("physfx_mcp_test_{pid}_{id}_{label}"));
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

#[derive(Clone, Default)]
struct RecordingClient {
    progress_events: Arc<Mutex<Vec<ProgressNotificationParam>>>,
}

impl RecordingClient {
    fn take_progress(&self) -> Vec<ProgressNotificationParam> {
        let mut guard = self.progress_events.lock().expect("lock progress");
        std::mem::take(&mut *guard)
    }
}

impl ClientHandler for RecordingClient {
    async fn on_progress(
        &self,
        params: ProgressNotificationParam,
        _context: NotificationContext<RoleClient>,
    ) {
        self.progress_events
            .lock()
            .expect("lock progress")
            .push(params);
    }
}

async fn start_in_process_mcp(
    config: McpServerConfig,
) -> (
    RunningService<RoleClient, RecordingClient>,
    RecordingClient,
    tokio::task::JoinHandle<()>,
) {
    let server = PhysfxMcpServer::new(config).expect("create MCP server");
    let (client_stream, server_stream) = tokio::io::duplex(256 * 1024);

    let server_handle = tokio::spawn(async move {
        let running = server.serve(server_stream).await.expect("serve MCP server");
        let _ = running.waiting().await;
    });

    let recorder = RecordingClient::default();
    let client = recorder
        .clone()
        .serve(client_stream)
        .await
        .expect("connect MCP client");

    (client, recorder, server_handle)
}

fn json_obj(val: Value) -> rmcp::model::JsonObject {
    val.as_object().expect("JSON object").clone()
}

fn parse_tool_json(result: &CallToolResult) -> Value {
    let first = result
        .content
        .first()
        .and_then(|c| c.as_text())
        .expect("expected text content block in tool result");
    serde_json::from_str(&first.text).unwrap_or_else(|e| {
        panic!("tool result text is not valid JSON ({e}):\n{}", first.text);
    })
}

fn minimal_blast_patch(duration_s: f64, decay_alpha: f64) -> Value {
    json!({
        "schema_version": "2.0",
        "meta": {
            "name": "mcp_test_blast",
            "category": "weapon.explosion",
            "description": "Fast deterministic MCP test patch"
        },
        "render": {
            "sample_rate": 48000,
            "channels": 1,
            "bit_depth": "pcm16",
            "duration_s": duration_s,
            "seed": 1234
        },
        "macros": {
            "decay": { "default": decay_alpha, "min": 0.4, "max": 4.0 }
        },
        "variations": {
            "jitter": [
                { "target": "macros.decay", "distribution": "uniform", "range_pct": 0.15 }
            ]
        },
        "events": [
            { "id": "trig", "time_s": 0.002, "target": "blast", "velocity": 1.0 }
        ],
        "nodes": {
            "blast": {
                "type": "FriedlanderBlast",
                "config": { "mode": "Parametric" },
                "params": {
                    "peak_pressure_kpa": 18.0,
                    "positive_phase_ms": 2.0,
                    "decay_alpha": "macros.decay"
                }
            },
            "master": {
                "type": "GameFeelMaster",
                "config": { "oversample_factor": 2, "lookahead_ms": 1.0 },
                "params": {
                    "mic_sensitivity_spl_db": 160.0,
                    "true_peak_dbtp": -1.0
                }
            }
        },
        "connections": [
            { "from": "blast.out", "to": "master.in", "gain_db": 0.0 }
        ],
        "outputs": {
            "main": "master.out",
            "dry": "blast.out"
        }
    })
}

fn minimal_periodic_patch() -> Value {
    json!({
        "schema_version": "2.0",
        "meta": {
            "name": "mcp_rotor_loop",
            "category": "engine.rotor",
            "description": "Fast periodic rotor loop for MCP tests"
        },
        "render": {
            "sample_rate": 48000,
            "channels": 2,
            "bit_depth": "pcm16",
            "duration_s": 0.5,
            "seed": 77
        },
        "macros": {
            "rpm": { "default": 360.0, "min": 180.0, "max": 600.0 }
        },
        "nodes": {
            "rotor": {
                "type": "RotorBladeBank",
                "config": { "blade_count": 4, "blade_radius_m": 4.5 },
                "params": {
                    "rpm": "macros.rpm",
                    "collective_pitch_deg": 9.0,
                    "airspeed_mps": 40.0,
                    "descent_rate_mps": 2.0,
                    "bvi_intensity": 0.2
                }
            },
            "pan": {
                "type": "SpatialPanner",
                "config": { "enable_itd": false },
                "params": { "azimuth_deg": 0.0, "width": 1.0 }
            },
            "master": {
                "type": "GameFeelMaster",
                "config": { "oversample_factor": 2, "lookahead_ms": 1.0 },
                "params": {
                    "mic_sensitivity_spl_db": 135.0,
                    "true_peak_dbtp": -1.0
                }
            }
        },
        "connections": [
            { "from": "rotor.out", "to": "pan.in" },
            { "from": "pan.out", "to": "master.in" }
        ],
        "outputs": {
            "main": "master.out",
            "dry": "rotor.out"
        }
    })
}

// ============================================================================
// 1. Sandbox Security & Symlink Escape Unit Tests
// ============================================================================

#[test]
fn sandbox_policy_enforces_write_read_and_symlink_confinement() {
    let base = TempDir::new("sandbox_unit");
    let sandbox_dir = base.child("sandbox");
    let read_dir = base.child("readonly");
    let outside_dir = base.child("outside");
    std::fs::create_dir_all(&read_dir).unwrap();
    std::fs::create_dir_all(&outside_dir).unwrap();

    let allowed_read_file = read_dir.join("ref.wav");
    let outside_file = outside_dir.join("secret.txt");
    std::fs::write(&allowed_read_file, b"ok").unwrap();
    std::fs::write(&outside_file, b"secret").unwrap();

    let policy = SandboxPolicy::new(&sandbox_dir, std::slice::from_ref(&read_dir)).unwrap();
    assert!(sandbox_dir.is_dir(), "sandbox_dir created if absent");

    // Valid relative & nested write paths resolve strictly inside sandbox.
    let ok_write = policy.resolve_write_file("sub/out.wav", "output_path").unwrap();
    assert!(ok_write.starts_with(policy.sandbox_root()));

    // Lexical traversal, absolute escapes, NUL bytes, empty paths, and sandbox root as file fail with Exit 6.
    for bad in [
        "",
        "   ",
        ".",
        "../outside/evil.wav",
        "sub/../../outside/evil.wav",
        "bad\0name.wav",
        &outside_dir.join("evil.wav").to_string_lossy(),
        &read_dir.join("cant_write_to_read_dir.wav").to_string_lossy(),
    ] {
        let err = policy.resolve_write_file(bad, "output_path").unwrap_err();
        assert_eq!(
            err.exit_code(),
            ExitStatusCode::ResourceLimitExceeded,
            "expected Exit 6 for write path `{bad}`, got {err:?}"
        );
    }

    // Read inside sandbox_dir and allow_read_dir works; outside_dir fails with Exit 6 (even if nonexistent!).
    let sandbox_file = policy.sandbox_root().join("in.txt");
    std::fs::write(&sandbox_file, b"hi").unwrap();
    assert!(policy.resolve_read_file("in.txt", "target_path").is_ok());
    assert!(policy.resolve_read_file("ref.wav", "reference_path").is_ok());
    assert!(
        policy
            .resolve_read_file(&allowed_read_file.to_string_lossy(), "reference_path")
            .is_ok()
    );

    let err_out_exists = policy
        .resolve_read_file(&outside_file.to_string_lossy(), "target_path")
        .unwrap_err();
    assert_eq!(err_out_exists.exit_code(), ExitStatusCode::ResourceLimitExceeded);

    let err_out_missing = policy
        .resolve_read_file(
            &outside_dir.join("nonexistent.wav").to_string_lossy(),
            "target_path",
        )
        .unwrap_err();
    assert_eq!(err_out_missing.exit_code(), ExitStatusCode::ResourceLimitExceeded);

    // Missing file legitimately inside sandbox returns Exit 1 (NotFound), NOT Exit 6.
    let err_in_missing = policy
        .resolve_read_file("missing_inside.wav", "target_path")
        .unwrap_err();
    assert_eq!(err_in_missing.exit_code(), ExitStatusCode::IoOrRuntime);

    // Unix symlink escape defense: symlink inside sandbox pointing to outside_dir MUST be blocked
    // for BOTH writes and reads!
    #[cfg(unix)]
    {
        let link_dir = policy.sandbox_root().join("escape_link");
        std::os::unix::fs::symlink(&outside_dir, &link_dir).unwrap();

        let write_via_link = policy
            .resolve_write_file("escape_link/pwned.wav", "output_path")
            .unwrap_err();
        assert_eq!(
            write_via_link.exit_code(),
            ExitStatusCode::ResourceLimitExceeded
        );

        let read_via_link = policy
            .resolve_read_file("escape_link/secret.txt", "target_path")
            .unwrap_err();
        assert_eq!(
            read_via_link.exit_code(),
            ExitStatusCode::ResourceLimitExceeded
        );
    }
}

// ============================================================================
// 2. Full In-Process MCP Tool Matrix, Images, Progress & Cancellation
// ============================================================================

#[tokio::test]
async fn mcp_server_lists_and_executes_all_8_tools_with_sandbox_images_and_progress() {
    let base = TempDir::new("full_matrix");
    let sandbox_dir = base.child("sandbox");
    let read_dir = base.child("refs");
    let outside_dir = base.child("outside");
    std::fs::create_dir_all(&read_dir).unwrap();
    std::fs::create_dir_all(&outside_dir).unwrap();

    // Write a patch file in `allow_read_dir` so we also verify reading from `allow_read_dir`.
    let patch_in_read_dir = read_dir.join("blast.physfx.json");
    let ref_patch = minimal_blast_patch(0.10, 2.2);
    std::fs::write(
        &patch_in_read_dir,
        serde_json::to_string_pretty(&ref_patch).unwrap(),
    )
    .unwrap();

    let cfg = McpServerConfig {
        sandbox_dir: sandbox_dir.clone(),
        allow_read_dirs: vec![read_dir.clone()],
        limits: ResourceLimits {
            max_duration_s: 15.0,
            max_sample_rate: 96_000,
            max_batch_count: 16,
            max_optimize_budget: 64,
        },
    };
    let (client, recorder, server_handle) = start_in_process_mcp(cfg).await;

    // 1. Verify server info & all 8 advertised tools.
    let tools = client.list_all_tools().await.expect("list_all_tools");
    let tool_names: Vec<&str> = tools.iter().map(|t| t.name.as_ref()).collect();
    for expected in [
        "schema", "preset", "validate", "render", "batch", "loop", "analyze", "optimize",
    ] {
        assert!(
            tool_names.contains(&expected),
            "tools/list missing `{expected}`; got {tool_names:?}"
        );
    }
    assert_eq!(tool_names.len(), 8);

    // 2. `schema` tool: list, node, all, and typo suggestion (Exit 3).
    let schema_list = client
        .call_tool(
            CallToolRequestParams::new("schema")
                .with_arguments(json_obj(json!({ "mode": "list" }))),
        )
        .await
        .expect("schema list");
    assert_eq!(schema_list.is_error, Some(false));
    let nodes = parse_tool_json(&schema_list);
    assert_eq!(nodes.as_array().unwrap().len(), 22);

    let schema_node = client
        .call_tool(
            CallToolRequestParams::new("schema")
                .with_arguments(json_obj(json!({ "mode": "node", "node": "FriedlanderBlast" }))),
        )
        .await
        .expect("schema node");
    assert_eq!(schema_node.is_error, Some(false));
    assert_eq!(parse_tool_json(&schema_node)["title"], "FriedlanderBlast");

    let schema_typo = client
        .call_tool(
            CallToolRequestParams::new("schema")
                .with_arguments(json_obj(json!({ "mode": "node", "node": "FriedlanderBlst" }))),
        )
        .await
        .expect("schema typo");
    assert_eq!(schema_typo.is_error, Some(true));
    let typo_json = parse_tool_json(&schema_typo);
    assert_eq!(typo_json["exit_code"], 3);
    assert_eq!(typo_json["suggestion"], "FriedlanderBlast");

    // 3. `preset` tool: list, init inline, init to sandbox file, and init sandbox escape -> Exit 6.
    let preset_list = client
        .call_tool(
            CallToolRequestParams::new("preset")
                .with_arguments(json_obj(json!({ "action": "list" }))),
        )
        .await
        .expect("preset list");
    assert_eq!(preset_list.is_error, Some(false));
    assert!(
        parse_tool_json(&preset_list)["patches"]
            .as_array()
            .unwrap()
            .len()
            >= 14
    );

    let preset_init = client
        .call_tool(CallToolRequestParams::new("preset").with_arguments(json_obj(json!({
            "action": "init",
            "name": "friedlander_blast",
            "output_path": "presets/blast.physfx.json"
        }))))
        .await
        .expect("preset init");
    assert_eq!(preset_init.is_error, Some(false));
    assert!(sandbox_dir.join("presets/blast.physfx.json").is_file());

    let preset_escape = client
        .call_tool(CallToolRequestParams::new("preset").with_arguments(json_obj(json!({
            "action": "init",
            "name": "friedlander_blast",
            "output_path": "../outside/escaped.json"
        }))))
        .await
        .expect("preset escape");
    assert_eq!(preset_escape.is_error, Some(true));
    assert_eq!(parse_tool_json(&preset_escape)["exit_code"], 6);

    // 4. `validate` tool: inline patch + allow_read_dir file + resource cap violation (Exit 6).
    let val_ok = client
        .call_tool(CallToolRequestParams::new("validate").with_arguments(json_obj(json!({
            "patch_path": patch_in_read_dir.to_string_lossy(),
            "set_macros": { "decay": 1.8 }
        }))))
        .await
        .expect("validate allow_read_dir");
    assert_eq!(val_ok.is_error, Some(false));
    let val_json = parse_tool_json(&val_ok);
    assert_eq!(val_json["status"], "ok");
    assert_eq!(val_json["resolved_macros"]["decay"], 1.8);

    let val_limit = client
        .call_tool(CallToolRequestParams::new("validate").with_arguments(json_obj(json!({
            "patch": minimal_blast_patch(30.0, 1.5)
        }))))
        .await
        .expect("validate limit");
    assert_eq!(val_limit.is_error, Some(true));
    assert_eq!(parse_tool_json(&val_limit)["exit_code"], 6);

    // 5. `render` tool: WAV + stem + plot file + inline base64 PNG image payload.
    let render_res = client
        .call_tool(CallToolRequestParams::new("render").with_arguments(json_obj(json!({
            "patch": ref_patch,
            "output_path": "renders/ref_shot.wav",
            "stems": ["dry"],
            "analyze": true,
            "plot_path": "renders/ref_shot.png",
            "include_spectrogram_image": true
        }))))
        .await
        .expect("render");
    assert_eq!(render_res.is_error, Some(false));
    let render_json = parse_tool_json(&render_res);
    assert_eq!(render_json["status"], "ok");
    assert!(render_json["telemetry"]["sanity"]["is_silent"] == false);
    assert!(sandbox_dir.join("renders/ref_shot.wav").is_file());
    assert!(sandbox_dir.join("renders/ref_shot_dry.wav").is_file());
    assert!(sandbox_dir.join("renders/ref_shot.png").is_file());

    // Verify inline MCP ImageContent is a valid PNG matching the file written to disk.
    let img_block = render_res
        .content
        .iter()
        .find_map(|c| c.as_image())
        .expect("expected inline PNG image block");
    assert_eq!(img_block.mime_type, "image/png");
    let decoded_png = BASE64_STANDARD
        .decode(&img_block.data)
        .expect("valid base64 PNG");
    assert_eq!(&decoded_png[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(
        decoded_png,
        std::fs::read(sandbox_dir.join("renders/ref_shot.png")).unwrap()
    );

    // Copy rendered reference WAV into `allow_read_dir` to test cross-dir reference analysis/optimize.
    let ref_wav_in_read_dir = read_dir.join("reference_shot.wav");
    std::fs::copy(sandbox_dir.join("renders/ref_shot.wav"), &ref_wav_in_read_dir).unwrap();

    // 6. `analyze` tool: self + reference diff + inline 3-panel PNG image.
    let analyze_res = client
        .call_tool(CallToolRequestParams::new("analyze").with_arguments(json_obj(json!({
            "target_path": "renders/ref_shot.wav",
            "reference_path": "reference_shot.wav",
            "include_spectrogram_image": true
        }))))
        .await
        .expect("analyze");
    assert_eq!(analyze_res.is_error, Some(false));
    let analyze_json = parse_tool_json(&analyze_res);
    assert_eq!(analyze_json["reference_diff"]["enabled"], true);
    assert!(analyze_json["reference_diff"]["mr_stft_loss"].as_f64().unwrap() < 1e-6);
    let diff_img = analyze_res
        .content
        .iter()
        .find_map(|c| c.as_image())
        .expect("expected inline diff PNG");
    assert_eq!(diff_img.mime_type, "image/png");
    let diff_png_bytes = BASE64_STANDARD.decode(&diff_img.data).unwrap();
    assert_eq!(&diff_png_bytes[..8], b"\x89PNG\r\n\x1a\n");

    // 7. `loop` tool: periodic rotor seamless loop with `smpl` chunk.
    let loop_res = client
        .call_tool(CallToolRequestParams::new("loop").with_arguments(json_obj(json!({
            "patch": minimal_periodic_patch(),
            "output_path": "loops/rotor.wav",
            "duration_s": 0.4,
            "warmup_s": 0.1,
            "crossfade_ms": 20.0,
            "snap_cycles": true,
            "analyze": true
        }))))
        .await
        .expect("loop");
    assert_eq!(loop_res.is_error, Some(false));
    let loop_json = parse_tool_json(&loop_res);
    assert_eq!(loop_json["status"], "ok");
    assert_eq!(loop_json["cycle_source"], "periodic_source");
    let wav_bytes = std::fs::read(sandbox_dir.join("loops/rotor.wav")).unwrap();
    let wav_info = physfx_io::inspect_wav_chunks(&wav_bytes).unwrap();
    assert!(wav_info.smpl.is_some(), "expected WAV smpl loop chunk");

    // 8. `batch` tool WITH progressToken: verifies real MCP `notifications/progress` messages!
    recorder.take_progress();
    let mut batch_meta = RequestMetaObject::new();
    let batch_token = ProgressToken(NumberOrString::String("batch-prog-1".into()));
    batch_meta.set_progress_token(batch_token.clone());
    let mut batch_params = CallToolRequestParams::new("batch").with_arguments(json_obj(json!({
        "patch": ref_patch,
        "out_dir": "batches/shots",
        "count": 4,
        "seed": 99,
        "manifest": true
    })));
    batch_params.meta = Some(batch_meta);

    let batch_res = client.call_tool(batch_params).await.expect("batch");
    assert_eq!(batch_res.is_error, Some(false));
    let batch_json = parse_tool_json(&batch_res);
    assert_eq!(batch_json["count"], 4);
    assert!(sandbox_dir.join("batches/shots/manifest.json").is_file());

    let batch_progress = recorder.take_progress();
    assert!(
        batch_progress.len() >= 2,
        "expected >= 2 MCP progress notifications for batch, got {}",
        batch_progress.len()
    );
    let first_batch_tok = batch_progress[0].progress_token.clone();
    assert!(
        batch_progress
            .iter()
            .all(|p| p.progress_token == first_batch_tok)
    );
    assert!(
        batch_progress
            .iter()
            .any(|p| p.progress == 4.0 && p.total == Some(4.0)),
        "expected final 4/4 progress notification, got {batch_progress:?}"
    );

    // 9. `optimize` tool WITH progressToken: verifies loss reduction + progress notifications!
    recorder.take_progress();
    let mut opt_meta = RequestMetaObject::new();
    let opt_token = ProgressToken(NumberOrString::String("opt-prog-1".into()));
    opt_meta.set_progress_token(opt_token.clone());
    let mut opt_params = CallToolRequestParams::new("optimize").with_arguments(json_obj(json!({
        "patch": minimal_blast_patch(0.10, 0.7),
        "reference_path": "reference_shot.wav",
        "params": ["macros.decay"],
        "budget": 10,
        "seed": 7,
        "output_path": "tuned/blast_tuned.physfx.json"
    })));
    opt_params.meta = Some(opt_meta);

    let opt_res = client.call_tool(opt_params).await.expect("optimize");
    assert_eq!(opt_res.is_error, Some(false));
    let opt_json = parse_tool_json(&opt_res);
    assert_eq!(opt_json["status"], "ok");
    assert_eq!(opt_json["evaluations"], 10);
    assert!(
        opt_json["best_loss"].as_f64().unwrap() <= opt_json["initial_loss"].as_f64().unwrap(),
        "expected optimizer best_loss <= initial_loss"
    );
    assert!(sandbox_dir.join("tuned/blast_tuned.physfx.json").is_file());

    let opt_progress = recorder.take_progress();
    assert!(
        opt_progress.len() >= 2,
        "expected >= 2 MCP progress notifications for optimize, got {}",
        opt_progress.len()
    );
    let first_opt_tok = opt_progress[0].progress_token.clone();
    assert!(
        opt_progress
            .iter()
            .all(|p| p.progress_token == first_opt_tok)
    );
    assert!(
        opt_progress
            .iter()
            .any(|p| p.progress == 10.0 && p.total == Some(10.0)),
        "expected final 10/10 progress notification, got {opt_progress:?}"
    );

    // Verify sandbox write rejection on `render` and `batch`.
    let escape_render = client
        .call_tool(CallToolRequestParams::new("render").with_arguments(json_obj(json!({
            "patch": ref_patch,
            "output_path": outside_dir.join("evil.wav").to_string_lossy()
        }))))
        .await
        .expect("escape render");
    assert_eq!(escape_render.is_error, Some(true));
    assert_eq!(parse_tool_json(&escape_render)["exit_code"], 6);
    assert!(!outside_dir.join("evil.wav").exists());

    drop(client);
    let _ = server_handle.await;
}

#[tokio::test]
async fn mcp_server_honors_cancellation_tokens_on_long_batch() {
    let base = TempDir::new("cancel_test");
    let sandbox_dir = base.child("sandbox");

    let cfg = McpServerConfig {
        sandbox_dir: sandbox_dir.clone(),
        allow_read_dirs: Vec::new(),
        limits: ResourceLimits {
            max_duration_s: 30.0,
            max_sample_rate: 96_000,
            max_batch_count: 128,
            max_optimize_budget: 200,
        },
    };
    let (client, _recorder, server_handle) = start_in_process_mcp(cfg).await;

    // Request a heavy 48-variation batch of 2.0s patches, then drop the client request future
    // after 25ms (`rmcp` automatically sends `notifications/cancelled` on drop!).
    let cancel_out_dir = sandbox_dir.join("cancelled_batch");
    let batch_fut = client.call_tool(CallToolRequestParams::new("batch").with_arguments(json_obj(
        json!({
            "patch": minimal_blast_patch(2.0, 1.5),
            "out_dir": "cancelled_batch",
            "count": 48,
            "manifest": true
        }),
    )));

    let timed = tokio::time::timeout(std::time::Duration::from_millis(25), batch_fut).await;
    assert!(
        timed.is_err(),
        "expected heavy batch to still be in flight when timeout triggers cancellation"
    );

    // Server must remain responsive after cancelling the in-flight request.
    let ping_schema = client
        .call_tool(
            CallToolRequestParams::new("schema")
                .with_arguments(json_obj(json!({ "mode": "list" }))),
        )
        .await
        .expect("server responds cleanly after cancellation");
    assert_eq!(ping_schema.is_error, Some(false));

    // Give the cooperative worker a moment to finish aborting and confirm no final manifest was written.
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;
    assert!(
        !cancel_out_dir.join("manifest.json").exists(),
        "cancelled batch must not commit manifest.json"
    );

    drop(client);
    let _ = server_handle.await;
}
