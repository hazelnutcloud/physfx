#![forbid(unsafe_code)]

//! End-to-end Phase 3A integration tests against the real `physfx` binary covering:
//! - Schema drift (`physfx schema --all` vs committed `schemas/patch.v2.schema.json`),
//!   22-node catalog (`schema --list`), and per-node schema queries for `RotorBladeBank`,
//!   `TurbineSpool`, and `MinnaertBubbleStream`
//! - All 3 new Phase 3A canonical starter presets (`heli_rotor`, `jet_turbine_pass`,
//!   `pouring_water`): `validate --json`, `render --analyze --json`, `preset list/init`
//! - Cycle-locked seamless loop rendering (`physfx loop`): `PeriodicSource` snapping
//!   (`heli_rotor`, `jet_turbine_pass --analyze`), `--no-snap-cycles` stochastic looping
//!   (`pouring_water`), WAV `smpl`/`bext`/`cue ` chunks, stems, plots, determinism, & errors
//! - Phase-aligned RTPC sweeps (`physfx batch --sweep ... --loop --snap-cycles --manifest`):
//!   monotonically increasing `fundamental_hz`, `smpl` chunks, `manifest.json` round-trip,
//!   parallel determinism, and Exit 2/3 validation
//! - Deterministic parallel CMA-ES parameter optimization (`physfx optimize`): loss reduction,
//!   valid tuned patch export, seed bit-identity, repeatable/comma `--params`, and Exit 1/3/6

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use physfx_analysis::TelemetryReport;
use physfx_engine::{BatchReport, OptimizeReport, ValidationReport};
use serde_json::{Value, json};

const PHYSFX_BIN: &str = env!("CARGO_BIN_EXE_physfx");

const ALL_BUILTIN_NODES: &[&str] = &[
    "AcousticSpace",
    "AeolianWhoosh",
    "AtmosphericPropagation",
    "BallisticNWave",
    "ContactExciter",
    "CoupledFrictionModal",
    "ElectricArc",
    "FirearmBlast",
    "FireballTurbulence",
    "FriedlanderBlast",
    "GameFeelMaster",
    "MinnaertBubbleStream",
    "ModalBank",
    "PistonEngine1D",
    "RotorBladeBank",
    "SpatialPanner",
    "TurbineSpool",
    "utility.ControlMix",
    "utility.Envelope",
    "utility.Filter",
    "utility.Noise",
    "utility.Oscillator",
    "utility.Waveshaper",
];

const PHASE3A_NODES: &[&str] = &["MinnaertBubbleStream", "RotorBladeBank", "TurbineSpool"];

const PHASE3A_PRESETS: &[(&str, &str)] = &[
    ("heli_rotor", "presets/heli_rotor.physfx.json"),
    ("jet_turbine_pass", "presets/jet_turbine_pass.physfx.json"),
    ("pouring_water", "presets/pouring_water.physfx.json"),
];

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// RAII temporary directory scoped to a single test for collision-free parallel execution.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("physfx_p3a_cli_e2e_{pid}_{id}_{label}"));
        std::fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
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

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(PHYSFX_BIN)
        .args(args)
        .output()
        .expect("spawn physfx binary")
}

fn run_cli_in_dir(dir: &Path, args: &[&str]) -> Output {
    Command::new(PHYSFX_BIN)
        .current_dir(dir)
        .args(args)
        .output()
        .expect("spawn physfx binary")
}

fn run_cli_with_stdin(args: &[&str], stdin_bytes: &[u8]) -> Output {
    let mut child = Command::new(PHYSFX_BIN)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn physfx binary");

    {
        let mut stdin = child.stdin.take().expect("piped stdin");
        stdin.write_all(stdin_bytes).expect("write stdin bytes");
    }

    child.wait_with_output().expect("wait on physfx child")
}

fn assert_exit_code(out: &Output, expected: i32, context: &str) {
    let actual = out.status.code().unwrap_or(-1);
    assert_eq!(
        actual,
        expected,
        "{context}: expected exit code {expected}, got {actual}\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

fn parse_stdout_json(out: &Output, context: &str) -> Value {
    assert!(
        out.stderr.is_empty(),
        "{context}: expected empty stderr in --json mode, got:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|err| {
        panic!(
            "{context}: stdout is not valid JSON ({err}):\n{}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

fn assert_valid_loop_wav(wav_path: &Path, label: &str) -> (usize, physfx_io::WavSmplInfo) {
    let wav_bytes =
        std::fs::read(wav_path).unwrap_or_else(|e| panic!("{label}: read WAV {wav_path:?}: {e}"));
    let info = physfx_io::inspect_wav_chunks(&wav_bytes)
        .unwrap_or_else(|e| panic!("{label}: inspect WAV chunks: {e}"));
    let decoded = physfx_io::read_audio_file(wav_path)
        .unwrap_or_else(|e| panic!("{label}: decode WAV {wav_path:?}: {e}"));
    let frames = decoded.frames();
    assert!(frames > 0, "{label}: decoded WAV has 0 frames");

    let bext = info
        .bext
        .as_ref()
        .unwrap_or_else(|| panic!("{label}: WAV missing bext chunk"));
    assert_eq!(bext.originator, "physfx", "{label}: bext originator");
    assert!(
        bext.coding_history.contains("patch_sha256="),
        "{label}: bext missing patch_sha256"
    );
    assert!(
        !info.cue_points.is_empty(),
        "{label}: WAV missing cue chunk"
    );
    assert!(
        info.labels.iter().any(|l| l.label == "peak"),
        "{label}: WAV cue labels missing `peak`"
    );

    let smpl = info
        .smpl
        .clone()
        .unwrap_or_else(|| panic!("{label}: loop WAV missing `smpl` chunk"));
    assert_eq!(
        smpl.loops.len(),
        1,
        "{label}: expected exactly 1 sample loop in `smpl` chunk"
    );
    assert_eq!(
        smpl.loops[0].start, 0,
        "{label}: smpl start_sample must be 0"
    );
    assert_eq!(
        smpl.loops[0].end,
        (frames - 1) as u32,
        "{label}: smpl end_sample must be frames - 1"
    );

    (frames, smpl)
}

fn synthetic_optimize_patch_json(freq_hz: f64, cutoff_hz: f64) -> Value {
    json!({
        "schema_version": "2.0",
        "meta": {
            "name": "opt_synth_target",
            "category": "test",
            "description": "Fast synthetic patch for deterministic CMA-ES CLI optimization E2E"
        },
        "render": {
            "sample_rate": 48000,
            "channels": 1,
            "bit_depth": "pcm24",
            "duration_s": 0.25,
            "seed": 1337,
            "post_process": {
                "trim_leading_silence": false,
                "tail_fade_out_ms": 10.0,
                "normalize": {
                    "mode": "momentary_max_lufs",
                    "target_lufs": -14.0,
                    "true_peak_ceiling_dbtp": -1.0
                }
            }
        },
        "macros": {
            "freq_hz": {
                "default": freq_hz,
                "min": 120.0,
                "max": 1200.0,
                "unit": "Hz",
                "description": "Sawtooth fundamental frequency"
            },
            "cutoff_hz": {
                "default": cutoff_hz,
                "min": 300.0,
                "max": 6000.0,
                "unit": "Hz",
                "description": "Lowpass filter cutoff frequency"
            }
        },
        "nodes": {
            "osc": {
                "type": "utility.Oscillator",
                "config": {
                    "waveform": "Saw",
                    "oversample_factor": 1
                },
                "params": {
                    "freq_hz": "macros.freq_hz",
                    "fm_depth_hz": 0.0,
                    "phase_offset": 0.0,
                    "amplitude_pa": 2.0
                }
            },
            "filt": {
                "type": "utility.Filter",
                "config": {
                    "filter_type": "LowPass",
                    "slope_db_oct": 24
                },
                "params": {
                    "cutoff_hz": "macros.cutoff_hz",
                    "q": 1.6,
                    "gain_db": 0.0
                }
            },
            "master": {
                "type": "GameFeelMaster",
                "config": {
                    "oversample_factor": 2,
                    "lookahead_ms": 1.0
                },
                "params": {
                    "mic_sensitivity_spl_db": 110.0,
                    "mic_overload": 0.0,
                    "transient_attack": 0.0,
                    "sub_punch_db": 0.0,
                    "true_peak_dbtp": -1.0
                }
            }
        },
        "connections": [
            { "from": "osc.out", "to": "filt.in", "gain_db": 0.0 },
            { "from": "filt.out", "to": "master.in", "gain_db": 0.0 }
        ],
        "outputs": {
            "main": "master.out"
        }
    })
}

// ============================================================================
// 1. Phase 3A Schema Drift & 22-Node Discovery
// ============================================================================

#[test]
fn phase3a_schema_drift_22_node_catalog_and_per_node_queries() {
    // 1. `physfx schema --all` matches committed `schemas/patch.v2.schema.json` byte-for-byte.
    let all_out = run_cli(&["schema", "--all"]);
    assert_exit_code(&all_out, 0, "schema --all");
    assert!(
        all_out.stderr.is_empty(),
        "schema --all stderr must be empty"
    );

    let committed_path = repo_root().join("schemas/patch.v2.schema.json");
    let committed_bytes =
        std::fs::read(&committed_path).expect("read committed schemas/patch.v2.schema.json");
    assert!(
        committed_bytes.ends_with(b"\n"),
        "schemas/patch.v2.schema.json must end with a trailing newline"
    );
    assert_eq!(
        all_out.stdout, committed_bytes,
        "schemas/patch.v2.schema.json drifted from live `physfx schema --all`"
    );

    let bundle: Value = serde_json::from_slice(&committed_bytes).expect("parse schema bundle");
    let bundle_nodes = bundle["nodes"].as_object().expect("bundle.nodes object");
    assert_eq!(bundle_nodes.len(), 23, "expected 23 built-in nodes");
    for &node in ALL_BUILTIN_NODES {
        assert!(
            bundle_nodes.contains_key(node),
            "committed schema bundle missing `{node}`"
        );
    }

    // 2. `physfx schema --list --json` contains all 23 nodes.
    let list_out = run_cli(&["schema", "--list", "--json"]);
    assert_exit_code(&list_out, 0, "schema --list --json");
    let list_val = parse_stdout_json(&list_out, "schema --list --json");
    let entries = list_val.as_array().expect("schema --list array");
    assert_eq!(entries.len(), 23, "expected 23 nodes in schema --list");
    let listed: Vec<&str> = entries
        .iter()
        .map(|e| e["type"].as_str().expect("type string"))
        .collect();
    for &node in ALL_BUILTIN_NODES {
        assert!(listed.contains(&node), "schema --list missing `{node}`");
    }

    // 3. `physfx schema --node <Name>` succeeds for RotorBladeBank, TurbineSpool, MinnaertBubbleStream.
    for &node in PHASE3A_NODES {
        let out = run_cli(&["schema", "--node", node, "--json"]);
        assert_exit_code(&out, 0, &format!("schema --node {node}"));
        let schema = parse_stdout_json(&out, &format!("schema --node {node}"));
        assert_eq!(
            schema["$schema"],
            "https://json-schema.org/draft/2020-12/schema"
        );
        assert_eq!(schema["title"], node);
        assert!(schema["properties"]["config"].is_object());
        assert!(schema["properties"]["params"].is_object());
        assert!(!schema["ports"].as_array().expect("ports").is_empty());
    }

    // 4. Typo suggestions work for Phase 3A nodes.
    let typo = run_cli(&["schema", "--node", "RotorBladeBnk", "--json"]);
    assert_exit_code(&typo, 3, "schema --node Phase 3A typo");
    let typo_val = parse_stdout_json(&typo, "schema --node Phase 3A typo");
    assert_eq!(typo_val["exit_code"], 3);
    assert_eq!(typo_val["suggestion"], "RotorBladeBank");
}

// ============================================================================
// 2. All 3 New Phase 3A Presets: validate, render --analyze, preset list/init
// ============================================================================

#[test]
fn all_three_phase3a_presets_validate_render_and_scaffold_cleanly() {
    let tmp = TempDir::new("phase3a_presets");
    let root = repo_root();

    // Verify `preset list --json` lists all 14 starter patches + canonical_materials.
    let list_out = run_cli_in_dir(tmp.path(), &["preset", "list", "--json"]);
    assert_exit_code(&list_out, 0, "preset list --json");
    let list_val = parse_stdout_json(&list_out, "preset list --json");
    let patches = list_val["patches"].as_array().expect("patches array");
    assert_eq!(patches.len(), 14, "expected 14 embedded starter presets");
    let materials = list_val["materials"].as_array().expect("materials array");
    assert_eq!(materials.len(), 1);
    assert_eq!(materials[0]["name"], "canonical_materials");

    for &(name, rel_path) in PHASE3A_PRESETS {
        let preset_path = root.join(rel_path);
        let preset_str = preset_path.to_string_lossy().into_owned();
        let committed_bytes = std::fs::read(&preset_path).expect("read committed preset");

        // 1. `preset init <name>` from external CWD matches committed file byte-for-byte.
        let init_out = run_cli_in_dir(tmp.path(), &["preset", "init", name]);
        assert_exit_code(&init_out, 0, &format!("preset init {name}"));
        assert_eq!(
            init_out.stdout, committed_bytes,
            "preset init `{name}` drifted from `{rel_path}`"
        );

        // 2. `validate --json` -> Exit 0
        let val_out = run_cli(&["validate", &preset_str, "--json"]);
        assert_exit_code(&val_out, 0, &format!("validate {name}"));
        let val: ValidationReport =
            serde_json::from_value(parse_stdout_json(&val_out, &format!("validate {name}")))
                .expect("ValidationReport");
        assert_eq!(val.status, "ok");
        assert_eq!(val.patch_name, name);
        assert_eq!(val.schema_version, "2.0");
        assert!(val.outputs.contains(&"main".to_string()));
        assert!(val.outputs.contains(&"dry".to_string()));

        // 3. `render --analyze --json` -> Exit 0, 0 clips, non-silent, finite
        let wav_path = tmp.child(&format!("{name}.wav"));
        let wav_str = wav_path.to_string_lossy().into_owned();
        let render_out = run_cli(&["render", &preset_str, "-o", &wav_str, "--analyze", "--json"]);
        assert_exit_code(&render_out, 0, &format!("render --analyze {name}"));
        let tel: TelemetryReport = serde_json::from_value(parse_stdout_json(
            &render_out,
            &format!("render --analyze {name}"),
        ))
        .expect("TelemetryReport");
        assert_eq!(tel.status, "ok");
        assert_eq!(tel.output_path.as_deref(), Some(wav_str.as_str()));
        assert!(!tel.sanity.has_nan_or_inf, "{name}: NaN/Inf detected");
        assert!(!tel.sanity.is_silent, "{name}: silent output");
        assert_eq!(tel.sanity.clipped_samples, 0, "{name}: clipped");
        assert!(
            tel.loudness.true_peak_dbtp <= -0.9,
            "{name}: true_peak_dbtp {} > -0.9",
            tel.loudness.true_peak_dbtp
        );
        assert!(tel.duration_s > 0.0);
    }
}

// ============================================================================
// 3. `physfx loop` E2E: PeriodicSource, --analyze, --no-snap-cycles, Determinism
// ============================================================================

#[test]
fn loop_e2e_heli_rotor_jet_turbine_pouring_water_determinism_and_errors() {
    let tmp = TempDir::new("loop_e2e");
    let root = repo_root();

    // --- 3A. heli_rotor: --snap-cycles, PeriodicSource, smpl chunk, stems, plot, bit-identity ---
    let heli_str = root
        .join("presets/heli_rotor.physfx.json")
        .to_string_lossy()
        .into_owned();
    let heli_a = tmp.child("heli_loop_a.wav");
    let heli_b = tmp.child("heli_loop_b.wav");
    let heli_plot = tmp.child("heli_loop.png");
    let heli_a_str = heli_a.to_string_lossy().into_owned();
    let heli_b_str = heli_b.to_string_lossy().into_owned();
    let heli_plot_str = heli_plot.to_string_lossy().into_owned();

    let out_heli_a = run_cli(&[
        "loop",
        &heli_str,
        "-o",
        &heli_a_str,
        "--duration",
        "2.0",
        "--warmup",
        "0.5",
        "--snap-cycles",
        "--crossfade-ms",
        "60",
        "--stems",
        "dry",
        "--plot",
        &heli_plot_str,
        "--json",
    ]);
    assert_exit_code(&out_heli_a, 0, "loop heli_rotor run A");
    let json_heli_a = parse_stdout_json(&out_heli_a, "loop heli_rotor run A");
    assert_eq!(json_heli_a["status"], "ok");
    assert_eq!(json_heli_a["output_path"], heli_a_str);
    assert_eq!(json_heli_a["cycle_source"], "periodic_source");
    assert_eq!(json_heli_a["plot_path"], heli_plot_str);
    let heli_f0 = json_heli_a["fundamental_hz"]
        .as_f64()
        .expect("heli fundamental_hz");
    assert!(
        (heli_f0 - (320.0 / 60.0)).abs() < 1.0e-6,
        "expected heli fundamental_hz = 320/60, got {heli_f0}"
    );
    assert!(
        json_heli_a["snapped_cycles"].as_u64().unwrap_or(0) >= 1,
        "expected snapped_cycles >= 1"
    );
    let heli_seam = json_heli_a["loop_seam_click_db"]
        .as_f64()
        .expect("heli loop_seam_click_db");
    assert!(
        heli_seam <= 3.0,
        "expected heli loop_seam_click_db <= 3.0 dB, got {heli_seam}"
    );
    assert!(json_heli_a["pdc_total_latency_samples"].as_u64().is_some());
    assert!(json_heli_a["render_time_ms"].as_f64().is_some());
    assert_eq!(json_heli_a["patch_sha256"].as_str().map(str::len), Some(64));
    assert_eq!(json_heli_a["seed"].as_u64(), Some(32004));
    assert_eq!(json_heli_a["resolved_macros"]["rpm"], 320.0);

    let (heli_frames, _heli_smpl) = assert_valid_loop_wav(&heli_a, "heli_loop_a");
    assert_eq!(json_heli_a["loop_region"]["start_sample"].as_u64(), Some(0));
    assert_eq!(
        json_heli_a["loop_region"]["end_sample"].as_u64(),
        Some((heli_frames - 1) as u64)
    );

    // Stem WAV also carries valid smpl loop chunk and matching frame count.
    let heli_dry = tmp.child("heli_loop_a_dry.wav");
    assert!(heli_dry.exists(), "expected heli_loop_a_dry.wav");
    assert_eq!(
        json_heli_a["stems"]["dry"],
        heli_dry.to_string_lossy().as_ref()
    );
    let (heli_dry_frames, _) = assert_valid_loop_wav(&heli_dry, "heli_loop_a_dry");
    assert_eq!(heli_dry_frames, heli_frames);
    assert!(
        std::fs::read(&heli_plot).expect("read heli plot").len() > 500,
        "expected non-empty PNG spectrogram plot"
    );

    // Second run must be bit-identical (SHA-256).
    let out_heli_b = run_cli(&[
        "loop",
        &heli_str,
        "-o",
        &heli_b_str,
        "--duration",
        "2.0",
        "--warmup",
        "0.5",
        "--snap-cycles",
        "--crossfade-ms",
        "60",
        "--json",
    ]);
    assert_exit_code(&out_heli_b, 0, "loop heli_rotor run B");
    let _ = parse_stdout_json(&out_heli_b, "loop heli_rotor run B");
    let bytes_a = std::fs::read(&heli_a).expect("read heli_loop_a");
    let bytes_b = std::fs::read(&heli_b).expect("read heli_loop_b");
    assert_eq!(
        physfx_io::sha256_hex(&bytes_a),
        physfx_io::sha256_hex(&bytes_b),
        "heli_rotor loop WAV SHA-256 diverged between two identical runs"
    );

    // --- 3B. steady-state TurbineSpool loop: --snap-cycles --analyze --json -> TelemetryReport + smpl ---
    // Strip passby automation from jet_turbine_pass so the loop tests steady PeriodicSource coherence.
    let mut jet_val: Value = serde_json::from_slice(
        &std::fs::read(root.join("presets/jet_turbine_pass.physfx.json")).expect("read jet"),
    )
    .expect("parse jet");
    jet_val.as_object_mut().unwrap().remove("automation");
    jet_val["nodes"]["flyby_air"]["config"]["apply_propagation_delay"] = serde_json::json!(false);
    jet_val["nodes"]["flyby_air"]["params"]["distance_m"] = serde_json::json!(35.0);
    jet_val["macros"]["observer_angle_deg"]["default"] = serde_json::json!(45.0);
    let jet_steady_path = tmp.child("jet_steady.physfx.json");
    std::fs::write(
        &jet_steady_path,
        serde_json::to_vec_pretty(&jet_val).expect("serialize steady jet"),
    )
    .expect("write steady jet");
    let jet_str = jet_steady_path.to_string_lossy().into_owned();
    let jet_wav = tmp.child("jet_loop.wav");
    let jet_wav_str = jet_wav.to_string_lossy().into_owned();

    let out_jet = run_cli(&[
        "loop",
        &jet_str,
        "-o",
        &jet_wav_str,
        "--duration",
        "1.2",
        "--warmup",
        "0.4",
        "--snap-cycles",
        "--crossfade-ms",
        "50",
        "--analyze",
        "--json",
    ]);
    assert_exit_code(&out_jet, 0, "loop jet_turbine_pass --analyze");
    let jet_tel: TelemetryReport = serde_json::from_value(parse_stdout_json(
        &out_jet,
        "loop jet_turbine_pass --analyze",
    ))
    .expect("deserialize jet loop TelemetryReport");
    assert_eq!(jet_tel.status, "ok");
    assert_eq!(jet_tel.output_path.as_deref(), Some(jet_wav_str.as_str()));
    assert!(!jet_tel.sanity.has_nan_or_inf);
    assert!(!jet_tel.sanity.is_silent);
    assert_eq!(jet_tel.sanity.clipped_samples, 0);
    let jet_seam = jet_tel
        .sanity
        .loop_seam_click_db
        .expect("jet loop telemetry must populate sanity.loop_seam_click_db");
    assert!(
        jet_seam <= 3.0,
        "expected jet loop_seam_click_db <= 3.0 dB, got {jet_seam}"
    );
    let (_jet_frames, jet_smpl) = assert_valid_loop_wav(&jet_wav, "jet_loop");
    assert_eq!(
        jet_smpl.midi_unity_note, 37,
        "70 Hz (4200 RPM) should encode MIDI unity note 37 (C#2 ~69.3 Hz)"
    );

    // --- 3C. pouring_water: --no-snap-cycles -> cycle_source == "unsnapped" + smpl ---
    let water_str = root
        .join("presets/pouring_water.physfx.json")
        .to_string_lossy()
        .into_owned();
    let water_wav = tmp.child("water_loop.wav");
    let water_wav_str = water_wav.to_string_lossy().into_owned();

    let out_water = run_cli(&[
        "loop",
        &water_str,
        "-o",
        &water_wav_str,
        "--duration",
        "1.2",
        "--warmup",
        "0.3",
        "--no-snap-cycles",
        "--crossfade-ms",
        "60",
        "--json",
    ]);
    assert_exit_code(&out_water, 0, "loop pouring_water --no-snap-cycles");
    let water_json = parse_stdout_json(&out_water, "loop pouring_water --no-snap-cycles");
    assert_eq!(water_json["status"], "ok");
    assert_eq!(water_json["cycle_source"], "unsnapped");
    assert!(water_json["snapped_cycles"].is_null());
    let water_seam = water_json["loop_seam_click_db"]
        .as_f64()
        .expect("water loop_seam_click_db");
    assert!(
        water_seam <= 3.0,
        "expected pouring_water loop_seam_click_db <= 3.0 dB, got {water_seam}"
    );
    let (water_frames, water_smpl) = assert_valid_loop_wav(&water_wav, "water_loop");
    assert_eq!(water_frames, 57_600);
    assert_eq!(water_smpl.midi_unity_note, 60);

    // --- 3D. Default snap-cycles (omitted), --seed override, and stdin `-` piping ---
    let heli_bytes =
        std::fs::read(root.join("presets/heli_rotor.physfx.json")).expect("read heli_rotor");
    let heli_stdin_wav = tmp.child("heli_stdin.wav");
    let heli_stdin_str = heli_stdin_wav.to_string_lossy().into_owned();
    let out_stdin = run_cli_with_stdin(
        &[
            "loop",
            "-",
            "-o",
            &heli_stdin_str,
            "--duration",
            "0.6",
            "--warmup",
            "0.2",
            "--crossfade-ms",
            "30",
            "--seed",
            "777",
            "--json",
        ],
        &heli_bytes,
    );
    assert_exit_code(
        &out_stdin,
        0,
        "loop stdin with default snap-cycles & --seed",
    );
    let stdin_json = parse_stdout_json(&out_stdin, "loop stdin");
    assert_eq!(stdin_json["cycle_source"], "periodic_source");
    assert_eq!(stdin_json["seed"].as_u64(), Some(777));
    let _ = assert_valid_loop_wav(&heli_stdin_wav, "heli_stdin");

    // --- 3E. Human output & exit-code matrix (2, 3, 6) ---
    let human_wav = tmp.child("water_human.wav");
    let human_wav_str = human_wav.to_string_lossy().into_owned();
    let human_out = run_cli(&[
        "loop",
        &water_str,
        "-o",
        &human_wav_str,
        "--duration",
        "0.4",
        "--warmup",
        "0.1",
        "--no-snap-cycles",
        "--crossfade-ms",
        "20",
    ]);
    assert_exit_code(&human_out, 0, "loop human mode");
    assert!(String::from_utf8_lossy(&human_out.stdout).contains("Rendered loop"));

    let dummy_wav = tmp.child("err_loop.wav").to_string_lossy().into_owned();
    let err_limit = run_cli(&[
        "loop",
        &heli_str,
        "-o",
        &dummy_wav,
        "--duration",
        "100.0",
        "--warmup",
        "1.0",
        "--json",
    ]);
    assert_exit_code(&err_limit, 6, "loop exceeding duration limit");
    assert_eq!(
        parse_stdout_json(&err_limit, "loop limit")["code"],
        "resource_limit_exceeded"
    );

    let err_zero = run_cli(&[
        "loop",
        &heli_str,
        "-o",
        &dummy_wav,
        "--duration",
        "0.0",
        "--json",
    ]);
    assert_exit_code(&err_zero, 3, "loop zero duration");
    assert_eq!(
        parse_stdout_json(&err_zero, "loop zero")["code"],
        "schema_validation"
    );

    let err_set = run_cli(&[
        "loop", &heli_str, "-o", &dummy_wav, "--set", "rpm=NaN", "--json",
    ]);
    assert_exit_code(&err_set, 2, "loop malformed --set");
    assert_eq!(
        parse_stdout_json(&err_set, "loop malformed --set")["code"],
        "invalid_args"
    );
}

// ============================================================================
// 4. `physfx batch --sweep ... --loop --snap-cycles --manifest` E2E
// ============================================================================

#[test]
fn batch_rtpc_loop_sweep_e2e_manifest_determinism_and_error_codes() {
    let tmp = TempDir::new("batch_sweep_e2e");
    // Build steady-state TurbineSpool patch (no flyby automation) for RTPC loop sweep verification.
    let mut jet_val: Value = serde_json::from_slice(
        &std::fs::read(repo_root().join("presets/jet_turbine_pass.physfx.json")).expect("read jet"),
    )
    .expect("parse jet");
    jet_val.as_object_mut().unwrap().remove("automation");
    jet_val["nodes"]["flyby_air"]["config"]["apply_propagation_delay"] = serde_json::json!(false);
    jet_val["nodes"]["flyby_air"]["params"]["distance_m"] = serde_json::json!(35.0);
    jet_val["macros"]["observer_angle_deg"]["default"] = serde_json::json!(45.0);
    let jet_path = tmp.child("jet_steady_sweep.physfx.json");
    std::fs::write(
        &jet_path,
        serde_json::to_vec_pretty(&jet_val).expect("serialize steady jet"),
    )
    .expect("write steady jet");
    let jet_str = jet_path.to_string_lossy().into_owned();

    let dir_a = tmp.child("sweep_a");
    let dir_b = tmp.child("sweep_b");
    let dir_a_str = dir_a.to_string_lossy().into_owned();
    let dir_b_str = dir_b.to_string_lossy().into_owned();

    let run_sweep = |out_dir: &str| {
        run_cli(&[
            "batch",
            &jet_str,
            "--out-dir",
            out_dir,
            "--sweep",
            "n1_rpm=2400,3600,4800",
            "--loop",
            "--duration",
            "0.8",
            "--warmup",
            "0.25",
            "--snap-cycles",
            "--manifest",
            "--json",
        ])
    };

    let out_a = run_sweep(&dir_a_str);
    assert_exit_code(&out_a, 0, "batch sweep run A");
    let report_a: BatchReport =
        serde_json::from_value(parse_stdout_json(&out_a, "batch sweep run A"))
            .expect("BatchReport A");

    let out_b = run_sweep(&dir_b_str);
    assert_exit_code(&out_b, 0, "batch sweep run B");
    let report_b: BatchReport =
        serde_json::from_value(parse_stdout_json(&out_b, "batch sweep run B"))
            .expect("BatchReport B");

    assert_eq!(report_a.status, "ok");
    assert_eq!(report_a.count, 3);
    assert_eq!(report_a.variations.len(), 3);
    assert_eq!(report_a.entries.len(), 3);
    assert_eq!(report_b.count, 3);

    // Manifest round-trip and bit-identity across two independent runs.
    let manifest_a = dir_a.join("manifest.json");
    let manifest_b = dir_b.join("manifest.json");
    assert_eq!(
        std::fs::read(&manifest_a).expect("read manifest A"),
        std::fs::read(&manifest_b).expect("read manifest B"),
        "sweep manifest.json must be bit-identical across runs"
    );

    let entries = physfx_io::read_manifest(&manifest_a).expect("read_manifest round-trip");
    assert_eq!(entries.len(), 3);

    let expected_rpms = [2400.0_f64, 3600.0, 4800.0];
    let mut prev_f0 = 0.0_f64;
    for (idx, &rpm) in expected_rpms.iter().enumerate() {
        let entry = &entries[idx];
        let var = &report_a.variations[idx];
        assert_eq!(entry.resolved_macros["n1_rpm"], rpm);
        assert!(
            var.loop_seam_click_db.is_some_and(|db| db <= 3.0),
            "sweep point {rpm} RPM loop_seam_click_db must be <= 3.0 dB, got {:?}",
            var.loop_seam_click_db
        );

        let f0 = entry
            .fundamental_hz
            .expect("sweep entry must record fundamental_hz");
        assert!(
            (f0 - rpm / 60.0).abs() < 1.0e-6,
            "expected fundamental_hz = {}/60, got {f0}",
            rpm
        );
        assert!(
            f0 > prev_f0,
            "fundamental_hz must increase monotonically across sweep: {prev_f0} -> {f0}"
        );
        prev_f0 = f0;

        let wav_a = dir_a.join(&entry.file);
        let wav_b = dir_b.join(&entry.file);
        assert!(wav_a.exists(), "missing sweep WAV {:?}", wav_a);
        assert!(wav_b.exists(), "missing sweep WAV {:?}", wav_b);

        let (frames, smpl) = assert_valid_loop_wav(&wav_a, &entry.file);
        let lr = entry
            .loop_region
            .as_ref()
            .expect("sweep manifest entry must record loop_region");
        assert_eq!(lr.start_sample, 0);
        assert_eq!(lr.end_sample, (frames - 1) as u32);
        assert_eq!(lr.midi_unity_note, smpl.midi_unity_note);
        assert_eq!(lr.midi_pitch_fraction, smpl.midi_pitch_fraction);

        assert_eq!(
            std::fs::read(&wav_a).expect("read sweep wav A"),
            std::fs::read(&wav_b).expect("read sweep wav B"),
            "sweep WAV {} diverged between runs",
            entry.file
        );
    }

    // Human-readable mode check.
    let dir_human = tmp.child("sweep_human");
    let dir_human_str = dir_human.to_string_lossy().into_owned();
    let human_out = run_cli(&[
        "batch",
        &jet_str,
        "--out-dir",
        &dir_human_str,
        "--sweep",
        "n1_rpm=2400,4800",
        "--loop",
        "--duration",
        "0.4",
        "--warmup",
        "0.1",
        "--snap-cycles",
    ]);
    assert_exit_code(&human_out, 0, "batch sweep human mode");
    assert!(String::from_utf8_lossy(&human_out.stdout).contains("Rendered 2 loop sweep points"));

    // Malformed `--sweep` -> Exit Code 2 (`invalid_args`).
    let dir_err = tmp.child("should_not_exist_sweep");
    let dir_err_str = dir_err.to_string_lossy().into_owned();
    for bad_sweep in [
        "missing_equals",
        "=2400,3600",
        "n1_rpm=",
        "n1_rpm=2400,,3600",
        "n1_rpm=2400,",
        "n1_rpm=2400,NaN",
        "n1_rpm=inf",
        "n1_rpm=not_a_number",
    ] {
        let out = run_cli(&[
            "batch",
            &jet_str,
            "--out-dir",
            &dir_err_str,
            "--sweep",
            bad_sweep,
            "--json",
        ]);
        assert_exit_code(&out, 2, &format!("malformed --sweep {bad_sweep}"));
        let err = parse_stdout_json(&out, &format!("malformed --sweep {bad_sweep}"));
        assert_eq!(err["exit_code"], 2);
        assert_eq!(err["code"], "invalid_args");
    }

    // Unknown sweep macro -> Exit Code 3 (`schema_validation`) with typo suggestion.
    let typo_out = run_cli(&[
        "batch",
        &jet_str,
        "--out-dir",
        &dir_err_str,
        "--sweep",
        "n1_rmp=2400,3600",
        "--json",
    ]);
    assert_exit_code(&typo_out, 3, "unknown sweep macro");
    let typo_err = parse_stdout_json(&typo_out, "unknown sweep macro");
    assert_eq!(typo_err["exit_code"], 3);
    assert_eq!(typo_err["code"], "schema_validation");
    assert_eq!(typo_err["suggestion"], "n1_rpm");
}

// ============================================================================
// 5. `physfx optimize` E2E: Loss Reduction, Valid Patch Output, Determinism & Errors
// ============================================================================

#[test]
fn optimize_e2e_reduces_loss_exports_valid_patch_is_deterministic_and_handles_errors() {
    let tmp = TempDir::new("optimize_e2e");

    // 1. Render a fast 0.25 s reference WAV at ground-truth macros (freq=440 Hz, cutoff=2400 Hz).
    let truth_patch_path = tmp.child("truth.physfx.json");
    let truth_bytes = serde_json::to_vec_pretty(&synthetic_optimize_patch_json(440.0, 2400.0))
        .expect("serialize truth patch");
    std::fs::write(&truth_patch_path, &truth_bytes).expect("write truth patch");

    let ref_wav = tmp.child("ref.wav");
    let ref_wav_str = ref_wav.to_string_lossy().into_owned();
    let render_ref = run_cli(&[
        "render",
        truth_patch_path.to_string_lossy().as_ref(),
        "-o",
        &ref_wav_str,
        "--json",
    ]);
    assert_exit_code(&render_ref, 0, "render optimize reference");
    let _ = parse_stdout_json(&render_ref, "render optimize reference");

    // 2. Write a perturbed starting patch (freq=210 Hz, cutoff=750 Hz).
    let perturbed_path = tmp.child("perturbed.physfx.json");
    let perturbed_bytes = serde_json::to_vec_pretty(&synthetic_optimize_patch_json(210.0, 750.0))
        .expect("serialize perturbed patch");
    std::fs::write(&perturbed_path, &perturbed_bytes).expect("write perturbed patch");
    let perturbed_str = perturbed_path.to_string_lossy().into_owned();

    // 3. Optimize run A with `--params macros.* --budget 28 --seed 7`.
    let tuned_a = tmp.child("tuned_a.physfx.json");
    let tuned_a_str = tuned_a.to_string_lossy().into_owned();
    let opt_a = run_cli(&[
        "optimize",
        &perturbed_str,
        "--reference",
        &ref_wav_str,
        "--params",
        "macros.*",
        "--budget",
        "28",
        "--seed",
        "7",
        "-o",
        &tuned_a_str,
        "--json",
    ]);
    assert_exit_code(&opt_a, 0, "optimize run A");
    let report_a: OptimizeReport =
        serde_json::from_value(parse_stdout_json(&opt_a, "optimize run A"))
            .expect("deserialize OptimizeReport A");

    assert_eq!(report_a.status, "ok");
    assert_eq!(report_a.output_path.as_deref(), Some(tuned_a_str.as_str()));
    assert_eq!(report_a.evaluations, 28);
    assert!(report_a.generations >= 1);
    assert!(report_a.initial_loss.is_finite() && report_a.initial_loss > 0.0);
    assert!(report_a.best_loss.is_finite());
    assert!(
        report_a.best_loss < report_a.initial_loss,
        "expected optimization to strictly reduce loss: initial={}, best={}",
        report_a.initial_loss,
        report_a.best_loss
    );
    assert!(report_a.reference_diff.enabled);
    assert!(report_a.tuned_params.contains_key("macros.freq_hz"));
    assert!(report_a.tuned_params.contains_key("macros.cutoff_hz"));

    // Verify exported tuned JSON ends with trailing newline and passes `physfx validate --json`.
    let tuned_a_bytes = std::fs::read(&tuned_a).expect("read tuned_a.physfx.json");
    assert!(
        tuned_a_bytes.ends_with(b"\n"),
        "tuned patch JSON must end with trailing newline"
    );
    let val_tuned = run_cli(&["validate", &tuned_a_str, "--json"]);
    assert_exit_code(&val_tuned, 0, "validate tuned_a.physfx.json");
    let val_report: ValidationReport =
        serde_json::from_value(parse_stdout_json(&val_tuned, "validate tuned_a"))
            .expect("ValidationReport");
    assert_eq!(val_report.status, "ok");

    // 4. Optimize run B with identical `--seed 7` (also testing stdin `-` & comma-delimited `--params`).
    let tuned_b = tmp.child("tuned_b.physfx.json");
    let tuned_b_str = tuned_b.to_string_lossy().into_owned();
    let opt_b = run_cli_with_stdin(
        &[
            "optimize",
            "-",
            "--reference",
            &ref_wav_str,
            "--params",
            "macros.freq_hz,macros.cutoff_hz",
            "--budget",
            "28",
            "--seed",
            "7",
            "-o",
            &tuned_b_str,
            "--json",
        ],
        &perturbed_bytes,
    );
    assert_exit_code(&opt_b, 0, "optimize run B");
    let report_b: OptimizeReport =
        serde_json::from_value(parse_stdout_json(&opt_b, "optimize run B"))
            .expect("deserialize OptimizeReport B");

    assert_eq!(
        report_a.best_loss.to_bits(),
        report_b.best_loss.to_bits(),
        "optimize best_loss must be bit-identical across runs with identical seed"
    );
    assert_eq!(
        report_a.tuned_params, report_b.tuned_params,
        "optimize tuned_params must be bit-identical across runs with identical seed"
    );
    assert_eq!(
        tuned_a_bytes,
        std::fs::read(&tuned_b).expect("read tuned_b.physfx.json"),
        "tuned patch JSON files must be byte-identical across identical seed runs"
    );

    // 5. Human-readable mode + repeatable `--params` flags.
    let tuned_human = tmp.child("tuned_human.physfx.json");
    let tuned_human_str = tuned_human.to_string_lossy().into_owned();
    let opt_human = run_cli(&[
        "optimize",
        &perturbed_str,
        "--reference",
        &ref_wav_str,
        "--params",
        "macros.freq_hz",
        "--params",
        "macros.cutoff_hz",
        "--budget",
        "8",
        "--seed",
        "7",
        "-o",
        &tuned_human_str,
    ]);
    assert_exit_code(&opt_human, 0, "optimize human mode");
    let human_stdout = String::from_utf8_lossy(&opt_human.stdout);
    assert!(human_stdout.contains("Optimized patch written to"));
    assert!(human_stdout.contains("macros.freq_hz"));

    // 6. Error codes: Exit 6 on `--budget 2000`, Exit 3 on unknown `--params macros.bogus`,
    //    Exit 1 on missing `--reference`.
    let dummy_out = tmp.child("err_tuned.json").to_string_lossy().into_owned();

    let err_budget = run_cli(&[
        "optimize",
        &perturbed_str,
        "--reference",
        &ref_wav_str,
        "--params",
        "macros.*",
        "--budget",
        "2000",
        "--seed",
        "7",
        "-o",
        &dummy_out,
        "--json",
    ]);
    assert_exit_code(&err_budget, 6, "optimize --budget 2000");
    let err_budget_val = parse_stdout_json(&err_budget, "optimize --budget 2000");
    assert_eq!(err_budget_val["exit_code"], 6);
    assert_eq!(err_budget_val["code"], "resource_limit_exceeded");

    let err_param = run_cli(&[
        "optimize",
        &perturbed_str,
        "--reference",
        &ref_wav_str,
        "--params",
        "macros.bogus",
        "--budget",
        "10",
        "--seed",
        "7",
        "-o",
        &dummy_out,
        "--json",
    ]);
    assert_exit_code(&err_param, 3, "optimize --params macros.bogus");
    let err_param_val = parse_stdout_json(&err_param, "optimize --params macros.bogus");
    assert_eq!(err_param_val["exit_code"], 3);
    assert_eq!(err_param_val["code"], "schema_validation");

    let missing_ref = tmp
        .child("does_not_exist_ref.wav")
        .to_string_lossy()
        .into_owned();
    let err_ref = run_cli(&[
        "optimize",
        &perturbed_str,
        "--reference",
        &missing_ref,
        "--params",
        "macros.*",
        "--budget",
        "10",
        "--seed",
        "7",
        "-o",
        &dummy_out,
        "--json",
    ]);
    assert_exit_code(&err_ref, 1, "optimize missing reference");
    let err_ref_val = parse_stdout_json(&err_ref, "optimize missing reference");
    assert_eq!(err_ref_val["exit_code"], 1);
    assert_eq!(err_ref_val["code"], "io_error");
}
