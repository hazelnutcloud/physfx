#![forbid(unsafe_code)]

//! End-to-end integration tests for the real `physfx` binary covering:
//! - Schema & canonical material table drift against committed repository artifacts
//! - Compact node catalog & per-node Draft 2020-12 JSON Schema discovery
//! - Starter preset catalog, init (from any working directory), validation, and telemetry
//! - Bit-identical golden determinism across repeated renders
//! - Stdin piping (`-`), TOML patches, `--set` macro overrides, `--stems` export, and `analyze`
//! - Standardized exit-code matrix (0, 1, 2, 3, 4, 6) and strict `--json` stdout hygiene

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use physfx_analysis::TelemetryReport;
use physfx_engine::ValidationReport;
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
    "FireballTurbulence",
    "FriedlanderBlast",
    "GameFeelMaster",
    "ModalBank",
    "SpatialPanner",
    "utility.ControlMix",
    "utility.Envelope",
    "utility.Filter",
    "utility.Noise",
    "utility.Oscillator",
    "utility.Waveshaper",
];

const ALL_STARTER_PRESETS: &[(&str, &str)] = &[
    (
        "assault_rifle_556_downrange",
        "presets/assault_rifle_556_downrange.physfx.json",
    ),
    ("brake_squeal", "presets/brake_squeal.physfx.json"),
    (
        "explosion_artillery",
        "presets/explosion_artillery.physfx.json",
    ),
    ("friedlander_blast", "presets/friedlander_blast.physfx.json"),
    ("lightning_strike", "presets/lightning_strike.physfx.json"),
    (
        "phase1_gunshot_core",
        "presets/phase1_gunshot_core.physfx.json",
    ),
    ("steel_impact", "presets/steel_impact.physfx.json"),
    ("sword_whoosh", "presets/sword_whoosh.physfx.json"),
    (
        "utility_synth_sweep",
        "presets/utility_synth_sweep.physfx.json",
    ),
];

const PHASE1_STARTER_PRESETS: &[(&str, &str)] = &[
    ("friedlander_blast", "presets/friedlander_blast.physfx.json"),
    ("steel_impact", "presets/steel_impact.physfx.json"),
    (
        "phase1_gunshot_core",
        "presets/phase1_gunshot_core.physfx.json",
    ),
    (
        "utility_synth_sweep",
        "presets/utility_synth_sweep.physfx.json",
    ),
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
        let path = std::env::temp_dir().join(format!("physfx_cli_e2e_{pid}_{id}_{label}"));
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

fn assert_spectral_segment_valid(
    seg: &physfx_analysis::SegmentSpectral,
    label: &str,
    require_nonzero: bool,
) {
    assert!(
        seg.centroid_hz.is_finite() && seg.centroid_hz >= 0.0,
        "{label}: invalid centroid_hz {}",
        seg.centroid_hz
    );
    assert!(
        seg.rolloff_85_hz.is_finite() && seg.rolloff_85_hz >= 0.0,
        "{label}: invalid rolloff_85_hz {}",
        seg.rolloff_85_hz
    );
    assert!(
        seg.flatness.is_finite() && (0.0..=1.0001).contains(&seg.flatness),
        "{label}: invalid flatness {}",
        seg.flatness
    );
    let r = &seg.band_energy_ratio;
    let sum = r.sub + r.bass + r.mid + r.high + r.air;
    assert!(sum.is_finite(), "{label}: non-finite band_energy_ratio sum");
    if require_nonzero {
        assert!(
            seg.centroid_hz > 0.0,
            "{label}: expected positive centroid_hz"
        );
        assert!(
            (sum - 1.0).abs() < 1e-3,
            "{label}: expected band energy ratios to sum to 1.0, got {sum}"
        );
    }
}

fn minimal_valid_patch_json() -> Value {
    json!({
        "schema_version": "2.0",
        "meta": {
            "name": "minimal_test",
            "category": "test",
            "description": "Minimal valid Phase 1 test patch"
        },
        "render": {
            "sample_rate": 48000,
            "channels": 1,
            "bit_depth": "pcm16",
            "duration_s": 0.1,
            "seed": 7
        },
        "events": [
            { "id": "trig", "time_s": 0.002, "target": "blast", "velocity": 1.0 }
        ],
        "nodes": {
            "blast": {
                "type": "FriedlanderBlast",
                "config": { "mode": "Parametric" },
                "params": {
                    "peak_pressure_kpa": 10.0,
                    "positive_phase_ms": 1.5,
                    "decay_alpha": 1.5
                }
            },
            "master": {
                "type": "GameFeelMaster",
                "config": { "oversample_factor": 2, "lookahead_ms": 1.0 },
                "params": {
                    "mic_sensitivity_spl_db": 165.0,
                    "true_peak_dbtp": -1.0
                }
            }
        },
        "connections": [
            { "from": "blast.out", "to": "master.in", "gain_db": 0.0 }
        ],
        "outputs": {
            "main": "master.out"
        }
    })
}

// ============================================================================
// 1. Schema & Material Table Drift Tests
// ============================================================================

#[test]
fn schema_all_matches_committed_patch_v2_schema_byte_for_byte() {
    let out = run_cli(&["schema", "--all"]);
    assert_exit_code(&out, 0, "physfx schema --all");
    assert!(out.stderr.is_empty(), "expected empty stderr");

    let committed_path = repo_root().join("schemas/patch.v2.schema.json");
    let committed_bytes =
        std::fs::read(&committed_path).expect("read committed schemas/patch.v2.schema.json");

    assert_eq!(
        out.stdout, committed_bytes,
        "schemas/patch.v2.schema.json drifted from `physfx schema --all` output"
    );

    let bundle: Value = serde_json::from_slice(&committed_bytes).expect("valid JSON bundle");
    assert_eq!(
        bundle["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    assert_eq!(bundle["schema_version"], "2.0");
    let nodes = bundle["nodes"].as_object().expect("bundle.nodes object");
    assert_eq!(nodes.len(), ALL_BUILTIN_NODES.len());
    for &node in ALL_BUILTIN_NODES {
        assert!(nodes.contains_key(node), "bundle.nodes missing `{node}`");
    }
}

#[test]
fn canonical_materials_file_matches_graph_material_presets_json() {
    let committed_path = repo_root().join("presets/materials/canonical_materials.json");
    let committed_bytes = std::fs::read(&committed_path)
        .expect("read committed presets/materials/canonical_materials.json");

    let expected_val = physfx_graph::material_presets_json();
    let mut expected_bytes = serde_json::to_string_pretty(&expected_val)
        .expect("serialize material_presets_json")
        .into_bytes();
    expected_bytes.push(b'\n');

    assert_eq!(
        committed_bytes, expected_bytes,
        "presets/materials/canonical_materials.json drifted from physfx_graph::material_presets_json()"
    );

    let parsed: Value = serde_json::from_slice(&committed_bytes).expect("valid JSON");
    assert_eq!(parsed, expected_val);

    // Also verify `physfx preset init canonical_materials` matches byte-for-byte from any cwd.
    let tmp = TempDir::new("materials_init");
    let init_out = run_cli_in_dir(tmp.path(), &["preset", "init", "canonical_materials"]);
    assert_exit_code(&init_out, 0, "preset init canonical_materials");
    assert_eq!(init_out.stdout, committed_bytes);
}

// ============================================================================
// 2. Schema Discovery & Typo Suggestion Tests
// ============================================================================

#[test]
fn schema_discovery_list_nodes_and_typo_suggestion() {
    // --list returns all 18 built-in Phase 1 + Phase 2 nodes with type, category, summary, ports.
    let list_out = run_cli(&["schema", "--list", "--json"]);
    assert_exit_code(&list_out, 0, "schema --list");
    let list_val = parse_stdout_json(&list_out, "schema --list");
    let entries = list_val.as_array().expect("schema --list JSON array");
    assert_eq!(entries.len(), ALL_BUILTIN_NODES.len());

    let listed_types: Vec<&str> = entries
        .iter()
        .map(|entry| {
            assert!(entry["category"].is_string(), "missing category");
            assert!(entry["summary"].is_string(), "missing summary");
            let ports = entry["ports"].as_array().expect("ports array");
            assert!(!ports.is_empty(), "node must declare ports");
            entry["type"].as_str().expect("type string")
        })
        .collect();

    for &expected in ALL_BUILTIN_NODES {
        assert!(
            listed_types.contains(&expected),
            "schema --list missing `{expected}`"
        );
    }

    // --node <Name> succeeds for every one of the 18 built-in nodes.
    for &node_name in ALL_BUILTIN_NODES {
        let out = run_cli(&["schema", "--node", node_name, "--json"]);
        assert_exit_code(&out, 0, &format!("schema --node {node_name}"));
        let schema = parse_stdout_json(&out, &format!("schema --node {node_name}"));
        assert_eq!(
            schema["$schema"],
            "https://json-schema.org/draft/2020-12/schema"
        );
        assert_eq!(schema["title"], node_name);
        assert!(schema["properties"]["config"].is_object());
        assert!(schema["properties"]["params"].is_object());
        assert!(schema["ports"].is_array());
    }

    // Unknown node name exits 3 with json_pointer "/nodes" and nearest suggestion.
    let typo_json = run_cli(&["schema", "--node", "FriedlanderBlst", "--json"]);
    assert_exit_code(&typo_json, 3, "schema --node typo --json");
    let err_val = parse_stdout_json(&typo_json, "schema --node typo --json");
    assert_eq!(err_val["status"], "error");
    assert_eq!(err_val["exit_code"], 3);
    assert_eq!(err_val["json_pointer"], "/nodes");
    assert_eq!(err_val["suggestion"], "FriedlanderBlast");

    // Without --json, error goes to stderr (stdout empty) and still exits 3.
    let typo_stderr = run_cli(&["schema", "--node", "FriedlanderBlst"]);
    assert_exit_code(&typo_stderr, 3, "schema --node typo");
    assert!(typo_stderr.stdout.is_empty());
    let stderr_val: Value =
        serde_json::from_slice(&typo_stderr.stderr).expect("structured stderr JSON");
    assert_eq!(stderr_val["json_pointer"], "/nodes");
    assert_eq!(stderr_val["suggestion"], "FriedlanderBlast");

    // Neither --list, --node, nor --all exits 2.
    let missing_flag = run_cli(&["schema", "--json"]);
    assert_exit_code(&missing_flag, 2, "schema missing mode flag");
    let missing_val = parse_stdout_json(&missing_flag, "schema missing mode flag");
    assert_eq!(missing_val["exit_code"], 2);
    assert_eq!(missing_val["code"], "invalid_args");

    // Conflicting flags exits 2.
    let conflict = run_cli(&["schema", "--list", "--all", "--json"]);
    assert_exit_code(&conflict, 2, "schema conflicting flags");
    let conflict_val = parse_stdout_json(&conflict, "schema conflicting flags");
    assert_eq!(conflict_val["exit_code"], 2);
}

// ============================================================================
// 3. Preset Commands, Validation & Render Telemetry Across All 4 Starter Patches
// ============================================================================

#[test]
fn preset_list_and_init_work_from_arbitrary_working_directory() {
    let tmp = TempDir::new("preset_cmds");

    let list_out = run_cli_in_dir(tmp.path(), &["preset", "list", "--json"]);
    assert_exit_code(&list_out, 0, "preset list --json");
    let list_val = parse_stdout_json(&list_out, "preset list --json");
    assert_eq!(list_val["status"], "ok");
    let patches = list_val["patches"].as_array().expect("patches array");
    assert_eq!(patches.len(), ALL_STARTER_PRESETS.len());

    // Verify each starter preset can be initialized from a different working directory
    // and matches the committed file byte-for-byte.
    for &(name, rel_path) in ALL_STARTER_PRESETS {
        let committed = std::fs::read(repo_root().join(rel_path)).expect("read committed preset");

        let stdout_init = run_cli_in_dir(tmp.path(), &["preset", "init", name]);
        assert_exit_code(&stdout_init, 0, &format!("preset init {name}"));
        assert_eq!(
            stdout_init.stdout, committed,
            "preset init `{name}` differs from committed `{rel_path}`"
        );

        let dest = tmp.child(&format!("{name}.json"));
        let dest_str = dest.to_string_lossy().into_owned();
        let file_init = run_cli_in_dir(
            tmp.path(),
            &["preset", "init", name, "-o", &dest_str, "--json"],
        );
        assert_exit_code(&file_init, 0, &format!("preset init {name} -o"));
        let init_val = parse_stdout_json(&file_init, &format!("preset init {name} -o"));
        assert_eq!(init_val["status"], "ok");
        assert_eq!(init_val["preset"], name);
        assert_eq!(init_val["kind"], "patch");
        assert_eq!(
            std::fs::read(&dest).expect("read written preset"),
            committed
        );
    }

    // Unknown preset name exits 3 with typo suggestion.
    let bad = run_cli_in_dir(
        tmp.path(),
        &["preset", "init", "friedlander_blst", "--json"],
    );
    assert_exit_code(&bad, 3, "preset init unknown");
    let bad_val = parse_stdout_json(&bad, "preset init unknown");
    assert_eq!(bad_val["exit_code"], 3);
    assert_eq!(bad_val["suggestion"], "friedlander_blast");
}

#[test]
fn all_four_starter_presets_validate_render_telemetry_and_wav_chunks() {
    let tmp = TempDir::new("all_presets_render");
    let root = repo_root();

    for &(name, rel_path) in PHASE1_STARTER_PRESETS {
        let preset_path = root.join(rel_path);
        let preset_str = preset_path.to_string_lossy().into_owned();

        // 1. Validate with --json
        let val_out = run_cli(&["validate", &preset_str, "--json"]);
        assert_exit_code(&val_out, 0, &format!("validate {name}"));
        let val_json = parse_stdout_json(&val_out, &format!("validate {name}"));
        let report: ValidationReport =
            serde_json::from_value(val_json).expect("deserialize ValidationReport");
        assert_eq!(report.status, "ok");
        assert_eq!(report.schema_version, "2.0");
        assert!(report.node_count >= 2);
        assert!(report.pdc_total_latency_samples > 0);
        assert!(report.outputs.contains(&"main".to_string()));

        // Verify utility_synth_sweep exercises all 6 utility.* nodes and adds 4x Waveshaper PDC.
        if name == "utility_synth_sweep" {
            let patch_doc: Value = serde_json::from_slice(
                &std::fs::read(&preset_path).expect("read utility_synth_sweep"),
            )
            .expect("parse utility_synth_sweep");
            let types: Vec<&str> = patch_doc["nodes"]
                .as_object()
                .expect("nodes obj")
                .values()
                .map(|n| n["type"].as_str().expect("node type"))
                .collect();
            for expected_util in [
                "utility.Oscillator",
                "utility.Noise",
                "utility.Envelope",
                "utility.ControlMix",
                "utility.Filter",
                "utility.Waveshaper",
                "GameFeelMaster",
            ] {
                assert!(
                    types.contains(&expected_util),
                    "utility_synth_sweep missing `{expected_util}`"
                );
            }
            // GameFeelMaster alone (4x + 2ms lookahead @ 48kHz) is 119 samples;
            // 4x Waveshaper + 2x Oscillator upstream pushes PDC strictly higher.
            assert!(
                report.pdc_total_latency_samples > 119,
                "expected 4x oversampling PDC > 119, got {}",
                report.pdc_total_latency_samples
            );
        }

        // 2. Render with --analyze --json
        let wav_path = tmp.child(&format!("{name}.wav"));
        let wav_str = wav_path.to_string_lossy().into_owned();
        let render_out = run_cli(&["render", &preset_str, "-o", &wav_str, "--analyze", "--json"]);
        assert_exit_code(&render_out, 0, &format!("render --analyze {name}"));
        let telemetry_val = parse_stdout_json(&render_out, &format!("render --analyze {name}"));
        let telemetry: TelemetryReport =
            serde_json::from_value(telemetry_val).expect("deserialize TelemetryReport");

        assert_eq!(telemetry.status, "ok");
        assert_eq!(telemetry.output_path.as_deref(), Some(wav_str.as_str()));
        assert!(!telemetry.sanity.has_nan_or_inf, "{name}: NaN/Inf detected");
        assert!(!telemetry.sanity.is_silent, "{name}: silent output");
        assert_eq!(telemetry.sanity.clipped_samples, 0, "{name}: clipped");
        assert!(
            telemetry.loudness.true_peak_dbtp <= -0.9,
            "{name}: true_peak_dbtp {} > -0.9",
            telemetry.loudness.true_peak_dbtp
        );
        assert!(telemetry.duration_s > 0.0);
        assert_eq!(
            telemetry.pdc_total_latency_samples,
            report.pdc_total_latency_samples
        );
        assert_spectral_segment_valid(
            &telemetry.spectral.segments.onset_0_50ms,
            &format!("{name}/onset"),
            true,
        );
        assert_spectral_segment_valid(
            &telemetry.spectral.segments.body_50_250ms,
            &format!("{name}/body"),
            true,
        );
        assert_spectral_segment_valid(
            &telemetry.spectral.segments.tail_250ms_plus,
            &format!("{name}/tail"),
            false,
        );

        // 3. Inspect WAV chunks (`bext` + `cue ` + `peak` label)
        let wav_bytes = std::fs::read(&wav_path).expect("read rendered WAV");
        let wav_info = physfx_io::inspect_wav_chunks(&wav_bytes).expect("inspect WAV chunks");
        let bext = wav_info.bext.as_ref().expect("WAV must contain bext chunk");
        assert_eq!(bext.originator, "physfx");
        assert!(
            bext.coding_history.contains("patch_sha256="),
            "{name}: bext missing patch_sha256"
        );
        assert!(
            bext.coding_history.contains("seed="),
            "{name}: bext missing seed"
        );
        assert!(
            !wav_info.cue_points.is_empty(),
            "{name}: WAV must contain cue chunk"
        );
        assert!(
            wav_info.labels.iter().any(|l| l.label == "peak"),
            "{name}: WAV cue label must include `peak`"
        );

        // 4. Render with --json (without --analyze) and verify summary contract
        let wav_plain = tmp.child(&format!("{name}_plain.wav"));
        let wav_plain_str = wav_plain.to_string_lossy().into_owned();
        let plain_out = run_cli(&["render", &preset_str, "-o", &wav_plain_str, "--json"]);
        assert_exit_code(&plain_out, 0, &format!("render --json {name}"));
        let summary = parse_stdout_json(&plain_out, &format!("render --json {name}"));
        assert_eq!(summary["status"], "ok");
        assert_eq!(summary["output_path"], wav_plain_str);
        assert!(summary["stems"].is_object());
        assert!(summary["duration_s"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(summary["render_time_ms"].as_f64().unwrap_or(-1.0) >= 0.0);
        assert_eq!(
            summary["pdc_total_latency_samples"].as_u64(),
            Some(report.pdc_total_latency_samples as u64)
        );
        let sha = summary["patch_sha256"].as_str().expect("patch_sha256");
        assert_eq!(sha.len(), 64);
        assert!(summary["seed"].is_u64());
        assert!(summary["resolved_macros"].is_object());
    }
}

// ============================================================================
// 4. Golden Determinism Tests
// ============================================================================

#[test]
fn golden_determinism_bit_identical_wav_across_repeated_renders() {
    let tmp = TempDir::new("determinism");
    let root = repo_root();

    for rel_path in [
        "presets/phase1_gunshot_core.physfx.json",
        "presets/utility_synth_sweep.physfx.json",
    ] {
        let preset_str = root.join(rel_path).to_string_lossy().into_owned();
        let stem = Path::new(rel_path)
            .file_stem()
            .expect("stem")
            .to_string_lossy();
        let wav_a = tmp.child(&format!("{stem}_a.wav"));
        let wav_b = tmp.child(&format!("{stem}_b.wav"));
        let wav_a_str = wav_a.to_string_lossy().into_owned();
        let wav_b_str = wav_b.to_string_lossy().into_owned();

        let out_a = run_cli(&["render", &preset_str, "-o", &wav_a_str, "--json"]);
        assert_exit_code(&out_a, 0, &format!("determinism run A {stem}"));
        let out_b = run_cli(&["render", &preset_str, "-o", &wav_b_str, "--json"]);
        assert_exit_code(&out_b, 0, &format!("determinism run B {stem}"));

        let bytes_a = std::fs::read(&wav_a).expect("read run A wav");
        let bytes_b = std::fs::read(&wav_b).expect("read run B wav");
        let hash_a = physfx_io::sha256_hex(&bytes_a);
        let hash_b = physfx_io::sha256_hex(&bytes_b);

        assert_eq!(
            hash_a, hash_b,
            "{stem}: WAV SHA-256 diverged between identical renders"
        );
        assert_eq!(
            bytes_a, bytes_b,
            "{stem}: WAV bytes diverged between identical renders"
        );
    }
}

// ============================================================================
// 5. Stdin, TOML, --set, --stems, and `physfx analyze` Tests
// ============================================================================

#[test]
fn stdin_toml_macro_set_stems_and_analyze_pipeline() {
    let tmp = TempDir::new("pipeline_features");
    let gunshot_path = repo_root().join("presets/phase1_gunshot_core.physfx.json");
    let gunshot_str = gunshot_path.to_string_lossy().into_owned();
    let gunshot_bytes = std::fs::read(&gunshot_path).expect("read gunshot preset");

    // 1. Stdin JSON piping for `validate -` and `render -` produces bit-identical WAV to file render.
    let val_stdin = run_cli_with_stdin(&["validate", "-", "--json"], &gunshot_bytes);
    assert_exit_code(&val_stdin, 0, "validate - stdin JSON");
    let val_report: ValidationReport =
        serde_json::from_value(parse_stdout_json(&val_stdin, "validate - stdin"))
            .expect("ValidationReport");
    assert_eq!(val_report.patch_name, "phase1_gunshot_core");

    let wav_file = tmp.child("from_file.wav");
    let wav_stdin = tmp.child("from_stdin.wav");
    let wav_file_str = wav_file.to_string_lossy().into_owned();
    let wav_stdin_str = wav_stdin.to_string_lossy().into_owned();

    let out_file = run_cli(&["render", &gunshot_str, "-o", &wav_file_str, "--json"]);
    assert_exit_code(&out_file, 0, "render file baseline");
    let out_stdin = run_cli_with_stdin(
        &["render", "-", "-o", &wav_stdin_str, "--json"],
        &gunshot_bytes,
    );
    assert_exit_code(&out_stdin, 0, "render stdin JSON");
    let _ = parse_stdout_json(&out_stdin, "render stdin JSON");

    let bytes_file = std::fs::read(&wav_file).expect("read file wav");
    let bytes_stdin = std::fs::read(&wav_stdin).expect("read stdin wav");
    assert_eq!(
        physfx_io::sha256_hex(&bytes_file),
        physfx_io::sha256_hex(&bytes_stdin),
        "stdin render must be bit-identical to file render"
    );

    // 2. TOML patch file + TOML via stdin (`-` auto-detection).
    let toml_patch = r#"
schema_version = "2.0"

[meta]
name = "toml_blast_test"
category = "weapon.explosion"
description = "TOML format integration test patch"

[render]
sample_rate = 48000
channels = 2
bit_depth = "pcm24"
duration_s = 0.25
seed = 555

[macros.yield_kg]
default = 1.5
min = 0.1
max = 100.0

[[events]]
id = "boom"
time_s = 0.005
target = "blast"
velocity = 1.0

[nodes.blast]
type = "FriedlanderBlast"
config = { mode = "TntYield" }
params = { yield_kg = "macros.yield_kg", source_ref_m = 10.0 }

[nodes.master]
type = "GameFeelMaster"
config = { oversample_factor = 4, lookahead_ms = 2.0 }
params = { mic_sensitivity_spl_db = 175.0, true_peak_dbtp = -1.0 }

[[connections]]
from = "blast.out"
to = "master.in"
gain_db = 0.0

[outputs]
main = "master.out"
"#;
    let toml_path = tmp.child("test.toml");
    std::fs::write(&toml_path, toml_patch).expect("write test.toml");
    let toml_path_str = toml_path.to_string_lossy().into_owned();

    let wav_toml_file = tmp.child("toml_file.wav");
    let wav_toml_stdin = tmp.child("toml_stdin.wav");
    let wav_toml_file_str = wav_toml_file.to_string_lossy().into_owned();
    let wav_toml_stdin_str = wav_toml_stdin.to_string_lossy().into_owned();

    let toml_out = run_cli(&["render", &toml_path_str, "-o", &wav_toml_file_str, "--json"]);
    assert_exit_code(&toml_out, 0, "render .toml file");
    let _ = parse_stdout_json(&toml_out, "render .toml file");

    let toml_stdin_out = run_cli_with_stdin(
        &["render", "-", "-o", &wav_toml_stdin_str, "--json"],
        toml_patch.as_bytes(),
    );
    assert_exit_code(&toml_stdin_out, 0, "render TOML via stdin");
    let _ = parse_stdout_json(&toml_stdin_out, "render TOML via stdin");
    assert_eq!(
        std::fs::read(&wav_toml_file).expect("read toml file wav"),
        std::fs::read(&wav_toml_stdin).expect("read toml stdin wav"),
        "TOML file and TOML stdin renders must be bit-identical"
    );

    // 3. `--set` macro override on validate & render (verifying distinct audio output).
    let val_set = run_cli(&[
        "validate",
        &gunshot_str,
        "--set",
        "barrel_length_m=0.72",
        "--set",
        "cinematic_punch=0.1",
        "--json",
    ]);
    assert_exit_code(&val_set, 0, "validate --set");
    let val_set_report: ValidationReport =
        serde_json::from_value(parse_stdout_json(&val_set, "validate --set"))
            .expect("ValidationReport");
    assert_eq!(val_set_report.resolved_macros["barrel_length_m"], 0.72);
    assert_eq!(val_set_report.resolved_macros["cinematic_punch"], 0.1);

    let wav_override = tmp.child("override.wav");
    let wav_override_str = wav_override.to_string_lossy().into_owned();
    let render_set = run_cli(&[
        "render",
        &gunshot_str,
        "-o",
        &wav_override_str,
        "--set",
        "barrel_length_m=0.72",
        "--set",
        "cinematic_punch=0.1",
        "--json",
    ]);
    assert_exit_code(&render_set, 0, "render --set");
    let set_summary = parse_stdout_json(&render_set, "render --set");
    assert_eq!(set_summary["resolved_macros"]["barrel_length_m"], 0.72);
    assert_eq!(set_summary["resolved_macros"]["cinematic_punch"], 0.1);
    let bytes_override = std::fs::read(&wav_override).expect("read override wav");
    assert_ne!(
        physfx_io::sha256_hex(&bytes_file),
        physfx_io::sha256_hex(&bytes_override),
        "--set macro override must change rendered audio"
    );

    // 4. `--stems dry,mech` export and decode verification.
    let wav_stems = tmp.child("gunshot.wav");
    let wav_stems_str = wav_stems.to_string_lossy().into_owned();
    let stems_out = run_cli(&[
        "render",
        &gunshot_str,
        "-o",
        &wav_stems_str,
        "--stems",
        "dry,mech",
        "--json",
    ]);
    assert_exit_code(&stems_out, 0, "render --stems dry,mech");
    let stems_summary = parse_stdout_json(&stems_out, "render --stems dry,mech");

    let dry_path = tmp.child("gunshot_dry.wav");
    let mech_path = tmp.child("gunshot_mech.wav");
    assert_eq!(
        stems_summary["stems"]["dry"],
        dry_path.to_string_lossy().as_ref()
    );
    assert_eq!(
        stems_summary["stems"]["mech"],
        mech_path.to_string_lossy().as_ref()
    );
    assert!(dry_path.exists(), "expected *_dry.wav stem file");
    assert!(mech_path.exists(), "expected *_mech.wav stem file");

    let main_decoded = physfx_io::read_audio_file(&wav_stems).expect("decode main wav");
    let dry_decoded = physfx_io::read_audio_file(&dry_path).expect("decode dry stem");
    let mech_decoded = physfx_io::read_audio_file(&mech_path).expect("decode mech stem");
    assert_eq!(dry_decoded.frames(), main_decoded.frames());
    assert_eq!(mech_decoded.frames(), main_decoded.frames());
    assert_eq!(dry_decoded.sample_rate, main_decoded.sample_rate);
    assert_eq!(mech_decoded.sample_rate, main_decoded.sample_rate);

    // 5. `physfx analyze <out.wav> --json`
    let analyze_out = run_cli(&["analyze", &wav_stems_str, "--json"]);
    assert_exit_code(&analyze_out, 0, "physfx analyze --json");
    let analyze_json = parse_stdout_json(&analyze_out, "physfx analyze --json");
    let analyzed: TelemetryReport =
        serde_json::from_value(analyze_json).expect("deserialize analyze TelemetryReport");
    assert_eq!(analyzed.status, "ok");
    assert_eq!(
        analyzed.output_path.as_deref(),
        Some(wav_stems_str.as_str())
    );
    assert!(!analyzed.sanity.has_nan_or_inf);
    assert!(!analyzed.sanity.is_silent);
    assert!(analyzed.loudness.true_peak_dbtp <= -0.9);
    assert!(!analyzed.reference_diff.enabled);
}

// ============================================================================
// 6. Phase 3/4 Stubs Return Clean JSON Errors
// ============================================================================

#[test]
fn deferred_phase_commands_and_flags_return_clean_json_errors() {
    let tmp = TempDir::new("phase_stubs");
    let preset_str = repo_root()
        .join("presets/friedlander_blast.physfx.json")
        .to_string_lossy()
        .into_owned();
    let wav_str = tmp.child("out.wav").to_string_lossy().into_owned();
    let dir_str = tmp.path().to_string_lossy().into_owned();

    let cases: &[(&str, Vec<&str>)] = &[
        (
            "loop stub",
            vec!["loop", &preset_str, "-o", &wav_str, "--json"],
        ),
        (
            "optimize stub",
            vec![
                "optimize",
                &preset_str,
                "--reference",
                &wav_str,
                "-o",
                &wav_str,
                "--json",
            ],
        ),
        ("mcp stub", vec!["mcp", "--sandbox-dir", &dir_str, "--json"]),
    ];

    for (label, args) in cases {
        let out = run_cli(args);
        assert_exit_code(&out, 1, label);
        let val = parse_stdout_json(&out, label);
        assert_eq!(val["status"], "error", "{label}: status");
        assert_eq!(val["exit_code"], 1, "{label}: exit_code");
        assert_eq!(val["code"], "not_implemented", "{label}: code");
    }
}

// ============================================================================
// 7. Complete Exit-Code Matrix (0, 1, 2, 3, 4, 6)
// ============================================================================

#[test]
fn exit_code_matrix_covers_0_1_2_3_4_and_6() {
    let tmp = TempDir::new("exit_matrix");
    let valid_preset = repo_root()
        .join("presets/phase1_gunshot_core.physfx.json")
        .to_string_lossy()
        .into_owned();
    let dummy_wav = tmp.child("dummy.wav").to_string_lossy().into_owned();

    // --- Exit 0: valid command ---
    let ok = run_cli(&["validate", &valid_preset, "--json"]);
    assert_exit_code(&ok, 0, "exit 0 valid");
    let _ = parse_stdout_json(&ok, "exit 0 valid");

    // --- Exit 1: nonexistent patch file ---
    let missing_path = tmp.child("does_not_exist.physfx.json");
    let missing_str = missing_path.to_string_lossy().into_owned();
    let exit1_validate = run_cli(&["validate", &missing_str, "--json"]);
    assert_exit_code(&exit1_validate, 1, "exit 1 nonexistent validate");
    let err1 = parse_stdout_json(&exit1_validate, "exit 1 nonexistent validate");
    assert_eq!(err1["exit_code"], 1);
    assert_eq!(err1["code"], "io_error");

    let exit1_render = run_cli(&["render", &missing_str, "-o", &dummy_wav, "--json"]);
    assert_exit_code(&exit1_render, 1, "exit 1 nonexistent render");
    let _ = parse_stdout_json(&exit1_render, "exit 1 nonexistent render");

    // --- Exit 2: invalid CLI args & malformed `--set` ---
    let bad_cli = run_cli(&["render", "--bogus-flag", "--json"]);
    assert_exit_code(&bad_cli, 2, "exit 2 invalid clap flag");
    let err2_cli = parse_stdout_json(&bad_cli, "exit 2 invalid clap flag");
    assert_eq!(err2_cli["exit_code"], 2);
    assert_eq!(err2_cli["code"], "invalid_args");

    for bad_set in [
        "missing_equals",
        "=1.0",
        "key=",
        "key=not_a_number",
        "key=NaN",
        "key=inf",
        "key=-infinity",
    ] {
        let out = run_cli(&[
            "render",
            &valid_preset,
            "-o",
            &dummy_wav,
            "--set",
            bad_set,
            "--json",
        ]);
        assert_exit_code(&out, 2, &format!("exit 2 malformed --set {bad_set}"));
        let err = parse_stdout_json(&out, &format!("exit 2 malformed --set {bad_set}"));
        assert_eq!(err["exit_code"], 2);
        assert_eq!(err["code"], "invalid_args");
    }

    // --- Exit 3a: unknown field (`deny_unknown_fields` + JSON Pointer + suggestion) ---
    let mut unknown_field_patch = minimal_valid_patch_json();
    unknown_field_patch["render"]
        .as_object_mut()
        .expect("render obj")
        .insert("duraton_s".to_string(), json!(0.2));
    let unknown_field_bytes = serde_json::to_vec(&unknown_field_patch).expect("serialize");
    let out_3a = run_cli_with_stdin(&["validate", "-", "--json"], &unknown_field_bytes);
    assert_exit_code(&out_3a, 3, "exit 3 unknown field");
    let err_3a = parse_stdout_json(&out_3a, "exit 3 unknown field");
    assert_eq!(err_3a["exit_code"], 3);
    assert_eq!(err_3a["code"], "schema_validation");
    assert_eq!(err_3a["json_pointer"], "/render/duraton_s");
    assert_eq!(err_3a["suggestion"], "duration_s");

    // --- Exit 3b: out-of-bounds `--set` macro ---
    let out_3b = run_cli(&[
        "validate",
        &valid_preset,
        "--set",
        "barrel_length_m=9.5",
        "--json",
    ]);
    assert_exit_code(&out_3b, 3, "exit 3 out-of-bounds macro");
    let err_3b = parse_stdout_json(&out_3b, "exit 3 out-of-bounds macro");
    assert_eq!(err_3b["exit_code"], 3);
    assert_eq!(err_3b["json_pointer"], "/macros/barrel_length_m");

    // --- Exit 3c: unknown node type ---
    let mut unknown_node_patch = minimal_valid_patch_json();
    unknown_node_patch["nodes"]["blast"]["type"] = json!("FriedlanderBlst");
    let unknown_node_bytes = serde_json::to_vec(&unknown_node_patch).expect("serialize");
    let out_3c = run_cli_with_stdin(&["validate", "-", "--json"], &unknown_node_bytes);
    assert_exit_code(&out_3c, 3, "exit 3 unknown node type");
    let err_3c = parse_stdout_json(&out_3c, "exit 3 unknown node type");
    assert_eq!(err_3c["exit_code"], 3);
    assert_eq!(err_3c["json_pointer"], "/nodes/blast/type");
    assert_eq!(err_3c["suggestion"], "FriedlanderBlast");

    // --- Exit 3d: automating init-time `config` field ---
    let mut auto_config_patch = minimal_valid_patch_json();
    auto_config_patch["automation"] = json!([
        {
            "target": "nodes.master.config.lookahead_ms",
            "points": [
                { "time_s": 0.0, "value": 1.0, "curve": "linear" },
                { "time_s": 0.1, "value": 2.0, "curve": "linear" }
            ]
        }
    ]);
    let auto_config_bytes = serde_json::to_vec(&auto_config_patch).expect("serialize");
    let out_3d = run_cli_with_stdin(&["validate", "-", "--json"], &auto_config_bytes);
    assert_exit_code(&out_3d, 3, "exit 3 automating config field");
    let err_3d = parse_stdout_json(&out_3d, "exit 3 automating config field");
    assert_eq!(err_3d["exit_code"], 3);
    assert_eq!(err_3d["json_pointer"], "/automation/0/target");

    // --- Exit 4a: cycle in connections ---
    let mut cycle_patch = minimal_valid_patch_json();
    cycle_patch["nodes"]["f1"] = json!({
        "type": "utility.Filter",
        "config": { "filter_type": "LowPass", "slope_db_oct": 12 }
    });
    cycle_patch["nodes"]["f2"] = json!({
        "type": "utility.Filter",
        "config": { "filter_type": "LowPass", "slope_db_oct": 12 }
    });
    cycle_patch["connections"] = json!([
        { "from": "blast.out", "to": "f1.in", "gain_db": 0.0 },
        { "from": "f1.out", "to": "f2.in", "gain_db": 0.0 },
        { "from": "f2.out", "to": "f1.in", "gain_db": 0.0 },
        { "from": "f2.out", "to": "master.in", "gain_db": 0.0 }
    ]);
    let cycle_bytes = serde_json::to_vec(&cycle_patch).expect("serialize");
    let out_4a = run_cli_with_stdin(&["validate", "-", "--json"], &cycle_bytes);
    assert_exit_code(&out_4a, 4, "exit 4 cycle");
    let err_4a = parse_stdout_json(&out_4a, "exit 4 cycle");
    assert_eq!(err_4a["exit_code"], 4);
    assert_eq!(err_4a["code"], "graph_topology");

    // --- Exit 4b: port type mismatch (`ControlRate` -> `AudioMono`) ---
    let mut mismatch_patch = minimal_valid_patch_json();
    mismatch_patch["nodes"]["env"] = json!({
        "type": "utility.Envelope",
        "config": { "curve_mode": "Exponential" }
    });
    mismatch_patch["nodes"]["filt"] = json!({
        "type": "utility.Filter",
        "config": { "filter_type": "LowPass", "slope_db_oct": 12 }
    });
    mismatch_patch["connections"] = json!([
        { "from": "env.out", "to": "filt.in", "gain_db": 0.0 },
        { "from": "filt.out", "to": "master.in", "gain_db": 0.0 }
    ]);
    let mismatch_bytes = serde_json::to_vec(&mismatch_patch).expect("serialize");
    let out_4b = run_cli_with_stdin(&["validate", "-", "--json"], &mismatch_bytes);
    assert_exit_code(&out_4b, 4, "exit 4 port type mismatch");
    let err_4b = parse_stdout_json(&out_4b, "exit 4 port type mismatch");
    assert_eq!(err_4b["exit_code"], 4);
    assert_eq!(err_4b["code"], "graph_topology");

    // --- Exit 4c: multi-writer `ControlRate` ---
    let mut multi_ctrl_patch = minimal_valid_patch_json();
    multi_ctrl_patch["nodes"]["env1"] = json!({
        "type": "utility.Envelope",
        "config": { "curve_mode": "Exponential" }
    });
    multi_ctrl_patch["nodes"]["env2"] = json!({
        "type": "utility.Envelope",
        "config": { "curve_mode": "Exponential" }
    });
    multi_ctrl_patch["nodes"]["cmix"] = json!({
        "type": "utility.ControlMix",
        "config": { "op": "Sum", "input_count": 2 }
    });
    multi_ctrl_patch["connections"] = json!([
        { "from": "blast.out", "to": "master.in", "gain_db": 0.0 },
        { "from": "env1.out", "to": "cmix.in_0", "gain_db": 0.0 },
        { "from": "env2.out", "to": "cmix.in_0", "gain_db": 0.0 }
    ]);
    let multi_ctrl_bytes = serde_json::to_vec(&multi_ctrl_patch).expect("serialize");
    let out_4c = run_cli_with_stdin(&["validate", "-", "--json"], &multi_ctrl_bytes);
    assert_exit_code(&out_4c, 4, "exit 4 multi-writer ControlRate");
    let err_4c = parse_stdout_json(&out_4c, "exit 4 multi-writer ControlRate");
    assert_eq!(err_4c["exit_code"], 4);
    assert_eq!(err_4c["code"], "graph_topology");

    // --- Exit 6a: `duration_s` exceeding ResourceLimits ---
    let mut long_dur_patch = minimal_valid_patch_json();
    long_dur_patch["render"]["duration_s"] = json!(120.0);
    let long_dur_bytes = serde_json::to_vec(&long_dur_patch).expect("serialize");
    let out_6a = run_cli_with_stdin(&["validate", "-", "--json"], &long_dur_bytes);
    assert_exit_code(&out_6a, 6, "exit 6 duration_s limit");
    let err_6a = parse_stdout_json(&out_6a, "exit 6 duration_s limit");
    assert_eq!(err_6a["exit_code"], 6);
    assert_eq!(err_6a["code"], "resource_limit_exceeded");

    // --- Exit 6b: `sample_rate` exceeding ResourceLimits ---
    let mut high_sr_patch = minimal_valid_patch_json();
    high_sr_patch["render"]["sample_rate"] = json!(384_000);
    let high_sr_bytes = serde_json::to_vec(&high_sr_patch).expect("serialize");
    let out_6b = run_cli_with_stdin(&["validate", "-", "--json"], &high_sr_bytes);
    assert_exit_code(&out_6b, 6, "exit 6 sample_rate limit");
    let err_6b = parse_stdout_json(&out_6b, "exit 6 sample_rate limit");
    assert_eq!(err_6b["exit_code"], 6);
    assert_eq!(err_6b["code"], "resource_limit_exceeded");
}

#[test]
fn human_readable_modes_and_help_version_succeed() {
    let tmp = TempDir::new("human_modes");
    let preset_str = repo_root()
        .join("presets/steel_impact.physfx.json")
        .to_string_lossy()
        .into_owned();
    let wav_path = tmp.child("steel.wav");
    let wav_str = wav_path.to_string_lossy().into_owned();

    let help = run_cli(&["--help"]);
    assert_exit_code(&help, 0, "--help");
    let version = run_cli(&["--version"]);
    assert_exit_code(&version, 0, "--version");

    let list = run_cli(&["preset", "list"]);
    assert_exit_code(&list, 0, "preset list human");
    assert!(String::from_utf8_lossy(&list.stdout).contains("steel_impact"));

    let val = run_cli(&["validate", &preset_str]);
    assert_exit_code(&val, 0, "validate human");
    assert!(String::from_utf8_lossy(&val.stdout).contains("Valid patch"));

    let render = run_cli(&[
        "render",
        &preset_str,
        "-o",
        &wav_str,
        "--stems",
        "dry",
        "--analyze",
    ]);
    assert_exit_code(&render, 0, "render --analyze human");
    let render_stdout = String::from_utf8_lossy(&render.stdout);
    assert!(render_stdout.contains("Rendered"));
    assert!(render_stdout.contains("loudness:"));

    let analyze = run_cli(&["analyze", &wav_str]);
    assert_exit_code(&analyze, 0, "analyze human");
    let analyze_stdout = String::from_utf8_lossy(&analyze.stdout);
    assert!(analyze_stdout.contains("Analyzed"));
    assert!(analyze_stdout.contains("sanity:"));
}
