#![forbid(unsafe_code)]

//! End-to-end Phase 2 integration tests against the real `physfx` binary covering:
//! - Schema drift (`physfx schema --all` vs committed `schemas/patch.v2.schema.json`),
//!   18-node catalog (`schema --list`), and per-node schema queries for all 8 Phase 2 nodes
//! - All 5 new Phase 2 canonical starter presets (`validate --json`, `render --analyze --plot --json`,
//!   WAV `bext`/`cue ` chunks, strict PNG validation)
//! - Canonical Section 5.1 rifle preset (`assault_rifle_556_downrange`) multi-stem export
//!   (`dry,mech,tail`), `physical_arrival_delay_s` (~0.0728 s), and bit-identical WAV SHA-256
//! - Parallel `physfx batch` variation generation, `manifest.json` round-trip, determinism across
//!   independent runs, and batch exit codes (Exit 6, Exit 3, Exit 2)
//! - `physfx analyze --reference --plot`: self-comparison (<1e-6), 44.1 kHz vs 48 kHz cross-SR
//!   `rubato` SRC comparison, and distance comparison (`listener_distance_m=100` vs `10`)
//! - `physfx preset init explosion_artillery -o <tmp.json>` from an external working directory

use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use physfx_analysis::TelemetryReport;
use physfx_engine::{BatchReport, ValidationReport};
use serde_json::Value;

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

const PHASE2_NODES: &[&str] = &[
    "AcousticSpace",
    "AeolianWhoosh",
    "AtmosphericPropagation",
    "BallisticNWave",
    "CoupledFrictionModal",
    "ElectricArc",
    "FireballTurbulence",
    "SpatialPanner",
];

const PHASE2_PRESETS: &[(&str, &str)] = &[
    (
        "assault_rifle_556_downrange",
        "presets/assault_rifle_556_downrange.physfx.json",
    ),
    (
        "explosion_artillery",
        "presets/explosion_artillery.physfx.json",
    ),
    ("brake_squeal", "presets/brake_squeal.physfx.json"),
    ("sword_whoosh", "presets/sword_whoosh.physfx.json"),
    ("lightning_strike", "presets/lightning_strike.physfx.json"),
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
        let path = std::env::temp_dir().join(format!("physfx_p2_cli_e2e_{pid}_{id}_{label}"));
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

/// Computes IEEE 802.3 CRC-32 (used by PNG chunk framing) with zero external dependencies.
fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

#[derive(Debug)]
struct VerifiedPng {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    idat_bytes: usize,
}

/// Strictly validates PNG signature, chunk framing, IEEE CRC-32 on every chunk, `IHDR` metadata,
/// zlib header + non-empty `IDAT` payload, and `IEND` terminator.
fn verify_decodable_png(path: &Path, label: &str) -> VerifiedPng {
    const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{label}: read PNG {path:?}: {e}"));
    assert!(
        bytes.len() >= 8 && bytes[..8] == PNG_SIG,
        "{label}: invalid PNG signature"
    );

    let mut pos = 8usize;
    let mut ihdr: Option<(u32, u32, u8, u8)> = None;
    let mut idat_payload = Vec::new();
    let mut saw_iend = false;

    while pos < bytes.len() {
        assert!(
            pos + 12 <= bytes.len(),
            "{label}: truncated PNG chunk header at offset {pos}"
        );
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let chunk_type = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start + len;
        assert!(
            data_end + 4 <= bytes.len(),
            "{label}: PNG chunk `{}` extends past EOF",
            String::from_utf8_lossy(chunk_type)
        );

        let expected_crc = crc32_ieee(&bytes[pos + 4..data_end]);
        let stored_crc = u32::from_be_bytes(bytes[data_end..data_end + 4].try_into().unwrap());
        assert_eq!(
            stored_crc,
            expected_crc,
            "{label}: PNG CRC-32 mismatch on chunk `{}`",
            String::from_utf8_lossy(chunk_type)
        );

        let payload = &bytes[data_start..data_end];
        match chunk_type {
            b"IHDR" => {
                assert_eq!(len, 13, "{label}: IHDR must be 13 bytes");
                let width = u32::from_be_bytes(payload[0..4].try_into().unwrap());
                let height = u32::from_be_bytes(payload[4..8].try_into().unwrap());
                let bit_depth = payload[8];
                let color_type = payload[9];
                let compression = payload[10];
                let filter = payload[11];
                let interlace = payload[12];
                assert_eq!(compression, 0, "{label}: unsupported PNG compression");
                assert_eq!(filter, 0, "{label}: unsupported PNG filter");
                assert_eq!(interlace, 0, "{label}: unexpected interlace method");
                ihdr = Some((width, height, bit_depth, color_type));
            }
            b"IDAT" => {
                idat_payload.extend_from_slice(payload);
            }
            b"IEND" => {
                assert_eq!(len, 0, "{label}: IEND must be empty");
                saw_iend = true;
                pos = data_end + 4;
                break;
            }
            _ => {}
        }

        pos = data_end + 4;
    }

    let (width, height, bit_depth, color_type) =
        ihdr.unwrap_or_else(|| panic!("{label}: PNG missing IHDR"));
    assert!(
        idat_payload.len() >= 6,
        "{label}: PNG IDAT payload too small ({} bytes)",
        idat_payload.len()
    );
    // Verify valid RFC 1950 zlib stream header (CMF/FLG check: (CMF*256 + FLG) % 31 == 0, CM == 8).
    let cmf = idat_payload[0];
    let flg = idat_payload[1];
    assert_eq!(cmf & 0x0f, 8, "{label}: IDAT zlib CM must be deflate (8)");
    assert_eq!(
        ((u16::from(cmf) << 8) | u16::from(flg)) % 31,
        0,
        "{label}: IDAT zlib header FCHECK failed"
    );
    assert!(saw_iend, "{label}: PNG missing IEND");
    assert_eq!(pos, bytes.len(), "{label}: trailing bytes after PNG IEND");

    VerifiedPng {
        width,
        height,
        bit_depth,
        color_type,
        idat_bytes: idat_payload.len(),
    }
}

fn assert_valid_wav_chunks(wav_path: &Path, label: &str, expected_seed: Option<u64>) {
    let wav_bytes =
        std::fs::read(wav_path).unwrap_or_else(|e| panic!("{label}: read WAV {wav_path:?}: {e}"));
    let info = physfx_io::inspect_wav_chunks(&wav_bytes)
        .unwrap_or_else(|e| panic!("{label}: inspect WAV chunks: {e}"));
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
        bext.coding_history.contains("seed="),
        "{label}: bext missing seed"
    );
    if let Some(seed) = expected_seed {
        assert!(
            bext.coding_history.contains(&format!("seed={seed}")),
            "{label}: bext missing expected seed={seed}, got: {}",
            bext.coding_history
        );
    }
    assert!(
        !info.cue_points.is_empty(),
        "{label}: WAV missing cue chunk"
    );
    assert!(
        info.labels.iter().any(|l| l.label == "peak"),
        "{label}: WAV cue labels missing `peak`"
    );
}

// ============================================================================
// 1. Phase 2 Schema Drift & 18-Node Discovery
// ============================================================================

#[test]
fn phase2_schema_drift_18_node_catalog_and_per_node_queries() {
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
    assert_eq!(
        bundle_nodes.len(),
        ALL_BUILTIN_NODES.len(),
        "expected 23 built-in nodes in bundle"
    );
    for &node in ALL_BUILTIN_NODES {
        assert!(
            bundle_nodes.contains_key(node),
            "committed schema bundle missing `{node}`"
        );
    }

    // 2. `physfx schema --list` contains all 22 nodes in deterministic order.
    let list_out = run_cli(&["schema", "--list", "--json"]);
    assert_exit_code(&list_out, 0, "schema --list");
    let list_val = parse_stdout_json(&list_out, "schema --list");
    let entries = list_val.as_array().expect("schema --list array");
    assert_eq!(
        entries.len(),
        ALL_BUILTIN_NODES.len(),
        "expected 23 nodes from schema --list"
    );
    let listed: Vec<&str> = entries
        .iter()
        .map(|e| e["type"].as_str().expect("entry type"))
        .collect();
    for &node in ALL_BUILTIN_NODES {
        assert!(listed.contains(&node), "schema --list missing `{node}`");
    }

    // 3. `physfx schema --node <Name>` succeeds for every Phase 2 node.
    for &node in PHASE2_NODES {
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

    // 4. Typo suggestion works for Phase 2 node names.
    let typo_out = run_cli(&["schema", "--node", "AtmosphericPropagaton", "--json"]);
    assert_exit_code(&typo_out, 3, "schema --node Phase 2 typo");
    let typo_val = parse_stdout_json(&typo_out, "schema --node Phase 2 typo");
    assert_eq!(typo_val["exit_code"], 3);
    assert_eq!(typo_val["suggestion"], "AtmosphericPropagation");
}

// ============================================================================
// 2. All 5 New Phase 2 Presets: validate, render --analyze --plot, WAV + PNG
// ============================================================================

#[test]
fn all_five_phase2_presets_validate_render_plot_and_emit_valid_telemetry() {
    let tmp = TempDir::new("phase2_presets");
    let root = repo_root();

    for &(name, rel_path) in PHASE2_PRESETS {
        let preset_path = root.join(rel_path);
        let preset_str = preset_path.to_string_lossy().into_owned();

        // 1. `physfx validate --json` -> Exit 0
        let val_out = run_cli(&["validate", &preset_str, "--json"]);
        assert_exit_code(&val_out, 0, &format!("validate {name}"));
        let val_report: ValidationReport =
            serde_json::from_value(parse_stdout_json(&val_out, &format!("validate {name}")))
                .expect("deserialize ValidationReport");
        assert_eq!(val_report.status, "ok");
        assert_eq!(val_report.patch_name, name);
        assert_eq!(val_report.schema_version, "2.0");
        assert!(val_report.outputs.contains(&"main".to_string()));

        // 2. `physfx render --analyze --plot <png> --json` -> Exit 0
        let wav_path = tmp.child(&format!("{name}.wav"));
        let png_path = tmp.child(&format!("{name}.png"));
        let wav_str = wav_path.to_string_lossy().into_owned();
        let png_str = png_path.to_string_lossy().into_owned();

        let render_out = run_cli(&[
            "render",
            &preset_str,
            "-o",
            &wav_str,
            "--analyze",
            "--plot",
            &png_str,
            "--json",
        ]);
        assert_exit_code(&render_out, 0, &format!("render --analyze --plot {name}"));
        let telemetry: TelemetryReport = serde_json::from_value(parse_stdout_json(
            &render_out,
            &format!("render --analyze --plot {name}"),
        ))
        .expect("deserialize TelemetryReport");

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
        assert!(telemetry.duration_s > 0.0, "{name}: zero duration");
        assert!(!telemetry.reference_diff.enabled);

        // Verify valid decodable spectrogram PNG (1024x512 RGB8).
        let png = verify_decodable_png(&png_path, &format!("{name} plot"));
        assert_eq!(png.width, 1024);
        assert_eq!(png.height, 512);
        assert_eq!(png.bit_depth, 8);
        assert_eq!(png.color_type, 2);
        assert!(png.idat_bytes > 500, "{name}: unexpectedly small IDAT");

        // Verify valid RIFF/WAV `bext` + `cue ` chunks.
        assert_valid_wav_chunks(&wav_path, name, None);

        // Preset-specific acoustic invariants.
        match name {
            "explosion_artillery" => {
                assert!(
                    telemetry.temporal.pressure_derivative_skewness > 0.4,
                    "explosion_artillery must exhibit positive Ffowcs Williams skewness, got {}",
                    telemetry.temporal.pressure_derivative_skewness
                );
                assert!(
                    telemetry.sanity.physical_arrival_delay_s.is_some(),
                    "explosion_artillery must report physical_arrival_delay_s"
                );
            }
            "brake_squeal" => {
                assert!(
                    telemetry.pdc_total_latency_samples > 119,
                    "brake_squeal 4x CoupledFrictionModal + 4x GameFeelMaster must have PDC > 119"
                );
                assert!(
                    telemetry.spectral.harmonicity > 0.3,
                    "brake_squeal should exhibit tonal squeal harmonicity, got {}",
                    telemetry.spectral.harmonicity
                );
            }
            "sword_whoosh" => {
                let decoded = physfx_io::read_audio_file(&wav_path).expect("decode sword_whoosh");
                assert_eq!(decoded.channels.as_usize(), 2);
                let l = &decoded.planes[0];
                let r = &decoded.planes[1];
                assert_ne!(
                    l, r,
                    "sword_whoosh SpatialPanner sweep must produce decorrelated stereo L != R"
                );
            }
            "lightning_strike" => {
                assert!(
                    telemetry.pdc_total_latency_samples > 119,
                    "lightning_strike 4x ElectricArc + 4x GameFeelMaster must have PDC > 119"
                );
                assert!(
                    telemetry.sanity.physical_arrival_delay_s.is_some(),
                    "lightning_strike must report physical_arrival_delay_s"
                );
            }
            _ => {}
        }
    }
}

// ============================================================================
// 3. Canonical Section 5.1 Rifle Preset: Stems, Arrival Delay & Bit-Identity
// ============================================================================

#[test]
fn canonical_rifle_preset_stems_arrival_delay_plot_and_bit_identical_determinism() {
    let tmp = TempDir::new("canonical_rifle");
    let rifle_str = repo_root()
        .join("presets/assault_rifle_556_downrange.physfx.json")
        .to_string_lossy()
        .into_owned();

    let run_a_wav = tmp.child("rifle_a.wav");
    let run_a_png = tmp.child("rifle_a.png");
    let run_b_wav = tmp.child("rifle_b.wav");
    let run_b_png = tmp.child("rifle_b.png");

    let run_a_wav_str = run_a_wav.to_string_lossy().into_owned();
    let run_a_png_str = run_a_png.to_string_lossy().into_owned();
    let run_b_wav_str = run_b_wav.to_string_lossy().into_owned();
    let run_b_png_str = run_b_png.to_string_lossy().into_owned();

    let out_a = run_cli(&[
        "render",
        &rifle_str,
        "-o",
        &run_a_wav_str,
        "--stems",
        "dry,mech,tail",
        "--analyze",
        "--plot",
        &run_a_png_str,
        "--json",
    ]);
    assert_exit_code(&out_a, 0, "canonical rifle run A");
    let tel_a: TelemetryReport =
        serde_json::from_value(parse_stdout_json(&out_a, "canonical rifle run A"))
            .expect("TelemetryReport A");

    let out_b = run_cli(&[
        "render",
        &rifle_str,
        "-o",
        &run_b_wav_str,
        "--stems",
        "dry,mech,tail",
        "--analyze",
        "--plot",
        &run_b_png_str,
        "--json",
    ]);
    assert_exit_code(&out_b, 0, "canonical rifle run B");
    let _tel_b: TelemetryReport =
        serde_json::from_value(parse_stdout_json(&out_b, "canonical rifle run B"))
            .expect("TelemetryReport B");

    // Verify sanity.physical_arrival_delay_s (~0.0728 s for 25 m at 20 C).
    let arrival_s = tel_a
        .sanity
        .physical_arrival_delay_s
        .expect("canonical rifle must report physical_arrival_delay_s");
    assert!(
        (arrival_s - 0.07284).abs() < 5.0e-4,
        "expected physical_arrival_delay_s ~0.0728 s, got {arrival_s}"
    );
    assert!(!tel_a.sanity.has_nan_or_inf);
    assert!(!tel_a.sanity.is_silent);
    assert_eq!(tel_a.sanity.clipped_samples, 0);
    assert!(tel_a.loudness.true_peak_dbtp <= -0.9);

    // Verify all 4 WAV files (`main`, `dry`, `mech`, `tail`) exist, match frame counts,
    // carry `bext`/`cue ` metadata, and are bit-identical across runs A and B.
    let main_decoded = physfx_io::read_audio_file(&run_a_wav).expect("decode rifle main");
    assert_eq!(main_decoded.channels.as_usize(), 2);
    assert_ne!(
        main_decoded.planes[0], main_decoded.planes[1],
        "canonical rifle main output must have genuine stereo spread from OutdoorTerrain tail"
    );
    for suffix in ["", "_dry", "_mech", "_tail"] {
        let path_a = tmp.child(&format!("rifle_a{suffix}.wav"));
        let path_b = tmp.child(&format!("rifle_b{suffix}.wav"));
        assert!(path_a.exists(), "missing stem output {path_a:?}");
        assert!(path_b.exists(), "missing stem output {path_b:?}");

        let dec_a = physfx_io::read_audio_file(&path_a).expect("decode stem A");
        assert_eq!(dec_a.frames(), main_decoded.frames());
        assert_eq!(dec_a.sample_rate, main_decoded.sample_rate);
        if suffix == "_tail" {
            assert_eq!(dec_a.channels.as_usize(), 2);
            assert_ne!(
                dec_a.planes[0], dec_a.planes[1],
                "canonical rifle tail stem must have genuine stereo decorrelation"
            );
        }
        assert_valid_wav_chunks(&path_a, &format!("rifle{suffix}"), Some(42019));

        let bytes_a = std::fs::read(&path_a).expect("read A");
        let bytes_b = std::fs::read(&path_b).expect("read B");
        assert_eq!(
            physfx_io::sha256_hex(&bytes_a),
            physfx_io::sha256_hex(&bytes_b),
            "rifle{suffix} WAV SHA-256 diverged between repeated runs"
        );
        assert_eq!(
            bytes_a, bytes_b,
            "rifle{suffix} WAV bytes diverged between repeated runs"
        );
    }

    // Verify spectrogram PNG is decodable and bit-identical across repeated runs.
    let png_a = verify_decodable_png(&run_a_png, "canonical rifle plot A");
    assert_eq!(png_a.width, 1024);
    assert_eq!(png_a.height, 512);
    assert_eq!(
        std::fs::read(&run_a_png).expect("read png A"),
        std::fs::read(&run_b_png).expect("read png B"),
        "spectrogram PNG must be bit-identical across repeated runs"
    );

    // Also verify render --plot --json (without --analyze) includes plot_path.
    let plain_wav = tmp.child("rifle_plain.wav");
    let plain_png = tmp.child("rifle_plain.png");
    let plain_wav_str = plain_wav.to_string_lossy().into_owned();
    let plain_png_str = plain_png.to_string_lossy().into_owned();
    let plain_out = run_cli(&[
        "render",
        &rifle_str,
        "-o",
        &plain_wav_str,
        "--plot",
        &plain_png_str,
        "--json",
    ]);
    assert_exit_code(&plain_out, 0, "render --plot --json without --analyze");
    let plain_val = parse_stdout_json(&plain_out, "render --plot --json without --analyze");
    assert_eq!(plain_val["status"], "ok");
    assert_eq!(plain_val["plot_path"], plain_png_str);
    let _ = verify_decodable_png(&plain_png, "render --plot without --analyze");
}

// ============================================================================
// 4. `physfx batch` E2E: Parallel Variations, Manifest, Determinism & Errors
// ============================================================================

#[test]
fn batch_e2e_variations_stems_manifest_determinism_and_error_codes() {
    let tmp = TempDir::new("batch_e2e");
    let rifle_path = repo_root().join("presets/assault_rifle_556_downrange.physfx.json");
    let rifle_str = rifle_path.to_string_lossy().into_owned();
    let expected_patch_sha =
        physfx_io::sha256_hex(&std::fs::read(&rifle_path).expect("read rifle preset"));

    let dir_a = tmp.child("run_a");
    let dir_b = tmp.child("run_b");
    let dir_a_str = dir_a.to_string_lossy().into_owned();
    let dir_b_str = dir_b.to_string_lossy().into_owned();

    // Run two independent parallel batches with identical seed, stems, and --manifest.
    let out_a = run_cli(&[
        "batch",
        &rifle_str,
        "-n",
        "4",
        "--out-dir",
        &dir_a_str,
        "--seed",
        "100",
        "--stems",
        "dry,tail",
        "--manifest",
        "--json",
    ]);
    assert_exit_code(&out_a, 0, "physfx batch run A");
    let report_a: BatchReport =
        serde_json::from_value(parse_stdout_json(&out_a, "physfx batch run A"))
            .expect("deserialize BatchReport A");

    let out_b = run_cli(&[
        "batch",
        &rifle_str,
        "-n",
        "4",
        "--out-dir",
        &dir_b_str,
        "--seed",
        "100",
        "--stems",
        "dry,tail",
        "--manifest",
        "--json",
    ]);
    assert_exit_code(&out_b, 0, "physfx batch run B");
    let report_b: BatchReport =
        serde_json::from_value(parse_stdout_json(&out_b, "physfx batch run B"))
            .expect("deserialize BatchReport B");

    assert_eq!(report_a.status, "ok");
    assert_eq!(report_a.count, 4);
    assert_eq!(report_a.seed, 100);
    assert_eq!(report_a.patch_sha256, expected_patch_sha);
    assert_eq!(report_a.variations.len(), 4);
    assert_eq!(report_a.entries.len(), 12); // 4 variations x (main + dry + tail)
    assert_eq!(report_b.count, 4);
    assert_eq!(report_b.seed, 100);

    // Verify manifest.json exists, parses via `physfx_io::read_manifest`, and is bit-identical.
    let manifest_a = dir_a.join("manifest.json");
    let manifest_b = dir_b.join("manifest.json");
    assert_eq!(
        report_a.manifest_path.as_deref(),
        Some(manifest_a.to_string_lossy().as_ref())
    );
    assert_eq!(
        std::fs::read(&manifest_a).expect("read manifest A"),
        std::fs::read(&manifest_b).expect("read manifest B"),
        "manifest.json must be bit-identical across two independent parallel batch runs"
    );

    let entries = physfx_io::read_manifest(&manifest_a).expect("read_manifest round-trip");
    assert_eq!(entries.len(), 12);

    let mut distinct_main_hashes = BTreeSet::new();
    let mut distinct_pos_phase = BTreeSet::new();

    for idx in 0..4u32 {
        let display = idx + 1;
        for (stem_name, suffix) in [("main", ""), ("dry", "_dry"), ("tail", "_tail")] {
            let fname = format!("assault_rifle_556_downrange_v{display:03}{suffix}.wav");
            let file_a = dir_a.join(&fname);
            let file_b = dir_b.join(&fname);
            assert!(file_a.exists(), "missing batch output {fname}");
            assert!(file_b.exists(), "missing batch output {fname} in run B");

            let bytes_a = std::fs::read(&file_a).expect("read batch wav A");
            let bytes_b = std::fs::read(&file_b).expect("read batch wav B");
            assert_eq!(
                bytes_a, bytes_b,
                "batch file {fname} must be bit-identical across independent runs"
            );

            assert_valid_wav_chunks(&file_a, &fname, Some(100));

            if stem_name == "main" {
                distinct_main_hashes.insert(physfx_io::sha256_hex(&bytes_a));
            }
        }

        // Verify variation jitter values recorded in manifest.json.
        let main_entry = &entries[(idx * 3) as usize];
        assert_eq!(main_entry.stem, "main");
        assert_eq!(main_entry.variation_index, idx);
        assert_eq!(main_entry.seed, 100);
        assert_eq!(main_entry.patch_sha256, expected_patch_sha);
        assert!(
            main_entry
                .physical_arrival_delay_s
                .is_some_and(|d| (d - 0.07284).abs() < 5.0e-4),
            "manifest entry must carry physical_arrival_delay_s"
        );
        let pos_phase = *main_entry
            .resolved_macros
            .get("nodes.muzzle_blast.params.positive_phase_ms")
            .expect("positive_phase_ms jitter recorded in manifest");
        distinct_pos_phase.insert(pos_phase.to_bits());
    }

    assert_eq!(
        distinct_main_hashes.len(),
        4,
        "all 4 jittered variations must produce distinct WAV bytes"
    );
    assert_eq!(
        distinct_pos_phase.len(),
        4,
        "positive_phase_ms jitter must vary across all 4 variations"
    );

    // Human-readable `physfx batch` + `--set` macro override.
    let dir_human = tmp.child("run_human");
    let dir_human_str = dir_human.to_string_lossy().into_owned();
    let human_out = run_cli(&[
        "batch",
        &rifle_str,
        "-n",
        "2",
        "--out-dir",
        &dir_human_str,
        "--set",
        "listener_distance_m=50",
        "--manifest",
    ]);
    assert_exit_code(&human_out, 0, "physfx batch human mode");
    let human_stdout = String::from_utf8_lossy(&human_out.stdout);
    assert!(human_stdout.contains("Rendered 2 variations"));
    assert!(human_stdout.contains("manifest:"));
    let human_entries =
        physfx_io::read_manifest(&dir_human.join("manifest.json")).expect("read human manifest");
    assert_eq!(human_entries.len(), 2);
    assert_eq!(
        human_entries[0].resolved_macros["listener_distance_m"],
        50.0
    );

    // Error: `-n 200` (> max_batch_count 128) -> Exit Code 6 (ResourceLimitExceeded).
    let dir_limit = tmp.child("should_not_exist_limit");
    let dir_limit_str = dir_limit.to_string_lossy().into_owned();
    let limit_out = run_cli(&[
        "batch",
        &rifle_str,
        "-n",
        "200",
        "--out-dir",
        &dir_limit_str,
        "--json",
    ]);
    assert_exit_code(&limit_out, 6, "physfx batch -n 200");
    let limit_val = parse_stdout_json(&limit_out, "physfx batch -n 200");
    assert_eq!(limit_val["status"], "error");
    assert_eq!(limit_val["exit_code"], 6);
    assert_eq!(limit_val["code"], "resource_limit_exceeded");
    assert!(
        !dir_limit.exists(),
        "failed batch limit check must not create out_dir"
    );

    // Error: unknown stem -> Exit Code 3 (SchemaValidation) with JSON Pointer + suggestion.
    let dir_bad_stem = tmp.child("should_not_exist_stem");
    let dir_bad_stem_str = dir_bad_stem.to_string_lossy().into_owned();
    let stem_out = run_cli(&[
        "batch",
        &rifle_str,
        "-n",
        "2",
        "--out-dir",
        &dir_bad_stem_str,
        "--stems",
        "dri",
        "--json",
    ]);
    assert_exit_code(&stem_out, 3, "physfx batch unknown stem");
    let stem_val = parse_stdout_json(&stem_out, "physfx batch unknown stem");
    assert_eq!(stem_val["status"], "error");
    assert_eq!(stem_val["exit_code"], 3);
    assert_eq!(stem_val["code"], "schema_validation");
    assert_eq!(stem_val["json_pointer"], "/outputs/dri");
    assert_eq!(stem_val["suggestion"], "dry");

    // Also test `physfx batch -` reading patch from stdin.
    let rifle_bytes = std::fs::read(&rifle_path).expect("read rifle bytes");
    let dir_stdin = tmp.child("run_stdin");
    let dir_stdin_str = dir_stdin.to_string_lossy().into_owned();
    let stdin_batch_out = run_cli_with_stdin(
        &[
            "batch",
            "-",
            "-n",
            "2",
            "--out-dir",
            &dir_stdin_str,
            "--seed",
            "100",
            "--json",
        ],
        &rifle_bytes,
    );
    assert_exit_code(&stdin_batch_out, 0, "physfx batch - stdin");
    let stdin_report: BatchReport =
        serde_json::from_value(parse_stdout_json(&stdin_batch_out, "physfx batch - stdin"))
            .expect("stdin BatchReport");
    assert_eq!(stdin_report.count, 2);
    assert_eq!(stdin_report.patch_sha256, expected_patch_sha);
    assert_eq!(
        std::fs::read(dir_stdin.join("assault_rifle_556_downrange_v001.wav"))
            .expect("read stdin v001"),
        std::fs::read(dir_a.join("assault_rifle_556_downrange_v001.wav")).expect("read file v001"),
        "stdin batch variation 0 must be bit-identical to file batch variation 0"
    );

    // Error: `-n 0` -> Exit Code 3 (SchemaValidation).
    let zero_out = run_cli(&[
        "batch",
        &rifle_str,
        "-n",
        "0",
        "--out-dir",
        &dir_limit_str,
        "--json",
    ]);
    assert_exit_code(&zero_out, 3, "physfx batch -n 0");
    let zero_val = parse_stdout_json(&zero_out, "physfx batch -n 0");
    assert_eq!(zero_val["exit_code"], 3);
    assert_eq!(zero_val["code"], "schema_validation");

    // Error: nonexistent patch -> Exit Code 1 (IoOrRuntime).
    let missing_patch = tmp
        .child("missing.physfx.json")
        .to_string_lossy()
        .into_owned();
    let missing_out = run_cli(&[
        "batch",
        &missing_patch,
        "-n",
        "2",
        "--out-dir",
        &dir_limit_str,
        "--json",
    ]);
    assert_exit_code(&missing_out, 1, "physfx batch missing patch");
    let missing_val = parse_stdout_json(&missing_out, "physfx batch missing patch");
    assert_eq!(missing_val["exit_code"], 1);
    assert_eq!(missing_val["code"], "io_error");

    // Error: malformed `--set` -> Exit Code 2 (InvalidArgs).
    let bad_set_out = run_cli(&[
        "batch",
        &rifle_str,
        "-n",
        "2",
        "--out-dir",
        &dir_bad_stem_str,
        "--set",
        "listener_distance_m=NaN",
        "--json",
    ]);
    assert_exit_code(&bad_set_out, 2, "physfx batch malformed --set");
    let bad_set_val = parse_stdout_json(&bad_set_out, "physfx batch malformed --set");
    assert_eq!(bad_set_val["exit_code"], 2);
    assert_eq!(bad_set_val["code"], "invalid_args");
}

// ============================================================================
// 5. `physfx analyze --reference --plot`: Self, Cross-SR (44.1k vs 48k), Distance
// ============================================================================

#[test]
fn analyze_reference_self_cross_sr_and_distance_comparison_with_plots() {
    let tmp = TempDir::new("analyze_ref");

    // Render target at 10 m and 100 m (48 kHz) using `explosion_artillery`, where both the
    // blast shockwave and fireball turbulence propagate through `AtmosphericPropagation` at
    // `listener_distance_m` (avoiding a confounding unattenuated 4 m local bullet crack).
    let artillery_path = repo_root().join("presets/explosion_artillery.physfx.json");
    let artillery_str = artillery_path.to_string_lossy().into_owned();
    let wav_10m = tmp.child("artillery_10m.wav");
    let wav_100m = tmp.child("artillery_100m.wav");
    let wav_10m_str = wav_10m.to_string_lossy().into_owned();
    let wav_100m_str = wav_100m.to_string_lossy().into_owned();

    let render_10m = run_cli(&[
        "render",
        &artillery_str,
        "-o",
        &wav_10m_str,
        "--set",
        "listener_distance_m=10",
        "--analyze",
        "--json",
    ]);
    assert_exit_code(&render_10m, 0, "render artillery 10m");
    let tel_10m: TelemetryReport =
        serde_json::from_value(parse_stdout_json(&render_10m, "render artillery 10m"))
            .expect("tel 10m");

    let render_100m = run_cli(&[
        "render",
        &artillery_str,
        "-o",
        &wav_100m_str,
        "--set",
        "listener_distance_m=100",
        "--analyze",
        "--json",
    ]);
    assert_exit_code(&render_100m, 0, "render artillery 100m");
    let tel_100m: TelemetryReport =
        serde_json::from_value(parse_stdout_json(&render_100m, "render artillery 100m"))
            .expect("tel 100m");

    // 1. Self-comparison: MR-STFT, Log-Mel, Envelope L1 all < 1e-6 + decodable 3-panel diff PNG.
    let self_diff_png = tmp.child("self_diff.png");
    let self_diff_png_str = self_diff_png.to_string_lossy().into_owned();
    let self_out = run_cli(&[
        "analyze",
        &wav_10m_str,
        "--reference",
        &wav_10m_str,
        "--plot",
        &self_diff_png_str,
        "--json",
    ]);
    assert_exit_code(&self_out, 0, "analyze self-comparison");
    let self_tel: TelemetryReport =
        serde_json::from_value(parse_stdout_json(&self_out, "analyze self-comparison"))
            .expect("self TelemetryReport");
    assert!(self_tel.reference_diff.enabled);
    let self_mr = self_tel.reference_diff.mr_stft_loss.expect("mr_stft_loss");
    let self_mel = self_tel
        .reference_diff
        .log_mel_distance
        .expect("log_mel_distance");
    let self_env = self_tel
        .reference_diff
        .envelope_l1_db
        .expect("envelope_l1_db");
    assert!(
        self_mr < 1.0e-6,
        "self-comparison mr_stft_loss must be < 1e-6, got {self_mr}"
    );
    assert!(
        self_mel < 1.0e-6,
        "self-comparison log_mel_distance must be < 1e-6, got {self_mel}"
    );
    assert!(
        self_env < 1.0e-6,
        "self-comparison envelope_l1_db must be < 1e-6, got {self_env}"
    );
    let self_png = verify_decodable_png(&self_diff_png, "self diff PNG");
    assert_eq!(self_png.width, 1024);
    assert_eq!(self_png.height, 512);

    // 2. Single-file `physfx analyze --plot` (without --reference).
    let single_png = tmp.child("single_analyze.png");
    let single_png_str = single_png.to_string_lossy().into_owned();
    let single_out = run_cli(&["analyze", &wav_10m_str, "--plot", &single_png_str, "--json"]);
    assert_exit_code(&single_out, 0, "analyze single --plot");
    let single_tel: TelemetryReport =
        serde_json::from_value(parse_stdout_json(&single_out, "analyze single --plot"))
            .expect("single TelemetryReport");
    assert!(!single_tel.reference_diff.enabled);
    let _ = verify_decodable_png(&single_png, "analyze single PNG");

    // 3. Cross-sample-rate comparison: 44.1 kHz reference vs 48 kHz target via automatic rubato SRC.
    let mut patch_44k1: Value =
        serde_json::from_slice(&std::fs::read(&artillery_path).expect("read artillery json"))
            .expect("parse artillery json");
    patch_44k1["render"]["sample_rate"] = serde_json::json!(44100);
    let patch_44k1_bytes = serde_json::to_vec(&patch_44k1).expect("serialize 44.1k patch");

    let wav_44k1 = tmp.child("rifle_10m_44k1.wav");
    let wav_44k1_str = wav_44k1.to_string_lossy().into_owned();
    let render_44k1 = run_cli_with_stdin(
        &[
            "render",
            "-",
            "-o",
            &wav_44k1_str,
            "--set",
            "listener_distance_m=10",
            "--json",
        ],
        &patch_44k1_bytes,
    );
    assert_exit_code(&render_44k1, 0, "render 44.1 kHz reference");
    assert_eq!(
        physfx_io::read_audio_file(&wav_44k1)
            .expect("decode 44.1k")
            .sample_rate
            .as_u32(),
        44100
    );
    assert_eq!(
        physfx_io::read_audio_file(&wav_10m)
            .expect("decode 48k")
            .sample_rate
            .as_u32(),
        48000
    );

    let cross_sr_png = tmp.child("cross_sr_diff.png");
    let cross_sr_png_str = cross_sr_png.to_string_lossy().into_owned();
    let cross_sr_out = run_cli(&[
        "analyze",
        &wav_10m_str,
        "--reference",
        &wav_44k1_str,
        "--plot",
        &cross_sr_png_str,
        "--json",
    ]);
    assert_exit_code(&cross_sr_out, 0, "analyze 48k vs 44.1k reference");
    let cross_sr_tel: TelemetryReport = serde_json::from_value(parse_stdout_json(
        &cross_sr_out,
        "analyze 48k vs 44.1k reference",
    ))
    .expect("cross-SR TelemetryReport");
    assert!(cross_sr_tel.reference_diff.enabled);
    assert!(
        cross_sr_tel
            .reference_diff
            .mr_stft_loss
            .is_some_and(f64::is_finite)
    );
    assert!(
        cross_sr_tel
            .reference_diff
            .log_mel_distance
            .is_some_and(f64::is_finite)
    );
    assert!(cross_sr_tel.reference_diff.signed_deltas.is_some());
    let cross_png = verify_decodable_png(&cross_sr_png, "cross-SR diff PNG");
    assert_eq!(cross_png.width, 1024);
    assert_eq!(cross_png.height, 512);

    // 4. Distance comparison (`listener_distance_m=100` vs `listener_distance_m=10`):
    //    strictly negative `high`/`air` signed band deltas and longer `physical_arrival_delay_s`.
    let delay_10m = tel_10m
        .sanity
        .physical_arrival_delay_s
        .expect("10m physical_arrival_delay_s");
    let delay_100m = tel_100m
        .sanity
        .physical_arrival_delay_s
        .expect("100m physical_arrival_delay_s");
    assert!(
        delay_100m > delay_10m * 9.0,
        "expected 100m arrival delay ({delay_100m} s) to be ~10x longer than 10m ({delay_10m} s)"
    );

    let dist_diff_png = tmp.child("dist_diff.png");
    let dist_diff_png_str = dist_diff_png.to_string_lossy().into_owned();
    let dist_out = run_cli(&[
        "analyze",
        &wav_100m_str,
        "--reference",
        &wav_10m_str,
        "--plot",
        &dist_diff_png_str,
        "--json",
    ]);
    assert_exit_code(&dist_out, 0, "analyze 100m vs 10m");
    let dist_tel: TelemetryReport =
        serde_json::from_value(parse_stdout_json(&dist_out, "analyze 100m vs 10m"))
            .expect("distance TelemetryReport");
    assert!(dist_tel.reference_diff.enabled);
    let deltas = dist_tel
        .reference_diff
        .signed_deltas
        .as_ref()
        .expect("signed_deltas present");
    assert!(
        deltas.onset_band_delta_db.high < 0.0,
        "100m vs 10m onset high band delta must be strictly negative, got {}",
        deltas.onset_band_delta_db.high
    );
    assert!(
        deltas.onset_band_delta_db.air < 0.0,
        "100m vs 10m onset air band delta must be strictly negative, got {}",
        deltas.onset_band_delta_db.air
    );
    let dist_png = verify_decodable_png(&dist_diff_png, "distance diff PNG");
    assert_eq!(dist_png.width, 1024);
    assert_eq!(dist_png.height, 512);

    // Human-readable `physfx analyze --reference --plot` output.
    let human_analyze = run_cli(&[
        "analyze",
        &wav_100m_str,
        "--reference",
        &wav_10m_str,
        "--plot",
        &dist_diff_png_str,
    ]);
    assert_exit_code(&human_analyze, 0, "analyze --reference --plot human");
    let human_text = String::from_utf8_lossy(&human_analyze.stdout);
    assert!(human_text.contains("Analyzed"));
    assert!(human_text.contains("ref_diff:"));
    assert!(human_text.contains("plot:"));

    // Missing `--reference` file exits 1 with structured JSON error.
    let missing_ref = tmp.child("no_such_ref.wav").to_string_lossy().into_owned();
    let bad_ref_out = run_cli(&[
        "analyze",
        &wav_10m_str,
        "--reference",
        &missing_ref,
        "--json",
    ]);
    assert_exit_code(&bad_ref_out, 1, "analyze missing --reference");
    let bad_ref_val = parse_stdout_json(&bad_ref_out, "analyze missing --reference");
    assert_eq!(bad_ref_val["exit_code"], 1);
    assert_eq!(bad_ref_val["code"], "io_error");
}

// ============================================================================
// 6. `physfx preset init explosion_artillery -o <tmp.json>` from External CWD
// ============================================================================

#[test]
fn preset_init_explosion_artillery_from_external_cwd_validates_and_renders() {
    let tmp = TempDir::new("ext_cwd_artillery");
    let out_json = tmp.child("blast.json");
    let out_wav = tmp.child("blast.wav");
    let out_json_str = out_json.to_string_lossy().into_owned();
    let out_wav_str = out_wav.to_string_lossy().into_owned();

    // Run Section 6 canonical workflow from an external temporary directory.
    let init_out = run_cli_in_dir(
        tmp.path(),
        &["preset", "init", "explosion_artillery", "-o", &out_json_str],
    );
    assert_exit_code(&init_out, 0, "preset init explosion_artillery -o");
    assert!(out_json.exists(), "expected scaffolded blast.json");

    let committed = std::fs::read(repo_root().join("presets/explosion_artillery.physfx.json"))
        .expect("read committed explosion_artillery");
    assert_eq!(
        std::fs::read(&out_json).expect("read scaffolded blast.json"),
        committed,
        "scaffolded preset must match committed file byte-for-byte"
    );

    let val_out = run_cli_in_dir(tmp.path(), &["validate", &out_json_str, "--json"]);
    assert_exit_code(&val_out, 0, "validate scaffolded explosion_artillery");
    let val: ValidationReport =
        serde_json::from_value(parse_stdout_json(&val_out, "validate scaffolded artillery"))
            .expect("ValidationReport");
    assert_eq!(val.status, "ok");
    assert_eq!(val.patch_name, "explosion_artillery");

    let render_out = run_cli_in_dir(
        tmp.path(),
        &[
            "render",
            &out_json_str,
            "-o",
            &out_wav_str,
            "--analyze",
            "--json",
        ],
    );
    assert_exit_code(&render_out, 0, "render scaffolded explosion_artillery");
    let tel: TelemetryReport = serde_json::from_value(parse_stdout_json(
        &render_out,
        "render scaffolded artillery",
    ))
    .expect("TelemetryReport");
    assert_eq!(tel.status, "ok");
    assert!(!tel.sanity.has_nan_or_inf);
    assert!(!tel.sanity.is_silent);
    assert_eq!(tel.sanity.clipped_samples, 0);
    assert!(tel.loudness.true_peak_dbtp <= -0.9);
    assert!(tel.sanity.physical_arrival_delay_s.is_some());
    assert_valid_wav_chunks(&out_wav, "scaffolded explosion_artillery", Some(15501));
}

// ============================================================================
// 7. Preset Quality Regression Tests (Damped Bolt Mechanics & Struck Steel T60)
// ============================================================================

fn window_rms(samples: &[f32], sample_rate: u32, start_s: f64, end_s: f64) -> f64 {
    let sr = f64::from(sample_rate);
    let i0 = (start_s * sr).round().clamp(0.0, samples.len() as f64) as usize;
    let i1 = (end_s * sr).round().clamp(0.0, samples.len() as f64) as usize;
    assert!(
        i1 > i0,
        "empty RMS window [{start_s}..{end_s} s] for {} samples @ {sample_rate} Hz",
        samples.len()
    );
    let mean_sq = samples[i0..i1]
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum::<f64>()
        / ((i1 - i0) as f64);
    mean_sq.sqrt()
}

fn render_graph_mono_stem(
    preset_rel_path: &str,
    stem_name: &str,
    duration_s: f64,
) -> (Vec<f32>, physfx_core::signal::SampleRate) {
    let raw = std::fs::read_to_string(repo_root().join(preset_rel_path))
        .unwrap_or_else(|e| panic!("read {preset_rel_path}: {e}"));
    let patch = physfx_graph::parse_patch_json(&raw)
        .unwrap_or_else(|e| panic!("parse {preset_rel_path}: {e}"));
    let registry = physfx_graph::default_registry();
    let mut graph =
        physfx_graph::compile_graph(&patch, &registry, &physfx_graph::CompileOptions::default())
            .unwrap_or_else(|e| panic!("compile {preset_rel_path}: {e}"));

    let sr = graph.sample_rate();
    let pdc = graph.total_pdc_latency_samples();
    let stem_idx = graph
        .output_index(stem_name)
        .unwrap_or_else(|| panic!("{preset_rel_path}: missing output `{stem_name}`"));
    let target_frames = (duration_s * sr.as_f64()).round() as usize;
    let total_frames = target_frames + pdc;

    let mut samples = Vec::with_capacity(target_frames);
    let mut rendered = 0usize;
    while rendered < total_frames {
        let block = physfx_core::signal::DEFAULT_BLOCK_SIZE.min(total_frames - rendered);
        graph
            .process_block(block)
            .unwrap_or_else(|e| panic!("process_block {preset_rel_path}: {e}"));
        let block_start = rendered;
        let block_end = rendered + block;
        if block_end > pdc {
            let keep_start = pdc.saturating_sub(block_start);
            match graph
                .output_by_index(stem_idx)
                .expect("validated stem output index")
            {
                physfx_core::signal::AudioSlice::Mono(mono) => {
                    samples.extend_from_slice(&mono[keep_start..block]);
                }
                physfx_core::signal::AudioSlice::Stereo(l, r) => {
                    for (&xl, &xr) in l[keep_start..block].iter().zip(&r[keep_start..block]) {
                        samples.push(0.5 * (xl + xr));
                    }
                }
            }
        }
        rendered = block_end;
    }

    (samples, sr)
}

#[test]
fn preset_quality_rifle_bolt_mech_decays_sharply_without_bell_ringing() {
    let tmp = TempDir::new("rifle_mech_decay");
    let rifle_rel = "presets/assault_rifle_556_downrange.physfx.json";
    let rifle_str = repo_root().join(rifle_rel).to_string_lossy().into_owned();

    // 1. Verify CLI-rendered `mech` stem WAV decays sharply after bolt return (0.068 s):
    //    RMS in 0.40..1.00 s must be at least 30 dB below RMS in 0.00..0.18 s.
    let main_wav = tmp.child("rifle.wav");
    let main_wav_str = main_wav.to_string_lossy().into_owned();
    let render_out = run_cli(&[
        "render",
        &rifle_str,
        "-o",
        &main_wav_str,
        "--stems",
        "mech",
        "--json",
    ]);
    assert_exit_code(&render_out, 0, "render rifle --stems mech");
    let _ = parse_stdout_json(&render_out, "render rifle --stems mech");

    let mech_wav = tmp.child("rifle_mech.wav");
    let mech_decoded = physfx_io::read_audio_file(&mech_wav).expect("decode rifle_mech.wav");
    let wav_sr = mech_decoded.sample_rate.as_u32();
    let wav_mono = &mech_decoded.planes[0];
    let wav_rms_early = window_rms(wav_mono, wav_sr, 0.0, 0.18);
    let wav_rms_late = window_rms(wav_mono, wav_sr, 0.40, 1.00);
    assert!(
        wav_rms_early > 1.0e-4,
        "rifle mech CLI stem must contain audible bolt transient in 0.00..0.18 s, got RMS {wav_rms_early}"
    );
    let wav_drop_db = 20.0 * (wav_rms_early / wav_rms_late.max(1.0e-12)).log10();
    assert!(
        wav_drop_db >= 30.0,
        "rifle mech CLI stem must decay >= 30 dB between 0.00..0.18 s and 0.40..1.00 s (got {wav_drop_db:.2} dB; early={wav_rms_early:.6}, late={wav_rms_late:.6})"
    );

    // 2. Verify unclipped f32 graph `mech` output (`bolt_body.out`) directly:
    //    both early-to-late RMS decay (>= 30 dB) and effective T60 (< 250 ms).
    let (mech_raw, sr) = render_graph_mono_stem(rifle_rel, "mech", 1.0);
    let raw_rms_early = window_rms(&mech_raw, sr.as_u32(), 0.0, 0.18);
    let raw_rms_late = window_rms(&mech_raw, sr.as_u32(), 0.40, 1.00);
    assert!(
        raw_rms_early > 1.0e-3,
        "rifle raw bolt_body.out must be energetic in 0.00..0.18 s, got RMS {raw_rms_early}"
    );
    let raw_drop_db = 20.0 * (raw_rms_early / raw_rms_late.max(1.0e-12)).log10();
    assert!(
        raw_drop_db >= 30.0,
        "rifle raw bolt_body.out must decay >= 30 dB between 0.00..0.18 s and 0.40..1.00 s (got {raw_drop_db:.2} dB)"
    );

    let mech_tel = physfx_analysis::analyze_buffer(
        &[mech_raw.as_slice()],
        sr,
        &physfx_analysis::AnalyzeOptions::default(),
    )
    .expect("analyze rifle raw mech buffer");
    let mech_t60_ms = mech_tel
        .temporal
        .effective_decay_t60_ms
        .expect("rifle mech effective_decay_t60_ms");
    assert!(
        mech_t60_ms < 250.0,
        "rifle bolt_body must decay cleanly without bell sustain (expected T60 < 250 ms, got {mech_t60_ms:.1} ms)"
    );
}

#[test]
fn preset_quality_phase1_gunshot_bolt_and_steel_impact_decay_bounds() {
    // 1. `phase1_gunshot_core` bolt_body (`mech`) must also decay sharply rather than ringing.
    let (p1_mech, sr) =
        render_graph_mono_stem("presets/phase1_gunshot_core.physfx.json", "mech", 0.8);
    let p1_early = window_rms(&p1_mech, sr.as_u32(), 0.0, 0.18);
    let p1_late = window_rms(&p1_mech, sr.as_u32(), 0.40, 0.80);
    assert!(
        p1_early > 1.0e-3,
        "phase1_gunshot_core mech must be energetic in 0.00..0.18 s, got RMS {p1_early}"
    );
    let p1_drop_db = 20.0 * (p1_early / p1_late.max(1.0e-12)).log10();
    assert!(
        p1_drop_db >= 30.0,
        "phase1_gunshot_core mech must decay >= 30 dB between 0.00..0.18 s and 0.40..0.80 s (got {p1_drop_db:.2} dB)"
    );
    let p1_tel = physfx_analysis::analyze_buffer(
        &[p1_mech.as_slice()],
        sr,
        &physfx_analysis::AnalyzeOptions::default(),
    )
    .expect("analyze phase1_gunshot_core raw mech");
    let p1_t60_ms = p1_tel
        .temporal
        .effective_decay_t60_ms
        .expect("phase1_gunshot_core mech effective_decay_t60_ms");
    assert!(
        p1_t60_ms < 250.0,
        "phase1_gunshot_core bolt_body must not ring like a bell (expected T60 < 250 ms, got {p1_t60_ms:.1} ms)"
    );

    // 2. `steel_impact` should remain a resonant struck steel bar/plate (T60 in 0.3..1.2 s)
    //    rather than sustaining past the 1.5 s render window.
    let tmp = TempDir::new("steel_impact_decay");
    let steel_str = repo_root()
        .join("presets/steel_impact.physfx.json")
        .to_string_lossy()
        .into_owned();
    let steel_wav = tmp.child("steel.wav");
    let steel_wav_str = steel_wav.to_string_lossy().into_owned();
    let render_out = run_cli(&[
        "render",
        &steel_str,
        "-o",
        &steel_wav_str,
        "--analyze",
        "--json",
    ]);
    assert_exit_code(&render_out, 0, "render steel_impact --analyze");
    let tel: TelemetryReport =
        serde_json::from_value(parse_stdout_json(&render_out, "render steel_impact"))
            .expect("steel_impact TelemetryReport");
    let steel_t60_ms = tel
        .temporal
        .effective_decay_t60_ms
        .expect("steel_impact effective_decay_t60_ms");
    assert!(
        (300.0..=1200.0).contains(&steel_t60_ms),
        "steel_impact should ring as a struck steel bar/plate with T60 in 300..1200 ms, got {steel_t60_ms:.1} ms"
    );
}
