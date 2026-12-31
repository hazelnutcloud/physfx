#![forbid(unsafe_code)]

//! End-to-end Phase 3B integration tests against the real `physfx` binary covering:
//! - Schema drift (`physfx schema --all` vs committed `schemas/patch.v2.schema.json`),
//!   22-node catalog (`schema --list`), and `schema --node PistonEngine1D` config/param contract
//! - `v8_muscle_sweep.physfx.json` golden determinism, multi-stem (`dry,tail`) clip-free export,
//!   telemetry, off-throttle overrun pops, and decodable spectrogram PNG validation
//! - `v8_muscle_loop.physfx.json` cycle-locked seamless loop (`physfx loop --snap-cycles`),
//!   `loop_seam_click_db <= 3.0`, valid WAV `smpl` chunk, and bit-identical determinism
//! - Section 8 exact 6-point engine RTPC sweep (`rpm=1000,2000,3000,4000,5000,6000 --loop --snap-cycles --manifest`):
//!   exact 4-stroke `fundamental_hz` (`rpm / 120`), valid `smpl` chunks, `<= 3.0 dB` seams,
//!   consistent loudness across all 6 RPMs, and parallel bit-identical determinism
//! - `physfx preset list` (14 starter patches + `canonical_materials`) and `physfx preset init`
//!   for `v8_muscle_sweep` and `v8_muscle_loop` from an external working directory

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use physfx_analysis::TelemetryReport;
use physfx_engine::{BatchReport, ValidationReport};
use serde_json::Value;

const PHYSFX_BIN: &str = env!("CARGO_BIN_EXE_physfx");

const ALL_23_NODES: &[&str] = &[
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

const PISTON_CONFIG_KEYS: &[&str] = &[
    "cycle_strokes",
    "cylinders",
    "firing_angles_deg",
    "displacement_cc",
    "header_lengths_m",
    "muffler_volumes_l",
    "oversample_factor",
];

const PISTON_PARAM_KEYS: &[&str] = &[
    "rpm",
    "throttle",
    "load",
    "exhaust_temp_k",
    "muffler_damping",
    "intake_mix",
    "mech_mix",
    "overrun_pops",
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
        let path = std::env::temp_dir().join(format!("physfx_p3b_cli_e2e_{pid}_{id}_{label}"));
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
                assert_eq!(payload[10], 0, "{label}: unsupported PNG compression");
                assert_eq!(payload[11], 0, "{label}: unsupported PNG filter");
                assert_eq!(payload[12], 0, "{label}: unexpected interlace method");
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

fn assert_valid_loop_wav(wav_path: &Path, label: &str) -> (usize, physfx_io::WavSmplInfo) {
    assert_valid_wav_chunks(wav_path, label, None);
    let wav_bytes =
        std::fs::read(wav_path).unwrap_or_else(|e| panic!("{label}: read WAV {wav_path:?}: {e}"));
    let info = physfx_io::inspect_wav_chunks(&wav_bytes)
        .unwrap_or_else(|e| panic!("{label}: inspect WAV chunks: {e}"));
    let decoded = physfx_io::read_audio_file(wav_path)
        .unwrap_or_else(|e| panic!("{label}: decode WAV {wav_path:?}: {e}"));
    let frames = decoded.frames();
    assert!(frames > 0, "{label}: decoded WAV has 0 frames");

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

// ============================================================================
// 1. Phase 3B Schema Drift, 22-Node Catalog & PistonEngine1D Schema Contract
// ============================================================================

#[test]
fn phase3b_schema_drift_22_node_catalog_and_piston_engine_schema() {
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
    assert_eq!(
        bundle["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    let bundle_nodes = bundle["nodes"].as_object().expect("bundle.nodes object");
    assert_eq!(bundle_nodes.len(), 23, "expected 23 built-in nodes");
    for &node in ALL_23_NODES {
        assert!(
            bundle_nodes.contains_key(node),
            "committed schema bundle missing `{node}`"
        );
    }

    // 2. `physfx schema --list --json` has all 23 built-in nodes.
    let list_out = run_cli(&["schema", "--list", "--json"]);
    assert_exit_code(&list_out, 0, "schema --list --json");
    let list_val = parse_stdout_json(&list_out, "schema --list --json");
    let entries = list_val.as_array().expect("schema --list array");
    assert_eq!(entries.len(), 23, "expected 23 built-in nodes in --list");
    let listed: Vec<&str> = entries
        .iter()
        .map(|e| e["type"].as_str().expect("entry type"))
        .collect();
    for &node in ALL_23_NODES {
        assert!(listed.contains(&node), "schema --list missing `{node}`");
    }

    // 3. `physfx schema --node PistonEngine1D --json` passes and exposes all config keys + 8 params.
    let node_out = run_cli(&["schema", "--node", "PistonEngine1D", "--json"]);
    assert_exit_code(&node_out, 0, "schema --node PistonEngine1D");
    let schema = parse_stdout_json(&node_out, "schema --node PistonEngine1D");
    assert_eq!(
        schema["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    assert_eq!(schema["title"], "PistonEngine1D");

    let cfg_props = schema["properties"]["config"]["properties"]
        .as_object()
        .expect("PistonEngine1D config.properties object");
    for &key in PISTON_CONFIG_KEYS {
        assert!(
            cfg_props.contains_key(key),
            "PistonEngine1D config schema missing `{key}`"
        );
    }

    let param_props = schema["properties"]["params"]["properties"]
        .as_object()
        .expect("PistonEngine1D params.properties object");
    assert_eq!(
        param_props.len(),
        PISTON_PARAM_KEYS.len(),
        "PistonEngine1D must expose all 8 params"
    );
    for &param in PISTON_PARAM_KEYS {
        assert!(
            param_props.contains_key(param),
            "PistonEngine1D params schema missing `{param}`"
        );
    }

    // 4. Typo suggestion for PistonEngine1D exits 3 with nearest suggestion.
    let typo_out = run_cli(&["schema", "--node", "PistonEngne1D", "--json"]);
    assert_exit_code(&typo_out, 3, "schema --node PistonEngine1D typo");
    let typo_val = parse_stdout_json(&typo_out, "schema --node PistonEngine1D typo");
    assert_eq!(typo_val["exit_code"], 3);
    assert_eq!(typo_val["suggestion"], "PistonEngine1D");

    // 5. `physfx schema --node FirearmBlast --json` exposes exact 2 config keys and 11 params.
    let fb_out = run_cli(&["schema", "--node", "FirearmBlast", "--json"]);
    assert_exit_code(&fb_out, 0, "schema --node FirearmBlast");
    let fb_schema = parse_stdout_json(&fb_out, "schema --node FirearmBlast");
    assert_eq!(fb_schema["title"], "FirearmBlast");
    let fb_cfg = fb_schema["properties"]["config"]["properties"]
        .as_object()
        .expect("FirearmBlast config.properties");
    assert_eq!(fb_cfg.len(), 2);
    assert!(fb_cfg.contains_key("caliber_mm"));
    assert!(fb_cfg.contains_key("baffle_count"));
    let fb_params = fb_schema["properties"]["params"]["properties"]
        .as_object()
        .expect("FirearmBlast params.properties");
    assert_eq!(fb_params.len(), 11);
    for key in [
        "barrel_length_m",
        "muzzle_pressure_mpa",
        "muzzle_device",
        "azimuth_deg",
        "brake_port_redirect",
        "suppressor_damping",
        "frp_intensity",
        "port_pop_mix",
        "bore_resonance_mix",
        "gas_turbulence",
        "shot_variance",
    ] {
        assert!(
            fb_params.contains_key(key),
            "FirearmBlast params schema missing `{key}`"
        );
    }
}

// ============================================================================
// 2. V8 Sweep Golden Determinism, Stems, Telemetry & Spectrogram PNG
// ============================================================================

#[test]
fn phase3b_v8_sweep_golden_determinism_stems_telemetry_and_plot() {
    let tmp = TempDir::new("v8_sweep");
    let sweep_str = repo_root()
        .join("presets/v8_muscle_sweep.physfx.json")
        .to_string_lossy()
        .into_owned();

    // 1. `physfx validate --json` -> Exit 0.
    let val_out = run_cli(&["validate", &sweep_str, "--json"]);
    assert_exit_code(&val_out, 0, "validate v8_muscle_sweep");
    let val: ValidationReport =
        serde_json::from_value(parse_stdout_json(&val_out, "validate v8_muscle_sweep"))
            .expect("ValidationReport");
    assert_eq!(val.status, "ok");
    assert_eq!(val.patch_name, "v8_muscle_sweep");
    assert_eq!(val.schema_version, "2.0");
    assert!(
        val.pdc_total_latency_samples > 119,
        "4x PistonEngine1D + 4x GameFeelMaster must report PDC > 119, got {}",
        val.pdc_total_latency_samples
    );
    for stem in ["main", "dry", "tail"] {
        assert!(
            val.outputs.iter().any(|o| o == stem),
            "v8_muscle_sweep missing output `{stem}`"
        );
    }

    // 2. Render twice with `--stems dry,tail --analyze --plot <png> --json`.
    let wav_a = tmp.child("sweep_a.wav");
    let png_a = tmp.child("sweep_a.png");
    let wav_b = tmp.child("sweep_b.wav");
    let png_b = tmp.child("sweep_b.png");
    let wav_a_str = wav_a.to_string_lossy().into_owned();
    let png_a_str = png_a.to_string_lossy().into_owned();
    let wav_b_str = wav_b.to_string_lossy().into_owned();
    let png_b_str = png_b.to_string_lossy().into_owned();

    let out_a = run_cli(&[
        "render",
        &sweep_str,
        "-o",
        &wav_a_str,
        "--stems",
        "dry,tail",
        "--analyze",
        "--plot",
        &png_a_str,
        "--json",
    ]);
    assert_exit_code(&out_a, 0, "render v8_muscle_sweep run A");
    let tel_a: TelemetryReport =
        serde_json::from_value(parse_stdout_json(&out_a, "render v8_muscle_sweep run A"))
            .expect("TelemetryReport A");

    let out_b = run_cli(&[
        "render",
        &sweep_str,
        "-o",
        &wav_b_str,
        "--stems",
        "dry,tail",
        "--analyze",
        "--plot",
        &png_b_str,
        "--json",
    ]);
    assert_exit_code(&out_b, 0, "render v8_muscle_sweep run B");
    let _tel_b: TelemetryReport =
        serde_json::from_value(parse_stdout_json(&out_b, "render v8_muscle_sweep run B"))
            .expect("TelemetryReport B");

    // 3. Main telemetry assertions: 0 clips, non-silent, finite, true_peak_dbtp <= -0.9.
    assert_eq!(tel_a.status, "ok");
    assert_eq!(tel_a.output_path.as_deref(), Some(wav_a_str.as_str()));
    assert!(!tel_a.sanity.has_nan_or_inf, "main: NaN/Inf detected");
    assert!(!tel_a.sanity.is_silent, "main: silent output");
    assert_eq!(tel_a.sanity.clipped_samples, 0, "main: clipped samples");
    assert!(
        tel_a.loudness.true_peak_dbtp <= -0.9,
        "main: true_peak_dbtp {} > -0.9",
        tel_a.loudness.true_peak_dbtp
    );
    assert!(
        (tel_a.duration_s - 3.6).abs() < 0.01,
        "expected ~3.6 s sweep duration, got {}",
        tel_a.duration_s
    );
    // Throttle snaps shut at t=2.1 s; off-throttle overrun pops crack in the deceleration phase.
    assert!(
        tel_a.temporal.peak_time_ms > 2100.0,
        "expected off-throttle overrun pop peak after 2.1 s throttle lift, got peak_time_ms={}",
        tel_a.temporal.peak_time_ms
    );

    // 4. Verify main, dry, and tail WAVs: 0 clips, non-silent, finite, valid chunks, bit-identical SHA-256.
    let main_decoded = physfx_io::read_audio_file(&wav_a).expect("decode main sweep");
    assert_eq!(main_decoded.channels.as_usize(), 2);
    assert_ne!(
        main_decoded.planes[0], main_decoded.planes[1],
        "v8_muscle_sweep main output must have stereo spread"
    );

    for suffix in ["", "_dry", "_tail"] {
        let path_a = tmp.child(&format!("sweep_a{suffix}.wav"));
        let path_b = tmp.child(&format!("sweep_b{suffix}.wav"));
        assert!(path_a.exists(), "missing output {path_a:?}");
        assert!(path_b.exists(), "missing output {path_b:?}");

        let dec_a = physfx_io::read_audio_file(&path_a).expect("decode stem A");
        assert_eq!(dec_a.frames(), main_decoded.frames());
        assert_eq!(dec_a.sample_rate, main_decoded.sample_rate);
        assert_valid_wav_chunks(&path_a, &format!("v8_sweep{suffix}"), Some(50008));

        let path_a_str = path_a.to_string_lossy().into_owned();
        let an_out = run_cli(&["analyze", &path_a_str, "--json"]);
        assert_exit_code(&an_out, 0, &format!("analyze sweep{suffix}"));
        let stem_tel: TelemetryReport = serde_json::from_value(parse_stdout_json(
            &an_out,
            &format!("analyze sweep{suffix}"),
        ))
        .expect("stem TelemetryReport");
        assert!(
            !stem_tel.sanity.has_nan_or_inf,
            "sweep{suffix}: NaN/Inf detected"
        );
        assert!(!stem_tel.sanity.is_silent, "sweep{suffix}: silent output");
        assert_eq!(
            stem_tel.sanity.clipped_samples, 0,
            "sweep{suffix}: clipped samples"
        );
        assert!(
            stem_tel.loudness.true_peak_dbtp <= -0.9,
            "sweep{suffix}: true_peak_dbtp {} > -0.9",
            stem_tel.loudness.true_peak_dbtp
        );

        let bytes_a = std::fs::read(&path_a).expect("read WAV A");
        let bytes_b = std::fs::read(&path_b).expect("read WAV B");
        assert_eq!(
            physfx_io::sha256_hex(&bytes_a),
            physfx_io::sha256_hex(&bytes_b),
            "sweep{suffix} WAV SHA-256 diverged between repeated renders"
        );
        assert_eq!(
            bytes_a, bytes_b,
            "sweep{suffix} WAV bytes diverged between repeated renders"
        );
    }

    // 5. Verify spectrogram PNG is strictly decodable and bit-identical across runs.
    let png_meta = verify_decodable_png(&png_a, "v8_muscle_sweep plot A");
    assert_eq!(png_meta.width, 1024);
    assert_eq!(png_meta.height, 512);
    assert_eq!(png_meta.bit_depth, 8);
    assert_eq!(png_meta.color_type, 2);
    assert!(png_meta.idat_bytes > 500, "unexpectedly small PNG IDAT");
    assert_eq!(
        std::fs::read(&png_a).expect("read png A"),
        std::fs::read(&png_b).expect("read png B"),
        "v8_muscle_sweep spectrogram PNG must be bit-identical across runs"
    );
}

// ============================================================================
// 3. V8 Cycle-Locked Loop (`physfx loop --snap-cycles`) & Bit-Identity
// ============================================================================

#[test]
fn phase3b_v8_cycle_locked_loop_smpl_and_determinism() {
    let tmp = TempDir::new("v8_loop");
    let loop_str = repo_root()
        .join("presets/v8_muscle_loop.physfx.json")
        .to_string_lossy()
        .into_owned();

    let wav_a = tmp.child("v8_loop_a.wav");
    let wav_b = tmp.child("v8_loop_b.wav");
    let wav_a_str = wav_a.to_string_lossy().into_owned();
    let wav_b_str = wav_b.to_string_lossy().into_owned();

    let run_loop = |out_wav: &str| {
        run_cli(&[
            "loop",
            &loop_str,
            "-o",
            out_wav,
            "--duration",
            "2.0",
            "--warmup",
            "0.5",
            "--snap-cycles",
            "--crossfade-ms",
            "60",
            "--analyze",
            "--json",
        ])
    };

    let out_a = run_loop(&wav_a_str);
    assert_exit_code(&out_a, 0, "loop v8_muscle_loop run A");
    let tel_a: TelemetryReport =
        serde_json::from_value(parse_stdout_json(&out_a, "loop v8_muscle_loop run A"))
            .expect("loop TelemetryReport A");

    let out_b = run_loop(&wav_b_str);
    assert_exit_code(&out_b, 0, "loop v8_muscle_loop run B");
    let _tel_b: TelemetryReport =
        serde_json::from_value(parse_stdout_json(&out_b, "loop v8_muscle_loop run B"))
            .expect("loop TelemetryReport B");

    assert_eq!(tel_a.status, "ok");
    assert_eq!(tel_a.output_path.as_deref(), Some(wav_a_str.as_str()));
    assert!(!tel_a.sanity.has_nan_or_inf);
    assert!(!tel_a.sanity.is_silent);
    assert_eq!(tel_a.sanity.clipped_samples, 0);
    assert!(
        tel_a.loudness.true_peak_dbtp <= -0.9,
        "loop true_peak_dbtp {} > -0.9",
        tel_a.loudness.true_peak_dbtp
    );

    let seam_db = tel_a
        .sanity
        .loop_seam_click_db
        .expect("v8 loop telemetry must report sanity.loop_seam_click_db");
    assert!(
        seam_db <= 3.0,
        "expected v8 loop_seam_click_db <= 3.0 dB, got {seam_db}"
    );

    let (frames_a, _smpl_a) = assert_valid_loop_wav(&wav_a, "v8_loop_a");
    // At 2000 RPM 4-stroke, cycle period = 120 / 2000 = 0.06 s = 2880 samples @ 48 kHz.
    assert_eq!(
        frames_a % 2880,
        0,
        "2000 RPM 4-stroke snapped loop frames ({frames_a}) must be an integer multiple of 2880 samples"
    );

    let bytes_a = std::fs::read(&wav_a).expect("read v8_loop_a");
    let bytes_b = std::fs::read(&wav_b).expect("read v8_loop_b");
    assert_eq!(
        physfx_io::sha256_hex(&bytes_a),
        physfx_io::sha256_hex(&bytes_b),
        "v8_muscle_loop WAV SHA-256 diverged between two identical runs"
    );
    assert_eq!(
        bytes_a, bytes_b,
        "v8_muscle_loop WAV bytes diverged between two identical runs"
    );

    // Also verify non-analyze JSON metadata contract (`cycle_source == "periodic_source"`, `fundamental_hz`).
    let meta_wav = tmp.child("v8_loop_meta.wav");
    let meta_wav_str = meta_wav.to_string_lossy().into_owned();
    let meta_out = run_cli(&[
        "loop",
        &loop_str,
        "-o",
        &meta_wav_str,
        "--duration",
        "0.6",
        "--warmup",
        "0.2",
        "--snap-cycles",
        "--crossfade-ms",
        "40",
        "--json",
    ]);
    assert_exit_code(&meta_out, 0, "loop v8_muscle_loop metadata");
    let meta_json = parse_stdout_json(&meta_out, "loop v8_muscle_loop metadata");
    assert_eq!(meta_json["status"], "ok");
    assert_eq!(meta_json["cycle_source"], "periodic_source");
    let f0 = meta_json["fundamental_hz"]
        .as_f64()
        .expect("fundamental_hz");
    assert!(
        (f0 - (2000.0 / 120.0)).abs() < 1.0e-6,
        "expected 4-stroke fundamental_hz = 2000/120 (~16.667 Hz), got {f0}"
    );
}

// ============================================================================
// 4. Section 8 Exact Engine RTPC Sweep (`rpm=1000..6000 --loop --snap-cycles`)
// ============================================================================

#[test]
fn phase3b_section8_exact_v8_rtpc_sweep_manifest_loudness_and_determinism() {
    let tmp = TempDir::new("v8_rtpc_sweep");
    let loop_str = repo_root()
        .join("presets/v8_muscle_loop.physfx.json")
        .to_string_lossy()
        .into_owned();

    let dir_a = tmp.child("rtpc_a");
    let dir_b = tmp.child("rtpc_b");
    let dir_a_str = dir_a.to_string_lossy().into_owned();
    let dir_b_str = dir_b.to_string_lossy().into_owned();

    let run_sweep = |out_dir: &str| {
        run_cli(&[
            "batch",
            &loop_str,
            "--sweep",
            "rpm=1000,2000,3000,4000,5000,6000",
            "--loop",
            "--duration",
            "1.0",
            "--warmup",
            "0.3",
            "--snap-cycles",
            "--out-dir",
            out_dir,
            "--manifest",
            "--json",
        ])
    };

    let out_a = run_sweep(&dir_a_str);
    assert_exit_code(&out_a, 0, "Section 8 RTPC sweep run A");
    let report_a: BatchReport =
        serde_json::from_value(parse_stdout_json(&out_a, "Section 8 RTPC sweep run A"))
            .expect("BatchReport A");

    let out_b = run_sweep(&dir_b_str);
    assert_exit_code(&out_b, 0, "Section 8 RTPC sweep run B");
    let report_b: BatchReport =
        serde_json::from_value(parse_stdout_json(&out_b, "Section 8 RTPC sweep run B"))
            .expect("BatchReport B");

    assert_eq!(report_a.status, "ok");
    assert_eq!(report_a.count, 6);
    assert_eq!(report_a.variations.len(), 6);
    assert_eq!(report_a.entries.len(), 6);
    assert_eq!(report_b.count, 6);

    // Verify manifest.json round-trips cleanly and is bit-identical across runs.
    let manifest_a = dir_a.join("manifest.json");
    let manifest_b = dir_b.join("manifest.json");
    assert_eq!(
        report_a.manifest_path.as_deref(),
        Some(manifest_a.to_string_lossy().as_ref())
    );
    assert_eq!(
        std::fs::read(&manifest_a).expect("read manifest A"),
        std::fs::read(&manifest_b).expect("read manifest B"),
        "RTPC sweep manifest.json must be bit-identical across independent runs"
    );

    let entries = physfx_io::read_manifest(&manifest_a).expect("read_manifest round-trip");
    assert_eq!(entries.len(), 6);

    let expected_rpms = [1000.0_f64, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0];
    let mut prev_f0 = 0.0_f64;
    let mut min_momentary = f64::INFINITY;
    let mut max_momentary = f64::NEG_INFINITY;
    let mut min_integrated = f64::INFINITY;
    let mut max_integrated = f64::NEG_INFINITY;

    for (idx, &rpm) in expected_rpms.iter().enumerate() {
        let entry = &entries[idx];
        let var = &report_a.variations[idx];

        assert_eq!(entry.resolved_macros["rpm"], rpm);
        assert_eq!(entry.stem, "main");

        // Exact 4-stroke cycle fundamental: rpm / 120 (8.333.. Hz -> 50.0 Hz).
        let expected_f0 = rpm / 120.0;
        let f0 = entry
            .fundamental_hz
            .expect("RTPC sweep entry must record fundamental_hz");
        assert!(
            (f0 - expected_f0).abs() < 1.0e-6,
            "RPM {rpm}: expected 4-stroke fundamental_hz = {expected_f0}, got {f0}"
        );
        assert!(
            f0 > prev_f0,
            "fundamental_hz must strictly increase across sweep: {prev_f0} -> {f0}"
        );
        prev_f0 = f0;

        // Seam continuity <= 3.0 dB across all 6 RPMs.
        let seam_db = var
            .loop_seam_click_db
            .expect("RTPC sweep variation must report loop_seam_click_db");
        assert!(
            seam_db <= 3.0,
            "RPM {rpm}: loop_seam_click_db must be <= 3.0 dB, got {seam_db}"
        );

        // Track loudness consistency across all 6 RPMs.
        let mom = entry
            .momentary_max_lufs
            .expect("entry must report momentary_max_lufs");
        let integ = entry
            .integrated_lufs
            .expect("entry must report integrated_lufs");
        assert!(
            (-14.5..=-13.5).contains(&mom),
            "RPM {rpm}: momentary_max_lufs {mom} outside target -14.0 +/- 0.5 LUFS"
        );
        min_momentary = min_momentary.min(mom);
        max_momentary = max_momentary.max(mom);
        min_integrated = min_integrated.min(integ);
        max_integrated = max_integrated.max(integ);

        // Valid WAV + smpl chunk + manifest loop_region parity + bit-identical determinism.
        let wav_a = dir_a.join(&entry.file);
        let wav_b = dir_b.join(&entry.file);
        assert!(wav_a.exists(), "missing sweep WAV {:?}", wav_a);
        assert!(wav_b.exists(), "missing sweep WAV {:?}", wav_b);

        let (frames, smpl) = assert_valid_loop_wav(&wav_a, &entry.file);
        let lr = entry
            .loop_region
            .as_ref()
            .expect("manifest entry must record loop_region");
        assert_eq!(lr.start_sample, 0);
        assert_eq!(lr.end_sample, (frames - 1) as u32);
        assert_eq!(lr.midi_unity_note, smpl.midi_unity_note);
        assert_eq!(lr.midi_pitch_fraction, smpl.midi_pitch_fraction);

        let bytes_a = std::fs::read(&wav_a).expect("read sweep WAV A");
        let bytes_b = std::fs::read(&wav_b).expect("read sweep WAV B");
        assert_eq!(
            physfx_io::sha256_hex(&bytes_a),
            physfx_io::sha256_hex(&bytes_b),
            "sweep WAV {} SHA-256 diverged between runs",
            entry.file
        );
        assert_eq!(
            bytes_a, bytes_b,
            "sweep WAV {} bytes diverged between runs",
            entry.file
        );
    }

    assert!(
        (max_momentary - min_momentary) <= 1.0,
        "RTPC sweep momentary loudness spread too wide: {min_momentary:.3}..{max_momentary:.3} LUFS"
    );
    assert!(
        (max_integrated - min_integrated) <= 1.0,
        "RTPC sweep integrated loudness spread too wide: {min_integrated:.3}..{max_integrated:.3} LUFS"
    );
}

// ============================================================================
// 5. Preset Catalog (14 Starter Patches) & `preset init` from External CWD
// ============================================================================

#[test]
fn phase3b_preset_init_v8_presets_from_external_cwd_validate_cleanly() {
    let tmp = TempDir::new("ext_cwd_v8");

    // 1. `physfx preset list --json` lists all 14 starter patches + canonical_materials.
    let list_out = run_cli_in_dir(tmp.path(), &["preset", "list", "--json"]);
    assert_exit_code(&list_out, 0, "preset list --json from external cwd");
    let list_val = parse_stdout_json(&list_out, "preset list --json");
    let patches = list_val["patches"].as_array().expect("patches array");
    assert_eq!(patches.len(), 14, "expected 14 embedded starter presets");
    let names: Vec<&str> = patches
        .iter()
        .map(|p| p["name"].as_str().expect("preset name"))
        .collect();
    assert!(names.contains(&"v8_muscle_sweep"));
    assert!(names.contains(&"v8_muscle_loop"));

    // 2. `physfx preset init v8_muscle_sweep -o <tmp.json>` (and `v8_muscle_loop`) from external cwd.
    for (name, rel_path) in [
        ("v8_muscle_sweep", "presets/v8_muscle_sweep.physfx.json"),
        ("v8_muscle_loop", "presets/v8_muscle_loop.physfx.json"),
    ] {
        let out_json = tmp.child(&format!("{name}.json"));
        let out_json_str = out_json.to_string_lossy().into_owned();

        let init_out = run_cli_in_dir(tmp.path(), &["preset", "init", name, "-o", &out_json_str]);
        assert_exit_code(&init_out, 0, &format!("preset init {name} -o"));
        assert!(out_json.exists(), "expected scaffolded {name}.json");

        let committed = std::fs::read(repo_root().join(rel_path)).expect("read committed preset");
        assert_eq!(
            std::fs::read(&out_json).expect("read scaffolded preset"),
            committed,
            "preset init `{name}` must match committed `{rel_path}` byte-for-byte"
        );

        let val_out = run_cli_in_dir(tmp.path(), &["validate", &out_json_str, "--json"]);
        assert_exit_code(&val_out, 0, &format!("validate scaffolded {name}"));
        let val: ValidationReport =
            serde_json::from_value(parse_stdout_json(&val_out, &format!("validate {name}")))
                .expect("ValidationReport");
        assert_eq!(val.status, "ok");
        assert_eq!(val.patch_name, name);
    }
}
