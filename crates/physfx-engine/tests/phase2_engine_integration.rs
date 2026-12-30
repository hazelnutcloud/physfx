#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use physfx_analysis::{AnalyzeOptions, analyze_buffer};
use physfx_core::math::{TAU, db_to_lin, fabs, lin_to_db, sin, spl_to_pa, sqrt};
use physfx_core::node::DspNode;
use physfx_core::signal::{ChannelCount, SampleRate};
use physfx_engine::{
    AnalyzeFileRequest, BatchRequest, ExitStatusCode, PlotOptions, RenderRequest, ResourceLimits,
    analyze_audio_file, error_to_json, render_batch, render_batch_with_registry, render_patch,
    render_patch_with_registry, write_render_outputs, write_render_plot,
    write_render_plot_with_options,
};
use physfx_fx::propagation::{
    ATMOSPHERIC_PROPAGATION_DESCRIPTOR, ATMOSPHERIC_PROPAGATION_PARAMS, AtmosphericPropagation,
    AtmosphericPropagationConfig, AtmosphericPropagationParams, compute_arrival_delay_s,
};
use physfx_graph::{
    GraphError, NodeFactory, NodeRegistry, NodeSchemaInfo, ParamSpecMeta, Patch, default_registry,
    parse_patch_json,
};
use physfx_io::{
    WavBitDepth, WavWriteOptions, inspect_wav_chunks, read_audio_file, read_manifest, sha256_hex,
    write_wav_file,
};
use serde_json::{Map, Value, json};

// ---------------------------------------------------------------------------
// Test helpers: unique temp dirs, PNG validator (with IEEE CRC32), local registry
// ---------------------------------------------------------------------------

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(label: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("physfx_engine_p2_test_{label}_{pid}_{n}"));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Computes IEEE 802.3 CRC-32 (used by PNG chunks) with zero external crates.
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

struct VerifiedPngInfo {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    idat_bytes: usize,
}

/// Strictly validates PNG signature, chunk framing, IEEE CRC-32 of every chunk,
/// `IHDR` dimensions/format, non-empty `IDAT`, and `IEND` terminator.
fn verify_valid_png(bytes: &[u8]) -> VerifiedPngInfo {
    const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    assert!(
        bytes.len() >= 8 && bytes[..8] == PNG_SIG,
        "missing valid 8-byte PNG signature"
    );

    let mut pos = 8usize;
    let mut ihdr: Option<(u32, u32, u8, u8)> = None;
    let mut idat_bytes = 0usize;
    let mut saw_iend = false;

    while pos < bytes.len() {
        assert!(pos + 12 <= bytes.len(), "truncated PNG chunk at {pos}");
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let chunk_type = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start + len;
        assert!(
            data_end + 4 <= bytes.len(),
            "PNG chunk extends past EOF at {pos}"
        );

        let expected_crc = crc32_ieee(&bytes[pos + 4..data_end]);
        let stored_crc = u32::from_be_bytes(bytes[data_end..data_end + 4].try_into().unwrap());
        assert_eq!(
            stored_crc,
            expected_crc,
            "PNG CRC32 mismatch on chunk `{}`",
            String::from_utf8_lossy(chunk_type)
        );

        let payload = &bytes[data_start..data_end];
        match chunk_type {
            b"IHDR" => {
                assert_eq!(len, 13, "IHDR payload must be 13 bytes");
                let width = u32::from_be_bytes(payload[0..4].try_into().unwrap());
                let height = u32::from_be_bytes(payload[4..8].try_into().unwrap());
                let bit_depth = payload[8];
                let color_type = payload[9];
                ihdr = Some((width, height, bit_depth, color_type));
            }
            b"IDAT" => {
                idat_bytes += len;
            }
            b"IEND" => {
                assert_eq!(len, 0, "IEND must be empty");
                saw_iend = true;
                pos = data_end + 4;
                break;
            }
            _ => {}
        }

        pos = data_end + 4;
    }

    let (width, height, bit_depth, color_type) = ihdr.expect("PNG missing IHDR chunk");
    assert!(idat_bytes > 0, "PNG missing IDAT image payload");
    assert!(saw_iend, "PNG missing IEND chunk");
    assert_eq!(pos, bytes.len(), "trailing bytes after PNG IEND");

    VerifiedPngInfo {
        width,
        height,
        bit_depth,
        color_type,
        idat_bytes,
    }
}

static ATMO_PARAM_SPECS: OnceLock<Vec<ParamSpecMeta>> = OnceLock::new();

struct AtmosphericPropagationFactory;

impl NodeFactory for AtmosphericPropagationFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        let params = ATMO_PARAM_SPECS
            .get_or_init(|| {
                ATMOSPHERIC_PROPAGATION_PARAMS
                    .iter()
                    .map(|m| ParamSpecMeta {
                        name: m.name,
                        min: m.min,
                        max: m.max,
                        default: m.default,
                        unit: m.unit,
                        description: m.description,
                    })
                    .collect()
            })
            .as_slice();
        NodeSchemaInfo {
            descriptor: &ATMOSPHERIC_PROPAGATION_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "apply_propagation_delay": { "type": "boolean" },
                    "max_distance_m": { "type": "number" }
                }
            }),
            params,
        }
    }

    fn instantiate(
        &self,
        config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, GraphError> {
        let cfg: AtmosphericPropagationConfig = if config.is_empty() {
            AtmosphericPropagationConfig::default()
        } else {
            let mut map = Map::new();
            for (k, v) in config {
                map.insert(k.clone(), v.clone());
            }
            serde_json::from_value(Value::Object(map)).map_err(|e| {
                GraphError::SchemaValidation {
                    json_pointer: "/nodes".to_string(),
                    message: format!("invalid AtmosphericPropagation config: {e}"),
                    suggestion: None,
                }
            })?
        };
        let params: AtmosphericPropagationParams = if resolved_params.is_empty() {
            AtmosphericPropagationParams::default()
        } else {
            let mut map = Map::new();
            for (k, &v) in resolved_params {
                map.insert(k.clone(), json!(v));
            }
            serde_json::from_value(Value::Object(map)).map_err(|e| {
                GraphError::SchemaValidation {
                    json_pointer: "/nodes".to_string(),
                    message: format!("invalid AtmosphericPropagation params: {e}"),
                    suggestion: None,
                }
            })?
        };
        let node =
            AtmosphericPropagation::new(cfg, params).map_err(|e| GraphError::SchemaValidation {
                json_pointer: "/nodes".to_string(),
                message: e.to_string(),
                suggestion: None,
            })?;
        Ok(Box::new(node))
    }
}

fn registry_with_atmo() -> NodeRegistry {
    let mut reg = default_registry();
    if !reg.contains(ATMOSPHERIC_PROPAGATION_DESCRIPTOR.type_name) {
        reg.register(AtmosphericPropagationFactory);
    }
    reg
}

fn jitter_shot_patch_json(name: &str) -> String {
    json!({
        "schema_version": "2.0",
        "meta": {
            "name": name,
            "category": "weapon.gunshot",
            "description": "Phase 2 batch jitter verification patch"
        },
        "render": {
            "sample_rate": 48000,
            "channels": 2,
            "bit_depth": "pcm24",
            "duration_s": 0.50,
            "seed": 42019,
            "post_process": {
                "trim_leading_silence": false,
                "auto_trim_tail_db": -72.0,
                "tail_fade_out_ms": 10.0,
                "normalize": {
                    "mode": "momentary_max_lufs",
                    "target_lufs": -14.0,
                    "true_peak_ceiling_dbtp": -1.0
                }
            }
        },
        "macros": {
            "punch": { "default": 0.55, "min": 0.0, "max": 1.0 }
        },
        "variations": {
            "jitter": [
                {
                    "target": "macros.punch",
                    "distribution": "uniform",
                    "range_abs": 0.25
                },
                {
                    "target": "nodes.blast.params.positive_phase_ms",
                    "distribution": "log_normal",
                    "range_pct": 0.15
                },
                {
                    "target": "events.bolt_hit.time_s",
                    "distribution": "normal_clamped",
                    "range_abs": 0.008
                }
            ]
        },
        "events": [
            { "id": "blast_ign", "time_s": 0.005, "target": "blast", "velocity": 1.0 },
            { "id": "bolt_hit", "time_s": 0.045, "target": "exciter", "velocity": 0.9 }
        ],
        "nodes": {
            "blast": {
                "type": "FriedlanderBlast",
                "config": { "mode": "Parametric" },
                "params": {
                    "peak_pressure_kpa": 35.0,
                    "positive_phase_ms": 1.4,
                    "decay_alpha": 1.8,
                    "rise_time_us": 45.0
                }
            },
            "exciter": {
                "type": "ContactExciter",
                "config": { "exciter_mode": "Impact" },
                "params": { "contact_hardness": 0.85, "impact_velocity_mps": 4.0 }
            },
            "body": {
                "type": "ModalBank",
                "config": { "material": "steel", "mode_count": 12 },
                "params": { "size_scale": 0.35, "damping_scale": 1.8, "strike_position": 0.3 }
            },
            "master": {
                "type": "GameFeelMaster",
                "config": { "oversample_factor": 4, "lookahead_ms": 2.0 },
                "params": {
                    "mic_sensitivity_spl_db": 150.0,
                    "mic_overload": 0.2,
                    "transient_attack": 0.25,
                    "sub_punch_db": "6.0 * macros.punch",
                    "true_peak_dbtp": -1.0
                }
            }
        },
        "connections": [
            { "from": "exciter.out", "to": "body.in", "gain_db": 0.0 },
            { "from": "blast.out", "to": "master.in", "gain_db": 0.0 },
            { "from": "body.out", "to": "master.in", "gain_db": -6.0 }
        ],
        "outputs": {
            "main": "master.out",
            "dry": "blast.out",
            "mech": "body.out"
        }
    })
    .to_string()
}

// ---------------------------------------------------------------------------
// 1. Parallel rayon batch render: bit-identical across runs, jitter variation,
//    manifest.json round-trip, bext/cue metadata, stems
// ---------------------------------------------------------------------------

#[test]
fn parallel_batch_render_is_bit_identical_and_writes_complete_manifest() {
    let raw = jitter_shot_patch_json("steel_rifle_556");
    let patch: Patch = parse_patch_json(&raw).expect("parse patch");
    let expected_sha = sha256_hex(raw.as_bytes());

    let dir_a = unique_temp_dir("batch_run_a");
    let dir_b = unique_temp_dir("batch_run_b");

    let req = BatchRequest {
        count: 4,
        seed_override: Some(9001),
        macro_overrides: BTreeMap::new(),
        stems: vec!["dry".to_string()],
        write_manifest: true,
        limits: ResourceLimits::default(),
        ..BatchRequest::default()
    };

    let report_a = render_batch(&patch, Some(raw.as_bytes()), &dir_a, &req).expect("batch A");
    let report_b = render_batch(&patch, Some(raw.as_bytes()), &dir_b, &req).expect("batch B");

    assert_eq!(report_a.status, "ok");
    assert_eq!(report_a.count, 4);
    assert_eq!(report_a.seed, 9001);
    assert_eq!(report_a.patch_sha256, expected_sha);
    assert_eq!(report_a.variations.len(), 4);
    assert_eq!(report_a.entries.len(), 8); // 4 main + 4 dry

    // Second parallel run report must match deterministically across all non-timing fields.
    assert_eq!(report_b.status, report_a.status);
    assert_eq!(report_b.count, report_a.count);
    assert_eq!(report_b.seed, report_a.seed);
    assert_eq!(report_b.patch_sha256, report_a.patch_sha256);
    assert_eq!(report_b.variations.len(), report_a.variations.len());
    assert_eq!(
        serde_json::to_value(&report_a.entries).expect("serialize A entries"),
        serde_json::to_value(&report_b.entries).expect("serialize B entries"),
    );

    // BatchReport itself must cleanly round-trip via serde JSON (used by `physfx batch --json`).
    let report_json = serde_json::to_string(&report_a).expect("serialize BatchReport");
    let report_roundtrip: physfx_engine::BatchReport =
        serde_json::from_str(&report_json).expect("deserialize BatchReport");
    assert_eq!(report_roundtrip.status, "ok");
    assert_eq!(report_roundtrip.count, 4);
    assert_eq!(report_roundtrip.entries.len(), 8);

    let manifest_a_path = dir_a.join("manifest.json");
    let manifest_b_path = dir_b.join("manifest.json");
    assert_eq!(
        report_a.manifest_path.as_deref(),
        Some(manifest_a_path.to_string_lossy().as_ref())
    );

    // Bit-identical manifest.json bytes across two independent parallel rayon runs!
    let manifest_bytes_a = std::fs::read(&manifest_a_path).expect("read manifest A");
    let manifest_bytes_b = std::fs::read(&manifest_b_path).expect("read manifest B");
    assert_eq!(
        manifest_bytes_a, manifest_bytes_b,
        "manifest.json bytes must be bit-identical across parallel batch runs"
    );

    // Round-trip manifest.json via physfx_io::read_manifest.
    let parsed_entries = read_manifest(&manifest_a_path).expect("read_manifest round-trip");
    assert_eq!(parsed_entries.len(), 8);

    let mut distinct_main_wavs: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut distinct_pos_phase: BTreeSet<u64> = BTreeSet::new();
    let mut distinct_bolt_time: BTreeSet<u64> = BTreeSet::new();

    for idx in 0..4u32 {
        let display = idx + 1;
        let expected_main_file = format!("steel_rifle_556_v{display:03}.wav");
        let expected_dry_file = format!("steel_rifle_556_v{display:03}_dry.wav");

        // Bit-identical WAV bytes across both runs for main and dry stem!
        let main_bytes_a = std::fs::read(dir_a.join(&expected_main_file)).expect("main A");
        let main_bytes_b = std::fs::read(dir_b.join(&expected_main_file)).expect("main B");
        assert_eq!(
            main_bytes_a, main_bytes_b,
            "variation {idx} main WAV must be bit-identical across parallel runs"
        );

        let dry_bytes_a = std::fs::read(dir_a.join(&expected_dry_file)).expect("dry A");
        let dry_bytes_b = std::fs::read(dir_b.join(&expected_dry_file)).expect("dry B");
        assert_eq!(
            dry_bytes_a, dry_bytes_b,
            "variation {idx} dry stem WAV must be bit-identical across parallel runs"
        );

        // Verify RIFF chunks (`bext` records effective seed 9001 + patch_sha256, `cue ` peak marker).
        let wav_info = inspect_wav_chunks(&main_bytes_a).expect("inspect main wav");
        let bext = wav_info.bext.expect("bext chunk present");
        assert!(
            bext.coding_history.contains("seed=9001"),
            "bext must record effective seed_override=9001, got: {}",
            bext.coding_history
        );
        assert!(
            bext.coding_history
                .contains(&format!("patch_sha256={expected_sha}")),
            "bext must record patch_sha256"
        );
        assert_eq!(wav_info.cue_points.len(), 1);
        assert_eq!(wav_info.labels.len(), 1);
        assert_eq!(wav_info.labels[0].label, "peak");

        distinct_main_wavs.insert(main_bytes_a);

        // Check deterministic manifest entry ordering: [main, dry] per variation.
        let main_entry = &parsed_entries[(idx * 2) as usize];
        let dry_entry = &parsed_entries[(idx * 2 + 1) as usize];

        assert_eq!(main_entry.file, expected_main_file);
        assert_eq!(main_entry.stem, "main");
        assert_eq!(main_entry.variation_index, idx);
        assert_eq!(main_entry.seed, 9001);
        assert_eq!(main_entry.patch_sha256, expected_sha);
        assert!(main_entry.original_peak_time_s.is_finite());
        assert!(main_entry.trimmed_peak_time_s.is_finite());
        assert!(main_entry.momentary_max_lufs.is_some());
        assert!(main_entry.loop_region.is_none());

        assert_eq!(dry_entry.file, expected_dry_file);
        assert_eq!(dry_entry.stem, "dry");
        assert_eq!(dry_entry.variation_index, idx);
        assert_eq!(dry_entry.seed, 9001);
        assert_eq!(dry_entry.patch_sha256, expected_sha);
        assert!(dry_entry.loop_region.is_none());

        // Resolved macros + jitter keys recorded in manifest.json.
        assert!(main_entry.resolved_macros.contains_key("punch"));
        assert!(main_entry.resolved_macros.contains_key("macros.punch"));
        assert_eq!(
            main_entry.resolved_macros.get("punch"),
            main_entry.resolved_macros.get("macros.punch")
        );
        let pos_phase = *main_entry
            .resolved_macros
            .get("nodes.blast.params.positive_phase_ms")
            .expect("positive_phase_ms jitter recorded");
        let bolt_time = *main_entry
            .resolved_macros
            .get("events.bolt_hit.time_s")
            .expect("bolt_hit time_s jitter recorded");

        distinct_pos_phase.insert(pos_phase.to_bits());
        distinct_bolt_time.insert(bolt_time.to_bits());

        // Verify summary matches manifest entry.
        let summary = &report_a.variations[idx as usize];
        assert_eq!(summary.variation_index, idx);
        assert_eq!(summary.main_file, expected_main_file);
        assert_eq!(
            summary.stem_files.get("dry").map(String::as_str),
            Some(expected_dry_file.as_str())
        );
    }

    assert_eq!(
        distinct_main_wavs.len(),
        4,
        "all 4 jittered variations must produce distinct audio"
    );
    assert_eq!(
        distinct_pos_phase.len(),
        4,
        "positive_phase_ms jitter must vary across all 4 variations"
    );
    assert_eq!(
        distinct_bolt_time.len(),
        4,
        "bolt_hit.time_s jitter must vary across all 4 variations"
    );

    // Also verify write_manifest = false skips creating manifest.json.
    let dir_no_manifest = unique_temp_dir("batch_no_manifest");
    let no_manifest_req = BatchRequest {
        count: 2,
        write_manifest: false,
        ..BatchRequest::default()
    };
    let report_nm = render_batch(
        &patch,
        Some(raw.as_bytes()),
        &dir_no_manifest,
        &no_manifest_req,
    )
    .expect("nm");
    assert!(report_nm.manifest_path.is_none());
    assert!(!dir_no_manifest.join("manifest.json").exists());
    assert!(dir_no_manifest.join("steel_rifle_556_v001.wav").exists());
    assert!(dir_no_manifest.join("steel_rifle_556_v002.wav").exists());

    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
    let _ = std::fs::remove_dir_all(&dir_no_manifest);
}

// ---------------------------------------------------------------------------
// 2. Batch error matrix: max_batch_count (Exit 6), count == 0 (Exit 3),
//    unknown stem (Exit 3), unsafe patch name sanitization
// ---------------------------------------------------------------------------

#[test]
fn batch_enforces_resource_limits_unknown_stems_and_safe_filenames() {
    let raw = jitter_shot_patch_json("../unsafe / Rifle Shot!");
    let patch: Patch = parse_patch_json(&raw).expect("parse patch");

    // (a) max_batch_count exceeded -> Exit Code 6 (ResourceLimitExceeded), does not create dir.
    let nonexistent_dir =
        std::env::temp_dir().join(format!("physfx_p2_should_not_exist_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&nonexistent_dir);

    let too_many_req = BatchRequest {
        count: 5,
        limits: ResourceLimits {
            max_batch_count: 4,
            ..ResourceLimits::default()
        },
        ..BatchRequest::default()
    };
    let err_limit = render_batch(&patch, None, &nonexistent_dir, &too_many_req).unwrap_err();
    assert_eq!(err_limit.exit_code(), ExitStatusCode::ResourceLimitExceeded);
    assert_eq!(error_to_json(&err_limit)["exit_code"], 6);
    assert!(
        !nonexistent_dir.exists(),
        "failed batch limit check must not create out_dir"
    );

    // (b) count == 0 -> Exit Code 3 (SchemaValidation).
    let zero_req = BatchRequest {
        count: 0,
        ..BatchRequest::default()
    };
    let err_zero = render_batch(&patch, None, &nonexistent_dir, &zero_req).unwrap_err();
    assert_eq!(err_zero.exit_code(), ExitStatusCode::SchemaValidation);
    assert_eq!(error_to_json(&err_zero)["exit_code"], 3);

    // (c) Unknown stem -> Exit Code 3 (SchemaValidation) with JSON Pointer + suggestion.
    let bad_stem_req = BatchRequest {
        count: 2,
        stems: vec!["dri".to_string()],
        ..BatchRequest::default()
    };
    let err_stem = render_batch(&patch, None, &nonexistent_dir, &bad_stem_req).unwrap_err();
    assert_eq!(err_stem.exit_code(), ExitStatusCode::SchemaValidation);
    let stem_json = error_to_json(&err_stem);
    assert_eq!(stem_json["exit_code"], 3);
    assert_eq!(stem_json["json_pointer"], "/outputs/dri");
    assert_eq!(stem_json["suggestion"], "dry");

    // (d) Unsafe patch name gets sanitized cleanly inside out_dir, and duplicate/main stems dedup.
    let safe_dir = unique_temp_dir("batch_safe_names");
    let safe_req = BatchRequest {
        count: 2,
        stems: vec!["main".to_string(), "dry".to_string(), "dry".to_string()],
        write_manifest: true,
        ..BatchRequest::default()
    };
    let report = render_batch(&patch, None, &safe_dir, &safe_req).expect("safe batch");
    assert_eq!(report.entries.len(), 4); // 2 main + 2 dry (no duplicate main)
    assert_eq!(report.variations[0].main_file, "unsafe_Rifle_Shot_v001.wav");
    assert!(safe_dir.join("unsafe_Rifle_Shot_v001.wav").exists());
    assert!(safe_dir.join("unsafe_Rifle_Shot_v001_dry.wav").exists());

    let _ = std::fs::remove_dir_all(&safe_dir);
}

// ---------------------------------------------------------------------------
// 3. physical_arrival_delay_s with AtmosphericPropagation (single, multi-node max,
//    macro override, and jittered batch manifest propagation)
// ---------------------------------------------------------------------------

#[test]
fn physical_arrival_delay_s_populated_in_render_telemetry_and_batch_manifest() {
    let reg = registry_with_atmo();

    // Two AtmosphericPropagation nodes: near (10 m) and far (driven by macro, default 40 m).
    let raw = json!({
        "schema_version": "2.0",
        "meta": {
            "name": "atmo_delay_test",
            "category": "weapon.gunshot",
            "description": "Atmospheric propagation arrival delay test"
        },
        "render": {
            "sample_rate": 48000,
            "channels": 2,
            "bit_depth": "pcm24",
            "duration_s": 0.45,
            "seed": 77
        },
        "macros": {
            "far_dist_m": { "default": 40.0, "min": 1.0, "max": 500.0 }
        },
        "variations": {
            "jitter": [
                {
                    "target": "nodes.far_air.params.distance_m",
                    "distribution": "uniform",
                    "range_abs": 10.0
                }
            ]
        },
        "events": [
            { "id": "shot", "time_s": 0.005, "target": "blast", "velocity": 1.0 }
        ],
        "nodes": {
            "blast": {
                "type": "FriedlanderBlast",
                "config": { "mode": "Parametric" },
                "params": {
                    "peak_pressure_kpa": 30.0,
                    "positive_phase_ms": 1.2,
                    "decay_alpha": 1.6,
                    "rise_time_us": 40.0
                }
            },
            "near_air": {
                "type": "AtmosphericPropagation",
                "config": { "apply_propagation_delay": false, "max_distance_m": 600.0 },
                "params": {
                    "distance_m": 10.0,
                    "source_height_m": 1.5,
                    "listener_height_m": 1.6,
                    "temp_c": 20.0
                }
            },
            "far_air": {
                "type": "AtmosphericPropagation",
                "config": { "apply_propagation_delay": false, "max_distance_m": 600.0 },
                "params": {
                    "distance_m": "macros.far_dist_m",
                    "source_height_m": 2.0,
                    "listener_height_m": 1.5,
                    "temp_c": -10.0
                }
            },
            "master": {
                "type": "GameFeelMaster",
                "config": { "oversample_factor": 2, "lookahead_ms": 1.0 },
                "params": {
                    "mic_sensitivity_spl_db": 145.0,
                    "true_peak_dbtp": -1.0
                }
            }
        },
        "connections": [
            { "from": "blast.out", "to": "near_air.in", "gain_db": -6.0 },
            { "from": "blast.out", "to": "far_air.in", "gain_db": 0.0 },
            { "from": "near_air.out", "to": "master.in", "gain_db": -6.0 },
            { "from": "far_air.out", "to": "master.in", "gain_db": 0.0 }
        ],
        "outputs": { "main": "master.out" }
    })
    .to_string();

    let patch: Patch = parse_patch_json(&raw).expect("parse atmo patch");

    // Override far_dist_m = 80.0 m; max delay must come from far_air at -10 C (temperature-dependent c(T)).
    let mut overrides = BTreeMap::new();
    overrides.insert("far_dist_m".to_string(), 80.0);

    let req = RenderRequest {
        macro_overrides: overrides.clone(),
        analyze: true,
        ..RenderRequest::default()
    };
    let output =
        render_patch_with_registry(&patch, Some(raw.as_bytes()), &reg, &req).expect("render atmo");

    let expected_delay = compute_arrival_delay_s(80.0, 2.0, 1.5, -10.0);
    let actual_delay = output
        .physical_arrival_delay_s
        .expect("physical_arrival_delay_s must be Some");
    assert!(
        (actual_delay - expected_delay).abs() < 1.0e-12,
        "expected {expected_delay}, got {actual_delay}"
    );

    let telemetry = output.telemetry.as_ref().expect("telemetry present");
    assert_eq!(
        telemetry.sanity.physical_arrival_delay_s,
        Some(actual_delay)
    );

    // Batch render with jitter on far_air.distance_m propagates per-variation arrival delay to manifest.json.
    let dir = unique_temp_dir("atmo_batch");
    let batch_req = BatchRequest {
        count: 3,
        macro_overrides: overrides,
        write_manifest: true,
        ..BatchRequest::default()
    };
    let report = render_batch_with_registry(&patch, Some(raw.as_bytes()), &reg, &dir, &batch_req)
        .expect("atmo batch");
    let entries = read_manifest(&dir.join("manifest.json")).expect("read manifest");
    assert_eq!(entries.len(), 3);
    assert_eq!(report.entries.len(), 3);

    let mut seen_delays = BTreeSet::new();
    for entry in &entries {
        let jittered_dist = *entry
            .resolved_macros
            .get("nodes.far_air.params.distance_m")
            .expect("jittered far_air distance recorded");
        let expected_var_delay = compute_arrival_delay_s(jittered_dist, 2.0, 1.5, -10.0);
        let actual_var_delay = entry
            .physical_arrival_delay_s
            .expect("manifest physical_arrival_delay_s populated");
        assert!(
            (actual_var_delay - expected_var_delay).abs() < 1.0e-12,
            "manifest arrival delay mismatch: expected {expected_var_delay}, got {actual_var_delay}"
        );
        seen_delays.insert(actual_var_delay.to_bits());
    }
    assert_eq!(
        seen_delays.len(),
        3,
        "jittered distance_m must produce distinct physical_arrival_delay_s per variation"
    );

    // Patch without AtmosphericPropagation yields None.
    let no_atmo_patch = parse_patch_json(&jitter_shot_patch_json("no_atmo")).expect("parse");
    let no_atmo_out = render_patch(
        &no_atmo_patch,
        None,
        &RenderRequest {
            analyze: true,
            ..RenderRequest::default()
        },
    )
    .expect("render no atmo");
    assert!(no_atmo_out.physical_arrival_delay_s.is_none());
    assert!(
        no_atmo_out
            .telemetry
            .as_ref()
            .unwrap()
            .sanity
            .physical_arrival_delay_s
            .is_none()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 4. RenderRequest extensions: seed_override, variation_index, apply_jitter,
//    and write_render_plot / write_render_plot_with_options
// ---------------------------------------------------------------------------

#[test]
fn render_request_jitter_seed_override_and_write_render_plot() {
    let raw = jitter_shot_patch_json("plot_and_jitter");
    let patch: Patch = parse_patch_json(&raw).expect("parse");
    let dir = unique_temp_dir("render_plot_jitter");

    // Nominal single render (apply_jitter: false) leaves resolved_jitter_values empty.
    let nominal = render_patch(&patch, Some(raw.as_bytes()), &RenderRequest::default())
        .expect("nominal render");
    assert!(nominal.resolved_jitter_values.is_empty());
    assert_eq!(nominal.seed, 42019);

    // Jittered single render with seed_override populates resolved_jitter_values & overrides bext seed.
    let mut jittered = render_patch(
        &patch,
        Some(raw.as_bytes()),
        &RenderRequest {
            seed_override: Some(12345),
            variation_index: 2,
            apply_jitter: true,
            analyze: true,
            ..RenderRequest::default()
        },
    )
    .expect("jittered render");
    assert_eq!(jittered.seed, 12345);
    assert_eq!(jittered.resolved_jitter_values.len(), 3);
    assert_ne!(nominal.main.channels, jittered.main.channels);

    let wav_path = dir.join("jittered.wav");
    write_render_outputs(&patch, &mut jittered, &wav_path).expect("write wav");
    let info = inspect_wav_chunks(&std::fs::read(&wav_path).expect("read wav")).expect("inspect");
    assert!(
        info.bext
            .expect("bext")
            .coding_history
            .contains("seed=12345"),
        "write_render_outputs must embed effective output.seed in bext"
    );

    // write_render_plot produces valid deterministic 1024x512 RGB8 PNG.
    let plot_a = dir.join("spec_a.png");
    let plot_b = dir.join("spec_b.png");
    write_render_plot(&jittered, &plot_a).expect("write plot A");
    write_render_plot(&jittered, &plot_b).expect("write plot B");

    let bytes_a = std::fs::read(&plot_a).expect("read plot A");
    let bytes_b = std::fs::read(&plot_b).expect("read plot B");
    assert_eq!(bytes_a, bytes_b, "write_render_plot must be deterministic");

    let png_info = verify_valid_png(&bytes_a);
    assert_eq!(png_info.width, 1024);
    assert_eq!(png_info.height, 512);
    assert_eq!(png_info.bit_depth, 8);
    assert_eq!(png_info.color_type, 2); // RGB8
    assert!(png_info.idat_bytes > 100);

    // Custom dimensions via write_render_plot_with_options.
    let custom_plot = dir.join("spec_custom.png");
    let custom_opts = PlotOptions {
        width: 320,
        height: 180,
        min_db: -84.0,
        max_db: 0.0,
    };
    write_render_plot_with_options(&jittered, &custom_plot, &custom_opts).expect("custom plot");
    let custom_info = verify_valid_png(&std::fs::read(&custom_plot).expect("read custom"));
    assert_eq!(custom_info.width, 320);
    assert_eq!(custom_info.height, 180);

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 5. analyze_audio_file: 44.1 kHz reference vs 48 kHz target automatic rubato SRC,
//    MR-STFT loss, signed deltas, and valid decodable diff & single PNGs
// ---------------------------------------------------------------------------

fn generate_windowed_tone(freq_hz: f64, duration_s: f64, sr: SampleRate) -> Vec<f32> {
    let frames = (duration_s * sr.as_f64()) as usize;
    let fade = (0.015 * sr.as_f64()) as usize;
    let mut samples = Vec::with_capacity(frames);
    for i in 0..frames {
        let t = (i as f64) / sr.as_f64();
        let env = if i < fade {
            (i as f64) / (fade.max(1) as f64)
        } else if i + fade >= frames {
            ((frames - 1 - i) as f64) / (fade.max(1) as f64)
        } else {
            1.0
        };
        let s = 0.5 * env * (0.75 * sin(TAU * freq_hz * t) + 0.25 * sin(TAU * 2.0 * freq_hz * t));
        samples.push(s as f32);
    }
    samples
}

#[test]
fn analyze_audio_file_resamples_44100_reference_to_48000_target_and_writes_diff_png() {
    let dir = unique_temp_dir("analyze_src_diff");
    let target_path = dir.join("target_48k.wav");
    let ref_same_path = dir.join("ref_same_44k1.wav");
    let ref_other_path = dir.join("ref_other_44k1.wav");
    let diff_same_png = dir.join("diff_same.png");
    let diff_other_png = dir.join("diff_other.png");
    let single_png = dir.join("single.png");

    let target_48k = generate_windowed_tone(440.0, 0.5, SampleRate::HZ_48000);
    let ref_same_44k1 = generate_windowed_tone(440.0, 0.5, SampleRate::HZ_44100);
    let ref_other_44k1 = generate_windowed_tone(2200.0, 0.5, SampleRate::HZ_44100);

    let opts_48k = WavWriteOptions {
        sample_rate: SampleRate::HZ_48000,
        channels: ChannelCount::Mono,
        bit_depth: WavBitDepth::F32,
        loop_region: None,
        cue_markers: Vec::new(),
        bext: None,
    };
    let opts_44k1 = WavWriteOptions {
        sample_rate: SampleRate::HZ_44100,
        channels: ChannelCount::Mono,
        bit_depth: WavBitDepth::F32,
        loop_region: None,
        cue_markers: Vec::new(),
        bext: None,
    };

    write_wav_file(&target_path, &[target_48k.as_slice()], &opts_48k, 1).expect("write target");
    write_wav_file(&ref_same_path, &[ref_same_44k1.as_slice()], &opts_44k1, 2)
        .expect("write ref same");
    write_wav_file(&ref_other_path, &[ref_other_44k1.as_slice()], &opts_44k1, 3)
        .expect("write ref other");

    // Sanity check the input files actually differ in sample rate before calling analyze_audio_file.
    assert_eq!(
        read_audio_file(&target_path).unwrap().sample_rate,
        SampleRate::HZ_48000
    );
    assert_eq!(
        read_audio_file(&ref_same_path).unwrap().sample_rate,
        SampleRate::HZ_44100
    );

    // 1. Same tone (440 Hz + 880 Hz), 44.1 kHz reference vs 48 kHz target.
    let req_same = AnalyzeFileRequest {
        target_path: target_path.clone(),
        reference_path: Some(ref_same_path),
        plot_path: Some(diff_same_png.clone()),
        plot_options: PlotOptions {
            width: 512,
            height: 384,
            min_db: -90.0,
            max_db: 0.0,
        },
    };
    let report_same = analyze_audio_file(&req_same).expect("analyze same tone with SRC");
    assert_eq!(report_same.status, "ok");
    assert_eq!(
        report_same.output_path.as_deref(),
        Some(target_path.to_string_lossy().as_ref())
    );
    assert!(report_same.reference_diff.enabled);

    let mr_same = report_same
        .reference_diff
        .mr_stft_loss
        .expect("mr_stft_loss present");
    let mel_same = report_same
        .reference_diff
        .log_mel_distance
        .expect("log_mel_distance present");
    let env_same = report_same
        .reference_diff
        .envelope_l1_db
        .expect("envelope_l1_db present");
    assert!(report_same.reference_diff.signed_deltas.is_some());
    assert!(
        mr_same < 0.25,
        "resampled identical tone should have low MR-STFT loss, got {mr_same}"
    );
    assert!(
        mel_same < 0.30,
        "resampled identical tone should have low Log-Mel distance, got {mel_same}"
    );
    assert!(
        env_same < 1.0,
        "resampled identical tone should have low envelope L1 dB, got {env_same}"
    );

    let diff_same_bytes = std::fs::read(&diff_same_png).expect("read diff same png");
    let diff_same_info = verify_valid_png(&diff_same_bytes);
    assert_eq!(diff_same_info.width, 512);
    assert_eq!(diff_same_info.height, 384);
    assert_eq!(diff_same_info.bit_depth, 8);
    assert_eq!(diff_same_info.color_type, 2);
    assert!(diff_same_info.idat_bytes > 100);

    // 2. Contrasting tone (2200 Hz) at 44.1 kHz vs 48 kHz target (440 Hz).
    let req_other = AnalyzeFileRequest {
        target_path: target_path.clone(),
        reference_path: Some(ref_other_path),
        plot_path: Some(diff_other_png.clone()),
        plot_options: PlotOptions {
            width: 512,
            height: 384,
            min_db: -90.0,
            max_db: 0.0,
        },
    };
    let report_other = analyze_audio_file(&req_other).expect("analyze contrasting tone");
    assert!(report_other.reference_diff.enabled);
    let mr_other = report_other
        .reference_diff
        .mr_stft_loss
        .expect("mr_stft_loss present");
    assert!(
        mr_other > mr_same + 0.5,
        "contrasting tone MR-STFT loss ({mr_other}) must greatly exceed same-tone loss ({mr_same})"
    );
    let diff_other_bytes = std::fs::read(&diff_other_png).expect("read diff other png");
    let diff_other_info = verify_valid_png(&diff_other_bytes);
    assert_eq!(diff_other_info.width, 512);
    assert_eq!(diff_other_info.height, 384);
    assert_ne!(
        diff_same_bytes, diff_other_bytes,
        "diff spectrogram PNG must visibly reflect spectral differences"
    );

    // 3. Single-file analysis (no reference) + single waveform/spectrogram PNG.
    let req_single = AnalyzeFileRequest {
        target_path: target_path.clone(),
        reference_path: None,
        plot_path: Some(single_png.clone()),
        plot_options: PlotOptions {
            width: 400,
            height: 240,
            min_db: -90.0,
            max_db: 0.0,
        },
    };
    let report_single = analyze_audio_file(&req_single).expect("analyze single");
    assert_eq!(report_single.status, "ok");
    assert!(!report_single.reference_diff.enabled);
    let single_info = verify_valid_png(&std::fs::read(&single_png).expect("read single png"));
    assert_eq!(single_info.width, 400);
    assert_eq!(single_info.height, 240);
    assert!(single_info.idat_bytes > 100);

    // 4. Missing target path returns Exit Code 1 (IoOrRuntime).
    let missing_req = AnalyzeFileRequest::new(dir.join("does_not_exist.wav"));
    let err_missing = analyze_audio_file(&missing_req).unwrap_err();
    assert_eq!(err_missing.exit_code(), ExitStatusCode::IoOrRuntime);

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 6. Calibrated `PressurePa -> LineDbfs` stem conversion, attenuate-only peak
//    headroom guard, smooth stem tail fade-out, `LineDbfs` passthrough, and
//    per-stem peak cue markers
// ---------------------------------------------------------------------------

fn buffer_peak_sample_and_abs(channels: &[Vec<f32>]) -> (usize, f64) {
    let frames = channels.first().map_or(0, Vec::len);
    let mut peak_idx = 0usize;
    let mut peak_abs = 0.0f64;
    for i in 0..frames {
        let mut frame_max = 0.0f64;
        for ch in channels {
            let v = ch[i] as f64;
            if v.is_finite() {
                let mag = fabs(v);
                if mag > frame_max {
                    frame_max = mag;
                }
            }
        }
        if frame_max > peak_abs {
            peak_abs = frame_max;
            peak_idx = i;
        }
    }
    (peak_idx, peak_abs)
}

fn segment_rms_lin(channels: &[Vec<f32>], start: usize, end: usize) -> f64 {
    let count = end.saturating_sub(start) * channels.len();
    if count == 0 {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for ch in channels {
        for &s in &ch[start..end] {
            let v = s as f64;
            sum_sq += v * v;
        }
    }
    sqrt(sum_sq / (count as f64))
}

fn peak_windowed_rms_lin(channels: &[Vec<f32>], start: usize, end: usize, win_len: usize) -> f64 {
    let total = end.saturating_sub(start);
    if channels.is_empty() || total == 0 {
        return 0.0;
    }
    let w = win_len.max(1).min(total);
    let ch_count = channels.len() as f64;
    let frame_energy = |idx: usize| -> f64 {
        let mut e = 0.0f64;
        for ch in channels {
            let v = ch[idx] as f64;
            e += v * v;
        }
        e / ch_count
    };

    let mut sum = 0.0f64;
    for i in start..(start + w) {
        sum += frame_energy(i);
    }
    let mut best = sum;
    for i in (start + w)..end {
        sum += frame_energy(i) - frame_energy(i - w);
        if sum > best {
            best = sum;
        }
    }
    sqrt((best / (w as f64)).max(0.0))
}

#[test]
fn assault_rifle_556_downrange_stems_are_calibrated_unclipped_and_preserve_blast_dominance() {
    let preset_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../presets/assault_rifle_556_downrange.physfx.json");
    let raw = std::fs::read_to_string(&preset_path).expect("read assault_rifle_556_downrange");
    let patch: Patch = parse_patch_json(&raw).expect("parse assault_rifle_556_downrange");

    let req = RenderRequest {
        stems: vec!["dry".to_string(), "mech".to_string(), "tail".to_string()],
        analyze: true,
        ..RenderRequest::default()
    };
    let mut rendered =
        render_patch(&patch, Some(raw.as_bytes()), &req).expect("render assault rifle preset");

    let dir = unique_temp_dir("rifle_stems_cal");
    let main_path = dir.join("rifle.wav");
    let written = write_render_outputs(&patch, &mut rendered, &main_path).expect("write wavs");

    let main_decoded = read_audio_file(&written.main_path).expect("decode main wav");
    let sr_f64 = main_decoded.sample_rate.as_f64();

    let mut stem_cue_offsets = BTreeMap::new();
    for stem_name in ["dry", "mech", "tail"] {
        let stem_path = written
            .stem_paths
            .get(stem_name)
            .expect("expected exported stem path");
        let decoded = read_audio_file(stem_path).expect("decode stem wav");
        assert_eq!(
            decoded.frames(),
            main_decoded.frames(),
            "stem `{stem_name}` must stay frame-aligned with main"
        );

        // Zero NaN/Inf, non-silent, and zero clipped samples (`max_abs <= 0.90`, <= -0.9 dBFS).
        for ch in &decoded.planes {
            for &s in ch {
                assert!(
                    s.is_finite(),
                    "stem `{stem_name}` contains non-finite sample"
                );
            }
        }
        let (_, max_abs) = buffer_peak_sample_and_abs(&decoded.planes);
        assert!(
            max_abs >= 1.0e-5,
            "stem `{stem_name}` unexpectedly silent (max_abs={max_abs})"
        );
        assert!(
            max_abs <= 0.90,
            "stem `{stem_name}` clipped or exceeded -0.9 dBFS ceiling (max_abs={max_abs})"
        );

        // Also confirm via `physfx_analysis::analyze_buffer` sanity report.
        let slices = decoded.as_slices();
        let report = analyze_buffer(&slices, decoded.sample_rate, &AnalyzeOptions::default())
            .expect("analyze stem");
        assert!(!report.sanity.has_nan_or_inf, "stem `{stem_name}` NaN/Inf");
        assert!(!report.sanity.is_silent, "stem `{stem_name}` silent");
        assert_eq!(
            report.sanity.clipped_samples, 0,
            "stem `{stem_name}` must have 0 clipped samples"
        );

        // Smooth half-cosine tail fade-out ends cleanly at zero (no click on trim boundary).
        for (ch_idx, ch) in decoded.planes.iter().enumerate() {
            let last = *ch.last().expect("non-empty channel");
            assert!(
                fabs(last as f64) < 1.0e-4,
                "stem `{stem_name}` ch {ch_idx} tail did not fade smoothly to 0 (last={last})"
            );
        }

        // Stem WAV `cue ` peak marker matches the stem's own peak sample offset.
        let wav_bytes = std::fs::read(stem_path).expect("read stem wav bytes");
        let wav_info = inspect_wav_chunks(&wav_bytes).expect("inspect stem wav chunks");
        assert_eq!(wav_info.cue_points.len(), 1);
        assert_eq!(wav_info.labels.len(), 1);
        assert_eq!(wav_info.labels[0].label, "peak");
        let (expected_stem_peak_idx, _) =
            buffer_peak_sample_and_abs(rendered.stems.get(stem_name).expect("rendered stem"));
        assert_eq!(
            wav_info.cue_points[0].sample_offset, expected_stem_peak_idx as u32,
            "stem `{stem_name}` cue marker should point to its own peak sample"
        );
        stem_cue_offsets.insert(stem_name, wav_info.cue_points[0].sample_offset);
    }

    // Verify `dry` preserves true blast + N-wave transient dominance over the late tail:
    // peak RMS in 0..150 ms must exceed late tail RMS (> 500 ms) by at least +15 dB.
    let dry_decoded =
        read_audio_file(written.stem_paths.get("dry").unwrap()).expect("decode dry wav");
    let early_end = ((0.150 * sr_f64) as usize).min(dry_decoded.frames());
    let late_start = (0.500 * sr_f64) as usize;
    assert!(
        dry_decoded.frames() > late_start + 480,
        "expected dry stem duration > 510 ms, got {} frames",
        dry_decoded.frames()
    );

    let win_10ms = (0.010 * sr_f64) as usize;
    let early_peak_rms = peak_windowed_rms_lin(&dry_decoded.planes, 0, early_end, win_10ms);
    let late_tail_rms = segment_rms_lin(&dry_decoded.planes, late_start, dry_decoded.frames());
    let dominance_db = lin_to_db(early_peak_rms) - lin_to_db(late_tail_rms);
    assert!(
        dominance_db >= 15.0,
        "dry blast/N-wave peak RMS (0..150 ms: {:.2} dBFS) must exceed late tail (> 500 ms: {:.2} dBFS) by >= +15 dB, got {dominance_db:.2} dB",
        lin_to_db(early_peak_rms),
        lin_to_db(late_tail_rms)
    );

    // Overall 0..150 ms segment RMS should also strongly dominate late tail RMS.
    let early_seg_rms = segment_rms_lin(&dry_decoded.planes, 0, early_end);
    let seg_dominance_db = lin_to_db(early_seg_rms) - lin_to_db(late_tail_rms);
    assert!(
        seg_dominance_db >= 15.0,
        "dry 0..150 ms segment RMS ({:.2} dBFS) should exceed late tail (> 500 ms: {:.2} dBFS) by >= +15 dB, got {seg_dominance_db:.2} dB",
        lin_to_db(early_seg_rms),
        lin_to_db(late_tail_rms)
    );

    // Distinct stems have genuinely distinct peak offsets (e.g. `mech` peaks at bolt return/strike,
    // while `dry` peaks at downrange N-wave / blast arrival).
    assert_ne!(
        stem_cue_offsets.get("dry"),
        stem_cue_offsets.get("mech"),
        "dry and mech stems should carry their own distinct peak cue offsets"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stem_calibration_attenuate_only_preserves_quiet_pressure_and_line_dbfs_stems() {
    // Patch with:
    // - `osc_quiet`: 10 Pa PressurePa (< ceiling_lin * ref_pa = 0.891 * 200 = 178.25 Pa) -> exact 10/200 = 0.05 (NO boost!)
    // - `osc_loud`: 1000 Pa PressurePa (> ceiling_lin * ref_pa) -> attenuated cleanly to ceiling_lin (~0.89125)
    // - `a_unused_master`: GameFeelMaster at 100 dB SPL (must NOT override `z_main_master` feeding `main`!)
    // - `z_main_master`: GameFeelMaster at 140 dB SPL (ref_pa = 200 Pa) feeding `main` AND `line_stem` (`LineDbfs`)
    let raw = json!({
        "schema_version": "2.0",
        "meta": {
            "name": "stem_domain_calibration_test",
            "category": "test",
            "description": "Verifies quiet PressurePa calibration, loud headroom guard, LineDbfs passthrough, and master selection"
        },
        "render": {
            "sample_rate": 48000,
            "channels": 2,
            "bit_depth": "pcm24",
            "duration_s": 0.10,
            "seed": 17,
            "post_process": {
                "trim_leading_silence": false,
                "auto_trim_tail_db": null,
                "tail_fade_out_ms": 10.0,
                "normalize": null
            }
        },
        "nodes": {
            "osc_quiet": {
                "type": "utility.Oscillator",
                "config": { "waveform": "Sine", "oversample_factor": 1 },
                "params": { "freq_hz": 400.0, "amplitude_pa": 10.0 }
            },
            "osc_loud": {
                "type": "utility.Oscillator",
                "config": { "waveform": "Sine", "oversample_factor": 1 },
                "params": { "freq_hz": 400.0, "amplitude_pa": 1000.0 }
            },
            "a_unused_master": {
                "type": "GameFeelMaster",
                "config": { "oversample_factor": 1, "lookahead_ms": 1.0 },
                "params": { "mic_sensitivity_spl_db": 100.0, "true_peak_dbtp": -1.0 }
            },
            "z_main_master": {
                "type": "GameFeelMaster",
                "config": { "oversample_factor": 1, "lookahead_ms": 1.0 },
                "params": {
                    "mic_sensitivity_spl_db": 140.0,
                    "mic_overload": 0.0,
                    "transient_attack": 0.0,
                    "sub_punch_db": 0.0,
                    "true_peak_dbtp": -1.0
                }
            }
        },
        "connections": [
            { "from": "osc_quiet.out", "to": "a_unused_master.in", "gain_db": 0.0 },
            { "from": "osc_loud.out", "to": "z_main_master.in", "gain_db": 0.0 }
        ],
        "outputs": {
            "main": "z_main_master.out",
            "quiet_pa": "osc_quiet.out",
            "loud_pa": "osc_loud.out",
            "line_stem": "z_main_master.out",
            "alt_line_stem": "a_unused_master.out"
        }
    })
    .to_string();

    let patch: Patch = parse_patch_json(&raw).expect("parse stem calibration patch");
    let req = RenderRequest {
        stems: vec![
            "quiet_pa".to_string(),
            "loud_pa".to_string(),
            "line_stem".to_string(),
            "alt_line_stem".to_string(),
        ],
        ..RenderRequest::default()
    };
    let rendered = render_patch(&patch, Some(raw.as_bytes()), &req).expect("render");

    let ref_pa = spl_to_pa(140.0); // 200.0 Pa from `z_main_master`
    let ceiling_lin = db_to_lin(-1.0); // default -1.0 dBFS ceiling (~0.89125)

    // 1. Quiet `PressurePa` stem is scaled by exact `1 / ref_pa` (10 / 200 = 0.05), NEVER boosted!
    let quiet_buf = rendered.stems.get("quiet_pa").expect("quiet_pa stem");
    let (_, quiet_peak) = buffer_peak_sample_and_abs(quiet_buf);
    let expected_quiet_peak = 10.0 / ref_pa;
    assert!(
        (quiet_peak - expected_quiet_peak).abs() < 5.0e-4,
        "quiet PressurePa stem must scale by 1/ref_pa ({expected_quiet_peak:.5}) without boosting, got {quiet_peak:.5}"
    );
    assert!(
        quiet_peak < 0.1,
        "quiet PressurePa stem must NOT be boosted toward 0 dBFS, got {quiet_peak}"
    );
    assert!(
        fabs(*quiet_buf[0].last().unwrap() as f64) < 1.0e-6,
        "quiet_pa stem must receive smooth tail fade-out"
    );

    // 2. Loud `PressurePa` stem is attenuated cleanly to `ceiling_lin` (~0.89125), 0 clipping.
    let loud_buf = rendered.stems.get("loud_pa").expect("loud_pa stem");
    let (_, loud_peak) = buffer_peak_sample_and_abs(loud_buf);
    assert!(
        (loud_peak - ceiling_lin).abs() < 5.0e-4,
        "loud PressurePa stem should be peak-guarded to ceiling_lin ({ceiling_lin:.5}), got {loud_peak:.5}"
    );
    assert!(loud_peak <= 0.90);
    assert!(
        fabs(*loud_buf[0].last().unwrap() as f64) < 1.0e-6,
        "loud_pa stem must receive smooth tail fade-out"
    );

    // 3. `LineDbfs` stem outputs are NOT double-scaled by `1 / ref_pa`!
    //    With `normalize: None` and matching stereo channels, `line_stem` (`z_main_master.out`)
    //    must match `main` (`z_main_master.out`) identically!
    let line_buf = rendered.stems.get("line_stem").expect("line_stem");
    assert_eq!(
        line_buf, &rendered.main.channels,
        "LineDbfs stem must not be double-scaled by 1/ref_pa and must match main (trim + tail fade)"
    );
    let (_, line_peak) = buffer_peak_sample_and_abs(line_buf);
    assert!(
        line_peak > 0.5 && line_peak <= 0.95,
        "LineDbfs stem should remain at full line level (not attenuated by 1/200), got {line_peak}"
    );

    // Secondary `LineDbfs` output (`a_unused_master.out`) is also untouched by `1 / ref_pa`.
    let alt_line_buf = rendered.stems.get("alt_line_stem").expect("alt_line_stem");
    let (_, alt_line_peak) = buffer_peak_sample_and_abs(alt_line_buf);
    assert!(
        alt_line_peak > 0.5 && alt_line_peak <= 0.95,
        "alt LineDbfs stem should remain at full line level, got {alt_line_peak}"
    );

    // 4. Patch with NO `GameFeelMaster` falls back to default 140.0 dB SPL (ref_pa = 200.0 Pa),
    //    and respects explicit `normalize.true_peak_ceiling_dbtp` for the headroom guard.
    let no_master_raw = json!({
        "schema_version": "2.0",
        "meta": { "name": "no_master_stem_cal", "category": "test" },
        "render": {
            "sample_rate": 48000,
            "channels": 1,
            "duration_s": 0.05,
            "seed": 3,
            "post_process": {
                "trim_leading_silence": false,
                "auto_trim_tail_db": null,
                "tail_fade_out_ms": 5.0,
                "normalize": {
                    "mode": "peak_dbtp",
                    "target_dbfs": -3.0,
                    "true_peak_ceiling_dbtp": -3.0
                }
            }
        },
        "nodes": {
            "osc_quiet": {
                "type": "utility.Oscillator",
                "config": { "waveform": "Sine", "oversample_factor": 1 },
                "params": { "freq_hz": 400.0, "amplitude_pa": 20.0 }
            },
            "osc_loud": {
                "type": "utility.Oscillator",
                "config": { "waveform": "Sine", "oversample_factor": 1 },
                "params": { "freq_hz": 400.0, "amplitude_pa": 2000.0 }
            }
        },
        "connections": [],
        "outputs": {
            "main": "osc_quiet.out",
            "quiet": "osc_quiet.out",
            "loud": "osc_loud.out"
        }
    })
    .to_string();
    let no_master_patch: Patch = parse_patch_json(&no_master_raw).expect("parse no_master");
    let no_master_out = render_patch(
        &no_master_patch,
        None,
        &RenderRequest {
            stems: vec!["quiet".to_string(), "loud".to_string()],
            ..RenderRequest::default()
        },
    )
    .expect("render no_master");

    let (_, nm_quiet_peak) = buffer_peak_sample_and_abs(no_master_out.stems.get("quiet").unwrap());
    let expected_nm_quiet = 20.0 / spl_to_pa(140.0); // 0.10
    assert!(
        (nm_quiet_peak - expected_nm_quiet).abs() < 5.0e-4,
        "without GameFeelMaster, quiet PressurePa stem should default to 140 dB SPL ({expected_nm_quiet:.5}), got {nm_quiet_peak:.5}"
    );
    let (_, nm_loud_peak) = buffer_peak_sample_and_abs(no_master_out.stems.get("loud").unwrap());
    let expected_nm_ceiling = db_to_lin(-3.0);
    assert!(
        (nm_loud_peak - expected_nm_ceiling).abs() < 5.0e-4,
        "loud PressurePa stem should respect post_process true_peak_ceiling_dbtp=-3.0 ({expected_nm_ceiling:.5}), got {nm_loud_peak:.5}"
    );

    // 5. Fallback to first `GameFeelMaster` in `BTreeMap` order when `main` is not a `GameFeelMaster`.
    let fallback_master_raw = json!({
        "schema_version": "2.0",
        "meta": { "name": "fallback_master_order", "category": "test" },
        "render": {
            "sample_rate": 48000,
            "channels": 1,
            "duration_s": 0.05,
            "seed": 5
        },
        "nodes": {
            "osc": {
                "type": "utility.Oscillator",
                "config": { "waveform": "Sine", "oversample_factor": 1 },
                "params": { "freq_hz": 400.0, "amplitude_pa": 10.0 }
            },
            "a_first_master": {
                "type": "GameFeelMaster",
                "config": { "oversample_factor": 1, "lookahead_ms": 1.0 },
                "params": { "mic_sensitivity_spl_db": 120.0 }
            },
            "z_second_master": {
                "type": "GameFeelMaster",
                "config": { "oversample_factor": 1, "lookahead_ms": 1.0 },
                "params": { "mic_sensitivity_spl_db": 160.0 }
            }
        },
        "connections": [
            { "from": "osc.out", "to": "a_first_master.in" },
            { "from": "osc.out", "to": "z_second_master.in" }
        ],
        "outputs": {
            "main": "osc.out",
            "osc_stem": "osc.out"
        }
    })
    .to_string();
    let fb_patch: Patch = parse_patch_json(&fallback_master_raw).expect("parse fallback");
    let fb_out = render_patch(
        &fb_patch,
        None,
        &RenderRequest {
            stems: vec!["osc_stem".to_string()],
            ..RenderRequest::default()
        },
    )
    .expect("render fallback");
    let (_, fb_peak) = buffer_peak_sample_and_abs(fb_out.stems.get("osc_stem").unwrap());
    let expected_fb_peak = 10.0 / spl_to_pa(120.0); // 10 / 20 = 0.50
    assert!(
        (fb_peak - expected_fb_peak).abs() < 5.0e-4,
        "when main is not a GameFeelMaster, must pick first GameFeelMaster in BTreeMap order ({expected_fb_peak:.5}), got {fb_peak:.5}"
    );
}
