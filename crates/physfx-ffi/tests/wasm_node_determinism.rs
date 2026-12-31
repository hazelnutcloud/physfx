//! Cross-ISA determinism verification: executes the real compiled `wasm32-unknown-unknown`
//! `physfx_ffi.wasm` binary inside Node.js (`WebAssembly.instantiate`) and asserts
//! **100% bit-identical IEEE-754 PCM output** compared to native x86_64 Rust `CompiledGraph`!

use std::path::PathBuf;
use std::process::Command;

use physfx_core::signal::AudioSlice;
use physfx_graph::{CompileOptions, CompiledGraph, default_registry, parse_patch_json};

fn fnv1a_f32_bits(samples: &[f32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &s in samples {
        for b in s.to_bits().to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

fn crate_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn workspace_root() -> PathBuf {
    crate_root()
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn find_wasm_artifact() -> Option<PathBuf> {
    let root = workspace_root();
    let mut candidates = vec![
        root.join("target/wasm32-unknown-unknown/debug/physfx_ffi.wasm"),
        root.join("target/wasm32-unknown-unknown/release/physfx_ffi.wasm"),
    ];
    if let Ok(target_dir) = std::env::var("CARGO_TARGET_DIR") {
        let td = PathBuf::from(target_dir);
        candidates.push(td.join("wasm32-unknown-unknown/debug/physfx_ffi.wasm"));
        candidates.push(td.join("wasm32-unknown-unknown/release/physfx_ffi.wasm"));
    }
    candidates.into_iter().find(|p| p.is_file())
}

#[test]
fn wasm32_node_execution_is_bit_identical_to_native_rust() {
    let require_wasm = std::env::var_os("PHYSFX_REQUIRE_WASM_TEST").is_some();
    let Some(wasm_path) = find_wasm_artifact() else {
        if require_wasm {
            panic!(
                "missing target/wasm32-unknown-unknown/debug/physfx_ffi.wasm; run `cargo build -p physfx-ffi --target wasm32-unknown-unknown` first"
            );
        }
        eprintln!(
            "skipping wasm32 Node.js bit-identity check (run `cargo build -p physfx-ffi --target wasm32-unknown-unknown` to enable)"
        );
        return;
    };
    let harness_mjs = crate_root().join("tests/wasm_harness.mjs");
    let patch_path = workspace_root().join("presets/assault_rifle_556_downrange.physfx.json");

    let node_out = match Command::new("node")
        .arg(&harness_mjs)
        .arg(&wasm_path)
        .arg(&patch_path)
        .output()
    {
        Ok(out) => out,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound && !require_wasm => {
            eprintln!("skipping wasm32 Node.js bit-identity check (`node` not found in PATH)");
            return;
        }
        Err(err) => panic!("failed to invoke `node` to execute physfx_ffi.wasm: {err}"),
    };
    assert!(
        node_out.status.success(),
        "Node.js WASM harness failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&node_out.stdout),
        String::from_utf8_lossy(&node_out.stderr)
    );

    // Compute exact reference bit-hash natively on host ISA.
    let patch_text = std::fs::read_to_string(&patch_path).expect("read preset");
    let patch = parse_patch_json(&patch_text).expect("parse preset");
    let mut ref_graph =
        CompiledGraph::compile_with_options(&patch, &default_registry(), &CompileOptions::default())
            .expect("compile preset");

    let mut ref_pcm = vec![0.0f32; 1024 * 2];
    for b in 0..16 {
        ref_graph.process_block(64).unwrap();
        let AudioSlice::Stereo(l, r) = ref_graph.main_output() else {
            panic!("expected stereo");
        };
        for i in 0..64 {
            ref_pcm[(b * 64 + i) * 2] = l[i];
            ref_pcm[(b * 64 + i) * 2 + 1] = r[i];
        }
    }
    let expected_hash = fnv1a_f32_bits(&ref_pcm);
    let expected_line = format!(
        "HASH={expected_hash:016x} PDC={} SR=48000 CH=2",
        ref_graph.total_pdc_latency_samples()
    );
    let actual_line = String::from_utf8_lossy(&node_out.stdout).trim().to_string();
    assert_eq!(
        actual_line, expected_line,
        "WebAssembly (wasm32) PCM output diverged from native x86_64 Rust!"
    );
}

#[test]
fn wasm32_firearm_blast_and_subsonic_nwave_bit_identical_to_native_rust() {
    let require_wasm = std::env::var_os("PHYSFX_REQUIRE_WASM_TEST").is_some();
    let Some(wasm_path) = find_wasm_artifact() else {
        if require_wasm {
            panic!(
                "missing target/wasm32-unknown-unknown/{{debug,release}}/physfx_ffi.wasm; run `cargo build -p physfx-ffi --target wasm32-unknown-unknown` first"
            );
        }
        eprintln!("skipping wasm32 FirearmBlast bit-identity check");
        return;
    };
    let harness_mjs = crate_root().join("tests/wasm_harness.mjs");

    let patch_text = r#"{
      "schema_version": "2.0",
      "meta": { "name": "wasm_firearm_determinism", "category": "weapon.gunshot" },
      "render": { "sample_rate": 48000, "channels": 2, "bit_depth": "pcm24", "duration_s": 0.5, "seed": 99123 },
      "macros": {
        "cinematic_punch": { "default": 0.55, "min": 0.0, "max": 1.0 }
      },
      "events": [
        { "id": "shot1", "time_s": 0.001, "target": "muzzle_blast", "velocity": 1.0, "tag": 0 },
        { "id": "sub_flyby", "time_s": 0.001, "target": "passby", "velocity": 1.0, "tag": 0 },
        { "id": "shot2", "time_s": 0.008, "target": "muzzle_blast", "velocity": 0.95, "tag": 0 },
        { "id": "purge_o2", "time_s": 0.012, "target": "muzzle_blast", "velocity": 0.0, "tag": 1 },
        { "id": "shot3_frp", "time_s": 0.014, "target": "muzzle_blast", "velocity": 1.0, "tag": 0 }
      ],
      "nodes": {
        "muzzle_blast": {
          "type": "FirearmBlast",
          "config": { "caliber_mm": 5.56, "baffle_count": 7 },
          "params": {
            "barrel_length_m": 0.368,
            "muzzle_pressure_mpa": 68.0,
            "muzzle_device": 2.0,
            "azimuth_deg": 170.0,
            "suppressor_damping": 0.78,
            "frp_intensity": 0.80,
            "port_pop_mix": 0.60,
            "bore_resonance_mix": 0.70,
            "gas_turbulence": 0.90,
            "shot_variance": 0.08
          }
        },
        "passby": {
          "type": "BallisticNWave",
          "config": { "caliber_mm": 5.56, "projectile_length_mm": 23.0 },
          "params": {
            "mach_number": 0.89,
            "miss_distance_m": 2.0,
            "downrange_distance_m": 3.0,
            "ambient_temp_c": 20.0,
            "wake_mix": 0.50
          }
        },
        "pan": {
          "type": "SpatialPanner",
          "config": { "enable_itd": true },
          "params": { "azimuth_deg": 0.0, "width": 1.0 }
        },
        "master": {
          "type": "GameFeelMaster",
          "config": { "oversample_factor": 4, "lookahead_ms": 2.0 },
          "params": {
            "mic_sensitivity_spl_db": 140.0,
            "mic_overload": 0.35,
            "sub_punch_db": "4.0 * macros.cinematic_punch",
            "true_peak_dbtp": -1.0
          }
        }
      },
      "connections": [
        { "from": "muzzle_blast.out", "to": "pan.in", "gain_db": 0.0 },
        { "from": "passby.out", "to": "pan.in", "gain_db": 0.0 },
        { "from": "pan.out", "to": "master.in", "gain_db": 0.0 }
      ],
      "outputs": { "main": "master.out" }
    }"#;

    let tmp_patch = std::env::temp_dir().join(format!(
        "physfx_wasm_firearm_det_{}.physfx.json",
        std::process::id()
    ));
    std::fs::write(&tmp_patch, patch_text).expect("write temp firearm patch");

    let node_out = Command::new("node")
        .arg(&harness_mjs)
        .arg(&wasm_path)
        .arg(&tmp_patch)
        .output();
    let _ = std::fs::remove_file(&tmp_patch);

    let node_out = match node_out {
        Ok(out) => out,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound && !require_wasm => {
            eprintln!("skipping wasm32 FirearmBlast bit-identity check (`node` not found)");
            return;
        }
        Err(err) => panic!("failed to invoke `node` to execute physfx_ffi.wasm: {err}"),
    };
    assert!(
        node_out.status.success(),
        "Node.js WASM harness failed on FirearmBlast patch:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&node_out.stdout),
        String::from_utf8_lossy(&node_out.stderr)
    );

    let patch = parse_patch_json(patch_text).expect("parse firearm patch");
    let mut ref_graph =
        CompiledGraph::compile_with_options(&patch, &default_registry(), &CompileOptions::default())
            .expect("compile firearm patch");

    let mut ref_pcm = vec![0.0f32; 1024 * 2];
    for b in 0..16 {
        ref_graph.process_block(64).unwrap();
        let AudioSlice::Stereo(l, r) = ref_graph.main_output() else {
            panic!("expected stereo");
        };
        for i in 0..64 {
            ref_pcm[(b * 64 + i) * 2] = l[i];
            ref_pcm[(b * 64 + i) * 2 + 1] = r[i];
        }
    }
    let expected_hash = fnv1a_f32_bits(&ref_pcm);
    let expected_line = format!(
        "HASH={expected_hash:016x} PDC={} SR=48000 CH=2",
        ref_graph.total_pdc_latency_samples()
    );
    let actual_line = String::from_utf8_lossy(&node_out.stdout).trim().to_string();
    assert_eq!(
        actual_line, expected_line,
        "WebAssembly (wasm32) FirearmBlast + subsonic BallisticNWave PCM diverged from native x86_64 Rust!"
    );
}
