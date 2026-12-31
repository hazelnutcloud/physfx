//! Contract, determinism, error-code, and multi-format tests for `physfx-ffi` C-ABI
//! (and `WasmPhysfxGraph` when `--features wasm` is enabled).

use std::collections::BTreeMap;
use std::ffi::CStr;

use physfx_core::signal::AudioSlice;
use physfx_ffi::*;
use physfx_graph::{CompileOptions, CompiledGraph, default_registry, parse_patch_json};

fn last_err_str() -> String {
    let ptr = physfx_last_error_message();
    assert!(!ptr.is_null());
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

#[test]
fn c_abi_matches_compiled_graph_bit_for_bit_across_chunk_sizes_and_resets() {
    let patch_json = include_str!("../../../presets/phase1_gunshot_core.physfx.json");
    let patch = parse_patch_json(patch_json).unwrap();
    let reg = default_registry();

    // Reference direct Rust CompiledGraph render (2048 stereo frames).
    let mut ref_graph =
        CompiledGraph::compile_with_options(&patch, &reg, &CompileOptions::default()).unwrap();
    let total_frames = 2048usize;
    let mut ref_interleaved = vec![0.0f32; total_frames * 2];
    let mut pos = 0usize;
    while pos < total_frames {
        let n = 64.min(total_frames - pos);
        ref_graph.process_block(n).unwrap();
        let AudioSlice::Stereo(l, r) = ref_graph.main_output() else {
            panic!("expected stereo main");
        };
        for i in 0..n {
            ref_interleaved[(pos + i) * 2] = l[i];
            ref_interleaved[(pos + i) * 2 + 1] = r[i];
        }
        pos += n;
    }

    // C-ABI render in 128-frame AudioWorklet chunks via `physfx_graph_render_interleaved`.
    let mut graph: *mut PhysfxGraph = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            physfx_graph_create(
                patch_json.as_ptr(),
                patch_json.len(),
                std::ptr::null(),
                &mut graph,
            )
        },
        0
    );
    assert_eq!(physfx_abi_version(), 2);
    assert_eq!(unsafe { physfx_graph_sample_rate(graph) }, 48_000);
    assert_eq!(unsafe { physfx_graph_channels(graph) }, 2);
    assert_eq!(
        unsafe { physfx_graph_pdc_latency_samples(graph) },
        ref_graph.total_pdc_latency_samples() as u32
    );

    let mut ffi_interleaved = vec![0.0f32; total_frames * 2];
    for chunk_start in (0..total_frames).step_by(128) {
        let ptr = unsafe { ffi_interleaved.as_mut_ptr().add(chunk_start * 2) };
        assert_eq!(
            unsafe { physfx_graph_render_interleaved(graph, ptr, 2, 128) },
            0
        );
    }

    // Bit-identical IEEE-754 float match!
    for (i, (&a, &b)) in ref_interleaved.iter().zip(ffi_interleaved.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "bit mismatch at interleaved sample {i}: rust={a} vs ffi={b}"
        );
    }
    assert_eq!(
        unsafe { physfx_graph_sample_cursor(graph) },
        total_frames as u64
    );

    // Reset + render planar in 256-frame middleware chunks must also match bit-for-bit!
    assert_eq!(unsafe { physfx_graph_reset(graph) }, 0);
    assert_eq!(unsafe { physfx_graph_sample_cursor(graph) }, 0);
    let mut planar_l = vec![0.0f32; total_frames];
    let mut planar_r = vec![0.0f32; total_frames];
    for chunk_start in (0..total_frames).step_by(256) {
        assert_eq!(
            unsafe {
                physfx_graph_render_planar(
                    graph,
                    planar_l.as_mut_ptr().add(chunk_start),
                    planar_r.as_mut_ptr().add(chunk_start),
                    256,
                )
            },
            0
        );
    }
    for i in 0..total_frames {
        assert_eq!(planar_l[i].to_bits(), ref_interleaved[i * 2].to_bits());
        assert_eq!(planar_r[i].to_bits(), ref_interleaved[i * 2 + 1].to_bits());
    }

    unsafe { physfx_graph_destroy(graph) };
}

#[test]
fn c_abi_sample_rate_override_toml_live_events_and_error_matrix() {
    let toml_patch = r#"
schema_version = "2.0"

[meta]
name = "ffi_toml_test"
category = "test"

[render]
sample_rate = 48000
channels = 1
duration_s = 0.2
seed = 9

[macros.amp]
default = 5.0
min = 0.5
max = 20.0

[nodes.blast]
type = "FriedlanderBlast"
config = { mode = "Parametric" }
params = { peak_pressure_kpa = "macros.amp", positive_phase_ms = 1.2, decay_alpha = 1.5 }

[nodes.master]
type = "GameFeelMaster"
config = { oversample_factor = 2, lookahead_ms = 1.0 }
params = { mic_sensitivity_spl_db = 160.0, true_peak_dbtp = -1.0 }

[[connections]]
from = "blast.out"
to = "master.in"

[outputs]
main = "master.out"
"#;

    let mut graph: *mut PhysfxGraph = std::ptr::null_mut();
    let status = unsafe {
        physfx_graph_create_ex(
            toml_patch.as_ptr(),
            toml_patch.len(),
            44_100, // sample_rate_override
            64,
            777, // seed_override
            1,   // has_seed_override
            0,
            0,
            PHYSFX_FORMAT_TOML,
            &mut graph,
        )
    };
    assert_eq!(status, 0, "err={}", last_err_str());
    assert_eq!(unsafe { physfx_graph_sample_rate(graph) }, 44_100);

    // No events scheduled yet -> first 256 samples are silent.
    let mut silent_buf = [0.0f32; 256];
    assert_eq!(
        unsafe { physfx_graph_render_interleaved(graph, silent_buf.as_mut_ptr(), 1, 256) },
        0
    );
    assert!(silent_buf.iter().all(|&x| x == 0.0));

    // Trigger live event on `blast` and verify non-silent acoustic output after PDC latency!
    let mut blast_idx = 0u32;
    assert_eq!(
        unsafe { physfx_graph_node_index(graph, c"blast".as_ptr(), &mut blast_idx) },
        0
    );
    assert_eq!(
        unsafe { physfx_graph_trigger_event(graph, blast_idx, 10, 1.0, 1) },
        0
    );
    let mut live_buf = [0.0f32; 512];
    assert_eq!(
        unsafe { physfx_graph_render_interleaved(graph, live_buf.as_mut_ptr(), 1, 512) },
        0
    );
    let peak = live_buf.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
    assert!(peak > 0.01, "expected live triggered blast audio, peak={peak}");

    // Null pointers & invalid args return PhysfxStatus::ErrorInvalidArg (2) with clear message.
    assert_eq!(
        unsafe { physfx_graph_process_block(std::ptr::null_mut(), 64) },
        PhysfxStatus::ErrorInvalidArg.as_i32()
    );
    assert_eq!(physfx_last_error_code(), 2);
    assert!(!last_err_str().is_empty());

    // Schema error -> PhysfxStatus::ErrorSchema (3).
    let bad_json = b"{ \"schema_version\": \"9.9\" }";
    let mut bad_g: *mut PhysfxGraph = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            physfx_graph_create(bad_json.as_ptr(), bad_json.len(), std::ptr::null(), &mut bad_g)
        },
        PhysfxStatus::ErrorSchema.as_i32()
    );
    assert!(bad_g.is_null());

    // Topology error (cycle) -> PhysfxStatus::ErrorTopology (4).
    let cycle_json = br#"{
      "schema_version": "2.0",
      "meta": { "name": "cyc", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.1 },
      "nodes": {
        "a": { "type": "utility.Filter", "config": { "filter_type": "LowPass", "slope_db_oct": 12 } },
        "b": { "type": "utility.Filter", "config": { "filter_type": "LowPass", "slope_db_oct": 12 } }
      },
      "connections": [
        { "from": "a.out", "to": "b.in" },
        { "from": "b.out", "to": "a.in" }
      ],
      "outputs": { "main": "b.out" }
    }"#;
    assert_eq!(
        unsafe {
            physfx_graph_create(
                cycle_json.as_ptr(),
                cycle_json.len(),
                std::ptr::null(),
                &mut bad_g,
            )
        },
        PhysfxStatus::ErrorTopology.as_i32()
    );

    unsafe { physfx_graph_destroy(graph) };
    // Null destroy must be a no-op.
    unsafe { physfx_graph_destroy(std::ptr::null_mut()) };
}

#[cfg(feature = "wasm")]
#[test]
fn wasm_bindgen_graph_api_matches_rust_compiled_graph_bit_for_bit() {
    let patch_json = include_str!("../../../presets/steel_impact.physfx.json");
    let patch = parse_patch_json(patch_json).unwrap();
    let mut ref_g =
        CompiledGraph::compile(&patch, &default_registry(), &BTreeMap::new(), 0).unwrap();

    let mut wasm_g =
        WasmPhysfxGraph::from_json(patch_json, None, None, None, None, None).unwrap();
    assert_eq!(wasm_abi_version(), 2);
    assert_eq!(wasm_g.sample_rate(), ref_g.sample_rate().as_u32());
    assert_eq!(wasm_g.channels(), ref_g.channels().as_usize() as u32);
    assert_eq!(
        wasm_g.total_pdc_latency_samples(),
        ref_g.total_pdc_latency_samples() as u32
    );

    let mut ref_inter = vec![0.0f32; 512 * 2];
    for b in 0..8 {
        ref_g.process_block(64).unwrap();
        let AudioSlice::Stereo(l, r) = ref_g.main_output() else {
            panic!("expected stereo");
        };
        for i in 0..64 {
            ref_inter[(b * 64 + i) * 2] = l[i];
            ref_inter[(b * 64 + i) * 2 + 1] = r[i];
        }
    }

    let mut wasm_inter = vec![0.0f32; 512 * 2];
    wasm_g.render_interleaved(&mut wasm_inter, 2).unwrap();
    assert_eq!(ref_inter.len(), wasm_inter.len());
    for (i, (&a, &b)) in ref_inter.iter().zip(wasm_inter.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "WasmPhysfxGraph bit mismatch at sample {i}"
        );
    }

    wasm_g.reset();
    let mut left = vec![0.0f32; 512];
    let mut right = vec![0.0f32; 512];
    wasm_g.render_stereo_planar(&mut left, &mut right).unwrap();
    for i in 0..512 {
        assert_eq!(left[i].to_bits(), ref_inter[i * 2].to_bits());
        assert_eq!(right[i].to_bits(), ref_inter[i * 2 + 1].to_bits());
    }
}
