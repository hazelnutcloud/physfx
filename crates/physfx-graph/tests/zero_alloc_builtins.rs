//! Dedicated single-test binary enforcing **ZERO heap allocations** inside
//! `CompiledGraph::process_block` across a full real-node Phase 1 DAG containing
//! `FriedlanderBlast`, `ContactExciter`, `ModalBank`, `utility.Oscillator`,
//! `utility.Noise`, `utility.Filter`, `utility.Envelope`, `utility.Waveshaper`,
//! `utility.ControlMix`, and `GameFeelMaster` with active events, macro expressions,
//! automation curves, ControlRate routing, and multi-branch PDC latency alignment.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use physfx_core::signal::AudioSlice;
use physfx_graph::{CompiledGraph, default_registry, parse_patch_json};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn assert_zero_allocs<F: FnOnce()>(label: &str, f: F) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    f();
    TRACKING.store(false, Ordering::SeqCst);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        count, 0,
        "hot path `{label}` performed {count} heap allocations"
    );
}

#[test]
fn all_phase1_builtin_nodes_process_block_performs_zero_heap_allocations() {
    let json = r#"{
      "schema_version": "2.0",
      "meta": {
        "name": "zero_alloc_all_builtins",
        "category": "test"
      },
      "render": {
        "sample_rate": 48000,
        "channels": 2,
        "duration_s": 0.1,
        "seed": 2026
      },
      "macros": {
        "barrel_length_m": { "default": 0.4, "min": 0.15, "max": 0.75 },
        "punch": { "default": 0.6, "min": 0.0, "max": 1.0 }
      },
      "events": [
        { "id": "blast0", "time_s": 0.0, "target": "blast", "velocity": 1.0 },
        { "id": "hit0", "time_s": 0.001, "target": "exciter", "velocity": 0.9 },
        { "id": "env0", "time_s": 0.0005, "target": "env", "velocity": 1.0 },
        { "id": "hit1", "time_s": 0.012, "target": "exciter", "velocity": 0.7 },
        { "id": "env1", "time_s": 0.012, "target": "env", "velocity": 0.8 }
      ],
      "automation": [
        {
          "target": "macros.punch",
          "points": [
            { "time_s": 0.0, "value": 0.8, "curve": "smoothstep" },
            { "time_s": 0.015, "value": 0.2, "curve": "linear" }
          ]
        },
        {
          "target": "nodes.shaper.params.drive_db",
          "points": [
            { "time_s": 0.0, "value": 6.0, "curve": "linear" },
            { "time_s": 0.02, "value": 18.0, "curve": "smoothstep" }
          ]
        }
      ],
      "nodes": {
        "blast": {
          "type": "FriedlanderBlast",
          "config": { "mode": "Parametric" },
          "params": {
            "peak_pressure_kpa": 35.0,
            "positive_phase_ms": "0.85 + 0.6 * macros.barrel_length_m",
            "decay_alpha": 1.6
          }
        },
        "exciter": {
          "type": "ContactExciter",
          "config": { "exciter_mode": "Impact" },
          "params": { "contact_hardness": 0.85, "impact_velocity_mps": 3.5 }
        },
        "modal": {
          "type": "ModalBank",
          "config": { "material": "steel", "mode_count": 32 },
          "params": { "size_scale": 0.3, "damping_scale": 1.2, "residual_mix": 0.1 }
        },
        "osc": {
          "type": "utility.Oscillator",
          "config": { "waveform": "Saw", "oversample_factor": 2 },
          "params": { "freq_hz": 180.0, "amplitude_pa": 5.0 }
        },
        "noise": {
          "type": "utility.Noise",
          "config": { "color": "Pink" },
          "params": { "amplitude_pa": 3.0 }
        },
        "env": {
          "type": "utility.Envelope",
          "config": { "curve_mode": "Exponential" },
          "params": { "attack_ms": 1.0, "decay_ms": 15.0, "sustain": 0.2, "release_ms": 10.0 }
        },
        "cmix": {
          "type": "utility.ControlMix",
          "config": { "op": "Sum", "input_count": 1 },
          "params": { "weight_0": 3500.0, "bias": 300.0, "min_out": 200.0, "max_out": 8000.0 }
        },
        "filter": {
          "type": "utility.Filter",
          "config": { "filter_type": "LowPass", "slope_db_oct": 24 },
          "params": { "cutoff_hz": 600.0, "q": 0.9 }
        },
        "shaper": {
          "type": "utility.Waveshaper",
          "config": { "shape_mode": "Tanh", "oversample_factor": 4 },
          "params": { "drive_db": 6.0, "asymmetry": 0.2, "mix": 0.8 }
        },
        "master": {
          "type": "GameFeelMaster",
          "config": { "oversample_factor": 4, "lookahead_ms": 2.0 },
          "params": {
            "mic_sensitivity_spl_db": 138.0,
            "mic_overload": 0.35,
            "transient_attack": 0.25,
            "sub_punch_db": "6.0 * macros.punch",
            "true_peak_dbtp": -1.0
          }
        }
      },
      "connections": [
        { "from": "exciter.out", "to": "modal.in" },
        { "from": "env.out", "to": "cmix.in_0" },
        { "from": "cmix.out", "to": "filter.params.cutoff_hz" },
        { "from": "osc.out", "to": "filter.in", "gain_db": 0.0 },
        { "from": "noise.out", "to": "filter.in", "gain_db": -6.0 },
        { "from": "filter.out", "to": "shaper.in" },
        { "from": "blast.out", "to": "master.in", "gain_db": 0.0 },
        { "from": "modal.out", "to": "master.in", "gain_db": 0.0 },
        { "from": "shaper.out", "to": "master.in", "gain_db": -6.0 }
      ],
      "outputs": {
        "main": "master.out",
        "dry_blast": "blast.out",
        "shaped": "shaper.out"
      }
    }"#;

    let reg = default_registry();
    let patch = parse_patch_json(json).unwrap();
    let mut graph = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();

    // osc (15) -> filter (15) -> shaper (+23 = 38) -> master (+119 = 157)
    assert_eq!(graph.total_pdc_latency_samples(), 15 + 23 + 23 + 96);

    let barrel_slot = graph.macro_slot("barrel_length_m").unwrap();
    let dry_idx = graph.output_index("dry_blast").unwrap();
    let shaped_idx = graph.output_index("shaped").unwrap();

    let mut max_abs = 0.0f32;
    assert_zero_allocs("real-node Phase 1 CompiledGraph::process_block", || {
        for block in 0..24 {
            if block == 8 {
                graph.set_macro_by_slot(barrel_slot, 0.65).unwrap();
            }
            graph.process_block(64).unwrap();
            let main = graph.main_output();
            let dry = graph.output_by_index(dry_idx).unwrap();
            let shaped = graph.output_by_index(shaped_idx).unwrap();
            assert_eq!(main.frames(), 64);
            assert_eq!(dry.frames(), 64);
            assert_eq!(shaped.frames(), 64);
            if let AudioSlice::Stereo(l, r) = main {
                for (&sl, &sr) in l.iter().zip(r.iter()) {
                    let m = sl.abs().max(sr.abs());
                    if m > max_abs {
                        max_abs = m;
                    }
                }
            }
        }
        graph.reset();
        graph.process_block(64).unwrap();
    });

    assert!(max_abs > 0.05, "expected non-silent output, peak={max_abs}");
}
