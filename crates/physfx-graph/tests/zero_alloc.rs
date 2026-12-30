//! Dedicated single-test binary enforcing **ZERO heap allocations** inside
//! `CompiledGraph::process_block` with events, automation, macro expressions,
//! ControlRate routing, PDC delay alignment, stereo upmix fan-in, and multi-stem outputs active.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use common::mock_registry;
use physfx_graph::{
    CompileOptions, CompiledGraph, JitterDistribution, JitterRule, VariationSpec, parse_patch_json,
};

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
fn compiled_graph_process_block_performs_zero_heap_allocations() {
    let json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "zero_alloc_graph", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 2, "duration_s": 0.1, "seed": 1234 },
      "macros": {
        "drive": { "default": 0.5, "min": 0.0, "max": 1.0 },
        "wet_mix": { "default": 0.8, "min": 0.0, "max": 1.0 }
      },
      "events": [
        { "id": "e0", "time_s": 0.0, "target": "src", "velocity": 1.0 },
        { "id": "e1", "time_s": 0.001, "target": "src", "velocity": 0.8 },
        { "id": "e2", "time_s": 0.0025, "target": "src", "velocity": 0.6 },
        { "id": "e3", "time_s": 0.005, "target": "src", "velocity": 1.0 }
      ],
      "automation": [
        {
          "target": "macros.drive",
          "points": [
            { "time_s": 0.0, "value": 0.1, "curve": "smoothstep" },
            { "time_s": 0.004, "value": 0.9, "curve": "exp" },
            { "time_s": 0.01, "value": 0.2, "curve": "linear" }
          ]
        },
        {
          "target": "nodes.bus.params.gain",
          "points": [
            { "time_s": 0.0, "value": 0.5, "curve": "cubic" },
            { "time_s": 0.003, "value": 1.5, "curve": "cubic" },
            { "time_s": 0.008, "value": 1.0, "curve": "linear" }
          ]
        }
      ],
      "nodes": {
        "src": {
          "type": "MockImpulseSource",
          "config": {},
          "params": { "gain": "1.0 + 2.0 * macros.drive" }
        },
        "wet": {
          "type": "MockLatencyFx",
          "config": { "latency_samples": 23 },
          "params": { "gain": "clamp(macros.wet_mix * db_to_lin(-3.0), 0.0, 2.0)" }
        },
        "cgen": {
          "type": "MockControlGen",
          "config": {},
          "params": { "value": 0.5 }
        },
        "cscale": {
          "type": "MockControlScale",
          "config": {},
          "params": { "factor": 0.5 }
        },
        "bus": {
          "type": "MockStereoBus",
          "config": { "latency_samples": 5 },
          "params": { "gain": 1.0 }
        }
      },
      "connections": [
        { "from": "cgen.out", "to": "cscale.in" },
        { "from": "cscale.out", "to": "wet.params.bias" },
        { "from": "src.out", "to": "wet.in", "gain_db": 0.0 },
        { "from": "wet.out", "to": "bus.in", "gain_db": 0.0 },
        { "from": "src.out", "to": "bus.in", "gain_db": -6.0 }
      ],
      "outputs": {
        "main": "bus.out",
        "dry": "src.out",
        "wet": "wet.out"
      }
    }"#;

    let reg = mock_registry();
    let patch = parse_patch_json(json).unwrap();
    let mut graph = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    assert_eq!(graph.total_pdc_latency_samples(), 28);

    let wet_slot = graph.macro_slot("wet_mix").unwrap();
    let dry_idx = graph.output_index("dry").unwrap();
    let wet_idx = graph.output_index("wet").unwrap();

    // Exercise 16 blocks (1024 samples), dynamic macro update, output reads, and reset with ZERO allocs!
    assert_zero_allocs("CompiledGraph::process_block hot path", || {
        for block in 0..16 {
            if block == 4 {
                graph.set_macro_by_slot(wet_slot, 0.4).unwrap();
            }
            graph.process_block(64).unwrap();
            let main = graph.main_output();
            let dry = graph.output_by_index(dry_idx).unwrap();
            let wet = graph.output_by_index(wet_idx).unwrap();
            assert_eq!(main.frames(), 64);
            assert_eq!(dry.frames(), 64);
            assert_eq!(wet.frames(), 64);
        }
        graph.reset();
        graph.process_block(64).unwrap();
    });

    // Also verify a variation-jittered graph (`apply_jitter: true` across macro, node param,
    // and event targets) executes `process_block` and `reset` with ZERO heap allocations!
    let mut jitter_patch = patch;
    jitter_patch.variations = Some(VariationSpec {
        jitter: vec![
            JitterRule {
                target: "macros.drive".to_string(),
                distribution: JitterDistribution::Uniform,
                range_pct: Some(0.1),
                range_abs: None,
            },
            JitterRule {
                target: "nodes.wet.params.gain".to_string(),
                distribution: JitterDistribution::LogNormal,
                range_pct: Some(0.08),
                range_abs: None,
            },
            JitterRule {
                target: "events.e2.time_s".to_string(),
                distribution: JitterDistribution::NormalClamped,
                range_pct: None,
                range_abs: Some(0.001),
            },
        ],
    });
    let mut jitter_graph = CompiledGraph::compile_with_options(
        &jitter_patch,
        &reg,
        &CompileOptions {
            variation_index: 3,
            apply_jitter: true,
            seed_override: Some(7777),
            ..CompileOptions::default()
        },
    )
    .unwrap();
    assert_eq!(jitter_graph.resolved_jitter_values().len(), 3);
    assert_eq!(jitter_graph.effective_seed(), 7777);

    assert_zero_allocs("jittered CompiledGraph::process_block hot path", || {
        for _ in 0..16 {
            jitter_graph.process_block(64).unwrap();
            assert_eq!(jitter_graph.main_output().frames(), 64);
        }
        jitter_graph.reset();
        jitter_graph.process_block(64).unwrap();
    });
}
