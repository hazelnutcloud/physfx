mod common;

use std::collections::BTreeMap;

use common::mock_registry;
use physfx_core::math::{FRAC_1_SQRT_2, db_to_lin};
use physfx_core::signal::AudioSlice;
use physfx_graph::{CompileOptions, CompiledGraph, RuntimeError, parse_patch_json};

fn render_mono_output(graph: &mut CompiledGraph, total_frames: usize, block: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(total_frames);
    let mut rem = total_frames;
    while rem > 0 {
        let n = rem.min(block);
        graph.process_block(n).unwrap();
        let AudioSlice::Mono(samples) = graph.main_output() else {
            panic!("expected mono main output");
        };
        out.extend_from_slice(samples);
        rem -= n;
    }
    out
}

#[test]
fn pdc_parallel_23_sample_wet_and_dry_arrive_on_exact_same_sample() {
    let json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "pdc_parallel", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.01, "seed": 1 },
      "events": [
        { "id": "imp", "time_s": 0.0, "target": "src", "velocity": 1.0 }
      ],
      "nodes": {
        "src": { "type": "MockImpulseSource", "config": {}, "params": { "gain": 1.0 } },
        "wet_23": { "type": "MockLatencyFx", "config": { "latency_samples": 23 }, "params": { "gain": 1.0 } },
        "sum": { "type": "MockLatencyFx", "config": { "latency_samples": 0 }, "params": { "gain": 1.0 } }
      },
      "connections": [
        { "from": "src.out", "to": "wet_23.in", "gain_db": 0.0 },
        { "from": "wet_23.out", "to": "sum.in", "gain_db": 0.0 },
        { "from": "src.out", "to": "sum.in", "gain_db": 0.0 }
      ],
      "outputs": {
        "main": "sum.out"
      }
    }"#;

    let reg = mock_registry();
    let patch = parse_patch_json(json).unwrap();
    let mut graph = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();

    assert_eq!(graph.total_pdc_latency_samples(), 23);
    assert_eq!(graph.node_pdc_in_latency("sum"), Some(23));
    assert_eq!(graph.node_pdc_out_latency("wet_23"), Some(23));
    assert_eq!(graph.node_pdc_out_latency("src"), Some(0));

    let rendered = render_mono_output(&mut graph, 128, 32);

    // Dry (0 latency + 23 PDC delay) + Wet (23 latency + 0 PDC delay) MUST sum to 2.0 on exact sample 23!
    for (idx, &s) in rendered.iter().enumerate() {
        if idx == 23 {
            assert!(
                (s - 2.0).abs() < 1e-6,
                "expected exact phase-aligned sum 2.0 at sample 23, got {s}"
            );
        } else {
            assert_eq!(s, 0.0, "unexpected non-zero sample {s} at index {idx}");
        }
    }
}

#[test]
fn pdc_multi_stem_diamond_aligns_all_outputs_to_max_latency() {
    // src (L=0) -> a1 (L=10) -> a2 (L=13) -> mix (L=5)  => 28
    // src (L=0) -> b1 (L=7)  --------------> mix (L=5)  => 28 (b1->mix gets 16 PDC delay)
    // outputs: main=mix.out (28), dry=src.out (0 + 28 PDC), mid=b1.out (7 + 21 PDC)
    let json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "pdc_diamond", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.01, "seed": 2 },
      "events": [
        { "id": "imp", "time_s": 0.0, "target": "src", "velocity": 1.0 }
      ],
      "nodes": {
        "src": { "type": "MockImpulseSource", "config": {}, "params": { "gain": 1.0 } },
        "a1": { "type": "MockLatencyFx", "config": { "latency_samples": 10 } },
        "a2": { "type": "MockLatencyFx", "config": { "latency_samples": 13 } },
        "b1": { "type": "MockLatencyFx", "config": { "latency_samples": 7 } },
        "mix": { "type": "MockLatencyFx", "config": { "latency_samples": 5 } }
      },
      "connections": [
        { "from": "src.out", "to": "a1.in" },
        { "from": "a1.out", "to": "a2.in" },
        { "from": "a2.out", "to": "mix.in" },
        { "from": "src.out", "to": "b1.in" },
        { "from": "b1.out", "to": "mix.in" }
      ],
      "outputs": {
        "main": "mix.out",
        "dry": "src.out",
        "mid": "b1.out"
      }
    }"#;

    let reg = mock_registry();
    let patch = parse_patch_json(json).unwrap();
    let mut graph = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    assert_eq!(graph.total_pdc_latency_samples(), 28);

    graph.process_block(64).unwrap();
    let AudioSlice::Mono(main) = graph.main_output() else {
        panic!("mono");
    };
    let AudioSlice::Mono(dry) = graph.output("dry").unwrap() else {
        panic!("mono");
    };
    let AudioSlice::Mono(mid) = graph.output("mid").unwrap() else {
        panic!("mono");
    };

    for i in 0..64 {
        if i == 28 {
            assert!((main[i] - 2.0).abs() < 1e-6, "main[28] = {}", main[i]);
            assert!((dry[i] - 1.0).abs() < 1e-6, "dry[28] = {}", dry[i]);
            assert!((mid[i] - 1.0).abs() < 1e-6, "mid[28] = {}", mid[i]);
        } else {
            assert_eq!(main[i], 0.0, "main[{i}] = {}", main[i]);
            assert_eq!(dry[i], 0.0, "dry[{i}] = {}", dry[i]);
            assert_eq!(mid[i], 0.0, "mid[{i}] = {}", mid[i]);
        }
    }
}

#[test]
fn mono_to_stereo_equal_power_upmix_and_fan_in_gain_db() {
    let json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "upmix", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 2, "duration_s": 0.01, "seed": 3 },
      "nodes": {
        "a": { "type": "MockImpulseSource", "config": { "auto_fire": true }, "params": { "gain": 1.0 } },
        "b": { "type": "MockImpulseSource", "config": { "auto_fire": true }, "params": { "gain": 1.0 } },
        "bus": { "type": "MockStereoBus", "config": {}, "params": { "gain": 1.0 } }
      },
      "connections": [
        { "from": "a.out", "to": "bus.in", "gain_db": 0.0 },
        { "from": "b.out", "to": "bus.in", "gain_db": -6.0 }
      ],
      "outputs": { "main": "bus.out" }
    }"#;

    let reg = mock_registry();
    let patch = parse_patch_json(json).unwrap();
    let mut graph = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    graph.process_block(16).unwrap();

    let AudioSlice::Stereo(l, r) = graph.main_output() else {
        panic!("expected stereo");
    };
    let expected = ((1.0 + db_to_lin(-6.0)) * FRAC_1_SQRT_2) as f32;
    assert!(
        (l[0] - expected).abs() < 1e-5,
        "L={}, expected={expected}",
        l[0]
    );
    assert!(
        (r[0] - expected).abs() < 1e-5,
        "R={}, expected={expected}",
        r[0]
    );
}

#[test]
fn sample_accurate_events_automation_expressions_control_routing_and_reset() {
    // Macro `m` ramps linearly 0.0 -> 1.0 over 0.002s (96 samples @ 48kHz).
    // `src.gain = "1.0 + 3.0 * macros.m"` -> 1.0 at t=0, 3.0 at t=64/48000 (sample 64 -> 64/96 = 2/3).
    // `ctrl_gen -> ctrl_scale (factor=2.0) -> fx.params.gain` -> sets fx.gain = 2.0 * 1.5 = 3.0.
    // Events fired at exact sample offsets 17 (block 0) and 80 (block 1, offset 16).
    let json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "full_control", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.01, "seed": 9 },
      "macros": {
        "m": { "default": 0.0, "min": 0.0, "max": 1.0 }
      },
      "events": [
        { "id": "e1", "time_s": 0.0003541666666666667, "target": "src", "velocity": 1.0 },
        { "id": "e2", "time_s": 0.0016666666666666668, "target": "src", "velocity": 0.5 }
      ],
      "automation": [
        {
          "target": "macros.m",
          "points": [
            { "time_s": 0.0, "value": 0.0, "curve": "linear" },
            { "time_s": 0.002, "value": 1.0, "curve": "linear" }
          ]
        }
      ],
      "nodes": {
        "src": {
          "type": "MockImpulseSource",
          "config": {},
          "params": { "gain": "1.0 + 3.0 * macros.m" }
        },
        "cgen": {
          "type": "MockControlGen",
          "config": {},
          "params": { "value": 1.5 }
        },
        "cscale": {
          "type": "MockControlScale",
          "config": {},
          "params": { "factor": 2.0 }
        },
        "fx": {
          "type": "MockLatencyFx",
          "config": { "latency_samples": 0 },
          "params": { "gain": 1.0 }
        }
      },
      "connections": [
        { "from": "cgen.out", "to": "cscale.in" },
        { "from": "cscale.out", "to": "fx.params.gain" },
        { "from": "src.out", "to": "fx.in" }
      ],
      "outputs": { "main": "fx.out" }
    }"#;

    let reg = mock_registry();
    let patch = parse_patch_json(json).unwrap();
    let mut graph = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();

    let first_run = render_mono_output(&mut graph, 128, 64);

    // Block 0 (t=0): m=0.0 -> src.gain=1.0, fx.gain=3.0 -> sample 17 = 1.0 * 1.0 * 3.0 = 3.0
    assert!(
        (first_run[17] - 3.0).abs() < 1e-5,
        "sample 17 = {}",
        first_run[17]
    );
    // Block 1 (t=64/48000): m=64/96=2/3 -> src.gain=3.0, vel=0.5, fx.gain=3.0 -> sample 80 = 4.5
    assert!(
        (first_run[80] - 4.5).abs() < 1e-4,
        "sample 80 = {}",
        first_run[80]
    );
    for (idx, &v) in first_run.iter().enumerate() {
        if idx != 17 && idx != 80 {
            assert_eq!(v, 0.0, "unexpected sample {v} at {idx}");
        }
    }

    // Reset must produce a 100% bit-identical re-render!
    graph.reset();
    let second_run = render_mono_output(&mut graph, 128, 64);
    assert_eq!(first_run, second_run);
}

#[test]
fn nan_and_inf_detection_reports_exact_node_id_and_sample_index() {
    let reg = mock_registry();

    // Case 1: NaN in left channel at global sample 77 (block 1, offset 13)
    let json_nan = r#"{
      "schema_version": "2.0",
      "meta": { "name": "nan_test", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 2, "duration_s": 0.01, "seed": 1 },
      "nodes": {
        "src": { "type": "MockImpulseSource", "config": { "auto_fire": true } },
        "faulty_node": { "type": "MockNanInjector", "config": { "sample_index": 77, "right_channel": false, "use_inf": false } }
      },
      "connections": [
        { "from": "src.out", "to": "faulty_node.in" }
      ],
      "outputs": { "main": "faulty_node.out" }
    }"#;
    let patch = parse_patch_json(json_nan).unwrap();
    let mut graph = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();

    // Block 0 (0..64) is clean
    graph.process_block(64).unwrap();
    // Block 1 (64..128) hits NaN at sample 77
    let err = graph.process_block(64).unwrap_err();
    match err {
        RuntimeError::NumericalInstability {
            node_id,
            sample_index,
        } => {
            assert_eq!(node_id, "faulty_node");
            assert_eq!(sample_index, 77);
        }
        other => panic!("expected NumericalInstability, got {other:?}"),
    }

    // Case 2: +Inf in right stereo channel at sample 5
    let json_inf = json_nan
        .replace("77", "5")
        .replace("\"right_channel\": false", "\"right_channel\": true")
        .replace("\"use_inf\": false", "\"use_inf\": true");
    let patch_inf = parse_patch_json(&json_inf).unwrap();
    let mut graph_inf = CompiledGraph::compile(&patch_inf, &reg, &BTreeMap::new(), 0).unwrap();
    let err = graph_inf.process_block(32).unwrap_err();
    match err {
        RuntimeError::NumericalInstability {
            node_id,
            sample_index,
        } => {
            assert_eq!(node_id, "faulty_node");
            assert_eq!(sample_index, 5);
        }
        other => panic!("expected NumericalInstability, got {other:?}"),
    }

    // Case 3: NaN emitted by upstream ControlRate node blames upstream node directly
    let json_ctrl_nan = r#"{
      "schema_version": "2.0",
      "meta": { "name": "ctrl_nan", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.01, "seed": 1 },
      "nodes": {
        "bad_ctrl": { "type": "MockControlGen", "config": { "emit_nan_at": 19 } },
        "src": { "type": "MockImpulseSource", "config": {} },
        "fx": { "type": "MockLatencyFx", "config": { "latency_samples": 0 } }
      },
      "connections": [
        { "from": "bad_ctrl.out", "to": "fx.params.gain" },
        { "from": "src.out", "to": "fx.in" }
      ],
      "outputs": { "main": "fx.out" }
    }"#;
    let patch_c = parse_patch_json(json_ctrl_nan).unwrap();
    let mut graph_c = CompiledGraph::compile(&patch_c, &reg, &BTreeMap::new(), 0).unwrap();
    let err = graph_c.process_block(64).unwrap_err();
    match err {
        RuntimeError::NumericalInstability {
            node_id,
            sample_index,
        } => {
            assert_eq!(node_id, "bad_ctrl");
            assert_eq!(sample_index, 19);
        }
        other => panic!("expected NumericalInstability on bad_ctrl, got {other:?}"),
    }
}

#[test]
fn periodic_source_and_variation_jitter_determinism() {
    let json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "periodic_jitter", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.1, "seed": 777 },
      "macros": {
        "base_hz": { "default": 200.0, "min": 50.0, "max": 500.0 }
      },
      "variations": {
        "jitter": [
          { "target": "macros.base_hz", "distribution": "log_normal", "range_pct": 0.1 }
        ]
      },
      "nodes": {
        "osc": {
          "type": "MockPeriodic",
          "config": {},
          "params": { "freq_hz": "macros.base_hz" }
        }
      },
      "connections": [],
      "outputs": { "main": "osc.out" }
    }"#;

    let reg = mock_registry();
    let patch = parse_patch_json(json).unwrap();

    // Variation 0 (no jitter by default): exact nominal 200 Hz -> period 0.005s
    let g0 = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    assert!((g0.fundamental_period_s().unwrap() - 0.005).abs() < 1e-12);

    // Variation 1 & 2 with jitter: deterministic, repeatable, distinct, and bounded
    let g1a = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 1).unwrap();
    let g1b = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 1).unwrap();
    let g2 = CompiledGraph::compile_with_options(
        &patch,
        &reg,
        &CompileOptions {
            variation_index: 2,
            apply_jitter: true,
            ..CompileOptions::default()
        },
    )
    .unwrap();

    let f1a = g1a.resolved_macros()["base_hz"];
    let f1b = g1b.resolved_macros()["base_hz"];
    let f2 = g2.resolved_macros()["base_hz"];

    assert_eq!(f1a, f1b);
    assert_ne!(f1a, 200.0);
    assert_ne!(f1a, f2);
    assert!((50.0..=500.0).contains(&f1a));
    assert!((50.0..=500.0).contains(&f2));
}

#[test]
fn stereo_parallel_pdc_alignment_and_direct_param_automation() {
    // Stereo wet bus (latency 15) in parallel with Stereo dry bus (latency 0) -> sum Stereo bus (latency 0).
    // Also tests direct `nodes.sum.params.gain` automation (step 1.0 -> 2.0 at t=0.001s = 48 samples).
    let json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "stereo_pdc", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 2, "duration_s": 0.01, "seed": 5 },
      "events": [
        { "id": "e0", "time_s": 0.0, "target": "src", "velocity": 1.0 },
        { "id": "e1", "time_s": 0.0013333333333333333, "target": "src", "velocity": 1.0 }
      ],
      "automation": [
        {
          "target": "nodes.sum.params.gain",
          "points": [
            { "time_s": 0.0, "value": 1.0, "curve": "step" },
            { "time_s": 0.001, "value": 2.0, "curve": "step" }
          ]
        }
      ],
      "nodes": {
        "src": { "type": "MockImpulseSource", "config": {}, "params": { "gain": 1.0 } },
        "wet_st": { "type": "MockStereoBus", "config": { "latency_samples": 15 }, "params": { "gain": 1.0 } },
        "dry_st": { "type": "MockStereoBus", "config": { "latency_samples": 0 }, "params": { "gain": 1.0 } },
        "sum": { "type": "MockStereoBus", "config": { "latency_samples": 0 }, "params": { "gain": 1.0 } }
      },
      "connections": [
        { "from": "src.out", "to": "wet_st.in" },
        { "from": "src.out", "to": "dry_st.in" },
        { "from": "wet_st.out", "to": "sum.in" },
        { "from": "dry_st.out", "to": "sum.in" }
      ],
      "outputs": {
        "main": "sum.out",
        "dry": "dry_st.out"
      }
    }"#;

    let reg = mock_registry();
    let patch = parse_patch_json(json).unwrap();
    let mut graph = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    assert_eq!(graph.total_pdc_latency_samples(), 15);

    // Block 0 (samples 0..64): event at 0 -> arrives aligned at sample 15 on BOTH main & dry.
    // At block 0, aligned time for sum is 0.0 -> sum.gain = 1.0 -> main = 2 * FRAC_1_SQRT_2.
    graph.process_block(64).unwrap();
    let AudioSlice::Stereo(ml0, mr0) = graph.main_output() else {
        panic!("stereo");
    };
    let AudioSlice::Stereo(dl0, dr0) = graph.output("dry").unwrap() else {
        panic!("stereo");
    };
    let expected_first_main = (2.0 * FRAC_1_SQRT_2) as f32;
    let expected_first_dry = FRAC_1_SQRT_2 as f32;
    assert!((ml0[15] - expected_first_main).abs() < 1e-5);
    assert!((mr0[15] - expected_first_main).abs() < 1e-5);
    assert!((dl0[15] - expected_first_dry).abs() < 1e-5);
    assert!((dr0[15] - expected_first_dry).abs() < 1e-5);

    // Block 1 (samples 64..128): event at 64 -> arrives aligned at sample 64+15 = 79 (offset 15).
    // Aligned time for sum = (64 - 15) / 48000 = 49/48000 > 0.001s -> sum.gain = 2.0 -> main = 4 * FRAC_1_SQRT_2!
    graph.process_block(64).unwrap();
    let AudioSlice::Stereo(ml1, mr1) = graph.main_output() else {
        panic!("stereo");
    };
    let expected_second_main = (4.0 * FRAC_1_SQRT_2) as f32;
    assert!((ml1[15] - expected_second_main).abs() < 1e-5);
    assert!((mr1[15] - expected_second_main).abs() < 1e-5);
}
