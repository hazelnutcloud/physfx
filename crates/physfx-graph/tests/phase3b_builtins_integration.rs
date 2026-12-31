//! End-to-end Phase 3B integration tests exercising `PistonEngine1D` through
//! `default_registry()` and `register_phase3b_builtins`, exact PDC latency accounting
//! (`PistonEngine1D` X4 + `GameFeelMaster` X4 + lookahead), 4-stroke (`120.0 / rpm`)
//! and 2-stroke (`60.0 / rpm`) `PeriodicSource` fundamental period queries, full 22-node
//! Draft 2020-12 JSON Schema & `param_id`/`set_param_by_id` parity, and strict init-time
//! config validation with exact RFC 6901 JSON Pointers (`/nodes/<id>/config/.../<i>`),
//! Levenshtein typo suggestions, and cross-boundary diagnostics.

use std::collections::{BTreeMap, BTreeSet};

use physfx_core::math::db_to_lin;
use physfx_core::signal::AudioSlice;
use physfx_graph::{
    CompiledGraph, GraphError, NodeRegistry, PistonEngine1DFactory, all_node_descriptors,
    all_nodes_json_schema, default_registry, full_schema_bundle, parse_patch_json,
    register_all_builtins, register_phase1_builtins, register_phase2_builtins,
    register_phase3a_builtins, register_phase3b_builtins, validate_patch,
};
use serde_json::{Value, json};

const ALL_23_NODES: [&str; 23] = [
    "FriedlanderBlast",
    "BallisticNWave",
    "FireballTurbulence",
    "FirearmBlast",
    "ModalBank",
    "ContactExciter",
    "CoupledFrictionModal",
    "AeolianWhoosh",
    "ElectricArc",
    "MinnaertBubbleStream",
    "RotorBladeBank",
    "TurbineSpool",
    "PistonEngine1D",
    "AtmosphericPropagation",
    "AcousticSpace",
    "SpatialPanner",
    "GameFeelMaster",
    "utility.Oscillator",
    "utility.Noise",
    "utility.Filter",
    "utility.Envelope",
    "utility.Waveshaper",
    "utility.ControlMix",
];

fn render_stereo(
    graph: &mut CompiledGraph,
    total_frames: usize,
    block: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut left = Vec::with_capacity(total_frames);
    let mut right = Vec::with_capacity(total_frames);
    let mut rem = total_frames;
    while rem > 0 {
        let n = rem.min(block);
        graph.process_block(n).unwrap();
        let AudioSlice::Stereo(l, r) = graph.main_output() else {
            panic!("expected stereo main output");
        };
        left.extend_from_slice(l);
        right.extend_from_slice(r);
        rem -= n;
    }
    (left, right)
}

fn render_mono(graph: &mut CompiledGraph, total_frames: usize, block: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(total_frames);
    let mut rem = total_frames;
    while rem > 0 {
        let n = rem.min(block);
        graph.process_block(n).unwrap();
        let AudioSlice::Mono(m) = graph.main_output() else {
            panic!("expected mono main output");
        };
        out.extend_from_slice(m);
        rem -= n;
    }
    out
}

fn peak_abs_f32(samples: &[f32]) -> f32 {
    samples.iter().copied().map(f32::abs).fold(0.0f32, f32::max)
}

fn rms_f32(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    (sum_sq / samples.len() as f64).sqrt()
}

fn single_piston_patch_json(config_json: &str, params_json: &str) -> String {
    format!(
        r#"{{
          "schema_version": "2.0",
          "meta": {{ "name": "phase3b_diag_test", "category": "test" }},
          "render": {{ "sample_rate": 48000, "channels": 1, "duration_s": 0.1, "seed": 1 }},
          "nodes": {{
            "n": {{
              "type": "PistonEngine1D",
              "config": {config_json},
              "params": {params_json}
            }}
          }},
          "connections": [],
          "outputs": {{ "main": "n.out" }}
        }}"#
    )
}

// ============================================================================
// 1. Crossplane 5.0L 4-Stroke V8 Patch: RPM Accel + Throttle Lift-Off Overrun,
//    SpatialPanner, GameFeelMaster, Exact PDC Accounting & Bit-Identical Reset
// ============================================================================

#[test]
fn crossplane_v8_accel_liftoff_pdc_periodic_and_reset_determinism() {
    let reg = default_registry();

    let v8_json = r#"{
      "schema_version": "2.0",
      "meta": {
        "name": "crossplane_v8_5l_accel_overrun",
        "category": "vehicle.engine",
        "description": "Crossplane 5.0L 4-stroke V8 with animated RPM acceleration, off-throttle overrun pops, binaural panning, and mastering"
      },
      "render": {
        "sample_rate": 48000,
        "channels": 2,
        "duration_s": 0.5,
        "seed": 50008
      },
      "macros": {
        "rpm": { "default": 1200.0, "min": 600.0, "max": 8000.0 },
        "throttle": { "default": 0.85, "min": 0.0, "max": 1.0 },
        "overrun_pops": { "default": 0.9, "min": 0.0, "max": 1.0 }
      },
      "automation": [
        {
          "target": "macros.rpm",
          "points": [
            { "time_s": 0.0, "value": 1200.0, "curve": "linear" },
            { "time_s": 0.16, "value": 4800.0, "curve": "smoothstep" },
            { "time_s": 0.45, "value": 3400.0, "curve": "linear" }
          ]
        },
        {
          "target": "macros.throttle",
          "points": [
            { "time_s": 0.0, "value": 0.85, "curve": "linear" },
            { "time_s": 0.16, "value": 0.95, "curve": "linear" },
            { "time_s": 0.18, "value": 0.0, "curve": "linear" },
            { "time_s": 0.45, "value": 0.0, "curve": "linear" }
          ]
        },
        {
          "target": "nodes.engine.params.exhaust_temp_k",
          "points": [
            { "time_s": 0.0, "value": 820.0, "curve": "linear" },
            { "time_s": 0.25, "value": 1020.0, "curve": "smoothstep" }
          ]
        }
      ],
      "nodes": {
        "engine": {
          "type": "PistonEngine1D",
          "config": {
            "cycle_strokes": 4,
            "cylinders": 8,
            "displacement_cc": 5000.0,
            "muffler_volumes_l": [6.0, 10.0],
            "oversample_factor": 4
          },
          "params": {
            "rpm": "macros.rpm",
            "throttle": "macros.throttle",
            "load": "0.15 + 0.75 * macros.throttle",
            "exhaust_temp_k": 820.0,
            "muffler_damping": 0.42,
            "intake_mix": 0.35,
            "mech_mix": 0.22,
            "overrun_pops": "macros.overrun_pops"
          }
        },
        "pan": {
          "type": "SpatialPanner",
          "config": { "enable_itd": true },
          "params": { "azimuth_deg": -18.0, "width": 1.0 }
        },
        "master": {
          "type": "GameFeelMaster",
          "config": { "oversample_factor": 4, "lookahead_ms": 2.0 },
          "params": {
            "mic_sensitivity_spl_db": 112.0,
            "mic_overload": 0.3,
            "true_peak_dbtp": -1.0
          }
        }
      },
      "connections": [
        { "from": "engine.out", "to": "pan.in", "gain_db": 0.0 },
        { "from": "pan.out", "to": "master.in", "gain_db": 0.0 }
      ],
      "outputs": {
        "main": "master.out",
        "engine": "engine.out"
      }
    }"#;

    let patch = parse_patch_json(v8_json).unwrap();
    validate_patch(&patch, &reg, &BTreeMap::new()).unwrap();

    let mut graph_a = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    let mut graph_b = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();

    // Exact PDC latency accounting:
    // - PistonEngine1D (X4 = 55 samples): pdc_in = 0, pdc_out = 55
    // - SpatialPanner (0 samples): pdc_in = 55, pdc_out = 55
    // - GameFeelMaster (X4 = 55 + 2.0 ms lookahead @ 48 kHz = 96 => 151 samples):
    //   pdc_in = 55, pdc_out = 55 + 151 = 206
    let os4 = physfx_core::oversample::OversampleFactor::X4.round_trip_latency_samples();
    assert_eq!(graph_a.node_pdc_in_latency("engine"), Some(0));
    assert_eq!(graph_a.node_pdc_out_latency("engine"), Some(os4));
    assert_eq!(graph_a.node_pdc_in_latency("pan"), Some(os4));
    assert_eq!(graph_a.node_pdc_out_latency("pan"), Some(os4));
    assert_eq!(graph_a.node_pdc_in_latency("master"), Some(os4));
    assert_eq!(graph_a.node_pdc_out_latency("master"), Some(os4 + os4 + 96));
    assert_eq!(graph_a.total_pdc_latency_samples(), os4 + os4 + 96);

    // 4-stroke fundamental period: 120.0 / rpm (at default 1200 RPM => 0.1 s).
    let expected_4stroke_period = 120.0 / 1200.0;
    assert!(
        (graph_a.fundamental_period_s().unwrap() - expected_4stroke_period).abs() < 1e-12,
        "expected 4-stroke fundamental_period_s = {expected_4stroke_period}, got {:?}",
        graph_a.fundamental_period_s()
    );

    // Macro override on rpm updates fundamental_period_s() to 120.0 / 3200.0.
    let mut rpm_override = BTreeMap::new();
    rpm_override.insert("rpm".to_string(), 3200.0);
    let graph_override = CompiledGraph::compile(&patch, &reg, &rpm_override, 0).unwrap();
    assert!(
        (graph_override.fundamental_period_s().unwrap() - (120.0 / 3200.0)).abs() < 1e-12,
        "expected macro-overridden 4-stroke period {}, got {:?}",
        120.0 / 3200.0,
        graph_override.fundamental_period_s()
    );

    // String alias `"X4"` for oversample_factor compiles with identical PDC and bit-identical audio.
    let v8_str_os_json =
        v8_json.replace("\"oversample_factor\": 4", "\"oversample_factor\": \"X4\"");
    let patch_str_os = parse_patch_json(&v8_str_os_json).unwrap();
    validate_patch(&patch_str_os, &reg, &BTreeMap::new()).unwrap();
    let mut graph_str_os =
        CompiledGraph::compile(&patch_str_os, &reg, &BTreeMap::new(), 0).unwrap();
    assert_eq!(graph_str_os.total_pdc_latency_samples(), os4 + os4 + 96);

    // Render 21,600 frames (450 ms, covering RPM acceleration + throttle lift-off overrun phase).
    let total_frames = 21_600;
    let (l_a, r_a) = render_stereo(&mut graph_a, total_frames, 64);
    assert!(l_a.iter().all(|s| s.is_finite()));
    assert!(r_a.iter().all(|s| s.is_finite()));

    let peak = peak_abs_f32(&l_a).max(peak_abs_f32(&r_a));
    assert!(
        peak > 0.05 && (peak as f64) <= db_to_lin(-0.9),
        "expected mastered V8 peak in (0.05, -0.9 dBTP], got {peak}"
    );
    let rms_l = rms_f32(&l_a);
    let rms_r = rms_f32(&r_a);
    assert!(
        rms_l > 0.01 && rms_r > 0.01,
        "expected non-silent stereo RMS > 0.01, got rms_l={rms_l}, rms_r={rms_r}, peak={peak}"
    );

    // Deterministic repeatability across independent compilations and oversample string alias.
    let (l_b, r_b) = render_stereo(&mut graph_b, total_frames, 64);
    assert_eq!(l_a, l_b);
    assert_eq!(r_a, r_b);

    let (l_str, r_str) = render_stereo(&mut graph_str_os, total_frames, 64);
    assert_eq!(l_a, l_str);
    assert_eq!(r_a, r_str);

    // Bit-identical reset() restores both audio output and initial fundamental_period_s().
    graph_b.reset();
    assert!(
        (graph_b.fundamental_period_s().unwrap() - expected_4stroke_period).abs() < 1e-12,
        "reset() must restore initial fundamental_period_s()"
    );
    let (l_reset, r_reset) = render_stereo(&mut graph_b, total_frames, 64);
    assert_eq!(l_a, l_reset);
    assert_eq!(r_a, r_reset);

    // Verify overrun_pops produces measurable difference during the throttle lift-off tail.
    let mut no_pops_override = BTreeMap::new();
    no_pops_override.insert("overrun_pops".to_string(), 0.0);
    let mut graph_no_pops = CompiledGraph::compile(&patch, &reg, &no_pops_override, 0).unwrap();
    let (l_no_pops, _) = render_stereo(&mut graph_no_pops, total_frames, 64);
    let lift_start = 10_000; // > 208 ms, after throttle drops to 0.0 at 180 ms
    let max_diff = l_a[lift_start..]
        .iter()
        .zip(&l_no_pops[lift_start..])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-3,
        "expected audible overrun_pops activity during high-RPM lift-off, max_diff={max_diff}"
    );
}

// ============================================================================
// 2. 2-Stroke Configuration, Custom Manifold Arrays & Multi-PeriodicSource Lock
// ============================================================================

#[test]
fn two_stroke_engine_fundamental_period_custom_geometry_and_multi_periodic_lock() {
    let reg = default_registry();

    let two_stroke_json = r#"{
      "schema_version": "2.0",
      "meta": {
        "name": "two_stroke_500cc_twin",
        "category": "vehicle.engine"
      },
      "render": {
        "sample_rate": 48000,
        "channels": 1,
        "duration_s": 0.2,
        "seed": 2250
      },
      "macros": {
        "rpm": { "default": 4800.0, "min": 1000.0, "max": 12000.0 }
      },
      "nodes": {
        "engine": {
          "type": "PistonEngine1D",
          "config": {
            "cycle_strokes": 2,
            "cylinders": 2,
            "firing_angles_deg": [0.0, 180.0],
            "displacement_cc": 500.0,
            "header_lengths_m": [0.52, 0.56],
            "muffler_volumes_l": [],
            "oversample_factor": 2
          },
          "params": {
            "rpm": "macros.rpm",
            "throttle": 0.75,
            "load": 0.6,
            "exhaust_temp_k": 900.0,
            "muffler_damping": 0.3,
            "intake_mix": 0.25,
            "mech_mix": 0.2,
            "overrun_pops": 0.0
          }
        }
      },
      "connections": [],
      "outputs": { "main": "engine.out" }
    }"#;

    let patch = parse_patch_json(two_stroke_json).unwrap();
    validate_patch(&patch, &reg, &BTreeMap::new()).unwrap();

    let mut g1 = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    let mut g2 = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();

    // 2-stroke fundamental period: 60.0 / rpm (4800 RPM => 0.0125 s).
    assert!(
        (g1.fundamental_period_s().unwrap() - (60.0 / 4800.0)).abs() < 1e-12,
        "expected 2-stroke fundamental_period_s = 0.0125 s, got {:?}",
        g1.fundamental_period_s()
    );

    // X2 oversampling reports steep 95-tap Kaiser FIR PDC latency.
    assert_eq!(
        g1.total_pdc_latency_samples(),
        physfx_core::oversample::OversampleFactor::X2.round_trip_latency_samples()
    );

    // Macro override updating RPM to 3000.0 -> 60.0 / 3000.0 = 0.02 s.
    let mut overrides = BTreeMap::new();
    overrides.insert("rpm".to_string(), 3000.0);
    let g_slow = CompiledGraph::compile(&patch, &reg, &overrides, 0).unwrap();
    assert!((g_slow.fundamental_period_s().unwrap() - (60.0 / 3000.0)).abs() < 1e-12);

    let pcm1 = render_mono(&mut g1, 4_800, 64);
    let pcm2 = render_mono(&mut g2, 4_800, 64);
    assert!(pcm1.iter().all(|s| s.is_finite()));
    assert!(
        peak_abs_f32(&pcm1) > 0.5,
        "expected non-silent straight-pipe 2-stroke output in Pa, got peak={}",
        peak_abs_f32(&pcm1)
    );
    assert_eq!(pcm1, pcm2);

    g2.reset();
    let pcm_reset = render_mono(&mut g2, 4_800, 64);
    assert_eq!(pcm1, pcm_reset);

    // Multi-PeriodicSource maximum period lock: 4-stroke engine at 800 RPM (120/800 = 0.15 s)
    // beats faster RotorBladeBank at 480 RPM (60/480 = 0.125 s) even when rotor sorts first.
    let mixed_json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "engine_and_rotor_periodic", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.1, "seed": 9 },
      "nodes": {
        "a_rotor": {
          "type": "RotorBladeBank",
          "config": { "blade_count": 4, "blade_radius_m": 4.0 },
          "params": { "rpm": 480.0 }
        },
        "z_engine": {
          "type": "PistonEngine1D",
          "config": { "cycle_strokes": 4, "cylinders": 6, "displacement_cc": 3000.0 },
          "params": { "rpm": 800.0 }
        },
        "mix": {
          "type": "utility.Filter",
          "config": { "filter_type": "LowPass", "slope_db_oct": 12 },
          "params": { "cutoff_hz": 12000.0 }
        }
      },
      "connections": [
        { "from": "a_rotor.out", "to": "mix.in" },
        { "from": "z_engine.out", "to": "mix.in" }
      ],
      "outputs": { "main": "mix.out" }
    }"#;
    let mixed_patch = parse_patch_json(mixed_json).unwrap();
    let mixed_graph = CompiledGraph::compile(&mixed_patch, &reg, &BTreeMap::new(), 0).unwrap();
    assert!((mixed_graph.fundamental_period_s().unwrap() - (120.0 / 800.0)).abs() < 1e-12);
}

// ============================================================================
// 3. Strict Config Validation, RFC 6901 JSON Pointers, Typo & Cross-Boundary Hints
// ============================================================================

#[test]
fn piston_engine_strict_config_validation_pointers_and_typo_hints() {
    let reg = default_registry();

    // 3a. Typo suggestions for every single config field on PistonEngine1D.
    let cfg_typos = [
        ("cycle_stroks", "cycle_strokes"),
        ("cylindrs", "cylinders"),
        ("firing_angels_deg", "firing_angles_deg"),
        ("displacemnt_cc", "displacement_cc"),
        ("header_lenghts_m", "header_lengths_m"),
        ("muffler_volums_l", "muffler_volumes_l"),
        ("oversample_factr", "oversample_factor"),
    ];
    for (bad_key, expected_sugg) in cfg_typos {
        let p = parse_patch_json(&single_piston_patch_json(
            &format!(r#"{{ "{bad_key}": 4 }}"#),
            "{}",
        ))
        .unwrap();
        match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
            GraphError::SchemaValidation {
                json_pointer,
                suggestion,
                ..
            } => {
                assert_eq!(json_pointer, format!("/nodes/n/config/{bad_key}"));
                assert_eq!(suggestion.as_deref(), Some(expected_sugg));
            }
            other => panic!("expected SchemaValidation for `{bad_key}`, got {other:?}"),
        }

        // Direct factory.validate_config also reports exact pointer and suggestion.
        let mut raw_cfg = BTreeMap::new();
        raw_cfg.insert(bad_key.to_string(), Value::from(4));
        match reg
            .get("PistonEngine1D")
            .unwrap()
            .validate_config("n", &raw_cfg)
            .unwrap_err()
        {
            GraphError::SchemaValidation {
                json_pointer,
                suggestion,
                ..
            } => {
                assert_eq!(json_pointer, format!("/nodes/n/config/{bad_key}"));
                assert_eq!(suggestion.as_deref(), Some(expected_sugg));
            }
            other => panic!("direct validate_config for `{bad_key}`: got {other:?}"),
        }
    }

    // 3b. Typo suggestions for modulatable params on PistonEngine1D.
    let param_typos = [
        ("rpms", "rpm"),
        ("throtle", "throttle"),
        ("loads", "load"),
        ("exhaust_temp", "exhaust_temp_k"),
        ("muffler_dampng", "muffler_damping"),
        ("intake_mx", "intake_mix"),
        ("mech_mx", "mech_mix"),
        ("overrun_pop", "overrun_pops"),
    ];
    for (bad_param, expected_sugg) in param_typos {
        let p = parse_patch_json(&single_piston_patch_json(
            "{}",
            &format!(r#"{{ "{bad_param}": 0.5 }}"#),
        ))
        .unwrap();
        match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
            GraphError::SchemaValidation {
                json_pointer,
                suggestion,
                ..
            } => {
                assert_eq!(json_pointer, format!("/nodes/n/params/{bad_param}"));
                assert_eq!(suggestion.as_deref(), Some(expected_sugg));
            }
            other => panic!("expected SchemaValidation for param `{bad_param}`, got {other:?}"),
        }
    }

    // 3c. Cross-boundary diagnostics: param placed in config, config placed in params.
    for (param_name, val) in [
        ("rpm", "1200.0"),
        ("throttle", "0.5"),
        ("overrun_pops", "0.3"),
    ] {
        let p = parse_patch_json(&single_piston_patch_json(
            &format!(r#"{{ "{param_name}": {val} }}"#),
            "{}",
        ))
        .unwrap();
        match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
            GraphError::SchemaValidation {
                json_pointer,
                message,
                ..
            } => {
                assert_eq!(json_pointer, format!("/nodes/n/config/{param_name}"));
                assert!(message.contains("params"), "unexpected message: {message}");
            }
            other => panic!("expected cross-boundary error for `{param_name}`, got {other:?}"),
        }
    }

    for (cfg_name, val) in [
        ("cylinders", "8.0"),
        ("cycle_strokes", "4.0"),
        ("displacement_cc", "5000.0"),
    ] {
        let p = parse_patch_json(&single_piston_patch_json(
            "{}",
            &format!(r#"{{ "{cfg_name}": {val} }}"#),
        ))
        .unwrap();
        match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
            GraphError::SchemaValidation {
                json_pointer,
                message,
                ..
            } => {
                assert_eq!(json_pointer, format!("/nodes/n/params/{cfg_name}"));
                assert!(message.contains("config"), "unexpected message: {message}");
            }
            other => panic!("expected cross-boundary error for `{cfg_name}`, got {other:?}"),
        }
    }

    // 3d. Strict range, enum, type, array-length, and indexed element RFC 6901 JSON Pointer checks.
    let bad_configs: [(&str, &str); 28] = [
        // cycle_strokes
        (r#"{ "cycle_strokes": 3 }"#, "/nodes/n/config/cycle_strokes"),
        (r#"{ "cycle_strokes": 6 }"#, "/nodes/n/config/cycle_strokes"),
        (r#"{ "cycle_strokes": 0 }"#, "/nodes/n/config/cycle_strokes"),
        (
            r#"{ "cycle_strokes": "4" }"#,
            "/nodes/n/config/cycle_strokes",
        ),
        (
            r#"{ "cycle_strokes": 4.5 }"#,
            "/nodes/n/config/cycle_strokes",
        ),
        // cylinders
        (r#"{ "cylinders": 0 }"#, "/nodes/n/config/cylinders"),
        (r#"{ "cylinders": 17 }"#, "/nodes/n/config/cylinders"),
        (r#"{ "cylinders": -4 }"#, "/nodes/n/config/cylinders"),
        (r#"{ "cylinders": "8" }"#, "/nodes/n/config/cylinders"),
        // firing_angles_deg length mismatch & non-array
        (
            r#"{ "cylinders": 4, "firing_angles_deg": [0.0, 180.0, 360.0] }"#,
            "/nodes/n/config/firing_angles_deg",
        ),
        (
            r#"{ "firing_angles_deg": [0.0, 90.0, 180.0, 270.0] }"#,
            "/nodes/n/config/firing_angles_deg",
        ),
        (
            r#"{ "firing_angles_deg": "even" }"#,
            "/nodes/n/config/firing_angles_deg",
        ),
        // firing_angles_deg per-element bounds (4-stroke < 720, 2-stroke < 360, >= 0, type)
        (
            r#"{ "cycle_strokes": 4, "cylinders": 4, "firing_angles_deg": [0.0, 180.0, 720.0, 540.0] }"#,
            "/nodes/n/config/firing_angles_deg/2",
        ),
        (
            r#"{ "cycle_strokes": 4, "cylinders": 2, "firing_angles_deg": [-1.0, 360.0] }"#,
            "/nodes/n/config/firing_angles_deg/0",
        ),
        (
            r#"{ "cycle_strokes": 2, "cylinders": 2, "firing_angles_deg": [0.0, 360.0] }"#,
            "/nodes/n/config/firing_angles_deg/1",
        ),
        (
            r#"{ "cycle_strokes": 4, "cylinders": 2, "firing_angles_deg": [0.0, "360"] }"#,
            "/nodes/n/config/firing_angles_deg/1",
        ),
        // displacement_cc
        (
            r#"{ "displacement_cc": 49.9 }"#,
            "/nodes/n/config/displacement_cc",
        ),
        (
            r#"{ "displacement_cc": 25000.1 }"#,
            "/nodes/n/config/displacement_cc",
        ),
        (
            r#"{ "displacement_cc": "5000" }"#,
            "/nodes/n/config/displacement_cc",
        ),
        // header_lengths_m length mismatch, non-array, and per-element bounds
        (
            r#"{ "cylinders": 4, "header_lengths_m": [0.5, 0.5] }"#,
            "/nodes/n/config/header_lengths_m",
        ),
        (
            r#"{ "header_lengths_m": 0.6 }"#,
            "/nodes/n/config/header_lengths_m",
        ),
        (
            r#"{ "cylinders": 3, "header_lengths_m": [0.5, 0.04, 0.6] }"#,
            "/nodes/n/config/header_lengths_m/1",
        ),
        (
            r#"{ "cylinders": 3, "header_lengths_m": [0.5, 0.6, 5.01] }"#,
            "/nodes/n/config/header_lengths_m/2",
        ),
        // muffler_volumes_l length > 4, non-array, and per-element bounds
        (
            r#"{ "muffler_volumes_l": [4.0, 6.0, 8.0, 10.0, 12.0] }"#,
            "/nodes/n/config/muffler_volumes_l",
        ),
        (
            r#"{ "muffler_volumes_l": [6.0, 0.19] }"#,
            "/nodes/n/config/muffler_volumes_l/1",
        ),
        (
            r#"{ "muffler_volumes_l": [100.5, 6.0] }"#,
            "/nodes/n/config/muffler_volumes_l/0",
        ),
        // oversample_factor
        (
            r#"{ "oversample_factor": 3 }"#,
            "/nodes/n/config/oversample_factor",
        ),
        (
            r#"{ "oversample_factor": "X3" }"#,
            "/nodes/n/config/oversample_factor",
        ),
    ];

    for (cfg_json, expected_ptr) in bad_configs {
        let p = parse_patch_json(&single_piston_patch_json(cfg_json, "{}")).unwrap();
        match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
            GraphError::SchemaValidation { json_pointer, .. } => {
                assert_eq!(json_pointer, expected_ptr, "config={cfg_json}");
            }
            other => panic!("config={cfg_json}: expected SchemaValidation, got {other:?}"),
        }
    }

    // Check cycle_strokes suggestion on invalid integer (e.g., 3 -> "4", 1 -> "2").
    for (bad_s, expected_sugg) in [(1, "2"), (3, "4"), (6, "4")] {
        let p = parse_patch_json(&single_piston_patch_json(
            &format!(r#"{{ "cycle_strokes": {bad_s} }}"#),
            "{}",
        ))
        .unwrap();
        match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
            GraphError::SchemaValidation {
                json_pointer,
                suggestion,
                ..
            } => {
                assert_eq!(json_pointer, "/nodes/n/config/cycle_strokes");
                assert_eq!(suggestion.as_deref(), Some(expected_sugg));
            }
            other => panic!("expected SchemaValidation, got {other:?}"),
        }
    }

    // Out-of-bounds runtime params rejected during validate_patch (Exit Code 3).
    for (param_name, bad_val) in [
        ("rpm", "399.0"),
        ("rpm", "20001.0"),
        ("exhaust_temp_k", "349.0"),
        ("muffler_damping", "0.04"),
        ("overrun_pops", "1.1"),
    ] {
        let p = parse_patch_json(&single_piston_patch_json(
            "{}",
            &format!(r#"{{ "{param_name}": {bad_val} }}"#),
        ))
        .unwrap();
        match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
            GraphError::SchemaValidation { json_pointer, .. } => {
                assert_eq!(json_pointer, format!("/nodes/n/params/{param_name}"));
            }
            other => panic!("expected SchemaValidation for {param_name}={bad_val}, got {other:?}"),
        }
    }
}

// ============================================================================
// 4. Full 22-Node Schema Parity, Descriptors & param_id / set_param_by_id
// ============================================================================

#[test]
fn full_22_node_registry_schema_descriptor_and_param_id_parity() {
    // Individual phase registration helpers sum cleanly to 10 + 8 + 3 + 1 = 22.
    let mut r_p1 = NodeRegistry::new();
    register_phase1_builtins(&mut r_p1);
    assert_eq!(r_p1.len(), 10);

    let mut r_p2 = NodeRegistry::new();
    register_phase2_builtins(&mut r_p2);
    assert_eq!(r_p2.len(), 8);

    let mut r_p3a = NodeRegistry::new();
    register_phase3a_builtins(&mut r_p3a);
    assert_eq!(r_p3a.len(), 3);

    let mut r_p3b = NodeRegistry::new();
    register_phase3b_builtins(&mut r_p3b);
    assert_eq!(r_p3b.len(), 1);
    assert!(r_p3b.contains("PistonEngine1D"));

    // Direct factory export from physfx_graph root works in standalone registry.
    let mut r_direct = NodeRegistry::new();
    r_direct.register(PistonEngine1DFactory);
    assert_eq!(r_direct.len(), 1);
    assert!(r_direct.contains("PistonEngine1D"));

    let mut r_all = NodeRegistry::new();
    register_all_builtins(&mut r_all);
    assert_eq!(r_all.len(), 23);

    let reg = default_registry();
    assert_eq!(reg.len(), 23);

    // Deterministic descriptor parity between all_node_descriptors() and default_registry().descriptors().
    let catalog_a = all_node_descriptors();
    let catalog_b = all_node_descriptors();
    assert_eq!(catalog_a.len(), 23);
    let catalog_names_a: Vec<&str> = catalog_a.iter().map(|d| d.type_name).collect();
    let catalog_names_b: Vec<&str> = catalog_b.iter().map(|d| d.type_name).collect();
    assert_eq!(catalog_names_a, catalog_names_b);

    let reg_descs_a: Vec<&str> = reg.descriptors().iter().map(|d| d.type_name).collect();
    let reg_descs_b: Vec<&str> = reg.descriptors().iter().map(|d| d.type_name).collect();
    assert_eq!(reg_descs_a.len(), 23);
    assert_eq!(reg_descs_a, reg_descs_b);

    let expected_set: BTreeSet<&str> = ALL_23_NODES.into_iter().collect();
    let catalog_set: BTreeSet<&str> = catalog_names_a.into_iter().collect();
    let reg_set: BTreeSet<&str> = reg_descs_a.into_iter().collect();
    assert_eq!(catalog_set, expected_set);
    assert_eq!(reg_set, expected_set);

    // Complete Draft 2020-12 JSON Schema verification for PistonEngine1D.
    let piston_schema = reg.node_json_schema("PistonEngine1D").unwrap();
    assert_eq!(
        piston_schema["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    assert_eq!(piston_schema["title"], "PistonEngine1D");
    assert_eq!(
        piston_schema["properties"]["type"]["const"],
        "PistonEngine1D"
    );
    assert_eq!(
        piston_schema["properties"]["config"]["additionalProperties"],
        false
    );
    assert_eq!(
        piston_schema["properties"]["params"]["additionalProperties"],
        false
    );

    let cfg = &piston_schema["properties"]["config"]["properties"];
    assert_eq!(cfg["cycle_strokes"]["type"], "integer");
    assert_eq!(cfg["cycle_strokes"]["enum"], json!([2, 4]));
    assert_eq!(cfg["cycle_strokes"]["default"], 4);

    assert_eq!(cfg["cylinders"]["type"], "integer");
    assert_eq!(cfg["cylinders"]["minimum"], 1);
    assert_eq!(cfg["cylinders"]["maximum"], 16);
    assert_eq!(cfg["cylinders"]["default"], 8);

    assert_eq!(cfg["firing_angles_deg"]["type"], "array");
    assert_eq!(cfg["firing_angles_deg"]["default"], json!([]));
    assert_eq!(cfg["firing_angles_deg"]["maxItems"], 16);
    assert_eq!(cfg["firing_angles_deg"]["items"]["type"], "number");
    assert_eq!(cfg["firing_angles_deg"]["items"]["minimum"], 0.0);
    assert_eq!(cfg["firing_angles_deg"]["items"]["exclusiveMaximum"], 720.0);

    assert_eq!(cfg["displacement_cc"]["type"], "number");
    assert_eq!(cfg["displacement_cc"]["minimum"], 50.0);
    assert_eq!(cfg["displacement_cc"]["maximum"], 25000.0);
    assert_eq!(cfg["displacement_cc"]["default"], 5000.0);

    assert_eq!(cfg["header_lengths_m"]["type"], "array");
    assert_eq!(cfg["header_lengths_m"]["default"], json!([]));
    assert_eq!(cfg["header_lengths_m"]["maxItems"], 16);
    assert_eq!(cfg["header_lengths_m"]["items"]["type"], "number");
    assert_eq!(cfg["header_lengths_m"]["items"]["minimum"], 0.05);
    assert_eq!(cfg["header_lengths_m"]["items"]["maximum"], 5.0);

    assert_eq!(cfg["muffler_volumes_l"]["type"], "array");
    assert_eq!(cfg["muffler_volumes_l"]["default"], json!([6.0, 10.0]));
    assert_eq!(cfg["muffler_volumes_l"]["maxItems"], 4);
    assert_eq!(cfg["muffler_volumes_l"]["items"]["type"], "number");
    assert_eq!(cfg["muffler_volumes_l"]["items"]["minimum"], 0.2);
    assert_eq!(cfg["muffler_volumes_l"]["items"]["maximum"], 100.0);

    assert_eq!(cfg["oversample_factor"]["type"], "integer");
    assert_eq!(cfg["oversample_factor"]["enum"], json!([1, 2, 4, 8]));
    assert_eq!(cfg["oversample_factor"]["default"], 4);

    let piston_params = piston_schema["properties"]["params"]["properties"]
        .as_object()
        .unwrap();
    assert_eq!(piston_params.len(), 8);
    for expected in [
        "rpm",
        "throttle",
        "load",
        "exhaust_temp_k",
        "muffler_damping",
        "intake_mix",
        "mech_mix",
        "overrun_pops",
    ] {
        assert!(
            piston_params.contains_key(expected),
            "PistonEngine1D schema missing param `{expected}`"
        );
    }

    // Combined schemas cover all 23 nodes deterministically.
    let all_nodes = all_nodes_json_schema(&reg);
    assert_eq!(all_nodes, reg.all_nodes_json_schema());
    assert_eq!(
        all_nodes["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    assert_eq!(all_nodes["nodes"].as_object().unwrap().len(), 23);
    assert_eq!(all_nodes["oneOf"].as_array().unwrap().len(), 23);
    assert_eq!(all_nodes["$defs"].as_object().unwrap().len(), 24); // ExprString + 23 nodes
    assert_eq!(all_nodes["nodes"]["PistonEngine1D"], piston_schema);

    let bundle = full_schema_bundle(&reg);
    assert_eq!(
        bundle["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    assert_eq!(bundle["schema_version"], "2.0");
    assert_eq!(bundle["nodes"].as_object().unwrap().len(), 23);
    assert_eq!(bundle["nodes"]["PistonEngine1D"], piston_schema);

    // Verify all 23 nodes have complete Draft 2020-12 schemas and matching runtime
    // `param_id` + `set_param_by_id` across every declared `ParamSpecMeta`.
    for node_name in ALL_23_NODES {
        let schema = reg
            .node_json_schema(node_name)
            .unwrap_or_else(|| panic!("missing schema for `{node_name}`"));
        assert_eq!(
            schema["$schema"],
            "https://json-schema.org/draft/2020-12/schema"
        );
        assert_eq!(schema["title"], node_name);
        assert_eq!(schema["properties"]["type"]["const"], node_name);
        assert_eq!(
            schema["properties"]["config"]["additionalProperties"],
            false
        );
        assert_eq!(
            schema["properties"]["params"]["additionalProperties"],
            false
        );

        let params_obj = schema["properties"]["params"]["properties"]
            .as_object()
            .unwrap();
        let factory = reg.get(node_name).unwrap();
        let info = factory.schema_info();
        assert_eq!(
            params_obj.len(),
            info.params.len(),
            "{node_name} param count mismatch"
        );

        let mut node = factory
            .instantiate(&BTreeMap::new(), &BTreeMap::new())
            .unwrap();
        assert_eq!(node.descriptor().type_name, node_name);

        for meta in info.params {
            let pschema = &params_obj[meta.name];
            let one_of = pschema["oneOf"].as_array().unwrap();
            assert_eq!(one_of.len(), 2, "{node_name}.{}", meta.name);
            assert_eq!(one_of[0]["type"], "number");
            assert_eq!(one_of[1]["$ref"], "#/$defs/ExprString");

            let pid = node.param_id(meta.name).unwrap_or_else(|| {
                panic!("{node_name}: missing runtime param_id for `{}`", meta.name)
            });
            node.set_param_by_id(pid, meta.default).unwrap_or_else(|e| {
                panic!("{node_name}: set_param_by_id({}) failed: {e}", meta.name)
            });
            if node_name == "PistonEngine1D" {
                node.set_param_by_id(pid, meta.min).unwrap_or_else(|e| {
                    panic!(
                        "{node_name}: set_param_by_id({}, min={}) failed: {e}",
                        meta.name, meta.min
                    )
                });
                node.set_param_by_id(pid, meta.max).unwrap_or_else(|e| {
                    panic!(
                        "{node_name}: set_param_by_id({}, max={}) failed: {e}",
                        meta.name, meta.max
                    )
                });
                assert!(
                    node.set_param_by_id(pid, meta.max + 1.0).is_err(),
                    "{node_name}: expected out-of-range error for `{}`",
                    meta.name
                );
                node.set_param_by_id(pid, meta.default).unwrap();
            }
        }
    }

    // Verify all_nodes_json_schema keys match exact sorted order of ALL_22_NODES.
    let expected_sorted: Vec<&str> = expected_set.iter().copied().collect();
    let schema_keys: Vec<&str> = all_nodes["nodes"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(schema_keys, expected_sorted);

    // Ensure full schema bundle serializes cleanly.
    assert!(serde_json::to_string(&json!(bundle)).unwrap().len() > 10_000);
}
