//! End-to-end Phase 3A integration tests exercising the 3 new built-in DSP nodes
//! (`RotorBladeBank`, `TurbineSpool`, `MinnaertBubbleStream`) through `default_registry()`,
//! multi-`PeriodicSource` maximum-period locking (`CompiledGraph::fundamental_period_s`),
//! full 22-node Draft 2020-12 JSON Schema & `param_id`/`set_param_by_id` parity, and strict
//! init-time config range validation & RFC 6901 JSON Pointer Levenshtein typo diagnostics.

use std::collections::{BTreeMap, BTreeSet};

use physfx_core::math::db_to_lin;
use physfx_core::signal::AudioSlice;
use physfx_graph::{
    CompiledGraph, GraphError, NodeRegistry, all_node_descriptors, all_nodes_json_schema,
    default_registry, full_schema_bundle, parse_patch_json, register_all_builtins,
    register_phase1_builtins, register_phase2_builtins, register_phase3a_builtins,
    register_phase3b_builtins, validate_patch,
};
use serde_json::{Value, json};

const PHASE3A_NODES: [&str; 3] = ["RotorBladeBank", "TurbineSpool", "MinnaertBubbleStream"];

const ALL_BUILTIN_NODES: [&str; 23] = [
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

fn single_node_patch_json(
    node_type: &str,
    config_json: &str,
    params_json: &str,
    output_endpoint: &str,
) -> String {
    format!(
        r#"{{
          "schema_version": "2.0",
          "meta": {{ "name": "phase3a_diag_test", "category": "test" }},
          "render": {{ "sample_rate": 48000, "channels": 2, "duration_s": 0.1, "seed": 1 }},
          "nodes": {{
            "n": {{
              "type": "{node_type}",
              "config": {config_json},
              "params": {params_json}
            }},
            "sink": {{
              "type": "utility.Noise",
              "config": {{}},
              "params": {{}}
            }}
          }},
          "connections": [],
          "outputs": {{ "main": "{output_endpoint}" }}
        }}"#
    )
}

// ============================================================================
// 1. Twin-Rotor Helicopter Graph & Multi-PeriodicSource Maximum Period Lock
// ============================================================================

#[test]
fn twin_rotor_helicopter_locks_max_fundamental_period_and_renders_deterministically() {
    let reg = default_registry();

    // Intentionally name the fast tail rotor (`a_tail_rotor`, 1600 RPM) alphabetically before
    // the slow main rotor (`z_main_rotor`, 320 RPM) so topological sort places `a_tail_rotor`
    // first. `CompiledGraph::fundamental_period_s()` MUST still return `Some(60.0 / 320.0)`.
    let twin_rotor_json = r#"{
      "schema_version": "2.0",
      "meta": {
        "name": "twin_rotor_helicopter_approach",
        "category": "vehicle.helicopter",
        "description": "Twin-rotor helicopter combining fast tail rotor (1600 RPM) and slower main rotor (320 RPM)"
      },
      "render": {
        "sample_rate": 48000,
        "channels": 2,
        "duration_s": 0.5,
        "seed": 31337
      },
      "macros": {
        "main_rpm": { "default": 320.0, "min": 150.0, "max": 600.0 },
        "descent_mps": { "default": 5.5, "min": -15.0, "max": 15.0 }
      },
      "nodes": {
        "a_tail_rotor": {
          "type": "RotorBladeBank",
          "config": { "blade_count": 4, "blade_radius_m": 1.1 },
          "params": {
            "rpm": 1600.0,
            "collective_pitch_deg": 7.5,
            "airspeed_mps": 40.0,
            "descent_rate_mps": 0.0,
            "bvi_intensity": 0.1
          }
        },
        "z_main_rotor": {
          "type": "RotorBladeBank",
          "config": { "blade_count": 4, "blade_radius_m": 5.5 },
          "params": {
            "rpm": "macros.main_rpm",
            "collective_pitch_deg": 10.5,
            "airspeed_mps": 45.0,
            "descent_rate_mps": "macros.descent_mps",
            "bvi_intensity": 0.75
          }
        },
        "pan": {
          "type": "SpatialPanner",
          "config": { "enable_itd": true },
          "params": { "azimuth_deg": -15.0, "width": 1.0 }
        },
        "master": {
          "type": "GameFeelMaster",
          "config": { "oversample_factor": 4, "lookahead_ms": 2.0 },
          "params": {
            "mic_sensitivity_spl_db": 124.0,
            "mic_overload": 0.25,
            "true_peak_dbtp": -1.0
          }
        }
      },
      "connections": [
        { "from": "a_tail_rotor.out", "to": "pan.in", "gain_db": -6.0 },
        { "from": "z_main_rotor.out", "to": "pan.in", "gain_db": 0.0 },
        { "from": "pan.out", "to": "master.in", "gain_db": 0.0 }
      ],
      "outputs": {
        "main": "master.out",
        "main_rotor": "z_main_rotor.out",
        "tail_rotor": "a_tail_rotor.out"
      }
    }"#;

    let patch = parse_patch_json(twin_rotor_json).unwrap();
    validate_patch(&patch, &reg, &BTreeMap::new()).unwrap();

    let mut graph_a = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    let mut graph_b = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();

    // Confirm topological execution order genuinely places `a_tail_rotor` before `z_main_rotor`.
    let order = graph_a.execution_order();
    let tail_pos = order.iter().position(|&id| id == "a_tail_rotor").unwrap();
    let main_pos = order.iter().position(|&id| id == "z_main_rotor").unwrap();
    assert!(
        tail_pos < main_pos,
        "expected a_tail_rotor before z_main_rotor in topo order, got {order:?}"
    );

    // fundamental_period_s() MUST lock onto the slower main rotor (60.0 / 320.0 = 0.1875 s),
    // NOT the faster tail rotor (60.0 / 1600.0 = 0.0375 s).
    let expected_main_period = 60.0 / 320.0;
    let actual_period = graph_a
        .fundamental_period_s()
        .expect("twin-rotor graph must expose fundamental_period_s");
    assert!(
        (actual_period - expected_main_period).abs() < 1e-12,
        "expected main rotor period {expected_main_period}, got {actual_period}"
    );

    // Macro override changing main_rpm to 250.0 updates fundamental_period_s() to 60.0 / 250.0.
    let mut slow_overrides = BTreeMap::new();
    slow_overrides.insert("main_rpm".to_string(), 250.0);
    let graph_slow = CompiledGraph::compile(&patch, &reg, &slow_overrides, 0).unwrap();
    assert!(
        (graph_slow.fundamental_period_s().unwrap() - (60.0 / 250.0)).abs() < 1e-12,
        "expected macro-overridden main rotor period 0.24 s, got {:?}",
        graph_slow.fundamental_period_s()
    );

    // Reverse naming (`a_main_rotor` + `z_tail_rotor`) returns the exact same period.
    let reversed_json = twin_rotor_json
        .replace("a_tail_rotor", "z_tail_rotor")
        .replace("z_main_rotor", "a_main_rotor");
    let reversed_patch = parse_patch_json(&reversed_json).unwrap();
    let graph_rev = CompiledGraph::compile(&reversed_patch, &reg, &BTreeMap::new(), 0).unwrap();
    assert!((graph_rev.fundamental_period_s().unwrap() - expected_main_period).abs() < 1e-12);

    // Exact PDC latency: GameFeelMaster(4x = 55, lookahead 2.0 ms @ 48 kHz = 96) => 151.
    assert_eq!(
        graph_a.total_pdc_latency_samples(),
        physfx_core::oversample::OversampleFactor::X4.round_trip_latency_samples() + 96
    );

    // Render 9600 frames (200 ms, > 1 full main-rotor revolution) and verify finite, non-silent,
    // ceiling-bounded, and bit-identical deterministic output.
    let (l_a, r_a) = render_stereo(&mut graph_a, 9_600, 64);
    assert!(l_a.iter().all(|s| s.is_finite()));
    assert!(r_a.iter().all(|s| s.is_finite()));
    let peak = peak_abs_f32(&l_a).max(peak_abs_f32(&r_a));
    assert!(
        peak > 0.05 && (peak as f64) <= db_to_lin(-0.9),
        "expected mastered twin-rotor peak in (0.05, -0.9 dBTP], got {peak}"
    );
    assert!(rms_f32(&l_a) > 0.01 && rms_f32(&r_a) > 0.01);

    let (l_b, r_b) = render_stereo(&mut graph_b, 9_600, 64);
    assert_eq!(l_a, l_b);
    assert_eq!(r_a, r_b);

    graph_b.reset();
    let (l_reset, r_reset) = render_stereo(&mut graph_b, 9_600, 64);
    assert_eq!(l_a, l_reset);
    assert_eq!(r_a, r_reset);
}

#[test]
fn heterogeneous_periodic_sources_select_maximum_period_regardless_of_node_order() {
    let reg = default_registry();

    // `a_turbine` (n1_rpm = 3600 -> 0.016667 s) sorts before `z_rotor` (rpm = 480 -> 0.125 s).
    let json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "mixed_periodic_sources", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.2, "seed": 7 },
      "nodes": {
        "a_turbine": {
          "type": "TurbineSpool",
          "config": { "fan_blades": 20, "fan_radius_m": 0.7 },
          "params": { "n1_rpm": 3600.0, "n2_rpm": 12000.0 }
        },
        "b_bubbles": {
          "type": "MinnaertBubbleStream",
          "config": { "max_voices": 16 },
          "params": { "bubble_rate_hz": 50.0 }
        },
        "z_rotor": {
          "type": "RotorBladeBank",
          "config": { "blade_count": 3, "blade_radius_m": 4.0 },
          "params": { "rpm": 480.0 }
        },
        "sum": {
          "type": "utility.Filter",
          "config": { "filter_type": "LowPass", "slope_db_oct": 12 },
          "params": { "cutoff_hz": 12000.0 }
        }
      },
      "connections": [
        { "from": "a_turbine.out", "to": "sum.in" },
        { "from": "b_bubbles.out", "to": "sum.in" },
        { "from": "z_rotor.out", "to": "sum.in" }
      ],
      "outputs": { "main": "sum.out" }
    }"#;

    let patch = parse_patch_json(json).unwrap();
    let graph = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    assert!((graph.fundamental_period_s().unwrap() - (60.0 / 480.0)).abs() < 1e-12);
}

// ============================================================================
// 2. TurbineSpool Integration: PeriodicSource, Audio, Schema & Validation
// ============================================================================

#[test]
fn turbine_spool_graph_fundamental_period_render_and_schema() {
    let reg = default_registry();

    let turbine_json = r#"{
      "schema_version": "2.0",
      "meta": {
        "name": "turbofan_afterburner_pass",
        "category": "vehicle.jet"
      },
      "render": {
        "sample_rate": 48000,
        "channels": 1,
        "duration_s": 0.25,
        "seed": 4242
      },
      "macros": {
        "throttle": { "default": 0.75, "min": 0.0, "max": 1.0 }
      },
      "nodes": {
        "jet": {
          "type": "TurbineSpool",
          "config": { "fan_blades": 24, "fan_radius_m": 0.90 },
          "params": {
            "n1_rpm": "2400.0 + 3200.0 * macros.throttle",
            "n2_rpm": "8000.0 + 10000.0 * macros.throttle",
            "exhaust_mach": 1.35,
            "observer_angle_deg": 45.0,
            "afterburner_mix": 0.6,
            "surge_depth": 0.25
          }
        }
      },
      "connections": [],
      "outputs": { "main": "jet.out" }
    }"#;

    let patch = parse_patch_json(turbine_json).unwrap();
    validate_patch(&patch, &reg, &BTreeMap::new()).unwrap();

    // Nominal throttle = 0.75 => n1_rpm = 2400 + 2400 = 4800 RPM => period = 60 / 4800 = 0.0125 s.
    let mut g1 = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    let mut g2 = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    assert!((g1.fundamental_period_s().unwrap() - (60.0 / 4800.0)).abs() < 1e-12);

    // Macro override throttle = 0.25 => n1_rpm = 3200 RPM => period = 60 / 3200 = 0.01875 s.
    let mut idle_overrides = BTreeMap::new();
    idle_overrides.insert("throttle".to_string(), 0.25);
    let g_idle = CompiledGraph::compile(&patch, &reg, &idle_overrides, 0).unwrap();
    assert!((g_idle.fundamental_period_s().unwrap() - (60.0 / 3200.0)).abs() < 1e-12);

    let pcm1 = render_mono(&mut g1, 4_800, 64);
    let pcm2 = render_mono(&mut g2, 4_800, 64);
    assert!(pcm1.iter().all(|s| s.is_finite()));
    assert!(
        peak_abs_f32(&pcm1) > 1.0,
        "expected calibrated Pa turbine output"
    );
    assert_eq!(pcm1, pcm2);

    g2.reset();
    let pcm_reset = render_mono(&mut g2, 4_800, 64);
    assert_eq!(pcm1, pcm_reset);

    // Draft 2020-12 JSON Schema verification for TurbineSpool.
    let schema = reg.node_json_schema("TurbineSpool").unwrap();
    assert_eq!(
        schema["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    assert_eq!(schema["title"], "TurbineSpool");
    assert_eq!(schema["properties"]["type"]["const"], "TurbineSpool");
    assert_eq!(
        schema["properties"]["config"]["additionalProperties"],
        false
    );
    let cfg_props = &schema["properties"]["config"]["properties"];
    assert_eq!(cfg_props["fan_blades"]["type"], "integer");
    assert_eq!(cfg_props["fan_blades"]["minimum"], 8);
    assert_eq!(cfg_props["fan_blades"]["maximum"], 64);
    assert_eq!(cfg_props["fan_blades"]["default"], 22);
    assert_eq!(cfg_props["fan_radius_m"]["type"], "number");
    assert_eq!(cfg_props["fan_radius_m"]["minimum"], 0.05);
    assert_eq!(cfg_props["fan_radius_m"]["maximum"], 2.5);
    assert_eq!(cfg_props["fan_radius_m"]["default"], 0.85);

    let params = schema["properties"]["params"]["properties"]
        .as_object()
        .unwrap();
    for expected in [
        "n1_rpm",
        "n2_rpm",
        "exhaust_mach",
        "observer_angle_deg",
        "afterburner_mix",
        "surge_depth",
    ] {
        assert!(params.contains_key(expected), "missing param `{expected}`");
    }
}

// ============================================================================
// 3. MinnaertBubbleStream Integration: Audio, Saturation, Schema & Exit 3 Validation
// ============================================================================

#[test]
fn minnaert_bubble_stream_graph_render_non_periodic_and_schema() {
    let reg = default_registry();

    let bubble_json = r#"{
      "schema_version": "2.0",
      "meta": {
        "name": "mountain_brook_bubbles",
        "category": "ambience.water"
      },
      "render": {
        "sample_rate": 48000,
        "channels": 2,
        "duration_s": 0.25,
        "seed": 9001
      },
      "nodes": {
        "stream": {
          "type": "MinnaertBubbleStream",
          "config": {
            "max_voices": 64,
            "fluid_density_kg_m3": 998.0,
            "surface_tension": 0.0728
          },
          "params": {
            "bubble_rate_hz": 350.0,
            "radius_min_mm": 0.6,
            "radius_max_mm": 5.0,
            "radius_exponent": 2.4,
            "chirp_rate": 0.22,
            "flow_turbulence": 0.35,
            "submersion_depth_m": 0.08,
            "pressure_scale_pa": 3.0
          }
        },
        "pan": {
          "type": "SpatialPanner",
          "config": { "enable_itd": true },
          "params": { "azimuth_deg": 10.0, "width": 1.0 }
        }
      },
      "connections": [
        { "from": "stream.out", "to": "pan.in" }
      ],
      "outputs": { "main": "pan.out" }
    }"#;

    let patch = parse_patch_json(bubble_json).unwrap();
    validate_patch(&patch, &reg, &BTreeMap::new()).unwrap();

    let mut g1 = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    let mut g2 = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();

    // Stochastic bubble stream is NOT a PeriodicSource -> fundamental_period_s() == None.
    assert_eq!(g1.fundamental_period_s(), None);

    let (l1, r1) = render_stereo(&mut g1, 4_800, 64);
    let (l2, r2) = render_stereo(&mut g2, 4_800, 64);
    assert!(l1.iter().all(|s| s.is_finite()) && r1.iter().all(|s| s.is_finite()));
    assert!(peak_abs_f32(&l1).max(peak_abs_f32(&r1)) > 0.1);
    assert_eq!(l1, l2);
    assert_eq!(r1, r2);

    g2.reset();
    let (l_reset, r_reset) = render_stereo(&mut g2, 4_800, 64);
    assert_eq!(l1, l_reset);
    assert_eq!(r1, r_reset);

    // Draft 2020-12 JSON Schema verification for MinnaertBubbleStream.
    let schema = reg.node_json_schema("MinnaertBubbleStream").unwrap();
    assert_eq!(
        schema["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    assert_eq!(schema["title"], "MinnaertBubbleStream");
    assert_eq!(
        schema["properties"]["type"]["const"],
        "MinnaertBubbleStream"
    );
    assert_eq!(
        schema["properties"]["config"]["additionalProperties"],
        false
    );
    let cfg_props = &schema["properties"]["config"]["properties"];
    assert_eq!(cfg_props["max_voices"]["type"], "integer");
    assert_eq!(cfg_props["max_voices"]["minimum"], 1);
    assert_eq!(cfg_props["max_voices"]["maximum"], 128);
    assert_eq!(cfg_props["max_voices"]["default"], 64);
    assert_eq!(cfg_props["fluid_density_kg_m3"]["type"], "number");
    assert_eq!(cfg_props["fluid_density_kg_m3"]["minimum"], 500.0);
    assert_eq!(cfg_props["fluid_density_kg_m3"]["maximum"], 2000.0);
    assert_eq!(cfg_props["fluid_density_kg_m3"]["default"], 998.0);
    assert_eq!(cfg_props["surface_tension"]["type"], "number");
    assert_eq!(cfg_props["surface_tension"]["minimum"], 0.005);
    assert_eq!(cfg_props["surface_tension"]["maximum"], 0.5);
    assert_eq!(cfg_props["surface_tension"]["default"], 0.0728);

    let params = schema["properties"]["params"]["properties"]
        .as_object()
        .unwrap();
    for expected in [
        "bubble_rate_hz",
        "radius_min_mm",
        "radius_max_mm",
        "radius_exponent",
        "chirp_rate",
        "flow_turbulence",
        "submersion_depth_m",
        "pressure_scale_pa",
    ] {
        assert!(params.contains_key(expected), "missing param `{expected}`");
    }
}

// ============================================================================
// 4. Config Range Validation, Typo Hints & Cross-Boundary Diagnostics (Phase 3A)
// ============================================================================

#[test]
fn all_3_phase3a_nodes_report_exact_json_pointers_typo_hints_and_range_errors() {
    let reg = default_registry();

    // (node_type, bad_cfg_key, expect_cfg_sugg, bad_param_key, expect_param_sugg)
    let typo_cases: [(&str, &str, &str, &str, &str); 3] = [
        (
            "RotorBladeBank",
            "blade_cont",
            "blade_count",
            "bvi_intensit",
            "bvi_intensity",
        ),
        (
            "TurbineSpool",
            "fan_blads",
            "fan_blades",
            "exhaust_mah",
            "exhaust_mach",
        ),
        (
            "MinnaertBubbleStream",
            "max_voics",
            "max_voices",
            "bubble_rate_h",
            "bubble_rate_hz",
        ),
    ];

    for (node_type, bad_cfg, expect_cfg, bad_param, expect_param) in typo_cases {
        // Unknown config key via validate_patch (Exit Code 3)
        let cfg_patch = parse_patch_json(&single_node_patch_json(
            node_type,
            &format!(r#"{{ "{bad_cfg}": 4 }}"#),
            "{}",
            "sink.out",
        ))
        .unwrap();
        match validate_patch(&cfg_patch, &reg, &BTreeMap::new()).unwrap_err() {
            GraphError::SchemaValidation {
                json_pointer,
                suggestion,
                ..
            } => {
                assert_eq!(
                    json_pointer,
                    format!("/nodes/n/config/{bad_cfg}"),
                    "{node_type}"
                );
                assert_eq!(suggestion.as_deref(), Some(expect_cfg), "{node_type}");
            }
            other => panic!("{node_type}: expected SchemaValidation, got {other:?}"),
        }

        // Direct factory.validate_config
        let mut raw_cfg = BTreeMap::new();
        raw_cfg.insert(bad_cfg.to_string(), Value::from(4));
        match reg
            .get(node_type)
            .unwrap()
            .validate_config("n", &raw_cfg)
            .unwrap_err()
        {
            GraphError::SchemaValidation {
                json_pointer,
                suggestion,
                ..
            } => {
                assert_eq!(
                    json_pointer,
                    format!("/nodes/n/config/{bad_cfg}"),
                    "{node_type}"
                );
                assert_eq!(suggestion.as_deref(), Some(expect_cfg), "{node_type}");
            }
            other => panic!("{node_type} direct validate_config: got {other:?}"),
        }

        // Unknown param key via validate_patch (Exit Code 3)
        let param_patch = parse_patch_json(&single_node_patch_json(
            node_type,
            "{}",
            &format!(r#"{{ "{bad_param}": 1.0 }}"#),
            "sink.out",
        ))
        .unwrap();
        match validate_patch(&param_patch, &reg, &BTreeMap::new()).unwrap_err() {
            GraphError::SchemaValidation {
                json_pointer,
                suggestion,
                ..
            } => {
                assert_eq!(
                    json_pointer,
                    format!("/nodes/n/params/{bad_param}"),
                    "{node_type}"
                );
                assert_eq!(suggestion.as_deref(), Some(expect_param), "{node_type}");
            }
            other => panic!("{node_type}: expected SchemaValidation, got {other:?}"),
        }
    }

    // Additional config field typo checks covering every single config key across all 3 nodes.
    let extra_cfg_typos = [
        ("RotorBladeBank", "blade_radus_m", "blade_radius_m"),
        ("TurbineSpool", "fan_radis_m", "fan_radius_m"),
        (
            "MinnaertBubbleStream",
            "fluid_density_kg_m",
            "fluid_density_kg_m3",
        ),
        ("MinnaertBubbleStream", "surface_tensio", "surface_tension"),
    ];
    for (node_type, bad_cfg, expect_cfg) in extra_cfg_typos {
        let p = parse_patch_json(&single_node_patch_json(
            node_type,
            &format!(r#"{{ "{bad_cfg}": 1.0 }}"#),
            "{}",
            "sink.out",
        ))
        .unwrap();
        match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
            GraphError::SchemaValidation {
                json_pointer,
                suggestion,
                ..
            } => {
                assert_eq!(json_pointer, format!("/nodes/n/config/{bad_cfg}"));
                assert_eq!(suggestion.as_deref(), Some(expect_cfg));
            }
            other => panic!("{node_type}: expected SchemaValidation, got {other:?}"),
        }
    }

    // Strict config range & type checks rejected during validate_patch (Exit Code 3).
    let bad_configs: [(&str, &str, &str); 18] = [
        // RotorBladeBank
        (
            "RotorBladeBank",
            r#"{ "blade_count": 1 }"#,
            "/nodes/n/config/blade_count",
        ),
        (
            "RotorBladeBank",
            r#"{ "blade_count": 13 }"#,
            "/nodes/n/config/blade_count",
        ),
        (
            "RotorBladeBank",
            r#"{ "blade_count": "4" }"#,
            "/nodes/n/config/blade_count",
        ),
        (
            "RotorBladeBank",
            r#"{ "blade_radius_m": 0.19 }"#,
            "/nodes/n/config/blade_radius_m",
        ),
        (
            "RotorBladeBank",
            r#"{ "blade_radius_m": 25.1 }"#,
            "/nodes/n/config/blade_radius_m",
        ),
        (
            "RotorBladeBank",
            r#"{ "blade_radius_m": "5.5" }"#,
            "/nodes/n/config/blade_radius_m",
        ),
        // TurbineSpool
        (
            "TurbineSpool",
            r#"{ "fan_blades": 7 }"#,
            "/nodes/n/config/fan_blades",
        ),
        (
            "TurbineSpool",
            r#"{ "fan_blades": 65 }"#,
            "/nodes/n/config/fan_blades",
        ),
        (
            "TurbineSpool",
            r#"{ "fan_blades": 22.5 }"#,
            "/nodes/n/config/fan_blades",
        ),
        (
            "TurbineSpool",
            r#"{ "fan_radius_m": 0.04 }"#,
            "/nodes/n/config/fan_radius_m",
        ),
        (
            "TurbineSpool",
            r#"{ "fan_radius_m": 2.6 }"#,
            "/nodes/n/config/fan_radius_m",
        ),
        // MinnaertBubbleStream
        (
            "MinnaertBubbleStream",
            r#"{ "max_voices": 0 }"#,
            "/nodes/n/config/max_voices",
        ),
        (
            "MinnaertBubbleStream",
            r#"{ "max_voices": 129 }"#,
            "/nodes/n/config/max_voices",
        ),
        (
            "MinnaertBubbleStream",
            r#"{ "max_voices": -4 }"#,
            "/nodes/n/config/max_voices",
        ),
        (
            "MinnaertBubbleStream",
            r#"{ "fluid_density_kg_m3": 499.0 }"#,
            "/nodes/n/config/fluid_density_kg_m3",
        ),
        (
            "MinnaertBubbleStream",
            r#"{ "fluid_density_kg_m3": 2001.0 }"#,
            "/nodes/n/config/fluid_density_kg_m3",
        ),
        (
            "MinnaertBubbleStream",
            r#"{ "surface_tension": 0.004 }"#,
            "/nodes/n/config/surface_tension",
        ),
        (
            "MinnaertBubbleStream",
            r#"{ "surface_tension": 0.51 }"#,
            "/nodes/n/config/surface_tension",
        ),
    ];

    for (node_type, cfg_json, expected_ptr) in bad_configs {
        let p = parse_patch_json(&single_node_patch_json(
            node_type, cfg_json, "{}", "sink.out",
        ))
        .unwrap();
        match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
            GraphError::SchemaValidation { json_pointer, .. } => {
                assert_eq!(json_pointer, expected_ptr, "{node_type}: {cfg_json}");
            }
            other => panic!("{node_type} ({cfg_json}): expected SchemaValidation, got {other:?}"),
        }
    }

    // Cross-boundary hints: param placed in config & config placed in params.
    let cross_param_in_cfg = [
        ("RotorBladeBank", "rpm", 320.0),
        ("TurbineSpool", "n1_rpm", 3600.0),
        ("MinnaertBubbleStream", "bubble_rate_hz", 85.0),
    ];
    for (node_type, param_name, val) in cross_param_in_cfg {
        let p = parse_patch_json(&single_node_patch_json(
            node_type,
            &format!(r#"{{ "{param_name}": {val} }}"#),
            "{}",
            "sink.out",
        ))
        .unwrap();
        match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
            GraphError::SchemaValidation {
                json_pointer,
                message,
                ..
            } => {
                assert_eq!(json_pointer, format!("/nodes/n/config/{param_name}"));
                assert!(message.contains("params"), "{node_type}: {message}");
            }
            other => panic!("{node_type}: expected SchemaValidation, got {other:?}"),
        }
    }

    let cross_cfg_in_param = [
        ("RotorBladeBank", "blade_count", 4.0),
        ("TurbineSpool", "fan_blades", 22.0),
        ("MinnaertBubbleStream", "max_voices", 64.0),
    ];
    for (node_type, cfg_name, val) in cross_cfg_in_param {
        let p = parse_patch_json(&single_node_patch_json(
            node_type,
            "{}",
            &format!(r#"{{ "{cfg_name}": {val} }}"#),
            "sink.out",
        ))
        .unwrap();
        match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
            GraphError::SchemaValidation {
                json_pointer,
                message,
                ..
            } => {
                assert_eq!(json_pointer, format!("/nodes/n/params/{cfg_name}"));
                assert!(message.contains("config"), "{node_type}: {message}");
            }
            other => panic!("{node_type}: expected SchemaValidation, got {other:?}"),
        }
    }
}

// ============================================================================
// 5. Full 22-Node Schema Parity, Descriptors & param_id / set_param_by_id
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
    for name in PHASE3A_NODES {
        assert!(
            r_p3a.contains(name),
            "register_phase3a_builtins missing `{name}`"
        );
    }

    let mut r_p3b = NodeRegistry::new();
    register_phase3b_builtins(&mut r_p3b);
    assert_eq!(r_p3b.len(), 1);
    assert!(r_p3b.contains("PistonEngine1D"));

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

    let expected_set: BTreeSet<&str> = ALL_BUILTIN_NODES.into_iter().collect();
    let catalog_set: BTreeSet<&str> = catalog_names_a.into_iter().collect();
    let reg_set: BTreeSet<&str> = reg_descs_a.into_iter().collect();
    assert_eq!(catalog_set, expected_set);
    assert_eq!(reg_set, expected_set);

    // RotorBladeBank config schema details check.
    let rotor_schema = reg.node_json_schema("RotorBladeBank").unwrap();
    let r_cfg = &rotor_schema["properties"]["config"]["properties"];
    assert_eq!(r_cfg["blade_count"]["type"], "integer");
    assert_eq!(r_cfg["blade_count"]["minimum"], 2);
    assert_eq!(r_cfg["blade_count"]["maximum"], 12);
    assert_eq!(r_cfg["blade_count"]["default"], 4);
    assert_eq!(r_cfg["blade_radius_m"]["type"], "number");
    assert_eq!(r_cfg["blade_radius_m"]["minimum"], 0.2);
    assert_eq!(r_cfg["blade_radius_m"]["maximum"], 25.0);
    assert_eq!(r_cfg["blade_radius_m"]["default"], 5.5);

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

    let bundle = full_schema_bundle(&reg);
    assert_eq!(
        bundle["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    assert_eq!(bundle["nodes"].as_object().unwrap().len(), 23);

    // Verify all 22 nodes have complete Draft 2020-12 schemas and matching runtime
    // `param_id` + `set_param_by_id` across every declared `ParamSpecMeta`.
    for node_name in ALL_BUILTIN_NODES {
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
            if PHASE3A_NODES.contains(&node_name) {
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
                node.set_param_by_id(pid, meta.default).unwrap();
            }
        }
    }

    // Verify all_nodes_json_schema keys match exact sorted order of ALL_BUILTIN_NODES.
    let expected_sorted: Vec<&str> = expected_set.iter().copied().collect();
    let schema_keys: Vec<&str> = all_nodes["nodes"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(schema_keys, expected_sorted);

    // Ensure non-empty schema JSON serialization round-trips cleanly.
    assert!(serde_json::to_string(&json!(bundle)).unwrap().len() > 10_000);
}
