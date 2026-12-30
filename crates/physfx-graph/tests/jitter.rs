//! Comprehensive Section 3.5 Deterministic Variation Jitter tests:
//! - Exact math for all 3 distributions (`Uniform`, `NormalClamped`, `LogNormal`)
//!   × both range forms (`range_pct`, `range_abs`)
//!   × all 3 target kinds (`nodes.<id>.params.<param>`, `macros.<name>`, `events.<id>.time_s`)
//! - Strict physical bounds clamping (macros `[min, max]`, params `[min, max]`, events `[0.0, duration_s]`)
//! - Section 3.5 evaluation order (`--set` overrides -> expressions -> macro jitter -> dependent
//!   expression re-eval -> node param & event jitter), independent of JSON rule order
//! - PRNG stream isolation (`NodeRng::for_jitter`) & `seed_override` / `effective_seed()`
//! - `apply_jitter: false` Phase 1 backwards-compatibility
//! - `CompiledGraph::reset()` deterministic restoration of jittered params & event schedules
//! - Full validation matrix (Exit Code 3 `SchemaValidation`, RFC 6901 JSON Pointers, Levenshtein suggestions)

mod common;

use std::collections::BTreeMap;

use common::mock_registry;
use physfx_core::math::{clamp, exp, ln, round};
use physfx_core::node::{DspError, DspNode, PrepareContext, ProcessContext};
use physfx_core::rng::NodeRng;
use physfx_core::signal::{
    AudioSlice, NodeCategory, NodeDescriptor, PortDirection, PortSpec, PortType, SignalDomain,
};
use physfx_graph::{
    CompileOptions, CompiledGraph, GraphError, JitterDistribution, JitterRange, JitterRule,
    NodeFactory, NodeRegistry, NodeSchemaInfo, ParamSpecMeta, VariationSpec, apply_jitter_sample,
    default_registry, parse_patch_json, validate_patch,
};
use serde_json::{Value, json};

fn base_jitter_patch_json() -> &'static str {
    r#"{
      "schema_version": "2.0",
      "meta": {
        "name": "jitter_test_patch",
        "category": "test",
        "description": "Base patch for Section 3.5 variation jitter tests"
      },
      "render": {
        "sample_rate": 48000,
        "channels": 1,
        "duration_s": 0.2,
        "seed": 42019
      },
      "macros": {
        "barrel_length_m": { "default": 0.40, "min": 0.15, "max": 0.75 },
        "gain_scale": { "default": 2.0, "min": 0.5, "max": 5.0 },
        "signed_offset": { "default": 0.0, "min": -5.0, "max": 5.0 }
      },
      "events": [
        { "id": "firing_pin", "time_s": 0.002, "target": "src", "velocity": 0.7 },
        { "id": "bolt_return", "time_s": 0.050, "target": "src", "velocity": 0.9 }
      ],
      "nodes": {
        "src": {
          "type": "MockImpulseSource",
          "config": { "auto_fire": false },
          "params": { "gain": "1.0 + 2.0 * macros.barrel_length_m" }
        },
        "fx": {
          "type": "MockLatencyFx",
          "config": { "latency_samples": 4 },
          "params": { "gain": "macros.gain_scale", "bias": 0.0 }
        }
      },
      "connections": [
        { "from": "src.out", "to": "fx.in", "gain_db": 0.0 }
      ],
      "outputs": {
        "main": "fx.out"
      }
    }"#
}

fn render_mono(graph: &mut CompiledGraph, total_frames: usize, block: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(total_frames);
    let mut rem = total_frames;
    while rem > 0 {
        let n = rem.min(block);
        graph.process_block(n).unwrap();
        let AudioSlice::Mono(samples) = graph.main_output() else {
            panic!("expected mono output");
        };
        out.extend_from_slice(samples);
        rem -= n;
    }
    out
}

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
            panic!("expected stereo output");
        };
        left.extend_from_slice(l);
        right.extend_from_slice(r);
        rem -= n;
    }
    (left, right)
}

fn expected_sample(
    seed: u64,
    target: &str,
    variation_index: u32,
    base: f64,
    dist: JitterDistribution,
    range: JitterRange,
    bounds: (f64, f64),
) -> f64 {
    let mut rng = NodeRng::for_jitter(seed, target, variation_index);
    let raw = match dist {
        JitterDistribution::Uniform => {
            let u = rng.next_bipolar_f64();
            match range {
                JitterRange::Pct(p) => base * (1.0 + u * p),
                JitterRange::Abs(a) => base + u * a,
            }
        }
        JitterDistribution::NormalClamped => {
            let z = clamp(rng.next_normal_f64() / 3.0, -1.0, 1.0);
            match range {
                JitterRange::Pct(p) => base * (1.0 + z * p),
                JitterRange::Abs(a) => base + z * a,
            }
        }
        JitterDistribution::LogNormal => {
            let z = clamp(rng.next_normal_f64() / 3.0, -1.0, 1.0);
            if base > 0.0 {
                let scale = match range {
                    JitterRange::Pct(p) => exp(ln(1.0 + p) * z),
                    JitterRange::Abs(a) => exp(ln(1.0 + a / base) * z),
                };
                base * scale
            } else {
                match range {
                    JitterRange::Pct(p) => base * (1.0 + z * p),
                    JitterRange::Abs(a) => base + z * a,
                }
            }
        }
    };
    let clamped = clamp(raw, bounds.0, bounds.1);
    if clamped == 0.0 { 0.0 } else { clamped }
}

// ============================================================================
// 1. All 3 distributions x both range_pct & range_abs x all 3 target kinds
// ============================================================================

#[test]
fn all_distributions_ranges_and_target_kinds_match_exact_spec_formulas() {
    let reg = mock_registry();
    let distributions = [
        JitterDistribution::Uniform,
        JitterDistribution::NormalClamped,
        JitterDistribution::LogNormal,
    ];
    let range_modes: [(Option<f64>, Option<f64>); 2] = [(Some(0.12), None), (None, Some(0.015))];

    // Target descriptors: (target_path, nominal_base, min, max)
    let targets: [(&str, f64, f64, f64); 3] = [
        ("macros.barrel_length_m", 0.40, 0.15, 0.75),
        ("nodes.fx.params.gain", 2.0, 0.0, 10.0),
        ("events.bolt_return.time_s", 0.050, 0.0, 0.2),
    ];

    let seed = 42019u64;
    let var_idx = 7u32;

    for &dist in &distributions {
        for &(range_pct, range_abs) in &range_modes {
            for &(target, base, min, max) in &targets {
                let mut patch = parse_patch_json(base_jitter_patch_json()).unwrap();
                patch.variations = Some(VariationSpec {
                    jitter: vec![JitterRule {
                        target: target.to_string(),
                        distribution: dist,
                        range_pct,
                        range_abs,
                    }],
                });

                let opts = CompileOptions {
                    variation_index: var_idx,
                    apply_jitter: true,
                    ..CompileOptions::default()
                };
                let graph = CompiledGraph::compile_with_options(&patch, &reg, &opts).unwrap();

                let range = match (range_pct, range_abs) {
                    (Some(p), None) => JitterRange::Pct(p),
                    (None, Some(a)) => JitterRange::Abs(a),
                    _ => unreachable!(),
                };
                let expected =
                    expected_sample(seed, target, var_idx, base, dist, range, (min, max));
                let actual = graph.resolved_jitter_values()[target];
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "bit-exact mismatch for dist={dist:?}, pct={range_pct:?}, abs={range_abs:?}, target={target}"
                );
                assert_ne!(
                    actual, base,
                    "expected non-zero perturbation for dist={dist:?}, target={target}"
                );
                assert!((min..=max).contains(&actual));

                // Cross-check the corresponding graph state getter.
                if target == "macros.barrel_length_m" {
                    assert_eq!(graph.resolved_macros()["barrel_length_m"], actual);
                    // Dependent node expression `1.0 + 2.0 * macros.barrel_length_m` must re-evaluate!
                    let expected_src_gain = clamp(1.0 + 2.0 * actual, 0.0, 100.0);
                    assert_eq!(
                        graph.resolved_node_params()["src"]["gain"].to_bits(),
                        expected_src_gain.to_bits()
                    );
                } else if target == "nodes.fx.params.gain" {
                    assert_eq!(graph.resolved_node_params()["fx"]["gain"], actual);
                } else if target == "events.bolt_return.time_s" {
                    assert_eq!(graph.resolved_event_times_s()["bolt_return"], actual);
                    // Unjittered event stays untouched.
                    assert_eq!(graph.resolved_event_times_s()["firing_pin"], 0.002);
                }
            }
        }
    }
}

#[test]
fn log_normal_safe_fallback_when_base_is_non_positive_and_zero_range_is_noop() {
    // base == 0.0 with LogNormal + range_abs must safely fall back to NormalClamped.
    let mut rng_log = NodeRng::for_jitter(1234, "events.e0.time_s", 5);
    let mut rng_norm = NodeRng::for_jitter(1234, "events.e0.time_s", 5);
    let log_val = apply_jitter_sample(
        0.0,
        JitterDistribution::LogNormal,
        JitterRange::Abs(0.01),
        &mut rng_log,
    );
    let norm_val = apply_jitter_sample(
        0.0,
        JitterDistribution::NormalClamped,
        JitterRange::Abs(0.01),
        &mut rng_norm,
    );
    assert_eq!(log_val.to_bits(), norm_val.to_bits());

    // base < 0.0 with LogNormal + range_pct also falls back safely to NormalClamped.
    let mut rng_log_neg = NodeRng::for_jitter(1234, "neg", 2);
    let mut rng_norm_neg = NodeRng::for_jitter(1234, "neg", 2);
    let log_neg = apply_jitter_sample(
        -2.5,
        JitterDistribution::LogNormal,
        JitterRange::Pct(0.1),
        &mut rng_log_neg,
    );
    let norm_neg = apply_jitter_sample(
        -2.5,
        JitterDistribution::NormalClamped,
        JitterRange::Pct(0.1),
        &mut rng_norm_neg,
    );
    assert_eq!(log_neg.to_bits(), norm_neg.to_bits());

    // Zero range_pct or range_abs is an exact no-op across all distributions.
    for dist in [
        JitterDistribution::Uniform,
        JitterDistribution::NormalClamped,
        JitterDistribution::LogNormal,
    ] {
        let mut r1 = NodeRng::for_jitter(99, "t", 1);
        let mut r2 = NodeRng::for_jitter(99, "t", 1);
        assert_eq!(
            apply_jitter_sample(42.5, dist, JitterRange::Pct(0.0), &mut r1),
            42.5
        );
        assert_eq!(
            apply_jitter_sample(42.5, dist, JitterRange::Abs(0.0), &mut r2),
            42.5
        );
    }

    // Patch-level test: event at time_s = 0.0 with LogNormal + range_abs never goes negative.
    let reg = mock_registry();
    let mut patch = parse_patch_json(base_jitter_patch_json()).unwrap();
    patch.events[0].time_s = 0.0;
    patch.variations = Some(VariationSpec {
        jitter: vec![JitterRule {
            target: "events.firing_pin.time_s".to_string(),
            distribution: JitterDistribution::LogNormal,
            range_pct: None,
            range_abs: Some(0.01),
        }],
    });
    for v in 0..32 {
        let opts = CompileOptions {
            variation_index: v,
            apply_jitter: true,
            ..CompileOptions::default()
        };
        let g = CompiledGraph::compile_with_options(&patch, &reg, &opts).unwrap();
        let t = g.resolved_event_times_s()["firing_pin"];
        assert!(t.is_finite() && (0.0..=0.2).contains(&t), "t={t}");
    }
}

// ============================================================================
// 2. Strict physical bounds clamping across huge ranges & all distributions
// ============================================================================

#[test]
fn strict_physical_bounds_clamping_never_escapes_min_max_or_negative_event_time() {
    let reg = mock_registry();
    let distributions = [
        JitterDistribution::Uniform,
        JitterDistribution::NormalClamped,
        JitterDistribution::LogNormal,
    ];

    for dist in distributions {
        for (pct, abs) in [(Some(50.0), None), (None, Some(500.0))] {
            let mut patch = parse_patch_json(base_jitter_patch_json()).unwrap();
            patch.variations = Some(VariationSpec {
                jitter: vec![
                    JitterRule {
                        target: "macros.barrel_length_m".to_string(),
                        distribution: dist,
                        range_pct: pct,
                        range_abs: abs,
                    },
                    JitterRule {
                        target: "nodes.fx.params.gain".to_string(),
                        distribution: dist,
                        range_pct: pct,
                        range_abs: abs,
                    },
                    JitterRule {
                        target: "events.firing_pin.time_s".to_string(),
                        distribution: dist,
                        range_pct: pct,
                        range_abs: abs,
                    },
                    JitterRule {
                        target: "events.bolt_return.time_s".to_string(),
                        distribution: dist,
                        range_pct: pct,
                        range_abs: abs,
                    },
                ],
            });

            let mut hit_event_zero = false;
            let mut hit_event_max = false;
            let mut hit_macro_min = false;
            let mut hit_macro_max = false;
            let mut hit_param_max = false;

            for v in 0..100 {
                let opts = CompileOptions {
                    variation_index: v,
                    apply_jitter: true,
                    ..CompileOptions::default()
                };
                let g = CompiledGraph::compile_with_options(&patch, &reg, &opts).unwrap();

                let m = g.resolved_macros()["barrel_length_m"];
                assert!(
                    m.is_finite() && (0.15..=0.75).contains(&m),
                    "macro escaped bounds: {m}"
                );
                if m == 0.15 {
                    hit_macro_min = true;
                }
                if m == 0.75 {
                    hit_macro_max = true;
                }

                let p = g.resolved_node_params()["fx"]["gain"];
                assert!(
                    p.is_finite() && (0.0..=10.0).contains(&p),
                    "param escaped bounds: {p}"
                );
                if p == 10.0 {
                    hit_param_max = true;
                }

                let e0 = g.resolved_event_times_s()["firing_pin"];
                let e1 = g.resolved_event_times_s()["bolt_return"];
                assert!(
                    e0.is_finite() && (0.0..=0.2).contains(&e0),
                    "event e0 escaped [0, duration_s]: {e0}"
                );
                assert!(
                    e1.is_finite() && (0.0..=0.2).contains(&e1),
                    "event e1 escaped [0, duration_s]: {e1}"
                );
                if e0 == 0.0 || e1 == 0.0 {
                    hit_event_zero = true;
                }
                if e0 == 0.2 || e1 == 0.2 {
                    hit_event_max = true;
                }
            }

            // Confirm extreme ranges actually exercise clamping at boundaries.
            assert!(
                hit_macro_max && hit_param_max && hit_event_max,
                "expected upper bound clamps for dist={dist:?} pct={pct:?} abs={abs:?}"
            );
            if dist != JitterDistribution::LogNormal {
                assert!(
                    hit_macro_min && hit_event_zero,
                    "expected lower bound clamps for dist={dist:?} pct={pct:?} abs={abs:?}"
                );
            }
        }
    }
}

// ============================================================================
// 3. Determinism, PRNG stream isolation, seed_override, and rule-order invariance
// ============================================================================

#[test]
fn determinism_prng_stream_isolation_and_seed_override() {
    let reg = mock_registry();
    let mut patch_base = parse_patch_json(base_jitter_patch_json()).unwrap();
    patch_base.variations = Some(VariationSpec {
        jitter: vec![
            JitterRule {
                target: "nodes.src.params.gain".to_string(),
                distribution: JitterDistribution::LogNormal,
                range_pct: Some(0.15),
                range_abs: None,
            },
            JitterRule {
                target: "events.bolt_return.time_s".to_string(),
                distribution: JitterDistribution::NormalClamped,
                range_pct: None,
                range_abs: Some(0.005),
            },
        ],
    });

    // 1. Same (seed, variation_index) -> bit-identical resolved values & rendered PCM.
    let opts_v3 = CompileOptions {
        variation_index: 3,
        apply_jitter: true,
        ..CompileOptions::default()
    };
    let mut g_a = CompiledGraph::compile_with_options(&patch_base, &reg, &opts_v3).unwrap();
    let mut g_b = CompiledGraph::compile_with_options(&patch_base, &reg, &opts_v3).unwrap();
    assert_eq!(g_a.effective_seed(), 42019);
    assert_eq!(g_a.resolved_jitter_values(), g_b.resolved_jitter_values());
    assert_eq!(g_a.resolved_event_times_s(), g_b.resolved_event_times_s());
    assert_eq!(g_a.resolved_node_params(), g_b.resolved_node_params());

    let pcm_a = render_mono(&mut g_a, 4800, 64);
    let pcm_b = render_mono(&mut g_b, 4800, 64);
    assert_eq!(pcm_a, pcm_b);

    // Confirm jittered event actually landed on the exact jittered sample (+ 4-sample fx latency)!
    let expected_bolt_sample =
        (round(g_a.resolved_event_times_s()["bolt_return"] * 48000.0) as usize) + 4;
    assert!(
        pcm_a[expected_bolt_sample].abs() > 0.1,
        "expected jittered bolt_return impulse at sample {expected_bolt_sample}, got {}",
        pcm_a[expected_bolt_sample]
    );

    // 2. Different variation_index -> distinct resolved values & rendered PCM.
    let opts_v4 = CompileOptions {
        variation_index: 4,
        apply_jitter: true,
        ..CompileOptions::default()
    };
    let mut g_v4 = CompiledGraph::compile_with_options(&patch_base, &reg, &opts_v4).unwrap();
    assert_ne!(
        g_a.resolved_jitter_values()["nodes.src.params.gain"],
        g_v4.resolved_jitter_values()["nodes.src.params.gain"]
    );
    assert_ne!(
        g_a.resolved_event_times_s()["bolt_return"],
        g_v4.resolved_event_times_s()["bolt_return"]
    );
    let pcm_v4 = render_mono(&mut g_v4, 4800, 64);
    assert_ne!(pcm_a, pcm_v4);

    // 3. PRNG Stream Isolation: adding an unrelated jitter rule AND reordering rules MUST NOT
    //    change existing rules' resolved values by even 1 bit!
    let mut patch_extended = patch_base.clone();
    patch_extended.variations = Some(VariationSpec {
        jitter: vec![
            JitterRule {
                target: "nodes.fx.params.bias".to_string(),
                distribution: JitterDistribution::Uniform,
                range_pct: None,
                range_abs: Some(0.5),
            },
            JitterRule {
                target: "events.bolt_return.time_s".to_string(),
                distribution: JitterDistribution::NormalClamped,
                range_pct: None,
                range_abs: Some(0.005),
            },
            JitterRule {
                target: "nodes.src.params.gain".to_string(),
                distribution: JitterDistribution::LogNormal,
                range_pct: Some(0.15),
                range_abs: None,
            },
            JitterRule {
                target: "events.firing_pin.time_s".to_string(),
                distribution: JitterDistribution::Uniform,
                range_pct: None,
                range_abs: Some(0.001),
            },
        ],
    });
    let g_ext = CompiledGraph::compile_with_options(&patch_extended, &reg, &opts_v3).unwrap();
    assert_eq!(
        g_ext.resolved_jitter_values()["nodes.src.params.gain"].to_bits(),
        g_a.resolved_jitter_values()["nodes.src.params.gain"].to_bits()
    );
    assert_eq!(
        g_ext.resolved_jitter_values()["events.bolt_return.time_s"].to_bits(),
        g_a.resolved_jitter_values()["events.bolt_return.time_s"].to_bits()
    );

    // 4. `seed_override` overrides BOTH jitter PRNGs and per-node PRNGs identically to `patch.render.seed`.
    let builtins = default_registry();
    let noise_patch_json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "seed_override_noise", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.05, "seed": 111 },
      "variations": {
        "jitter": [
          { "target": "nodes.n.params.amplitude_pa", "distribution": "uniform", "range_pct": 0.25 }
        ]
      },
      "nodes": {
        "n": {
          "type": "utility.Noise",
          "config": { "color": "White" },
          "params": { "amplitude_pa": 2.0 }
        }
      },
      "connections": [],
      "outputs": { "main": "n.out" }
    }"#;
    let patch_seed_111 = parse_patch_json(noise_patch_json).unwrap();
    let mut patch_seed_777 = patch_seed_111.clone();
    patch_seed_777.render.seed = 777;

    let mut g_overridden = CompiledGraph::compile_with_options(
        &patch_seed_111,
        &builtins,
        &CompileOptions {
            variation_index: 2,
            apply_jitter: true,
            seed_override: Some(777),
            ..CompileOptions::default()
        },
    )
    .unwrap();
    let mut g_explicit = CompiledGraph::compile_with_options(
        &patch_seed_777,
        &builtins,
        &CompileOptions {
            variation_index: 2,
            apply_jitter: true,
            seed_override: None,
            ..CompileOptions::default()
        },
    )
    .unwrap();
    let mut g_original = CompiledGraph::compile_with_options(
        &patch_seed_111,
        &builtins,
        &CompileOptions {
            variation_index: 2,
            apply_jitter: true,
            seed_override: None,
            ..CompileOptions::default()
        },
    )
    .unwrap();

    assert_eq!(g_overridden.effective_seed(), 777);
    assert_eq!(g_explicit.effective_seed(), 777);
    assert_eq!(g_original.effective_seed(), 111);
    assert_eq!(
        g_overridden.resolved_jitter_values(),
        g_explicit.resolved_jitter_values()
    );
    assert_ne!(
        g_overridden.resolved_jitter_values(),
        g_original.resolved_jitter_values()
    );

    let pcm_overridden = render_mono(&mut g_overridden, 512, 64);
    let pcm_explicit = render_mono(&mut g_explicit, 512, 64);
    let pcm_original = render_mono(&mut g_original, 512, 64);
    assert_eq!(pcm_overridden, pcm_explicit);
    assert_ne!(pcm_overridden, pcm_original);
}

// ============================================================================
// 4. Exact Section 3.5 evaluation order & CompiledGraph::reset() determinism
// ============================================================================

#[test]
fn section_3_5_evaluation_order_overrides_macro_jitter_expr_reeval_then_param_jitter() {
    let reg = mock_registry();
    let mut patch = parse_patch_json(base_jitter_patch_json()).unwrap();
    // Put node param rule BEFORE macro rule in JSON to prove evaluation order is strictly
    // Section 3.5 (macro jitter -> dependent expr re-eval -> node param jitter), NOT array order!
    patch.variations = Some(VariationSpec {
        jitter: vec![
            JitterRule {
                target: "nodes.src.params.gain".to_string(),
                distribution: JitterDistribution::Uniform,
                range_pct: Some(0.1),
                range_abs: None,
            },
            JitterRule {
                target: "macros.barrel_length_m".to_string(),
                distribution: JitterDistribution::LogNormal,
                range_pct: Some(0.15),
                range_abs: None,
            },
            JitterRule {
                target: "events.bolt_return.time_s".to_string(),
                distribution: JitterDistribution::NormalClamped,
                range_pct: None,
                range_abs: Some(0.004),
            },
        ],
    });

    // Step 1 & Step 2 guards: out-of-bounds `--set` macro override and out-of-bounds macro
    // expression MUST fail with Exit Code 3 BEFORE Step 3 jitter runs.
    let mut bad_override = BTreeMap::new();
    bad_override.insert("barrel_length_m".to_string(), 9.99);
    let err_override = CompiledGraph::compile_with_options(
        &patch,
        &reg,
        &CompileOptions {
            macro_overrides: bad_override,
            variation_index: 5,
            apply_jitter: true,
            ..CompileOptions::default()
        },
    )
    .err()
    .expect("expected out-of-bounds macro override to fail");
    assert!(matches!(
        err_override,
        GraphError::SchemaValidation { json_pointer, .. }
            if json_pointer == "/macros/barrel_length_m"
    ));

    let mut bad_expr_patch = patch.clone();
    bad_expr_patch.nodes.get_mut("src").unwrap().params.insert(
        "gain".to_string(),
        physfx_graph::ParamValue::Expr("500.0 * macros.barrel_length_m".to_string()),
    );
    let err_expr = CompiledGraph::compile_with_options(
        &bad_expr_patch,
        &reg,
        &CompileOptions {
            variation_index: 5,
            apply_jitter: true,
            ..CompileOptions::default()
        },
    )
    .err()
    .expect("expected out-of-bounds macro expression to fail");
    assert!(matches!(
        err_expr,
        GraphError::SchemaValidation { json_pointer, .. }
            if json_pointer == "/nodes/src/params/gain"
    ));

    // Step 1: CLI --set override sets `barrel_length_m = 0.60` (instead of default 0.40).
    let mut overrides = BTreeMap::new();
    overrides.insert("barrel_length_m".to_string(), 0.60);

    let opts = CompileOptions {
        macro_overrides: overrides,
        variation_index: 5,
        apply_jitter: true,
        seed_override: Some(9001),
        ..CompileOptions::default()
    };
    let mut graph = CompiledGraph::compile_with_options(&patch, &reg, &opts).unwrap();

    // Expected Step 3a: macro jitter around overridden value 0.60.
    let exp_macro = expected_sample(
        9001,
        "macros.barrel_length_m",
        5,
        0.60,
        JitterDistribution::LogNormal,
        JitterRange::Pct(0.15),
        (0.15, 0.75),
    );
    // Expected Step 3b: re-evaluate `1.0 + 2.0 * macros.barrel_length_m` and clamp to [0, 100].
    let exp_post_expr = clamp(1.0 + 2.0 * exp_macro, 0.0, 100.0);
    // Expected Step 3c: apply direct node param jitter around `exp_post_expr`.
    let exp_param = expected_sample(
        9001,
        "nodes.src.params.gain",
        5,
        exp_post_expr,
        JitterDistribution::Uniform,
        JitterRange::Pct(0.1),
        (0.0, 100.0),
    );
    let exp_event = expected_sample(
        9001,
        "events.bolt_return.time_s",
        5,
        0.050,
        JitterDistribution::NormalClamped,
        JitterRange::Abs(0.004),
        (0.0, 0.2),
    );

    assert_eq!(
        graph.resolved_macros()["barrel_length_m"].to_bits(),
        exp_macro.to_bits()
    );
    assert_eq!(
        graph.resolved_jitter_values()["macros.barrel_length_m"].to_bits(),
        exp_macro.to_bits()
    );
    assert_eq!(
        graph.resolved_node_params()["src"]["gain"].to_bits(),
        exp_param.to_bits()
    );
    assert_eq!(
        graph.resolved_jitter_values()["nodes.src.params.gain"].to_bits(),
        exp_param.to_bits()
    );
    assert_eq!(
        graph.resolved_event_times_s()["bolt_return"].to_bits(),
        exp_event.to_bits()
    );
    assert_eq!(
        graph.resolved_jitter_values()["events.bolt_return.time_s"].to_bits(),
        exp_event.to_bits()
    );

    // Render, mutate macro mid-playback, reset(), and verify 100% bit-identical re-render!
    let pcm_first = render_mono(&mut graph, 4096, 64);
    let slot = graph.macro_slot("barrel_length_m").unwrap();
    graph.set_macro_by_slot(slot, 0.20).unwrap();
    graph.process_block(64).unwrap();
    assert_eq!(graph.macro_value(slot), Some(0.20));

    graph.reset();
    assert_eq!(graph.macro_value(slot), Some(exp_macro));
    let pcm_after_reset = render_mono(&mut graph, 4096, 64);
    assert_eq!(pcm_first, pcm_after_reset);
}

// ============================================================================
// 5. `apply_jitter: false` Phase 1 backwards-compatibility
// ============================================================================

#[test]
fn apply_jitter_false_leaves_nominal_values_and_pcm_bit_identical_to_phase1() {
    let reg = default_registry();
    let preset_json = include_str!("../../../presets/phase1_gunshot_core.physfx.json");
    let patch_with_jitter = parse_patch_json(preset_json).unwrap();
    assert!(
        patch_with_jitter
            .variations
            .as_ref()
            .is_some_and(|v| !v.jitter.is_empty()),
        "canonical Phase 1 gunshot preset should declare jitter rules"
    );

    let mut patch_without_jitter = patch_with_jitter.clone();
    patch_without_jitter.variations = None;

    // Default CompileOptions has `apply_jitter: false` and `seed_override: None`.
    let default_opts = CompileOptions::default();
    assert!(!default_opts.apply_jitter);
    assert_eq!(default_opts.seed_override, None);

    let mut g_with =
        CompiledGraph::compile_with_options(&patch_with_jitter, &reg, &default_opts).unwrap();
    let mut g_without =
        CompiledGraph::compile_with_options(&patch_without_jitter, &reg, &default_opts).unwrap();

    assert!(g_with.resolved_jitter_values().is_empty());
    assert!(g_without.resolved_jitter_values().is_empty());
    assert_eq!(g_with.effective_seed(), 42019);
    assert_eq!(g_with.resolved_macros(), g_without.resolved_macros());
    assert_eq!(
        g_with.resolved_node_params(),
        g_without.resolved_node_params()
    );
    assert_eq!(
        g_with.resolved_event_times_s(),
        g_without.resolved_event_times_s()
    );
    assert_eq!(g_with.resolved_event_times_s()["bolt_return"], 0.068);

    let (l1, r1) = render_stereo(&mut g_with, 4096, 64);
    let (l2, r2) = render_stereo(&mut g_without, 4096, 64);
    assert_eq!(l1, l2);
    assert_eq!(r1, r2);

    // Enabling `apply_jitter: true` on the same preset populates all 3 jitter rules and changes output.
    let mut g_jittered = CompiledGraph::compile_with_options(
        &patch_with_jitter,
        &reg,
        &CompileOptions {
            variation_index: 0,
            apply_jitter: true,
            ..CompileOptions::default()
        },
    )
    .unwrap();
    assert_eq!(g_jittered.resolved_jitter_values().len(), 3);
    assert!(
        g_jittered
            .resolved_jitter_values()
            .contains_key("nodes.muzzle_blast.params.positive_phase_ms")
    );
    assert!(
        g_jittered
            .resolved_jitter_values()
            .contains_key("nodes.bolt_body.params.size_scale")
    );
    assert!(
        g_jittered
            .resolved_jitter_values()
            .contains_key("events.bolt_return.time_s")
    );
    let (lj, rj) = render_stereo(&mut g_jittered, 4096, 64);
    assert_ne!(l1, lj);
    assert_ne!(r1, rj);

    // Resetting the real-node jittered graph reproduces bit-identical stereo PCM.
    g_jittered.reset();
    let (lj2, rj2) = render_stereo(&mut g_jittered, 4096, 64);
    assert_eq!(lj, lj2);
    assert_eq!(rj, rj2);
}

// ============================================================================
// 6. Validation Matrix Tests (Exit Code 3 + RFC 6901 JSON Pointer + Levenshtein)
// ============================================================================

#[test]
fn validation_rejects_unknown_targets_with_json_pointers_and_levenshtein_suggestions() {
    let reg = mock_registry();

    // 1. Unknown macro target with typo -> suggestion `macros.barrel_length_m`
    let mut p = parse_patch_json(base_jitter_patch_json()).unwrap();
    p.variations = Some(VariationSpec {
        jitter: vec![JitterRule {
            target: "macros.barrl_length_m".to_string(),
            distribution: JitterDistribution::Uniform,
            range_pct: Some(0.05),
            range_abs: None,
        }],
    });
    match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/variations/jitter/0/target");
            assert_eq!(suggestion.as_deref(), Some("macros.barrel_length_m"));
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // 2. Unknown node target with typo -> suggestion `nodes.src.params.gain`
    let mut p = parse_patch_json(base_jitter_patch_json()).unwrap();
    p.variations = Some(VariationSpec {
        jitter: vec![JitterRule {
            target: "nodes.srd.params.gain".to_string(),
            distribution: JitterDistribution::Uniform,
            range_pct: Some(0.05),
            range_abs: None,
        }],
    });
    match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/variations/jitter/0/target");
            assert_eq!(suggestion.as_deref(), Some("nodes.src.params.gain"));
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // 3. Unknown param target with typo -> suggestion `nodes.fx.params.gain`
    let mut p = parse_patch_json(base_jitter_patch_json()).unwrap();
    p.variations = Some(VariationSpec {
        jitter: vec![JitterRule {
            target: "nodes.fx.params.gaim".to_string(),
            distribution: JitterDistribution::Uniform,
            range_pct: Some(0.05),
            range_abs: None,
        }],
    });
    match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/variations/jitter/0/target");
            assert_eq!(suggestion.as_deref(), Some("nodes.fx.params.gain"));
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // 4. Unknown event target with typo -> suggestion `events.bolt_return.time_s`
    let mut p = parse_patch_json(base_jitter_patch_json()).unwrap();
    p.variations = Some(VariationSpec {
        jitter: vec![JitterRule {
            target: "events.bolt_retrn.time_s".to_string(),
            distribution: JitterDistribution::NormalClamped,
            range_pct: None,
            range_abs: Some(0.002),
        }],
    });
    match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/variations/jitter/0/target");
            assert_eq!(suggestion.as_deref(), Some("events.bolt_return.time_s"));
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // 5. Unsupported event field -> suggestion `events.bolt_return.time_s`
    let mut p = parse_patch_json(base_jitter_patch_json()).unwrap();
    p.variations = Some(VariationSpec {
        jitter: vec![JitterRule {
            target: "events.bolt_return.velocity".to_string(),
            distribution: JitterDistribution::Uniform,
            range_pct: Some(0.1),
            range_abs: None,
        }],
    });
    match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/variations/jitter/0/target");
            assert_eq!(suggestion.as_deref(), Some("events.bolt_return.time_s"));
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }
}

#[test]
fn validation_rejects_config_targets_range_errors_log_normal_negative_bounds_and_duplicates() {
    let reg = mock_registry();

    // 1. Direct `nodes.<id>.config.<field>` -> Exit 3
    let mut p = parse_patch_json(base_jitter_patch_json()).unwrap();
    p.variations = Some(VariationSpec {
        jitter: vec![JitterRule {
            target: "nodes.fx.config.latency_samples".to_string(),
            distribution: JitterDistribution::Uniform,
            range_pct: None,
            range_abs: Some(2.0),
        }],
    });
    match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            message,
            ..
        } => {
            assert_eq!(json_pointer, "/variations/jitter/0/target");
            assert!(message.contains("config"), "{message}");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // 2. Config key masquerading under `nodes.<id>.params.<config_key>` -> Exit 3
    let mut p = parse_patch_json(base_jitter_patch_json()).unwrap();
    p.variations = Some(VariationSpec {
        jitter: vec![JitterRule {
            target: "nodes.fx.params.latency_samples".to_string(),
            distribution: JitterDistribution::Uniform,
            range_pct: None,
            range_abs: Some(2.0),
        }],
    });
    match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            message,
            ..
        } => {
            assert_eq!(json_pointer, "/variations/jitter/0/target");
            assert!(message.contains("config"), "{message}");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // 3. Missing BOTH `range_pct` and `range_abs` -> Exit 3 at `/variations/jitter/0`
    let mut p = parse_patch_json(base_jitter_patch_json()).unwrap();
    p.variations = Some(VariationSpec {
        jitter: vec![JitterRule {
            target: "nodes.fx.params.gain".to_string(),
            distribution: JitterDistribution::Uniform,
            range_pct: None,
            range_abs: None,
        }],
    });
    match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation { json_pointer, .. } => {
            assert_eq!(json_pointer, "/variations/jitter/0");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // 4. Specifying BOTH `range_pct` and `range_abs` -> Exit 3 at `/variations/jitter/0`
    let mut p = parse_patch_json(base_jitter_patch_json()).unwrap();
    p.variations = Some(VariationSpec {
        jitter: vec![JitterRule {
            target: "nodes.fx.params.gain".to_string(),
            distribution: JitterDistribution::Uniform,
            range_pct: Some(0.05),
            range_abs: Some(0.1),
        }],
    });
    match validate_patch(&p, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            message,
            ..
        } => {
            assert_eq!(json_pointer, "/variations/jitter/0");
            assert!(message.contains("both"), "{message}");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // 5. Negative `range_pct` & negative `range_abs`, plus NaN/Inf ranges -> Exit 3
    for bad_val in [-0.01, f64::NAN, f64::INFINITY] {
        let mut p_pct = parse_patch_json(base_jitter_patch_json()).unwrap();
        p_pct.variations = Some(VariationSpec {
            jitter: vec![JitterRule {
                target: "nodes.fx.params.gain".to_string(),
                distribution: JitterDistribution::Uniform,
                range_pct: Some(bad_val),
                range_abs: None,
            }],
        });
        assert!(matches!(
            validate_patch(&p_pct, &reg, &BTreeMap::new()),
            Err(GraphError::SchemaValidation { json_pointer, .. })
                if json_pointer == "/variations/jitter/0/range_pct"
        ));

        let mut p_abs = parse_patch_json(base_jitter_patch_json()).unwrap();
        p_abs.variations = Some(VariationSpec {
            jitter: vec![JitterRule {
                target: "nodes.fx.params.gain".to_string(),
                distribution: JitterDistribution::Uniform,
                range_pct: None,
                range_abs: Some(bad_val),
            }],
        });
        assert!(matches!(
            validate_patch(&p_abs, &reg, &BTreeMap::new()),
            Err(GraphError::SchemaValidation { json_pointer, .. })
                if json_pointer == "/variations/jitter/0/range_abs"
        ));
    }

    // 6. `LogNormal` targeting signed/negative bounds (node param & macro) or zero-max bounds -> Exit 3
    for signed_target in ["nodes.fx.params.bias", "macros.signed_offset"] {
        let mut p_ln = parse_patch_json(base_jitter_patch_json()).unwrap();
        p_ln.variations = Some(VariationSpec {
            jitter: vec![JitterRule {
                target: signed_target.to_string(),
                distribution: JitterDistribution::LogNormal,
                range_pct: None,
                range_abs: Some(0.5),
            }],
        });
        match validate_patch(&p_ln, &reg, &BTreeMap::new()).unwrap_err() {
            GraphError::SchemaValidation {
                json_pointer,
                suggestion,
                ..
            } => {
                assert_eq!(json_pointer, "/variations/jitter/0/distribution");
                assert_eq!(suggestion.as_deref(), Some("normal_clamped"));
            }
            other => panic!("expected SchemaValidation for {signed_target}, got {other:?}"),
        }
    }

    let mut p_zero_max = parse_patch_json(base_jitter_patch_json()).unwrap();
    p_zero_max.macros.insert(
        "zero_only".to_string(),
        physfx_graph::MacroSpec {
            default: 0.0,
            min: 0.0,
            max: 0.0,
            unit: None,
            description: None,
        },
    );
    p_zero_max.variations = Some(VariationSpec {
        jitter: vec![JitterRule {
            target: "macros.zero_only".to_string(),
            distribution: JitterDistribution::LogNormal,
            range_pct: Some(0.1),
            range_abs: None,
        }],
    });
    assert!(matches!(
        validate_patch(&p_zero_max, &reg, &BTreeMap::new()),
        Err(GraphError::SchemaValidation { json_pointer, .. })
            if json_pointer == "/variations/jitter/0/distribution"
    ));

    // 6b. Typo in `params` segment (`nodes.fx.param.gain`) gets helpful suggestion.
    let mut p_seg_typo = parse_patch_json(base_jitter_patch_json()).unwrap();
    p_seg_typo.variations = Some(VariationSpec {
        jitter: vec![JitterRule {
            target: "nodes.fx.param.gain".to_string(),
            distribution: JitterDistribution::Uniform,
            range_pct: Some(0.05),
            range_abs: None,
        }],
    });
    match validate_patch(&p_seg_typo, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/variations/jitter/0/target");
            assert_eq!(suggestion.as_deref(), Some("nodes.fx.params.gain"));
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // 6c. Ambiguous duplicate event id targeted by jitter -> Exit 3
    let mut p_dup_ev = parse_patch_json(base_jitter_patch_json()).unwrap();
    let dup_ev = p_dup_ev.events[1].clone();
    p_dup_ev.events.push(dup_ev);
    p_dup_ev.variations = Some(VariationSpec {
        jitter: vec![JitterRule {
            target: "events.bolt_return.time_s".to_string(),
            distribution: JitterDistribution::Uniform,
            range_pct: None,
            range_abs: Some(0.002),
        }],
    });
    assert!(matches!(
        validate_patch(&p_dup_ev, &reg, &BTreeMap::new()),
        Err(GraphError::SchemaValidation { json_pointer, message, .. })
            if json_pointer == "/variations/jitter/0/target" && message.contains("ambiguous")
    ));

    // 7. Duplicate identical target path -> Exit 3 at `/variations/jitter/1/target`
    let mut p_dup = parse_patch_json(base_jitter_patch_json()).unwrap();
    p_dup.variations = Some(VariationSpec {
        jitter: vec![
            JitterRule {
                target: "nodes.fx.params.gain".to_string(),
                distribution: JitterDistribution::Uniform,
                range_pct: Some(0.05),
                range_abs: None,
            },
            JitterRule {
                target: "nodes.fx.params.gain".to_string(),
                distribution: JitterDistribution::NormalClamped,
                range_pct: Some(0.10),
                range_abs: None,
            },
        ],
    });
    match validate_patch(&p_dup, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            message,
            ..
        } => {
            assert_eq!(json_pointer, "/variations/jitter/1/target");
            assert!(message.contains("duplicate"), "{message}");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // 8. Malformed target syntax variants -> Exit 3 at `/variations/jitter/0/target`
    for bad_target in [
        "",
        "macros.",
        "macros.a.b",
        "nodes.fx.gain",
        "nodes..params.gain",
        "nodes.fx.params.",
        "events.bolt_return",
        "events..time_s",
        "unknown.foo",
    ] {
        let mut p_bad = parse_patch_json(base_jitter_patch_json()).unwrap();
        p_bad.variations = Some(VariationSpec {
            jitter: vec![JitterRule {
                target: bad_target.to_string(),
                distribution: JitterDistribution::Uniform,
                range_pct: Some(0.05),
                range_abs: None,
            }],
        });
        assert!(
            matches!(
                validate_patch(&p_bad, &reg, &BTreeMap::new()),
                Err(GraphError::SchemaValidation { json_pointer, .. })
                    if json_pointer == "/variations/jitter/0/target"
            ),
            "expected SchemaValidation for malformed target `{bad_target}`"
        );
    }

    // 9. Parse-level JSON diagnostics for unknown field & unknown distribution in jitter rules
    let bad_field_json = base_jitter_patch_json().replace(
        "\"events\": [",
        r#""variations": { "jitter": [{ "target": "nodes.fx.params.gain", "rang_pct": 0.05 }] }, "events": ["#,
    );
    match parse_patch_json(&bad_field_json).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/variations/jitter/0/rang_pct");
            assert_eq!(suggestion.as_deref(), Some("range_pct"));
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    let bad_dist_json = base_jitter_patch_json().replace(
        "\"events\": [",
        r#""variations": { "jitter": [{ "target": "nodes.fx.params.gain", "distribution": "lognormal", "range_pct": 0.05 }] }, "events": ["#,
    );
    match parse_patch_json(&bad_dist_json).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/variations/jitter/0/distribution");
            assert_eq!(suggestion.as_deref(), Some("log_normal"));
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }
}

#[test]
fn validation_rejects_nan_target_bounds_on_jitter_rule() {
    static NAN_PORTS: &[PortSpec] = &[PortSpec {
        name: "out",
        port_type: PortType::AudioMono,
        direction: PortDirection::Output,
        domain: SignalDomain::PressurePa,
    }];
    static NAN_DESC: NodeDescriptor = NodeDescriptor {
        type_name: "NanBoundsMock",
        category: NodeCategory::Utility,
        summary: "Test node exposing NaN parameter bounds.",
        ports: NAN_PORTS,
    };
    static NAN_PARAMS: &[ParamSpecMeta] = &[ParamSpecMeta {
        name: "broken",
        min: f64::NAN,
        max: 10.0,
        default: 1.0,
        unit: "unitless",
        description: "Parameter with invalid NaN lower bound",
    }];

    struct NanNode;
    impl DspNode for NanNode {
        fn descriptor(&self) -> &'static NodeDescriptor {
            &NAN_DESC
        }
        fn prepare(&mut self, _ctx: &PrepareContext) -> Result<(), DspError> {
            Ok(())
        }
        fn reset(&mut self) {}
        fn process(&mut self, _ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
            Ok(())
        }
    }

    struct NanFactory;
    impl NodeFactory for NanFactory {
        fn schema_info(&self) -> NodeSchemaInfo {
            NodeSchemaInfo {
                descriptor: &NAN_DESC,
                config_schema: json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {}
                }),
                params: NAN_PARAMS,
            }
        }
        fn instantiate(
            &self,
            _config: &BTreeMap<String, Value>,
            _resolved_params: &BTreeMap<String, f64>,
        ) -> Result<Box<dyn DspNode>, GraphError> {
            Ok(Box::new(NanNode))
        }
    }

    let mut reg = NodeRegistry::new();
    reg.register(NanFactory);

    let json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "nan_bounds", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.1, "seed": 1 },
      "variations": {
        "jitter": [
          { "target": "nodes.n.params.broken", "distribution": "log_normal", "range_pct": 0.1 }
        ]
      },
      "nodes": {
        "n": { "type": "NanBoundsMock", "config": {}, "params": {} }
      },
      "connections": [],
      "outputs": { "main": "n.out" }
    }"#;

    let patch = parse_patch_json(json).unwrap();
    match validate_patch(&patch, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation { json_pointer, .. } => {
            assert_eq!(json_pointer, "/variations/jitter/0/target");
        }
        other => panic!("expected SchemaValidation for NaN bounds, got {other:?}"),
    }
}
