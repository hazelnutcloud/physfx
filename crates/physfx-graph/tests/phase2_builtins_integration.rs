//! End-to-end Phase 2 integration tests exercising all 8 new built-in DSP nodes
//! through `default_registry()`, the exact canonical Section 5.1 rifle gunshot patch
//! (`assault_rifle_556_downrange`), physical arrival delay queries (`CompiledGraph::physical_arrival_delay_s`),
//! variation jitter reproducibility, Draft 2020-12 JSON Schema generation across all 18 nodes,
//! and strict config/param validation with RFC 6901 JSON Pointer typo diagnostics.

use std::collections::{BTreeMap, BTreeSet};

use physfx_core::math::db_to_lin;
use physfx_core::signal::AudioSlice;
use physfx_fx::propagation::compute_arrival_delay_s;
use physfx_graph::{
    CompileOptions, CompiledGraph, GraphError, all_node_descriptors, all_nodes_json_schema,
    default_registry, full_schema_bundle, parse_patch_json, validate_patch,
};
use physfx_physics::blasts::compute_arrival_time_s;
use serde_json::{Value, json};

const PHASE2_NODES: [&str; 8] = [
    "BallisticNWave",
    "FireballTurbulence",
    "CoupledFrictionModal",
    "AeolianWhoosh",
    "ElectricArc",
    "AtmosphericPropagation",
    "AcousticSpace",
    "SpatialPanner",
];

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

/// Exact canonical Section 5.1 rifle gunshot patch (`assault_rifle_556_downrange`)
/// from `physfx-technical-specification.md`.
fn canonical_section_5_1_rifle_patch_json() -> &'static str {
    r#"{
  "schema_version": "2.0",
  "meta": {
    "name": "assault_rifle_556_downrange",
    "category": "weapon.gunshot",
    "description": "Supersonic 5.56mm rifle shot with Mach-cone crack arrival lead, distance-attenuated bolt action, and outdoor terrain tail"
  },
  "render": {
    "sample_rate": 48000,
    "channels": 2,
    "bit_depth": "pcm24",
    "duration_s": 1.8,
    "seed": 42019,
    "post_process": {
      "trim_leading_silence": false,
      "auto_trim_tail_db": -72.0,
      "tail_fade_out_ms": 15.0,
      "normalize": {
        "mode": "momentary_max_lufs",
        "target_lufs": -14.0,
        "true_peak_ceiling_dbtp": -1.0
      }
    }
  },
  "macros": {
    "listener_distance_m": { "default": 25.0, "min": 1.0, "max": 500.0 },
    "miss_distance_m": { "default": 4.0, "min": 0.5, "max": 100.0 },
    "barrel_length_m": { "default": 0.40, "min": 0.15, "max": 0.75 },
    "cinematic_punch": { "default": 0.65, "min": 0.0, "max": 1.0 }
  },
  "variations": {
    "jitter": [
      { "target": "nodes.muzzle_blast.params.positive_phase_ms", "distribution": "log_normal", "range_pct": 0.08 },
      { "target": "nodes.bolt_body.params.size_scale", "distribution": "uniform", "range_pct": 0.03 },
      { "target": "events.bolt_return.time_s", "distribution": "normal_clamped", "range_abs": 0.005 }
    ]
  },
  "events": [
    { "id": "firing_pin", "time_s": 0.000, "target": "bolt_exciter", "velocity": 0.7 },
    { "id": "ignition", "time_s": 0.002, "target": "muzzle_blast", "velocity": 1.0 },
    { "id": "bullet_launch", "time_s": 0.002, "target": "nwave", "velocity": 1.0 },
    { "id": "bolt_return", "time_s": 0.068, "target": "bolt_exciter", "velocity": 0.9 }
  ],
  "nodes": {
    "muzzle_blast": {
      "type": "FriedlanderBlast",
      "config": { "mode": "Parametric" },
      "params": {
        "peak_pressure_kpa": 45.0,
        "positive_phase_ms": "0.85 + 0.6 * macros.barrel_length_m",
        "decay_alpha": 1.8,
        "rise_time_us": 45.0,
        "azimuth_deg": 15.0
      }
    },
    "blast_air": {
      "type": "AtmosphericPropagation",
      "config": { "apply_propagation_delay": true, "max_distance_m": 600.0 },
      "params": {
        "distance_m": "macros.listener_distance_m",
        "source_height_m": 1.5,
        "listener_height_m": 1.6,
        "ground_flow_resistivity": 200.0,
        "temp_c": 20.0,
        "humidity_pct": 50.0
      }
    },
    "nwave": {
      "type": "BallisticNWave",
      "config": { "caliber_mm": 5.56, "projectile_length_mm": 23.0 },
      "params": {
        "mach_number": 2.7,
        "miss_distance_m": "macros.miss_distance_m",
        "downrange_distance_m": "macros.listener_distance_m",
        "ambient_temp_c": 20.0
      }
    },
    "bolt_exciter": {
      "type": "ContactExciter",
      "config": { "exciter_mode": "Impact" },
      "params": { "contact_hardness": 0.92, "impact_velocity_mps": 4.2 }
    },
    "bolt_body": {
      "type": "ModalBank",
      "config": { "material": "steel", "mode_count": 32 },
      "params": { "size_scale": 0.22, "damping_scale": 1.4, "strike_position": 0.35 }
    },
    "bolt_air": {
      "type": "AtmosphericPropagation",
      "config": { "apply_propagation_delay": true, "max_distance_m": 600.0 },
      "params": {
        "distance_m": "macros.listener_distance_m",
        "source_height_m": 1.5,
        "listener_height_m": 1.6,
        "ground_flow_resistivity": 200.0
      }
    },
    "dry_pan": {
      "type": "SpatialPanner",
      "config": { "enable_itd": true },
      "params": { "azimuth_deg": 0.0, "width": 1.0 }
    },
    "outdoor_tail": {
      "type": "AcousticSpace",
      "config": { "space_mode": "OutdoorTerrain", "terrain_preset": "open_valley" },
      "params": { "rt60_s": 1.15, "early_mix": 0.4, "wet_mix": 1.0 }
    },
    "master": {
      "type": "GameFeelMaster",
      "config": { "oversample_factor": 4, "lookahead_ms": 2.0 },
      "params": {
        "mic_sensitivity_spl_db": 138.0,
        "mic_overload": 0.45,
        "transient_attack": 0.35,
        "sub_punch_db": "6.0 * macros.cinematic_punch",
        "sub_start_hz": 92.0,
        "sub_end_hz": 42.0,
        "sub_decay_ms": 75.0,
        "true_peak_dbtp": -1.0
      }
    }
  },
  "connections": [
    { "from": "bolt_exciter.out", "to": "bolt_body.in", "gain_db": 0.0 },
    { "from": "bolt_body.out", "to": "bolt_air.in", "gain_db": 0.0 },
    { "from": "muzzle_blast.out", "to": "blast_air.in", "gain_db": 0.0 },
    { "from": "blast_air.out", "to": "dry_pan.in", "gain_db": 0.0 },
    { "from": "nwave.out", "to": "dry_pan.in", "gain_db": 0.0 },
    { "from": "bolt_air.out", "to": "dry_pan.in", "gain_db": 0.0 },
    { "from": "blast_air.out", "to": "outdoor_tail.in", "gain_db": -6.0 },
    { "from": "dry_pan.out", "to": "master.in", "gain_db": 0.0 },
    { "from": "outdoor_tail.out", "to": "master.in", "gain_db": -8.0 }
  ],
  "outputs": {
    "main": "master.out",
    "dry": "dry_pan.out",
    "mech": "bolt_body.out",
    "tail": "outdoor_tail.out"
  }
}"#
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

fn stereo_diff_rms(l: &[f32], r: &[f32]) -> f64 {
    assert_eq!(l.len(), r.len());
    if l.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = l
        .iter()
        .zip(r.iter())
        .map(|(&a, &b)| {
            let d = (a as f64) - (b as f64);
            d * d
        })
        .sum();
    (sum_sq / l.len() as f64).sqrt()
}

fn peak_index_in_window(samples: &[f32], start: usize, end: usize) -> (usize, f32) {
    let end = end.min(samples.len());
    let mut best_idx = start;
    let mut best_val = 0.0f32;
    for (i, &s) in samples[start..end].iter().enumerate() {
        let a = s.abs();
        if a > best_val {
            best_val = a;
            best_idx = start + i;
        }
    }
    (best_idx, best_val)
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
          "meta": {{ "name": "phase2_diag_test", "category": "test" }},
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
// 1. Exact Canonical Section 5.1 Rifle Gunshot Patch (`assault_rifle_556_downrange`)
// ============================================================================

#[test]
fn canonical_section_5_1_rifle_gunshot_patch_nwave_lead_delay_stereo_and_variations() {
    let reg = default_registry();
    let patch = parse_patch_json(canonical_section_5_1_rifle_patch_json()).unwrap();
    validate_patch(&patch, &reg, &BTreeMap::new()).unwrap();

    // Compile two identical nominal instances for determinism check.
    let mut graph_a = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    let mut graph_b = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();

    // Exact PDC latency: GameFeelMaster(4x oversampling = 55, lookahead 2.0 ms @ 48 kHz = 96) => 151.
    const EXPECTED_PDC: usize =
        physfx_core::oversample::OversampleFactor::X4.round_trip_latency_samples() + 96;
    assert_eq!(graph_a.total_pdc_latency_samples(), EXPECTED_PDC);
    assert_eq!(graph_a.output_names(), vec!["dry", "main", "mech", "tail"]);

    // Physical arrival delay query: r1 = hypot(25.0, 0.1) / c(20 C) ≈ 0.07284136 s.
    let expected_blast_delay_s = compute_arrival_delay_s(25.0, 1.5, 1.6, 20.0);
    let reported_delay_s = graph_a
        .physical_arrival_delay_s()
        .expect("graph contains AtmosphericPropagation nodes");
    assert!(
        (reported_delay_s - expected_blast_delay_s).abs() < 1e-12,
        "expected exact arrival delay {expected_blast_delay_s}, got {reported_delay_s}"
    );
    assert!(
        (reported_delay_s - 0.072_84).abs() < 1.0e-4,
        "expected ~0.07284 s, got {reported_delay_s}"
    );

    // Analytic Mach-cone arrival time & geometric lead time at distance=25m, miss=4m, M=2.7, T=20C:
    let expected_nwave_delay_s =
        compute_arrival_time_s(2.7, 4.0, 25.0, 20.0).expect("observer strictly inside Mach cone");
    let expected_lead_s = expected_blast_delay_s - expected_nwave_delay_s;
    assert!(
        (expected_lead_s - 0.035_04).abs() < 5.0e-4,
        "expected ~35.04 ms geometric lead, got {:.4} ms",
        expected_lead_s * 1_000.0
    );

    // Render 24000 frames (500 ms) collecting all 4 multi-stem outputs: main, dry, mech, tail.
    let sr = 48_000.0f64;
    let total_frames = 24_000usize;
    let mut main_l = Vec::with_capacity(total_frames);
    let mut main_r = Vec::with_capacity(total_frames);
    let mut dry_l = Vec::with_capacity(total_frames);
    let mut dry_r = Vec::with_capacity(total_frames);
    let mut mech = Vec::with_capacity(total_frames);
    let mut tail_l = Vec::with_capacity(total_frames);
    let mut tail_r = Vec::with_capacity(total_frames);

    let mut rem = total_frames;
    while rem > 0 {
        let n = rem.min(64);
        graph_a.process_block(n).unwrap();
        let AudioSlice::Stereo(ml, mr) = graph_a.main_output() else {
            panic!("expected stereo main");
        };
        let AudioSlice::Stereo(dl, dr) = graph_a.output("dry").unwrap() else {
            panic!("expected stereo dry");
        };
        let AudioSlice::Mono(mc) = graph_a.output("mech").unwrap() else {
            panic!("expected mono mech");
        };
        let AudioSlice::Stereo(tl, tr) = graph_a.output("tail").unwrap() else {
            panic!("expected stereo tail");
        };
        main_l.extend_from_slice(ml);
        main_r.extend_from_slice(mr);
        dry_l.extend_from_slice(dl);
        dry_r.extend_from_slice(dr);
        mech.extend_from_slice(mc);
        tail_l.extend_from_slice(tl);
        tail_r.extend_from_slice(tr);
        rem -= n;
    }

    // All 4 stems finite and non-silent.
    for (name, buf) in [
        ("main_l", &main_l),
        ("main_r", &main_r),
        ("dry_l", &dry_l),
        ("dry_r", &dry_r),
        ("mech", &mech),
        ("tail_l", &tail_l),
        ("tail_r", &tail_r),
    ] {
        assert!(buf.iter().all(|s| s.is_finite()), "{name} has non-finite");
        assert!(peak_abs_f32(buf) > 0.01, "{name} unexpectedly silent");
    }

    // Mastered output respects -1.0 dBTP limiter ceiling.
    let main_peak = peak_abs_f32(&main_l).max(peak_abs_f32(&main_r));
    assert!(
        main_peak > 0.2 && (main_peak as f64) <= db_to_lin(-0.9),
        "expected mastered rifle peak in (0.2, -0.9 dBTP], got {main_peak}"
    );

    // Stereo decorrelation: outdoor_tail and main must have genuine L != R stereo spread.
    let tail_diff = stereo_diff_rms(&tail_l, &tail_r);
    let tail_rms = rms_f32(&tail_l).max(rms_f32(&tail_r));
    assert!(
        tail_l != tail_r && tail_diff > 0.1 * tail_rms,
        "expected decorrelated stereo tail, diff={tail_diff}, rms={tail_rms}"
    );
    let main_diff = stereo_diff_rms(&main_l, &main_r);
    assert!(
        main_l != main_r && main_diff > 1.0e-4,
        "expected decorrelated stereo main (via outdoor_tail), diff={main_diff}"
    );

    // Verify exact arrival timing of BallisticNWave crack vs FriedlanderBlast + AtmosphericPropagation
    // on the calibrated `dry` stem (both events fire at t = 0.002 s, output aligned by EXPECTED_PDC):
    //   Crack window: [25 ms .. 55 ms] (expected around 2 + 37.8 + 2.48 = 42.3 ms)
    //   Blast window: [60 ms .. 95 ms] (expected around 2 + 72.84 + 2.48 = 77.3 ms)
    let crack_win_start = (0.025 * sr) as usize;
    let crack_win_end = (0.055 * sr) as usize;
    let blast_win_start = (0.060 * sr) as usize;
    let blast_win_end = (0.095 * sr) as usize;

    let (crack_idx, crack_peak) = peak_index_in_window(&dry_l, crack_win_start, crack_win_end);
    let (blast_idx, blast_peak) = peak_index_in_window(&dry_l, blast_win_start, blast_win_end);
    assert!(
        crack_peak > 400.0,
        "expected calibrated supersonic crack > 400 Pa on dry stem, got {crack_peak}"
    );
    assert!(
        blast_peak > 400.0,
        "expected calibrated muzzle blast > 400 Pa on dry stem, got {blast_peak}"
    );
    assert!(
        crack_idx < blast_idx,
        "supersonic N-wave crack (sample {crack_idx}) must arrive BEFORE muzzle blast (sample {blast_idx})"
    );

    let event_and_pdc_s = 0.002 + (EXPECTED_PDC as f64) / sr;
    let measured_crack_s = (crack_idx as f64) / sr - event_and_pdc_s;
    let measured_blast_s = (blast_idx as f64) / sr - event_and_pdc_s;
    let measured_lead_s = measured_blast_s - measured_crack_s;

    assert!(
        (measured_crack_s - expected_nwave_delay_s).abs() < 0.001,
        "crack arrival {:.3} ms differs from geometric {:.3} ms",
        measured_crack_s * 1_000.0,
        expected_nwave_delay_s * 1_000.0
    );
    assert!(
        (measured_blast_s - expected_blast_delay_s).abs() < 0.001,
        "blast arrival {:.3} ms differs from geometric {:.3} ms",
        measured_blast_s * 1_000.0,
        expected_blast_delay_s * 1_000.0
    );
    assert!(
        (measured_lead_s - expected_lead_s).abs() < 0.001,
        "measured crack lead {:.3} ms differs from exact geometric lead {:.3} ms",
        measured_lead_s * 1_000.0,
        expected_lead_s * 1_000.0
    );

    // Bit-identical determinism across independent instances and after reset().
    let (main_l_b, main_r_b) = render_stereo(&mut graph_b, total_frames, 64);
    assert_eq!(main_l, main_l_b);
    assert_eq!(main_r, main_r_b);

    graph_b.reset();
    let (main_l_reset, main_r_reset) = render_stereo(&mut graph_b, total_frames, 64);
    assert_eq!(main_l, main_l_reset);
    assert_eq!(main_r, main_r_reset);

    // Variation jitter across variation_index = 0..4: distinct, bounded, bit-reproducible.
    let base_tpos = 0.85 + 0.6 * 0.40; // 1.09 ms
    let base_size = 0.22;
    let base_bolt_return = 0.068;

    let mut rendered_variations: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    for var_idx in 0..4u32 {
        let opts = CompileOptions {
            variation_index: var_idx,
            apply_jitter: true,
            ..CompileOptions::default()
        };
        let mut g1 = CompiledGraph::compile_with_options(&patch, &reg, &opts).unwrap();
        let mut g2 = CompiledGraph::compile_with_options(&patch, &reg, &opts).unwrap();

        let jittered = g1.resolved_jitter_values();
        assert_eq!(jittered.len(), 3);
        assert_eq!(jittered, g2.resolved_jitter_values());

        let tpos = jittered["nodes.muzzle_blast.params.positive_phase_ms"];
        let size = jittered["nodes.bolt_body.params.size_scale"];
        let bolt_t = jittered["events.bolt_return.time_s"];

        // LogNormal ±8% => scale in [1/1.08, 1.08]; Uniform ±3%; NormalClamped ±5 ms.
        assert!(
            tpos >= base_tpos / 1.08 - 1e-12 && tpos <= base_tpos * 1.08 + 1e-12,
            "var {var_idx}: positive_phase_ms {tpos} out of log_normal ±8% around {base_tpos}"
        );
        assert!(
            size >= base_size * 0.97 - 1e-12 && size <= base_size * 1.03 + 1e-12,
            "var {var_idx}: size_scale {size} out of uniform ±3% around {base_size}"
        );
        assert!(
            (bolt_t - base_bolt_return).abs() <= 0.005 + 1e-12,
            "var {var_idx}: bolt_return.time_s {bolt_t} out of ±5ms around {base_bolt_return}"
        );

        let pcm1 = render_stereo(&mut g1, 7_200, 64);
        let pcm2 = render_stereo(&mut g2, 7_200, 64);
        assert_eq!(pcm1, pcm2, "variation {var_idx} must be bit-reproducible");
        assert!(pcm1.0.iter().all(|s| s.is_finite()));
        assert!(pcm1.1.iter().all(|s| s.is_finite()));
        rendered_variations.push(pcm1);
    }

    for i in 0..rendered_variations.len() {
        for j in (i + 1)..rendered_variations.len() {
            assert_ne!(
                rendered_variations[i].0, rendered_variations[j].0,
                "variations {i} and {j} must be distinct"
            );
        }
    }
}

// ============================================================================
// 2. Physical Arrival Delay Query (`CompiledGraph::physical_arrival_delay_s`)
// ============================================================================

#[test]
fn physical_arrival_delay_query_handles_absent_multiple_delay_mode_and_jitter() {
    let reg = default_registry();

    // 1. No AtmosphericPropagation node -> None.
    let no_air_json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "no_air", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.1, "seed": 1 },
      "nodes": {
        "n": { "type": "utility.Noise", "config": { "color": "White" }, "params": {} }
      },
      "connections": [],
      "outputs": { "main": "n.out" }
    }"#;
    let g_none = CompiledGraph::compile(
        &parse_patch_json(no_air_json).unwrap(),
        &reg,
        &BTreeMap::new(),
        0,
    )
    .unwrap();
    assert_eq!(g_none.physical_arrival_delay_s(), None);

    // 2. Multiple AtmosphericPropagation nodes (including apply_propagation_delay: false)
    //    returns max physical arrival delay and reflects post-jitter resolved params.
    let multi_air_json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "multi_air", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.2, "seed": 99 },
      "variations": {
        "jitter": [
          { "target": "nodes.air_far.params.distance_m", "distribution": "uniform", "range_pct": 0.25 },
          { "target": "nodes.air_far.params.temp_c", "distribution": "uniform", "range_abs": 10.0 }
        ]
      },
      "nodes": {
        "src": { "type": "utility.Noise", "config": {}, "params": { "amplitude_pa": 1.0 } },
        "air_near": {
          "type": "AtmosphericPropagation",
          "config": { "apply_propagation_delay": true, "max_distance_m": 200.0 },
          "params": { "distance_m": 10.0, "source_height_m": 1.5, "listener_height_m": 1.5, "temp_c": 20.0 }
        },
        "air_far": {
          "type": "AtmosphericPropagation",
          "config": { "apply_propagation_delay": false, "max_distance_m": 500.0 },
          "params": { "distance_m": 80.0, "source_height_m": 2.0, "listener_height_m": 6.0, "temp_c": 10.0 }
        },
        "filt": { "type": "utility.Filter", "config": {}, "params": {} }
      },
      "connections": [
        { "from": "src.out", "to": "air_near.in" },
        { "from": "src.out", "to": "air_far.in" },
        { "from": "air_near.out", "to": "filt.in" },
        { "from": "air_far.out", "to": "filt.in" }
      ],
      "outputs": { "main": "filt.out" }
    }"#;
    let patch = parse_patch_json(multi_air_json).unwrap();

    // Nominal (apply_jitter = false): must report air_far's delay even though apply_propagation_delay == false.
    let g_nom = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    let expected_nom = compute_arrival_delay_s(80.0, 2.0, 6.0, 10.0);
    assert!((g_nom.physical_arrival_delay_s().unwrap() - expected_nom).abs() < 1e-12);

    // Jittered (apply_jitter = true): must use post-jitter distance_m and temp_c.
    let opts = CompileOptions {
        variation_index: 2,
        apply_jitter: true,
        ..CompileOptions::default()
    };
    let g_jit = CompiledGraph::compile_with_options(&patch, &reg, &opts).unwrap();
    let jit_d = g_jit.resolved_node_params()["air_far"]["distance_m"];
    let jit_t = g_jit.resolved_node_params()["air_far"]["temp_c"];
    assert!((jit_d - 80.0).abs() > 1e-6 || (jit_t - 10.0).abs() > 1e-6);
    let expected_jit = compute_arrival_delay_s(jit_d, 2.0, 6.0, jit_t);
    assert!((g_jit.physical_arrival_delay_s().unwrap() - expected_jit).abs() < 1e-12);

    // 3. Macro override (--set listener_distance_m=100.0) on canonical rifle patch updates arrival delay.
    let rifle = parse_patch_json(canonical_section_5_1_rifle_patch_json()).unwrap();
    let mut overrides = BTreeMap::new();
    overrides.insert("listener_distance_m".to_string(), 100.0);
    let g_far = CompiledGraph::compile(&rifle, &reg, &overrides, 0).unwrap();
    let expected_far = compute_arrival_delay_s(100.0, 1.5, 1.6, 20.0);
    assert!((g_far.physical_arrival_delay_s().unwrap() - expected_far).abs() < 1e-12);
}

// ============================================================================
// 3. Complete Draft 2020-12 Schema & Descriptor Coverage (all 22 built-in nodes)
// ============================================================================

#[test]
fn all_builtin_nodes_registered_and_phase2_schemas_complete() {
    let reg = default_registry();
    assert_eq!(reg.len(), 23);

    // all_node_descriptors() returns all 23 descriptors deterministically.
    let desc_a = all_node_descriptors();
    let desc_b = all_node_descriptors();
    assert_eq!(desc_a.len(), 23);
    let names_a: Vec<&str> = desc_a.iter().map(|d| d.type_name).collect();
    let names_b: Vec<&str> = desc_b.iter().map(|d| d.type_name).collect();
    assert_eq!(names_a, names_b);

    let desc_set: BTreeSet<&str> = names_a.into_iter().collect();
    let reg_set: BTreeSet<&str> = reg.node_types().collect();
    let expected_set: BTreeSet<&str> = ALL_BUILTIN_NODES.into_iter().collect();
    assert_eq!(desc_set, expected_set);
    assert_eq!(reg_set, expected_set);

    // Validate Draft 2020-12 JSON Schema structure for all 8 Phase 2 nodes.
    for node_name in PHASE2_NODES {
        let schema = reg
            .node_json_schema(node_name)
            .unwrap_or_else(|| panic!("missing schema for `{node_name}`"));
        assert_eq!(
            schema["$schema"],
            "https://json-schema.org/draft/2020-12/schema"
        );
        assert_eq!(schema["title"], node_name);
        assert_eq!(schema["properties"]["type"]["const"], node_name);
        assert_eq!(schema["properties"]["config"]["type"], "object");
        assert_eq!(
            schema["properties"]["config"]["additionalProperties"],
            false
        );
        assert_eq!(schema["properties"]["params"]["type"], "object");
        assert_eq!(
            schema["properties"]["params"]["additionalProperties"],
            false
        );

        let params = schema["properties"]["params"]["properties"]
            .as_object()
            .unwrap();
        assert!(!params.is_empty(), "{node_name} has no params");
        for (pname, pschema) in params {
            let one_of = pschema["oneOf"].as_array().unwrap();
            assert_eq!(one_of.len(), 2, "{node_name}.{pname}");
            assert_eq!(one_of[0]["type"], "number");
            assert_eq!(one_of[1]["$ref"], "#/$defs/ExprString");
        }
    }

    // Specific Phase 2 config schema contracts:
    let nwave = reg.node_json_schema("BallisticNWave").unwrap();
    assert_eq!(
        nwave["properties"]["config"]["properties"]["caliber_mm"]["minimum"],
        1.0
    );
    assert_eq!(
        nwave["properties"]["config"]["properties"]["caliber_mm"]["maximum"],
        500.0
    );
    assert_eq!(
        nwave["properties"]["config"]["properties"]["projectile_length_mm"]["minimum"],
        2.0
    );
    assert_eq!(
        nwave["properties"]["config"]["properties"]["projectile_length_mm"]["maximum"],
        3000.0
    );

    let fireball = reg.node_json_schema("FireballTurbulence").unwrap();
    assert_eq!(
        fireball["properties"]["config"]["properties"]["band_count"]["minimum"],
        2
    );
    assert_eq!(
        fireball["properties"]["config"]["properties"]["band_count"]["maximum"],
        8
    );

    for os_node in ["CoupledFrictionModal", "ElectricArc"] {
        let s = reg.node_json_schema(os_node).unwrap();
        assert_eq!(
            s["properties"]["config"]["properties"]["oversample_factor"]["type"],
            "integer"
        );
        assert_eq!(
            s["properties"]["config"]["properties"]["oversample_factor"]["enum"],
            json!([1, 2, 4, 8])
        );
    }

    let fric = reg.node_json_schema("CoupledFrictionModal").unwrap();
    assert_eq!(
        fric["properties"]["config"]["properties"]["mode_count"]["maximum"],
        64
    );

    let whoosh = reg.node_json_schema("AeolianWhoosh").unwrap();
    assert_eq!(
        whoosh["properties"]["config"]["properties"]["cavity_mode"]["enum"],
        json!(["None", "Helmholtz"])
    );

    let arc = reg.node_json_schema("ElectricArc").unwrap();
    assert_eq!(
        arc["properties"]["config"]["properties"]["arc_mode"]["enum"],
        json!(["AcMains", "HighVoltagePulse", "SingleBolt"])
    );

    let prop = reg.node_json_schema("AtmosphericPropagation").unwrap();
    assert_eq!(
        prop["properties"]["config"]["properties"]["apply_propagation_delay"]["type"],
        "boolean"
    );
    assert_eq!(
        prop["properties"]["config"]["properties"]["max_distance_m"]["minimum"],
        1.0
    );
    assert_eq!(
        prop["properties"]["config"]["properties"]["max_distance_m"]["maximum"],
        20000.0
    );

    let space = reg.node_json_schema("AcousticSpace").unwrap();
    assert_eq!(
        space["properties"]["config"]["properties"]["space_mode"]["enum"],
        json!(["IndoorShoebox", "OutdoorTerrain"])
    );
    assert_eq!(
        space["properties"]["config"]["properties"]["terrain_preset"]["enum"],
        json!(["open_valley", "forest", "urban_canyon", "mountain"])
    );
    let dims = &space["properties"]["config"]["properties"]["room_dimensions_m"];
    assert_eq!(dims["type"], "array");
    assert_eq!(dims["minItems"], 3);
    assert_eq!(dims["maxItems"], 3);
    assert_eq!(dims["items"]["minimum"], 1.0);
    assert_eq!(dims["items"]["maximum"], 200.0);

    let panner = reg.node_json_schema("SpatialPanner").unwrap();
    assert_eq!(
        panner["properties"]["config"]["properties"]["enable_itd"]["type"],
        "boolean"
    );

    // Combined schemas cover all 23 nodes.
    let all_nodes = all_nodes_json_schema(&reg);
    assert_eq!(all_nodes["nodes"].as_object().unwrap().len(), 23);
    assert_eq!(all_nodes["oneOf"].as_array().unwrap().len(), 23);
    assert_eq!(all_nodes["$defs"].as_object().unwrap().len(), 24);

    let bundle = full_schema_bundle(&reg);
    assert_eq!(bundle["nodes"].as_object().unwrap().len(), 23);

    // Verify every single registered node (all 22) instantiates cleanly with defaults and exposes
    // a matching runtime `param_id` + `set_param_by_id` for every declared `ParamSpecMeta`.
    for node_name in ALL_BUILTIN_NODES {
        let factory = reg.get(node_name).unwrap();
        let info = factory.schema_info();
        let mut node = factory
            .instantiate(&BTreeMap::new(), &BTreeMap::new())
            .unwrap();
        assert_eq!(node.descriptor().type_name, node_name);
        for meta in info.params {
            let pid = node.param_id(meta.name).unwrap_or_else(|| {
                panic!("{node_name}: missing runtime param_id for `{}`", meta.name)
            });
            node.set_param_by_id(pid, meta.default).unwrap_or_else(|e| {
                panic!("{node_name}: set_param_by_id({}) failed: {e}", meta.name)
            });
        }
    }
}

// ============================================================================
// 4. Config / Param Typo Hints & Strict Range Validation for all 8 Phase 2 Nodes
// ============================================================================

#[test]
fn all_8_phase2_nodes_report_exact_json_pointers_typo_hints_and_range_errors() {
    let reg = default_registry();

    // (node_type, bad_config_key, expect_cfg_sugg, bad_param_key, expect_param_sugg)
    let typo_cases: [(&str, &str, &str, &str, &str); 8] = [
        (
            "BallisticNWave",
            "calibr_mm",
            "caliber_mm",
            "mach_numbr",
            "mach_number",
        ),
        (
            "FireballTurbulence",
            "band_cont",
            "band_count",
            "crackle_densit",
            "crackle_density",
        ),
        (
            "CoupledFrictionModal",
            "mode_cont",
            "mode_count",
            "stribeck_vel_mp",
            "stribeck_vel_mps",
        ),
        (
            "AeolianWhoosh",
            "cavity_mod",
            "cavity_mode",
            "airspeed_mp",
            "airspeed_mps",
        ),
        (
            "ElectricArc",
            "arc_mod",
            "arc_mode",
            "voltage_kvv",
            "voltage_kv",
        ),
        (
            "AtmosphericPropagation",
            "max_distanc_m",
            "max_distance_m",
            "humidity_pc",
            "humidity_pct",
        ),
        (
            "AcousticSpace",
            "terrain_presett",
            "terrain_preset",
            "wall_absorptio",
            "wall_absorption",
        ),
        (
            "SpatialPanner",
            "enable_itdd",
            "enable_itd",
            "azimuth_degg",
            "azimuth_deg",
        ),
    ];

    for (node_type, bad_cfg, expect_cfg, bad_param, expect_param) in typo_cases {
        // Unknown config key via validate_patch
        let cfg_patch = parse_patch_json(&single_node_patch_json(
            node_type,
            &format!(r#"{{ "{bad_cfg}": 1 }}"#),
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
        raw_cfg.insert(bad_cfg.to_string(), Value::from(1));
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

        // Unknown param key via validate_patch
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

    // Enum variant typos across Phase 2 nodes
    let enum_typos = [
        ("CoupledFrictionModal", "material", "steal", "steel"),
        ("AeolianWhoosh", "cavity_mode", "Helmhotz", "Helmholtz"),
        ("ElectricArc", "arc_mode", "SingleBlt", "SingleBolt"),
        (
            "AcousticSpace",
            "space_mode",
            "OutdorTerrain",
            "OutdoorTerrain",
        ),
        (
            "AcousticSpace",
            "terrain_preset",
            "open_valey",
            "open_valley",
        ),
        (
            "AcousticSpace",
            "terrain_preset",
            "OpenValley",
            "open_valley",
        ),
        (
            "AcousticSpace",
            "terrain_preset",
            "urban_canion",
            "urban_canyon",
        ),
    ];
    for (node_type, field, bad_val, expected_sugg) in enum_typos {
        let p = parse_patch_json(&single_node_patch_json(
            node_type,
            &format!(r#"{{ "{field}": "{bad_val}" }}"#),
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
                assert_eq!(
                    json_pointer,
                    format!("/nodes/n/config/{field}"),
                    "{node_type}"
                );
                assert_eq!(suggestion.as_deref(), Some(expected_sugg), "{node_type}");
            }
            other => panic!("{node_type}: expected SchemaValidation, got {other:?}"),
        }
    }

    // Config range and type errors caught at validate_patch (Exit Code 3)
    let bad_configs: [(&str, &str, &str); 16] = [
        (
            "BallisticNWave",
            r#"{ "caliber_mm": 0.5 }"#,
            "/nodes/n/config/caliber_mm",
        ),
        (
            "BallisticNWave",
            r#"{ "projectile_length_mm": 5000.0 }"#,
            "/nodes/n/config/projectile_length_mm",
        ),
        (
            "FireballTurbulence",
            r#"{ "band_count": 1 }"#,
            "/nodes/n/config/band_count",
        ),
        (
            "FireballTurbulence",
            r#"{ "band_count": 9 }"#,
            "/nodes/n/config/band_count",
        ),
        (
            "CoupledFrictionModal",
            r#"{ "mode_count": 0 }"#,
            "/nodes/n/config/mode_count",
        ),
        (
            "CoupledFrictionModal",
            r#"{ "mode_count": 65 }"#,
            "/nodes/n/config/mode_count",
        ),
        (
            "CoupledFrictionModal",
            r#"{ "oversample_factor": 3 }"#,
            "/nodes/n/config/oversample_factor",
        ),
        (
            "AeolianWhoosh",
            r#"{ "strouhal_number": 0.8 }"#,
            "/nodes/n/config/strouhal_number",
        ),
        (
            "ElectricArc",
            r#"{ "oversample_factor": "X6" }"#,
            "/nodes/n/config/oversample_factor",
        ),
        (
            "AtmosphericPropagation",
            r#"{ "apply_propagation_delay": "true" }"#,
            "/nodes/n/config/apply_propagation_delay",
        ),
        (
            "AtmosphericPropagation",
            r#"{ "max_distance_m": 0.5 }"#,
            "/nodes/n/config/max_distance_m",
        ),
        (
            "AtmosphericPropagation",
            r#"{ "max_distance_m": 25000.0 }"#,
            "/nodes/n/config/max_distance_m",
        ),
        (
            "AcousticSpace",
            r#"{ "room_dimensions_m": [8.0, 6.0] }"#,
            "/nodes/n/config/room_dimensions_m",
        ),
        (
            "AcousticSpace",
            r#"{ "room_dimensions_m": [0.5, 6.0, 3.2] }"#,
            "/nodes/n/config/room_dimensions_m/0",
        ),
        (
            "AcousticSpace",
            r#"{ "room_dimensions_m": [8.0, 250.0, 3.2] }"#,
            "/nodes/n/config/room_dimensions_m/1",
        ),
        (
            "SpatialPanner",
            r#"{ "enable_itd": 1 }"#,
            "/nodes/n/config/enable_itd",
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

    // Cross-boundary errors on Phase 2 nodes: param in config & config in params.
    let param_in_cfg = parse_patch_json(&single_node_patch_json(
        "AtmosphericPropagation",
        r#"{ "distance_m": 25.0 }"#,
        "{}",
        "sink.out",
    ))
    .unwrap();
    match validate_patch(&param_in_cfg, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            message,
            ..
        } => {
            assert_eq!(json_pointer, "/nodes/n/config/distance_m");
            assert!(message.contains("params"), "{message}");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    let cfg_in_param = parse_patch_json(&single_node_patch_json(
        "AcousticSpace",
        "{}",
        r#"{ "terrain_preset": 1.0 }"#,
        "sink.out",
    ))
    .unwrap();
    match validate_patch(&cfg_in_param, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            message,
            ..
        } => {
            assert_eq!(json_pointer, "/nodes/n/params/terrain_preset");
            assert!(message.contains("config"), "{message}");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }
}

// ============================================================================
// 5. End-to-End Rendering of All 8 New Phase 2 Built-in Nodes
// ============================================================================

#[test]
fn all_8_phase2_nodes_render_finite_non_silent_deterministic_audio() {
    let reg = default_registry();

    // 1. FireballTurbulence (triggered explosion + Ffowcs Williams crackle)
    let fireball_json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "fireball_e2e", "category": "explosion" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.2, "seed": 77 },
      "events": [{ "id": "boom", "time_s": 0.002, "target": "fb", "velocity": 1.0 }],
      "nodes": {
        "fb": {
          "type": "FireballTurbulence",
          "config": { "band_count": 6 },
          "params": {
            "gas_temp_k": 2400.0,
            "expansion_rate": 1.2,
            "crackle_density": 300.0,
            "crackle_skewness": 0.8,
            "rumble_decay_s": 0.8,
            "pressure_scale_pa": 500.0
          }
        }
      },
      "connections": [],
      "outputs": { "main": "fb.out" }
    }"#;
    let fb_patch = parse_patch_json(fireball_json).unwrap();
    let mut g1 = CompiledGraph::compile(&fb_patch, &reg, &BTreeMap::new(), 0).unwrap();
    let mut g2 = CompiledGraph::compile(&fb_patch, &reg, &BTreeMap::new(), 0).unwrap();
    let fb1 = render_mono(&mut g1, 4800, 64);
    let fb2 = render_mono(&mut g2, 4800, 64);
    assert!(fb1.iter().all(|s| s.is_finite()));
    assert!(peak_abs_f32(&fb1) > 10.0);
    assert_eq!(fb1, fb2);

    // 2. CoupledFrictionModal (integer oversample_factor 4 == string "X4", PDC = 23)
    let fric_int = r#"{
      "schema_version": "2.0",
      "meta": { "name": "friction_e2e", "category": "foley" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.2, "seed": 88 },
      "nodes": {
        "fric": {
          "type": "CoupledFrictionModal",
          "config": { "material": "steel", "mode_count": 16, "oversample_factor": 4 },
          "params": {
            "slide_velocity_mps": 0.35,
            "normal_force_n": 60.0,
            "mu_static": 0.75,
            "mu_kinetic": 0.30,
            "stribeck_vel_mps": 0.12
          }
        }
      },
      "connections": [],
      "outputs": { "main": "fric.out" }
    }"#;
    let fric_str = fric_int.replace("\"oversample_factor\": 4", "\"oversample_factor\": \"X4\"");
    let mut gf_int = CompiledGraph::compile(
        &parse_patch_json(fric_int).unwrap(),
        &reg,
        &BTreeMap::new(),
        0,
    )
    .unwrap();
    let mut gf_str = CompiledGraph::compile(
        &parse_patch_json(&fric_str).unwrap(),
        &reg,
        &BTreeMap::new(),
        0,
    )
    .unwrap();
    let os4 = physfx_core::oversample::OversampleFactor::X4.round_trip_latency_samples();
    assert_eq!(gf_int.total_pdc_latency_samples(), os4);
    assert_eq!(gf_str.total_pdc_latency_samples(), os4);
    let pf_int = render_mono(&mut gf_int, 4800, 64);
    let pf_str = render_mono(&mut gf_str, 4800, 64);
    assert!(pf_int.iter().all(|s| s.is_finite()));
    assert!(peak_abs_f32(&pf_int) > 1.0e-3);
    assert_eq!(pf_int, pf_str);

    // 3. AeolianWhoosh (both None and Helmholtz cavity modes)
    for cavity in ["None", "Helmholtz"] {
        let whoosh_json = format!(
            r#"{{
              "schema_version": "2.0",
              "meta": {{ "name": "whoosh_{cavity}", "category": "wind" }},
              "render": {{ "sample_rate": 48000, "channels": 1, "duration_s": 0.15, "seed": 55 }},
              "nodes": {{
                "w": {{
                  "type": "AeolianWhoosh",
                  "config": {{ "cavity_mode": "{cavity}", "strouhal_number": 0.21 }},
                  "params": {{
                    "airspeed_mps": 25.0,
                    "object_diameter_m": 0.025,
                    "turbulence": 0.3,
                    "cavity_freq_hz": 800.0,
                    "pressure_scale_pa": 4.0
                  }}
                }}
              }},
              "connections": [],
              "outputs": {{ "main": "w.out" }}
            }}"#
        );
        let mut gw = CompiledGraph::compile(
            &parse_patch_json(&whoosh_json).unwrap(),
            &reg,
            &BTreeMap::new(),
            0,
        )
        .unwrap();
        let pw = render_mono(&mut gw, 4800, 64);
        assert!(pw.iter().all(|s| s.is_finite()));
        assert!(peak_abs_f32(&pw) > 0.1, "AeolianWhoosh {cavity} silent");
    }

    // 4. ElectricArc (AcMains, HighVoltagePulse, SingleBolt + "X4" alias + PDC 23)
    for mode in ["AcMains", "HighVoltagePulse", "SingleBolt"] {
        let arc_json = format!(
            r#"{{
              "schema_version": "2.0",
              "meta": {{ "name": "arc_{mode}", "category": "electric" }},
              "render": {{ "sample_rate": 48000, "channels": 1, "duration_s": 0.15, "seed": 66 }},
              "events": [{{ "id": "zap", "time_s": 0.005, "target": "arc", "velocity": 1.0 }}],
              "nodes": {{
                "arc": {{
                  "type": "ElectricArc",
                  "config": {{ "arc_mode": "{mode}", "oversample_factor": "X4" }},
                  "params": {{
                    "pulse_rate_hz": 120.0,
                    "voltage_kv": 50.0,
                    "gap_mm": 20.0,
                    "stability": 0.6,
                    "hum_mix": 0.3,
                    "pressure_scale_pa": 40.0
                  }}
                }}
              }},
              "connections": [],
              "outputs": {{ "main": "arc.out" }}
            }}"#
        );
        let mut ga = CompiledGraph::compile(
            &parse_patch_json(&arc_json).unwrap(),
            &reg,
            &BTreeMap::new(),
            0,
        )
        .unwrap();
        assert_eq!(ga.total_pdc_latency_samples(), os4);
        let pa = render_mono(&mut ga, 4800, 64);
        assert!(pa.iter().all(|s| s.is_finite()));
        assert!(peak_abs_f32(&pa) > 1.0, "ElectricArc {mode} silent");
    }

    // 5. AcousticSpace (IndoorShoebox + all 4 OutdoorTerrain snake_case presets -> stereo L != R)
    let indoor_json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "indoor_space", "category": "space" },
      "render": { "sample_rate": 48000, "channels": 2, "duration_s": 0.2, "seed": 11 },
      "events": [{ "id": "hit", "time_s": 0.002, "target": "exc", "velocity": 1.0 }],
      "nodes": {
        "exc": { "type": "ContactExciter", "config": { "exciter_mode": "Impact" }, "params": {} },
        "pan": { "type": "SpatialPanner", "config": { "enable_itd": true }, "params": { "azimuth_deg": 35.0, "width": 1.2 } },
        "room": {
          "type": "AcousticSpace",
          "config": {
            "space_mode": "IndoorShoebox",
            "room_dimensions_m": [12.0, 9.0, 4.5]
          },
          "params": { "wall_absorption": 0.2, "rt60_s": 1.4, "early_mix": 0.45, "wet_mix": 1.0 }
        }
      },
      "connections": [
        { "from": "exc.out", "to": "pan.in" },
        { "from": "pan.out", "to": "room.in" }
      ],
      "outputs": { "main": "room.out" }
    }"#;
    let mut g_in = CompiledGraph::compile(
        &parse_patch_json(indoor_json).unwrap(),
        &reg,
        &BTreeMap::new(),
        0,
    )
    .unwrap();
    let (il, ir) = render_stereo(&mut g_in, 4800, 64);
    assert!(il.iter().all(|s| s.is_finite()) && ir.iter().all(|s| s.is_finite()));
    assert!(peak_abs_f32(&il) > 0.01 && il != ir);

    for preset in ["open_valley", "forest", "urban_canyon", "mountain"] {
        let out_json = format!(
            r#"{{
              "schema_version": "2.0",
              "meta": {{ "name": "terrain_{preset}", "category": "space" }},
              "render": {{ "sample_rate": 48000, "channels": 2, "duration_s": 0.2, "seed": 22 }},
              "events": [{{ "id": "hit", "time_s": 0.002, "target": "exc", "velocity": 1.0 }}],
              "nodes": {{
                "exc": {{ "type": "ContactExciter", "config": {{ "exciter_mode": "Impact" }}, "params": {{}} }},
                "room": {{
                  "type": "AcousticSpace",
                  "config": {{
                    "space_mode": "OutdoorTerrain",
                    "terrain_preset": "{preset}"
                  }},
                  "params": {{ "rt60_s": 1.2, "early_mix": 0.5, "wet_mix": 1.0 }}
                }}
              }},
              "connections": [
                {{ "from": "exc.out", "to": "room.in" }}
              ],
              "outputs": {{ "main": "room.out" }}
            }}"#
        );
        let mut g_out = CompiledGraph::compile(
            &parse_patch_json(&out_json).unwrap(),
            &reg,
            &BTreeMap::new(),
            0,
        )
        .unwrap();
        let (ol, or) = render_stereo(&mut g_out, 6000, 64);
        assert!(ol.iter().all(|s| s.is_finite()) && or.iter().all(|s| s.is_finite()));
        assert!(
            peak_abs_f32(&ol) > 1e-4 && ol != or,
            "OutdoorTerrain `{preset}` expected decorrelated stereo output"
        );
    }

    // 6. SpatialPanner right-panned (azimuth +60 deg -> R > L) with enable_itd true & false
    for enable_itd in [true, false] {
        let pan_json = format!(
            r#"{{
              "schema_version": "2.0",
              "meta": {{ "name": "pan_itd_{enable_itd}", "category": "spatial" }},
              "render": {{ "sample_rate": 48000, "channels": 2, "duration_s": 0.1, "seed": 33 }},
              "nodes": {{
                "osc": {{ "type": "utility.Oscillator", "config": {{ "waveform": "Sine" }}, "params": {{ "freq_hz": 440.0, "amplitude_pa": 2.0 }} }},
                "pan": {{ "type": "SpatialPanner", "config": {{ "enable_itd": {enable_itd} }}, "params": {{ "azimuth_deg": 60.0, "width": 1.0 }} }}
              }},
              "connections": [
                {{ "from": "osc.out", "to": "pan.in" }}
              ],
              "outputs": {{ "main": "pan.out" }}
            }}"#
        );
        let mut gp = CompiledGraph::compile(
            &parse_patch_json(&pan_json).unwrap(),
            &reg,
            &BTreeMap::new(),
            0,
        )
        .unwrap();
        let (pl, pr) = render_stereo(&mut gp, 2400, 64);
        assert!(rms_f32(&pr) > rms_f32(&pl) * 1.5, "expected right pan bias");
    }
}
