//! End-to-end integration tests exercising all 10 Phase 1 built-in DSP nodes
//! through `default_registry()`, Draft 2020-12 JSON Schema generation, strict
//! config/param validation with RFC 6901 JSON Pointer typo diagnostics, PDC
//! latency alignment, macro expressions, automation curves, and ControlRate routing.

use std::collections::{BTreeMap, BTreeSet};

use physfx_core::math::db_to_lin;
use physfx_core::signal::AudioSlice;
use physfx_graph::{
    CompiledGraph, GraphError, all_node_descriptors, all_nodes_json_schema, default_registry,
    full_schema_bundle, parse_patch_json, validate_patch,
};
use serde_json::{Value, json};

const ALL_PHASE1_NODES: [&str; 10] = [
    "FriedlanderBlast",
    "ModalBank",
    "ContactExciter",
    "GameFeelMaster",
    "utility.Oscillator",
    "utility.Noise",
    "utility.Filter",
    "utility.Envelope",
    "utility.Waveshaper",
    "utility.ControlMix",
];

const ALL_BUILTIN_NODES: [&str; 22] = [
    "FriedlanderBlast",
    "BallisticNWave",
    "FireballTurbulence",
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

fn rms_f32(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    (sum_sq / samples.len() as f64).sqrt()
}

fn peak_abs_f32(samples: &[f32]) -> f32 {
    samples.iter().copied().map(f32::abs).fold(0.0f32, f32::max)
}

// ============================================================================
// 1. Gunshot-style blast + steel mechanical layer + GameFeelMaster + PDC
// ============================================================================

fn gunshot_patch_json() -> &'static str {
    r#"{
      "schema_version": "2.0",
      "meta": {
        "name": "rifle_shot_phase1_e2e",
        "category": "weapon.gunshot",
        "description": "Modified Friedlander muzzle blast + steel bolt ContactExciter/ModalBank + causal GameFeelMaster"
      },
      "render": {
        "sample_rate": 48000,
        "channels": 2,
        "bit_depth": "pcm24",
        "duration_s": 0.25,
        "seed": 42019
      },
      "macros": {
        "barrel_length_m": { "default": 0.40, "min": 0.15, "max": 0.75 },
        "cinematic_punch": { "default": 0.75, "min": 0.0, "max": 1.0 }
      },
      "events": [
        { "id": "ignition", "time_s": 0.002, "target": "muzzle_blast", "velocity": 1.0 },
        { "id": "bolt_strike", "time_s": 0.002, "target": "bolt_exciter", "velocity": 0.85 },
        { "id": "bolt_return", "time_s": 0.055, "target": "bolt_exciter", "velocity": 0.9 }
      ],
      "automation": [
        {
          "target": "macros.cinematic_punch",
          "points": [
            { "time_s": 0.0, "value": 0.9, "curve": "smoothstep" },
            { "time_s": 0.08, "value": 0.2, "curve": "linear" }
          ]
        },
        {
          "target": "nodes.bolt_body.params.damping_scale",
          "points": [
            { "time_s": 0.0, "value": 1.2, "curve": "linear" },
            { "time_s": 0.15, "value": 3.5, "curve": "smoothstep" }
          ]
        }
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
        "bolt_exciter": {
          "type": "ContactExciter",
          "config": { "exciter_mode": "Impact" },
          "params": {
            "contact_hardness": 0.92,
            "impact_velocity_mps": 4.2
          }
        },
        "bolt_body": {
          "type": "ModalBank",
          "config": { "material": "steel", "mode_count": 32 },
          "params": {
            "size_scale": 0.22,
            "damping_scale": 1.4,
            "strike_position": 0.35,
            "residual_mix": 0.15
          }
        },
        "master": {
          "type": "GameFeelMaster",
          "config": { "oversample_factor": 4, "lookahead_ms": 2.0 },
          "params": {
            "mic_sensitivity_spl_db": 138.0,
            "mic_overload": 0.4,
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
        { "from": "muzzle_blast.out", "to": "master.in", "gain_db": 0.0 },
        { "from": "bolt_body.out", "to": "master.in", "gain_db": 0.0 }
      ],
      "outputs": {
        "main": "master.out",
        "dry_blast": "muzzle_blast.out",
        "mech": "bolt_body.out"
      }
    }"#
}

#[test]
fn gunshot_blast_modal_master_pdc_determinism_macros_and_automation() {
    let reg = default_registry();
    let patch = parse_patch_json(gunshot_patch_json()).unwrap();
    let mut graph_a = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    let mut graph_b = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();

    // Exact PDC latency accounting:
    // GameFeelMaster(4x oversampling = 55 samples, 2.0 ms @ 48 kHz = 96 samples) => 151 samples.
    // FriedlanderBlast, ContactExciter, ModalBank all have 0 latency; output stems `dry_blast` and
    // `mech` receive automatic 151-sample output PDC delay to align with `master.out`.
    const EXPECTED_PDC: usize =
        physfx_core::oversample::OversampleFactor::X4.round_trip_latency_samples() + 96;
    assert_eq!(graph_a.total_pdc_latency_samples(), EXPECTED_PDC);
    assert_eq!(graph_a.node_pdc_out_latency("muzzle_blast"), Some(0));
    assert_eq!(graph_a.node_pdc_out_latency("bolt_exciter"), Some(0));
    assert_eq!(graph_a.node_pdc_out_latency("bolt_body"), Some(0));
    assert_eq!(graph_a.node_pdc_in_latency("master"), Some(0));
    assert_eq!(graph_a.node_pdc_out_latency("master"), Some(EXPECTED_PDC));

    // Verify macro expression resolved accurately: 0.85 + 0.6 * 0.40 = 1.09 ms
    let resolved_tpos = graph_a.resolved_node_params()["muzzle_blast"]["positive_phase_ms"];
    assert!((resolved_tpos - 1.09).abs() < 1e-12);

    // Render 4800 frames (100 ms) collecting main + aligned dry_blast + mech stems.
    let total_frames = 4800;
    let mut main_l_a = Vec::with_capacity(total_frames);
    let mut main_r_a = Vec::with_capacity(total_frames);
    let mut dry_blast_a = Vec::with_capacity(total_frames);
    let mut mech_a = Vec::with_capacity(total_frames);

    let mut rem = total_frames;
    while rem > 0 {
        let n = rem.min(64);
        graph_a.process_block(n).unwrap();
        let AudioSlice::Stereo(l, r) = graph_a.main_output() else {
            panic!("expected stereo main");
        };
        let AudioSlice::Mono(dry) = graph_a.output("dry_blast").unwrap() else {
            panic!("expected mono dry_blast");
        };
        let AudioSlice::Mono(mech) = graph_a.output("mech").unwrap() else {
            panic!("expected mono mech");
        };
        main_l_a.extend_from_slice(l);
        main_r_a.extend_from_slice(r);
        dry_blast_a.extend_from_slice(dry);
        mech_a.extend_from_slice(mech);
        rem -= n;
    }

    // All samples finite, non-silent, and main respects -1.0 dBTP ceiling.
    assert!(main_l_a.iter().all(|s| s.is_finite()));
    assert!(main_r_a.iter().all(|s| s.is_finite()));
    assert!(dry_blast_a.iter().all(|s| s.is_finite()));
    assert!(mech_a.iter().all(|s| s.is_finite()));

    let main_peak = peak_abs_f32(&main_l_a).max(peak_abs_f32(&main_r_a));
    let dry_peak = peak_abs_f32(&dry_blast_a);
    let mech_peak = peak_abs_f32(&mech_a);
    assert!(
        main_peak > 0.1,
        "expected strong mastered blast, got {main_peak}"
    );
    assert!(
        (main_peak as f64) <= db_to_lin(-0.9),
        "expected brickwall limiter ceiling near -1.0 dBTP, got {main_peak}"
    );
    assert!(
        dry_peak > 1_000.0,
        "expected calibrated Pa blast peak > 1000 Pa, got {dry_peak}"
    );
    assert!(
        mech_peak > 0.1,
        "expected non-silent steel modal layer, got {mech_peak}"
    );

    // Verify exact PDC sample alignment on dry_blast and mech stems:
    // Ignition & bolt_strike fire at t = 0.002s = sample 96.
    // After 119-sample output PDC delay, first non-zero sample MUST occur at exact sample 96 + 119 = 215!
    let expected_onset = 96 + EXPECTED_PDC;
    let dry_first_nonzero = dry_blast_a
        .iter()
        .position(|&s| s != 0.0)
        .expect("dry_blast non-silent");
    let mech_first_nonzero = mech_a
        .iter()
        .position(|&s| s != 0.0)
        .expect("mech non-silent");
    assert_eq!(dry_first_nonzero, expected_onset);
    assert_eq!(mech_first_nonzero, expected_onset);

    // Deterministic bit-identical PCM across independent second run AND after reset().
    let (main_l_b, main_r_b) = render_stereo(&mut graph_b, total_frames, 64);
    assert_eq!(main_l_a, main_l_b);
    assert_eq!(main_r_a, main_r_b);

    graph_a.reset();
    let (main_l_reset, main_r_reset) = render_stereo(&mut graph_a, total_frames, 64);
    assert_eq!(main_l_a, main_l_reset);
    assert_eq!(main_r_a, main_r_reset);

    // Macro expression modulation check: changing `barrel_length_m` alters dry_blast waveform.
    let mut long_barrel = BTreeMap::new();
    long_barrel.insert("barrel_length_m".to_string(), 0.75);
    let mut graph_long = CompiledGraph::compile(&patch, &reg, &long_barrel, 0).unwrap();
    let resolved_long = graph_long.resolved_node_params()["muzzle_blast"]["positive_phase_ms"];
    assert!((resolved_long - (0.85 + 0.6 * 0.75)).abs() < 1e-12);
    let (main_l_long, _) = render_stereo(&mut graph_long, total_frames, 64);
    assert_ne!(
        main_l_a, main_l_long,
        "macro override must modulate FriedlanderBlast output"
    );

    // Automation curve modulation check: removing automation alters rendered output.
    let mut no_auto_patch = patch.clone();
    no_auto_patch.automation.clear();
    let mut graph_no_auto =
        CompiledGraph::compile(&no_auto_patch, &reg, &BTreeMap::new(), 0).unwrap();
    let (main_l_no_auto, _) = render_stereo(&mut graph_no_auto, total_frames, 64);
    assert_ne!(
        main_l_a, main_l_no_auto,
        "Smoothstep/Linear automation must modulate real nodes"
    );
}

// ============================================================================
// 2. FriedlanderBlast TntYield mode & ModalBank custom modes[]
// ============================================================================

#[test]
fn friedlander_tnt_yield_mode_and_modal_bank_custom_modes() {
    let reg = default_registry();

    // TntYield mode: omit Parametric-only params (they default cleanly) and check Hopkinson-Cranz scaling:
    // (W=1 kg, R=5 m) vs (W=8 kg, R=10 m) -> same Z = 5, same peak pressure, 2x positive phase duration.
    let tnt_patch_1 = parse_patch_json(
        r#"{
          "schema_version": "2.0",
          "meta": { "name": "tnt_1kg", "category": "explosion" },
          "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.1, "seed": 1 },
          "events": [{ "id": "det", "time_s": 0.0, "target": "blast.trigger", "velocity": 1.0 }],
          "nodes": {
            "blast": {
              "type": "FriedlanderBlast",
              "config": { "mode": "TntYield" },
              "params": { "yield_kg": 1.0, "source_ref_m": 5.0, "rise_time_us": 100.0 }
            }
          },
          "connections": [],
          "outputs": { "main": "blast.out" }
        }"#,
    )
    .unwrap();

    let tnt_patch_8 = parse_patch_json(
        r#"{
          "schema_version": "2.0",
          "meta": { "name": "tnt_8kg", "category": "explosion" },
          "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.1, "seed": 1 },
          "events": [{ "id": "det", "time_s": 0.0, "target": "blast.trigger", "velocity": 1.0 }],
          "nodes": {
            "blast": {
              "type": "FriedlanderBlast",
              "config": { "mode": "TntYield" },
              "params": { "yield_kg": 8.0, "source_ref_m": 10.0, "rise_time_us": 100.0 }
            }
          },
          "connections": [],
          "outputs": { "main": "blast.out" }
        }"#,
    )
    .unwrap();

    let mut g1 = CompiledGraph::compile(&tnt_patch_1, &reg, &BTreeMap::new(), 0).unwrap();
    let mut g8 = CompiledGraph::compile(&tnt_patch_8, &reg, &BTreeMap::new(), 0).unwrap();
    let pcm1 = render_mono(&mut g1, 2048, 64);
    let pcm8 = render_mono(&mut g8, 2048, 64);

    let peak1 = pcm1.iter().copied().fold(0.0f32, f32::max);
    let peak8 = pcm8.iter().copied().fold(0.0f32, f32::max);
    assert!(peak1 > 1_000.0);
    assert!(
        ((peak1 - peak8) / peak1).abs() < 0.02,
        "Hopkinson-Cranz peak pressure must match at equal Z: peak1={peak1}, peak8={peak8}"
    );
    let zc1 = pcm1
        .iter()
        .position(|&s| s < 0.0)
        .expect("rarefaction crossing 1");
    let zc8 = pcm8
        .iter()
        .position(|&s| s < 0.0)
        .expect("rarefaction crossing 8");
    assert!(
        zc8 > zc1 + 50,
        "8x TNT yield at 2x standoff must lengthen positive phase: zc1={zc1}, zc8={zc8}"
    );

    // Custom ModalBank modes[] array with explicit t60_s and damping_ratio.
    let modal_patch = parse_patch_json(
        r#"{
          "schema_version": "2.0",
          "meta": { "name": "custom_modes", "category": "impact" },
          "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.1, "seed": 7 },
          "events": [{ "id": "hit", "time_s": 0.001, "target": "bell", "velocity": 1.0 }],
          "nodes": {
            "bell": {
              "type": "ModalBank",
              "config": {
                "material": "brass",
                "modes": [
                  { "freq_hz": 523.25, "gain": 1.0, "t60_s": 0.6, "shape_pos": 0.5 },
                  { "freq_hz": 1046.5, "gain": 0.55, "damping_ratio": 0.002 }
                ]
              },
              "params": { "size_scale": 1.0, "strike_position": 0.35 }
            }
          },
          "connections": [],
          "outputs": { "main": "bell.out" }
        }"#,
    )
    .unwrap();

    let mut g_modal = CompiledGraph::compile(&modal_patch, &reg, &BTreeMap::new(), 0).unwrap();
    let bell_pcm = render_mono(&mut g_modal, 2048, 64);
    assert!(bell_pcm.iter().all(|s| s.is_finite()));
    assert!(peak_abs_f32(&bell_pcm) > 1.0, "custom modal bank must ring");
}

// ============================================================================
// 3. utility.Envelope -> utility.Filter.cutoff_hz & utility.ControlMix
// ============================================================================

#[test]
fn envelope_and_control_mix_modulate_filter_cutoff_via_control_rate() {
    let reg = default_registry();

    // Case A: Direct utility.Envelope.out -> utility.Filter.params.cutoff_hz (scaled via gain_db)
    let direct_json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "env_to_filter_direct", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.1, "seed": 11 },
      "events": [
        { "id": "open_filter", "time_s": 0.02, "target": "env", "velocity": 1.0 }
      ],
      "nodes": {
        "noise": {
          "type": "utility.Noise",
          "config": { "color": "White" },
          "params": { "amplitude_pa": 1.0 }
        },
        "env": {
          "type": "utility.Envelope",
          "config": { "curve_mode": "Linear" },
          "params": { "attack_ms": 2.0, "decay_ms": 60.0, "sustain": 0.5, "release_ms": 20.0 }
        },
        "filt": {
          "type": "utility.Filter",
          "config": { "filter_type": "LowPass", "slope_db_oct": 24 },
          "params": { "cutoff_hz": 100.0, "q": 0.7071 }
        }
      },
      "connections": [
        { "from": "noise.out", "to": "filt.in" },
        { "from": "env.out", "to": "filt.params.cutoff_hz", "gain_db": 74.0 }
      ],
      "outputs": { "main": "filt.out" }
    }"#;

    let direct_patch = parse_patch_json(direct_json).unwrap();
    let mut g_direct = CompiledGraph::compile(&direct_patch, &reg, &BTreeMap::new(), 0).unwrap();
    let pcm_direct = render_mono(&mut g_direct, 2400, 64);
    assert!(pcm_direct.iter().all(|s| s.is_finite()));

    // Before trigger (t < 0.02s = sample 960): env=0 -> cutoff clamped to 10 Hz (very low RMS).
    // After trigger (samples 1200..2200): env~0.5..1.0 * db_to_lin(74) ~ 2500..5000 Hz (much higher RMS!).
    let rms_before = rms_f32(&pcm_direct[128..896]);
    let rms_after = rms_f32(&pcm_direct[1200..2200]);
    assert!(
        rms_after > rms_before * 4.0,
        "Envelope -> Filter.cutoff_hz should drastically brighten noise: before={rms_before}, after={rms_after}"
    );

    // Case B: Two utility.Envelope lanes combined via utility.ControlMix -> utility.Filter.cutoff_hz
    let mix_json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "env_control_mix_filter", "category": "test" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.1, "seed": 19 },
      "events": [
        { "id": "e1", "time_s": 0.0, "target": "env1", "velocity": 1.0 },
        { "id": "e2", "time_s": 0.025, "target": "env2", "velocity": 1.0 }
      ],
      "nodes": {
        "src": {
          "type": "utility.Noise",
          "config": { "color": "Pink" },
          "params": { "amplitude_pa": 2.0 }
        },
        "env1": {
          "type": "utility.Envelope",
          "config": { "curve_mode": "Exponential" },
          "params": { "attack_ms": 1.0, "decay_ms": 20.0, "sustain": 0.0, "release_ms": 10.0 }
        },
        "env2": {
          "type": "utility.Envelope",
          "config": { "curve_mode": "Linear" },
          "params": { "attack_ms": 1.0, "decay_ms": 30.0, "sustain": 0.8, "release_ms": 10.0 }
        },
        "cmix": {
          "type": "utility.ControlMix",
          "config": { "op": "Sum", "input_count": 2 },
          "params": {
            "weight_0": 2500.0,
            "weight_1": 6000.0,
            "bias": 150.0,
            "min_out": 150.0,
            "max_out": 10000.0
          }
        },
        "filt": {
          "type": "utility.Filter",
          "config": { "filter_type": "LowPass", "slope_db_oct": 12 },
          "params": { "cutoff_hz": 200.0, "q": 0.8 }
        }
      },
      "connections": [
        { "from": "src.out", "to": "filt.in" },
        { "from": "env1.out", "to": "cmix.in_0" },
        { "from": "env2.out", "to": "cmix.in_1" },
        { "from": "cmix.out", "to": "filt.params.cutoff_hz" }
      ],
      "outputs": { "main": "filt.out" }
    }"#;

    let mix_patch = parse_patch_json(mix_json).unwrap();
    let mut g_mix = CompiledGraph::compile(&mix_patch, &reg, &BTreeMap::new(), 0).unwrap();
    let pcm_mix = render_mono(&mut g_mix, 3200, 64);
    assert!(pcm_mix.iter().all(|s| s.is_finite()));
    assert!(rms_f32(&pcm_mix) > 0.05);

    // Changing weight_1 to 0.0 removes the second envelope boost after t=0.025s (sample 1200).
    let mut mix_patch_muted_w1 = mix_patch.clone();
    mix_patch_muted_w1
        .nodes
        .get_mut("cmix")
        .unwrap()
        .params
        .insert(
            "weight_1".to_string(),
            physfx_graph::ParamValue::Number(0.0),
        );
    let mut g_mix_w1_zero =
        CompiledGraph::compile(&mix_patch_muted_w1, &reg, &BTreeMap::new(), 0).unwrap();
    let pcm_mix_w1_zero = render_mono(&mut g_mix_w1_zero, 3200, 64);

    let rms_second_half_full = rms_f32(&pcm_mix[1600..3000]);
    let rms_second_half_zero = rms_f32(&pcm_mix_w1_zero[1600..3000]);
    assert!(
        rms_second_half_full > rms_second_half_zero * 1.5,
        "ControlMix weight_1 must drive second envelope into Filter.cutoff_hz: full={rms_second_half_full}, zero={rms_second_half_zero}"
    );
}

// ============================================================================
// 4. utility.Oscillator -> utility.Waveshaper -> GameFeelMaster (4x PDC)
// ============================================================================

#[test]
fn oscillator_waveshaper_game_feel_master_4x_pdc_alignment_and_oversample_aliases() {
    let reg = default_registry();

    let json_int = r#"{
      "schema_version": "2.0",
      "meta": { "name": "osc_shaper_master_4x", "category": "scifi.synth" },
      "render": { "sample_rate": 48000, "channels": 2, "duration_s": 0.1, "seed": 99 },
      "nodes": {
        "osc": {
          "type": "utility.Oscillator",
          "config": { "waveform": "Saw", "oversample_factor": 4 },
          "params": { "freq_hz": 220.0, "amplitude_pa": 40.0 }
        },
        "osc_dry": {
          "type": "utility.Oscillator",
          "config": { "waveform": "Sine", "oversample_factor": 1 },
          "params": { "freq_hz": 220.0, "amplitude_pa": 10.0 }
        },
        "shaper": {
          "type": "utility.Waveshaper",
          "config": { "shape_mode": "Tanh", "oversample_factor": 4 },
          "params": { "drive_db": 12.0, "asymmetry": 0.25, "mix": 1.0 }
        },
        "master": {
          "type": "GameFeelMaster",
          "config": { "oversample_factor": 4, "lookahead_ms": 2.0 },
          "params": { "mic_sensitivity_spl_db": 106.0, "true_peak_dbtp": -1.0 }
        }
      },
      "connections": [
        { "from": "osc.out", "to": "shaper.in" },
        { "from": "shaper.out", "to": "master.in", "gain_db": 0.0 },
        { "from": "osc_dry.out", "to": "master.in", "gain_db": -6.0 }
      ],
      "outputs": {
        "main": "master.out",
        "dry": "osc_dry.out",
        "shaped": "shaper.out"
      }
    }"#;

    // Exact 4x steep polyphase FIR latencies:
    // osc (4x) = 55, shaper (4x) = 55 => shaper out = 110.
    // osc_dry (1x) = 0 => master in aligns to max(110, 0) = 110 (110-sample PDC delay inserted on osc_dry->master).
    // master (4x oversample = 55 + 2ms lookahead @ 48kHz = 96 = 151) => total = 110 + 151 = 261 samples!
    let os4 = physfx_core::oversample::OversampleFactor::X4.round_trip_latency_samples();
    let master_lat = os4 + 96;
    let total_lat = 2 * os4 + master_lat;
    let patch_int = parse_patch_json(json_int).unwrap();
    let mut g_int = CompiledGraph::compile(&patch_int, &reg, &BTreeMap::new(), 0).unwrap();

    assert_eq!(g_int.node_pdc_out_latency("osc"), Some(os4));
    assert_eq!(g_int.node_pdc_in_latency("shaper"), Some(os4));
    assert_eq!(g_int.node_pdc_out_latency("shaper"), Some(2 * os4));
    assert_eq!(g_int.node_pdc_out_latency("osc_dry"), Some(0));
    assert_eq!(g_int.node_pdc_in_latency("master"), Some(2 * os4));
    assert_eq!(g_int.node_pdc_out_latency("master"), Some(total_lat));
    assert_eq!(g_int.total_pdc_latency_samples(), total_lat);

    let (l_int, r_int) = render_stereo(&mut g_int, 2048, 64);
    assert!(l_int.iter().all(|s| s.is_finite()));
    assert!(r_int.iter().all(|s| s.is_finite()));
    assert!(peak_abs_f32(&l_int) > 0.05);

    // String alias "X4" and "X1" must deserialize identically and yield bit-identical PCM!
    let json_str = json_int
        .replace("\"oversample_factor\": 4", "\"oversample_factor\": \"X4\"")
        .replace("\"oversample_factor\": 1", "\"oversample_factor\": \"X1\"");
    let patch_str = parse_patch_json(&json_str).unwrap();
    let mut g_str = CompiledGraph::compile(&patch_str, &reg, &BTreeMap::new(), 0).unwrap();
    assert_eq!(g_str.total_pdc_latency_samples(), total_lat);
    let (l_str, r_str) = render_stereo(&mut g_str, 2048, 64);
    assert_eq!(l_int, l_str);
    assert_eq!(r_int, r_str);
}

// ============================================================================
// 5. Draft 2020-12 Schema Coverage across all 10 built-in nodes
// ============================================================================

#[test]
fn all_ten_nodes_emit_complete_draft_2020_12_schemas_and_bundles() {
    let reg = default_registry();
    assert_eq!(reg.len(), 22);

    // Descriptor catalog matches default_registry() exactly (22 Phase 1 + Phase 2 + Phase 3A + Phase 3B nodes).
    let catalog = all_node_descriptors();
    assert_eq!(catalog.len(), 22);
    let catalog_names: BTreeSet<&str> = catalog.iter().map(|d| d.type_name).collect();
    let reg_names: BTreeSet<&str> = reg.node_types().collect();
    assert_eq!(catalog_names, reg_names);
    for expected in ALL_BUILTIN_NODES {
        assert!(reg.contains(expected), "missing `{expected}`");
    }

    // Verify every single Phase 1 node schema individually.
    for node_name in ALL_PHASE1_NODES {
        let schema = reg
            .node_json_schema(node_name)
            .unwrap_or_else(|| panic!("missing schema for `{node_name}`"));

        assert_eq!(
            schema["$schema"], "https://json-schema.org/draft/2020-12/schema",
            "{node_name}: missing Draft 2020-12 $schema"
        );
        assert_eq!(schema["title"], node_name);
        assert!(
            schema["summary"].as_str().is_some_and(|s| !s.is_empty()),
            "{node_name}: missing summary"
        );
        assert_eq!(schema["description"], schema["summary"]);
        assert!(
            schema["category"].as_str().is_some_and(|s| !s.is_empty()),
            "{node_name}: missing category"
        );
        assert_eq!(schema["properties"]["type"]["const"], node_name);
        assert_eq!(schema["properties"]["config"]["type"], "object");
        assert_eq!(
            schema["properties"]["config"]["additionalProperties"],
            false
        );
        assert!(
            schema["properties"]["config"]["properties"].is_object(),
            "{node_name}: config.properties must be object"
        );
        assert_eq!(schema["properties"]["params"]["type"], "object");
        assert_eq!(
            schema["properties"]["params"]["additionalProperties"],
            false
        );

        let params_obj = schema["properties"]["params"]["properties"]
            .as_object()
            .expect("params.properties must be object");
        assert!(
            !params_obj.is_empty(),
            "{node_name}: expected at least one param"
        );
        for (pname, pschema) in params_obj {
            let one_of = pschema["oneOf"]
                .as_array()
                .unwrap_or_else(|| panic!("{node_name}.{pname}: missing oneOf"));
            assert_eq!(one_of.len(), 2);
            assert_eq!(one_of[0]["type"], "number");
            assert!(one_of[0]["minimum"].is_number());
            assert!(one_of[0]["maximum"].is_number());
            assert_eq!(one_of[1]["type"], "string");
            assert_eq!(one_of[1]["$ref"], "#/$defs/ExprString");
            assert!(pschema["unit"].is_string());
            assert!(pschema["description"].is_string());
            assert!(pschema["default"].is_number());
        }

        let ports = schema["ports"].as_array().expect("ports array");
        assert!(!ports.is_empty(), "{node_name}: ports must not be empty");
        assert_eq!(schema["$defs"]["ExprString"]["type"], "string");
    }

    // Special node config/param schema checks:
    // 1. oversample_factor integer enum [1, 2, 4, 8]
    for os_node in ["GameFeelMaster", "utility.Oscillator", "utility.Waveshaper"] {
        let s = reg.node_json_schema(os_node).unwrap();
        let os = &s["properties"]["config"]["properties"]["oversample_factor"];
        assert_eq!(os["type"], "integer", "{os_node}");
        assert_eq!(os["enum"], json!([1, 2, 4, 8]), "{os_node}");
    }

    // 2. ModalBank custom modes[] schema
    let mb = reg.node_json_schema("ModalBank").unwrap();
    assert_eq!(
        mb["properties"]["config"]["properties"]["material"]["enum"],
        json!(["steel", "aluminum", "concrete", "glass", "wood", "brass"])
    );
    assert_eq!(
        mb["properties"]["config"]["properties"]["mode_count"]["minimum"],
        1
    );
    assert_eq!(
        mb["properties"]["config"]["properties"]["mode_count"]["maximum"],
        256
    );
    let modes_schema = &mb["properties"]["config"]["properties"]["modes"];
    assert_eq!(modes_schema["type"], "array");
    assert_eq!(modes_schema["maxItems"], 256);
    assert_eq!(
        modes_schema["items"]["required"],
        json!(["freq_hz", "gain"])
    );
    assert!(modes_schema["items"]["properties"]["damping_ratio"].is_object());
    assert!(modes_schema["items"]["properties"]["t60_s"].is_object());
    assert!(modes_schema["items"]["properties"]["shape_pos"].is_object());

    // 3. ControlMix scalar weights + bounds schema
    let cm = reg.node_json_schema("utility.ControlMix").unwrap();
    assert_eq!(
        cm["properties"]["config"]["properties"]["input_count"]["minimum"],
        1
    );
    assert_eq!(
        cm["properties"]["config"]["properties"]["input_count"]["maximum"],
        4
    );
    let cm_params = cm["properties"]["params"]["properties"]
        .as_object()
        .unwrap();
    for expected_p in [
        "weight_0", "weight_1", "weight_2", "weight_3", "bias", "min_out", "max_out",
    ] {
        assert!(
            cm_params.contains_key(expected_p),
            "ControlMix schema missing param `{expected_p}`"
        );
    }

    // 4. Filter slope enum [12, 24]
    let filt = reg.node_json_schema("utility.Filter").unwrap();
    assert_eq!(
        filt["properties"]["config"]["properties"]["slope_db_oct"]["enum"],
        json!([12, 24])
    );

    // 5. all_nodes_json_schema and full_schema_bundle
    let all_nodes = all_nodes_json_schema(&reg);
    assert_eq!(all_nodes, reg.all_nodes_json_schema());
    assert_eq!(
        all_nodes["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    assert_eq!(all_nodes["nodes"].as_object().unwrap().len(), 22);
    assert_eq!(all_nodes["oneOf"].as_array().unwrap().len(), 22);
    assert_eq!(all_nodes["$defs"].as_object().unwrap().len(), 23); // ExprString + 22 nodes

    let bundle = full_schema_bundle(&reg);
    assert_eq!(
        bundle["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    assert_eq!(bundle["schema_version"], "2.0");
    assert!(bundle["patch"]["properties"]["schema_version"].is_object());
    assert_eq!(bundle["nodes"].as_object().unwrap().len(), 22);
    assert_eq!(bundle["materials"].as_array().unwrap().len(), 6);
}

// ============================================================================
// 6. Unknown Config / Param / Enum Typo Suggestions across all 10 nodes
// ============================================================================

fn single_node_patch_json(
    node_type: &str,
    config_json: &str,
    params_json: &str,
    output_endpoint: &str,
) -> String {
    format!(
        r#"{{
          "schema_version": "2.0",
          "meta": {{ "name": "diag_test", "category": "test" }},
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

#[test]
fn all_ten_nodes_report_exact_json_pointer_and_suggestion_for_config_and_param_typos() {
    let reg = default_registry();

    // (node_type, bad_config_key, expected_config_suggestion, bad_param_key, expected_param_suggestion)
    let cases: [(&str, &str, &str, &str, &str); 10] = [
        (
            "FriedlanderBlast",
            "mod",
            "mode",
            "peak_presure_kpa",
            "peak_pressure_kpa",
        ),
        (
            "ModalBank",
            "matrial",
            "material",
            "damping_scal",
            "damping_scale",
        ),
        (
            "ContactExciter",
            "exciter_mod",
            "exciter_mode",
            "contact_hardnes",
            "contact_hardness",
        ),
        (
            "GameFeelMaster",
            "lookahed_ms",
            "lookahead_ms",
            "true_peak_dbtpp",
            "true_peak_dbtp",
        ),
        (
            "utility.Oscillator",
            "wavefrm",
            "waveform",
            "freq_hzz",
            "freq_hz",
        ),
        (
            "utility.Noise",
            "colr",
            "color",
            "amplitude_paa",
            "amplitude_pa",
        ),
        (
            "utility.Filter",
            "filter_typ",
            "filter_type",
            "cutof_hz",
            "cutoff_hz",
        ),
        (
            "utility.Envelope",
            "curve_mod",
            "curve_mode",
            "atack_ms",
            "attack_ms",
        ),
        (
            "utility.Waveshaper",
            "shape_mod",
            "shape_mode",
            "drive_dbb",
            "drive_db",
        ),
        (
            "utility.ControlMix",
            "input_cont",
            "input_count",
            "weights",
            "weight_0",
        ),
    ];

    for (node_type, bad_cfg, expect_cfg, bad_param, expect_param) in cases {
        // 1. Unknown config key through full validate_patch
        let cfg_patch = parse_patch_json(&single_node_patch_json(
            node_type,
            &format!(r#"{{ "{bad_cfg}": 1 }}"#),
            "{}",
            "sink.out",
        ))
        .unwrap();
        let err = validate_patch(&cfg_patch, &reg, &BTreeMap::new()).unwrap_err();
        match err {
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

        // 2. Direct factory.validate_config also reports exact JSON pointer + suggestion
        let mut raw_cfg = BTreeMap::new();
        raw_cfg.insert(bad_cfg.to_string(), Value::from(1));
        let err_direct = reg
            .get(node_type)
            .unwrap()
            .validate_config("n", &raw_cfg)
            .unwrap_err();
        match err_direct {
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

        // 3. Unknown param key through full validate_patch
        let param_patch = parse_patch_json(&single_node_patch_json(
            node_type,
            "{}",
            &format!(r#"{{ "{bad_param}": 1.0 }}"#),
            "sink.out",
        ))
        .unwrap();
        let err = validate_patch(&param_patch, &reg, &BTreeMap::new()).unwrap_err();
        match err {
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
}

#[test]
fn enum_typos_nested_modes_and_config_range_diagnostics() {
    let reg = default_registry();

    // Enum typo: ModalBank material "steal" -> "steel"
    let bad_mat = parse_patch_json(&single_node_patch_json(
        "ModalBank",
        r#"{ "material": "steal" }"#,
        "{}",
        "sink.out",
    ))
    .unwrap();
    match validate_patch(&bad_mat, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/nodes/n/config/material");
            assert_eq!(suggestion.as_deref(), Some("steel"));
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Enum typo: FriedlanderBlast mode "Parametrik" -> "Parametric"
    let bad_mode = parse_patch_json(&single_node_patch_json(
        "FriedlanderBlast",
        r#"{ "mode": "Parametrik" }"#,
        "{}",
        "sink.out",
    ))
    .unwrap();
    match validate_patch(&bad_mode, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/nodes/n/config/mode");
            assert_eq!(suggestion.as_deref(), Some("Parametric"));
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Nested ModeSpec unknown field typo -> /nodes/n/config/modes/0/freq_hzz + suggestion "freq_hz"
    let bad_nested = parse_patch_json(&single_node_patch_json(
        "ModalBank",
        r#"{ "modes": [{ "freq_hzz": 440.0, "gain": 1.0 }] }"#,
        "{}",
        "sink.out",
    ))
    .unwrap();
    match validate_patch(&bad_nested, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            suggestion,
            ..
        } => {
            assert_eq!(json_pointer, "/nodes/n/config/modes/0/freq_hzz");
            assert_eq!(suggestion.as_deref(), Some("freq_hz"));
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Invalid oversample_factor (3) -> /nodes/n/config/oversample_factor
    let bad_os = parse_patch_json(&single_node_patch_json(
        "GameFeelMaster",
        r#"{ "oversample_factor": 3 }"#,
        "{}",
        "sink.out",
    ))
    .unwrap();
    match validate_patch(&bad_os, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation { json_pointer, .. } => {
            assert_eq!(json_pointer, "/nodes/n/config/oversample_factor");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Invalid GameFeelMaster lookahead_ms (15.0 > 10.0) -> /nodes/n/config/lookahead_ms
    let bad_la = parse_patch_json(&single_node_patch_json(
        "GameFeelMaster",
        r#"{ "lookahead_ms": 15.0 }"#,
        "{}",
        "sink.out",
    ))
    .unwrap();
    match validate_patch(&bad_la, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation { json_pointer, .. } => {
            assert_eq!(json_pointer, "/nodes/n/config/lookahead_ms");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Invalid Filter slope_db_oct (18) -> /nodes/n/config/slope_db_oct
    let bad_slope = parse_patch_json(&single_node_patch_json(
        "utility.Filter",
        r#"{ "slope_db_oct": 18 }"#,
        "{}",
        "sink.out",
    ))
    .unwrap();
    match validate_patch(&bad_slope, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation { json_pointer, .. } => {
            assert_eq!(json_pointer, "/nodes/n/config/slope_db_oct");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Invalid ControlMix input_count (5) -> /nodes/n/config/input_count
    let bad_ic = parse_patch_json(&single_node_patch_json(
        "utility.ControlMix",
        r#"{ "input_count": 5 }"#,
        "{}",
        "sink.out",
    ))
    .unwrap();
    match validate_patch(&bad_ic, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation { json_pointer, .. } => {
            assert_eq!(json_pointer, "/nodes/n/config/input_count");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Invalid ControlMix min_out > max_out -> caught at validate_patch (/nodes/n/params/min_out)
    let bad_bounds = parse_patch_json(&single_node_patch_json(
        "utility.ControlMix",
        "{}",
        r#"{ "min_out": 500.0, "max_out": 100.0 }"#,
        "sink.out",
    ))
    .unwrap();
    match validate_patch(&bad_bounds, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation { json_pointer, .. } => {
            assert_eq!(json_pointer, "/nodes/n/params/min_out");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    // Remaining enum variant typos across all built-in nodes
    let enum_cases = [
        ("ContactExciter", "exciter_mode", "Impct", "Impact"),
        ("utility.Oscillator", "waveform", "Triangl", "Triangle"),
        ("utility.Noise", "color", "Velvt", "Velvet"),
        ("utility.Filter", "filter_type", "BandPas", "BandPass"),
        ("utility.Envelope", "curve_mode", "Liner", "Linear"),
        ("utility.Waveshaper", "shape_mode", "Wavefld", "Wavefold"),
        ("utility.ControlMix", "op", "Multipl", "Multiply"),
    ];
    for (node_type, field, typo, expected) in enum_cases {
        let p = parse_patch_json(&single_node_patch_json(
            node_type,
            &format!(r#"{{ "{field}": "{typo}" }}"#),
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
                assert_eq!(suggestion.as_deref(), Some(expected), "{node_type}");
            }
            other => panic!("{node_type}: expected SchemaValidation, got {other:?}"),
        }
    }

    // Cross-boundary errors: param placed in config & config placed in params
    let param_in_cfg = parse_patch_json(&single_node_patch_json(
        "FriedlanderBlast",
        r#"{ "peak_pressure_kpa": 45.0 }"#,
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
            assert_eq!(json_pointer, "/nodes/n/config/peak_pressure_kpa");
            assert!(message.contains("params"), "{message}");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }

    let cfg_in_param = parse_patch_json(&single_node_patch_json(
        "ModalBank",
        "{}",
        r#"{ "material": 1.0 }"#,
        "sink.out",
    ))
    .unwrap();
    match validate_patch(&cfg_in_param, &reg, &BTreeMap::new()).unwrap_err() {
        GraphError::SchemaValidation {
            json_pointer,
            message,
            ..
        } => {
            assert_eq!(json_pointer, "/nodes/n/params/material");
            assert!(message.contains("config"), "{message}");
        }
        other => panic!("expected SchemaValidation, got {other:?}"),
    }
}

#[test]
fn stochastic_contact_exciter_noise_colors_and_envelope_audio_gate_render_cleanly() {
    let reg = default_registry();

    // ContactExciter StochasticStream -> ModalBank (wood) + Velvet noise gated inline by Envelope
    let json = r#"{
      "schema_version": "2.0",
      "meta": { "name": "scrape_and_velvet", "category": "foley" },
      "render": { "sample_rate": 48000, "channels": 1, "duration_s": 0.1, "seed": 31415 },
      "events": [
        { "id": "gate_on", "time_s": 0.005, "target": "gate", "velocity": 1.0 }
      ],
      "nodes": {
        "scrape": {
          "type": "ContactExciter",
          "config": { "exciter_mode": "StochasticStream" },
          "params": {
            "impact_velocity_mps": 1.8,
            "contact_hardness": 0.6,
            "roughness": 0.7,
            "normal_force_n": 25.0,
            "scatter_rate_hz": 400.0
          }
        },
        "wood": {
          "type": "ModalBank",
          "config": { "material": "wood", "mode_count": 16 },
          "params": { "size_scale": 0.8, "damping_scale": 1.0 }
        },
        "velvet": {
          "type": "utility.Noise",
          "config": { "color": "Velvet" },
          "params": { "density_hz": 2500.0, "amplitude_pa": 2.0 }
        },
        "gate": {
          "type": "utility.Envelope",
          "config": { "curve_mode": "Exponential" },
          "params": { "attack_ms": 1.0, "decay_ms": 30.0, "sustain": 0.0, "release_ms": 10.0 }
        },
        "mix_filt": {
          "type": "utility.Filter",
          "config": { "filter_type": "BandPass", "slope_db_oct": 12 },
          "params": { "cutoff_hz": 1200.0, "q": 1.0 }
        }
      },
      "connections": [
        { "from": "scrape.out", "to": "wood.in" },
        { "from": "velvet.out", "to": "gate.in" },
        { "from": "wood.out", "to": "mix_filt.in", "gain_db": 0.0 },
        { "from": "gate.audio_out", "to": "mix_filt.in", "gain_db": -6.0 }
      ],
      "outputs": { "main": "mix_filt.out" }
    }"#;

    let patch = parse_patch_json(json).unwrap();
    let mut g1 = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    let mut g2 = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();
    let pcm1 = render_mono(&mut g1, 2400, 64);
    let pcm2 = render_mono(&mut g2, 2400, 64);
    assert!(pcm1.iter().all(|s| s.is_finite()));
    assert!(peak_abs_f32(&pcm1) > 0.05);
    assert_eq!(pcm1, pcm2);
}
