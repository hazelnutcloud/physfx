//! Dedicated single-test binary enforcing **ZERO heap allocations** inside
//! `CompiledGraph::process_block` across a full real-node Phase 1 + Phase 2 + Phase 3A + Phase 3B
//! DAG containing ALL 22 built-in DSP node types (plus both `AcousticSpace` modes):
//! `FriedlanderBlast`, `BallisticNWave`, `FireballTurbulence`, `ContactExciter`,
//! `ModalBank`, `CoupledFrictionModal`, `AeolianWhoosh`, `ElectricArc`,
//! `MinnaertBubbleStream` (under saturated voice-pool stealing), `RotorBladeBank`,
//! `TurbineSpool` (with supersonic buzz-saw MPTs, BBSAN, afterburner & surge),
//! `PistonEngine1D` (4x oversampled 8-cylinder crossplane V8 with waveguide manifold,
//! Helmholtz mufflers, RPM sweep, hot-gas temperature shift, and throttle lift-off overrun pops),
//! `AtmosphericPropagation`, `SpatialPanner`, `AcousticSpace` (`OutdoorTerrain` &
//! `IndoorShoebox`), `GameFeelMaster`, `utility.Oscillator`, `utility.Noise`,
//! `utility.Filter`, `utility.Envelope`, `utility.Waveshaper`, and
//! `utility.ControlMix` — with active events, macro expressions, automation curves,
//! ControlRate routing, multi-branch PDC latency alignment, `set_macro_by_slot`,
//! `fundamental_period_s`, `physical_arrival_delay_s`, and `reset()`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::{BTreeMap, BTreeSet};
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
fn all_22_builtin_nodes_process_block_performs_zero_heap_allocations() {
    let json = r#"{
      "schema_version": "2.0",
      "meta": {
        "name": "zero_alloc_all_22_builtins",
        "category": "test"
      },
      "render": {
        "sample_rate": 48000,
        "channels": 2,
        "duration_s": 0.12,
        "seed": 2026
      },
      "macros": {
        "barrel_length_m": { "default": 0.4, "min": 0.15, "max": 0.75 },
        "punch": { "default": 0.6, "min": 0.0, "max": 1.0 },
        "distance_m": { "default": 8.0, "min": 1.0, "max": 50.0 }
      },
      "events": [
        { "id": "blast0", "time_s": 0.0, "target": "blast", "velocity": 1.0 },
        { "id": "nwave0", "time_s": 0.0, "target": "nwave", "velocity": 1.0 },
        { "id": "fire0", "time_s": 0.0005, "target": "fireball", "velocity": 0.9 },
        { "id": "hit0", "time_s": 0.001, "target": "exciter", "velocity": 0.9 },
        { "id": "arc0", "time_s": 0.002, "target": "arc", "velocity": 1.0 },
        { "id": "env0", "time_s": 0.0005, "target": "env", "velocity": 1.0 },
        { "id": "hit1", "time_s": 0.012, "target": "exciter", "velocity": 0.7 },
        { "id": "env1", "time_s": 0.012, "target": "env", "velocity": 0.8 },
        { "id": "arc1", "time_s": 0.018, "target": "arc", "velocity": 0.85 }
      ],
      "automation": [
        {
          "target": "macros.punch",
          "points": [
            { "time_s": 0.0, "value": 0.8, "curve": "smoothstep" },
            { "time_s": 0.04, "value": 0.25, "curve": "linear" }
          ]
        },
        {
          "target": "macros.distance_m",
          "points": [
            { "time_s": 0.0, "value": 6.0, "curve": "linear" },
            { "time_s": 0.05, "value": 14.0, "curve": "smoothstep" }
          ]
        },
        {
          "target": "nodes.shaper.params.drive_db",
          "points": [
            { "time_s": 0.0, "value": 6.0, "curve": "linear" },
            { "time_s": 0.04, "value": 18.0, "curve": "smoothstep" }
          ]
        },
        {
          "target": "nodes.panner.params.azimuth_deg",
          "points": [
            { "time_s": 0.0, "value": -45.0, "curve": "linear" },
            { "time_s": 0.05, "value": 45.0, "curve": "smoothstep" }
          ]
        },
        {
          "target": "nodes.whoosh.params.airspeed_mps",
          "points": [
            { "time_s": 0.0, "value": 12.0, "curve": "linear" },
            { "time_s": 0.05, "value": 32.0, "curve": "smoothstep" }
          ]
        },
        {
          "target": "nodes.friction.params.slide_velocity_mps",
          "points": [
            { "time_s": 0.0, "value": 0.25, "curve": "linear" },
            { "time_s": 0.05, "value": 0.65, "curve": "smoothstep" }
          ]
        },
        {
          "target": "nodes.space_outdoor.params.rt60_s",
          "points": [
            { "time_s": 0.0, "value": 0.9, "curve": "linear" },
            { "time_s": 0.05, "value": 1.6, "curve": "smoothstep" }
          ]
        },
        {
          "target": "nodes.rotor.params.descent_rate_mps",
          "points": [
            { "time_s": 0.0, "value": 3.0, "curve": "linear" },
            { "time_s": 0.06, "value": 8.0, "curve": "smoothstep" }
          ]
        },
        {
          "target": "nodes.turbine.params.observer_angle_deg",
          "points": [
            { "time_s": 0.0, "value": 25.0, "curve": "linear" },
            { "time_s": 0.06, "value": 145.0, "curve": "smoothstep" }
          ]
        },
        {
          "target": "nodes.bubbles.params.bubble_rate_hz",
          "points": [
            { "time_s": 0.0, "value": 1800.0, "curve": "linear" },
            { "time_s": 0.06, "value": 2000.0, "curve": "smoothstep" }
          ]
        },
        {
          "target": "nodes.engine.params.rpm",
          "points": [
            { "time_s": 0.0, "value": 3600.0, "curve": "linear" },
            { "time_s": 0.03, "value": 5200.0, "curve": "smoothstep" },
            { "time_s": 0.08, "value": 4200.0, "curve": "linear" }
          ]
        },
        {
          "target": "nodes.engine.params.throttle",
          "points": [
            { "time_s": 0.0, "value": 0.85, "curve": "linear" },
            { "time_s": 0.02, "value": 0.9, "curve": "linear" },
            { "time_s": 0.03, "value": 0.0, "curve": "linear" },
            { "time_s": 0.08, "value": 0.0, "curve": "linear" }
          ]
        },
        {
          "target": "nodes.engine.params.exhaust_temp_k",
          "points": [
            { "time_s": 0.0, "value": 850.0, "curve": "linear" },
            { "time_s": 0.06, "value": 1050.0, "curve": "smoothstep" }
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
        "firearm": {
          "type": "FirearmBlast",
          "config": { "caliber_mm": 5.56, "baffle_count": 7 },
          "params": {
            "barrel_length_m": "macros.barrel_length_m",
            "muzzle_device": 2.0,
            "azimuth_deg": 170.0
          }
        },
        "nwave": {
          "type": "BallisticNWave",
          "config": { "caliber_mm": 5.56, "projectile_length_mm": 23.0 },
          "params": {
            "mach_number": 2.7,
            "miss_distance_m": 2.5,
            "downrange_distance_m": 12.0,
            "ambient_temp_c": 20.0
          }
        },
        "fireball": {
          "type": "FireballTurbulence",
          "config": { "band_count": 4 },
          "params": {
            "gas_temp_k": 2200.0,
            "expansion_rate": 1.5,
            "crackle_density": 240.0,
            "crackle_skewness": 0.8,
            "rumble_decay_s": 0.6,
            "pressure_scale_pa": 300.0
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
        "friction": {
          "type": "CoupledFrictionModal",
          "config": { "material": "steel", "mode_count": 16, "oversample_factor": 4 },
          "params": {
            "slide_velocity_mps": 0.35,
            "normal_force_n": 40.0,
            "mu_static": 0.65,
            "mu_kinetic": 0.35,
            "stribeck_vel_mps": 0.15
          }
        },
        "whoosh": {
          "type": "AeolianWhoosh",
          "config": { "cavity_mode": "Helmholtz", "strouhal_number": 0.20 },
          "params": {
            "airspeed_mps": 20.0,
            "object_diameter_m": 0.03,
            "turbulence": 0.35,
            "cavity_freq_hz": 720.0,
            "pressure_scale_pa": 8.0
          }
        },
        "arc": {
          "type": "ElectricArc",
          "config": { "arc_mode": "SingleBolt", "oversample_factor": 4 },
          "params": {
            "pulse_rate_hz": 120.0,
            "voltage_kv": 80.0,
            "gap_mm": 25.0,
            "stability": 0.4,
            "hum_mix": 0.25,
            "pressure_scale_pa": 60.0
          }
        },
        "rotor": {
          "type": "RotorBladeBank",
          "config": { "blade_count": 4, "blade_radius_m": 5.5 },
          "params": {
            "rpm": 320.0,
            "collective_pitch_deg": 11.0,
            "airspeed_mps": 85.0,
            "descent_rate_mps": 5.0,
            "bvi_intensity": "0.25 + 0.55 * macros.punch"
          }
        },
        "turbine": {
          "type": "TurbineSpool",
          "config": { "fan_blades": 22, "fan_radius_m": 0.85 },
          "params": {
            "n1_rpm": 4800.0,
            "n2_rpm": 14500.0,
            "exhaust_mach": 1.45,
            "observer_angle_deg": 45.0,
            "afterburner_mix": 0.5,
            "surge_depth": 0.35
          }
        },
        "bubbles": {
          "type": "MinnaertBubbleStream",
          "config": {
            "max_voices": 32,
            "fluid_density_kg_m3": 998.0,
            "surface_tension": 0.0728
          },
          "params": {
            "bubble_rate_hz": 2000.0,
            "radius_min_mm": 1.5,
            "radius_max_mm": 8.0,
            "radius_exponent": 2.2,
            "chirp_rate": 0.25,
            "flow_turbulence": 0.4,
            "submersion_depth_m": 0.15,
            "pressure_scale_pa": 2.5
          }
        },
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
            "rpm": 3600.0,
            "throttle": 0.85,
            "load": "0.2 + 0.6 * macros.punch",
            "exhaust_temp_k": 850.0,
            "muffler_damping": 0.4,
            "intake_mix": 0.35,
            "mech_mix": 0.25,
            "overrun_pops": 0.85
          }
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
        "air": {
          "type": "AtmosphericPropagation",
          "config": { "apply_propagation_delay": true, "max_distance_m": 100.0 },
          "params": {
            "distance_m": "macros.distance_m",
            "source_height_m": 1.5,
            "listener_height_m": 1.6,
            "ground_flow_resistivity": 200.0,
            "temp_c": 20.0,
            "humidity_pct": 50.0,
            "pressure_kpa": 101.325
          }
        },
        "panner": {
          "type": "SpatialPanner",
          "config": { "enable_itd": true },
          "params": { "azimuth_deg": -20.0, "width": 1.1 }
        },
        "space_outdoor": {
          "type": "AcousticSpace",
          "config": { "space_mode": "OutdoorTerrain", "terrain_preset": "open_valley" },
          "params": { "wall_absorption": 0.25, "rt60_s": 1.0, "early_mix": 0.45, "wet_mix": 1.0 }
        },
        "space_indoor": {
          "type": "AcousticSpace",
          "config": {
            "space_mode": "IndoorShoebox",
            "room_dimensions_m": [10.0, 7.5, 3.8]
          },
          "params": { "wall_absorption": 0.2, "rt60_s": 0.85, "early_mix": 0.5, "wet_mix": 0.8 }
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
        { "from": "blast.out", "to": "air.in", "gain_db": 0.0 },
        { "from": "firearm.out", "to": "air.in", "gain_db": 0.0 },
        { "from": "fireball.out", "to": "air.in", "gain_db": -3.0 },
        { "from": "modal.out", "to": "air.in", "gain_db": 0.0 },
        { "from": "friction.out", "to": "air.in", "gain_db": -3.0 },
        { "from": "whoosh.out", "to": "air.in", "gain_db": -3.0 },
        { "from": "arc.out", "to": "air.in", "gain_db": 0.0 },
        { "from": "rotor.out", "to": "air.in", "gain_db": -3.0 },
        { "from": "turbine.out", "to": "air.in", "gain_db": -6.0 },
        { "from": "bubbles.out", "to": "air.in", "gain_db": 0.0 },
        { "from": "engine.out", "to": "air.in", "gain_db": -3.0 },
        { "from": "air.out", "to": "panner.in", "gain_db": 0.0 },
        { "from": "nwave.out", "to": "panner.in", "gain_db": 0.0 },
        { "from": "shaper.out", "to": "panner.in", "gain_db": -6.0 },
        { "from": "panner.out", "to": "space_outdoor.in", "gain_db": -6.0 },
        { "from": "panner.out", "to": "space_indoor.in", "gain_db": -9.0 },
        { "from": "panner.out", "to": "master.in", "gain_db": 0.0 },
        { "from": "space_outdoor.out", "to": "master.in", "gain_db": -6.0 },
        { "from": "space_indoor.out", "to": "master.in", "gain_db": -9.0 }
      ],
      "outputs": {
        "main": "master.out",
        "dry_blast": "blast.out",
        "firearm_stem": "firearm.out",
        "shaped": "shaper.out",
        "tail": "space_outdoor.out",
        "bubbles": "bubbles.out",
        "engine": "engine.out"
      }
    }"#;

    let reg = default_registry();
    assert_eq!(reg.len(), 23);

    let patch = parse_patch_json(json).unwrap();
    // Verify the test patch genuinely exercises every single one of the 23 registered node types.
    let used_types: BTreeSet<&str> = patch.nodes.values().map(|n| n.node_type.as_str()).collect();
    let reg_types: BTreeSet<&str> = reg.node_types().collect();
    assert_eq!(
        used_types, reg_types,
        "zero-alloc graph must cover all 23 registered built-in node types"
    );

    let mut graph = CompiledGraph::compile(&patch, &reg, &BTreeMap::new(), 0).unwrap();

    // Exact multi-branch PDC latency accounting:
    // - friction (os4) / arc (os4) / engine (X4 = os4) -> air (in=os4, out=os4)
    // - osc (os2) -> filter (in=os2, out=os2) -> shaper (+os4 = os2+os4)
    // - panner (in=max(os4, 0, os2+os4)=os2+os4, out=os2+os4) -> spaces -> master (+os4+96)
    let os2 = physfx_core::oversample::OversampleFactor::X2.round_trip_latency_samples();
    let os4 = physfx_core::oversample::OversampleFactor::X4.round_trip_latency_samples();
    assert_eq!(graph.node_pdc_out_latency("engine"), Some(os4));
    assert_eq!(graph.node_pdc_in_latency("air"), Some(os4));
    assert_eq!(graph.node_pdc_in_latency("panner"), Some(os2 + os4));
    assert_eq!(graph.total_pdc_latency_samples(), os2 + os4 + os4 + 96);
    assert!(graph.physical_arrival_delay_s().is_some());

    // Multi-PeriodicSource selection: rotor (320 RPM -> 0.1875 s) > engine (3600 RPM 4-stroke -> 0.0333 s) > turbine (4800 RPM -> 0.0125 s).
    let expected_period = 60.0 / 320.0;
    assert!(
        (graph.fundamental_period_s().unwrap() - expected_period).abs() < 1e-12,
        "expected max fundamental period {expected_period}, got {:?}",
        graph.fundamental_period_s()
    );

    let barrel_slot = graph.macro_slot("barrel_length_m").unwrap();
    let blast_node_idx = graph.node_index("blast").unwrap();
    let firearm_node_idx = graph.node_index("firearm").unwrap();
    let exciter_node_idx = graph.node_index("exciter").unwrap();
    let master_sub_handle = graph.node_param_handle("master", "sub_punch_db").unwrap();
    let firearm_dev_handle = graph.node_param_handle("firearm", "muzzle_device").unwrap();
    let dry_idx = graph.output_index("dry_blast").unwrap();
    let firearm_stem_idx = graph.output_index("firearm_stem").unwrap();
    let shaped_idx = graph.output_index("shaped").unwrap();
    let tail_idx = graph.output_index("tail").unwrap();
    let bubbles_idx = graph.output_index("bubbles").unwrap();
    let engine_idx = graph.output_index("engine").unwrap();

    let mut max_abs = 0.0f32;
    let mut bubbles_peak = 0.0f32;
    let mut engine_peak = 0.0f32;
    let mut firearm_peak = 0.0f32;
    // 64 blocks * 64 frames = 4096 frames (~85.3 ms): saturates MinnaertBubbleStream voice
    // stealing and runs 4x oversampled 8-cylinder PistonEngine1D + FirearmBlast through sweeps,
    // live event triggers, O2 purge (tag=1), and direct NodeParamHandle updates with zero allocs.
    assert_zero_allocs("all-23-builtins CompiledGraph::process_block", || {
        let _ = graph.node_index("blast");
        let _ = graph.node_param_handle("master", "sub_punch_db");
        let _ = graph.macro_name(barrel_slot);
        let _ = graph.macro_bounds(barrel_slot);
        let _ = graph.output_channels(dry_idx);
        for block in 0..64 {
            if block == 8 {
                graph.set_macro_by_slot(barrel_slot, 0.65).unwrap();
                graph.trigger_event(firearm_node_idx, 4, 1.0, 0).unwrap();
            }
            if block == 10 {
                graph.trigger_event(firearm_node_idx, 12, 0.0, 1).unwrap();
                graph.set_node_param_by_handle(firearm_dev_handle, 1.0).unwrap();
            }
            if block == 12 {
                graph.set_node_param_by_handle(master_sub_handle, 4.5).unwrap();
                graph.trigger_event(blast_node_idx, 17, 0.8, 42).unwrap();
                graph.trigger_event(firearm_node_idx, 18, 0.95, 0).unwrap();
                graph.trigger_event(exciter_node_idx, 80, 0.9, 99).unwrap();
            }
            graph.process_block(64).unwrap();
            let main = graph.main_output();
            let dry = graph.output_by_index(dry_idx).unwrap();
            let firearm_stem = graph.output_by_index(firearm_stem_idx).unwrap();
            let shaped = graph.output_by_index(shaped_idx).unwrap();
            let tail = graph.output_by_index(tail_idx).unwrap();
            let bubbles = graph.output_by_index(bubbles_idx).unwrap();
            let engine = graph.output_by_index(engine_idx).unwrap();
            assert_eq!(main.frames(), 64);
            assert_eq!(dry.frames(), 64);
            assert_eq!(firearm_stem.frames(), 64);
            assert_eq!(shaped.frames(), 64);
            assert_eq!(tail.frames(), 64);
            assert_eq!(bubbles.frames(), 64);
            assert_eq!(engine.frames(), 64);
            if let AudioSlice::Mono(fa) = firearm_stem {
                for &s in fa {
                    let a = s.abs();
                    if a > firearm_peak {
                        firearm_peak = a;
                    }
                }
            }
            if let AudioSlice::Stereo(l, r) = main {
                for (&sl, &sr) in l.iter().zip(r.iter()) {
                    let m = sl.abs().max(sr.abs());
                    if m > max_abs {
                        max_abs = m;
                    }
                }
            }
            if let AudioSlice::Mono(b) = bubbles {
                for &sb in b {
                    let a = sb.abs();
                    if a > bubbles_peak {
                        bubbles_peak = a;
                    }
                }
            }
            if let AudioSlice::Mono(e) = engine {
                for &se in e {
                    let a = se.abs();
                    if a > engine_peak {
                        engine_peak = a;
                    }
                }
            }
        }
        let _ = graph.physical_arrival_delay_s();
        let _ = graph.fundamental_period_s();
        graph.reset();
        graph.process_block(64).unwrap();
    });

    assert!(max_abs > 0.05, "expected non-silent output, peak={max_abs}");
    assert!(
        bubbles_peak > 0.1,
        "expected active saturated MinnaertBubbleStream stem, peak={bubbles_peak}"
    );
    assert!(
        engine_peak > 0.1,
        "expected active 4x oversampled 8-cyl PistonEngine1D stem, peak={engine_peak}"
    );
    assert!(
        firearm_peak > 10.0,
        "expected active FirearmBlast PressurePa stem, peak={firearm_peak}"
    );
}
