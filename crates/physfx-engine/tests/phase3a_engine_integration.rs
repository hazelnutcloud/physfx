#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use physfx_core::math::{TAU, cos, fabs, lin_to_db, sin, sqrt};
use physfx_core::node::{DspError, DspNode, PeriodicSource, PrepareContext, ProcessContext};
use physfx_core::signal::{
    NodeCategory, NodeDescriptor, PortDirection, PortSpec, PortType, SignalDomain,
};
use physfx_engine::{
    BatchRequest, ExitStatusCode, LoopCycleSource, LoopRequest, LoopSweepConfig, OptimizeRequest,
    RenderRequest, ResourceLimits, SweepAxis, error_to_json, midi_note_and_pitch_fraction_from_hz,
    optimize_patch_with_registry, render_batch_with_registry, render_loop,
    render_loop_with_registry, render_patch_with_registry, write_loop_outputs,
    write_render_outputs,
};
use physfx_graph::{
    NodeFactory, NodeRegistry, NodeSchemaInfo, ParamSpecMeta, ParamValue, Patch, default_registry,
    parse_patch_json,
};
use physfx_io::{inspect_wav_chunks, read_manifest, sha256_hex};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// Test helper: unique temp directories
// ---------------------------------------------------------------------------

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(label: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("physfx_engine_p3a_test_{label}_{pid}_{n}"));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

// ---------------------------------------------------------------------------
// Test DSP node implementing `PeriodicSource` with startup transient + harmonics
// ---------------------------------------------------------------------------

static PERIODIC_PORTS: [PortSpec; 1] = [PortSpec {
    name: "out",
    port_type: PortType::AudioMono,
    direction: PortDirection::Output,
    domain: SignalDomain::PressurePa,
}];

static PERIODIC_DESCRIPTOR: NodeDescriptor = NodeDescriptor {
    type_name: "test.PeriodicHarmonic",
    category: NodeCategory::Utility,
    summary: "Periodic 4-harmonic tone implementing PeriodicSource with 100ms startup ramp",
    ports: &PERIODIC_PORTS,
};

static PERIODIC_PARAMS: [ParamSpecMeta; 2] = [
    ParamSpecMeta {
        name: "freq_hz",
        min: 20.0,
        max: 2000.0,
        default: 120.0,
        unit: "Hz",
        description: "Fundamental frequency in Hz",
    },
    ParamSpecMeta {
        name: "amplitude_pa",
        min: 0.01,
        max: 1000.0,
        default: 20.0,
        unit: "Pa",
        description: "Output acoustic pressure amplitude in Pa",
    },
];

struct PeriodicHarmonicNode {
    freq_hz: f64,
    amplitude_pa: f64,
    sample_rate: f64,
    sample_pos: u64,
}

impl PeriodicSource for PeriodicHarmonicNode {
    fn fundamental_period_s(&self) -> Option<f64> {
        if self.freq_hz.is_finite() && self.freq_hz > 0.0 {
            Some(1.0 / self.freq_hz)
        } else {
            None
        }
    }
}

impl DspNode for PeriodicHarmonicNode {
    fn descriptor(&self) -> &'static NodeDescriptor {
        &PERIODIC_DESCRIPTOR
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> Result<(), DspError> {
        self.sample_rate = ctx.sample_rate.as_f64();
        self.sample_pos = 0;
        Ok(())
    }

    fn reset(&mut self) {
        self.sample_pos = 0;
    }

    fn param_id(&self, name: &str) -> Option<usize> {
        match name {
            "freq_hz" => Some(0),
            "amplitude_pa" => Some(1),
            _ => None,
        }
    }

    fn set_param_by_id(&mut self, id: usize, value: f64) -> Result<(), DspError> {
        match id {
            0 => {
                self.freq_hz = value;
                Ok(())
            }
            1 => {
                self.amplitude_pa = value;
                Ok(())
            }
            _ => Err(DspError::UnknownParam("unknown param")),
        }
    }

    fn as_periodic(&self) -> Option<&dyn PeriodicSource> {
        Some(self)
    }

    fn process(&mut self, ctx: &mut ProcessContext<'_>) -> Result<(), DspError> {
        let out = ctx.audio_out[0].as_mono_mut().expect("mono out");
        let sr = self.sample_rate;
        let ramp_samples = (0.10 * sr) as u64;
        for sample in out.iter_mut().take(ctx.block_frames) {
            let t = (self.sample_pos as f64) / sr;
            // Startup transient over first 100 ms so warmup discard is verified.
            let env = if self.sample_pos < ramp_samples {
                (self.sample_pos as f64) / (ramp_samples as f64)
            } else {
                1.0
            };
            let phase = TAU * self.freq_hz * t;
            let wave = 0.50 * sin(phase)
                + 0.25 * sin(2.0 * phase + 0.3)
                + 0.15 * sin(3.0 * phase + 0.7)
                + 0.10 * sin(4.0 * phase + 1.1);
            *sample = (self.amplitude_pa * env * wave) as f32;
            self.sample_pos += 1;
        }
        Ok(())
    }
}

struct PeriodicHarmonicFactory;

impl NodeFactory for PeriodicHarmonicFactory {
    fn schema_info(&self) -> NodeSchemaInfo {
        NodeSchemaInfo {
            descriptor: &PERIODIC_DESCRIPTOR,
            config_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }),
            params: &PERIODIC_PARAMS,
        }
    }

    fn instantiate(
        &self,
        _config: &BTreeMap<String, Value>,
        resolved_params: &BTreeMap<String, f64>,
    ) -> Result<Box<dyn DspNode>, physfx_graph::GraphError> {
        let freq_hz = resolved_params.get("freq_hz").copied().unwrap_or(120.0);
        let amplitude_pa = resolved_params.get("amplitude_pa").copied().unwrap_or(20.0);
        Ok(Box::new(PeriodicHarmonicNode {
            freq_hz,
            amplitude_pa,
            sample_rate: 48_000.0,
            sample_pos: 0,
        }))
    }
}

fn registry_with_periodic() -> NodeRegistry {
    let mut reg = default_registry();
    reg.register(PeriodicHarmonicFactory);
    reg
}

fn rms_slice(buf: &[f32]) -> f64 {
    let sum_sq: f64 = buf.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    sqrt(sum_sq / (buf.len().max(1) as f64))
}

/// Exact single-frequency DFT amplitude over a slice of length `N` at frequency `freq_hz`.
fn dft_magnitude_at(buf: &[f32], sample_rate: f64, freq_hz: f64) -> f64 {
    let n = buf.len();
    if n == 0 {
        return 0.0;
    }
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    let omega = TAU * freq_hz / sample_rate;
    for (i, &s) in buf.iter().enumerate() {
        let v = f64::from(s);
        let angle = omega * (i as f64);
        re += v * cos(angle);
        im -= v * sin(angle);
    }
    2.0 * sqrt(re * re + im * im) / (n as f64)
}

fn periodic_loop_patch_json() -> String {
    json!({
        "schema_version": "2.0",
        "meta": {
            "name": "rotor_periodic_test",
            "category": "vehicle.rotor",
            "description": "120 Hz periodic harmonic source through GameFeelMaster with dry stem"
        },
        "render": {
            "sample_rate": 48000,
            "channels": 2,
            "bit_depth": "pcm24",
            "duration_s": 1.0,
            "seed": 1337,
            "post_process": {
                "trim_leading_silence": true,
                "auto_trim_tail_db": -60.0,
                "tail_fade_out_ms": 50.0,
                "normalize": {
                    "mode": "momentary_max_lufs",
                    "target_lufs": -14.0,
                    "true_peak_ceiling_dbtp": -1.0
                }
            }
        },
        "macros": {
            "pitch_hz": { "default": 120.0, "min": 40.0, "max": 480.0 }
        },
        "nodes": {
            "src": {
                "type": "test.PeriodicHarmonic",
                "params": {
                    "freq_hz": "macros.pitch_hz",
                    "amplitude_pa": 35.0
                }
            },
            "master": {
                "type": "GameFeelMaster",
                "config": { "oversample_factor": 2, "lookahead_ms": 1.5 },
                "params": {
                    "mic_sensitivity_spl_db": 130.0,
                    "true_peak_dbtp": -1.0
                }
            }
        },
        "connections": [
            { "from": "src.out", "to": "master.in", "gain_db": 0.0 }
        ],
        "outputs": {
            "main": "master.out",
            "dry": "src.out"
        }
    })
    .to_string()
}

// ---------------------------------------------------------------------------
// 1. Cycle-locked `PeriodicSource` loop: click <= 3 dB, zero comb-filter notch,
//    warmup discard, no trim/tail-fade, exact `smpl`/`bext`/`cue ` WAV chunks
// ---------------------------------------------------------------------------

#[test]
fn periodic_source_cycle_locked_loop_has_no_comb_notch_and_exact_smpl_chunk() {
    let reg = registry_with_periodic();
    let raw = periodic_loop_patch_json();
    let patch: Patch = parse_patch_json(&raw).expect("parse patch");

    // 1.013 s is NOT an integer multiple of 1/120 s (121.56 cycles -> snaps to 122 cycles = 48800 frames).
    let req = LoopRequest {
        duration_s: 1.013,
        warmup_s: 0.25,
        crossfade_ms: 60.0, // 2880 samples (7.2 cycles of 120 Hz)
        snap_cycles: true,
        macro_overrides: BTreeMap::new(),
        stems: vec!["dry".to_string()],
        seed_override: Some(777),
        analyze: true,
        limits: ResourceLimits::default(),
    };

    let mut out = render_loop_with_registry(&patch, Some(raw.as_bytes()), &reg, &req)
        .expect("render periodic loop");

    assert_eq!(out.cycle_source, LoopCycleSource::PeriodicSource);
    assert_eq!(out.snapped_cycles, Some(122));
    assert_eq!(out.fundamental_hz, Some(120.0));
    assert_eq!(out.render.main.frames(), 48_800);
    assert!((out.actual_duration_s - (48_800.0 / 48_000.0)).abs() < 1.0e-12);
    assert_eq!(out.render.seed, 777);

    // Loop must NEVER silence-trim or tail-fade even though patch.render.post_process declares them.
    assert_eq!(out.render.main.trim_start_sample, 0);
    assert_eq!(out.render.main.trim_end_sample, 48_800);

    let click_db = out.loop_seam_click_db.expect("loop_seam_click_db computed");
    assert!(
        click_db <= 3.0,
        "expected click-free loop_seam_click_db <= 3.0 dB, got {click_db:.3} dB"
    );
    let telemetry = out.render.telemetry.as_ref().expect("telemetry enabled");
    assert_eq!(telemetry.sanity.loop_seam_click_db, Some(click_db));

    // Zero comb-filter spectral notch & zero +3 dB/-3 dB RMS anomaly across crossfade zone:
    // Compare 6 exact 120 Hz cycles (2400 samples) inside crossfade [0..2880) vs interior [4000..6400).
    let left = &out.render.main.channels[0];
    let xfade_win = &left[0..2400];
    let interior_win = &left[4000..6400];

    let rms_xfade_db = lin_to_db(rms_slice(xfade_win));
    let rms_interior_db = lin_to_db(rms_slice(interior_win));
    assert!(
        fabs(rms_xfade_db - rms_interior_db) < 0.15,
        "crossfade RMS ({rms_xfade_db:.3} dB) diverged from interior RMS ({rms_interior_db:.3} dB)"
    );

    for harmonic in 1..=4 {
        let freq = 120.0 * f64::from(harmonic);
        let mag_xfade = dft_magnitude_at(xfade_win, 48_000.0, freq);
        let mag_interior = dft_magnitude_at(interior_win, 48_000.0, freq);
        let delta_db = fabs(lin_to_db(mag_xfade) - lin_to_db(mag_interior));
        assert!(
            delta_db < 0.25,
            "comb-filter notch detected at {freq} Hz: crossfade vs interior delta = {delta_db:.3} dB"
        );
    }

    // Verify dry stem has exact loop length and non-zero steady-state amplitude (no tail fade).
    let dry = out.render.stems.get("dry").expect("dry stem present");
    assert_eq!(dry[0].len(), 48_800);
    assert!(rms_slice(&dry[0][48_400..48_800]) > 0.01);

    // Write WAVs and verify exact `smpl`, `bext`, and `"peak"` `cue ` chunks via `inspect_wav_chunks`.
    let dir = unique_temp_dir("periodic_loop");
    let wav_path = dir.join("rotor_120hz.wav");
    let written = write_loop_outputs(&patch, &mut out, &wav_path).expect("write loop outputs");
    assert_eq!(written.main_path, wav_path);
    assert_eq!(
        out.render
            .telemetry
            .as_ref()
            .unwrap()
            .output_path
            .as_deref(),
        Some(wav_path.to_string_lossy().as_ref())
    );

    let (expected_note, expected_frac) = midi_note_and_pitch_fraction_from_hz(Some(120.0));
    assert_eq!(expected_note, 46);

    let wav_bytes = std::fs::read(&wav_path).expect("read main loop wav");
    let info = inspect_wav_chunks(&wav_bytes).expect("inspect main loop wav");
    let smpl = info.smpl.expect("smpl chunk embedded");
    assert_eq!(smpl.midi_unity_note, expected_note);
    assert_eq!(smpl.midi_pitch_fraction, expected_frac);
    assert_eq!(smpl.loops.len(), 1);
    assert_eq!(smpl.loops[0].start, 0);
    assert_eq!(smpl.loops[0].end, 48_799);

    let bext = info.bext.expect("bext chunk embedded");
    assert!(bext.coding_history.contains("seed=777"));
    assert!(
        bext.coding_history
            .contains(&format!("patch_sha256={}", sha256_hex(raw.as_bytes())))
    );
    assert_eq!(info.cue_points.len(), 1);
    assert_eq!(info.labels.len(), 1);
    assert_eq!(info.labels[0].label, "peak");

    // Stem WAV also carries the exact `smpl` loop chunk.
    let dry_path = written.stem_paths.get("dry").expect("dry stem path");
    let dry_bytes = std::fs::read(dry_path).expect("read dry loop wav");
    let dry_info = inspect_wav_chunks(&dry_bytes).expect("inspect dry loop wav");
    let dry_smpl = dry_info.smpl.expect("dry stem smpl chunk embedded");
    assert_eq!(dry_smpl.loops.len(), 1);
    assert_eq!(dry_smpl.loops[0].start, 0);
    assert_eq!(dry_smpl.loops[0].end, 48_799);

    // Also verify non-integer-sample period (137 Hz -> 350.365 samples/cycle at 48 kHz)
    // stays click-free and comb-notch-free.
    let mut non_int_overrides = BTreeMap::new();
    non_int_overrides.insert("pitch_hz".to_string(), 137.0);
    let non_int_out = render_loop_with_registry(
        &patch,
        Some(raw.as_bytes()),
        &reg,
        &LoopRequest {
            duration_s: 0.50,
            warmup_s: 0.20,
            crossfade_ms: 50.0,
            snap_cycles: true,
            macro_overrides: non_int_overrides,
            analyze: true,
            ..LoopRequest::default()
        },
    )
    .expect("render 137 Hz non-integer period loop");
    assert_eq!(non_int_out.cycle_source, LoopCycleSource::PeriodicSource);
    assert_eq!(non_int_out.fundamental_hz, Some(137.0));
    let non_int_click = non_int_out.loop_seam_click_db.expect("137 Hz seam click");
    assert!(
        non_int_click <= 3.0,
        "137 Hz non-integer period loop seam click exceeded 3.0 dB: {non_int_click:.3} dB"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 2. Autocorrelation loop snapping (`utility.Oscillator`) + unsnapped noise
//    (`utility.Noise` with `snap_cycles: false`) + loop validation error codes
// ---------------------------------------------------------------------------

#[test]
fn autocorrelation_snaps_oscillator_and_no_snap_cycles_handles_stochastic_noise() {
    // (a) Non-PeriodicSource periodic oscillator (`utility.Oscillator` Saw at 120 Hz).
    let osc_raw = json!({
        "schema_version": "2.0",
        "meta": {
            "name": "saw_autocorr_loop",
            "category": "synth.tone",
            "description": "Sawtooth oscillator without PeriodicSource trait"
        },
        "render": {
            "sample_rate": 48000,
            "channels": 1,
            "bit_depth": "pcm24",
            "duration_s": 1.0,
            "seed": 101
        },
        "nodes": {
            "osc": {
                "type": "utility.Oscillator",
                "config": { "waveform": "Saw", "oversample_factor": 2 },
                "params": { "freq_hz": 120.0, "amplitude_pa": 0.4 }
            }
        },
        "connections": [],
        "outputs": { "main": "osc.out" }
    })
    .to_string();
    let osc_patch = parse_patch_json(&osc_raw).expect("parse osc patch");

    // 0.753 s is NOT an integer multiple of 1/120 s (90.36 cycles -> snaps via autocorrelation).
    let osc_req = LoopRequest {
        duration_s: 0.753,
        warmup_s: 0.1,
        crossfade_ms: 50.0,
        snap_cycles: true,
        analyze: true,
        ..LoopRequest::default()
    };
    let osc_out =
        render_loop(&osc_patch, Some(osc_raw.as_bytes()), &osc_req).expect("render autocorr loop");

    assert_eq!(osc_out.cycle_source, LoopCycleSource::Autocorrelation);
    let osc_click = osc_out.loop_seam_click_db.expect("seam click db");
    assert!(
        osc_click <= 3.0,
        "autocorrelation loop seam click exceeded 3.0 dB: {osc_click:.3} dB"
    );
    let est_f0 = osc_out
        .fundamental_hz
        .expect("autocorrelation loop estimates fundamental_hz via analysis");
    assert!(
        fabs(est_f0 - 120.0) < 2.0,
        "expected estimated fundamental_hz near 120 Hz, got {est_f0}"
    );
    assert!(osc_out.snapped_cycles.is_some());
    assert_eq!(osc_out.loop_region.start_sample, 0);
    assert_eq!(
        osc_out.loop_region.end_sample,
        (osc_out.render.main.frames() - 1) as u32
    );

    // (b) Pure stochastic noise (`utility.Noise` Pink) with `snap_cycles: false`.
    let noise_raw = json!({
        "schema_version": "2.0",
        "meta": {
            "name": "pink_wind_bed",
            "category": "ambience.wind",
            "description": "Stochastic pink noise bed for equal-power loop splice"
        },
        "render": {
            "sample_rate": 48000,
            "channels": 1,
            "bit_depth": "pcm24",
            "duration_s": 1.0,
            "seed": 505
        },
        "nodes": {
            "noise": {
                "type": "utility.Noise",
                "config": { "color": "Pink" },
                "params": { "amplitude_pa": 0.25 }
            }
        },
        "connections": [],
        "outputs": { "main": "noise.out" }
    })
    .to_string();
    let noise_patch = parse_patch_json(&noise_raw).expect("parse noise patch");

    let noise_req = LoopRequest {
        duration_s: 0.80,
        warmup_s: 0.20,
        crossfade_ms: 60.0,
        snap_cycles: false,
        analyze: true,
        ..LoopRequest::default()
    };
    let noise_out = render_loop(&noise_patch, Some(noise_raw.as_bytes()), &noise_req)
        .expect("render unsnapped noise loop");

    assert_eq!(noise_out.cycle_source, LoopCycleSource::Unsnapped);
    assert_eq!(noise_out.snapped_cycles, None);
    assert_eq!(noise_out.fundamental_hz, None);
    assert_eq!(noise_out.render.main.frames(), 38_400);
    assert_eq!(noise_out.loop_region.midi_unity_note, 60);
    assert_eq!(noise_out.loop_region.midi_pitch_fraction, 0);
    let noise_click = noise_out.loop_seam_click_db.expect("noise seam click db");
    assert!(
        noise_click <= 3.0,
        "unsnapped noise loop seam click exceeded 3.0 dB: {noise_click:.3} dB"
    );

    // Equal-power splice must avoid a -3 dB energy dip in the crossfade zone [0..2880).
    let xfade_rms = lin_to_db(rms_slice(&noise_out.render.main.channels[0][0..2880]));
    let body_rms = lin_to_db(rms_slice(&noise_out.render.main.channels[0][2880..38_400]));
    assert!(
        fabs(xfade_rms - body_rms) < 1.5,
        "equal-power noise splice RMS ({xfade_rms:.2} dB) deviated too far from body ({body_rms:.2} dB)"
    );

    // (b2) Broadband stochastic white noise with `snap_cycles: true` gracefully falls back to `Unsnapped`.
    let white_raw = json!({
        "schema_version": "2.0",
        "meta": {
            "name": "white_noise_bed",
            "category": "ambience.wind",
            "description": "Uncorrelated white noise bed testing autocorrelation threshold fallback"
        },
        "render": {
            "sample_rate": 48000,
            "channels": 1,
            "bit_depth": "pcm24",
            "duration_s": 1.0,
            "seed": 506
        },
        "nodes": {
            "noise": {
                "type": "utility.Noise",
                "config": { "color": "White" },
                "params": { "amplitude_pa": 0.25 }
            }
        },
        "connections": [],
        "outputs": { "main": "noise.out" }
    })
    .to_string();
    let white_patch = parse_patch_json(&white_raw).expect("parse white noise patch");
    let noise_auto_out = render_loop(
        &white_patch,
        Some(white_raw.as_bytes()),
        &LoopRequest {
            duration_s: 0.60,
            warmup_s: 0.15,
            crossfade_ms: 50.0,
            snap_cycles: true,
            analyze: true,
            ..LoopRequest::default()
        },
    )
    .expect("render stochastic white noise with snap_cycles: true");
    assert_eq!(noise_auto_out.cycle_source, LoopCycleSource::Unsnapped);
    assert_eq!(noise_auto_out.fundamental_hz, None);
    assert!(
        noise_auto_out.loop_seam_click_db.unwrap() <= 3.0,
        "white noise snap_cycles fallback seam click exceeded 3.0 dB"
    );

    // (c) Error-code matrix: Exit 3 for invalid loop args, Exit 6 for ResourceLimits.
    let bad_xfade = render_loop(
        &noise_patch,
        None,
        &LoopRequest {
            duration_s: 0.5,
            crossfade_ms: 500.0,
            ..LoopRequest::default()
        },
    )
    .unwrap_err();
    assert_eq!(bad_xfade.exit_code(), ExitStatusCode::SchemaValidation);
    assert_eq!(error_to_json(&bad_xfade)["exit_code"], 3);

    let bad_dur = render_loop(
        &noise_patch,
        None,
        &LoopRequest {
            duration_s: 0.0,
            ..LoopRequest::default()
        },
    )
    .unwrap_err();
    assert_eq!(bad_dur.exit_code(), ExitStatusCode::SchemaValidation);

    let over_limit = render_loop(
        &noise_patch,
        None,
        &LoopRequest {
            duration_s: 4.0,
            warmup_s: 2.0,
            crossfade_ms: 60.0,
            limits: ResourceLimits {
                max_duration_s: 5.0,
                ..ResourceLimits::default()
            },
            ..LoopRequest::default()
        },
    )
    .unwrap_err();
    assert_eq!(
        over_limit.exit_code(),
        ExitStatusCode::ResourceLimitExceeded
    );
    assert_eq!(error_to_json(&over_limit)["exit_code"], 6);
}

// ---------------------------------------------------------------------------
// 3. Phase-aligned RTPC `--sweep` + `--loop --snap-cycles` across 4 steps:
//    distinct fundamental_hz & loop_region, consistent loudness, bit-identical
//    parallel rayon determinism, and Exit 3 / Exit 6 error enforcement
// ---------------------------------------------------------------------------

#[test]
fn rtpc_loop_sweep_is_deterministic_phase_aligned_and_enforces_limits() {
    let reg = registry_with_periodic();
    let raw = periodic_loop_patch_json();
    let patch: Patch = parse_patch_json(&raw).expect("parse patch");

    let dir_a = unique_temp_dir("rtpc_sweep_a");
    let dir_b = unique_temp_dir("rtpc_sweep_b");

    let sweep_req = BatchRequest {
        count: 1, // ignored when sweep is non-empty
        seed_override: Some(2026),
        macro_overrides: BTreeMap::new(),
        stems: vec!["dry".to_string()],
        write_manifest: true,
        sweep: vec![SweepAxis {
            param: "pitch_hz".to_string(),
            values: vec![80.0, 120.0, 160.0, 240.0],
        }],
        loop_mode: Some(LoopSweepConfig {
            duration_s: 0.653,
            warmup_s: 0.15,
            crossfade_ms: 40.0,
            snap_cycles: true,
        }),
        limits: ResourceLimits::default(),
    };

    let rep_a = render_batch_with_registry(&patch, Some(raw.as_bytes()), &reg, &dir_a, &sweep_req)
        .expect("sweep run A");
    let rep_b = render_batch_with_registry(&patch, Some(raw.as_bytes()), &reg, &dir_b, &sweep_req)
        .expect("sweep run B");

    assert_eq!(rep_a.status, "ok");
    assert_eq!(rep_b.status, rep_a.status);
    assert_eq!(rep_b.count, rep_a.count);
    assert_eq!(rep_a.count, 4);
    assert_eq!(rep_a.variations.len(), 4);
    assert_eq!(rep_a.entries.len(), 8); // 4 main + 4 dry

    // Bit-identical manifest.json across two parallel rayon runs!
    let manifest_a = std::fs::read(dir_a.join("manifest.json")).expect("read manifest A");
    let manifest_b = std::fs::read(dir_b.join("manifest.json")).expect("read manifest B");
    assert_eq!(
        manifest_a, manifest_b,
        "RTPC sweep manifest.json must be bit-identical across parallel rayon runs"
    );

    let entries = read_manifest(&dir_a.join("manifest.json")).expect("parse manifest");
    assert_eq!(entries.len(), 8);

    let expected_pitches = [80.0, 120.0, 160.0, 240.0];
    let mut distinct_f0 = BTreeSet::new();
    let mut distinct_midi_notes = BTreeSet::new();

    for (idx, &pitch) in expected_pitches.iter().enumerate() {
        let expected_main = format!("rotor_periodic_test_pitch_hz_{}.wav", pitch as u32);
        let expected_dry = format!("rotor_periodic_test_pitch_hz_{}_dry.wav", pitch as u32);

        let wav_a = std::fs::read(dir_a.join(&expected_main)).expect("read sweep main A");
        let wav_b = std::fs::read(dir_b.join(&expected_main)).expect("read sweep main B");
        assert_eq!(
            wav_a, wav_b,
            "step {idx} main WAV must be bit-identical across parallel rayon runs"
        );

        let dry_a = std::fs::read(dir_a.join(&expected_dry)).expect("read sweep dry A");
        let dry_b = std::fs::read(dir_b.join(&expected_dry)).expect("read sweep dry B");
        assert_eq!(
            dry_a, dry_b,
            "step {idx} dry WAV must be bit-identical across parallel rayon runs"
        );

        let main_entry = &entries[idx * 2];
        let dry_entry = &entries[idx * 2 + 1];
        assert_eq!(main_entry.file, expected_main);
        assert_eq!(main_entry.stem, "main");
        assert_eq!(main_entry.variation_index, idx as u32);
        assert_eq!(main_entry.seed, 2026);
        assert_eq!(main_entry.resolved_macros.get("pitch_hz"), Some(&pitch));
        assert_eq!(main_entry.fundamental_hz, Some(pitch));
        distinct_f0.insert(pitch.to_bits());

        // Loudness consistency across all 4 RTPC steps (~ -14.0 LUFS target).
        let lufs = main_entry
            .momentary_max_lufs
            .expect("momentary_max_lufs populated for 0.65s loop");
        assert!(
            fabs(lufs - (-14.0)) < 0.75,
            "step {idx} loudness {lufs:.2} LUFS drifted from -14.0 LUFS target"
        );

        // Exact smpl chunk matches manifest loop_region.
        let lr = main_entry
            .loop_region
            .as_ref()
            .expect("manifest loop_region populated in loop sweep");
        assert_eq!(dry_entry.loop_region.as_ref(), Some(lr));
        let (exp_note, exp_frac) = midi_note_and_pitch_fraction_from_hz(Some(pitch));
        assert_eq!(lr.midi_unity_note, exp_note);
        assert_eq!(lr.midi_pitch_fraction, exp_frac);
        distinct_midi_notes.insert(lr.midi_unity_note);

        let wav_info = inspect_wav_chunks(&wav_a).expect("inspect sweep wav");
        let smpl = wav_info.smpl.expect("smpl chunk in sweep loop wav");
        assert_eq!(smpl.midi_unity_note, lr.midi_unity_note);
        assert_eq!(smpl.midi_pitch_fraction, lr.midi_pitch_fraction);
        assert_eq!(smpl.loops[0].start, lr.start_sample);
        assert_eq!(smpl.loops[0].end, lr.end_sample);

        let seam_db = rep_a.variations[idx]
            .loop_seam_click_db
            .expect("summary loop_seam_click_db populated");
        assert!(
            seam_db <= 3.0,
            "sweep step {idx} seam click exceeded 3.0 dB: {seam_db:.3} dB"
        );
    }

    assert_eq!(distinct_f0.len(), 4);
    assert_eq!(distinct_midi_notes.len(), 4);

    // Error checks: Exit 6 when sweep exceeds max_batch_count, Exit 3 on unknown sweep macro with hint.
    let nonexistent =
        std::env::temp_dir().join(format!("physfx_p3a_sweep_no_dir_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&nonexistent);

    let capped_req = BatchRequest {
        limits: ResourceLimits {
            max_batch_count: 3,
            ..ResourceLimits::default()
        },
        ..sweep_req.clone()
    };
    let err_cap =
        render_batch_with_registry(&patch, None, &reg, &nonexistent, &capped_req).unwrap_err();
    assert_eq!(err_cap.exit_code(), ExitStatusCode::ResourceLimitExceeded);
    assert_eq!(error_to_json(&err_cap)["exit_code"], 6);
    assert!(!nonexistent.exists());

    let typo_req = BatchRequest {
        sweep: vec![SweepAxis {
            param: "ptich_hz".to_string(),
            values: vec![100.0, 200.0],
        }],
        ..BatchRequest::default()
    };
    let err_typo =
        render_batch_with_registry(&patch, None, &reg, &nonexistent, &typo_req).unwrap_err();
    assert_eq!(err_typo.exit_code(), ExitStatusCode::SchemaValidation);
    let typo_json = error_to_json(&err_typo);
    assert_eq!(typo_json["exit_code"], 3);
    assert_eq!(typo_json["suggestion"], "pitch_hz");

    // Multi-axis Cartesian non-loop RTPC sweep (`2 x 2 = 4`) with jitter rules in patch:
    // verifies exact Cartesian order, filenames, and `apply_jitter: false`.
    let multi_raw = json!({
        "schema_version": "2.0",
        "meta": {
            "name": "multi_axis_sweep",
            "category": "synth.tone",
            "description": "Two-axis RTPC sweep test with jitter rules disabled during sweeps"
        },
        "render": {
            "sample_rate": 48000,
            "channels": 1,
            "bit_depth": "pcm16",
            "duration_s": 0.15,
            "seed": 55
        },
        "macros": {
            "freq": { "default": 200.0, "min": 100.0, "max": 1000.0 },
            "amp": { "default": 0.5, "min": 0.1, "max": 1.0 }
        },
        "variations": {
            "jitter": [
                { "target": "macros.freq", "distribution": "uniform", "range_abs": 50.0 }
            ]
        },
        "nodes": {
            "osc": {
                "type": "utility.Oscillator",
                "config": { "waveform": "Sine", "oversample_factor": 1 },
                "params": {
                    "freq_hz": "macros.freq",
                    "amplitude_pa": "macros.amp"
                }
            }
        },
        "connections": [],
        "outputs": { "main": "osc.out" }
    })
    .to_string();
    let multi_patch = parse_patch_json(&multi_raw).expect("parse multi patch");
    let multi_dir = unique_temp_dir("multi_axis_sweep");
    let multi_rep = render_batch_with_registry(
        &multi_patch,
        Some(multi_raw.as_bytes()),
        &reg,
        &multi_dir,
        &BatchRequest {
            write_manifest: true,
            sweep: vec![
                SweepAxis {
                    param: "freq".to_string(),
                    values: vec![200.0, 400.0],
                },
                SweepAxis {
                    param: "amp".to_string(),
                    values: vec![0.25, 0.75],
                },
            ],
            ..BatchRequest::default()
        },
    )
    .expect("render 2x2 sweep");
    assert_eq!(multi_rep.count, 4);
    assert_eq!(
        multi_rep.variations[0].main_file,
        "multi_axis_sweep_freq_200_amp_0p25.wav"
    );
    assert_eq!(
        multi_rep.variations[1].main_file,
        "multi_axis_sweep_freq_200_amp_0p75.wav"
    );
    assert_eq!(
        multi_rep.variations[2].main_file,
        "multi_axis_sweep_freq_400_amp_0p25.wav"
    );
    assert_eq!(
        multi_rep.variations[3].main_file,
        "multi_axis_sweep_freq_400_amp_0p75.wav"
    );
    // Jitter MUST NOT be applied to RTPC sweep points!
    for v in &multi_rep.variations {
        assert!(v.resolved_jitter_values.is_empty());
        assert!(v.loop_region.is_none());
    }
    assert_eq!(multi_rep.variations[2].resolved_macros["freq"], 400.0);
    assert_eq!(multi_rep.variations[2].resolved_macros["amp"], 0.25);

    // Out-of-bounds and empty sweep axes return Exit Code 3.
    let err_oob = render_batch_with_registry(
        &multi_patch,
        None,
        &reg,
        &nonexistent,
        &BatchRequest {
            sweep: vec![SweepAxis {
                param: "freq".to_string(),
                values: vec![200.0, 9999.0],
            }],
            ..BatchRequest::default()
        },
    )
    .unwrap_err();
    assert_eq!(err_oob.exit_code(), ExitStatusCode::SchemaValidation);

    let err_empty = render_batch_with_registry(
        &multi_patch,
        None,
        &reg,
        &nonexistent,
        &BatchRequest {
            sweep: vec![SweepAxis {
                param: "freq".to_string(),
                values: vec![],
            }],
            ..BatchRequest::default()
        },
    )
    .unwrap_err();
    assert_eq!(err_empty.exit_code(), ExitStatusCode::SchemaValidation);

    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
    let _ = std::fs::remove_dir_all(&multi_dir);
}

// ---------------------------------------------------------------------------
// 4. Deterministic parallel CMA-ES reference optimizer (`optimize_patch_with_registry`):
//    2D macro recovery, bit-identical seed reproducibility, 1D node-param recovery,
//    cross-sample-rate 44.1 kHz -> 48 kHz resampling, and Exit 3 / Exit 6 errors
// ---------------------------------------------------------------------------

fn filtered_saw_patch_json(sample_rate: u32, cutoff_hz: f64, amp: f64) -> String {
    json!({
        "schema_version": "2.0",
        "meta": {
            "name": "filtered_saw_opt",
            "category": "synth.tone",
            "description": "Sawtooth through low-pass filter for reference optimization verification"
        },
        "render": {
            "sample_rate": sample_rate,
            "channels": 1,
            "bit_depth": "f32",
            "duration_s": 0.25,
            "seed": 12345
        },
        "macros": {
            "cutoff_hz": { "default": cutoff_hz, "min": 200.0, "max": 4000.0 },
            "amp": { "default": amp, "min": 0.1, "max": 1.0 }
        },
        "nodes": {
            "osc": {
                "type": "utility.Oscillator",
                "config": { "waveform": "Saw", "oversample_factor": 2 },
                "params": {
                    "freq_hz": 180.0,
                    "amplitude_pa": "macros.amp"
                }
            },
            "lpf": {
                "type": "utility.Filter",
                "config": { "filter_type": "LowPass", "slope_db_oct": 24 },
                "params": {
                    "cutoff_hz": "macros.cutoff_hz",
                    "q": 0.707
                }
            }
        },
        "connections": [
            { "from": "osc.out", "to": "lpf.in", "gain_db": 0.0 }
        ],
        "outputs": { "main": "lpf.out" }
    })
    .to_string()
}

#[test]
fn optimize_patch_converges_reproducibly_and_handles_cross_sr_and_errors() {
    let reg = default_registry();
    let dir = unique_temp_dir("optimize_cmaes");

    // Ground truth at 48 kHz: cutoff_hz = 2200.0, amp = 0.80.
    let true_cutoff = 2200.0;
    let true_amp = 0.80;
    let gt_raw = filtered_saw_patch_json(48_000, true_cutoff, true_amp);
    let gt_patch = parse_patch_json(&gt_raw).expect("parse gt patch");
    let mut gt_render =
        render_patch_with_registry(&gt_patch, None, &reg, &RenderRequest::default())
            .expect("render gt");
    let ref_48k_path = dir.join("ref_48k.wav");
    write_render_outputs(&gt_patch, &mut gt_render, &ref_48k_path).expect("write ref 48k");

    // Perturbed starting patch: cutoff_hz = 450.0, amp = 0.25.
    let init_cutoff = 450.0;
    let init_amp = 0.25;
    let start_raw = filtered_saw_patch_json(48_000, init_cutoff, init_amp);
    let start_patch = parse_patch_json(&start_raw).expect("parse start patch");

    let opt_req = OptimizeRequest {
        reference_path: ref_48k_path.clone(),
        param_patterns: vec!["macros.*".to_string()],
        budget: 60,
        seed: 7,
        limits: ResourceLimits::default(),
    };

    let (tuned_a, rep_a) =
        optimize_patch_with_registry(&start_patch, Some(start_raw.as_bytes()), &reg, &opt_req)
            .expect("optimize run A");
    let (tuned_b, rep_b) =
        optimize_patch_with_registry(&start_patch, Some(start_raw.as_bytes()), &reg, &opt_req)
            .expect("optimize run B");

    assert_eq!(rep_a.status, "ok");
    assert_eq!(rep_a.evaluations, 60);
    assert!(rep_a.generations >= 1);
    assert!(rep_a.reference_diff.enabled);
    assert!(
        rep_a.best_loss < rep_a.initial_loss * 0.4,
        "expected best_loss ({:.4}) < 0.4 * initial_loss ({:.4})",
        rep_a.best_loss,
        rep_a.initial_loss
    );

    // Parameters must move strongly toward ground truth.
    let rec_cutoff = *rep_a
        .tuned_params
        .get("macros.cutoff_hz")
        .expect("cutoff tuned");
    let rec_amp = *rep_a.tuned_params.get("macros.amp").expect("amp tuned");
    assert!(
        fabs(rec_cutoff - true_cutoff) < fabs(init_cutoff - true_cutoff) * 0.35,
        "cutoff_hz did not move strongly toward {true_cutoff}: got {rec_cutoff}"
    );
    assert!(
        fabs(rec_amp - true_amp) < fabs(init_amp - true_amp) * 0.35,
        "amp did not move strongly toward {true_amp}: got {rec_amp}"
    );
    assert_eq!(
        tuned_a.macros["cutoff_hz"].default.to_bits(),
        rec_cutoff.to_bits()
    );
    assert_eq!(tuned_a.macros["amp"].default.to_bits(), rec_amp.to_bits());

    // Bit-identical determinism across two parallel rayon runs with seed = 7!
    assert_eq!(
        rep_a.best_loss.to_bits(),
        rep_b.best_loss.to_bits(),
        "best_loss must be bit-identical across runs with identical seed"
    );
    assert_eq!(rep_a.tuned_params.len(), rep_b.tuned_params.len());
    for (k, &va) in &rep_a.tuned_params {
        let vb = rep_b.tuned_params[k];
        assert_eq!(
            va.to_bits(),
            vb.to_bits(),
            "tuned param `{k}` diverged across deterministic runs: {va} vs {vb}"
        );
    }
    assert_eq!(
        tuned_a.macros["cutoff_hz"].default.to_bits(),
        tuned_b.macros["cutoff_hz"].default.to_bits()
    );

    // 1D optimization directly on `nodes.lpf.params.cutoff_hz` (d == 1).
    let start_1d_raw = filtered_saw_patch_json(48_000, 450.0, true_amp);
    let start_1d = parse_patch_json(&start_1d_raw).expect("parse 1d start");
    let (tuned_1d, rep_1d) = optimize_patch_with_registry(
        &start_1d,
        None,
        &reg,
        &OptimizeRequest {
            reference_path: ref_48k_path.clone(),
            param_patterns: vec!["nodes.lpf.params.cutoff_hz".to_string()],
            budget: 40,
            seed: 13,
            limits: ResourceLimits::default(),
        },
    )
    .expect("optimize 1D node param");
    assert!(
        rep_1d.best_loss < rep_1d.initial_loss * 0.4,
        "1D node-param optimization failed to converge: {:.4} vs {:.4}",
        rep_1d.best_loss,
        rep_1d.initial_loss
    );
    assert!(matches!(
        tuned_1d.nodes["lpf"].params.get("cutoff_hz"),
        Some(ParamValue::Number(_))
    ));

    // Cross-sample-rate optimization: 44.1 kHz reference WAV vs 48 kHz patch!
    let gt_44k_raw = filtered_saw_patch_json(44_100, true_cutoff, true_amp);
    let gt_44k = parse_patch_json(&gt_44k_raw).expect("parse gt 44.1k");
    let mut gt_44k_render =
        render_patch_with_registry(&gt_44k, None, &reg, &RenderRequest::default())
            .expect("render gt 44.1k");
    let ref_44k_path = dir.join("ref_44100.wav");
    write_render_outputs(&gt_44k, &mut gt_44k_render, &ref_44k_path).expect("write ref 44.1k");

    let (_, rep_cross_sr) = optimize_patch_with_registry(
        &start_patch,
        None,
        &reg,
        &OptimizeRequest {
            reference_path: ref_44k_path,
            param_patterns: vec!["macros.*".to_string()],
            budget: 50,
            seed: 19,
            limits: ResourceLimits::default(),
        },
    )
    .expect("cross-SR optimize");
    assert!(
        rep_cross_sr.best_loss < rep_cross_sr.initial_loss * 0.4,
        "cross-SR optimization failed to converge: {:.4} vs {:.4}",
        rep_cross_sr.best_loss,
        rep_cross_sr.initial_loss
    );

    // Error-code matrix:
    // (a) budget > max_optimize_budget -> Exit Code 6
    let err_budget_cap = optimize_patch_with_registry(
        &start_patch,
        None,
        &reg,
        &OptimizeRequest {
            reference_path: ref_48k_path.clone(),
            param_patterns: vec!["macros.*".to_string()],
            budget: 101,
            seed: 0,
            limits: ResourceLimits {
                max_optimize_budget: 100,
                ..ResourceLimits::default()
            },
        },
    )
    .unwrap_err();
    assert_eq!(
        err_budget_cap.exit_code(),
        ExitStatusCode::ResourceLimitExceeded
    );
    assert_eq!(error_to_json(&err_budget_cap)["exit_code"], 6);

    // (b) budget == 0 -> Exit Code 3
    let err_zero_budget = optimize_patch_with_registry(
        &start_patch,
        None,
        &reg,
        &OptimizeRequest {
            reference_path: ref_48k_path.clone(),
            param_patterns: vec!["macros.*".to_string()],
            budget: 0,
            seed: 0,
            limits: ResourceLimits::default(),
        },
    )
    .unwrap_err();
    assert_eq!(
        err_zero_budget.exit_code(),
        ExitStatusCode::SchemaValidation
    );

    // (c) Unknown param pattern -> Exit Code 3 with JSON Pointer + Levenshtein suggestion
    let err_unknown_pat = optimize_patch_with_registry(
        &start_patch,
        None,
        &reg,
        &OptimizeRequest {
            reference_path: ref_48k_path.clone(),
            param_patterns: vec!["macros.cutof_hz".to_string()],
            budget: 10,
            seed: 0,
            limits: ResourceLimits::default(),
        },
    )
    .unwrap_err();
    assert_eq!(
        err_unknown_pat.exit_code(),
        ExitStatusCode::SchemaValidation
    );
    let err_json = error_to_json(&err_unknown_pat);
    assert_eq!(err_json["exit_code"], 3);
    assert_eq!(err_json["json_pointer"], "/macros/cutof_hz");
    assert_eq!(err_json["suggestion"], "macros.cutoff_hz");

    // (d) Init-time `config` target rejected with Exit Code 3
    let err_config_pat = optimize_patch_with_registry(
        &start_patch,
        None,
        &reg,
        &OptimizeRequest {
            reference_path: ref_48k_path.clone(),
            param_patterns: vec!["nodes.lpf.config.filter_type".to_string()],
            budget: 10,
            seed: 0,
            limits: ResourceLimits::default(),
        },
    )
    .unwrap_err();
    assert_eq!(err_config_pat.exit_code(), ExitStatusCode::SchemaValidation);
    assert_eq!(error_to_json(&err_config_pat)["exit_code"], 3);

    // (e) Degenerate bounds (min == max) rejected with Exit Code 3
    let mut degen_patch = start_patch.clone();
    degen_patch.macros.get_mut("amp").unwrap().min = 0.5;
    degen_patch.macros.get_mut("amp").unwrap().max = 0.5;
    degen_patch.macros.get_mut("amp").unwrap().default = 0.5;
    let err_degen = optimize_patch_with_registry(
        &degen_patch,
        None,
        &reg,
        &OptimizeRequest {
            reference_path: ref_48k_path.clone(),
            param_patterns: vec!["macros.amp".to_string()],
            budget: 10,
            seed: 0,
            limits: ResourceLimits::default(),
        },
    )
    .unwrap_err();
    assert_eq!(err_degen.exit_code(), ExitStatusCode::SchemaValidation);

    // (f) budget == 1 evaluates baseline only cleanly (0 generations, 1 evaluation).
    let (_, rep_one) = optimize_patch_with_registry(
        &start_patch,
        None,
        &reg,
        &OptimizeRequest {
            reference_path: ref_48k_path,
            param_patterns: vec!["macros.cutoff_hz,macros.amp".to_string()],
            budget: 1,
            seed: 7,
            limits: ResourceLimits::default(),
        },
    )
    .expect("budget=1 baseline optimize");
    assert_eq!(rep_one.evaluations, 1);
    assert_eq!(rep_one.generations, 0);
    assert_eq!(rep_one.best_loss.to_bits(), rep_one.initial_loss.to_bits());

    let _ = std::fs::remove_dir_all(&dir);
}
