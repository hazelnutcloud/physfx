//! Comprehensive verification suite for [`FirearmBlast`] (node #23) and the upgraded
//! 24-voice / subsonic-capable [`BallisticNWave`]:
//! - Descriptor, ports, `ParamMeta`, `param_id`/`set_param_by_id`, strict `deny_unknown_fields` serde
//! - Precursor air-column shock timing ahead of main uncorking blast
//! - Geometry-derived barrel length & caliber scaling
//! - Cooling hot-gas quarter-wave barrel resonance pitch ordering (`10.3"` > `14.5"` > `20.0"`)
//!   and downward cooling chirp
//! - Muzzle brake lateral concussion boost at `90°`/`105°` vs bare muzzle + port-shear HF bark
//! - Suppressor multi-stage baffle attenuation (~22–34 dB), rise broadening, Cold-Bore First-Round
//!   Pop (`shot #1 > shot #2`), O2 depletion & ~15 s silence recovery, silent `tag == 1` O2 purge
//!   reset, and directional rear ejection-port blowback pop (`port_pop_mix`)
//! - 24-voice pool capacity on both `FirearmBlast` and `BallisticNWave`
//! - Subsonic `BallisticNWave` (`0.30..=1.0`): zero N-wave shock, exact `x / (M * c(T))` passby
//!   arrival timing, approaching-to-receding Doppler pitch sweep, and `1/r` scaling
//! - Bit-identical determinism & `reset()` equivalence, Nyquist band-limiting, and extreme corners

use physfx_core::math::{TAU, cos, exp, sin, speed_of_sound_mps, sqrt};
use physfx_core::prelude::*;
use physfx_physics::blasts::{
    BALLISTIC_NWAVE_PARAMS, BallisticNWave, BallisticNWaveConfig, BallisticNWaveParams,
    FIREARM_BLAST_DESCRIPTOR, FIREARM_BLAST_MAX_VOICES, FIREARM_BLAST_PARAMS, FirearmBlast,
    FirearmBlastConfig, FirearmBlastParams, bore_fundamental_hz, compute_arrival_time_s,
    compute_subsonic_passby_time_s, ejection_port_directivity, firearm_directivity,
};

fn prep_ctx(sr: SampleRate, node_id: &str) -> PrepareContext {
    PrepareContext {
        sample_rate: sr,
        max_block_size: DEFAULT_BLOCK_SIZE,
        global_seed: 77_341,
        variation_index: 0,
        node_id: String::from(node_id),
    }
}

fn render_tagged<N: DspNode>(
    node: &mut N,
    sr: SampleRate,
    total_samples: usize,
    abs_events: &[(usize, f64, u32)],
) -> Vec<f32> {
    let mut out = vec![0.0f32; total_samples];
    let mut cursor = 0usize;
    let mut block_events = Vec::new();
    while cursor < total_samples {
        let frames = (total_samples - cursor).min(DEFAULT_BLOCK_SIZE);
        block_events.clear();
        for &(abs_idx, vel, tag) in abs_events {
            if abs_idx >= cursor && abs_idx < cursor + frames {
                block_events.push(BlockEvent {
                    sample_offset: abs_idx - cursor,
                    payload: EventPayload { velocity: vel, tag },
                });
            }
        }
        let mut out_slices = [AudioSliceMut::Mono(&mut out[cursor..cursor + frames])];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: frames,
            sample_cursor: cursor as u64,
            audio_in: &[],
            audio_out: &mut out_slices,
            control_in: &[],
            control_out: &mut [],
            events: &block_events,
        };
        node.process(&mut ctx).unwrap();
        cursor += frames;
    }
    out
}

fn peak_abs(samples: &[f32]) -> f64 {
    samples
        .iter()
        .copied()
        .map(|s| (s as f64).abs())
        .fold(0.0f64, f64::max)
}

fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let energy: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    sqrt(energy / (samples.len() as f64))
}

fn dft_magnitude_at(samples: &[f32], sr: f64, freq_hz: f64) -> f64 {
    let n = samples.len();
    if n == 0 {
        return 0.0;
    }
    let omega = TAU * freq_hz / sr;
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    let inv_n_minus_1 = if n > 1 { 1.0 / ((n - 1) as f64) } else { 0.0 };
    for (i, &s) in samples.iter().enumerate() {
        let w = 0.5 * (1.0 - cos(TAU * (i as f64) * inv_n_minus_1));
        let x = (s as f64) * w;
        let phase = omega * (i as f64);
        re += x * cos(phase);
        im -= x * sin(phase);
    }
    sqrt(re * re + im * im)
}

fn dominant_freq_hz(samples: &[f32], sr: f64, f_min: f64, f_max: f64, steps: usize) -> f64 {
    let mut best_f = f_min;
    let mut best_mag = -1.0f64;
    for i in 0..=steps {
        let f = f_min + (f_max - f_min) * (i as f64) / (steps as f64);
        let mag = dft_magnitude_at(samples, sr, f);
        if mag > best_mag {
            best_mag = mag;
            best_f = f;
        }
    }
    best_f
}

fn spectral_centroid_hz(samples: &[f32], sr: f64, f_min: f64, f_max: f64, steps: usize) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..=steps {
        let f = f_min + (f_max - f_min) * (i as f64) / (steps as f64);
        let mag = dft_magnitude_at(samples, sr, f);
        let p = mag * mag;
        num += f * p;
        den += p;
    }
    if den <= 1.0e-30 { 0.0 } else { num / den }
}

fn band_energy(samples: &[f32], sr: f64, f_min: f64, f_max: f64, steps: usize) -> f64 {
    let mut sum = 0.0f64;
    for i in 0..=steps {
        let f = f_min + (f_max - f_min) * (i as f64) / (steps as f64);
        let mag = dft_magnitude_at(samples, sr, f);
        sum += mag * mag;
    }
    sum / ((steps + 1) as f64)
}

// ============================================================================
// 1. Descriptor, Ports, ParamMeta & Strict Serde Contracts
// ============================================================================

#[test]
fn firearm_blast_descriptor_params_and_serde_contracts() {
    let descs = physfx_physics::descriptors();
    assert_eq!(descs.len(), 13);
    let d = descs[12];
    assert_eq!(d.type_name, "FirearmBlast");
    assert_eq!(d.type_name, FIREARM_BLAST_DESCRIPTOR.type_name);
    assert_eq!(d.category, NodeCategory::BlastsBallistics);
    assert_eq!(d.ports.len(), 2);
    assert_eq!(d.ports[0].name, "trigger");
    assert_eq!(d.ports[0].port_type, PortType::EventTrigger);
    assert_eq!(d.ports[0].direction, PortDirection::Input);
    assert_eq!(d.ports[0].domain, SignalDomain::Event);
    assert_eq!(d.ports[1].name, "out");
    assert_eq!(d.ports[1].port_type, PortType::AudioMono);
    assert_eq!(d.ports[1].direction, PortDirection::Output);
    assert_eq!(d.ports[1].domain, SignalDomain::PressurePa);

    assert_eq!(FIREARM_BLAST_MAX_VOICES, 24);
    assert_eq!(FIREARM_BLAST_PARAMS.len(), 11);

    let mut node =
        FirearmBlast::new(FirearmBlastConfig::default(), FirearmBlastParams::default()).unwrap();
    node.prepare(&prep_ctx(SampleRate::HZ_48000, "fb_meta"))
        .unwrap();
    assert_eq!(node.voice_capacity(), 24);
    assert!((node.o2_fraction() - 1.0).abs() < 1.0e-12);

    for (idx, meta) in FIREARM_BLAST_PARAMS.iter().enumerate() {
        assert_eq!(meta.id, idx);
        assert_eq!(node.param_id(meta.name), Some(idx));
        assert!(meta.min <= meta.default && meta.default <= meta.max);
        assert!(node.set_param_by_id(idx, meta.default).is_ok());
        assert!(node.set_param_by_id(idx, meta.min).is_ok());
        assert!(node.set_param_by_id(idx, meta.max).is_ok());
        assert!(node.set_param_by_id(idx, meta.min - 0.5).is_err());
        assert!(node.set_param_by_id(idx, meta.max + 0.5).is_err());
        assert!(node.set_param_by_id(idx, f64::NAN).is_err());
        assert!(node.set_param_by_id(idx, f64::INFINITY).is_err());
    }
    assert_eq!(node.param_id("unknown_param"), None);
    assert!(node.set_param_by_id(99, 0.0).is_err());

    // Config validation bounds
    assert!(
        FirearmBlastConfig {
            caliber_mm: 1.9,
            baffle_count: 7
        }
        .validate()
        .is_err()
    );
    assert!(
        FirearmBlastConfig {
            caliber_mm: 50.1,
            baffle_count: 7
        }
        .validate()
        .is_err()
    );
    assert!(
        FirearmBlastConfig {
            caliber_mm: 5.56,
            baffle_count: 0
        }
        .validate()
        .is_err()
    );
    assert!(
        FirearmBlastConfig {
            caliber_mm: 5.56,
            baffle_count: 13
        }
        .validate()
        .is_err()
    );

    // Strict deny_unknown_fields serde check
    use serde::Deserialize;
    use serde::de::value::{Error as DeError, MapDeserializer};

    let cfg = FirearmBlastConfig::deserialize(MapDeserializer::<_, DeError>::new(
        [("caliber_mm", 7.62f64)].into_iter(),
    ))
    .unwrap();
    assert_eq!(cfg.caliber_mm, 7.62);
    assert_eq!(cfg.baffle_count, 7);
    assert!(
        FirearmBlastConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("unknown_cfg", 1.0f64)].into_iter()
        ))
        .is_err()
    );
    assert!(
        FirearmBlastParams::deserialize(MapDeserializer::<_, DeError>::new(
            [("unknown_param", 1.0f64)].into_iter()
        ))
        .is_err()
    );
}

// ============================================================================
// 2. Precursor Shock & Geometry-Derived Uncorking Scaling
// ============================================================================

#[test]
fn firearm_blast_precursor_shock_and_geometry_scaling() {
    let sr = SampleRate::HZ_48000;
    let trigger = 64usize;

    let mut m4 = FirearmBlast::new(
        FirearmBlastConfig::default(),
        FirearmBlastParams {
            shot_variance: 0.0,
            gas_turbulence: 0.0,
            bore_resonance_mix: 0.0,
            ..FirearmBlastParams::default()
        },
    )
    .unwrap();
    m4.prepare(&prep_ctx(sr, "m4_prec")).unwrap();
    let out = render_tagged(&mut m4, sr, 2048, &[(trigger, 1.0, 0)]);

    // Strictly causal before trigger.
    assert!(out[..trigger].iter().all(|&s| s == 0.0));

    // Precursor shock occurs right after trigger (0..0.35 ms = ~16 samples), strictly smaller than main uncorking peak.
    let prec_peak = peak_abs(&out[trigger..trigger + 16]);
    let (main_rel_idx, &main_peak_f32) = out[trigger..]
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap();
    let main_peak = main_peak_f32 as f64;
    let main_peak_ms = (main_rel_idx as f64) * 1000.0 / sr.as_f64();

    assert!(
        prec_peak > 200.0 && prec_peak < 0.20 * main_peak,
        "expected weak precursor air-column shock (prec={prec_peak:.1} Pa, main={main_peak:.1} Pa)"
    );
    assert!(
        (0.35..=0.90).contains(&main_peak_ms),
        "expected main uncorking peak ~0.5-0.65 ms behind precursor, got {main_peak_ms:.3} ms"
    );

    // Barrel length uncorking pressure scaling: 10.3" (0.2616m) > 14.5" (0.3683m) > 20.0" (0.5080m)
    let measure_barrel_peak = |barrel_m: f64| -> f64 {
        let mut node = FirearmBlast::new(
            FirearmBlastConfig::default(),
            FirearmBlastParams {
                barrel_length_m: barrel_m,
                shot_variance: 0.0,
                gas_turbulence: 0.0,
                bore_resonance_mix: 0.0,
                ..FirearmBlastParams::default()
            },
        )
        .unwrap();
        node.prepare(&prep_ctx(sr, "barrel_scale")).unwrap();
        let pcm = render_tagged(&mut node, sr, 2048, &[(32, 1.0, 0)]);
        peak_abs(&pcm)
    };
    let p_103 = measure_barrel_peak(0.2616);
    let p_145 = measure_barrel_peak(0.3683);
    let p_200 = measure_barrel_peak(0.5080);
    assert!(
        p_103 > p_145 && p_145 > p_200,
        "shorter barrel must produce higher uncorking pressure: 10.3\"={p_103:.1}, 14.5\"={p_145:.1}, 20\"={p_200:.1}"
    );

    // Caliber scaling: 12.7 mm (.50 BMG) > 5.56 mm in peak pressure and lower spectral centroid
    let mut cal_556 = FirearmBlast::new(
        FirearmBlastConfig {
            caliber_mm: 5.56,
            baffle_count: 7,
        },
        FirearmBlastParams {
            shot_variance: 0.0,
            ..FirearmBlastParams::default()
        },
    )
    .unwrap();
    cal_556.prepare(&prep_ctx(sr, "cal556")).unwrap();
    let out_556 = render_tagged(&mut cal_556, sr, 8192, &[(32, 1.0, 0)]);

    let mut cal_50 = FirearmBlast::new(
        FirearmBlastConfig {
            caliber_mm: 12.7,
            baffle_count: 7,
        },
        FirearmBlastParams {
            shot_variance: 0.0,
            ..FirearmBlastParams::default()
        },
    )
    .unwrap();
    cal_50.prepare(&prep_ctx(sr, "cal50")).unwrap();
    let out_50 = render_tagged(&mut cal_50, sr, 8192, &[(32, 1.0, 0)]);

    assert!(
        peak_abs(&out_50) > peak_abs(&out_556) * 2.0,
        "larger caliber must produce significantly larger blast overpressure"
    );
    // Measure over the active small-arms blast window (0..21 ms) rather than late tail silence.
    let c_556 = spectral_centroid_hz(&out_556[32..1024], sr.as_f64(), 60.0, 4000.0, 200);
    let c_50 = spectral_centroid_hz(&out_50[32..1024], sr.as_f64(), 60.0, 4000.0, 200);
    assert!(
        c_50 < c_556,
        "larger caliber must have deeper body (lower spectral centroid): .50={c_50:.1} Hz vs 5.56={c_556:.1} Hz"
    );

    // Nyquist anti-aliasing check:
    // 1. Pure precursor + uncorking shock front (2.2-sample / ~46 us C^2 Hann-integral ramp)
    //    stays strongly band-limited (< -45 dB at 22 kHz vs 200 Hz).
    let mag_shock_low = dft_magnitude_at(&out, sr.as_f64(), 200.0);
    let mag_shock_nyq = dft_magnitude_at(&out, sr.as_f64(), 22_000.0);
    let shock_nyq_db = 20.0 * (mag_shock_nyq / mag_shock_low.max(1.0e-12)).log10();
    assert!(
        shock_nyq_db < -45.0,
        "expected strong shock-front Nyquist suppression (< -45 dB), got {shock_nyq_db:.1} dB"
    );

    // 2. Full shot with supersonic gas turbulence, 8-16 kHz upper-snap & damped bore resonance
    //    stays clean near Nyquist (< -30 dB at 22.5 kHz vs 600 Hz).
    let mag_body = dft_magnitude_at(&out_556[32..2048], sr.as_f64(), 600.0);
    let mag_nyq = dft_magnitude_at(&out_556[32..2048], sr.as_f64(), 22_500.0);
    let nyq_db = 20.0 * (mag_nyq / mag_body.max(1.0e-12)).log10();
    assert!(
        nyq_db < -30.0,
        "expected clean full-shot Nyquist rolloff (< -30 dB), got {nyq_db:.1} dB"
    );
}

// ============================================================================
// 3. Bore-Length Quarter-Wave Resonance Pitch Scaling & Cooling Chirp
// ============================================================================

#[test]
fn firearm_blast_bore_length_pitch_scaling_and_cooling_chirp() {
    let sr = SampleRate::HZ_48000;

    // Analytic quarter-wave fundamental scaling check
    let f1_103 = bore_fundamental_hz(0.2616, 5.56, 800.0);
    let f1_145 = bore_fundamental_hz(0.3683, 5.56, 800.0);
    let f1_200 = bore_fundamental_hz(0.5080, 5.56, 800.0);
    assert!(f1_103 > f1_145 && f1_145 > f1_200);
    assert!((f1_103 / f1_200 - (0.5080 / 0.2616)).abs() < 0.03);

    // Isolate the cooling bore resonance contribution by subtracting a bore_resonance_mix=0 reference!
    let isolate_bore = |barrel_m: f64| -> Vec<f32> {
        let mut with_bore = FirearmBlast::new(
            FirearmBlastConfig::default(),
            FirearmBlastParams {
                barrel_length_m: barrel_m,
                bore_resonance_mix: 1.0,
                gas_turbulence: 0.0,
                shot_variance: 0.0,
                ..FirearmBlastParams::default()
            },
        )
        .unwrap();
        with_bore.prepare(&prep_ctx(sr, "bore_iso")).unwrap();
        let a = render_tagged(&mut with_bore, sr, 4096, &[(64, 1.0, 0)]);

        let mut no_bore = FirearmBlast::new(
            FirearmBlastConfig::default(),
            FirearmBlastParams {
                barrel_length_m: barrel_m,
                bore_resonance_mix: 0.0,
                gas_turbulence: 0.0,
                shot_variance: 0.0,
                ..FirearmBlastParams::default()
            },
        )
        .unwrap();
        no_bore.prepare(&prep_ctx(sr, "bore_iso")).unwrap();
        let b = render_tagged(&mut no_bore, sr, 4096, &[(64, 1.0, 0)]);

        a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect()
    };

    let bore_103 = isolate_bore(0.2616); // 10.3" Mk18
    let bore_145 = isolate_bore(0.3683); // 14.5" M4A1
    let bore_200 = isolate_bore(0.5080); // 20.0" M16

    // Measure dominant quarter-wave fundamental in the primary damped ringing window (0.5..10 ms
    // post-trigger, matching the 5.5 ms cooling / 6.5 ms open-end decay time constants).
    let win_start = 64 + 24;
    let win_end = 64 + 480;
    let peak_103 = dominant_freq_hz(
        &bore_103[win_start..win_end],
        sr.as_f64(),
        180.0,
        950.0,
        300,
    );
    let peak_145 = dominant_freq_hz(
        &bore_145[win_start..win_end],
        sr.as_f64(),
        180.0,
        950.0,
        300,
    );
    let peak_200 = dominant_freq_hz(
        &bore_200[win_start..win_end],
        sr.as_f64(),
        180.0,
        950.0,
        300,
    );
    assert!(
        peak_103 > peak_145 + 50.0 && peak_145 > peak_200 + 45.0,
        "expected bore quarter-wave pitch ordering 10.3\" > 14.5\" > 20.0\": got {peak_103:.1} Hz, {peak_145:.1} Hz, {peak_200:.1} Hz"
    );

    // Verify smooth downward hot-gas cooling chirp on 14.5" barrel: early (0.5..5 ms) > late (16..34 ms).
    let early_f = dominant_freq_hz(&bore_145[64 + 24..64 + 240], sr.as_f64(), 180.0, 850.0, 250);
    let late_f = dominant_freq_hz(
        &bore_145[64 + 768..64 + 1632],
        sr.as_f64(),
        180.0,
        850.0,
        250,
    );
    assert!(
        early_f > late_f + 40.0,
        "expected cooling quarter-wave resonator to chirp downward: early={early_f:.1} Hz vs late={late_f:.1} Hz"
    );
}

// ============================================================================
// 4. Muzzle Brake Lateral Directivity Boost (90 deg / 105 deg) vs Bare Muzzle
// ============================================================================

#[test]
fn firearm_blast_muzzle_brake_lateral_boost_and_cardioid_directivity() {
    let sr = SampleRate::HZ_48000;

    // Analytic directivity check: bare is forward cardioid; brake boosts 90° and 105° strongly.
    let bare_0 = firearm_directivity(0, 0.0, 0.65);
    let bare_90 = firearm_directivity(0, 90.0, 0.65);
    let bare_170 = firearm_directivity(0, 170.0, 0.65);
    assert!(bare_0 > bare_90 && bare_90 > bare_170);

    let brake_90 = firearm_directivity(1, 90.0, 0.65);
    let brake_105 = firearm_directivity(1, 105.0, 0.65);
    let brake_0 = firearm_directivity(1, 0.0, 0.65);
    assert!(brake_90 > bare_90 * 1.45);
    assert!(brake_105 > bare_90 * 1.45);
    assert!(brake_0 < bare_0);

    // Waveform-level verification at 90 deg bystander azimuth
    let render_dev_at_az = |device: f64, az: f64| -> Vec<f32> {
        let mut node = FirearmBlast::new(
            FirearmBlastConfig::default(),
            FirearmBlastParams {
                muzzle_device: device,
                azimuth_deg: az,
                brake_port_redirect: 0.70,
                shot_variance: 0.0,
                ..FirearmBlastParams::default()
            },
        )
        .unwrap();
        node.prepare(&prep_ctx(sr, "dev_dir")).unwrap();
        render_tagged(&mut node, sr, 4096, &[(64, 1.0, 0)])
    };

    let bare_side = render_dev_at_az(0.0, 90.0);
    let brake_side = render_dev_at_az(1.0, 90.0);
    let bare_side_pk = peak_abs(&bare_side);
    let brake_side_pk = peak_abs(&brake_side);
    let boost_db = 20.0 * (brake_side_pk / bare_side_pk).log10();
    assert!(
        boost_db > 3.5,
        "expected Muzzle Brake lateral 90° boost > +3.5 dB over Bare/A2, got +{boost_db:.2} dB (brake={brake_side_pk:.1} Pa vs bare={bare_side_pk:.1} Pa)"
    );

    // High-frequency port-shearing bark energy (3.0..8.0 kHz) must also rise sharply with brake.
    let hf_bare = band_energy(&bare_side[64..2048], sr.as_f64(), 3000.0, 8000.0, 120);
    let hf_brake = band_energy(&brake_side[64..2048], sr.as_f64(), 3000.0, 8000.0, 120);
    assert!(
        hf_brake > hf_bare * 3.0,
        "expected strong high-frequency brake port-shear bark: brake={hf_brake:.1} vs bare={hf_bare:.1}"
    );
}

// ============================================================================
// 5. Suppressor Attenuation, Cold-Bore FRP (Shot 1 > Shot 2), Tag=1 O2 Reset & Port Pop
// ============================================================================

#[test]
fn firearm_blast_suppressor_attenuation_frp_o2_reset_and_port_pop() {
    let sr = SampleRate::HZ_48000;

    // Bare reference at 90 deg side
    let mut bare = FirearmBlast::new(
        FirearmBlastConfig::default(),
        FirearmBlastParams {
            muzzle_device: 0.0,
            azimuth_deg: 90.0,
            shot_variance: 0.0,
            ..FirearmBlastParams::default()
        },
    )
    .unwrap();
    bare.prepare(&prep_ctx(sr, "supp_ref")).unwrap();
    let bare_pcm = render_tagged(&mut bare, sr, 4800, &[(64, 1.0, 0)]);
    let bare_peak = peak_abs(&bare_pcm);

    // Suppressed sequence: shot 1 (cold-bore FRP), shot 2 (O2 depleted), tag=1 purge (SILENT), shot 3 (restored cold-bore FRP!)
    let mut supp = FirearmBlast::new(
        FirearmBlastConfig {
            caliber_mm: 5.56,
            baffle_count: 7,
        },
        FirearmBlastParams {
            muzzle_device: 2.0,
            azimuth_deg: 90.0,
            suppressor_damping: 0.78,
            frp_intensity: 0.75,
            port_pop_mix: 0.55,
            shot_variance: 0.0,
            ..FirearmBlastParams::default()
        },
    )
    .unwrap();
    supp.prepare(&prep_ctx(sr, "supp_seq")).unwrap();
    assert!((supp.o2_fraction() - 1.0).abs() < 1.0e-12);

    // Shot 1 (cold bore, O2 = 1.0)
    let shot1_pcm = render_tagged(&mut supp, sr, 14_400, &[(64, 1.0, 0)]);
    let o2_after_1 = supp.o2_fraction();
    assert!(
        o2_after_1 < 0.25,
        "suppressed shot 1 must deplete internal O2 toward 0.05, got {o2_after_1:.4}"
    );

    // Shot 2 (warm suppressor, depleted O2)
    let shot2_pcm = render_tagged(&mut supp, sr, 14_400, &[(64, 1.0, 0)]);
    let o2_after_2 = supp.o2_fraction();
    assert!(
        o2_after_2 < o2_after_1 && o2_after_2 >= 0.05,
        "shot 2 must further deplete O2 toward 0.05: after1={o2_after_1:.4}, after2={o2_after_2:.4}"
    );

    // Verify steady-state suppressor attenuation is in physical 22..34 dB window!
    let shot1_peak = peak_abs(&shot1_pcm);
    let shot2_peak = peak_abs(&shot2_pcm);
    let steady_atten_db = 20.0 * (bare_peak / shot2_peak).log10();
    let frp_boost_db = 20.0 * (shot1_peak / shot2_peak).log10();
    assert!(
        (22.0..=34.0).contains(&steady_atten_db),
        "expected steady-state suppressor attenuation in 22..34 dB, got {steady_atten_db:.2} dB (bare={bare_peak:.1}, supp2={shot2_peak:.1})"
    );
    assert!(
        (4.0..=10.0).contains(&frp_boost_db),
        "expected Cold-Bore FRP shot #1 > shot #2 by ~4-10 dB, got +{frp_boost_db:.2} dB (shot1={shot1_peak:.1}, shot2={shot2_peak:.1})"
    );

    // Render 2 seconds silence so tails fully die, then send tag=1 O2 purge event:
    // MUST reset o2_fraction to 1.0 AND emit exact 0.0 silence (zero blast voice spawned!).
    let _drain = render_tagged(&mut supp, sr, 96_000, &[]);
    let purge_pcm = render_tagged(&mut supp, sr, 1024, &[(64, 1.0, 1)]);
    assert!(
        purge_pcm.iter().all(|&s| s == 0.0),
        "tag == 1 O2 purge event must be completely silent (peak={})",
        peak_abs(&purge_pcm)
    );
    assert!(
        (supp.o2_fraction() - 1.0).abs() < 1.0e-12,
        "tag == 1 must reset o2_fraction to 1.0, got {}",
        supp.o2_fraction()
    );

    // Shot 3 immediately after tag=1 purge recovers full cold-bore FRP peak pressure!
    let shot3_pcm = render_tagged(&mut supp, sr, 14_400, &[(64, 1.0, 0)]);
    let shot3_peak = peak_abs(&shot3_pcm);
    let restored_frp_db = 20.0 * (shot3_peak / shot2_peak).log10();
    assert!(
        restored_frp_db >= 4.0,
        "shot after tag=1 O2 reset must restore Cold-Bore FRP (+{restored_frp_db:.2} dB vs shot2)"
    );

    // Exponential O2 recovery during 15 seconds of silence (tau = 15 s -> deficit decays by 1/e)
    let o2_before_idle = supp.o2_fraction();
    let _idle_15s = render_tagged(&mut supp, sr, 48_000 * 15, &[]);
    let o2_after_15s = supp.o2_fraction();
    let expected_o2 = 1.0 - (1.0 - o2_before_idle) * exp(-1.0);
    assert!(
        (o2_after_15s - expected_o2).abs() < 0.005,
        "expected O2 recovery after 15 s silence = {expected_o2:.4}, got {o2_after_15s:.4}"
    );

    // Ejection-port blowback pop: directional toward rear shooter ear (~170 deg), ~2 ms post-ignition
    assert!(ejection_port_directivity(170.0) > ejection_port_directivity(0.0) * 10.0);
    let render_port = |az: f64, port_mix: f64| -> Vec<f32> {
        let mut node = FirearmBlast::new(
            FirearmBlastConfig::default(),
            FirearmBlastParams {
                muzzle_device: 2.0,
                azimuth_deg: az,
                port_pop_mix: port_mix,
                frp_intensity: 0.0,
                shot_variance: 0.0,
                ..FirearmBlastParams::default()
            },
        )
        .unwrap();
        node.prepare(&prep_ctx(sr, "port_pop")).unwrap();
        render_tagged(&mut node, sr, 4096, &[(64, 1.0, 0)])
    };
    let ear_with_port = render_port(170.0, 1.0);
    let ear_no_port = render_port(170.0, 0.0);
    let port_diff_ear: Vec<f32> = ear_with_port
        .iter()
        .zip(ear_no_port.iter())
        .map(|(&a, &b)| a - b)
        .collect();
    let front_with_port = render_port(0.0, 1.0);
    let front_no_port = render_port(0.0, 0.0);
    let port_diff_front: Vec<f32> = front_with_port
        .iter()
        .zip(front_no_port.iter())
        .map(|(&a, &b)| a - b)
        .collect();

    assert!(
        peak_abs(&port_diff_ear) > peak_abs(&port_diff_front) * 10.0,
        "ejection-port blowback pop must radiate strongly toward rear shooter azimuth (ear={:.1} Pa vs front={:.1} Pa)",
        peak_abs(&port_diff_ear),
        peak_abs(&port_diff_front)
    );
    // Verify port pop starts around ~2.0-2.6 ms (96..135 samples) after trigger!
    let first_port_idx = port_diff_ear
        .iter()
        .position(|&s| s.abs() > 1.0)
        .expect("port pop must be non-zero at shooter ear");
    let port_delay_ms = ((first_port_idx - 64) as f64) * 1000.0 / sr.as_f64();
    assert!(
        (1.8..=3.2).contains(&port_delay_ms),
        "expected ejection-port pop ~2 ms post-ignition, got {port_delay_ms:.2} ms"
    );
}

// ============================================================================
// 6. Upgraded BallisticNWave: 24 Voices & Subsonic Passby Whiz (0.30..=1.0)
// ============================================================================

#[test]
fn ballistic_nwave_24_voices_and_subsonic_doppler_passby_whiz() {
    let sr = SampleRate::HZ_48000;

    // 1. Param bounds check: 0.30 accepted, 0.29 rejected
    assert!((BALLISTIC_NWAVE_PARAMS[0].min - 0.30).abs() < 1.0e-12);
    assert!(
        BallisticNWave::new(
            BallisticNWaveConfig::default(),
            BallisticNWaveParams {
                mach_number: 0.29,
                ..BallisticNWaveParams::default()
            }
        )
        .is_err()
    );
    let mut sub = BallisticNWave::new(
        BallisticNWaveConfig {
            caliber_mm: 5.56,
            projectile_length_mm: 23.0,
        },
        BallisticNWaveParams {
            mach_number: 0.89,
            miss_distance_m: 4.0,
            downrange_distance_m: 30.0,
            ambient_temp_c: 20.0,
            wake_mix: 0.40,
        },
    )
    .unwrap();
    sub.prepare(&prep_ctx(sr, "nw_sub")).unwrap();
    assert_eq!(sub.voice_capacity(), 24);

    // 2. Exact arrival timing contract:
    //    - compute_arrival_time_s (Mach cone) still returns None for mach <= 1.0
    //    - compute_subsonic_passby_time_s returns x / (M * c(T))
    assert_eq!(compute_arrival_time_s(0.89, 4.0, 30.0, 20.0), None);
    assert_eq!(compute_arrival_time_s(1.00, 4.0, 30.0, 20.0), None);
    assert_eq!(compute_subsonic_passby_time_s(1.5, 30.0, 20.0), None);
    let expected_t = 30.0 / (0.89 * speed_of_sound_mps(20.0));
    let actual_t = sub.subsonic_passby_time_s().unwrap();
    assert!((actual_t - expected_t).abs() < 1.0e-12);

    // 3. Render subsonic passby and compare against supersonic Whitham N-wave
    let launch = 96usize;
    let total = 14_400usize; // 300 ms
    let sub_pcm = render_tagged(&mut sub, sr, total, &[(launch, 1.0, 0)]);
    assert!(sub_pcm[..launch].iter().all(|&s| s == 0.0));

    let mut sup = BallisticNWave::new(
        BallisticNWaveConfig {
            caliber_mm: 5.56,
            projectile_length_mm: 23.0,
        },
        BallisticNWaveParams {
            mach_number: 2.74,
            miss_distance_m: 4.0,
            downrange_distance_m: 30.0,
            ambient_temp_c: 20.0,
            wake_mix: 0.40,
        },
    )
    .unwrap();
    sup.prepare(&prep_ctx(sr, "nw_sup")).unwrap();
    let sup_pcm = render_tagged(&mut sup, sr, total, &[(launch, 1.0, 0)]);

    let sub_peak = peak_abs(&sub_pcm);
    let sup_peak = peak_abs(&sup_pcm);
    assert!(
        sub_peak > 0.5 && sub_peak < sup_peak * 0.03,
        "subsonic passby must emit zero N-wave shock (>30 dB below supersonic): sub={sub_peak:.2} Pa vs sup={sup_peak:.1} Pa"
    );

    // 4. Energy peak centers cleanly around exact t_passby = x / (M * c(T))
    let center_sample = launch + (expected_t * sr.as_f64()).round() as usize;
    let rms_at_cpa = rms(&sub_pcm[center_sample - 256..center_sample + 256]);
    let rms_far_before = rms(&sub_pcm[launch..launch + 512]);
    let rms_far_after = rms(&sub_pcm[total - 512..total]);
    assert!(
        rms_at_cpa > rms_far_before * 10.0 && rms_at_cpa > rms_far_after * 10.0,
        "subsonic passby energy must peak at x/(M*c): cpa={rms_at_cpa:.3}, before={rms_far_before:.5}, after={rms_far_after:.5}"
    );

    // 5. Approaching-to-receding Doppler pitch shift: centroid before CPA > centroid after CPA!
    let approach_centroid = spectral_centroid_hz(
        &sub_pcm[center_sample - 1400..center_sample - 200],
        sr.as_f64(),
        100.0,
        12_000.0,
        240,
    );
    let recede_centroid = spectral_centroid_hz(
        &sub_pcm[center_sample + 200..center_sample + 1400],
        sr.as_f64(),
        100.0,
        12_000.0,
        240,
    );
    assert!(
        approach_centroid > recede_centroid * 1.6,
        "expected strong Doppler pitch drop across subsonic passby: approach={approach_centroid:.1} Hz vs recede={recede_centroid:.1} Hz"
    );

    // 6. Inverse miss-distance scaling (miss = 2 m > miss = 8 m)
    let mut sub_close = BallisticNWave::new(
        BallisticNWaveConfig::default(),
        BallisticNWaveParams {
            mach_number: 0.85,
            miss_distance_m: 2.0,
            downrange_distance_m: 30.0,
            ambient_temp_c: 20.0,
            wake_mix: 0.40,
        },
    )
    .unwrap();
    sub_close.prepare(&prep_ctx(sr, "nw_sub_r")).unwrap();
    let pcm_close = render_tagged(&mut sub_close, sr, total, &[(launch, 1.0, 0)]);

    let mut sub_far = BallisticNWave::new(
        BallisticNWaveConfig::default(),
        BallisticNWaveParams {
            mach_number: 0.85,
            miss_distance_m: 8.0,
            downrange_distance_m: 30.0,
            ambient_temp_c: 20.0,
            wake_mix: 0.40,
        },
    )
    .unwrap();
    sub_far.prepare(&prep_ctx(sr, "nw_sub_r")).unwrap();
    let pcm_far = render_tagged(&mut sub_far, sr, total, &[(launch, 1.0, 0)]);
    assert!(
        peak_abs(&pcm_close) > peak_abs(&pcm_far) * 2.5,
        "subsonic passby amplitude must scale inversely with miss distance"
    );

    // 7. 24 simultaneous overlapping bursts on both nodes stay finite & active
    let rapid_events: Vec<(usize, f64, u32)> = (0..26).map(|i| (i * 20, 1.0, 0)).collect();
    let mut fb_burst =
        FirearmBlast::new(FirearmBlastConfig::default(), FirearmBlastParams::default()).unwrap();
    fb_burst.prepare(&prep_ctx(sr, "burst_24")).unwrap();
    let fb_burst_out = render_tagged(&mut fb_burst, sr, 4096, &rapid_events);
    assert!(validate_block_finite(&fb_burst_out).is_ok());
    assert!(peak_abs(&fb_burst_out) > 1000.0);

    let nw_burst_out = render_tagged(&mut sub, sr, 14_400, &rapid_events);
    assert!(validate_block_finite(&nw_burst_out).is_ok());
    assert!(peak_abs(&nw_burst_out) > 1.0);
}

// ============================================================================
// 7. Determinism, Reset Equivalence & Extreme-Corner Stability Sweep
// ============================================================================

#[test]
fn firearm_blast_determinism_reset_and_extreme_corners() {
    let sample_rates = [
        SampleRate::HZ_44100,
        SampleRate::HZ_48000,
        SampleRate::HZ_96000,
    ];

    // Bit-identical determinism across fresh runs and reset(), plus shot_variance distinction.
    let events = [(32, 1.0, 0), (400, 1.0, 0), (700, 0.0, 1), (800, 1.0, 0)];
    let mut a = FirearmBlast::new(
        FirearmBlastConfig::default(),
        FirearmBlastParams {
            muzzle_device: 2.0,
            azimuth_deg: 170.0,
            shot_variance: 0.12,
            ..FirearmBlastParams::default()
        },
    )
    .unwrap();
    a.prepare(&prep_ctx(SampleRate::HZ_48000, "det_fb"))
        .unwrap();
    let run1 = render_tagged(&mut a, SampleRate::HZ_48000, 4096, &events);
    a.reset();
    assert!((a.o2_fraction() - 1.0).abs() < 1.0e-12);
    let run2 = render_tagged(&mut a, SampleRate::HZ_48000, 4096, &events);
    assert_eq!(run1, run2, "FirearmBlast must be bit-identical after reset()");

    // Two consecutive bare shots with shot_variance > 0 differ deterministically via NodeRng.
    let mut v_node = FirearmBlast::new(
        FirearmBlastConfig::default(),
        FirearmBlastParams {
            shot_variance: 0.18,
            gas_turbulence: 0.0,
            bore_resonance_mix: 0.0,
            ..FirearmBlastParams::default()
        },
    )
    .unwrap();
    v_node
        .prepare(&prep_ctx(SampleRate::HZ_48000, "var_fb"))
        .unwrap();
    let s1 = render_tagged(&mut v_node, SampleRate::HZ_48000, 4096, &[(32, 1.0, 0)]);
    let s2 = render_tagged(&mut v_node, SampleRate::HZ_48000, 4096, &[(32, 1.0, 0)]);
    assert_ne!(s1, s2, "shot_variance > 0 must produce distinct consecutive shots");

    // Extreme-corner stability across 44.1k / 48k / 96k and all 3 muzzle devices + subsonic BallisticNWave corners.
    for &sr in &sample_rates {
        let fb_corners = [
            (
                FirearmBlastConfig {
                    caliber_mm: 2.0,
                    baffle_count: 1,
                },
                FirearmBlastParams {
                    barrel_length_m: 0.08,
                    muzzle_pressure_mpa: 10.0,
                    muzzle_device: 0.0,
                    azimuth_deg: -180.0,
                    brake_port_redirect: 0.0,
                    suppressor_damping: 0.0,
                    frp_intensity: 0.0,
                    port_pop_mix: 0.0,
                    bore_resonance_mix: 0.0,
                    gas_turbulence: 0.0,
                    shot_variance: 0.0,
                },
            ),
            (
                FirearmBlastConfig {
                    caliber_mm: 50.0,
                    baffle_count: 12,
                },
                FirearmBlastParams {
                    barrel_length_m: 1.5,
                    muzzle_pressure_mpa: 180.0,
                    muzzle_device: 1.0,
                    azimuth_deg: 105.0,
                    brake_port_redirect: 1.0,
                    suppressor_damping: 1.0,
                    frp_intensity: 1.0,
                    port_pop_mix: 1.0,
                    bore_resonance_mix: 1.0,
                    gas_turbulence: 2.0,
                    shot_variance: 0.25,
                },
            ),
            (
                FirearmBlastConfig {
                    caliber_mm: 50.0,
                    baffle_count: 12,
                },
                FirearmBlastParams {
                    barrel_length_m: 0.08,
                    muzzle_pressure_mpa: 180.0,
                    muzzle_device: 2.0,
                    azimuth_deg: 180.0,
                    brake_port_redirect: 1.0,
                    suppressor_damping: 1.0,
                    frp_intensity: 1.0,
                    port_pop_mix: 1.0,
                    bore_resonance_mix: 1.0,
                    gas_turbulence: 2.0,
                    shot_variance: 0.25,
                },
            ),
        ];

        for (cfg, params) in fb_corners {
            let mut node = FirearmBlast::new(cfg, params).unwrap();
            node.prepare(&prep_ctx(sr, "fb_corner")).unwrap();
            let out = render_tagged(&mut node, sr, 2048, &[(16, 1.0, 0), (128, 0.0, 1), (256, 1.0, 0)]);
            assert!(validate_block_finite(&out).is_ok());
        }

        // Subsonic BallisticNWave min/max corners
        for mach in [0.30, 0.65, 1.0] {
            let mut nw = BallisticNWave::new(
                BallisticNWaveConfig {
                    caliber_mm: 1.0,
                    projectile_length_mm: 2.0,
                },
                BallisticNWaveParams {
                    mach_number: mach,
                    miss_distance_m: 0.1,
                    downrange_distance_m: 0.1,
                    ambient_temp_c: -60.0,
                    wake_mix: 1.5,
                },
            )
            .unwrap();
            nw.prepare(&prep_ctx(sr, "nw_sub_corner")).unwrap();
            let out = render_tagged(&mut nw, sr, 1024, &[(16, 1.0, 0)]);
            assert!(validate_block_finite(&out).is_ok());
        }
    }
}

// ============================================================================
// 8. Small-Arms Acoustic Calibration: Rear-Ear SPL, Tight Jet Collapse & 8-16 kHz Snap
// ============================================================================

#[test]
fn firearm_blast_calibrated_spl_tight_plume_and_upper_snap() {
    let sr = SampleRate::HZ_48000;
    let sr_f = sr.as_f64();
    let pa_to_spl = |pa: f64| 20.0 * (pa.max(1.0e-12) / 20.0e-6).log10();

    let render_m4 = |device: f64, az: f64, gas: f64, bore: f64, shots: usize| -> Vec<f32> {
        let mut node = FirearmBlast::new(
            FirearmBlastConfig::default(),
            FirearmBlastParams {
                barrel_length_m: 0.3683,
                muzzle_pressure_mpa: 68.0,
                muzzle_device: device,
                azimuth_deg: az,
                brake_port_redirect: 0.72,
                suppressor_damping: 0.78,
                frp_intensity: 0.75,
                port_pop_mix: 0.60,
                bore_resonance_mix: bore,
                gas_turbulence: gas,
                shot_variance: 0.0,
            },
        )
        .unwrap();
        node.prepare(&prep_ctx(sr, "m4_cal")).unwrap();
        let mut pcm = Vec::new();
        for _ in 0..shots {
            pcm = render_tagged(&mut node, sr, 14_400, &[(64, 1.0, 0)]);
        }
        pcm
    };

    // 1. Calibrated physical SPL:
    //    - On-axis downrange (0 deg @ 1 m): 168..=172 dB SPL
    //    - Rear cardioid directivity (170 deg vs 0 deg): -12..=-10 dB
    //    - Shooter POV (170 deg @ 0.75 m, r1 = hypot(0.75, 0.1)): 163..=166 dB SPL (~2,800..4,000 Pa)
    let bare_0 = render_m4(0.0, 0.0, 0.92, 0.68, 1);
    let bare_90 = render_m4(0.0, 90.0, 0.92, 0.68, 1);
    let bare_170 = render_m4(0.0, 170.0, 0.92, 0.68, 1);
    let brake_90 = render_m4(1.0, 90.0, 0.92, 0.68, 1);
    let supp1_90 = render_m4(2.0, 90.0, 0.92, 0.68, 1);
    let supp2_90 = render_m4(2.0, 90.0, 0.92, 0.68, 2);
    let supp2_170 = render_m4(2.0, 170.0, 0.92, 0.68, 2);

    let spl_0_1m = pa_to_spl(peak_abs(&bare_0));
    assert!(
        (168.0..=172.0).contains(&spl_0_1m),
        "expected bare 0 deg @ 1 m in 168..=172 dB SPL, got {spl_0_1m:.2} dB SPL ({:.1} Pa)",
        peak_abs(&bare_0)
    );

    let dir_170_db = 20.0 * (firearm_directivity(0, 170.0, 0.72) / firearm_directivity(0, 0.0, 0.72)).log10();
    assert!(
        (-12.0..=-10.0).contains(&dir_170_db),
        "expected Beck/Rasmussen rear directivity at 170 deg in -12..=-10 dB, got {dir_170_db:.2} dB"
    );

    let ear_pa_075m = peak_abs(&bare_170) / (0.75_f64).hypot(0.1);
    let ear_spl_075m = pa_to_spl(ear_pa_075m);
    assert!(
        (163.0..=166.0).contains(&ear_spl_075m) && (2800.0..=4000.0).contains(&ear_pa_075m),
        "expected Shooter POV (170 deg @ 0.75 m) in 163..=166 dB SPL (2800..=4000 Pa), got {ear_spl_075m:.2} dB SPL ({ear_pa_075m:.1} Pa)"
    );

    let brake_boost_db = 20.0 * (peak_abs(&brake_90) / peak_abs(&bare_90)).log10();
    assert!(
        (4.5..=6.5).contains(&brake_boost_db),
        "expected Muzzle Brake 90 deg lateral boost in +4.5..=+6.5 dB, got +{brake_boost_db:.2} dB"
    );

    let supp_atten_db = 20.0 * (peak_abs(&bare_90) / peak_abs(&supp2_90)).log10();
    let frp_drop_db = 20.0 * (peak_abs(&supp1_90) / peak_abs(&supp2_90)).log10();
    assert!(
        (22.0..=32.0).contains(&supp_atten_db),
        "expected Suppressor 90 deg steady-state attenuation in 22..=32 dB, got {supp_atten_db:.2} dB"
    );
    assert!(
        (5.0..=8.0).contains(&frp_drop_db),
        "expected Cold-Bore FRP shot #1 -> #2 drop in 5..=8 dB, got +{frp_drop_db:.2} dB"
    );

    // 2. Tight bare propellant jet collapse vs stretched pressurized suppressor bleed:
    let bare_rms_0_5 = rms(&bare_170[64..64 + 240]);
    let bare_rms_15_30 = rms(&bare_170[64 + 720..64 + 1440]);
    let bare_rms_30_60 = rms(&bare_170[64 + 1440..64 + 2880]);
    let bare_drop_15_30_db = 20.0 * (bare_rms_15_30 / bare_rms_0_5).log10();
    let bare_drop_30_60_db = 20.0 * (bare_rms_30_60 / bare_rms_0_5).log10();
    assert!(
        bare_drop_15_30_db < -22.0 && bare_drop_30_60_db < -36.0,
        "expected tight dry bare 5.56mm plume collapse (15-30ms={bare_drop_15_30_db:.1} dB, 30-60ms={bare_drop_30_60_db:.1} dB)"
    );

    let supp_rms_0_5 = rms(&supp2_170[64..64 + 240]);
    let supp_rms_30_60 = rms(&supp2_170[64 + 1440..64 + 2880]);
    let supp_drop_30_60_db = 20.0 * (supp_rms_30_60 / supp_rms_0_5).log10();
    assert!(
        supp_drop_30_60_db > bare_drop_30_60_db + 20.0,
        "expected suppressor pressurized bleed tail to outlast tight bare plume (supp={supp_drop_30_60_db:.1} dB vs bare={bare_drop_30_60_db:.1} dB)"
    );

    // 3. Crisp 8-16 kHz upper-snap presence on bare/brake shots without Nyquist aliasing,
    //    and heavy attenuation through suppressor baffles.
    let rect_band_energy = |samples: &[f32], f0: f64, f1: f64| -> f64 {
        let steps = 64usize;
        let mut sum = 0.0f64;
        for i in 0..=steps {
            let f = f0 + (f1 - f0) * (i as f64) / (steps as f64);
            let omega = TAU * f / sr_f;
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (n, &s) in samples.iter().enumerate() {
                let p = omega * (n as f64);
                re += (s as f64) * cos(p);
                im -= (s as f64) * sin(p);
            }
            sum += re * re + im * im;
        }
        sum / ((steps + 1) as f64)
    };

    let bare_shock_only = render_m4(0.0, 0.0, 0.0, 0.0, 1);
    let snap_bare = rect_band_energy(&bare_0[64..64 + 1024], 8000.0, 16000.0);
    let snap_shock = rect_band_energy(&bare_shock_only[64..64 + 1024], 8000.0, 16000.0);
    let snap_supp = rect_band_energy(&supp2_90[64..64 + 1024], 8000.0, 16000.0);
    let nyq_bare = rect_band_energy(&bare_0[64..64 + 1024], 21_500.0, 23_500.0);
    let mid_bare = rect_band_energy(&bare_0[64..64 + 1024], 250.0, 2000.0);

    let snap_boost_db = 10.0 * (snap_bare / snap_shock.max(1.0e-12)).log10();
    let snap_supp_atten_db = 10.0 * (snap_bare / snap_supp.max(1.0e-12)).log10();
    let nyq_rolloff_db = 10.0 * (nyq_bare / mid_bare.max(1.0e-12)).log10();

    assert!(
        snap_boost_db > 6.0,
        "expected crisp 8-16 kHz upper-snap presence over shock alone (> +6 dB), got +{snap_boost_db:.1} dB"
    );
    assert!(
        snap_supp_atten_db > 25.0,
        "expected suppressor baffles to heavily attenuate 8-16 kHz snap (> 25 dB), got {snap_supp_atten_db:.1} dB"
    );
    assert!(
        nyq_rolloff_db < -30.0,
        "expected 21.5-23.5 kHz band to remain cleanly anti-aliased (< -30 dB rel mid), got {nyq_rolloff_db:.1} dB"
    );
}
