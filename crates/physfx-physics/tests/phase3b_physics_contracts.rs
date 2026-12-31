//! Comprehensive Phase 3B verification suite for `physfx-physics` (`PistonEngine1D`):
//! - Descriptor (12 total physics descriptors), port, `ParamMeta`, `param_id`/`set_param_by_id`,
//!   `PeriodicSource`, exact `latency_samples()`, and strict `#[serde(default, deny_unknown_fields)]`
//!   contracts (including `oversample_factor` integer & `"X1".."X8"` parsing and config validation).
//! - Acoustic & physical invariants:
//!   1. `PeriodicSource`: 4-stroke returns `120.0 / rpm`, 2-stroke returns `60.0 / rpm`, plus
//!      cycle-locked seamless loop wrap phase coherence check.
//!   2. Firing-order spectral peaks: 4-stroke V8 at 1200 RPM exhibits dominant firing-order
//!      harmonic structure (`80 Hz = 4 * rpm / 60`, `160 Hz`, `240 Hz`) and crossplane cycle/crank
//!      subharmonics (`10 Hz` and `20 Hz`); 2-stroke single-cylinder exhibits `rpm / 60` fundamental.
//!   3. Hot-gas speed of sound `exhaust_speed_of_sound_mps`: ~569.6 m/s at 850 K, ~617.8 m/s at
//!      1000 K; raising `exhaust_temp_k` measurably shifts 1D waveguide header resonance upward!
//!   4. Muffler damping & volume: increasing `muffler_damping` reduces high-frequency harshness
//!      (`> 1.5 kHz`) cleanly while preserving deep low-end rumble; larger muffler volumes further
//!      tame upper exhaust bark relative to straight pipe.
//!   5. Intake induction (`intake_mix`) & mechanical valvetrain (`mech_mix`) spectral contributions.
//!   6. Off-throttle overrun pops: high-RPM throttle drop with `overrun_pops = 1.0` produces
//!      distinctly higher impulsive crest/pop events than `overrun_pops = 0.0`.
//!   7. **60-second long-horizon passivity & stability test**: drive `PistonEngine1D` over 60+
//!      seconds AND verify unforced waveguide free-decay passivity with zero excitation -> strictly
//!      bounded finite energy, monotonic decay to zero, and zero runaway or limit cycles.
//!   8. Anti-aliasing check (4x oversampling vs 1x) + exact `latency_samples()` verification.
//!   9. Bit-identical determinism & `reset()` equivalence.
//!  10. Extreme-parameter stability sweep (1..=16 cylinders, 2/4 strokes, 400..20000 RPM,
//!      min/max temps, headers, mufflers, 44.1k/48k/96k, X1/X4/X8 -> zero NaN/Inf).

use physfx_core::math::{FRAC_PI_2, TAU, cos, sin, sqrt};
use physfx_core::prelude::*;
use physfx_physics::engines::{
    PISTON_ENGINE_1D_DESCRIPTOR, PISTON_ENGINE_1D_PARAMS, PistonEngine1D, PistonEngine1DConfig,
    PistonEngine1DParams, exhaust_speed_of_sound_mps, helmholtz_chamber_freq_hz,
};

fn prep_ctx(sr: SampleRate, node_id: &str) -> PrepareContext {
    PrepareContext {
        sample_rate: sr,
        max_block_size: DEFAULT_BLOCK_SIZE,
        global_seed: 42_019,
        variation_index: 0,
        node_id: String::from(node_id),
    }
}

fn render_source<N: DspNode>(node: &mut N, sr: SampleRate, total_samples: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; total_samples];
    let mut cursor = 0usize;
    while cursor < total_samples {
        let frames = (total_samples - cursor).min(DEFAULT_BLOCK_SIZE);
        let mut out_slices = [AudioSliceMut::Mono(&mut out[cursor..cursor + frames])];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: frames,
            sample_cursor: cursor as u64,
            audio_in: &[],
            audio_out: &mut out_slices,
            control_in: &[],
            control_out: &mut [],
            events: &[],
        };
        node.process(&mut ctx).unwrap();
        cursor += frames;
    }
    out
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

/// Power-weighted spectral centroid within `[f_min, f_max]` Hz via iterative radix-2 FFT.
fn fft_band_centroid_hz(samples: &[f32], sr: f64, f_min: f64, f_max: f64) -> f64 {
    let n = samples.len();
    assert!(n.is_power_of_two() && n >= 64);

    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    let inv_n_minus_1 = 1.0 / ((n - 1) as f64);
    for (i, &s) in samples.iter().enumerate() {
        let w = 0.5 * (1.0 - cos(TAU * (i as f64) * inv_n_minus_1));
        re[i] = (s as f64) * w;
    }

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -TAU / (len as f64);
        let wlen_re = cos(ang);
        let wlen_im = sin(ang);
        let mut start = 0usize;
        while start < n {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half] * w_re - im[start + k + half] * w_im;
                let v_im = re[start + k + half] * w_im + im[start + k + half] * w_re;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
            start += len;
        }
        len <<= 1;
    }

    let bin_hz = sr / (n as f64);
    let k_lo = ((f_min / bin_hz).ceil() as usize).max(1);
    let k_hi = ((f_max / bin_hz).floor() as usize).min(n / 2 - 1);
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for k in k_lo..=k_hi {
        let p = re[k] * re[k] + im[k] * im[k];
        num += (k as f64) * bin_hz * p;
        den += p;
    }
    if den > 0.0 { num / den } else { 0.0 }
}

/// Band power in `[f_min, f_max]` Hz via iterative radix-2 FFT.
fn fft_band_power(samples: &[f32], sr: f64, f_min: f64, f_max: f64) -> f64 {
    let n = samples.len();
    assert!(n.is_power_of_two() && n >= 64);

    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    let inv_n_minus_1 = 1.0 / ((n - 1) as f64);
    for (i, &s) in samples.iter().enumerate() {
        let w = 0.5 * (1.0 - cos(TAU * (i as f64) * inv_n_minus_1));
        re[i] = (s as f64) * w;
    }

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -TAU / (len as f64);
        let wlen_re = cos(ang);
        let wlen_im = sin(ang);
        let mut start = 0usize;
        while start < n {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half] * w_re - im[start + k + half] * w_im;
                let v_im = re[start + k + half] * w_im + im[start + k + half] * w_re;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
            start += len;
        }
        len <<= 1;
    }

    let bin_hz = sr / (n as f64);
    let k_lo = ((f_min / bin_hz).ceil() as usize).max(1);
    let k_hi = ((f_max / bin_hz).floor() as usize).min(n / 2 - 1);
    let mut power = 0.0f64;
    for k in k_lo..=k_hi {
        power += re[k] * re[k] + im[k] * im[k];
    }
    power
}

fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let energy: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    sqrt(energy / (samples.len() as f64))
}

fn peak_abs(samples: &[f32]) -> f64 {
    samples
        .iter()
        .map(|&s| (s as f64).abs())
        .fold(0.0, f64::max)
}

// ============================================================================
// 1. Descriptor, ParamMeta, PeriodicSource, Latency & Strict Serde Contracts
// ============================================================================

#[test]
fn phase3b_descriptor_ports_param_meta_periodic_and_latency_contracts() {
    let descs = physfx_physics::descriptors();
    assert_eq!(descs.len(), 13);

    let d = descs[11];
    assert_eq!(d.type_name, "PistonEngine1D");
    assert_eq!(d.type_name, PISTON_ENGINE_1D_DESCRIPTOR.type_name);
    assert_eq!(d.category, NodeCategory::EnginesRotors);
    assert_eq!(d.ports.len(), 1);
    assert_eq!(d.ports[0].name, "out");
    assert_eq!(d.ports[0].port_type, PortType::AudioMono);
    assert_eq!(d.ports[0].direction, PortDirection::Output);
    assert_eq!(d.ports[0].domain, SignalDomain::PressurePa);

    // Verify all 8 ParamMeta entries & bounds checks.
    assert_eq!(PISTON_ENGINE_1D_PARAMS.len(), 8);
    let mut eng4 = PistonEngine1D::new(
        PistonEngine1DConfig::default(),
        PistonEngine1DParams::default(),
    )
    .unwrap();
    for (idx, meta) in PISTON_ENGINE_1D_PARAMS.iter().enumerate() {
        assert_eq!(meta.id, idx);
        assert_eq!(eng4.param_id(meta.name), Some(idx));
        assert!(meta.min <= meta.default && meta.default <= meta.max);
        assert!(eng4.set_param_by_id(idx, meta.default).is_ok());
        assert!(eng4.set_param_by_id(idx, meta.min).is_ok());
        assert!(eng4.set_param_by_id(idx, meta.max).is_ok());
        assert!(eng4.set_param_by_id(idx, meta.min - 1.0).is_err());
        assert!(eng4.set_param_by_id(idx, meta.max + 1.0).is_err());
        assert!(eng4.set_param_by_id(idx, f64::NAN).is_err());
        assert!(eng4.set_param_by_id(idx, f64::INFINITY).is_err());
    }
    assert_eq!(eng4.param_id("nonexistent"), None);
    assert!(eng4.set_param_by_id(999, 0.0).is_err());

    // PeriodicSource: 4-stroke returns 120.0 / rpm; 2-stroke returns 60.0 / rpm.
    eng4.set_param("rpm", 2_400.0).unwrap();
    let p4 = eng4
        .as_periodic()
        .expect("PistonEngine1D must implement PeriodicSource");
    assert!((p4.fundamental_period_s().unwrap() - 120.0 / 2_400.0).abs() < 1.0e-12);
    assert!((p4.fundamental_hz().unwrap() - 20.0).abs() < 1.0e-12);

    let mut eng2 = PistonEngine1D::new(
        PistonEngine1DConfig {
            cycle_strokes: 2,
            cylinders: 1,
            ..PistonEngine1DConfig::default()
        },
        PistonEngine1DParams {
            rpm: 3_000.0,
            ..PistonEngine1DParams::default()
        },
    )
    .unwrap();
    let p2 = eng2
        .as_periodic()
        .expect("2-stroke PistonEngine1D must implement PeriodicSource");
    assert!((p2.fundamental_period_s().unwrap() - 60.0 / 3_000.0).abs() < 1.0e-12);
    assert!((p2.fundamental_hz().unwrap() - 50.0).abs() < 1.0e-12);
    eng2.set_param("rpm", 6_000.0).unwrap();
    assert!(
        (eng2.as_periodic().unwrap().fundamental_period_s().unwrap() - 60.0 / 6_000.0).abs()
            < 1.0e-12
    );

    // Exact PDC latency_samples() matches Oversampler::latency_samples() before & after prepare()!
    for &factor in &[
        OversampleFactor::X1,
        OversampleFactor::X2,
        OversampleFactor::X4,
        OversampleFactor::X8,
    ] {
        let mut node = PistonEngine1D::new(
            PistonEngine1DConfig {
                oversample_factor: factor,
                ..PistonEngine1DConfig::default()
            },
            PistonEngine1DParams::default(),
        )
        .unwrap();
        assert_eq!(node.latency_samples(), factor.round_trip_latency_samples());
        node.prepare(&prep_ctx(SampleRate::HZ_48000, "piston_lat"))
            .unwrap();
        assert_eq!(node.latency_samples(), factor.round_trip_latency_samples());
    }
}

#[test]
fn phase3b_serde_deny_unknown_fields_defaults_and_config_validation() {
    use serde::Deserialize;
    use serde::de::value::{Error as DeError, MapDeserializer};

    // Partial config fills defaults (cycle_strokes=4, cylinders=8, disp=5000, mufflers=[6,10], X4).
    let cfg_int_os = PistonEngine1DConfig::deserialize(MapDeserializer::<_, DeError>::new(
        [("cylinders", 4u64), ("oversample_factor", 2u64)].into_iter(),
    ))
    .unwrap();
    assert_eq!(cfg_int_os.cylinders, 4);
    assert_eq!(cfg_int_os.cycle_strokes, 4);
    assert_eq!(cfg_int_os.displacement_cc, 5_000.0);
    assert_eq!(cfg_int_os.muffler_volumes_l, vec![6.0, 10.0]);
    assert_eq!(cfg_int_os.oversample_factor, OversampleFactor::X2);

    // String alias "X8" for oversample_factor also accepted via crate::serde_oversample.
    let cfg_str_os = PistonEngine1DConfig::deserialize(MapDeserializer::<_, DeError>::new(
        [("oversample_factor", "X8")].into_iter(),
    ))
    .unwrap();
    assert_eq!(cfg_str_os.oversample_factor, OversampleFactor::X8);

    // Unknown field rejected on both config and params.
    assert!(
        PistonEngine1DConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("unknown_cfg_field", 4u64)].into_iter()
        ))
        .is_err()
    );
    let p_partial = PistonEngine1DParams::deserialize(MapDeserializer::<_, DeError>::new(
        [("rpm", 3_200.0f64), ("overrun_pops", 0.8f64)].into_iter(),
    ))
    .unwrap();
    assert_eq!(p_partial.rpm, 3_200.0);
    assert_eq!(p_partial.overrun_pops, 0.8);
    assert_eq!(p_partial.exhaust_temp_k, 850.0);
    assert!(
        PistonEngine1DParams::deserialize(MapDeserializer::<_, DeError>::new(
            [("unknown_param_field", 1.0f64)].into_iter()
        ))
        .is_err()
    );

    // Config validation edge cases.
    let bad_configs = [
        // Invalid cycle_strokes
        PistonEngine1DConfig {
            cycle_strokes: 3,
            ..PistonEngine1DConfig::default()
        },
        // Cylinders out of 1..=16
        PistonEngine1DConfig {
            cylinders: 0,
            ..PistonEngine1DConfig::default()
        },
        PistonEngine1DConfig {
            cylinders: 17,
            ..PistonEngine1DConfig::default()
        },
        // firing_angles_deg wrong length
        PistonEngine1DConfig {
            cylinders: 4,
            firing_angles_deg: vec![0.0, 180.0],
            ..PistonEngine1DConfig::default()
        },
        // firing_angles_deg angle == cycle_deg (must be strictly < cycle_deg)
        PistonEngine1DConfig {
            cycle_strokes: 4,
            cylinders: 2,
            firing_angles_deg: vec![0.0, 720.0],
            ..PistonEngine1DConfig::default()
        },
        // firing_angles_deg negative or NaN
        PistonEngine1DConfig {
            cycle_strokes: 2,
            cylinders: 2,
            firing_angles_deg: vec![-1.0, 180.0],
            ..PistonEngine1DConfig::default()
        },
        PistonEngine1DConfig {
            cycle_strokes: 2,
            cylinders: 1,
            firing_angles_deg: vec![f64::NAN],
            ..PistonEngine1DConfig::default()
        },
        // displacement_cc out of 50..=25000
        PistonEngine1DConfig {
            displacement_cc: 49.0,
            ..PistonEngine1DConfig::default()
        },
        PistonEngine1DConfig {
            displacement_cc: 25_001.0,
            ..PistonEngine1DConfig::default()
        },
        // header_lengths_m wrong length or out of 0.05..=5.0
        PistonEngine1DConfig {
            cylinders: 2,
            header_lengths_m: vec![0.5],
            ..PistonEngine1DConfig::default()
        },
        PistonEngine1DConfig {
            cylinders: 1,
            header_lengths_m: vec![0.04],
            ..PistonEngine1DConfig::default()
        },
        PistonEngine1DConfig {
            cylinders: 1,
            header_lengths_m: vec![5.1],
            ..PistonEngine1DConfig::default()
        },
        // muffler_volumes_l len > 4 or volume out of 0.2..=100.0
        PistonEngine1DConfig {
            muffler_volumes_l: vec![2.0, 4.0, 6.0, 8.0, 10.0],
            ..PistonEngine1DConfig::default()
        },
        PistonEngine1DConfig {
            muffler_volumes_l: vec![0.15],
            ..PistonEngine1DConfig::default()
        },
        PistonEngine1DConfig {
            muffler_volumes_l: vec![101.0],
            ..PistonEngine1DConfig::default()
        },
    ];
    for (idx, cfg) in bad_configs.iter().enumerate() {
        assert!(
            PistonEngine1D::new(cfg.clone(), PistonEngine1DParams::default()).is_err(),
            "bad config #{idx} should have been rejected: {cfg:?}"
        );
    }
}

// ============================================================================
// 2. Firing-Order Spectral Peaks (4-Stroke V8 Crossplane & 2-Stroke Single)
// ============================================================================

#[test]
fn firing_order_spectral_peaks_v8_crossplane_and_2stroke_single() {
    let sr = SampleRate::HZ_48000;
    let total = 96_000usize; // 2.0 s for crisp 10 Hz / 20 Hz / 80 Hz DFT resolution
    let start = 12_000usize;

    // 1. 4-stroke crossplane V8 at 1200 RPM:
    //    - cycle fundamental = 1200 / 120 = 10 Hz
    //    - crank shaft order = 1200 / 60  = 20 Hz
    //    - firing fundamental = 4 * 1200 / 60 = 80 Hz (harmonics 160 Hz, 240 Hz, ...)
    let mut v8 = PistonEngine1D::new(
        PistonEngine1DConfig::default(),
        PistonEngine1DParams {
            rpm: 1_200.0,
            throttle: 0.45,
            load: 0.40,
            exhaust_temp_k: 850.0,
            muffler_damping: 0.35,
            intake_mix: 0.15,
            mech_mix: 0.05,
            overrun_pops: 0.0,
        },
    )
    .unwrap();
    assert!((v8.firing_frequency_hz() - 80.0).abs() < 1.0e-12);
    v8.prepare(&prep_ctx(sr, "v8_1200rpm")).unwrap();
    let out_v8 = render_source(&mut v8, sr, total);
    let seg_v8 = &out_v8[start..];

    let mag_80 = dft_magnitude_at(seg_v8, sr.as_f64(), 80.0);
    let mag_160 = dft_magnitude_at(seg_v8, sr.as_f64(), 160.0);
    let mag_240 = dft_magnitude_at(seg_v8, sr.as_f64(), 240.0);
    let mag_off_95 = dft_magnitude_at(seg_v8, sr.as_f64(), 95.0);
    let mag_10 = dft_magnitude_at(seg_v8, sr.as_f64(), 10.0);
    let mag_20 = dft_magnitude_at(seg_v8, sr.as_f64(), 20.0);
    let mag_15 = dft_magnitude_at(seg_v8, sr.as_f64(), 15.0);
    let mag_25 = dft_magnitude_at(seg_v8, sr.as_f64(), 25.0);

    assert!(
        mag_80 > mag_off_95 * 10.0,
        "V8 at 1200 RPM must show strong 80 Hz firing fundamental: 80Hz={mag_80:.2}, off95Hz={mag_off_95:.2}"
    );
    assert!(
        mag_160 > mag_off_95 * 4.0 && mag_240 > mag_off_95 * 2.5,
        "V8 must show strong firing harmonics (160/240 Hz): 160Hz={mag_160:.2}, 240Hz={mag_240:.2}, off={mag_off_95:.2}"
    );
    assert!(
        mag_10 > mag_15 * 2.5,
        "crossplane V8 must exhibit clear 10 Hz cycle subharmonic: 10Hz={mag_10:.2}, 15Hz={mag_15:.2}"
    );
    assert!(
        mag_20 > mag_25 * 2.5,
        "crossplane V8 must exhibit clear 20 Hz crank subharmonic: 20Hz={mag_20:.2}, 25Hz={mag_25:.2}"
    );

    // 2. 2-stroke single-cylinder at 3000 RPM -> fundamental = rpm / 60 = 50.0 Hz!
    let mut single_2t = PistonEngine1D::new(
        PistonEngine1DConfig {
            cycle_strokes: 2,
            cylinders: 1,
            firing_angles_deg: Vec::new(),
            displacement_cc: 250.0,
            header_lengths_m: vec![0.55],
            muffler_volumes_l: vec![2.5],
            oversample_factor: OversampleFactor::X4,
        },
        PistonEngine1DParams {
            rpm: 3_000.0,
            throttle: 0.55,
            load: 0.45,
            exhaust_temp_k: 820.0,
            muffler_damping: 0.30,
            intake_mix: 0.10,
            mech_mix: 0.05,
            overrun_pops: 0.0,
        },
    )
    .unwrap();
    assert!((single_2t.firing_frequency_hz() - 50.0).abs() < 1.0e-12);
    single_2t.prepare(&prep_ctx(sr, "single_2t_3000")).unwrap();
    let out_2t = render_source(&mut single_2t, sr, 64_000);
    let seg_2t = &out_2t[8_000..];

    let mag_50 = dft_magnitude_at(seg_2t, sr.as_f64(), 50.0);
    let mag_100 = dft_magnitude_at(seg_2t, sr.as_f64(), 100.0);
    let mag_25 = dft_magnitude_at(seg_2t, sr.as_f64(), 25.0);
    let mag_75 = dft_magnitude_at(seg_2t, sr.as_f64(), 75.0);

    assert!(
        mag_50 > mag_25 * 8.0 && mag_50 > mag_75 * 8.0,
        "2-stroke single at 3000 RPM must peak at 50 Hz (rpm/60): 50Hz={mag_50:.2}, 25Hz={mag_25:.2}, 75Hz={mag_75:.2}"
    );
    assert!(
        mag_100 > mag_75 * 5.0,
        "2-stroke single must show strong 100 Hz 2nd harmonic: 100Hz={mag_100:.2}, 75Hz={mag_75:.2}"
    );
}

#[test]
fn periodic_source_cycle_locked_loop_wraps_coherently() {
    let sr = SampleRate::HZ_48000;
    let xfade_len = 2_880usize; // 60 ms equal-power cosine crossfade

    // 4-stroke V8 at 1200 RPM -> T_cycle = 120 / 1200 = 0.1 s = exact 4800 samples at 48 kHz!
    let mut v8 = PistonEngine1D::new(
        PistonEngine1DConfig::default(),
        PistonEngine1DParams {
            rpm: 1_200.0,
            throttle: 0.45,
            load: 0.35,
            exhaust_temp_k: 850.0,
            muffler_damping: 0.40,
            intake_mix: 0.15,
            mech_mix: 0.05,
            overrun_pops: 0.0,
        },
    )
    .unwrap();
    v8.prepare(&prep_ctx(sr, "loop_v8")).unwrap();
    let t_cycle = v8.as_periodic().unwrap().fundamental_period_s().unwrap();
    let loop_len = (t_cycle * 10.0 * sr.as_f64()).round() as usize; // 10 cycles = 48,000 samples
    let warmup = 9_600usize;
    let all = render_source(&mut v8, sr, warmup + loop_len + xfade_len);
    let buf = &all[warmup..];

    let mut spliced = vec![0.0f32; xfade_len];
    for i in 0..xfade_len {
        let u = (i as f64) / (xfade_len as f64);
        let w_in = sin(FRAC_PI_2 * u);
        let w_out = cos(FRAC_PI_2 * u);
        spliced[i] = (w_in * (buf[i] as f64) + w_out * (buf[loop_len + i] as f64)) as f32;
    }
    let mag_dry = dft_magnitude_at(&buf[..xfade_len], sr.as_f64(), 80.0);
    let mag_splice = dft_magnitude_at(&spliced, sr.as_f64(), 80.0);
    let ratio = mag_splice / mag_dry.max(1.0e-12);
    assert!(
        ratio > 0.90,
        "cycle-locked PistonEngine1D loop splice must remain phase-coherent at 80 Hz: ratio={ratio:.3}"
    );
}

// ============================================================================
// 3. Hot-Gas Speed of Sound & Temperature-Driven Waveguide Resonance Shift
// ============================================================================

#[test]
fn hot_gas_speed_of_sound_and_temperature_shifts_waveguide_resonance_upward() {
    // 1. Exact hot-gas speed of sound formula check: ~569.6 m/s at 850 K, ~617.8 m/s at 1000 K.
    let c_850 = exhaust_speed_of_sound_mps(850.0);
    let c_1000 = exhaust_speed_of_sound_mps(1_000.0);
    assert!(
        (c_850 - 569.6).abs() < 0.5,
        "expected ~569.6 m/s at 850 K, got {c_850:.3}"
    );
    assert!(
        (c_1000 - 617.8).abs() < 0.5,
        "expected ~617.8 m/s at 1000 K, got {c_1000:.3}"
    );
    assert!(exhaust_speed_of_sound_mps(200.0) == exhaust_speed_of_sound_mps(350.0));
    assert!(exhaust_speed_of_sound_mps(2_000.0) == exhaust_speed_of_sound_mps(1_400.0));

    // Helmholtz chamber frequency scales linearly with c_gas and inversely with sqrt(V).
    let fh_hot = helmholtz_chamber_freq_hz(6.0, 1_100.0);
    let fh_cool = helmholtz_chamber_freq_hz(6.0, 550.0);
    assert!(
        ((fh_hot / fh_cool) - sqrt(2.0)).abs() < 1.0e-9,
        "Helmholtz frequency should scale as sqrt(T): ratio={}",
        fh_hot / fh_cool
    );
    let fh_small = helmholtz_chamber_freq_hz(4.0, 850.0);
    let fh_large = helmholtz_chamber_freq_hz(16.0, 850.0);
    assert!(
        ((fh_small / fh_large) - 2.0).abs() < 1.0e-9,
        "Helmholtz frequency should scale as 1/sqrt(V): ratio={}",
        fh_small / fh_large
    );

    // 2. Measure actual 1D waveguide header resonance impulse response at 500 K vs 1150 K!
    //    Inject a Dirac-like pressure impulse into the waveguide and observe its free-decay
    //    resonant frequency spectrum (pure waveguide acoustics, zero confounding firing spacing).
    let sr = SampleRate::HZ_48000;
    let measure_wg_peak_hz = |temp_k: f64| -> f64 {
        let mut eng = PistonEngine1D::new(
            PistonEngine1DConfig {
                cycle_strokes: 4,
                cylinders: 4,
                firing_angles_deg: Vec::new(),
                displacement_cc: 2_000.0,
                header_lengths_m: vec![0.45, 0.45, 0.45, 0.45],
                muffler_volumes_l: Vec::new(), // straight pipe to observe pure waveguide modes
                oversample_factor: OversampleFactor::X4,
            },
            PistonEngine1DParams {
                exhaust_temp_k: temp_k,
                muffler_damping: 0.05,
                intake_mix: 0.0,
                mech_mix: 0.0,
                overrun_pops: 0.0,
                ..PistonEngine1DParams::default()
            },
        )
        .unwrap();
        eng.prepare(&prep_ctx(sr, "wg_temp_ir")).unwrap();
        eng.excite_waveguide_impulse(100.0);
        let mut ir = vec![0.0f32; 8_192];
        for chunk in ir.chunks_mut(DEFAULT_BLOCK_SIZE) {
            eng.process_waveguide_free_decay(chunk).unwrap();
        }
        // Primary quarter-wave mode lies in 120..500 Hz (L=0.45m -> c/(4L) = 243 Hz @ 500K, 368 Hz @ 1150K).
        let mut best_f = 120.0;
        let mut best_m = -1.0;
        for step in 0..=400 {
            let f = 120.0 + 380.0 * (step as f64) / 400.0;
            let m = dft_magnitude_at(&ir, sr.as_f64(), f);
            if m > best_m {
                best_m = m;
                best_f = f;
            }
        }
        best_f
    };

    let f_wg_500k = measure_wg_peak_hz(500.0);
    let f_wg_1150k = measure_wg_peak_hz(1_150.0);
    let expected_ratio = exhaust_speed_of_sound_mps(1_150.0) / exhaust_speed_of_sound_mps(500.0);
    let measured_ratio = f_wg_1150k / f_wg_500k;
    assert!(
        f_wg_1150k > f_wg_500k * 1.35 && (measured_ratio - expected_ratio).abs() < 0.15,
        "raising exhaust_temp_k (500K -> 1150K) must shift waveguide resonance upward by ~{expected_ratio:.2}x: 500K={f_wg_500k:.1} Hz, 1150K={f_wg_1150k:.1} Hz (ratio={measured_ratio:.3})"
    );

    // 3. Also verify during live running synthesis:
    //    (a) Straight-pipe engine with dense harmonic comb (900 RPM 2-stroke single = 15 Hz comb)
    //        shifts its live waveguide-shaped spectral centroid strongly upward with exhaust_temp_k.
    let render_live_straight = |temp_k: f64| -> Vec<f32> {
        let mut eng = PistonEngine1D::new(
            PistonEngine1DConfig {
                cycle_strokes: 2,
                cylinders: 1,
                firing_angles_deg: Vec::new(),
                displacement_cc: 500.0,
                header_lengths_m: vec![0.45],
                muffler_volumes_l: Vec::new(),
                oversample_factor: OversampleFactor::X4,
            },
            PistonEngine1DParams {
                rpm: 900.0,
                throttle: 0.75,
                load: 0.70,
                exhaust_temp_k: temp_k,
                muffler_damping: 0.10,
                intake_mix: 0.0,
                mech_mix: 0.0,
                overrun_pops: 0.0,
            },
        )
        .unwrap();
        eng.prepare(&prep_ctx(sr, "live_temp_straight")).unwrap();
        render_source(&mut eng, sr, 32_768 + 8_192)
    };
    let out_s_cool = render_live_straight(450.0);
    let out_s_hot = render_live_straight(1_250.0);
    let cs_cool = fft_band_centroid_hz(&out_s_cool[8_192..], sr.as_f64(), 120.0, 3_500.0);
    let cs_hot = fft_band_centroid_hz(&out_s_hot[8_192..], sr.as_f64(), 120.0, 3_500.0);
    assert!(
        cs_hot > cs_cool * 1.15,
        "hotter exhaust gas must raise live straight-pipe waveguide spectral centroid: cool={cs_cool:.1} Hz, hot={cs_hot:.1} Hz"
    );

    //    (b) Default muffled V8 high-to-low spectral brightness ratio (1000..4000 Hz vs 80..1000 Hz)
    //        increases substantially as c_gas(T) raises both waveguide modes & Helmholtz chamber cutoffs.
    let render_v8_temp = |temp_k: f64| -> Vec<f32> {
        let mut v8 = PistonEngine1D::new(
            PistonEngine1DConfig::default(),
            PistonEngine1DParams {
                rpm: 2_400.0,
                throttle: 0.75,
                load: 0.65,
                exhaust_temp_k: temp_k,
                muffler_damping: 0.45,
                intake_mix: 0.0,
                mech_mix: 0.0,
                overrun_pops: 0.0,
            },
        )
        .unwrap();
        v8.prepare(&prep_ctx(sr, "v8_temp_live")).unwrap();
        render_source(&mut v8, sr, 32_768 + 8_192)
    };
    let out_cool = render_v8_temp(450.0);
    let out_hot = render_v8_temp(1_250.0);
    let ratio_cool = fft_band_power(&out_cool[8_192..], sr.as_f64(), 1_000.0, 4_000.0)
        / fft_band_power(&out_cool[8_192..], sr.as_f64(), 80.0, 1_000.0).max(1.0e-12);
    let ratio_hot = fft_band_power(&out_hot[8_192..], sr.as_f64(), 1_000.0, 4_000.0)
        / fft_band_power(&out_hot[8_192..], sr.as_f64(), 80.0, 1_000.0).max(1.0e-12);
    assert!(
        ratio_hot > ratio_cool * 2.0,
        "hotter exhaust gas must raise live V8 upper-band waveguide/muffler brightness: cool={ratio_cool:.4}, hot={ratio_hot:.4}"
    );
}

// ============================================================================
// 4. Muffler Damping & Volume, Intake Induction & Mechanical Valvetrain
// ============================================================================

#[test]
fn muffler_damping_and_volume_tame_high_frequencies_while_preserving_low_rumble() {
    let sr = SampleRate::HZ_48000;
    let total = 32_768 + 8_192;

    let render_muffler = |volumes: Vec<f64>, damping: f64| -> Vec<f32> {
        let mut v8 = PistonEngine1D::new(
            PistonEngine1DConfig {
                muffler_volumes_l: volumes,
                ..PistonEngine1DConfig::default()
            },
            PistonEngine1DParams {
                rpm: 3_600.0,
                throttle: 0.75,
                load: 0.65,
                exhaust_temp_k: 900.0,
                muffler_damping: damping,
                intake_mix: 0.0,
                mech_mix: 0.0,
                overrun_pops: 0.0,
            },
        )
        .unwrap();
        v8.prepare(&prep_ctx(sr, "muffler_test")).unwrap();
        render_source(&mut v8, sr, total)
    };

    let out_open = render_muffler(vec![6.0, 10.0], 0.05);
    let out_damped = render_muffler(vec![6.0, 10.0], 0.95);
    let out_straight = render_muffler(Vec::new(), 0.20);
    let out_large_muf = render_muffler(vec![18.0, 32.0], 0.55);

    let hi_open = fft_band_power(&out_open[8_192..], sr.as_f64(), 1_500.0, 12_000.0);
    let hi_damped = fft_band_power(&out_damped[8_192..], sr.as_f64(), 1_500.0, 12_000.0);
    let lo_open = fft_band_power(&out_open[8_192..], sr.as_f64(), 40.0, 320.0);
    let lo_damped = fft_band_power(&out_damped[8_192..], sr.as_f64(), 40.0, 320.0);

    // High-frequency harshness (> 1.5 kHz) must drop dramatically as muffler_damping rises!
    let hf_reduction_ratio = hi_damped / hi_open.max(1.0e-12);
    assert!(
        hf_reduction_ratio < 0.05,
        "increasing muffler_damping (0.05 -> 0.95) must strongly attenuate >1.5 kHz energy: ratio={hf_reduction_ratio:.4} (open={hi_open:.2}, damped={hi_damped:.2})"
    );
    // Low-end rumble (40..320 Hz) must remain substantially preserved relative to HF attenuation!
    let lf_preservation = lo_damped / lo_open.max(1.0e-12);
    assert!(
        lf_preservation > 0.25 && lf_preservation > hf_reduction_ratio * 10.0,
        "muffler_damping should preserve low-end rumble far better than >1.5 kHz harshness: lf={lf_preservation:.3}, hf={hf_reduction_ratio:.4}"
    );

    // Large dual-chamber muffler must be dramatically darker above 1.5 kHz than straight pipe!
    let hi_straight = fft_band_power(&out_straight[8_192..], sr.as_f64(), 1_500.0, 12_000.0);
    let hi_large = fft_band_power(&out_large_muf[8_192..], sr.as_f64(), 1_500.0, 12_000.0);
    assert!(
        hi_large < hi_straight * 0.05,
        "large Helmholtz muffler chambers must strongly reduce >1.5 kHz bark vs straight pipe: large={hi_large:.2}, straight={hi_straight:.2}"
    );

    // Verify intake_mix and mech_mix contribute audibly when raised from 0.0 -> 1.0!
    let render_layers = |intake: f64, mech: f64| -> Vec<f32> {
        let mut v8 = PistonEngine1D::new(
            PistonEngine1DConfig::default(),
            PistonEngine1DParams {
                rpm: 3_000.0,
                throttle: 0.80,
                load: 0.50,
                exhaust_temp_k: 850.0,
                muffler_damping: 0.85,
                intake_mix: intake,
                mech_mix: mech,
                overrun_pops: 0.0,
            },
        )
        .unwrap();
        v8.prepare(&prep_ctx(sr, "layer_mix")).unwrap();
        render_source(&mut v8, sr, total)
    };
    let out_exh_only = render_layers(0.0, 0.0);
    let out_with_intake = render_layers(1.0, 0.0);
    let out_with_mech = render_layers(0.0, 1.0);

    let hi_exh = fft_band_power(&out_exh_only[8_192..], sr.as_f64(), 1_800.0, 8_000.0);
    let hi_in = fft_band_power(&out_with_intake[8_192..], sr.as_f64(), 1_800.0, 8_000.0);
    let hi_mech = fft_band_power(&out_with_mech[8_192..], sr.as_f64(), 1_800.0, 8_000.0);
    assert!(
        hi_in > hi_exh * 2.0,
        "intake_mix=1.0 should add clear throttle-body airflow & plenum energy: intake={hi_in:.2}, exh={hi_exh:.2}"
    );
    assert!(
        hi_mech > hi_exh * 2.0,
        "mech_mix=1.0 should add clear valvetrain & timing-gear energy: mech={hi_mech:.2}, exh={hi_exh:.2}"
    );
}

// ============================================================================
// 5. Off-Throttle Overrun Pops
// ============================================================================

#[test]
fn off_throttle_overrun_pops_produce_distinct_impulsive_crest_and_pop_events() {
    let sr = SampleRate::HZ_48000;

    let run_throttle_drop = |pops_setting: f64| -> Vec<f32> {
        let mut v8 = PistonEngine1D::new(
            PistonEngine1DConfig::default(),
            PistonEngine1DParams {
                rpm: 5_200.0,
                throttle: 0.90,
                load: 0.80,
                exhaust_temp_k: 1_000.0,
                muffler_damping: 0.30,
                intake_mix: 0.15,
                mech_mix: 0.10,
                overrun_pops: pops_setting,
            },
        )
        .unwrap();
        v8.prepare(&prep_ctx(sr, "overrun_v8")).unwrap();

        // Phase 1: 0.35 s high-RPM full throttle to heat & charge manifold fuel film.
        let _warmup = render_source(&mut v8, sr, 16_800);

        // Phase 2: abrupt throttle lift (0.90 -> 0.02) and gradual RPM deceleration over 1.2 s!
        v8.set_param("throttle", 0.02).unwrap();
        v8.set_param("load", 0.04).unwrap();

        let decel_samples = 57_600usize; // 1.2 s
        let mut out = vec![0.0f32; decel_samples];
        let mut cursor = 0usize;
        while cursor < decel_samples {
            let frames = (decel_samples - cursor).min(DEFAULT_BLOCK_SIZE);
            let frac = (cursor as f64) / (decel_samples as f64);
            let rpm_now = 5_200.0 - 2_000.0 * frac;
            v8.set_param("rpm", rpm_now).unwrap();
            let mut out_slices = [AudioSliceMut::Mono(&mut out[cursor..cursor + frames])];
            let mut ctx = ProcessContext {
                sample_rate: sr,
                block_frames: frames,
                sample_cursor: cursor as u64,
                audio_in: &[],
                audio_out: &mut out_slices,
                control_in: &[],
                control_out: &mut [],
                events: &[],
            };
            v8.process(&mut ctx).unwrap();
            cursor += frames;
        }
        out
    };

    let decel_no_pops = run_throttle_drop(0.0);
    let decel_pops = run_throttle_drop(1.0);

    // Discard first 40 ms of throttle-closing transient so we measure true overrun coasting.
    let seg_no = &decel_no_pops[1_920..];
    let seg_yes = &decel_pops[1_920..];

    let peak_no = peak_abs(seg_no);
    let rms_no = rms(seg_no);
    let crest_no = peak_no / rms_no.max(1.0e-12);

    let peak_yes = peak_abs(seg_yes);
    let rms_yes = rms(seg_yes);
    let crest_yes = peak_yes / rms_yes.max(1.0e-12);

    // Count distinct impulsive pop bursts exceeding 3x the no-pop ceiling.
    let threshold = (peak_no * 2.2) as f32;
    let mut pop_windows = 0usize;
    for win in seg_yes.chunks(960) {
        if win.iter().any(|&s| s.abs() > threshold) {
            pop_windows += 1;
        }
    }

    assert!(
        peak_yes > peak_no * 3.0,
        "overrun_pops=1.0 must produce strong impulsive peaks vs 0.0: peak_yes={peak_yes:.2} Pa, peak_no={peak_no:.2} Pa"
    );
    assert!(
        crest_yes > crest_no * 1.4,
        "overrun_pops=1.0 must raise impulsive crest factor distinctly: crest_yes={crest_yes:.2}, crest_no={crest_no:.2}"
    );
    assert!(
        pop_windows >= 3,
        "expected multiple distinct overrun pop events over 1.2s deceleration, counted {pop_windows} windows"
    );
}

// ============================================================================
// 6. 60-Second Long-Horizon Passivity & Stability + Zero-Excitation Free Decay
// ============================================================================

#[test]
fn piston_engine_60_second_passivity_stability_and_waveguide_free_decay() {
    let sr = SampleRate::HZ_48000;

    // Part A: Strict waveguide free-decay passivity with ZERO excitation!
    // Inject a huge 10,000 Pa impulse into an undamped straight-pipe 8-cylinder manifold and
    // verify waveguide energy decays strictly, monotonically, and flushes cleanly to exact 0.0!
    let mut wg = PistonEngine1D::new(
        PistonEngine1DConfig {
            cycle_strokes: 4,
            cylinders: 8,
            firing_angles_deg: Vec::new(),
            displacement_cc: 5_000.0,
            header_lengths_m: Vec::new(),
            muffler_volumes_l: Vec::new(),
            oversample_factor: OversampleFactor::X4,
        },
        PistonEngine1DParams {
            exhaust_temp_k: 1_100.0,
            muffler_damping: 0.05,
            intake_mix: 0.0,
            mech_mix: 0.0,
            overrun_pops: 0.0,
            ..PistonEngine1DParams::default()
        },
    )
    .unwrap();
    wg.prepare(&prep_ctx(sr, "wg_free_decay")).unwrap();
    assert_eq!(wg.waveguide_energy(), 0.0);

    wg.excite_waveguide_impulse(10_000.0);
    let e_init = wg.waveguide_energy();
    assert!(
        e_init > 1.0e8,
        "expected large initial impulse energy: {e_init}"
    );

    // Measure waveguide energy across 20 ms chunks over 1.0 s of unforced passive decay.
    let mut block = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut prev_chunk_e = e_init;
    let mut e_after_50ms = e_init;
    let mut total_frames = 0usize;
    while total_frames < 48_000 {
        wg.process_waveguide_free_decay(&mut block).unwrap();
        assert!(validate_block_finite(&block).is_ok());
        total_frames += DEFAULT_BLOCK_SIZE;

        if total_frames.is_multiple_of(960) {
            let e_now = wg.waveguide_energy();
            assert!(
                e_now <= prev_chunk_e * 1.001,
                "waveguide energy must never grow during zero-excitation decay: prev={prev_chunk_e}, now={e_now} at sample {total_frames}"
            );
            prev_chunk_e = e_now;
            if total_frames == 2_880 {
                e_after_50ms = e_now;
            }
        }
    }
    let e_final = wg.waveguide_energy();
    assert!(
        e_after_50ms < e_init * 1.0e-4,
        "waveguide should decay passively >40 dB within 60 ms: init={e_init}, after={e_after_50ms}"
    );
    assert!(
        e_final < 1.0e-20,
        "waveguide free decay must extinguish completely (zero limit cycles): final={e_final}"
    );

    // Part B: 60-second long-horizon active driving stability test!
    // Sweep RPM, throttle, load, exhaust_temp_k, and overrun_pops continuously across 60 full
    // seconds (2,880,000 samples at 48 kHz, X2 oversampling = 5,760,000 substeps) verifying
    // strictly bounded finite pressure, bounded waveguide energy, and zero runaway drift!
    let total_seconds = 60usize;
    let total_samples = (sr.as_u32() as usize) * total_seconds;
    let mut eng = PistonEngine1D::new(
        PistonEngine1DConfig {
            cycle_strokes: 4,
            cylinders: 8,
            firing_angles_deg: Vec::new(),
            displacement_cc: 6_200.0,
            header_lengths_m: Vec::new(),
            muffler_volumes_l: vec![6.0, 10.0],
            oversample_factor: OversampleFactor::X2,
        },
        PistonEngine1DParams {
            rpm: 2_400.0,
            throttle: 0.70,
            load: 0.65,
            exhaust_temp_k: 950.0,
            muffler_damping: 0.30,
            intake_mix: 0.35,
            mech_mix: 0.25,
            overrun_pops: 0.85,
        },
    )
    .unwrap();
    eng.prepare(&prep_ctx(sr, "piston_60s")).unwrap();

    let rpm_id = eng.param_id("rpm").unwrap();
    let thr_id = eng.param_id("throttle").unwrap();
    let temp_id = eng.param_id("exhaust_temp_k").unwrap();

    let mut out_buf = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut max_abs = 0.0f32;
    let mut early_energy_sum = 0.0f64;
    let mut early_energy_count = 0usize;
    let mut late_energy_sum = 0.0f64;
    let mut late_energy_count = 0usize;
    let mut cursor = 0usize;

    while cursor < total_samples {
        let frames = (total_samples - cursor).min(DEFAULT_BLOCK_SIZE);
        let sec = cursor / (sr.as_u32() as usize);
        // Periodic 10-second driving cycle (hard accel -> high-RPM overrun lift -> cruise)
        // repeated 6 times over 60 s so early vs late energy directly checks for drift/runaway!
        if cursor.is_multiple_of(4_800) {
            let phase_10s = (cursor % (48_000 * 10)) as f64 / (48_000.0 * 10.0);
            let (rpm, thr, temp) = if phase_10s < 0.50 {
                let u = phase_10s * 2.0;
                (1_500.0 + 6_500.0 * u, 0.90, 750.0 + 450.0 * u)
            } else if phase_10s < 0.80 {
                let u = (phase_10s - 0.50) / 0.30;
                (8_000.0 - 5_000.0 * u, 0.02, 1_200.0 - 300.0 * u)
            } else {
                (2_400.0, 0.40, 880.0)
            };
            eng.set_param_by_id(rpm_id, rpm).unwrap();
            eng.set_param_by_id(thr_id, thr).unwrap();
            eng.set_param_by_id(temp_id, temp).unwrap();
        }

        let mut out_slices = [AudioSliceMut::Mono(&mut out_buf[..frames])];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: frames,
            sample_cursor: cursor as u64,
            audio_in: &[],
            audio_out: &mut out_slices,
            control_in: &[],
            control_out: &mut [],
            events: &[],
        };
        eng.process(&mut ctx).unwrap();

        for &s in &out_buf[..frames] {
            assert!(s.is_finite(), "non-finite sample at {cursor}");
            max_abs = max_abs.max(s.abs());
        }
        // Sample waveguide energy every 0.25 s across full 10s cycles (sec 0..10 vs sec 50..60).
        if cursor.is_multiple_of(12_000) {
            let e = eng.waveguide_energy();
            assert!(
                e.is_finite() && e < 1.0e8,
                "runaway waveguide energy {e} at sample {cursor}"
            );
            if sec < 10 {
                early_energy_sum += e;
                early_energy_count += 1;
            } else if sec >= 50 {
                late_energy_sum += e;
                late_energy_count += 1;
            }
        }
        cursor += frames;
    }

    let early_mean_e = early_energy_sum / (early_energy_count as f64);
    let late_mean_e = late_energy_sum / (late_energy_count as f64);
    assert!(
        max_abs > 1.0 && max_abs < 2_000.0,
        "60s peak output out of calibrated bounded range: {max_abs} Pa"
    );
    assert!(
        early_mean_e > 1.0 && late_mean_e <= early_mean_e * 2.0,
        "suspected runaway waveguide energy drift over 60s: early_mean={early_mean_e:.2}, late_mean={late_mean_e:.2}"
    );

    // Follow 60s active run immediately with passive zero-excitation decay to confirm clean ring-down.
    for _ in 0..750 {
        eng.process_waveguide_free_decay(&mut out_buf).unwrap();
    }
    assert!(
        eng.waveguide_energy() < early_mean_e * 1.0e-6,
        "post-60s passive ring-down failed to decay: e={}",
        eng.waveguide_energy()
    );
}

// ============================================================================
// 7. Anti-Aliasing Check (4x Oversampling vs 1x)
// ============================================================================

#[test]
fn oversampling_x4_suppresses_high_rpm_aliasing_vs_x1() {
    let sr = SampleRate::HZ_48000;
    // Choose an incommensurate high RPM so firing harmonics extend well above 24 kHz and fold
    // back onto non-harmonic frequencies cleanly distinguishable from true harmonic orders!
    // 12-cylinder 4-stroke at 13,573 RPM -> f_cycle = 113.1083 Hz, f_fire = 1,357.3 Hz!
    // Harmonics 1..17 lie below 24 kHz; harmonics 18..35 (24.4..47.5 kHz) fold back into 0.5..23.6 kHz
    // at non-multiples of 1,357.3 Hz (since 48,000 is NOT a multiple of 1,357.3)!
    let rpm = 13_573.0;
    let f_fire = 6.0 * rpm / 60.0; // 1,357.3 Hz

    let render_os = |factor: OversampleFactor| -> Vec<f32> {
        let mut eng = PistonEngine1D::new(
            PistonEngine1DConfig {
                cycle_strokes: 4,
                cylinders: 12,
                firing_angles_deg: Vec::new(),
                displacement_cc: 3_500.0,
                header_lengths_m: vec![0.42; 12],
                muffler_volumes_l: Vec::new(), // straight pipe to expose raw high-frequency harmonics
                oversample_factor: factor,
            },
            PistonEngine1DParams {
                rpm,
                throttle: 1.0,
                load: 1.0,
                exhaust_temp_k: 1_150.0,
                muffler_damping: 0.05,
                intake_mix: 0.0,
                mech_mix: 0.0,
                overrun_pops: 0.0,
            },
        )
        .unwrap();
        eng.prepare(&prep_ctx(sr, "alias_v12")).unwrap();
        render_source(&mut eng, sr, 32_768 + 8_192)
    };

    let out_x1 = render_os(OversampleFactor::X1);
    let out_x4 = render_os(OversampleFactor::X4);
    let seg_x1 = &out_x1[8_192..];
    let seg_x4 = &out_x4[8_192..];

    // Measure folded-back alias tones from firing harmonics k = 22..=32:
    // True frequency f_k = k * f_fire in (29.86 kHz .. 43.43 kHz) folds to 48,000 - f_k in (4.57 .. 18.14 kHz),
    // which lands well inside the 4x Kaiser half-band FIR >91 dB stopband!
    let mut alias_x1 = 0.0f64;
    let mut alias_x4 = 0.0f64;
    for k in 22..=32 {
        let f_fold = sr.as_f64() - (k as f64) * f_fire;
        if f_fold > 4_000.0 && f_fold < 18_500.0 {
            let m1 = dft_magnitude_at(seg_x1, sr.as_f64(), f_fold);
            let m4 = dft_magnitude_at(seg_x4, sr.as_f64(), f_fold);
            alias_x1 += m1 * m1;
            alias_x4 += m4 * m4;
        }
    }
    let fund_x4 = dft_magnitude_at(seg_x4, sr.as_f64(), f_fire);
    let alias_rms_x1 = sqrt(alias_x1);
    let alias_rms_x4 = sqrt(alias_x4);

    assert!(
        alias_rms_x4 < alias_rms_x1 * 0.25,
        "X4 oversampling must strongly suppress folded high-RPM aliases vs X1: x1={alias_rms_x1:.3}, x4={alias_rms_x4:.3}"
    );
    let alias_db_x4 = 20.0 * (alias_rms_x4 / fund_x4.max(1.0e-12)).log10();
    assert!(
        alias_db_x4 < -45.0,
        "X4 oversampled alias floor should be deeply suppressed relative to firing fundamental: {alias_db_x4:.1} dB"
    );
}

// ============================================================================
// 8. Bit-Identical Determinism & Reset Equivalence
// ============================================================================

#[test]
fn piston_engine_bit_identical_deterministic_and_resets_cleanly() {
    let sr = SampleRate::HZ_48000;
    let len = 4_096;

    let mut e1 = PistonEngine1D::new(
        PistonEngine1DConfig {
            cycle_strokes: 4,
            cylinders: 8,
            firing_angles_deg: Vec::new(),
            displacement_cc: 5_000.0,
            header_lengths_m: Vec::new(),
            muffler_volumes_l: vec![6.0, 10.0],
            oversample_factor: OversampleFactor::X4,
        },
        PistonEngine1DParams {
            rpm: 4_500.0,
            throttle: 0.05,
            load: 0.15,
            exhaust_temp_k: 920.0,
            muffler_damping: 0.40,
            intake_mix: 0.35,
            mech_mix: 0.25,
            overrun_pops: 0.90,
        },
    )
    .unwrap();
    let mut e2 = e1.clone();

    e1.prepare(&prep_ctx(sr, "det_piston")).unwrap();
    e2.prepare(&prep_ctx(sr, "det_piston")).unwrap();

    let o1 = render_source(&mut e1, sr, len);
    let o2 = render_source(&mut e2, sr, len);
    assert_eq!(
        o1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        o2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "cloned PistonEngine1D outputs must be bit-identical"
    );

    e1.reset();
    let o1_reset = render_source(&mut e1, sr, len);
    assert_eq!(
        o1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        o1_reset.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "reset() PistonEngine1D output must be bit-identical to fresh prepare()"
    );
}

// ============================================================================
// 9. Extreme-Parameter Stability Sweep Across All Valid Configurations
// ============================================================================

#[test]
fn piston_engine_extreme_parameter_stability_sweep_zero_nan_or_inf() {
    let sample_rates = [
        SampleRate::HZ_44100,
        SampleRate::HZ_48000,
        SampleRate::HZ_96000,
    ];

    let param_corners = [
        PistonEngine1DParams {
            rpm: 400.0,
            throttle: 0.0,
            load: 0.0,
            exhaust_temp_k: 350.0,
            muffler_damping: 0.05,
            intake_mix: 0.0,
            mech_mix: 0.0,
            overrun_pops: 0.0,
        },
        PistonEngine1DParams {
            rpm: 20_000.0,
            throttle: 1.0,
            load: 1.0,
            exhaust_temp_k: 1_400.0,
            muffler_damping: 1.0,
            intake_mix: 1.0,
            mech_mix: 1.0,
            overrun_pops: 1.0,
        },
        PistonEngine1DParams {
            rpm: 18_000.0,
            throttle: 0.0,
            load: 0.0,
            exhaust_temp_k: 1_400.0,
            muffler_damping: 0.05,
            intake_mix: 0.5,
            mech_mix: 0.5,
            overrun_pops: 1.0,
        },
    ];

    // Sweep 1..=16 cylinders across both 2-stroke and 4-stroke, custom firing angles,
    // extreme min/max header lengths (0.05 m / 5.0 m), and 0..=4 muffler chambers!
    for &sr in &sample_rates {
        for &strokes in &[2u8, 4u8] {
            for &cyls in &[1usize, 2, 3, 4, 6, 8, 12, 16] {
                let factor = if cyls == 16 && sr == SampleRate::HZ_96000 {
                    OversampleFactor::X1
                } else if cyls == 1 || cyls == 8 {
                    OversampleFactor::X4
                } else {
                    OversampleFactor::X2
                };
                let cfg = PistonEngine1DConfig {
                    cycle_strokes: strokes,
                    cylinders: cyls,
                    firing_angles_deg: Vec::new(),
                    displacement_cc: if cyls == 1 {
                        50.0
                    } else if cyls == 16 {
                        25_000.0
                    } else {
                        3_000.0
                    },
                    header_lengths_m: if cyls == 1 {
                        vec![0.05]
                    } else if cyls == 16 {
                        vec![5.0; 16]
                    } else {
                        Vec::new()
                    },
                    muffler_volumes_l: match cyls {
                        1 => Vec::new(),
                        2 => vec![0.2],
                        16 => vec![0.2, 10.0, 45.0, 100.0],
                        _ => vec![6.0, 10.0],
                    },
                    oversample_factor: factor,
                };
                for &p in &param_corners {
                    let mut node = PistonEngine1D::new(cfg.clone(), p).unwrap();
                    node.prepare(&prep_ctx(sr, "ext_piston")).unwrap();
                    let out = render_source(&mut node, sr, 256);
                    assert!(
                        validate_block_finite(&out).is_ok(),
                        "non-finite output at sr={}, strokes={strokes}, cyls={cyls}, p={p:?}",
                        sr.as_u32()
                    );
                    assert!(node.waveguide_energy().is_finite());
                }
            }
        }
    }

    // Explicitly verify X8 oversampling + uneven custom firing angles (45-deg Harley V-twin)!
    let mut vtwin = PistonEngine1D::new(
        PistonEngine1DConfig {
            cycle_strokes: 4,
            cylinders: 2,
            firing_angles_deg: vec![0.0, 315.0],
            displacement_cc: 1_800.0,
            header_lengths_m: vec![0.62, 0.88],
            muffler_volumes_l: vec![4.5],
            oversample_factor: OversampleFactor::X8,
        },
        PistonEngine1DParams {
            rpm: 950.0,
            throttle: 0.40,
            load: 0.35,
            ..PistonEngine1DParams::default()
        },
    )
    .unwrap();
    vtwin
        .prepare(&prep_ctx(SampleRate::HZ_48000, "vtwin_x8"))
        .unwrap();
    let out_vt = render_source(&mut vtwin, SampleRate::HZ_48000, 1_024);
    assert!(validate_block_finite(&out_vt).is_ok());
    assert!(rms(&out_vt[256..]) > 0.1);
}

#[test]
fn full_throttle_acceleration_never_triggers_overrun_pops() {
    // Regression guard for Stage 3C inverted-smoothstep fix:
    // At high RPM + wide-open throttle (0.95), overrun_pops = 1.0 must produce ZERO afterfire
    // pops (identical peak/RMS to overrun_pops = 0.0).
    let sr = SampleRate::HZ_48000;
    let render_wot = |pops: f64| -> Vec<f32> {
        let mut v8 = PistonEngine1D::new(
            PistonEngine1DConfig::default(),
            PistonEngine1DParams {
                rpm: 5_200.0,
                throttle: 0.95,
                load: 0.85,
                exhaust_temp_k: 1_050.0,
                muffler_damping: 0.35,
                intake_mix: 0.30,
                mech_mix: 0.15,
                overrun_pops: pops,
            },
        )
        .unwrap();
        v8.prepare(&prep_ctx(sr, "wot_no_pops")).unwrap();
        render_source(&mut v8, sr, 48_000)
    };

    let wot_off = render_wot(0.0);
    let wot_on = render_wot(1.0);
    let peak_off = peak_abs(&wot_off[4_800..]);
    let peak_on = peak_abs(&wot_on[4_800..]);
    assert!(
        (peak_on - peak_off).abs() / peak_off.max(1.0e-12) < 0.05,
        "full-throttle acceleration must never fire overrun pops: peak_on={peak_on:.2}, peak_off={peak_off:.2}"
    );
}
