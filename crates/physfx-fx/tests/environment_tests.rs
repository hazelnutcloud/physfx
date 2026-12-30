//! Integration tests for Phase 2 environment & spatial nodes:
//! - `propagation::AtmosphericPropagation`: ISO 9613-1 attenuation accuracy & >4 kHz rolloff,
//!   temperature-dependent `Delta d / c(T)` delay shift (`0 C` vs `30 C`), Doppler frequency shift,
//!   `apply_propagation_delay: false` (`t = 0` + exact `physical_arrival_delay_s()`), Delany-Bazley/Miki
//!   porous ground reflection, determinism, extreme sweeps, and serde contracts.
//! - `space::AcousticSpace`: 60-second long-horizon passivity & monotonic decay for BOTH
//!   `IndoorShoebox` and `OutdoorTerrain`, stereo decorrelation (`L != R`), dry/wet/absorption/RT60
//!   invariants, determinism, extreme sweeps, and serde contracts.
//! - `spatial::SpatialPanner`: center `0 deg` `-3.01 dB` equal-power `L == R`, `+90 deg` right energy
//!   & Woodworth ITD (`~0.65 ms`) + ILD shadow, `-90 deg` symmetry, `enable_itd: false`, Mid/Side
//!   `width` control, determinism, extreme sweeps, and serde contracts.

use std::fmt;

use physfx_core::math::{FRAC_1_SQRT_2, TAU, cos, hypot, lin_to_db, sin, speed_of_sound_mps, sqrt};
use physfx_core::prelude::*;
use physfx_fx::propagation::{
    AtmosphericPropagation, AtmosphericPropagationConfig, AtmosphericPropagationParams,
    compute_arrival_delay_s, iso9613_attenuation_db_per_m,
};
use physfx_fx::space::{
    AcousticSpace, AcousticSpaceConfig, AcousticSpaceParams, SpaceMode, TerrainPreset,
};
use physfx_fx::spatial::{SpatialPanner, SpatialPannerConfig, SpatialPannerParams};
use serde::Deserialize;
use serde::de::{self, Deserializer, IntoDeserializer, MapAccess, SeqAccess, Visitor};

fn prep(sr: SampleRate, node_id: &str, seed: u64, var: u32) -> PrepareContext {
    PrepareContext {
        sample_rate: sr,
        max_block_size: DEFAULT_BLOCK_SIZE,
        global_seed: seed,
        variation_index: var,
        node_id: String::from(node_id),
    }
}

fn render_mono(node: &mut dyn DspNode, sr: SampleRate, input: &[f32]) -> Vec<f32> {
    let n = input.len();
    let mut out = vec![0.0f32; n];
    let mut pos = 0;
    while pos < n {
        let len = (n - pos).min(DEFAULT_BLOCK_SIZE);
        let in_slices = [AudioSlice::Mono(&input[pos..pos + len])];
        let mut out_slices = [AudioSliceMut::Mono(&mut out[pos..pos + len])];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: len,
            sample_cursor: pos as u64,
            audio_in: &in_slices,
            audio_out: &mut out_slices,
            control_in: &[],
            control_out: &mut [],
            events: &[],
        };
        node.process(&mut ctx).unwrap();
        pos += len;
    }
    out
}

fn render_stereo(
    node: &mut dyn DspNode,
    sr: SampleRate,
    in_l: &[f32],
    in_r: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let n = in_l.len();
    assert_eq!(n, in_r.len());
    let mut out_l = vec![0.0f32; n];
    let mut out_r = vec![0.0f32; n];
    let mut pos = 0;
    while pos < n {
        let len = (n - pos).min(DEFAULT_BLOCK_SIZE);
        let in_slices = [AudioSlice::Stereo(
            &in_l[pos..pos + len],
            &in_r[pos..pos + len],
        )];
        let mut out_slices = [AudioSliceMut::Stereo(
            &mut out_l[pos..pos + len],
            &mut out_r[pos..pos + len],
        )];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: len,
            sample_cursor: pos as u64,
            audio_in: &in_slices,
            audio_out: &mut out_slices,
            control_in: &[],
            control_out: &mut [],
            events: &[],
        };
        node.process(&mut ctx).unwrap();
        pos += len;
    }
    (out_l, out_r)
}

fn render_mono_to_stereo(
    node: &mut dyn DspNode,
    sr: SampleRate,
    input: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let n = input.len();
    let mut out_l = vec![0.0f32; n];
    let mut out_r = vec![0.0f32; n];
    let mut pos = 0;
    while pos < n {
        let len = (n - pos).min(DEFAULT_BLOCK_SIZE);
        let in_slices = [AudioSlice::Mono(&input[pos..pos + len])];
        let mut out_slices = [AudioSliceMut::Stereo(
            &mut out_l[pos..pos + len],
            &mut out_r[pos..pos + len],
        )];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: len,
            sample_cursor: pos as u64,
            audio_in: &in_slices,
            audio_out: &mut out_slices,
            control_in: &[],
            control_out: &mut [],
            events: &[],
        };
        node.process(&mut ctx).unwrap();
        pos += len;
    }
    (out_l, out_r)
}

fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    sqrt(sum_sq / (samples.len() as f64))
}

/// Computes single-bin Goertzel / DFT magnitude at `freq_hz` on a Hann-windowed slice.
fn dft_mag_at_hz(samples: &[f32], sr: SampleRate, freq_hz: f64) -> f64 {
    let n = samples.len();
    let mut re = 0.0;
    let mut im = 0.0;
    let mut win_sum = 0.0;
    let omega = TAU * freq_hz / sr.as_f64();
    for (i, &s) in samples.iter().enumerate() {
        let w = 0.5 * (1.0 - cos(TAU * (i as f64) / (n as f64)));
        let v = (s as f64) * w;
        let ph = omega * (i as f64);
        re += v * cos(ph);
        im -= v * sin(ph);
        win_sum += w;
    }
    2.0 * hypot(re, im) / win_sum.max(1.0e-12)
}

/// Radix-2 FFT power spectrum (Hann window) for spectral band energy checks.
fn power_spectrum(samples: &[f32]) -> Vec<f64> {
    let n = samples.len();
    assert!(n.is_power_of_two());
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    for (i, &s) in samples.iter().enumerate() {
        let w = 0.5 * (1.0 - cos(TAU * (i as f64) / (n as f64)));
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
        let mut i = 0;
        while i < n {
            let mut w_re = 1.0;
            let mut w_im = 0.0;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
            i += len;
        }
        len <<= 1;
    }
    (0..=n / 2).map(|k| re[k] * re[k] + im[k] * im[k]).collect()
}

/// Measures dominant frequency via positive-going zero crossings on a clean tone window.
fn estimate_freq_zero_crossings(samples: &[f32], sr: SampleRate) -> f64 {
    let mut crossings = Vec::new();
    for i in 1..samples.len() {
        let a = samples[i - 1] as f64;
        let b = samples[i] as f64;
        if a <= 0.0 && b > 0.0 {
            let frac = -a / (b - a);
            crossings.push((i - 1) as f64 + frac);
        }
    }
    assert!(
        crossings.len() >= 10,
        "too few zero crossings to estimate frequency: {}",
        crossings.len()
    );
    let span = crossings.last().unwrap() - crossings.first().unwrap();
    let cycles = (crossings.len() - 1) as f64;
    (cycles / span) * sr.as_f64()
}

// ============================================================================
// 1. AtmosphericPropagation Acoustic Invariants
// ============================================================================

#[test]
fn iso9613_formula_matches_standard_reference_values() {
    // ISO 9613-1 Table 1 reference values at 20 C, 50% RH, 101.325 kPa:
    //   1 kHz: ~0.00467 dB/m (4.67 dB/km)
    //   4 kHz: ~0.0297  dB/m (29.7 dB/km)
    //   8 kHz: ~0.1053  dB/m (105  dB/km)
    let a1k = iso9613_attenuation_db_per_m(1000.0, 20.0, 50.0, 101.325);
    let a4k = iso9613_attenuation_db_per_m(4000.0, 20.0, 50.0, 101.325);
    let a8k = iso9613_attenuation_db_per_m(8000.0, 20.0, 50.0, 101.325);
    let a16k = iso9613_attenuation_db_per_m(16000.0, 20.0, 50.0, 101.325);

    assert!(
        (a1k - 0.00467).abs() < 0.0003,
        "1 kHz alpha mismatch: {a1k}"
    );
    assert!((a4k - 0.0297).abs() < 0.001, "4 kHz alpha mismatch: {a4k}");
    assert!((a8k - 0.1053).abs() < 0.003, "8 kHz alpha mismatch: {a8k}");
    assert!(a1k < a4k && a4k < a8k && a8k < a16k);
    assert_eq!(iso9613_attenuation_db_per_m(0.0, 20.0, 50.0, 101.325), 0.0);
    assert_eq!(
        iso9613_attenuation_db_per_m(-100.0, 20.0, 50.0, 101.325),
        0.0
    );

    // Drier air absorbs significantly more at 4 kHz than 50% RH at 20 C.
    let a4k_dry = iso9613_attenuation_db_per_m(4000.0, 20.0, 10.0, 101.325);
    assert!(
        a4k_dry > a4k * 1.5,
        "expected drier air to attenuate 4 kHz more strongly: dry={a4k_dry}, humid={a4k}"
    );
}

#[test]
fn atmospheric_propagation_delay_scales_with_exact_delta_d_over_c_of_t() {
    let sr = SampleRate::HZ_48000;
    let d1 = 20.0;
    let d2 = 40.0; // exact doubling: Delta d = 20.0 m

    let mut shifts_samples = Vec::new();
    for temp_c in [0.0, 30.0] {
        let mut peaks = Vec::new();
        for &d in &[d1, d2] {
            let mut node = AtmosphericPropagation::new(
                AtmosphericPropagationConfig {
                    apply_propagation_delay: true,
                    max_distance_m: 200.0,
                },
                AtmosphericPropagationParams {
                    distance_m: d,
                    source_height_m: 0.0,
                    listener_height_m: 0.0,
                    temp_c,
                    humidity_pct: 50.0,
                    pressure_kpa: 101.325,
                    ground_flow_resistivity: 200.0,
                },
            )
            .unwrap();
            node.prepare(&prep(sr, "air_delay", 1, 0)).unwrap();

            let expected_s = compute_arrival_delay_s(d, 0.0, 0.0, temp_c);
            assert!(
                (node.physical_arrival_delay_s() - expected_s).abs() < 1.0e-12,
                "physical_arrival_delay_s mismatch"
            );
            assert!((expected_s - d / speed_of_sound_mps(temp_c)).abs() < 1.0e-12);

            let total = 8192;
            let mut imp = vec![0.0f32; total];
            let fire_idx = 64;
            imp[fire_idx] = 100.0;
            let out = render_mono(&mut node, sr, &imp);

            let (peak_idx, peak_val) = out
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
                .unwrap();
            assert!(
                peak_val.abs() > 0.1,
                "impulse too weak at d={d}, T={temp_c}"
            );

            let measured_delay_samples = (peak_idx as f64) - (fire_idx as f64);
            let expected_delay_samples = expected_s * sr.as_f64();
            assert!(
                (measured_delay_samples - expected_delay_samples).abs() <= 2.5,
                "arrival delay mismatch at d={d}, T={temp_c}: measured={measured_delay_samples}, expected={expected_delay_samples}"
            );
            peaks.push(measured_delay_samples);
        }

        let delta_measured = peaks[1] - peaks[0];
        let delta_expected = ((d2 - d1) / speed_of_sound_mps(temp_c)) * sr.as_f64();
        assert!(
            (delta_measured - delta_expected).abs() <= 2.0,
            "Delta d / c({temp_c}) shift mismatch: measured={delta_measured}, expected={delta_expected}"
        );
        shifts_samples.push(delta_measured);
    }

    // Prove c(T) is genuinely temperature-dependent: 0 C (~331.3 m/s) has strictly longer
    // arrival shift than 30 C (~349.0 m/s) by ~148 samples over 20 m at 48 kHz!
    let temp_diff = shifts_samples[0] - shifts_samples[1];
    let expected_temp_diff =
        (20.0 / speed_of_sound_mps(0.0) - 20.0 / speed_of_sound_mps(30.0)) * sr.as_f64();
    assert!(
        (temp_diff - expected_temp_diff).abs() <= 3.0 && temp_diff > 100.0,
        "expected strong temperature-dependent c(T) delay delta (~{expected_temp_diff} samples), got {temp_diff}"
    );
}

#[test]
fn atmospheric_propagation_iso9613_air_absorption_and_high_freq_rolloff() {
    let sr = SampleRate::HZ_48000;

    // 1. Verify filter cascade closely tracks exact ISO 9613-1 attenuation across 1..15 kHz at 100 m.
    let dist_m = 100.0;
    let temp_c = 20.0;
    let hum_pct = 50.0;
    let pres_kpa = 101.325;

    let mut node = AtmosphericPropagation::new(
        AtmosphericPropagationConfig {
            apply_propagation_delay: false,
            max_distance_m: 500.0,
        },
        AtmosphericPropagationParams {
            distance_m: dist_m,
            source_height_m: 0.0,
            listener_height_m: 0.0,
            temp_c,
            humidity_pct: hum_pct,
            pressure_kpa: pres_kpa,
            ground_flow_resistivity: 200.0,
        },
    )
    .unwrap();
    node.prepare(&prep(sr, "iso_fit", 2, 0)).unwrap();

    for &freq_hz in &[1000.0, 2800.0, 4000.0, 7000.0, 12000.0, 15000.0] {
        node.reset();
        let n = 4096;
        let inp: Vec<f32> = (0..n)
            .map(|i| sin(TAU * freq_hz * (i as f64) / sr.as_f64()) as f32)
            .collect();
        let out = render_mono(&mut node, sr, &inp);

        // Compensate for 1/r spreading so only air absorption remains.
        let mag_in = dft_mag_at_hz(&inp[1024..], sr, freq_hz);
        let mag_out = dft_mag_at_hz(&out[1024..], sr, freq_hz) * dist_m;
        let measured_atten_db = -lin_to_db(mag_out / mag_in);
        let expected_atten_db =
            iso9613_attenuation_db_per_m(freq_hz, temp_c, hum_pct, pres_kpa) * dist_m;

        assert!(
            (measured_atten_db - expected_atten_db).abs() < 1.5,
            "ISO 9613-1 filter mismatch at {freq_hz} Hz (100 m): measured={measured_atten_db:.2} dB, expected={expected_atten_db:.2} dB"
        );
    }

    // 2. Doubling distance_m strictly lowers normalized >4 kHz spectral energy relative to <1 kHz.
    let mut rng = NodeRng::for_node(77, "white_test", 0);
    let n = 16384;
    let noise: Vec<f32> = (0..n).map(|_| rng.next_bipolar_f64() as f32).collect();

    let mut hi_ratios = Vec::new();
    for &d in &[40.0, 80.0, 160.0] {
        let mut p = AtmosphericPropagation::new(
            AtmosphericPropagationConfig {
                apply_propagation_delay: false,
                max_distance_m: 400.0,
            },
            AtmosphericPropagationParams {
                distance_m: d,
                source_height_m: 1.5,
                listener_height_m: 1.6,
                temp_c: 20.0,
                humidity_pct: 50.0,
                pressure_kpa: 101.325,
                ground_flow_resistivity: 200.0,
            },
        )
        .unwrap();
        p.prepare(&prep(sr, "hf_roll", 3, 0)).unwrap();
        let out = render_mono(&mut p, sr, &noise);
        let spec = power_spectrum(&out[n - 8192..]);
        let bin_hz = sr.as_f64() / 8192.0;

        let mut e_low = 0.0;
        let mut e_hi = 0.0;
        for (k, &pow_k) in spec.iter().enumerate() {
            let f = (k as f64) * bin_hz;
            if (100.0..=1000.0).contains(&f) {
                e_low += pow_k;
            } else if (4000.0..=16000.0).contains(&f) {
                e_hi += pow_k;
            }
        }
        hi_ratios.push(e_hi / e_low.max(1.0e-30));
    }

    assert!(
        hi_ratios[1] < hi_ratios[0] * 0.7 && hi_ratios[2] < hi_ratios[1] * 0.5,
        "doubling distance must strictly lower normalized >4 kHz energy: ratios={hi_ratios:?}"
    );

    // 3. Also verify with apply_propagation_delay: true that doubling distance strictly lowers
    //    both absolute and distance-compensated >4 kHz energy per ISO 9613-1.
    let mut abs_hi_4k = Vec::new();
    for &d in &[30.0, 60.0] {
        let mut p = AtmosphericPropagation::new(
            AtmosphericPropagationConfig {
                apply_propagation_delay: true,
                max_distance_m: 200.0,
            },
            AtmosphericPropagationParams {
                distance_m: d,
                source_height_m: 1.5,
                listener_height_m: 1.6,
                temp_c: 20.0,
                humidity_pct: 50.0,
                pressure_kpa: 101.325,
                ground_flow_resistivity: 200.0,
            },
        )
        .unwrap();
        p.prepare(&prep(sr, "hf_delayed", 4, 0)).unwrap();
        let out = render_mono(&mut p, sr, &noise);
        // Analyze steady tail well after propagation arrival (~0.175 s = 8400 samples).
        let spec = power_spectrum(&out[n - 4096..]);
        let bin_hz = sr.as_f64() / 4096.0;
        let e_hi: f64 = spec
            .iter()
            .enumerate()
            .filter(|(k, _)| {
                let f = (*k as f64) * bin_hz;
                (4000.0..=16000.0).contains(&f)
            })
            .map(|(_, &v)| v)
            .sum();
        abs_hi_4k.push(e_hi);
    }
    // Distance-compensated (multiply power by d^2) still strictly drops due to ISO 9613-1 absorption.
    assert!(
        abs_hi_4k[1] * 60.0 * 60.0 < abs_hi_4k[0] * 30.0 * 30.0 * 0.7,
        "doubling distance (delayed mode) must strictly lower ISO 9613-1 >4 kHz energy: {abs_hi_4k:?}"
    );
}

#[test]
fn atmospheric_propagation_doppler_shift_approaching_and_receding() {
    let sr = SampleRate::HZ_48000;
    let f_src = 1000.0;
    let temp_c = 20.0;
    let c = speed_of_sound_mps(temp_c);
    let speed_mps = 34.32; // ~0.1 c -> +/-10% Doppler shift (~1100 Hz / ~900 Hz)
    let total_samples = 24_000; // 0.5 s

    let sine: Vec<f32> = (0..total_samples)
        .map(|i| (10.0 * sin(TAU * f_src * (i as f64) / sr.as_f64())) as f32)
        .collect();

    // Approaching: distance decreases 60 m -> 42.84 m at -34.32 m/s
    let mut approaching = AtmosphericPropagation::new(
        AtmosphericPropagationConfig {
            apply_propagation_delay: true,
            max_distance_m: 120.0,
        },
        AtmosphericPropagationParams {
            distance_m: 60.0,
            source_height_m: 0.0,
            listener_height_m: 0.0,
            temp_c,
            ..Default::default()
        },
    )
    .unwrap();
    approaching.prepare(&prep(sr, "dop_app", 1, 0)).unwrap();

    // Receding: distance increases 20 m -> 37.16 m at +34.32 m/s
    let mut receding = AtmosphericPropagation::new(
        AtmosphericPropagationConfig {
            apply_propagation_delay: true,
            max_distance_m: 120.0,
        },
        AtmosphericPropagationParams {
            distance_m: 20.0,
            source_height_m: 0.0,
            listener_height_m: 0.0,
            temp_c,
            ..Default::default()
        },
    )
    .unwrap();
    receding.prepare(&prep(sr, "dop_rec", 2, 0)).unwrap();

    let dist_id = approaching.param_id("distance_m").unwrap();
    let mut out_app = vec![0.0f32; total_samples];
    let mut out_rec = vec![0.0f32; total_samples];

    let mut pos = 0;
    while pos < total_samples {
        let len = (total_samples - pos).min(DEFAULT_BLOCK_SIZE);
        let t_mid = ((pos + len / 2) as f64) / sr.as_f64();
        approaching
            .set_param_by_id(dist_id, 60.0 - speed_mps * t_mid)
            .unwrap();
        receding
            .set_param_by_id(dist_id, 20.0 + speed_mps * t_mid)
            .unwrap();

        let in_s = [AudioSlice::Mono(&sine[pos..pos + len])];
        {
            let mut out_s = [AudioSliceMut::Mono(&mut out_app[pos..pos + len])];
            let mut ctx = ProcessContext {
                sample_rate: sr,
                block_frames: len,
                sample_cursor: pos as u64,
                audio_in: &in_s,
                audio_out: &mut out_s,
                control_in: &[],
                control_out: &mut [],
                events: &[],
            };
            approaching.process(&mut ctx).unwrap();
        }
        {
            let mut out_s = [AudioSliceMut::Mono(&mut out_rec[pos..pos + len])];
            let mut ctx = ProcessContext {
                sample_rate: sr,
                block_frames: len,
                sample_cursor: pos as u64,
                audio_in: &in_s,
                audio_out: &mut out_s,
                control_in: &[],
                control_out: &mut [],
                events: &[],
            };
            receding.process(&mut ctx).unwrap();
        }
        pos += len;
    }

    // Measure frequency in the steady window [14000..22000] well after initial propagation arrival.
    let f_app = estimate_freq_zero_crossings(&out_app[14000..22000], sr);
    let f_rec = estimate_freq_zero_crossings(&out_rec[14000..22000], sr);
    let expected_app = f_src * (1.0 + speed_mps / c);
    let expected_rec = f_src * (1.0 - speed_mps / c);

    assert!(
        (f_app - expected_app).abs() < 15.0,
        "approaching Doppler mismatch: measured={f_app:.1} Hz, expected={expected_app:.1} Hz"
    );
    assert!(
        (f_rec - expected_rec).abs() < 15.0,
        "receding Doppler mismatch: measured={f_rec:.1} Hz, expected={expected_rec:.1} Hz"
    );
    assert!(f_app > f_src + 70.0 && f_rec < f_src - 70.0);

    // Also verify relative receding Doppler works cleanly when apply_propagation_delay: false.
    let mut receding_zero_lat = AtmosphericPropagation::new(
        AtmosphericPropagationConfig {
            apply_propagation_delay: false,
            max_distance_m: 120.0,
        },
        AtmosphericPropagationParams {
            distance_m: 20.0,
            source_height_m: 0.0,
            listener_height_m: 0.0,
            temp_c,
            ..Default::default()
        },
    )
    .unwrap();
    receding_zero_lat
        .prepare(&prep(sr, "dop_rec_z", 3, 0))
        .unwrap();
    let mut out_rec_z = vec![0.0f32; total_samples];
    let mut pos = 0;
    while pos < total_samples {
        let len = (total_samples - pos).min(DEFAULT_BLOCK_SIZE);
        let t_mid = ((pos + len / 2) as f64) / sr.as_f64();
        receding_zero_lat
            .set_param_by_id(dist_id, 20.0 + speed_mps * t_mid)
            .unwrap();
        let in_s = [AudioSlice::Mono(&sine[pos..pos + len])];
        let mut out_s = [AudioSliceMut::Mono(&mut out_rec_z[pos..pos + len])];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: len,
            sample_cursor: pos as u64,
            audio_in: &in_s,
            audio_out: &mut out_s,
            control_in: &[],
            control_out: &mut [],
            events: &[],
        };
        receding_zero_lat.process(&mut ctx).unwrap();
        pos += len;
    }
    let f_rec_z = estimate_freq_zero_crossings(&out_rec_z[8000..18000], sr);
    assert!(
        (f_rec_z - expected_rec).abs() < 15.0,
        "zero-latency relative receding Doppler mismatch: measured={f_rec_z:.1} Hz, expected={expected_rec:.1} Hz"
    );
}

#[test]
fn atmospheric_propagation_zero_latency_mode_and_porous_ground_reflection() {
    let sr = SampleRate::HZ_48000;
    let d = 15.0;
    let h_s = 3.0;
    let h_r = 3.0;
    let temp_c = 20.0;
    let c = speed_of_sound_mps(temp_c);
    let r1 = hypot(d, h_r - h_s);
    let r2 = hypot(d, h_r + h_s);
    let expected_bounce_samples = ((r2 - r1) / c) * sr.as_f64();

    // 1. apply_propagation_delay: false keeps direct impulse at t = 0 while reporting exact
    //    physical_arrival_delay_s() and producing the delayed ground bounce at (r2 - r1)/c.
    let mut hard_ground = AtmosphericPropagation::new(
        AtmosphericPropagationConfig {
            apply_propagation_delay: false,
            max_distance_m: 200.0,
        },
        AtmosphericPropagationParams {
            distance_m: d,
            source_height_m: h_s,
            listener_height_m: h_r,
            ground_flow_resistivity: 50000.0, // asphalt / concrete
            temp_c,
            humidity_pct: 50.0,
            pressure_kpa: 101.325,
        },
    )
    .unwrap();
    hard_ground.prepare(&prep(sr, "hard_g", 1, 0)).unwrap();

    let expected_phys_delay = compute_arrival_delay_s(d, h_s, h_r, temp_c);
    assert!((hard_ground.physical_arrival_delay_s() - expected_phys_delay).abs() < 1.0e-12);

    let mut soft_ground = AtmosphericPropagation::new(
        AtmosphericPropagationConfig {
            apply_propagation_delay: false,
            max_distance_m: 200.0,
        },
        AtmosphericPropagationParams {
            distance_m: d,
            source_height_m: h_s,
            listener_height_m: h_r,
            ground_flow_resistivity: 15.0, // soft snow / forest floor
            temp_c,
            humidity_pct: 50.0,
            pressure_kpa: 101.325,
        },
    )
    .unwrap();
    soft_ground.prepare(&prep(sr, "soft_g", 1, 0)).unwrap();

    let mut no_ground = AtmosphericPropagation::new(
        AtmosphericPropagationConfig {
            apply_propagation_delay: false,
            max_distance_m: 200.0,
        },
        AtmosphericPropagationParams {
            distance_m: d,
            source_height_m: 0.0,
            listener_height_m: 0.0,
            ground_flow_resistivity: 200.0,
            temp_c,
            humidity_pct: 50.0,
            pressure_kpa: 101.325,
        },
    )
    .unwrap();
    no_ground.prepare(&prep(sr, "no_g", 1, 0)).unwrap();

    let mut imp = vec![0.0f32; 512];
    imp[0] = 100.0;
    let out_hard = render_mono(&mut hard_ground, sr, &imp);
    let out_soft = render_mono(&mut soft_ground, sr, &imp);
    let out_none = render_mono(&mut no_ground, sr, &imp);

    // Direct peak is strictly at sample 0 (zero-latency game asset start!).
    let (direct_idx, direct_val) = out_hard[..32]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
        .unwrap();
    assert_eq!(
        direct_idx, 0,
        "apply_propagation_delay: false must place direct impulse peak at t = 0"
    );
    assert!(direct_val.abs() > 1.0);

    // Ground bounce arrives at (r2 - r1) / c samples after direct arrival.
    let bounce_start = (expected_bounce_samples as usize).saturating_sub(10);
    let bounce_end = (expected_bounce_samples as usize + 12).min(out_hard.len());
    let (bounce_rel_idx, bounce_hard_peak) = out_hard[bounce_start..bounce_end]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
        .unwrap();
    let bounce_idx = bounce_start + bounce_rel_idx;
    assert!(
        ((bounce_idx as f64) - expected_bounce_samples).abs() <= 2.5,
        "ground bounce delay mismatch: measured={bounce_idx}, expected={expected_bounce_samples:.1}"
    );
    assert!(
        bounce_hard_peak.abs() > 2.0,
        "expected strong hard-ground reflection tap, got {bounce_hard_peak}"
    );

    // Soft porous ground absorbs significantly more reflection energy than asphalt,
    // and h_s=0 / h_r=0 produces no ground-bounce spike at that delay.
    let bounce_energy_hard = rms(&out_hard[bounce_start..bounce_end]);
    let bounce_energy_soft = rms(&out_soft[bounce_start..bounce_end]);
    let bounce_energy_none = rms(&out_none[bounce_start..bounce_end]);
    assert!(
        bounce_energy_hard > bounce_energy_soft * 1.5,
        "hard ground must reflect more energy than porous ground: hard={bounce_energy_hard}, soft={bounce_energy_soft}"
    );
    assert!(
        bounce_energy_none < bounce_energy_hard * 0.05,
        "zero-height source/listener should not emit a ground-bounce tap"
    );
}

// ============================================================================
// 2. AcousticSpace Passivity, Monotonic Decay & Stereo Decorrelation
// ============================================================================

#[test]
fn acoustic_space_60s_passivity_and_monotonic_decay_both_modes() {
    let sr = SampleRate::HZ_48000;
    let total_seconds = 60usize;
    let samples_per_sec = sr.as_u32() as usize;
    let total_frames = total_seconds * samples_per_sec;

    let cases = [
        (
            "indoor_default",
            AcousticSpaceConfig {
                space_mode: SpaceMode::IndoorShoebox,
                room_dimensions_m: [10.0, 7.5, 3.8],
                terrain_preset: TerrainPreset::OpenValley,
            },
            AcousticSpaceParams {
                wall_absorption: 0.25,
                rt60_s: 1.5,
                early_mix: 0.4,
                wet_mix: 1.0,
            },
        ),
        (
            "indoor_long_rt60_low_abs",
            AcousticSpaceConfig {
                space_mode: SpaceMode::IndoorShoebox,
                room_dimensions_m: [40.0, 28.0, 14.0],
                terrain_preset: TerrainPreset::OpenValley,
            },
            AcousticSpaceParams {
                wall_absorption: 0.01,
                rt60_s: 20.0,
                early_mix: 0.2,
                wet_mix: 1.0,
            },
        ),
        (
            "outdoor_open_valley",
            AcousticSpaceConfig {
                space_mode: SpaceMode::OutdoorTerrain,
                room_dimensions_m: [8.0, 6.0, 3.2],
                terrain_preset: TerrainPreset::OpenValley,
            },
            AcousticSpaceParams {
                wall_absorption: 0.25,
                rt60_s: 1.8,
                early_mix: 0.4,
                wet_mix: 1.0,
            },
        ),
        (
            "outdoor_mountain_long",
            AcousticSpaceConfig {
                space_mode: SpaceMode::OutdoorTerrain,
                room_dimensions_m: [8.0, 6.0, 3.2],
                terrain_preset: TerrainPreset::Mountain,
            },
            AcousticSpaceParams {
                wall_absorption: 0.01,
                rt60_s: 15.0,
                early_mix: 0.35,
                wet_mix: 1.0,
            },
        ),
    ];

    let mut in_block_l = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut in_block_r = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut out_block_l = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut out_block_r = [0.0f32; DEFAULT_BLOCK_SIZE];

    for (label, cfg, params) in cases {
        let mut node = AcousticSpace::new(cfg, params.clone()).unwrap();
        node.prepare(&prep(sr, label, 42019, 0)).unwrap();

        let mut rng = NodeRng::for_node(999, label, 0);
        let mut sec_rms = vec![0.0f64; total_seconds];
        let mut max_abs = 0.0f64;

        let mut pos = 0usize;
        while pos < total_frames {
            let len = (total_frames - pos).min(DEFAULT_BLOCK_SIZE);
            // Excite with 0.1 s bounded stereo burst + impulse at t = 0, then silence for 59.9 s.
            for i in 0..len {
                let sample_idx = pos + i;
                if sample_idx == 0 {
                    in_block_l[i] = 10.0;
                    in_block_r[i] = 10.0;
                } else if sample_idx < samples_per_sec / 10 {
                    let v = (rng.next_bipolar_f64() * 2.0) as f32;
                    in_block_l[i] = v;
                    in_block_r[i] = v;
                } else {
                    in_block_l[i] = 0.0;
                    in_block_r[i] = 0.0;
                }
            }

            let in_s = [AudioSlice::Stereo(&in_block_l[..len], &in_block_r[..len])];
            let mut out_s = [AudioSliceMut::Stereo(
                &mut out_block_l[..len],
                &mut out_block_r[..len],
            )];
            let mut ctx = ProcessContext {
                sample_rate: sr,
                block_frames: len,
                sample_cursor: pos as u64,
                audio_in: &in_s,
                audio_out: &mut out_s,
                control_in: &[],
                control_out: &mut [],
                events: &[],
            };
            node.process(&mut ctx).unwrap();

            for i in 0..len {
                let l = out_block_l[i] as f64;
                let r = out_block_r[i] as f64;
                assert!(l.is_finite() && r.is_finite(), "{label}: non-finite output");
                let a = l.abs().max(r.abs());
                if a > max_abs {
                    max_abs = a;
                }
                let sec = (pos + i) / samples_per_sec;
                sec_rms[sec] += 0.5 * (l * l + r * r);
            }
            pos += len;
        }

        for e in &mut sec_rms {
            *e = sqrt(*e / (samples_per_sec as f64));
        }

        // Strict passivity: output remains well-bounded and never runs away.
        assert!(
            max_abs < 50.0,
            "{label}: runaway peak amplitude detected: {max_abs}"
        );
        assert!(
            sec_rms[0] > 0.01,
            "{label}: expected non-silent initial response, got {}",
            sec_rms[0]
        );

        // Monotonic decay over 5-second windows from t = 1s to t = 60s.
        let mut prev_win = sec_rms[1];
        for win_start in (5..total_seconds).step_by(5) {
            let win_rms = sec_rms[win_start];
            assert!(
                win_rms <= prev_win * 1.01 + 1.0e-12,
                "{label}: non-monotonic energy at t={win_start}s: {win_rms} > {prev_win}"
            );
            prev_win = win_rms;
        }

        // At 60 s, even for rt60_s = 20 s (3 * RT60 = -180 dB), final energy must be far below start.
        assert!(
            sec_rms[total_seconds - 1] < sec_rms[0] * 1.0e-4,
            "{label}: tail did not decay sufficiently over 60s: start={}, end={}",
            sec_rms[0],
            sec_rms[total_seconds - 1]
        );
    }
}

#[test]
fn acoustic_space_stereo_decorrelation_and_parameter_laws() {
    let sr = SampleRate::HZ_48000;
    let n = 16_384;

    // Identical dual-mono noise burst input to prove genuine L != R stereo decorrelation.
    let mut rng = NodeRng::for_node(1234, "mono_burst", 0);
    let mut mono = vec![0.0f32; n];
    for s in &mut mono[..1024] {
        *s = rng.next_bipolar_f64() as f32;
    }

    let configs = [
        (
            "indoor",
            AcousticSpaceConfig {
                space_mode: SpaceMode::IndoorShoebox,
                room_dimensions_m: [10.0, 7.0, 3.5],
                terrain_preset: TerrainPreset::OpenValley,
            },
        ),
        (
            "open_valley",
            AcousticSpaceConfig {
                space_mode: SpaceMode::OutdoorTerrain,
                room_dimensions_m: [8.0, 6.0, 3.2],
                terrain_preset: TerrainPreset::OpenValley,
            },
        ),
        (
            "forest",
            AcousticSpaceConfig {
                space_mode: SpaceMode::OutdoorTerrain,
                room_dimensions_m: [8.0, 6.0, 3.2],
                terrain_preset: TerrainPreset::Forest,
            },
        ),
        (
            "urban_canyon",
            AcousticSpaceConfig {
                space_mode: SpaceMode::OutdoorTerrain,
                room_dimensions_m: [8.0, 6.0, 3.2],
                terrain_preset: TerrainPreset::UrbanCanyon,
            },
        ),
        (
            "mountain",
            AcousticSpaceConfig {
                space_mode: SpaceMode::OutdoorTerrain,
                room_dimensions_m: [8.0, 6.0, 3.2],
                terrain_preset: TerrainPreset::Mountain,
            },
        ),
    ];

    for (label, cfg) in configs {
        let mut space = AcousticSpace::new(cfg, AcousticSpaceParams::default()).unwrap();
        space.prepare(&prep(sr, label, 42, 0)).unwrap();
        let (out_l, out_r) = render_stereo(&mut space, sr, &mono, &mono);

        let mut dot = 0.0;
        let mut el = 0.0;
        let mut er = 0.0;
        let mut diff_e = 0.0;
        for (&l, &r) in out_l.iter().zip(out_r.iter()) {
            let lf = l as f64;
            let rf = r as f64;
            dot += lf * rf;
            el += lf * lf;
            er += rf * rf;
            diff_e += (lf - rf) * (lf - rf);
        }
        assert!(el > 1.0e-4 && er > 1.0e-4, "{label}: silent stereo output");
        let corr = (dot / sqrt(el * er)).abs();
        assert!(
            corr < 0.75 && diff_e > 0.1 * (el + er),
            "{label}: insufficient stereo decorrelation (corr={corr:.3}, diff_ratio={:.3})",
            diff_e / (el + er)
        );
    }

    // Verify wet_mix = 0.0 is exact dry bypass.
    let mut bypass = AcousticSpace::new(
        AcousticSpaceConfig::default(),
        AcousticSpaceParams {
            wet_mix: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    bypass.prepare(&prep(sr, "bypass", 1, 0)).unwrap();
    let (bl, br) = render_stereo(&mut bypass, sr, &mono[..512], &mono[..512]);
    for i in 0..512 {
        assert!((bl[i] - mono[i]).abs() < 1.0e-6);
        assert!((br[i] - mono[i]).abs() < 1.0e-6);
    }

    // Verify higher wall_absorption darkens high-frequency tail energy relative to low-frequency.
    let mut bright = AcousticSpace::new(
        AcousticSpaceConfig::default(),
        AcousticSpaceParams {
            wall_absorption: 0.05,
            rt60_s: 1.5,
            early_mix: 0.2,
            wet_mix: 1.0,
        },
    )
    .unwrap();
    let mut dark = AcousticSpace::new(
        AcousticSpaceConfig::default(),
        AcousticSpaceParams {
            wall_absorption: 0.90,
            rt60_s: 1.5,
            early_mix: 0.2,
            wet_mix: 1.0,
        },
    )
    .unwrap();
    bright.prepare(&prep(sr, "bright", 5, 0)).unwrap();
    dark.prepare(&prep(sr, "dark", 5, 0)).unwrap();
    let (bright_l, _) = render_stereo(&mut bright, sr, &mono, &mono);
    let (dark_l, _) = render_stereo(&mut dark, sr, &mono, &mono);

    let hf_ratio = |sig: &[f32]| {
        let spec = power_spectrum(&sig[4096..12288]);
        let bin_hz = sr.as_f64() / 8192.0;
        let mut lo = 0.0;
        let mut hi = 0.0;
        for (k, &p) in spec.iter().enumerate() {
            let f = (k as f64) * bin_hz;
            if (100.0..=800.0).contains(&f) {
                lo += p;
            } else if (4000.0..=14000.0).contains(&f) {
                hi += p;
            }
        }
        hi / lo.max(1.0e-30)
    };
    assert!(
        hf_ratio(&dark_l) < hf_ratio(&bright_l) * 0.5,
        "higher wall_absorption must darken HF tail: dark={}, bright={}",
        hf_ratio(&dark_l),
        hf_ratio(&bright_l)
    );

    // Verify rt60_s scales tail decay time (3.0 s has much stronger late energy than 0.3 s).
    let mut short_rt = AcousticSpace::new(
        AcousticSpaceConfig::default(),
        AcousticSpaceParams {
            wall_absorption: 0.25,
            rt60_s: 0.3,
            early_mix: 0.2,
            wet_mix: 1.0,
        },
    )
    .unwrap();
    let mut long_rt = AcousticSpace::new(
        AcousticSpaceConfig::default(),
        AcousticSpaceParams {
            wall_absorption: 0.25,
            rt60_s: 3.0,
            early_mix: 0.2,
            wet_mix: 1.0,
        },
    )
    .unwrap();
    short_rt.prepare(&prep(sr, "rt_s", 6, 0)).unwrap();
    long_rt.prepare(&prep(sr, "rt_l", 6, 0)).unwrap();
    let mut long_in = vec![0.0f32; 48_000];
    long_in[..512].copy_from_slice(&mono[..512]);
    let (short_l, _) = render_stereo(&mut short_rt, sr, &long_in, &long_in);
    let (long_l, _) = render_stereo(&mut long_rt, sr, &long_in, &long_in);
    assert!(
        rms(&long_l[24_000..]) > rms(&short_l[24_000..]) * 5.0,
        "longer rt60_s must sustain strictly higher late tail energy"
    );
}

// ============================================================================
// 3. SpatialPanner Equal-Power Pan, Woodworth ITD, ILD Shadow & Width
// ============================================================================

#[test]
fn spatial_panner_center_equal_power_and_plus90_woodworth_itd() {
    let sr = SampleRate::HZ_48000;

    // 1. Center (0 deg): exact -3.01 dB equal-power L == R for both enable_itd = true & false.
    for enable_itd in [true, false] {
        let mut panner = SpatialPanner::new(
            SpatialPannerConfig { enable_itd },
            SpatialPannerParams {
                azimuth_deg: 0.0,
                width: 1.0,
            },
        )
        .unwrap();
        panner.prepare(&prep(sr, "pan_c", 1, 0)).unwrap();

        let inp: Vec<f32> = (0..256)
            .map(|i| sin(TAU * 1000.0 * (i as f64) / sr.as_f64()) as f32)
            .collect();
        let (l, r) = render_mono_to_stereo(&mut panner, sr, &inp);

        for i in 0..256 {
            assert_eq!(l[i], r[i], "center 0 deg must be bit-identical L == R");
            let expected = (inp[i] as f64) * FRAC_1_SQRT_2;
            assert!(
                ((l[i] as f64) - expected).abs() < 1.0e-5,
                "center 0 deg must equal -3.01 dB equal-power gain"
            );
        }
        let gain_db = lin_to_db(rms(&l) / rms(&inp));
        assert!(
            (gain_db - (-3.0103)).abs() < 0.01,
            "center gain dB mismatch: {gain_db}"
        );
    }

    // 2. +90 deg with enable_itd: true puts dominant energy on right & delays left ear by ~0.65 ms.
    let mut pan_right = SpatialPanner::new(
        SpatialPannerConfig { enable_itd: true },
        SpatialPannerParams {
            azimuth_deg: 90.0,
            width: 1.0,
        },
    )
    .unwrap();
    pan_right.prepare(&prep(sr, "pan_r", 1, 0)).unwrap();

    let mut imp = vec![0.0f32; 256];
    let fire_idx = 16;
    imp[fire_idx] = 10.0;
    let (rl, rr) = render_mono_to_stereo(&mut pan_right, sr, &imp);

    let (peak_l_idx, peak_l_val) = rl
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
        .unwrap();
    let (peak_r_idx, peak_r_val) = rr
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
        .unwrap();

    assert_eq!(
        peak_r_idx, fire_idx,
        "ipsilateral right ear should have zero ITD delay"
    );
    let itd_samples = (peak_l_idx as f64) - (peak_r_idx as f64);
    let itd_ms = (itd_samples / sr.as_f64()) * 1000.0;
    assert!(
        (0.60..=0.70).contains(&itd_ms),
        "expected Woodworth ITD ~0.65 ms at +90 deg, got {itd_ms:.4} ms ({itd_samples} samples)"
    );
    assert!(
        peak_r_val.abs() > peak_l_val.abs() * 5.0 && rms(&rr) > rms(&rl) * 5.0,
        "expected dominant right-ear energy at +90 deg: peak_r={peak_r_val}, peak_l={peak_l_val}"
    );

    // 3. Mirror symmetry at -90 deg: L and R swap cleanly!
    let mut pan_left = SpatialPanner::new(
        SpatialPannerConfig { enable_itd: true },
        SpatialPannerParams {
            azimuth_deg: -90.0,
            width: 1.0,
        },
    )
    .unwrap();
    pan_left.prepare(&prep(sr, "pan_l", 1, 0)).unwrap();
    let (ll, lr) = render_mono_to_stereo(&mut pan_left, sr, &imp);
    for i in 0..imp.len() {
        assert!((ll[i] - rr[i]).abs() < 1.0e-5, "-90/+90 mirror mismatch L");
        assert!((lr[i] - rl[i]).abs() < 1.0e-5, "-90/+90 mirror mismatch R");
    }

    // 4. Verify contralateral ILD high-shelf shadow attenuates 8 kHz more than 200 Hz on left ear at +90 deg.
    let tone = |freq_hz: f64| -> Vec<f32> {
        (0..4096)
            .map(|i| sin(TAU * freq_hz * (i as f64) / sr.as_f64()) as f32)
            .collect()
    };
    pan_right.reset();
    let (lo_l, lo_r) = render_mono_to_stereo(&mut pan_right, sr, &tone(200.0));
    pan_right.reset();
    let (hi_l, hi_r) = render_mono_to_stereo(&mut pan_right, sr, &tone(8000.0));
    let ratio_lo = rms(&lo_l[1024..]) / rms(&lo_r[1024..]);
    let ratio_hi = rms(&hi_l[1024..]) / rms(&hi_r[1024..]);
    assert!(
        ratio_hi < ratio_lo * 0.65,
        "contralateral high-shelf ILD shadow must attenuate 8 kHz more than 200 Hz: ratio_lo={ratio_lo:.3}, ratio_hi={ratio_hi:.3}"
    );

    // 5. enable_itd: false at +90 deg -> pure equal-power hard right (L == 0, R == in).
    let mut pan_no_itd = SpatialPanner::new(
        SpatialPannerConfig { enable_itd: false },
        SpatialPannerParams {
            azimuth_deg: 90.0,
            width: 1.0,
        },
    )
    .unwrap();
    pan_no_itd.prepare(&prep(sr, "pan_no_itd", 1, 0)).unwrap();
    let (nl, nr) = render_mono_to_stereo(&mut pan_no_itd, sr, &imp);
    assert!(rms(&nl) < 1.0e-6);
    assert!((nr[fire_idx] - imp[fire_idx]).abs() < 1.0e-5);

    // 6. Mid/Side width control: width = 0.0 -> mono (L == R), width = 2.0 -> wider side than 1.0.
    let mut pan_mono = SpatialPanner::new(
        SpatialPannerConfig { enable_itd: true },
        SpatialPannerParams {
            azimuth_deg: 60.0,
            width: 0.0,
        },
    )
    .unwrap();
    let mut pan_nom = SpatialPanner::new(
        SpatialPannerConfig { enable_itd: true },
        SpatialPannerParams {
            azimuth_deg: 60.0,
            width: 1.0,
        },
    )
    .unwrap();
    let mut pan_wide = SpatialPanner::new(
        SpatialPannerConfig { enable_itd: true },
        SpatialPannerParams {
            azimuth_deg: 60.0,
            width: 2.0,
        },
    )
    .unwrap();
    pan_mono.prepare(&prep(sr, "pm", 1, 0)).unwrap();
    pan_nom.prepare(&prep(sr, "pn", 1, 0)).unwrap();
    pan_wide.prepare(&prep(sr, "pw", 1, 0)).unwrap();

    let s = tone(500.0);
    let (ml, mr) = render_mono_to_stereo(&mut pan_mono, sr, &s[..512]);
    for i in 0..512 {
        assert!(
            (ml[i] - mr[i]).abs() < 1.0e-6,
            "width = 0 must collapse to mono"
        );
    }
    let (nom_l, nom_r) = render_mono_to_stereo(&mut pan_nom, sr, &s[..512]);
    let (wide_l, wide_r) = render_mono_to_stereo(&mut pan_wide, sr, &s[..512]);
    let side_rms = |a: &[f32], b: &[f32]| -> f64 {
        let sum: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = 0.5 * ((x as f64) - (y as f64));
                d * d
            })
            .sum();
        sqrt(sum / (a.len() as f64))
    };
    let side_nom = side_rms(&nom_l, &nom_r);
    let side_wide = side_rms(&wide_l, &wide_r);
    assert!(
        (side_wide / side_nom - 2.0).abs() < 0.01,
        "width = 2.0 should double side energy: nom={side_nom}, wide={side_wide}"
    );
}

// ============================================================================
// 4. Determinism, Config Validation & Extreme-Param Stability Sweeps
// ============================================================================

#[test]
fn determinism_and_reset_bit_identity_all_phase2_nodes() {
    let sr = SampleRate::HZ_48000;
    let mut rng = NodeRng::for_node(888, "det_in", 0);
    let mono: Vec<f32> = (0..1024).map(|_| rng.next_bipolar_f64() as f32).collect();

    // AtmosphericPropagation
    let mut p1 = AtmosphericPropagation::new(
        AtmosphericPropagationConfig {
            apply_propagation_delay: true,
            max_distance_m: 300.0,
        },
        AtmosphericPropagationParams::default(),
    )
    .unwrap();
    let mut p2 = p1.clone();
    p1.prepare(&prep(sr, "p", 77, 3)).unwrap();
    p2.prepare(&prep(sr, "p", 77, 3)).unwrap();
    let a1 = render_mono(&mut p1, sr, &mono);
    let a2 = render_mono(&mut p2, sr, &mono);
    assert_eq!(a1, a2);
    p1.reset();
    let a3 = render_mono(&mut p1, sr, &mono);
    assert_eq!(a1, a3);

    // AcousticSpace (both modes)
    for mode in [SpaceMode::IndoorShoebox, SpaceMode::OutdoorTerrain] {
        let mut s1 = AcousticSpace::new(
            AcousticSpaceConfig {
                space_mode: mode,
                room_dimensions_m: [11.0, 8.0, 4.2],
                terrain_preset: TerrainPreset::UrbanCanyon,
            },
            AcousticSpaceParams::default(),
        )
        .unwrap();
        let mut s2 = s1.clone();
        s1.prepare(&prep(sr, "s", 77, 3)).unwrap();
        s2.prepare(&prep(sr, "s", 77, 3)).unwrap();
        let (l1, r1) = render_stereo(&mut s1, sr, &mono, &mono);
        let (l2, r2) = render_stereo(&mut s2, sr, &mono, &mono);
        assert_eq!(l1, l2);
        assert_eq!(r1, r2);
        s1.reset();
        let (l3, r3) = render_stereo(&mut s1, sr, &mono, &mono);
        assert_eq!(l1, l3);
        assert_eq!(r1, r3);
    }

    // SpatialPanner
    let mut sp1 = SpatialPanner::new(
        SpatialPannerConfig { enable_itd: true },
        SpatialPannerParams {
            azimuth_deg: -45.0,
            width: 1.35,
        },
    )
    .unwrap();
    let mut sp2 = sp1.clone();
    sp1.prepare(&prep(sr, "sp", 77, 3)).unwrap();
    sp2.prepare(&prep(sr, "sp", 77, 3)).unwrap();
    let (pl1, pr1) = render_mono_to_stereo(&mut sp1, sr, &mono);
    let (pl2, pr2) = render_mono_to_stereo(&mut sp2, sr, &mono);
    assert_eq!(pl1, pl2);
    assert_eq!(pr1, pr2);
    sp1.reset();
    let (pl3, pr3) = render_mono_to_stereo(&mut sp1, sr, &mono);
    assert_eq!(pl1, pl3);
    assert_eq!(pr1, pr3);
}

#[test]
fn extreme_parameter_stability_sweeps_and_config_validation() {
    let sr = SampleRate::HZ_48000;
    let hot: Vec<f32> = (0..512)
        .map(|i| if i % 2 == 0 { 5000.0 } else { -5000.0 })
        .collect();

    // Config validation rejects invalid bounds / NaN.
    assert!(matches!(
        AtmosphericPropagation::new(
            AtmosphericPropagationConfig {
                apply_propagation_delay: true,
                max_distance_m: 0.5,
            },
            Default::default(),
        ),
        Err(DspError::InvalidConfig(_))
    ));
    assert!(matches!(
        AtmosphericPropagation::new(
            AtmosphericPropagationConfig {
                apply_propagation_delay: true,
                max_distance_m: 25000.0,
            },
            Default::default(),
        ),
        Err(DspError::InvalidConfig(_))
    ));
    assert!(matches!(
        AtmosphericPropagation::new(
            AtmosphericPropagationConfig {
                apply_propagation_delay: true,
                max_distance_m: f64::NAN,
            },
            Default::default(),
        ),
        Err(DspError::InvalidConfig(_))
    ));

    assert!(matches!(
        AcousticSpace::new(
            AcousticSpaceConfig {
                room_dimensions_m: [0.5, 6.0, 3.2],
                ..Default::default()
            },
            Default::default(),
        ),
        Err(DspError::InvalidConfig(_))
    ));
    assert!(matches!(
        AcousticSpace::new(
            AcousticSpaceConfig {
                room_dimensions_m: [8.0, 250.0, 3.2],
                ..Default::default()
            },
            Default::default(),
        ),
        Err(DspError::InvalidConfig(_))
    ));
    assert!(matches!(
        AcousticSpace::new(
            AcousticSpaceConfig {
                room_dimensions_m: [8.0, 6.0, f64::NAN],
                ..Default::default()
            },
            Default::default(),
        ),
        Err(DspError::InvalidConfig(_))
    ));

    // AtmosphericPropagation extreme sweep
    for apply_delay in [false, true] {
        for &d in &[0.1, 20000.0] {
            for &temp_c in &[-60.0, 60.0] {
                for &hum in &[0.0, 100.0] {
                    for &pres in &[50.0, 120.0] {
                        let mut p = AtmosphericPropagation::new(
                            AtmosphericPropagationConfig {
                                apply_propagation_delay: apply_delay,
                                max_distance_m: 200.0,
                            },
                            AtmosphericPropagationParams {
                                distance_m: d,
                                source_height_m: 0.0,
                                listener_height_m: 1000.0,
                                ground_flow_resistivity: 1.0,
                                temp_c,
                                humidity_pct: hum,
                                pressure_kpa: pres,
                            },
                        )
                        .unwrap();
                        p.prepare(&prep(sr, "pe", 1, 0)).unwrap();
                        let y = render_mono(&mut p, sr, &hot);
                        assert!(y.iter().all(|s| s.is_finite()));
                    }
                }
            }
        }
    }

    // AcousticSpace extreme sweep across both modes, all presets, min/max dims and params.
    for dims in [[1.0, 1.0, 1.0], [200.0, 200.0, 200.0]] {
        for &(abs, rt60, er, wet) in &[
            (0.01, 0.05, 0.0, 0.0),
            (0.99, 20.0, 1.0, 1.0),
            (0.01, 20.0, 0.5, 1.0),
        ] {
            let mut sp = AcousticSpace::new(
                AcousticSpaceConfig {
                    space_mode: SpaceMode::IndoorShoebox,
                    room_dimensions_m: dims,
                    terrain_preset: TerrainPreset::OpenValley,
                },
                AcousticSpaceParams {
                    wall_absorption: abs,
                    rt60_s: rt60,
                    early_mix: er,
                    wet_mix: wet,
                },
            )
            .unwrap();
            sp.prepare(&prep(sr, "se_in", 2, 0)).unwrap();
            let (l, r) = render_stereo(&mut sp, sr, &hot, &hot);
            assert!(l.iter().all(|s| s.is_finite()));
            assert!(r.iter().all(|s| s.is_finite()));
        }
    }
    for preset in [
        TerrainPreset::OpenValley,
        TerrainPreset::Forest,
        TerrainPreset::UrbanCanyon,
        TerrainPreset::Mountain,
    ] {
        for &(abs, rt60) in &[(0.01, 20.0), (0.99, 0.05)] {
            let mut sp = AcousticSpace::new(
                AcousticSpaceConfig {
                    space_mode: SpaceMode::OutdoorTerrain,
                    room_dimensions_m: [8.0, 6.0, 3.2],
                    terrain_preset: preset,
                },
                AcousticSpaceParams {
                    wall_absorption: abs,
                    rt60_s: rt60,
                    early_mix: 0.5,
                    wet_mix: 1.0,
                },
            )
            .unwrap();
            sp.prepare(&prep(sr, "se_out", 3, 0)).unwrap();
            let (l, r) = render_stereo(&mut sp, sr, &hot, &hot);
            assert!(l.iter().all(|s| s.is_finite()));
            assert!(r.iter().all(|s| s.is_finite()));
        }
    }

    // SpatialPanner extreme sweep
    for enable_itd in [false, true] {
        for &az in &[-180.0, -90.0, 0.0, 90.0, 180.0] {
            for &width in &[0.0, 1.0, 2.0] {
                let mut sp = SpatialPanner::new(
                    SpatialPannerConfig { enable_itd },
                    SpatialPannerParams {
                        azimuth_deg: az,
                        width,
                    },
                )
                .unwrap();
                sp.prepare(&prep(sr, "spe", 4, 0)).unwrap();
                let (l, r) = render_mono_to_stereo(&mut sp, sr, &hot);
                assert!(l.iter().all(|s| s.is_finite()));
                assert!(r.iter().all(|s| s.is_finite()));
            }
        }
    }
}

// ============================================================================
// 5. Minimal Serde Verification (snake_case TerrainPreset, PascalCase SpaceMode, defaults)
// ============================================================================

#[derive(Clone, Debug)]
enum TestVal {
    Bool(bool),
    F64(f64),
    Str(&'static str),
    Seq(Vec<f64>),
}

#[derive(Debug)]
struct TestErr(String);

impl fmt::Display for TestErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for TestErr {}
impl de::Error for TestErr {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

struct F64Seq(std::vec::IntoIter<f64>);
impl<'de> SeqAccess<'de> for F64Seq {
    type Error = TestErr;
    fn next_element_seed<T: de::DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, TestErr> {
        match self.0.next() {
            Some(v) => seed.deserialize(ValDe(TestVal::F64(v))).map(Some),
            None => Ok(None),
        }
    }
}

struct ValDe(TestVal);
impl<'de> Deserializer<'de> for ValDe {
    type Error = TestErr;
    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, TestErr> {
        match self.0 {
            TestVal::Bool(b) => visitor.visit_bool(b),
            TestVal::F64(v) => visitor.visit_f64(v),
            TestVal::Str(s) => visitor.visit_str(s),
            TestVal::Seq(v) => visitor.visit_seq(F64Seq(v.into_iter())),
        }
    }
    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, TestErr> {
        match self.0 {
            TestVal::Str(s) => visitor.visit_enum(s.into_deserializer()),
            _ => Err(TestErr(String::from("expected string enum variant"))),
        }
    }
    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf
        option unit unit_struct newtype_struct seq tuple tuple_struct map struct identifier ignored_any
    }
}

struct MapDe(Vec<(&'static str, TestVal)>);
struct MapAcc {
    iter: std::vec::IntoIter<(&'static str, TestVal)>,
    cur: Option<TestVal>,
}
impl<'de> MapAccess<'de> for MapAcc {
    type Error = TestErr;
    fn next_key_seed<K: de::DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, TestErr> {
        match self.iter.next() {
            Some((k, v)) => {
                self.cur = Some(v);
                seed.deserialize(ValDe(TestVal::Str(k))).map(Some)
            }
            None => Ok(None),
        }
    }
    fn next_value_seed<V: de::DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, TestErr> {
        seed.deserialize(ValDe(self.cur.take().unwrap()))
    }
}
impl<'de> Deserializer<'de> for MapDe {
    type Error = TestErr;
    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, TestErr> {
        visitor.visit_map(MapAcc {
            iter: self.0.into_iter(),
            cur: None,
        })
    }
    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf
        option unit unit_struct newtype_struct seq tuple tuple_struct map struct enum identifier ignored_any
    }
}

#[test]
fn serde_contracts_phase2_configs_and_params() {
    // Empty map uses Default::default().
    let p_cfg = AtmosphericPropagationConfig::deserialize(MapDe(vec![])).unwrap();
    assert_eq!(p_cfg, AtmosphericPropagationConfig::default());
    let p_par = AtmosphericPropagationParams::deserialize(MapDe(vec![])).unwrap();
    assert_eq!(p_par, AtmosphericPropagationParams::default());

    let p_cfg2 = AtmosphericPropagationConfig::deserialize(MapDe(vec![
        ("apply_propagation_delay", TestVal::Bool(true)),
        ("max_distance_m", TestVal::F64(600.0)),
    ]))
    .unwrap();
    assert!(p_cfg2.apply_propagation_delay);
    assert_eq!(p_cfg2.max_distance_m, 600.0);

    // AcousticSpace: SpaceMode PascalCase & TerrainPreset snake_case matching Section 5.1 patch.
    for (preset_str, expected) in [
        ("open_valley", TerrainPreset::OpenValley),
        ("forest", TerrainPreset::Forest),
        ("urban_canyon", TerrainPreset::UrbanCanyon),
        ("mountain", TerrainPreset::Mountain),
    ] {
        let cfg = AcousticSpaceConfig::deserialize(MapDe(vec![
            ("space_mode", TestVal::Str("OutdoorTerrain")),
            ("terrain_preset", TestVal::Str(preset_str)),
            ("room_dimensions_m", TestVal::Seq(vec![12.0, 9.0, 4.0])),
        ]))
        .unwrap();
        assert_eq!(cfg.space_mode, SpaceMode::OutdoorTerrain);
        assert_eq!(cfg.terrain_preset, expected);
        assert_eq!(cfg.room_dimensions_m, [12.0, 9.0, 4.0]);
    }
    // Reject PascalCase for TerrainPreset (must be snake_case).
    assert!(
        AcousticSpaceConfig::deserialize(MapDe(vec![(
            "terrain_preset",
            TestVal::Str("OpenValley"),
        )]))
        .is_err()
    );

    // SpatialPanner defaults and overrides.
    let sp_cfg =
        SpatialPannerConfig::deserialize(MapDe(vec![("enable_itd", TestVal::Bool(false))]))
            .unwrap();
    assert!(!sp_cfg.enable_itd);
    let sp_par = SpatialPannerParams::deserialize(MapDe(vec![
        ("azimuth_deg", TestVal::F64(-30.0)),
        ("width", TestVal::F64(1.5)),
    ]))
    .unwrap();
    assert_eq!(sp_par.azimuth_deg, -30.0);
    assert_eq!(sp_par.width, 1.5);
}

#[test]
fn outdoor_terrain_diffuse_tail_has_no_slap_comb_spike() {
    // Regression guard for Stage 2 allpass-diffused AcousticSpace:
    // OutdoorTerrain impulse response must smear early slap reflections into a smooth diffuse
    // wash rather than isolated delta clicks (crest factor of early wet tail stays bounded).
    let sr = SampleRate::HZ_48000;
    let mut space = AcousticSpace::new(
        AcousticSpaceConfig {
            space_mode: SpaceMode::OutdoorTerrain,
            terrain_preset: TerrainPreset::OpenValley,
            ..AcousticSpaceConfig::default()
        },
        AcousticSpaceParams {
            rt60_s: 1.5,
            early_mix: 0.45,
            wet_mix: 1.0,
            ..AcousticSpaceParams::default()
        },
    )
    .unwrap();
    space.prepare(&prep(sr, "outdoor_diff", 99, 0)).unwrap();

    let n = 48_000usize; // 1.0 s
    let mut imp = vec![0.0f32; n];
    imp[0] = 10.0;
    let (out_l, out_r) = render_stereo(&mut space, sr, &imp, &imp);

    // Measure diffuse tail density over 30..250 ms (samples 1440..12000):
    // Isolated discrete slap spikes have crest > 20; diffused allpass reflections stay well below 14.
    let seg = &out_l[1440..12_000];
    let peak = seg.iter().fold(0.0f64, |m, &x| m.max((x as f64).abs()));
    let rms = (seg.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (seg.len() as f64)).sqrt();
    assert!(rms > 1.0e-4, "expected audible outdoor early/late reflection tail");
    let crest = peak / rms;
    assert!(
        crest < 14.0,
        "OutdoorTerrain early reflection tail is too spiky/slappy (crest={crest:.2}, expected < 14.0)"
    );
    // Stereo channels must be genuinely decorrelated.
    let diff_e: f64 = out_l[1440..12_000]
        .iter()
        .zip(&out_r[1440..12_000])
        .map(|(&l, &r)| ((l - r) as f64).powi(2))
        .sum();
    assert!(diff_e > rms * rms * 100.0, "expected stereo decorrelation in outdoor space");
}
