//! Comprehensive Phase 3A verification suite for `physfx-physics`:
//! - Descriptor, port, `ParamMeta`, `param_id`/`set_param_by_id`, `PeriodicSource`, and strict
//!   `#[serde(default, deny_unknown_fields)]` contracts across all 3 new Phase 3A modules.
//! - Acoustic & physical invariants:
//!   1. `RotorBladeBank`: exact BPF spectral peak tracking (`blade_count * rpm / 60`), transonic
//!      advancing-tip HSI high-harmonic steepening, descent-coupled BVI impulsive slap increase
//!      (`descent_rate_mps > 0`), and `PeriodicSource::fundamental_period_s() == Some(60.0 / rpm)`.
//!   2. `TurbineSpool`: dual-spool N1/N2 BPF spectral peaks, supersonic `fan_tip_mach > 1.0`
//!      `1x N1` buzz-saw Multiple Pure Tones (MPTs) vs subsonic, observer directivity crossfade
//!      (`15 deg` intake vs `150 deg` aft exhaust), afterburner / surge / BBSAN behavior, and
//!      `PeriodicSource::fundamental_period_s() == Some(60.0 / n1_rpm)`.
//!   3. `MinnaertBubbleStream`: exact `minnaert_frequency_hz(1.0, 998.0, 0.0728, 0.0)` (~3.26–3.29 kHz),
//!      **Section 11 inverse-radius law** (doubling BOTH `radius_min_mm` and `radius_max_mm` with
//!      `flow_turbulence = 0.0` halves the measured spectral centroid), hydrostatic
//!      `submersion_depth_m` upward pitch shift, rising chirp, inverted radius bounds safety,
//!      and voice-pool saturation boundedness.
//! - Bit-identical determinism & `reset()` equivalence across all 3 Phase 3A nodes.
//! - Extreme-parameter stability sweep (zero NaN/Inf across min/max corners & 44.1k/48k/96k).

use physfx_core::math::{TAU, cos, sin, speed_of_sound_mps, sqrt};
use physfx_core::prelude::*;
use physfx_physics::engines::{
    N2_COMPRESSOR_BLADES, ROTOR_BLADE_BANK_PARAMS, RotorBladeBank, RotorBladeBankConfig,
    RotorBladeBankParams, TURBINE_SPOOL_PARAMS, TurbineSpool, TurbineSpoolConfig,
    TurbineSpoolParams,
};
use physfx_physics::fluids_wind_electric::{
    MINNAERT_BUBBLE_STREAM_PARAMS, MinnaertBubbleStream, MinnaertBubbleStreamConfig,
    MinnaertBubbleStreamParams, minnaert_frequency_hz,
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

fn band_energy_dft(samples: &[f32], sr: f64, f_min: f64, f_max: f64, bins: usize) -> f64 {
    let mut sum = 0.0f64;
    for i in 0..=bins {
        let f = f_min + (f_max - f_min) * (i as f64) / (bins as f64);
        let mag = dft_magnitude_at(samples, sr, f);
        sum += mag * mag;
    }
    sum
}

/// Deterministic iterative radix-2 Cooley-Tukey FFT (`samples.len()` must be power of two)
/// returning power-weighted spectral centroid in Hz over `(0, sr/2)`.
fn fft_spectral_centroid_hz(samples: &[f32], sr: f64) -> f64 {
    let n = samples.len();
    assert!(n.is_power_of_two() && n >= 64);

    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    let inv_n_minus_1 = 1.0 / ((n - 1) as f64);
    for (i, &s) in samples.iter().enumerate() {
        let w = 0.5 * (1.0 - cos(TAU * (i as f64) * inv_n_minus_1));
        re[i] = (s as f64) * w;
    }

    // Bit-reversal permutation.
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

    // Butterfly stages.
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
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for k in 1..(n / 2) {
        let p = re[k] * re[k] + im[k] * im[k];
        num += (k as f64) * bin_hz * p;
        den += p;
    }
    if den > 0.0 { num / den } else { 0.0 }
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
// 1. Phase 3A Descriptors, ParamMeta, PeriodicSource & Strict Serde Contracts
// ============================================================================

#[test]
fn phase3a_descriptors_ports_param_meta_and_periodic_contracts() {
    let descs = physfx_physics::descriptors();
    assert_eq!(descs.len(), 11);

    let d_rot = descs[8];
    assert_eq!(d_rot.type_name, "RotorBladeBank");
    assert_eq!(d_rot.category, NodeCategory::EnginesRotors);
    assert_eq!(d_rot.ports.len(), 1);
    assert_eq!(d_rot.ports[0].name, "out");
    assert_eq!(d_rot.ports[0].port_type, PortType::AudioMono);
    assert_eq!(d_rot.ports[0].direction, PortDirection::Output);
    assert_eq!(d_rot.ports[0].domain, SignalDomain::PressurePa);

    let d_turb = descs[9];
    assert_eq!(d_turb.type_name, "TurbineSpool");
    assert_eq!(d_turb.category, NodeCategory::EnginesRotors);
    assert_eq!(d_turb.ports.len(), 1);
    assert_eq!(d_turb.ports[0].name, "out");
    assert_eq!(d_turb.ports[0].port_type, PortType::AudioMono);
    assert_eq!(d_turb.ports[0].direction, PortDirection::Output);
    assert_eq!(d_turb.ports[0].domain, SignalDomain::PressurePa);

    let d_bub = descs[10];
    assert_eq!(d_bub.type_name, "MinnaertBubbleStream");
    assert_eq!(d_bub.category, NodeCategory::FluidsWindElectrical);
    assert_eq!(d_bub.ports.len(), 1);
    assert_eq!(d_bub.ports[0].name, "out");
    assert_eq!(d_bub.ports[0].port_type, PortType::AudioMono);
    assert_eq!(d_bub.ports[0].direction, PortDirection::Output);
    assert_eq!(d_bub.ports[0].domain, SignalDomain::PressurePa);

    fn verify_param_table<N: DspNode>(node: &mut N, table: &[physfx_physics::ParamMeta]) {
        for (idx, meta) in table.iter().enumerate() {
            assert_eq!(meta.id, idx);
            assert_eq!(node.param_id(meta.name), Some(idx));
            assert!(meta.min <= meta.default && meta.default <= meta.max);
            assert!(node.set_param_by_id(idx, meta.default).is_ok());
            assert!(node.set_param_by_id(idx, meta.min).is_ok());
            assert!(node.set_param_by_id(idx, meta.max).is_ok());
            assert!(node.set_param_by_id(idx, meta.min - 1.0).is_err());
            assert!(node.set_param_by_id(idx, meta.max + 1.0).is_err());
            assert!(node.set_param_by_id(idx, f64::NAN).is_err());
            assert!(node.set_param_by_id(idx, f64::INFINITY).is_err());
        }
        assert_eq!(node.param_id("nonexistent_param"), None);
        assert!(node.set_param_by_id(999, 0.0).is_err());
    }

    let mut rot = RotorBladeBank::new(
        RotorBladeBankConfig::default(),
        RotorBladeBankParams::default(),
    )
    .unwrap();
    verify_param_table(&mut rot, ROTOR_BLADE_BANK_PARAMS.as_slice());
    rot.set_param("rpm", 360.0).unwrap();
    let rot_p = rot
        .as_periodic()
        .expect("RotorBladeBank must implement PeriodicSource");
    assert!((rot_p.fundamental_period_s().unwrap() - 60.0 / 360.0).abs() < 1.0e-12);
    assert!((rot_p.fundamental_hz().unwrap() - 6.0).abs() < 1.0e-12);

    let mut turb =
        TurbineSpool::new(TurbineSpoolConfig::default(), TurbineSpoolParams::default()).unwrap();
    verify_param_table(&mut turb, TURBINE_SPOOL_PARAMS.as_slice());
    turb.set_param("n1_rpm", 4_200.0).unwrap();
    let turb_p = turb
        .as_periodic()
        .expect("TurbineSpool must implement PeriodicSource");
    assert!((turb_p.fundamental_period_s().unwrap() - 60.0 / 4_200.0).abs() < 1.0e-12);
    assert!((turb_p.fundamental_hz().unwrap() - 70.0).abs() < 1.0e-12);

    let mut bub = MinnaertBubbleStream::new(
        MinnaertBubbleStreamConfig::default(),
        MinnaertBubbleStreamParams::default(),
    )
    .unwrap();
    verify_param_table(&mut bub, MINNAERT_BUBBLE_STREAM_PARAMS.as_slice());
    assert!(bub.as_periodic().is_none());
}

#[test]
fn phase3a_serde_deny_unknown_fields_and_defaults() {
    use serde::Deserialize;
    use serde::de::value::{Error as DeError, MapDeserializer};

    // RotorBladeBank
    let rot_cfg = RotorBladeBankConfig::deserialize(MapDeserializer::<_, DeError>::new(
        [("blade_count", 6u64)].into_iter(),
    ))
    .unwrap();
    assert_eq!(rot_cfg.blade_count, 6);
    assert_eq!(rot_cfg.blade_radius_m, 5.5);
    assert!(
        RotorBladeBankConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("unknown_rotor_cfg", 1u64)].into_iter()
        ))
        .is_err()
    );
    let rot_p = RotorBladeBankParams::deserialize(MapDeserializer::<_, DeError>::new(
        [("rpm", 400.0f64), ("bvi_intensity", 0.7f64)].into_iter(),
    ))
    .unwrap();
    assert_eq!(rot_p.rpm, 400.0);
    assert_eq!(rot_p.bvi_intensity, 0.7);
    assert_eq!(rot_p.collective_pitch_deg, 9.0);
    assert!(
        RotorBladeBankParams::deserialize(MapDeserializer::<_, DeError>::new(
            [("unknown_rotor_p", 1.0f64)].into_iter()
        ))
        .is_err()
    );

    // TurbineSpool
    let turb_cfg = TurbineSpoolConfig::deserialize(MapDeserializer::<_, DeError>::new(
        [("fan_blades", 28u64)].into_iter(),
    ))
    .unwrap();
    assert_eq!(turb_cfg.fan_blades, 28);
    assert_eq!(turb_cfg.fan_radius_m, 0.85);
    assert!(
        TurbineSpoolConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("bad_turb_cfg", 1u64)].into_iter()
        ))
        .is_err()
    );
    let turb_p = TurbineSpoolParams::deserialize(MapDeserializer::<_, DeError>::new(
        [("n1_rpm", 4_800.0f64), ("afterburner_mix", 0.5f64)].into_iter(),
    ))
    .unwrap();
    assert_eq!(turb_p.n1_rpm, 4_800.0);
    assert_eq!(turb_p.afterburner_mix, 0.5);
    assert_eq!(turb_p.n2_rpm, 11_500.0);
    assert!(
        TurbineSpoolParams::deserialize(MapDeserializer::<_, DeError>::new(
            [("bad_turb_p", 1.0f64)].into_iter()
        ))
        .is_err()
    );

    // MinnaertBubbleStream
    let bub_cfg = MinnaertBubbleStreamConfig::deserialize(MapDeserializer::<_, DeError>::new(
        [("max_voices", 96u64)].into_iter(),
    ))
    .unwrap();
    assert_eq!(bub_cfg.max_voices, 96);
    assert_eq!(bub_cfg.fluid_density_kg_m3, 998.0);
    assert_eq!(bub_cfg.surface_tension, 0.0728);
    assert!(
        MinnaertBubbleStreamConfig::deserialize(MapDeserializer::<_, DeError>::new(
            [("bad_bub_cfg", 1u64)].into_iter()
        ))
        .is_err()
    );
    let bub_p = MinnaertBubbleStreamParams::deserialize(MapDeserializer::<_, DeError>::new(
        [("bubble_rate_hz", 120.0f64), ("chirp_rate", 0.4f64)].into_iter(),
    ))
    .unwrap();
    assert_eq!(bub_p.bubble_rate_hz, 120.0);
    assert_eq!(bub_p.chirp_rate, 0.4);
    assert_eq!(bub_p.radius_min_mm, 0.8);
    assert!(
        MinnaertBubbleStreamParams::deserialize(MapDeserializer::<_, DeError>::new(
            [("bad_bub_p", 1.0f64)].into_iter()
        ))
        .is_err()
    );
}

// ============================================================================
// 2. RotorBladeBank Acoustic Invariants (BPF, Transonic HSI, Descent BVI, Period)
// ============================================================================

#[test]
fn rotor_blade_bank_bpf_tracking_hsi_steepening_descent_bvi_and_period() {
    let sr = SampleRate::HZ_48000;
    let total = 48_000usize; // 1.0 s for fine low-frequency BPF resolution

    // 1. BPF tracking across blade counts & RPMs + exact helper equations
    let mut r_main = RotorBladeBank::new(
        RotorBladeBankConfig {
            blade_count: 4,
            blade_radius_m: 5.5,
        },
        RotorBladeBankParams {
            rpm: 450.0, // f_bpf = 4 * 450 / 60 = 30.0 Hz
            collective_pitch_deg: 10.0,
            airspeed_mps: 25.0,
            descent_rate_mps: 0.0,
            bvi_intensity: 0.0,
        },
    )
    .unwrap();
    assert!((r_main.bpf_hz() - 30.0).abs() < 1.0e-12);
    let expected_mtip = (TAU * 5.5 * 450.0 / 60.0 + 25.0) / speed_of_sound_mps(20.0);
    assert!((r_main.advancing_tip_mach() - expected_mtip).abs() < 1.0e-12);
    assert!(
        (r_main
            .as_periodic()
            .unwrap()
            .fundamental_period_s()
            .unwrap()
            - 60.0 / 450.0)
            .abs()
            < 1.0e-12
    );

    r_main.prepare(&prep_ctx(sr, "rotor_main")).unwrap();
    let out_main = render_source(&mut r_main, sr, total);
    let peak_main = dominant_freq_hz(&out_main[4_096..], sr.as_f64(), 12.0, 120.0, 220);
    assert!(
        (peak_main - 30.0).abs() < 2.0,
        "expected main rotor BPF peak near 30.0 Hz, got {peak_main:.2} Hz"
    );

    // Faster 6-blade tail rotor: f_bpf = 6 * 1200 / 60 = 120.0 Hz
    let mut r_tail = RotorBladeBank::new(
        RotorBladeBankConfig {
            blade_count: 6,
            blade_radius_m: 1.1,
        },
        RotorBladeBankParams {
            rpm: 1_200.0,
            collective_pitch_deg: 8.0,
            airspeed_mps: 20.0,
            descent_rate_mps: 0.0,
            bvi_intensity: 0.0,
        },
    )
    .unwrap();
    assert!((r_tail.bpf_hz() - 120.0).abs() < 1.0e-12);
    r_tail.prepare(&prep_ctx(sr, "rotor_tail")).unwrap();
    let out_tail = render_source(&mut r_tail, sr, total);
    let peak_tail = dominant_freq_hz(&out_tail[4_096..], sr.as_f64(), 60.0, 300.0, 240);
    assert!(
        (peak_tail - 120.0).abs() < 3.0,
        "expected tail rotor BPF peak near 120.0 Hz, got {peak_tail:.2} Hz"
    );

    // 2. Transonic advancing-tip HSI steepening: compare subsonic (m_tip ~ 0.56) vs
    //    transonic (m_tip ~ 0.94) at the SAME RPM & blade_count (identical BPF = 26.67 Hz).
    let mut r_sub = RotorBladeBank::new(
        RotorBladeBankConfig {
            blade_count: 4,
            blade_radius_m: 4.5,
        },
        RotorBladeBankParams {
            rpm: 400.0, // v_rot = 188.5 m/s -> m_tip = 0.55
            collective_pitch_deg: 8.0,
            airspeed_mps: 0.0,
            descent_rate_mps: 0.0,
            bvi_intensity: 0.0,
        },
    )
    .unwrap();
    let mut r_hsi = RotorBladeBank::new(
        RotorBladeBankConfig {
            blade_count: 4,
            blade_radius_m: 6.2,
        },
        RotorBladeBankParams {
            rpm: 400.0, // v_rot = 259.7 + 65 = 324.7 m/s -> m_tip = 0.946
            collective_pitch_deg: 8.0,
            airspeed_mps: 65.0,
            descent_rate_mps: 0.0,
            bvi_intensity: 0.0,
        },
    )
    .unwrap();
    assert!(r_sub.advancing_tip_mach() < 0.60);
    assert!(r_hsi.advancing_tip_mach() > 0.92);

    r_sub.prepare(&prep_ctx(sr, "rotor_sub")).unwrap();
    r_hsi.prepare(&prep_ctx(sr, "rotor_hsi")).unwrap();
    let out_sub = render_source(&mut r_sub, sr, total);
    let out_hsi = render_source(&mut r_hsi, sr, total);

    let bpf = r_sub.bpf_hz();
    let seg_sub = &out_sub[8_192..];
    let seg_hsi = &out_hsi[8_192..];
    let fund_sub = dft_magnitude_at(seg_sub, sr.as_f64(), bpf);
    let fund_hsi = dft_magnitude_at(seg_hsi, sr.as_f64(), bpf);
    let mut hi_sub = 0.0f64;
    let mut hi_hsi = 0.0f64;
    for h in 6..=18 {
        let fh = (h as f64) * bpf;
        let ms = dft_magnitude_at(seg_sub, sr.as_f64(), fh);
        let mh = dft_magnitude_at(seg_hsi, sr.as_f64(), fh);
        hi_sub += ms * ms;
        hi_hsi += mh * mh;
    }
    let ratio_sub = sqrt(hi_sub) / fund_sub.max(1.0e-12);
    let ratio_hsi = sqrt(hi_hsi) / fund_hsi.max(1.0e-12);
    assert!(
        ratio_hsi > ratio_sub * 2.5,
        "transonic HSI must strongly raise high BPF harmonics relative to fundamental: sub={ratio_sub:.3}, hsi={ratio_hsi:.3}"
    );
    // Negative HSI thickness trough should sharpen strongly relative to positive peak.
    let min_hsi = seg_hsi.iter().copied().fold(0.0f32, f32::min) as f64;
    let max_hsi = seg_hsi.iter().copied().fold(0.0f32, f32::max) as f64;
    assert!(
        -min_hsi > max_hsi * 1.15,
        "transonic HSI thickness peak should sharpen strongly negative: min={min_hsi:.2}, max={max_hsi:.2}"
    );

    // 3. Descent-coupled BVI impulsive slap: descent_rate_mps = 6.0 vs 0.0 vs climb (-8.0)
    let make_bvi = |descent: f64, intensity: f64| -> Vec<f32> {
        let mut node = RotorBladeBank::new(
            RotorBladeBankConfig::default(),
            RotorBladeBankParams {
                rpm: 360.0,
                collective_pitch_deg: 8.0,
                airspeed_mps: 30.0,
                descent_rate_mps: descent,
                bvi_intensity: intensity,
            },
        )
        .unwrap();
        node.prepare(&prep_ctx(sr, "rotor_bvi")).unwrap();
        render_source(&mut node, sr, total)
    };

    let out_level = make_bvi(0.0, 0.85);
    let out_climb = make_bvi(-8.0, 0.85);
    let out_descent = make_bvi(6.0, 0.85);
    let out_descent_muted = make_bvi(6.0, 0.0);

    let mid_hi_level = band_energy_dft(&out_level[8_192..], sr.as_f64(), 350.0, 3_500.0, 120);
    let mid_hi_climb = band_energy_dft(&out_climb[8_192..], sr.as_f64(), 350.0, 3_500.0, 120);
    let mid_hi_desc = band_energy_dft(&out_descent[8_192..], sr.as_f64(), 350.0, 3_500.0, 120);
    let mid_hi_muted = band_energy_dft(
        &out_descent_muted[8_192..],
        sr.as_f64(),
        350.0,
        3_500.0,
        120,
    );

    assert!(
        mid_hi_desc > mid_hi_level * 4.0,
        "descent BVI must strongly boost mid-high slap energy: desc={mid_hi_desc:.2}, level={mid_hi_level:.2}"
    );
    assert!(
        mid_hi_desc > mid_hi_climb * 4.0,
        "descent BVI must strongly exceed climb: desc={mid_hi_desc:.2}, climb={mid_hi_climb:.2}"
    );
    assert!(
        (mid_hi_muted - mid_hi_level).abs() / mid_hi_level.max(1.0e-6) < 0.05,
        "bvi_intensity=0.0 during descent should match level flight: muted={mid_hi_muted:.2}, level={mid_hi_level:.2}"
    );
    assert!(
        peak_abs(&out_descent[8_192..]) > peak_abs(&out_level[8_192..]) * 1.4,
        "descent BVI must increase impulsive peak amplitude"
    );
}

// ============================================================================
// 3. TurbineSpool Acoustic Invariants (N1/N2 BPF, Supersonic Buzz-Saw, Directivity)
// ============================================================================

#[test]
fn turbine_spool_dual_bpf_supersonic_buzzsaw_directivity_and_period() {
    let sr = SampleRate::HZ_48000;
    let total = 32_768usize;
    let start = 4_096usize;

    // 1. Dual-spool N1 & N2 BPF spectral peaks + exact helper & PeriodicSource
    let mut t_intake = TurbineSpool::new(
        TurbineSpoolConfig {
            fan_blades: 22,
            fan_radius_m: 0.72,
        },
        TurbineSpoolParams {
            n1_rpm: 3_000.0,  // f_n1_bpf = 22 * 50 = 1100 Hz, m_tip = 0.659 (subsonic)
            n2_rpm: 12_000.0, // f_n2_bpf = 29 * 200 = 5800 Hz
            exhaust_mach: 0.25,
            observer_angle_deg: 20.0,
            afterburner_mix: 0.0,
            surge_depth: 0.0,
        },
    )
    .unwrap();
    let expected_m_fan = (TAU * 0.72 * 3_000.0 / 60.0) / speed_of_sound_mps(20.0);
    assert!((t_intake.fan_tip_mach() - expected_m_fan).abs() < 1.0e-12);
    assert!((t_intake.n1_bpf_hz() - 1_100.0).abs() < 1.0e-12);
    assert!((t_intake.n2_bpf_hz() - (N2_COMPRESSOR_BLADES as f64) * 200.0).abs() < 1.0e-12);
    assert!(
        (t_intake
            .as_periodic()
            .unwrap()
            .fundamental_period_s()
            .unwrap()
            - 60.0 / 3_000.0)
            .abs()
            < 1.0e-12
    );

    t_intake.prepare(&prep_ctx(sr, "turb_dual_bpf")).unwrap();
    let out_dual = render_source(&mut t_intake, sr, total);
    let seg_dual = &out_dual[start..];

    let mag_n1 = dft_magnitude_at(seg_dual, sr.as_f64(), t_intake.n1_bpf_hz());
    let mag_n1_off = dft_magnitude_at(seg_dual, sr.as_f64(), t_intake.n1_bpf_hz() + 73.0);
    let mag_n2 = dft_magnitude_at(seg_dual, sr.as_f64(), t_intake.n2_bpf_hz());
    let mag_n2_off = dft_magnitude_at(seg_dual, sr.as_f64(), t_intake.n2_bpf_hz() + 73.0);

    assert!(
        mag_n1 > mag_n1_off * 15.0,
        "expected strong N1 BPF peak at 1100 Hz: peak={mag_n1:.2}, off={mag_n1_off:.2}"
    );
    assert!(
        mag_n2 > mag_n2_off * 10.0,
        "expected strong N2 BPF peak at 5800 Hz: peak={mag_n2:.2}, off={mag_n2_off:.2}"
    );

    // 2. Supersonic fan-tip buzz-saw MPTs (1x N1 shaft orders) vs subsonic at identical n1_rpm!
    let n1_test = 3_900.0; // f_shaft = 65.0 Hz, f_bpf = 22 * 65 = 1430 Hz
    let mut t_sub = TurbineSpool::new(
        TurbineSpoolConfig {
            fan_blades: 22,
            fan_radius_m: 0.70, // m_tip = 0.833 (strictly subsonic < 0.95)
        },
        TurbineSpoolParams {
            n1_rpm: n1_test,
            n2_rpm: 11_500.0,
            exhaust_mach: 0.35,
            observer_angle_deg: 25.0,
            afterburner_mix: 0.0,
            surge_depth: 0.0,
        },
    )
    .unwrap();
    let mut t_sup = TurbineSpool::new(
        TurbineSpoolConfig {
            fan_blades: 22,
            fan_radius_m: 0.98, // m_tip = 1.166 (supersonic > 1.05 -> full buzz-saw MPTs!)
        },
        TurbineSpoolParams {
            n1_rpm: n1_test,
            n2_rpm: 11_500.0,
            exhaust_mach: 0.35,
            observer_angle_deg: 25.0,
            afterburner_mix: 0.0,
            surge_depth: 0.0,
        },
    )
    .unwrap();
    assert!(t_sub.fan_tip_mach() < 0.90);
    assert!(t_sup.fan_tip_mach() > 1.10);

    t_sub.prepare(&prep_ctx(sr, "turb_sub")).unwrap();
    t_sup.prepare(&prep_ctx(sr, "turb_sup")).unwrap();
    let out_sub = render_source(&mut t_sub, sr, total);
    let out_sup = render_source(&mut t_sup, sr, total);

    let f_shaft = n1_test / 60.0;
    let mut mpt_sub = 0.0f64;
    let mut mpt_sup = 0.0f64;
    // Sum non-BPF 1x N1 shaft orders k = 2..=18
    for k in 2..=18 {
        let fk = (k as f64) * f_shaft;
        mpt_sub += dft_magnitude_at(&out_sub[start..], sr.as_f64(), fk);
        mpt_sup += dft_magnitude_at(&out_sup[start..], sr.as_f64(), fk);
    }
    assert!(
        mpt_sup > mpt_sub * 10.0,
        "supersonic fan_tip_mach > 1.0 must produce strong 1x N1 buzz-saw MPTs: sup={mpt_sup:.2}, sub={mpt_sub:.2}"
    );

    // 3. Observer directivity crossfade: 15 deg (intake) vs 150 deg (aft exhaust)
    let make_obs = |angle: f64| -> Vec<f32> {
        let mut node = TurbineSpool::new(
            TurbineSpoolConfig {
                fan_blades: 22,
                fan_radius_m: 0.92,
            },
            TurbineSpoolParams {
                n1_rpm: 4_000.0, // supersonic fan tip (~1.12), N1 BPF = 1466.7 Hz
                n2_rpm: 12_500.0,
                exhaust_mach: 1.25, // strong jet roar + BBSAN
                observer_angle_deg: angle,
                afterburner_mix: 0.35,
                surge_depth: 0.0,
            },
        )
        .unwrap();
        node.prepare(&prep_ctx(sr, "turb_obs")).unwrap();
        render_source(&mut node, sr, total)
    };

    let out_15 = make_obs(15.0);
    let out_150 = make_obs(150.0);
    let f_shaft_obs = 4_000.0 / 60.0;
    let f_bpf_obs = 22.0 * f_shaft_obs;

    // Tonal intake peak at N1 BPF + supersonic MPT shaft orders vs pure off-harmonic
    // broadband jet roar sampled strictly midway between shaft orders `(k + 0.5) * f_shaft`.
    let tonal_15 = dft_magnitude_at(&out_15[start..], sr.as_f64(), f_bpf_obs);
    let tonal_150 = dft_magnitude_at(&out_150[start..], sr.as_f64(), f_bpf_obs);
    let broadband_roar = |seg: &[f32]| -> f64 {
        let mut e = 0.0f64;
        for k in 1..=35 {
            let f_mid = ((k as f64) + 0.5) * f_shaft_obs;
            let m = dft_magnitude_at(seg, sr.as_f64(), f_mid);
            e += m * m;
        }
        sqrt(e)
    };
    let roar_15 = broadband_roar(&out_15[start..]);
    let roar_150 = broadband_roar(&out_150[start..]);

    assert!(
        tonal_15 > tonal_150 * 4.0,
        "15 deg intake must have much stronger tonal whine than 150 deg aft: 15={tonal_15:.2}, 150={tonal_150:.2}"
    );
    assert!(
        roar_150 > roar_15 * 4.0,
        "150 deg aft must have much stronger broadband jet roar than 15 deg intake: 150={roar_150:.2}, 15={roar_15:.2}"
    );
    let ratio_15 = tonal_15 / roar_15.max(1.0e-12);
    let ratio_150 = tonal_150 / roar_150.max(1.0e-12);
    assert!(
        ratio_15 > ratio_150 * 25.0,
        "tonal-to-roar balance must shift dramatically between 15 deg ({ratio_15:.3}) and 150 deg ({ratio_150:.3})"
    );

    // 4. Afterburner sub-bass roar & compressor surge modulation checks
    let mut t_no_ab = TurbineSpool::new(
        TurbineSpoolConfig::default(),
        TurbineSpoolParams {
            exhaust_mach: 1.1,
            observer_angle_deg: 160.0,
            afterburner_mix: 0.0,
            ..TurbineSpoolParams::default()
        },
    )
    .unwrap();
    let mut t_ab = TurbineSpool::new(
        TurbineSpoolConfig::default(),
        TurbineSpoolParams {
            exhaust_mach: 1.1,
            observer_angle_deg: 160.0,
            afterburner_mix: 1.0,
            ..TurbineSpoolParams::default()
        },
    )
    .unwrap();
    t_no_ab.prepare(&prep_ctx(sr, "turb_no_ab")).unwrap();
    t_ab.prepare(&prep_ctx(sr, "turb_ab")).unwrap();
    let out_no_ab = render_source(&mut t_no_ab, sr, total);
    let out_ab = render_source(&mut t_ab, sr, total);
    let sub_no_ab = band_energy_dft(&out_no_ab[start..], sr.as_f64(), 30.0, 160.0, 40);
    let sub_ab = band_energy_dft(&out_ab[start..], sr.as_f64(), 30.0, 160.0, 40);
    assert!(
        sub_ab > sub_no_ab * 2.5,
        "afterburner_mix=1.0 must strongly boost sub-bass combustion roar: ab={sub_ab:.2}, no_ab={sub_no_ab:.2}"
    );

    // Compressor surge introduces pronounced 4-9 Hz amplitude modulation & chugging vs steady spool.
    let mut t_steady = TurbineSpool::new(
        TurbineSpoolConfig::default(),
        TurbineSpoolParams {
            observer_angle_deg: 20.0,
            exhaust_mach: 0.25,
            surge_depth: 0.0,
            ..TurbineSpoolParams::default()
        },
    )
    .unwrap();
    let mut t_surge = TurbineSpool::new(
        TurbineSpoolConfig::default(),
        TurbineSpoolParams {
            observer_angle_deg: 20.0,
            exhaust_mach: 0.25,
            surge_depth: 0.9,
            ..TurbineSpoolParams::default()
        },
    )
    .unwrap();
    t_steady.prepare(&prep_ctx(sr, "turb_steady")).unwrap();
    t_surge.prepare(&prep_ctx(sr, "turb_surge")).unwrap();
    let out_steady = render_source(&mut t_steady, sr, 48_000);
    let out_surge = render_source(&mut t_surge, sr, 48_000);
    // Measure block-RMS variance across 20 ms windows to detect strong surge pulsing.
    let env_cv = |buf: &[f32]| -> f64 {
        let win = 960usize;
        let vals: Vec<f64> = buf.chunks_exact(win).map(rms).collect();
        let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
        let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (vals.len() as f64);
        sqrt(var) / mean.max(1.0e-12)
    };
    let cv_steady = env_cv(&out_steady[4_800..]);
    let cv_surge = env_cv(&out_surge[4_800..]);
    assert!(
        cv_surge > cv_steady * 3.0 + 0.15,
        "compressor surge must produce pronounced envelope modulation: surge_cv={cv_surge:.3}, steady_cv={cv_steady:.3}"
    );
}

#[test]
fn periodic_sources_wrap_phase_coherently_without_crossfade_comb_notch() {
    use physfx_core::math::FRAC_PI_2;

    let sr = SampleRate::HZ_48000;
    let xfade_len = 2_880usize; // 60 ms equal-power cosine crossfade

    let check_loop_coherence = |buf: &[f32], loop_len: usize, tone_hz: f64, label: &str| {
        assert!(buf.len() >= loop_len + xfade_len);
        // Apply equal-power cosine crossfade between tail [loop_len..loop_len+xfade] and head [0..xfade].
        let mut spliced = vec![0.0f32; xfade_len];
        for i in 0..xfade_len {
            let u = (i as f64) / (xfade_len as f64);
            let w_in = sin(FRAC_PI_2 * u);
            let w_out = cos(FRAC_PI_2 * u);
            spliced[i] = (w_in * (buf[i] as f64) + w_out * (buf[loop_len + i] as f64)) as f32;
        }
        let mag_dry = dft_magnitude_at(&buf[..xfade_len], sr.as_f64(), tone_hz);
        let mag_splice = dft_magnitude_at(&spliced, sr.as_f64(), tone_hz);
        let ratio = mag_splice / mag_dry.max(1.0e-12);
        // Phase-coherent equal-power splice yields ratio >= 1.0 (sum of coherent sinusoids has
        // cos + sin in [1.0, sqrt(2)]), whereas an out-of-phase comb notch drops well below 0.7!
        assert!(
            ratio > 0.92,
            "{label}: suspected phase-incoherence / comb notch at {tone_hz:.1} Hz across cycle-locked splice: ratio={ratio:.3}"
        );
    };

    // RotorBladeBank at 360 RPM -> T_cycle = 1/6 s = exact 8000 samples at 48 kHz!
    let mut rotor = RotorBladeBank::new(
        RotorBladeBankConfig {
            blade_count: 4,
            blade_radius_m: 5.5,
        },
        RotorBladeBankParams {
            rpm: 360.0,
            collective_pitch_deg: 10.0,
            airspeed_mps: 35.0,
            descent_rate_mps: 5.0,
            bvi_intensity: 0.6,
        },
    )
    .unwrap();
    rotor.prepare(&prep_ctx(sr, "loop_rotor")).unwrap();
    let t_rot = rotor.as_periodic().unwrap().fundamental_period_s().unwrap();
    let rot_loop_samples = (t_rot * 6.0 * sr.as_f64()).round() as usize; // 6 full shaft revs = 48,000 samples
    let rot_all = render_source(&mut rotor, sr, 4_800 + rot_loop_samples + xfade_len);
    check_loop_coherence(
        &rot_all[4_800..],
        rot_loop_samples,
        rotor.bpf_hz(),
        "RotorBladeBank",
    );

    // TurbineSpool at 3600 RPM -> T_cycle = 1/60 s = exact 800 samples at 48 kHz!
    let mut turbine = TurbineSpool::new(
        TurbineSpoolConfig {
            fan_blades: 22,
            fan_radius_m: 1.0, // supersonic fan tip (~1.10) -> active 1x N1 buzz-saw MPTs!
        },
        TurbineSpoolParams {
            n1_rpm: 3_600.0,
            n2_rpm: 11_500.0,
            exhaust_mach: 0.55,
            observer_angle_deg: 25.0,
            afterburner_mix: 0.0,
            surge_depth: 0.0,
        },
    )
    .unwrap();
    turbine.prepare(&prep_ctx(sr, "loop_turbine")).unwrap();
    let t_turb = turbine
        .as_periodic()
        .unwrap()
        .fundamental_period_s()
        .unwrap();
    let turb_loop_samples = (t_turb * 60.0 * sr.as_f64()).round() as usize; // 60 N1 shaft revs = 48,000 samples
    let turb_all = render_source(&mut turbine, sr, 4_800 + turb_loop_samples + xfade_len);
    check_loop_coherence(
        &turb_all[4_800..],
        turb_loop_samples,
        turbine.n1_bpf_hz(),
        "TurbineSpool N1 BPF",
    );
    // Also verify 5x N1 buzz-saw MPT order (300 Hz) wraps in exact phase!
    check_loop_coherence(
        &turb_all[4_800..],
        turb_loop_samples,
        5.0 * (3_600.0 / 60.0),
        "TurbineSpool 5x N1 buzz-saw MPT",
    );
}

// ============================================================================
// 4. MinnaertBubbleStream Acoustic Invariants (Section 11 Inverse-Radius Law!)
// ============================================================================

#[test]
fn minnaert_bubble_stream_exact_formula_inverse_radius_centroid_depth_and_chirp() {
    let sr = SampleRate::HZ_48000;

    // 1. Exact physical Minnaert frequency helper: ~3.26-3.29 kHz for R = 1.0 mm sea-level water
    let f_1mm = minnaert_frequency_hz(1.0, 998.0, 0.0728, 0.0);
    let expected_p_h = 101_325.0 + 2.0 * 0.0728 / 0.001;
    let expected_f_1mm = (1.0 / (TAU * 0.001)) * sqrt(3.0 * 1.4 * expected_p_h / 998.0);
    assert!((f_1mm - expected_f_1mm).abs() < 1.0e-9);
    assert!(
        (f_1mm - 3_260.0).abs() < 40.0,
        "expected ~3260-3290 Hz for 1 mm water bubble at sea level, got {f_1mm:.2} Hz"
    );
    let f_2mm = minnaert_frequency_hz(2.0, 998.0, 0.0728, 0.0);
    assert!(
        ((f_2mm / f_1mm) - 0.5).abs() < 0.002,
        "Minnaert frequency must halve when radius doubles: ratio={}",
        f_2mm / f_1mm
    );
    // Hydrostatic pressure at 10.35 m doubles total pressure -> frequency rises by ~sqrt(2)
    let f_1mm_deep = minnaert_frequency_hz(1.0, 998.0, 0.0728, 10.35);
    assert!(
        ((f_1mm_deep / f_1mm) - sqrt(2.0)).abs() < 0.02,
        "expected ~sqrt(2) hydrostatic frequency increase at 10.35m: ratio={}",
        f_1mm_deep / f_1mm
    );

    // 2. CRITICAL SECTION 11 INVARIANT:
    //    Doubling BOTH radius_min_mm and radius_max_mm (with flow_turbulence = 0.0)
    //    MUST halve the measured spectral centroid within tight tolerance!
    let measure_centroid = |r_min: f64, r_max: f64, chirp: f64, depth: f64| -> f64 {
        let mut node = MinnaertBubbleStream::new(
            MinnaertBubbleStreamConfig {
                max_voices: 64,
                fluid_density_kg_m3: 998.0,
                surface_tension: 0.0728,
            },
            MinnaertBubbleStreamParams {
                bubble_rate_hz: 85.0,
                radius_min_mm: r_min,
                radius_max_mm: r_max,
                radius_exponent: 2.5,
                chirp_rate: chirp,
                flow_turbulence: 0.0,
                submersion_depth_m: depth,
                pressure_scale_pa: 1.5,
            },
        )
        .unwrap();
        node.prepare(&prep_ctx(sr, "minnaert_inv")).unwrap();
        // 65536 samples (~1.37 s) after 4096-sample warmup -> power-of-two FFT window
        let out = render_source(&mut node, sr, 65_536 + 4_096);
        fft_spectral_centroid_hz(&out[4_096..], sr.as_f64())
    };

    // Default range [0.8, 4.5] mm vs doubled [1.6, 9.0] mm with default chirp = 0.18
    let c_base = measure_centroid(0.8, 4.5, 0.18, 0.05);
    let c_doubled = measure_centroid(1.6, 9.0, 0.18, 0.05);
    let ratio_default = c_doubled / c_base;
    assert!(
        (ratio_default - 0.5).abs() < 0.035,
        "Section 11 invariant violated on [0.8,4.5]->[1.6,9.0]: c_base={c_base:.1} Hz, c_2x={c_doubled:.1} Hz, ratio={ratio_default:.4}"
    );

    // Tighter range [1.0, 3.0] mm vs doubled [2.0, 6.0] mm with zero chirp
    let c_1_3 = measure_centroid(1.0, 3.0, 0.0, 0.0);
    let c_2_6 = measure_centroid(2.0, 6.0, 0.0, 0.0);
    let ratio_1_3 = c_2_6 / c_1_3;
    assert!(
        (ratio_1_3 - 0.5).abs() < 0.03,
        "Section 11 invariant violated on [1.0,3.0]->[2.0,6.0]: c1={c_1_3:.1} Hz, c2={c_2_6:.1} Hz, ratio={ratio_1_3:.4}"
    );

    // 3. Hydrostatic submersion_depth_m shifts rendered spectral centroid upward!
    let c_surface = measure_centroid(1.0, 3.5, 0.15, 0.0);
    let c_deep = measure_centroid(1.0, 3.5, 0.15, 31.0); // P_h ~ 4x P_atm -> f0 ~ 2x!
    let depth_ratio = c_deep / c_surface;
    assert!(
        depth_ratio > 1.85 && depth_ratio < 2.15,
        "31m submersion depth should roughly double bubble spectral centroid: surface={c_surface:.1}, deep={c_deep:.1}, ratio={depth_ratio:.3}"
    );

    // 4. Rising chirp shifts spectral centroid upward relative to zero chirp!
    let c_no_chirp = measure_centroid(1.0, 3.5, 0.0, 0.05);
    let c_hi_chirp = measure_centroid(1.0, 3.5, 1.2, 0.05);
    assert!(
        c_hi_chirp > c_no_chirp * 1.20,
        "chirp_rate=1.2 must lift spectral centroid significantly: no_chirp={c_no_chirp:.1}, hi_chirp={c_hi_chirp:.1}"
    );

    // 5. Inverted radius bounds (radius_min_mm > radius_max_mm) handled safely & identically!
    let mut bub_norm = MinnaertBubbleStream::new(
        MinnaertBubbleStreamConfig::default(),
        MinnaertBubbleStreamParams {
            radius_min_mm: 1.0,
            radius_max_mm: 4.0,
            flow_turbulence: 0.0,
            ..MinnaertBubbleStreamParams::default()
        },
    )
    .unwrap();
    let mut bub_inv = MinnaertBubbleStream::new(
        MinnaertBubbleStreamConfig::default(),
        MinnaertBubbleStreamParams {
            radius_min_mm: 4.0,
            radius_max_mm: 1.0,
            flow_turbulence: 0.0,
            ..MinnaertBubbleStreamParams::default()
        },
    )
    .unwrap();
    bub_norm.prepare(&prep_ctx(sr, "inv_bounds")).unwrap();
    bub_inv.prepare(&prep_ctx(sr, "inv_bounds")).unwrap();
    let out_norm = render_source(&mut bub_norm, sr, 4_096);
    let out_inv = render_source(&mut bub_inv, sr, 4_096);
    assert_eq!(
        out_norm.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        out_inv.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );

    // 6. Voice-pool saturation boundedness (max_voices = 16 & 128 at bubble_rate_hz = 2000 Hz)
    for &cap in &[16usize, 128usize] {
        let mut sat = MinnaertBubbleStream::new(
            MinnaertBubbleStreamConfig {
                max_voices: cap,
                fluid_density_kg_m3: 998.0,
                surface_tension: 0.0728,
            },
            MinnaertBubbleStreamParams {
                bubble_rate_hz: 2_000.0,
                radius_min_mm: 1.5,
                radius_max_mm: 10.0,
                flow_turbulence: 0.5,
                pressure_scale_pa: 1.5,
                ..MinnaertBubbleStreamParams::default()
            },
        )
        .unwrap();
        sat.prepare(&prep_ctx(sr, "bub_sat")).unwrap();
        let out_sat = render_source(&mut sat, sr, 24_000);
        assert!(validate_block_finite(&out_sat).is_ok());
        assert_eq!(sat.voice_capacity(), cap);
        assert!(sat.active_voice_count() <= cap);
        assert!(
            sat.active_voice_count() == cap,
            "expected saturated voice pool at 2000 Hz (cap={cap})"
        );
        let pk = peak_abs(&out_sat);
        assert!(
            pk > 0.5 && pk < 5_000.0,
            "saturated bubble stream peak out of reasonable bounds: {pk} Pa"
        );
    }

    // 7. Zero rate & zero turbulence -> exact silence; flow_turbulence alone produces liquid rush
    let mut silent = MinnaertBubbleStream::new(
        MinnaertBubbleStreamConfig::default(),
        MinnaertBubbleStreamParams {
            bubble_rate_hz: 0.0,
            flow_turbulence: 0.0,
            ..MinnaertBubbleStreamParams::default()
        },
    )
    .unwrap();
    silent.prepare(&prep_ctx(sr, "bub_silent")).unwrap();
    assert!(
        render_source(&mut silent, sr, 1_024)
            .iter()
            .all(|&s| s == 0.0)
    );

    let mut rush = MinnaertBubbleStream::new(
        MinnaertBubbleStreamConfig::default(),
        MinnaertBubbleStreamParams {
            bubble_rate_hz: 0.0,
            flow_turbulence: 0.85,
            pressure_scale_pa: 2.0,
            ..MinnaertBubbleStreamParams::default()
        },
    )
    .unwrap();
    rush.prepare(&prep_ctx(sr, "bub_rush")).unwrap();
    let out_rush = render_source(&mut rush, sr, 8_192);
    assert!(rms(&out_rush[1_024..]) > 0.1);
}

// ============================================================================
// 5. Determinism & Reset Equivalence Across All 3 Phase 3A Nodes
// ============================================================================

#[test]
fn phase3a_all_nodes_bit_identical_deterministic_and_reset_cleanly() {
    let sr = SampleRate::HZ_48000;
    let len = 4_096;

    fn check_determinism<N: DspNode + Clone>(mut n1: N, id: &str, sr: SampleRate, len: usize) {
        let mut n2 = n1.clone();
        n1.prepare(&prep_ctx(sr, id)).unwrap();
        n2.prepare(&prep_ctx(sr, id)).unwrap();
        let o1 = render_source(&mut n1, sr, len);
        let o2 = render_source(&mut n2, sr, len);
        assert_eq!(
            o1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            o2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "clone mismatch on {id}"
        );
        n1.reset();
        let o1_reset = render_source(&mut n1, sr, len);
        assert_eq!(
            o1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            o1_reset.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "reset mismatch on {id}"
        );
    }

    check_determinism(
        RotorBladeBank::new(
            RotorBladeBankConfig {
                blade_count: 5,
                blade_radius_m: 6.0,
            },
            RotorBladeBankParams {
                rpm: 380.0,
                collective_pitch_deg: 11.0,
                airspeed_mps: 55.0,
                descent_rate_mps: 5.5,
                bvi_intensity: 0.75,
            },
        )
        .unwrap(),
        "det_rotor",
        sr,
        len,
    );

    check_determinism(
        TurbineSpool::new(
            TurbineSpoolConfig {
                fan_blades: 26,
                fan_radius_m: 0.95,
            },
            TurbineSpoolParams {
                n1_rpm: 4_400.0,
                n2_rpm: 13_200.0,
                exhaust_mach: 1.4,
                observer_angle_deg: 65.0,
                afterburner_mix: 0.5,
                surge_depth: 0.4,
            },
        )
        .unwrap(),
        "det_turbine",
        sr,
        len,
    );

    check_determinism(
        MinnaertBubbleStream::new(
            MinnaertBubbleStreamConfig {
                max_voices: 64,
                fluid_density_kg_m3: 998.0,
                surface_tension: 0.0728,
            },
            MinnaertBubbleStreamParams {
                bubble_rate_hz: 180.0,
                radius_min_mm: 0.6,
                radius_max_mm: 5.5,
                radius_exponent: 2.2,
                chirp_rate: 0.25,
                flow_turbulence: 0.45,
                submersion_depth_m: 0.4,
                pressure_scale_pa: 2.0,
            },
        )
        .unwrap(),
        "det_bubbles",
        sr,
        len,
    );
}

// ============================================================================
// 6. Extreme-Parameter Stability Sweep & Invalid Config Rejection
// ============================================================================

#[test]
fn phase3a_extreme_parameter_stability_sweep_zero_nan_or_inf() {
    let sample_rates = [
        SampleRate::HZ_44100,
        SampleRate::HZ_48000,
        SampleRate::HZ_96000,
    ];

    for &sr in &sample_rates {
        // 1. RotorBladeBank corners
        let rot_cfgs = [
            RotorBladeBankConfig {
                blade_count: 2,
                blade_radius_m: 0.2,
            },
            RotorBladeBankConfig {
                blade_count: 12,
                blade_radius_m: 25.0,
            },
        ];
        let rot_params = [
            RotorBladeBankParams {
                rpm: 10.0,
                collective_pitch_deg: 0.0,
                airspeed_mps: 0.0,
                descent_rate_mps: -30.0,
                bvi_intensity: 0.0,
            },
            RotorBladeBankParams {
                rpm: 5_000.0,
                collective_pitch_deg: 25.0,
                airspeed_mps: 150.0,
                descent_rate_mps: 30.0,
                bvi_intensity: 1.0,
            },
        ];
        for &cfg in &rot_cfgs {
            for &p in &rot_params {
                let mut node = RotorBladeBank::new(cfg, p).unwrap();
                node.prepare(&prep_ctx(sr, "rot_ext")).unwrap();
                let out = render_source(&mut node, sr, 512);
                assert!(validate_block_finite(&out).is_ok());
            }
        }

        // 2. TurbineSpool corners (including ultrasonic BPF > Nyquist)
        let turb_cfgs = [
            TurbineSpoolConfig {
                fan_blades: 8,
                fan_radius_m: 0.05,
            },
            TurbineSpoolConfig {
                fan_blades: 64,
                fan_radius_m: 2.5,
            },
        ];
        let turb_params = [
            TurbineSpoolParams {
                n1_rpm: 500.0,
                n2_rpm: 1_000.0,
                exhaust_mach: 0.05,
                observer_angle_deg: 0.0,
                afterburner_mix: 0.0,
                surge_depth: 0.0,
            },
            TurbineSpoolParams {
                n1_rpm: 50_000.0,
                n2_rpm: 80_000.0,
                exhaust_mach: 3.0,
                observer_angle_deg: 180.0,
                afterburner_mix: 1.0,
                surge_depth: 1.0,
            },
        ];
        for &cfg in &turb_cfgs {
            for &p in &turb_params {
                let mut node = TurbineSpool::new(cfg, p).unwrap();
                node.prepare(&prep_ctx(sr, "turb_ext")).unwrap();
                let out = render_source(&mut node, sr, 512);
                assert!(validate_block_finite(&out).is_ok());
            }
        }

        // 3. MinnaertBubbleStream corners (including alpha = 1.0 log-uniform limit, min == max, max > min)
        let bub_cfgs = [
            MinnaertBubbleStreamConfig {
                max_voices: 1,
                fluid_density_kg_m3: 500.0,
                surface_tension: 0.005,
            },
            MinnaertBubbleStreamConfig {
                max_voices: 128,
                fluid_density_kg_m3: 2_000.0,
                surface_tension: 0.5,
            },
        ];
        let bub_params = [
            MinnaertBubbleStreamParams {
                bubble_rate_hz: 0.0,
                radius_min_mm: 0.2,
                radius_max_mm: 0.3,
                radius_exponent: 0.5,
                chirp_rate: 0.0,
                flow_turbulence: 0.0,
                submersion_depth_m: 0.0,
                pressure_scale_pa: 0.0,
            },
            MinnaertBubbleStreamParams {
                bubble_rate_hz: 2_000.0,
                radius_min_mm: 0.2,
                radius_max_mm: 50.0,
                radius_exponent: 1.0, // exact log-uniform special branch
                chirp_rate: 2.0,
                flow_turbulence: 1.0,
                submersion_depth_m: 100.0,
                pressure_scale_pa: 10_000.0,
            },
            MinnaertBubbleStreamParams {
                bubble_rate_hz: 2_000.0,
                radius_min_mm: 30.0, // min > max inverted corner
                radius_max_mm: 0.3,
                radius_exponent: 5.0,
                chirp_rate: 2.0,
                flow_turbulence: 0.5,
                submersion_depth_m: 100.0,
                pressure_scale_pa: 100.0,
            },
        ];
        for &cfg in &bub_cfgs {
            for &p in &bub_params {
                let mut node = MinnaertBubbleStream::new(cfg, p).unwrap();
                node.prepare(&prep_ctx(sr, "bub_ext")).unwrap();
                let out = render_source(&mut node, sr, 512);
                assert!(validate_block_finite(&out).is_ok());
            }
        }
    }

    // Invalid configs must cleanly return Err
    assert!(
        RotorBladeBank::new(
            RotorBladeBankConfig {
                blade_count: 1,
                ..RotorBladeBankConfig::default()
            },
            RotorBladeBankParams::default()
        )
        .is_err()
    );
    assert!(
        RotorBladeBank::new(
            RotorBladeBankConfig {
                blade_count: 13,
                ..RotorBladeBankConfig::default()
            },
            RotorBladeBankParams::default()
        )
        .is_err()
    );
    assert!(
        RotorBladeBank::new(
            RotorBladeBankConfig {
                blade_radius_m: 0.1,
                ..RotorBladeBankConfig::default()
            },
            RotorBladeBankParams::default()
        )
        .is_err()
    );
    assert!(
        RotorBladeBank::new(
            RotorBladeBankConfig {
                blade_radius_m: 30.0,
                ..RotorBladeBankConfig::default()
            },
            RotorBladeBankParams::default()
        )
        .is_err()
    );

    assert!(
        TurbineSpool::new(
            TurbineSpoolConfig {
                fan_blades: 7,
                ..TurbineSpoolConfig::default()
            },
            TurbineSpoolParams::default()
        )
        .is_err()
    );
    assert!(
        TurbineSpool::new(
            TurbineSpoolConfig {
                fan_blades: 65,
                ..TurbineSpoolConfig::default()
            },
            TurbineSpoolParams::default()
        )
        .is_err()
    );
    assert!(
        TurbineSpool::new(
            TurbineSpoolConfig {
                fan_radius_m: 0.01,
                ..TurbineSpoolConfig::default()
            },
            TurbineSpoolParams::default()
        )
        .is_err()
    );
    assert!(
        TurbineSpool::new(
            TurbineSpoolConfig {
                fan_radius_m: 3.0,
                ..TurbineSpoolConfig::default()
            },
            TurbineSpoolParams::default()
        )
        .is_err()
    );

    assert!(
        MinnaertBubbleStream::new(
            MinnaertBubbleStreamConfig {
                max_voices: 0,
                ..MinnaertBubbleStreamConfig::default()
            },
            MinnaertBubbleStreamParams::default()
        )
        .is_err()
    );
    assert!(
        MinnaertBubbleStream::new(
            MinnaertBubbleStreamConfig {
                max_voices: 129,
                ..MinnaertBubbleStreamConfig::default()
            },
            MinnaertBubbleStreamParams::default()
        )
        .is_err()
    );
    assert!(
        MinnaertBubbleStream::new(
            MinnaertBubbleStreamConfig {
                fluid_density_kg_m3: 400.0,
                ..MinnaertBubbleStreamConfig::default()
            },
            MinnaertBubbleStreamParams::default()
        )
        .is_err()
    );
    assert!(
        MinnaertBubbleStream::new(
            MinnaertBubbleStreamConfig {
                surface_tension: 0.001,
                ..MinnaertBubbleStreamConfig::default()
            },
            MinnaertBubbleStreamParams::default()
        )
        .is_err()
    );
}
