//! Comprehensive tests for all 6 `utility.*` primitives, crate metadata catalog,
//! serde `deny_unknown_fields` / integer adapter contracts, anti-aliasing, 60s filter passivity,
//! determinism, and extreme-parameter stability sweeps.

use std::fmt;

use physfx_core::math::{FRAC_1_SQRT_2, TAU, cos, lin_to_db, sin};
use physfx_core::prelude::*;
use physfx_fx::mastering::{GameFeelMaster, GameFeelMasterConfig, GameFeelMasterParams};
use physfx_fx::propagation::{
    AtmosphericPropagation, AtmosphericPropagationConfig, AtmosphericPropagationParams,
};
use physfx_fx::space::{AcousticSpace, AcousticSpaceConfig, AcousticSpaceParams};
use physfx_fx::spatial::{SpatialPanner, SpatialPannerConfig, SpatialPannerParams};
use physfx_fx::utility::{
    ControlMix, ControlMixConfig, ControlMixOp, ControlMixParams, EVENT_TAG_RELEASE,
    EVENT_TAG_TRIGGER, Envelope, EnvelopeConfig, EnvelopeCurve, EnvelopeParams, Filter,
    FilterConfig, FilterParams, FilterType, Noise, NoiseColor, NoiseConfig, NoiseParams,
    Oscillator, OscillatorConfig, OscillatorParams, ShapeMode, Waveform, Waveshaper,
    WaveshaperConfig, WaveshaperParams,
};
use serde::Deserialize;
use serde::de::{self, Deserializer, IntoDeserializer, MapAccess, Visitor};

fn prep(sr: SampleRate, node_id: &str, seed: u64, var: u32) -> PrepareContext {
    PrepareContext {
        sample_rate: sr,
        max_block_size: DEFAULT_BLOCK_SIZE,
        global_seed: seed,
        variation_index: var,
        node_id: String::from(node_id),
    }
}

fn render_mono(
    node: &mut dyn DspNode,
    sr: SampleRate,
    input: Option<&[f32]>,
    total_frames: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; total_frames];
    let mut pos = 0;
    while pos < total_frames {
        let len = (total_frames - pos).min(DEFAULT_BLOCK_SIZE);
        let in_slice_storage = input.map(|inp| AudioSlice::Mono(&inp[pos..pos + len]));
        let in_slices: &[AudioSlice<'_>] = match &in_slice_storage {
            Some(s) => core::slice::from_ref(s),
            None => &[],
        };
        let mut out_slices = [AudioSliceMut::Mono(&mut out[pos..pos + len])];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: len,
            sample_cursor: pos as u64,
            audio_in: in_slices,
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

/// Computes 4-term Blackman-Harris windowed power spectrum (-92 dB sidelobe floor)
/// via exact radix-2 Cooley-Tukey FFT (`n` power of 2).
fn power_spectrum_bh(samples: &[f32]) -> Vec<f64> {
    let n = samples.len();
    assert!(n.is_power_of_two());
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    for (i, &s) in samples.iter().enumerate() {
        let ph = TAU * (i as f64) / (n as f64);
        let w = 0.35875 - 0.48829 * cos(ph) + 0.14128 * cos(2.0 * ph) - 0.01168 * cos(3.0 * ph);
        re[i] = (s as f64) * w;
    }

    // Bit-reversal permutation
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
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
            i += len;
        }
        len <<= 1;
    }

    (0..=n / 2).map(|k| re[k] * re[k] + im[k] * im[k]).collect()
}

/// Measures non-harmonic alias floor (in dB relative to fundamental) up to `max_freq_hz`
/// for a periodic signal of fundamental frequency `f0`.
fn measure_alias_ratio_db(samples: &[f32], sr: SampleRate, f0: f64, max_freq_hz: f64) -> f64 {
    let n = samples.len();
    let spec = power_spectrum_bh(samples);
    let bin_hz = sr.as_f64() / (n as f64);
    let max_bin = ((max_freq_hz / bin_hz).floor() as usize).min(spec.len() - 1);

    // Mask out DC (bins 0..=5) and all true harmonics k*f0 < Nyquist (±5 bins for Blackman-Harris mainlobe).
    let mut is_harmonic = vec![false; spec.len()];
    for slot in is_harmonic.iter_mut().take(6) {
        *slot = true;
    }
    let mut fund_power = 0.0f64;
    let mut k = 1usize;
    while (k as f64) * f0 < sr.nyquist_f64() {
        let center = (((k as f64) * f0) / bin_hz).round() as usize;
        let lo = center.saturating_sub(5);
        let hi = (center + 5).min(spec.len() - 1);
        for (b, slot) in is_harmonic.iter_mut().enumerate().take(hi + 1).skip(lo) {
            *slot = true;
            if k == 1 {
                fund_power += spec[b];
            }
        }
        k += 1;
    }

    let mut alias_power = 0.0f64;
    for (b, &p) in spec.iter().enumerate().take(max_bin + 1) {
        if !is_harmonic[b] {
            alias_power += p;
        }
    }
    let ratio = (alias_power / fund_power.max(1e-30)).sqrt();
    lin_to_db(ratio)
}

#[test]
fn descriptors_and_param_meta_catalog_complete_and_consistent() {
    let descs = physfx_fx::descriptors();
    assert_eq!(descs.len(), 10);
    let names: Vec<&str> = descs.iter().map(|d| d.type_name).collect();
    assert_eq!(
        names,
        vec![
            "GameFeelMaster",
            "utility.Oscillator",
            "utility.Noise",
            "utility.Filter",
            "utility.Envelope",
            "utility.Waveshaper",
            "utility.ControlMix",
            "AtmosphericPropagation",
            "AcousticSpace",
            "SpatialPanner",
        ]
    );

    // Instantiate each node and verify every ParamMeta resolves via param_id, accepts bounds,
    // and rejects out-of-range + NaN.
    let mut nodes: Vec<Box<dyn DspNode>> = vec![
        Box::new(GameFeelMaster::new(Default::default(), Default::default()).unwrap()),
        Box::new(Oscillator::new(Default::default(), Default::default()).unwrap()),
        Box::new(Noise::new(Default::default(), Default::default()).unwrap()),
        Box::new(Filter::new(Default::default(), Default::default()).unwrap()),
        Box::new(Envelope::new(Default::default(), Default::default()).unwrap()),
        Box::new(Waveshaper::new(Default::default(), Default::default()).unwrap()),
        Box::new(ControlMix::new(Default::default(), Default::default()).unwrap()),
        Box::new(AtmosphericPropagation::new(Default::default(), Default::default()).unwrap()),
        Box::new(AcousticSpace::new(Default::default(), Default::default()).unwrap()),
        Box::new(SpatialPanner::new(Default::default(), Default::default()).unwrap()),
    ];

    for node in &mut nodes {
        let name = node.descriptor().type_name;
        let meta = physfx_fx::params_meta_for(name).expect("missing params_meta_for entry");
        assert!(!meta.is_empty());
        assert!(node.param_id("__nonexistent__").is_none());
        assert!(matches!(
            node.set_param_by_id(999, 0.0),
            Err(DspError::UnknownParam(_))
        ));

        for pm in meta {
            assert!(
                pm.min <= pm.default && pm.default <= pm.max,
                "invalid default bounds for {name}.{}",
                pm.name
            );
            let id = node
                .param_id(pm.name)
                .unwrap_or_else(|| panic!("missing param_id for {name}.{}", pm.name));
            node.set_param_by_id(id, pm.min).unwrap();
            node.set_param_by_id(id, pm.max).unwrap();
            node.set_param_by_id(id, pm.default).unwrap();

            assert!(matches!(
                node.set_param_by_id(id, f64::NAN),
                Err(DspError::ParamOutOfRange { .. })
            ));
            assert!(matches!(
                node.set_param_by_id(id, f64::INFINITY),
                Err(DspError::ParamOutOfRange { .. })
            ));
            assert!(matches!(
                node.set_param_by_id(id, pm.max + (pm.max.abs().max(1.0))),
                Err(DspError::ParamOutOfRange { .. })
            ));
        }
    }
}

#[test]
fn oscillator_polyblep_anti_aliasing_fm_and_determinism() {
    let sr = SampleRate::HZ_48000;
    let f0 = 3371.0; // Non-integer divisor of 48 kHz to maximize alias visibility.
    let n = 4096usize;

    // Reference naive saw aliasing floor
    let mut naive_saw = vec![0.0f32; n];
    let mut p = 0.0f64;
    for s in &mut naive_saw {
        *s = (2.0 * p - 1.0) as f32;
        p = (p + f0 / sr.as_f64()).fract();
    }
    let naive_alias_db = measure_alias_ratio_db(&naive_saw, sr, f0, sr.nyquist_f64());

    // 1x PolyBLEP Saw vs naive Saw
    let mut osc_1x = Oscillator::new(
        OscillatorConfig {
            waveform: Waveform::Saw,
            oversample_factor: OversampleFactor::X1,
        },
        OscillatorParams {
            freq_hz: f0,
            amplitude_pa: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    osc_1x.prepare(&prep(sr, "osc1", 1, 0)).unwrap();
    let blep_1x = render_mono(&mut osc_1x, sr, None, n);
    let blep_1x_alias_db = measure_alias_ratio_db(&blep_1x, sr, f0, sr.nyquist_f64());
    assert!(
        blep_1x_alias_db < naive_alias_db - 12.0,
        "1x PolyBLEP Saw should suppress aliasing vs naive: naive={naive_alias_db:.1} dB, blep={blep_1x_alias_db:.1} dB"
    );

    // 4x oversampled PolyBLEP Saw, Square, Triangle:
    // Within the 31-tap half-band passband (<= 0.30 * fs = 14.4 kHz @ 48 kHz, where mirror
    // frequencies >= 0.35 * 2fs receive > 91 dB rejection), alias energy stays below -70 dB.
    // At 96 kHz sample rate, the entire audible band (0..20 kHz) is below 0.21 * fs (< -75 dB).
    for wf in [Waveform::Saw, Waveform::Square, Waveform::Triangle] {
        let mut osc_4x = Oscillator::new(
            OscillatorConfig {
                waveform: wf,
                oversample_factor: OversampleFactor::X4,
            },
            OscillatorParams {
                freq_hz: f0,
                amplitude_pa: 1.0,
                ..Default::default()
            },
        )
        .unwrap();
        osc_4x.prepare(&prep(sr, "osc4", 1, 0)).unwrap();
        assert_eq!(
            osc_4x.latency_samples(),
            OversampleFactor::X4.round_trip_latency_samples()
        );
        let sig = render_mono(&mut osc_4x, sr, None, n + 128);
        let alias_passband_db = measure_alias_ratio_db(&sig[128..128 + n], sr, f0, 14_400.0);
        assert!(
            alias_passband_db < -70.0,
            "4x PolyBLEP {wf:?} passband alias floor too high: {alias_passband_db:.1} dB"
        );

        let mut osc_96 = Oscillator::new(
            OscillatorConfig {
                waveform: wf,
                oversample_factor: OversampleFactor::X4,
            },
            OscillatorParams {
                freq_hz: f0,
                amplitude_pa: 1.0,
                ..Default::default()
            },
        )
        .unwrap();
        osc_96
            .prepare(&prep(SampleRate::HZ_96000, "osc96", 1, 0))
            .unwrap();
        let sig96 = render_mono(&mut osc_96, SampleRate::HZ_96000, None, n + 128);
        let alias_audible_db =
            measure_alias_ratio_db(&sig96[128..128 + n], SampleRate::HZ_96000, f0, 20_000.0);
        assert!(
            alias_audible_db < -75.0,
            "96kHz 4x PolyBLEP {wf:?} 0..20kHz alias floor too high: {alias_audible_db:.1} dB"
        );
    }

    // Linear FM test (including negative through-zero FM) + amplitude calibration + determinism
    let mut fm_osc = Oscillator::new(
        OscillatorConfig {
            waveform: Waveform::Sine,
            oversample_factor: OversampleFactor::X1,
        },
        OscillatorParams {
            freq_hz: 500.0,
            fm_depth_hz: 700.0,
            phase_offset: 0.25,
            amplitude_pa: 3.5,
        },
    )
    .unwrap();
    fm_osc.prepare(&prep(sr, "fm", 99, 0)).unwrap();
    let fm_mod: Vec<f32> = (0..1024)
        .map(|i| sin(TAU * 40.0 * (i as f64) / sr.as_f64()) as f32)
        .collect();
    let out1 = render_mono(&mut fm_osc, sr, Some(&fm_mod), 1024);
    fm_osc.reset();
    let out2 = render_mono(&mut fm_osc, sr, Some(&fm_mod), 1024);
    assert_eq!(out1, out2);
    let peak = out1.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    assert!(
        (peak - 3.5).abs() < 0.05,
        "amplitude_pa calibration off: {peak}"
    );
}

#[test]
fn noise_colors_spectral_tilt_velvet_density_and_determinism() {
    let sr = SampleRate::HZ_48000;
    let n = 48000usize; // 1 second

    // Determinism & seed isolation
    let mut n1 = Noise::new(
        NoiseConfig {
            color: NoiseColor::Pink,
        },
        NoiseParams::default(),
    )
    .unwrap();
    let mut n2 = Noise::new(
        NoiseConfig {
            color: NoiseColor::Pink,
        },
        NoiseParams::default(),
    )
    .unwrap();
    let mut n_other = Noise::new(
        NoiseConfig {
            color: NoiseColor::Pink,
        },
        NoiseParams::default(),
    )
    .unwrap();
    n1.prepare(&prep(sr, "noise_a", 77, 0)).unwrap();
    n2.prepare(&prep(sr, "noise_a", 77, 0)).unwrap();
    n_other.prepare(&prep(sr, "noise_b", 77, 0)).unwrap();

    let a = render_mono(&mut n1, sr, None, 1024);
    let b = render_mono(&mut n2, sr, None, 1024);
    let c = render_mono(&mut n_other, sr, None, 1024);
    assert_eq!(a, b);
    assert_ne!(a, c);
    n1.reset();
    assert_eq!(a, render_mono(&mut n1, sr, None, 1024));

    // Spectral tilt ordering: low/high energy ratio must be Brown > Pink > White
    let tilt_ratio = |color: NoiseColor| -> f64 {
        let mut node = Noise::new(NoiseConfig { color }, NoiseParams::default()).unwrap();
        node.prepare(&prep(sr, "tilt", 55, 0)).unwrap();
        let sig = render_mono(&mut node, sr, None, 16384);
        let spec = power_spectrum_bh(&sig);
        // Low band: 40..400 Hz, High band: 4000..16000 Hz
        let bin_hz = sr.as_f64() / 16384.0;
        let low: f64 = spec[(40.0 / bin_hz) as usize..(400.0 / bin_hz) as usize]
            .iter()
            .sum();
        let high: f64 = spec[(4000.0 / bin_hz) as usize..(16000.0 / bin_hz) as usize]
            .iter()
            .sum();
        low / high.max(1e-30)
    };
    let r_white = tilt_ratio(NoiseColor::White);
    let r_pink = tilt_ratio(NoiseColor::Pink);
    let r_brown = tilt_ratio(NoiseColor::Brown);
    assert!(
        r_brown > r_pink * 5.0 && r_pink > r_white * 5.0,
        "unexpected noise spectral tilt ratios: white={r_white:.4}, pink={r_pink:.4}, brown={r_brown:.4}"
    );

    // Velvet pulse density and sparse {-amp, 0, +amp} structure
    let mut velvet = Noise::new(
        NoiseConfig {
            color: NoiseColor::Velvet,
        },
        NoiseParams {
            density_hz: 2000.0,
            amplitude_pa: 2.5,
        },
    )
    .unwrap();
    velvet.prepare(&prep(sr, "velv", 123, 0)).unwrap();
    let v_sig = render_mono(&mut velvet, sr, None, n);
    let mut pulse_count = 0usize;
    for &s in &v_sig {
        if s != 0.0 {
            assert!(
                (s.abs() - 2.5).abs() < 1e-5,
                "velvet pulse amplitude wrong: {s}"
            );
            pulse_count += 1;
        }
    }
    assert!(
        (1950..=2050).contains(&pulse_count),
        "velvet pulse count out of tolerance for 2000 Hz over 1s: {pulse_count}"
    );
}

#[test]
fn filter_60s_passivity_and_frequency_responses() {
    let sr = SampleRate::HZ_48000;

    // 1. 60-second long-horizon passivity test (2,880,000 samples) at high Q and 24 dB/oct
    let mut flt = Filter::new(
        FilterConfig {
            filter_type: FilterType::LowPass,
            slope_db_oct: 24,
        },
        FilterParams {
            cutoff_hz: 800.0,
            q: 25.0,
            gain_db: 0.0,
        },
    )
    .unwrap();
    flt.prepare(&prep(sr, "passivity", 1, 0)).unwrap();

    let mut rng = NodeRng::for_node(999, "exciter", 0);
    let mut in_buf = [0.0f32; DEFAULT_BLOCK_SIZE];
    let mut out_buf = [0.0f32; DEFAULT_BLOCK_SIZE];
    let total_blocks = (60 * sr.as_u32() as usize) / DEFAULT_BLOCK_SIZE; // 45,000 blocks = 60s
    let excite_blocks = total_blocks / 2; // 30s bounded white noise, then 30s silence decay

    let mut max_excited = 0.0f32;
    let mut rms_at_31s = 0.0f64;
    let mut rms_at_60s = 0.0f64;

    for b in 0..total_blocks {
        if b < excite_blocks {
            for s in &mut in_buf {
                *s = rng.next_bipolar_f64() as f32;
            }
        } else {
            in_buf.fill(0.0);
        }
        let in_slices = [AudioSlice::Mono(&in_buf)];
        let mut out_slices = [AudioSliceMut::Mono(&mut out_buf)];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: DEFAULT_BLOCK_SIZE,
            sample_cursor: (b * DEFAULT_BLOCK_SIZE) as u64,
            audio_in: &in_slices,
            audio_out: &mut out_slices,
            control_in: &[],
            control_out: &mut [],
            events: &[],
        };
        flt.process(&mut ctx).unwrap();

        let blk_energy: f64 = out_buf.iter().map(|&x| (x as f64) * (x as f64)).sum();
        for &s in &out_buf {
            assert!(s.is_finite(), "NaN/Inf during 60s filter passivity test");
            if b < excite_blocks {
                max_excited = max_excited.max(s.abs());
            }
        }
        if b == excite_blocks + 750 {
            rms_at_31s = blk_energy;
        }
        if b == total_blocks - 1 {
            rms_at_60s = blk_energy;
        }
    }
    assert!(
        max_excited.is_finite() && max_excited < 1000.0,
        "filter blew up during 30s noise excitation: max={max_excited}"
    );
    assert!(
        rms_at_60s <= rms_at_31s && rms_at_60s < 1e-20,
        "filter failed monotonic passivity decay after 30s silence: rms_31s={rms_at_31s}, rms_60s={rms_at_60s}"
    );

    // 2. Compare 12 dB/oct vs 24 dB/oct stopband attenuation & verify all 7 modes work cleanly.
    let measure_gain_db = |ft: FilterType, slope: u8, fc: f64, gain_db: f64, test_hz: f64| -> f64 {
        let mut f = Filter::new(
            FilterConfig {
                filter_type: ft,
                slope_db_oct: slope,
            },
            FilterParams {
                cutoff_hz: fc,
                q: FRAC_1_SQRT_2,
                gain_db,
            },
        )
        .unwrap();
        f.prepare(&prep(sr, "resp", 1, 0)).unwrap();
        let n = 4096usize;
        let inp: Vec<f32> = (0..n)
            .map(|i| sin(TAU * test_hz * (i as f64) / sr.as_f64()) as f32)
            .collect();
        let out = render_mono(&mut f, sr, Some(&inp), n);
        let rms_in = (inp[2048..].iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / 2048.0).sqrt();
        let rms_out =
            (out[2048..].iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / 2048.0).sqrt();
        lin_to_db(rms_out / rms_in)
    };

    let lp12_stop = measure_gain_db(FilterType::LowPass, 12, 1000.0, 0.0, 4000.0);
    let lp24_stop = measure_gain_db(FilterType::LowPass, 24, 1000.0, 0.0, 4000.0);
    assert!(
        lp24_stop < lp12_stop - 18.0,
        "24 dB/oct should attenuate ~2x dB of 12 dB/oct at 2 octaves above cutoff: 12={lp12_stop:.1}, 24={lp24_stop:.1}"
    );

    let hp_pass = measure_gain_db(FilterType::HighPass, 12, 1000.0, 0.0, 4000.0);
    let hp_stop = measure_gain_db(FilterType::HighPass, 12, 1000.0, 0.0, 200.0);
    assert!(hp_pass > -1.0 && hp_stop < -20.0);

    let notch_center = measure_gain_db(FilterType::Notch, 12, 1000.0, 0.0, 1000.0);
    assert!(
        notch_center < -35.0,
        "notch attenuation weak: {notch_center:.1}"
    );

    let peak_boost = measure_gain_db(FilterType::Peak, 12, 1000.0, 12.0, 1000.0);
    assert!(
        (peak_boost - 12.0).abs() < 0.3,
        "peak boost wrong: {peak_boost:.2}"
    );

    let peak24_boost = measure_gain_db(FilterType::Peak, 24, 1000.0, 12.0, 1000.0);
    assert!(
        (peak24_boost - 12.0).abs() < 0.4,
        "24 dB/oct peak boost should split gain cleanly: {peak24_boost:.2}"
    );

    let ls_low = measure_gain_db(FilterType::LowShelf, 12, 1000.0, 6.0, 100.0);
    let hs_high = measure_gain_db(FilterType::HighShelf, 12, 1000.0, -6.0, 8000.0);
    let bp_center = measure_gain_db(FilterType::BandPass, 12, 1000.0, 0.0, 1000.0);
    assert!((ls_low - 6.0).abs() < 0.5 && (hs_high - (-6.0)).abs() < 0.5 && bp_center.is_finite());

    // 3. Rapid cutoff/Q/gain parameter modulation sweep: zero NaN/Inf, bounded output
    let mut mod_flt = Filter::new(
        FilterConfig {
            filter_type: FilterType::Peak,
            slope_db_oct: 24,
        },
        FilterParams::default(),
    )
    .unwrap();
    mod_flt.prepare(&prep(sr, "mod_flt", 1, 0)).unwrap();
    let fc_id = mod_flt.param_id("cutoff_hz").unwrap();
    let q_id = mod_flt.param_id("q").unwrap();
    let g_id = mod_flt.param_id("gain_db").unwrap();
    for b in 0..100usize {
        let fc = if b % 2 == 0 { 80.0 } else { 14_000.0 };
        let q = if b % 3 == 0 { 0.2 } else { 18.0 };
        let g = if b % 2 == 0 { -24.0 } else { 24.0 };
        mod_flt.set_param_by_id(fc_id, fc).unwrap();
        mod_flt.set_param_by_id(q_id, q).unwrap();
        mod_flt.set_param_by_id(g_id, g).unwrap();
        let inp: Vec<f32> = (0..DEFAULT_BLOCK_SIZE)
            .map(|i| sin(TAU * 440.0 * ((b * DEFAULT_BLOCK_SIZE + i) as f64) / sr.as_f64()) as f32)
            .collect();
        let out = render_mono(&mut mod_flt, sr, Some(&inp), DEFAULT_BLOCK_SIZE);
        assert!(out.iter().all(|s| s.is_finite() && s.abs() < 1000.0));
    }
}

#[test]
fn envelope_sample_accurate_triggers_adsr_and_audio_gating() {
    let sr = SampleRate::HZ_48000;

    for curve_mode in [EnvelopeCurve::Linear, EnvelopeCurve::Exponential] {
        let mut env = Envelope::new(
            EnvelopeConfig { curve_mode },
            EnvelopeParams {
                attack_ms: 0.0,
                decay_ms: 10.0,
                sustain: 0.5,
                release_ms: 10.0,
            },
        )
        .unwrap();
        env.prepare(&prep(sr, "env", 1, 0)).unwrap();

        let audio_in = [2.0f32; DEFAULT_BLOCK_SIZE];
        let mut audio_out = [0.0f32; DEFAULT_BLOCK_SIZE];
        let mut ctrl_out = [0.0f64; DEFAULT_BLOCK_SIZE];

        // Block 0: trigger at exact sample_offset 17 with velocity 0.8
        let evs = [BlockEvent {
            sample_offset: 17,
            payload: EventPayload {
                velocity: 0.8,
                tag: EVENT_TAG_TRIGGER,
            },
        }];
        {
            let in_s = [AudioSlice::Mono(&audio_in)];
            let mut out_s = [AudioSliceMut::Mono(&mut audio_out)];
            let mut c_out: [&mut [f64]; 1] = [&mut ctrl_out];
            let mut ctx = ProcessContext {
                sample_rate: sr,
                block_frames: DEFAULT_BLOCK_SIZE,
                sample_cursor: 0,
                audio_in: &in_s,
                audio_out: &mut out_s,
                control_in: &[],
                control_out: &mut c_out,
                events: &evs,
            };
            env.process(&mut ctx).unwrap();
        }

        // Exact zero before sample 17, exact peak 0.8 at sample 17, audio_out == 2.0 * env!
        for i in 0..17 {
            assert_eq!(ctrl_out[i], 0.0);
            assert_eq!(audio_out[i], 0.0);
        }
        assert!((ctrl_out[17] - 0.8).abs() < 1e-12);
        assert!((audio_out[17] - 1.6).abs() < 1e-5);
        assert!(ctrl_out[18] < ctrl_out[17]);

        // Advance 20 ms -> must settle to sustain = 0.8 * 0.5 = 0.4
        for _ in 0..20 {
            let mut c_out: [&mut [f64]; 1] = [&mut ctrl_out];
            let mut ctx = ProcessContext {
                sample_rate: sr,
                block_frames: DEFAULT_BLOCK_SIZE,
                sample_cursor: 0,
                audio_in: &[],
                audio_out: &mut [],
                control_in: &[],
                control_out: &mut c_out,
                events: &[],
            };
            env.process(&mut ctx).unwrap();
        }
        assert!(
            (ctrl_out[DEFAULT_BLOCK_SIZE - 1] - 0.4).abs() < 1e-3,
            "sustain level mismatch for {curve_mode:?}: {}",
            ctrl_out[DEFAULT_BLOCK_SIZE - 1]
        );

        // Send release event (tag == 1) at offset 10
        let rel = [BlockEvent {
            sample_offset: 10,
            payload: EventPayload {
                velocity: 0.0,
                tag: EVENT_TAG_RELEASE,
            },
        }];
        {
            let mut c_out: [&mut [f64]; 1] = [&mut ctrl_out];
            let mut ctx = ProcessContext {
                sample_rate: sr,
                block_frames: DEFAULT_BLOCK_SIZE,
                sample_cursor: 0,
                audio_in: &[],
                audio_out: &mut [],
                control_in: &[],
                control_out: &mut c_out,
                events: &rel,
            };
            env.process(&mut ctx).unwrap();
        }
        assert!((ctrl_out[9] - 0.4).abs() < 1e-3);
        assert!(ctrl_out[10] < ctrl_out[9]);

        // Advance 30 ms -> decays to exact 0.0 (Idle)
        for _ in 0..30 {
            let mut c_out: [&mut [f64]; 1] = [&mut ctrl_out];
            let mut ctx = ProcessContext {
                sample_rate: sr,
                block_frames: DEFAULT_BLOCK_SIZE,
                sample_cursor: 0,
                audio_in: &[],
                audio_out: &mut [],
                control_in: &[],
                control_out: &mut c_out,
                events: &[],
            };
            env.process(&mut ctx).unwrap();
        }
        assert_eq!(ctrl_out[DEFAULT_BLOCK_SIZE - 1], 0.0);
    }

    // Auto-release one-shot when sustain == 0.0
    let mut oneshot = Envelope::new(
        EnvelopeConfig {
            curve_mode: EnvelopeCurve::Exponential,
        },
        EnvelopeParams {
            attack_ms: 1.0,
            decay_ms: 5.0,
            sustain: 0.0,
            release_ms: 5.0,
        },
    )
    .unwrap();
    oneshot.prepare(&prep(sr, "os", 1, 0)).unwrap();
    let mut ctrl = [0.0f64; DEFAULT_BLOCK_SIZE];
    let trig = [BlockEvent {
        sample_offset: 0,
        payload: EventPayload {
            velocity: 1.0,
            tag: 0,
        },
    }];
    let mut peak = 0.0f64;
    for b in 0..20 {
        let mut c_out: [&mut [f64]; 1] = [&mut ctrl];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: DEFAULT_BLOCK_SIZE,
            sample_cursor: (b * DEFAULT_BLOCK_SIZE) as u64,
            audio_in: &[],
            audio_out: &mut [],
            control_in: &[],
            control_out: &mut c_out,
            events: if b == 0 { &trig } else { &[] },
        };
        oneshot.process(&mut ctx).unwrap();
        for &v in &ctrl {
            peak = peak.max(v);
        }
    }
    assert!(peak > 0.99);
    assert_eq!(ctrl[DEFAULT_BLOCK_SIZE - 1], 0.0);

    // Downward velocity retriggering (from level 1.0 -> lower peak 0.3) in both Linear & Exponential
    for curve_mode in [EnvelopeCurve::Linear, EnvelopeCurve::Exponential] {
        let mut re = Envelope::new(
            EnvelopeConfig { curve_mode },
            EnvelopeParams {
                attack_ms: 2.0,
                decay_ms: 50.0,
                sustain: 1.0,
                release_ms: 10.0,
            },
        )
        .unwrap();
        re.prepare(&prep(sr, "retrig", 1, 0)).unwrap();
        let t_hi = [BlockEvent {
            sample_offset: 0,
            payload: EventPayload {
                velocity: 1.0,
                tag: 0,
            },
        }];
        let t_lo = [BlockEvent {
            sample_offset: 0,
            payload: EventPayload {
                velocity: 0.3,
                tag: 0,
            },
        }];
        for b in 0..5 {
            let mut c_out: [&mut [f64]; 1] = [&mut ctrl];
            let mut ctx = ProcessContext {
                sample_rate: sr,
                block_frames: DEFAULT_BLOCK_SIZE,
                sample_cursor: (b * DEFAULT_BLOCK_SIZE) as u64,
                audio_in: &[],
                audio_out: &mut [],
                control_in: &[],
                control_out: &mut c_out,
                events: if b == 0 { &t_hi } else { &[] },
            };
            re.process(&mut ctx).unwrap();
        }
        assert!((ctrl[DEFAULT_BLOCK_SIZE - 1] - 1.0).abs() < 1e-4);
        for b in 0..5 {
            let mut c_out: [&mut [f64]; 1] = [&mut ctrl];
            let mut ctx = ProcessContext {
                sample_rate: sr,
                block_frames: DEFAULT_BLOCK_SIZE,
                sample_cursor: ((5 + b) * DEFAULT_BLOCK_SIZE) as u64,
                audio_in: &[],
                audio_out: &mut [],
                control_in: &[],
                control_out: &mut c_out,
                events: if b == 0 { &t_lo } else { &[] },
            };
            re.process(&mut ctx).unwrap();
            assert!(
                ctrl.iter()
                    .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.001)
            );
        }
        assert!(
            (ctrl[DEFAULT_BLOCK_SIZE - 1] - 0.3).abs() < 1e-3,
            "downward retrigger did not settle to 0.3 for {curve_mode:?}: {}",
            ctrl[DEFAULT_BLOCK_SIZE - 1]
        );
    }
}

#[test]
fn waveshaper_oversampling_anti_aliasing_pdc_latency_and_modes() {
    let sr = SampleRate::HZ_48000;
    let f0 = 4321.0;
    let n = 4096usize;
    let total = n + 256;
    let sine: Vec<f32> = (0..total)
        .map(|i| sin(TAU * f0 * (i as f64) / sr.as_f64()) as f32)
        .collect();

    // Compare 1x vs 4x Waveshaper alias foldback under heavy +18 dB Tanh and Wavefold drive.
    for mode in [ShapeMode::Tanh, ShapeMode::Wavefold] {
        let mut ws_1x = Waveshaper::new(
            WaveshaperConfig {
                shape_mode: mode,
                oversample_factor: OversampleFactor::X1,
            },
            WaveshaperParams {
                drive_db: 18.0,
                asymmetry: 0.2,
                mix: 1.0,
            },
        )
        .unwrap();
        let mut ws_4x = Waveshaper::new(
            WaveshaperConfig {
                shape_mode: mode,
                oversample_factor: OversampleFactor::X4,
            },
            WaveshaperParams {
                drive_db: 18.0,
                asymmetry: 0.2,
                mix: 1.0,
            },
        )
        .unwrap();
        ws_1x.prepare(&prep(sr, "ws1", 1, 0)).unwrap();
        ws_4x.prepare(&prep(sr, "ws4", 1, 0)).unwrap();

        let out_1x = render_mono(&mut ws_1x, sr, Some(&sine), total);
        let out_4x = render_mono(&mut ws_4x, sr, Some(&sine), total);

        let alias_1x = measure_alias_ratio_db(&out_1x[256..256 + n], sr, f0, 14_400.0);
        let alias_4x = measure_alias_ratio_db(&out_4x[256..256 + n], sr, f0, 14_400.0);
        assert!(
            alias_4x < alias_1x - 25.0 && alias_4x < -60.0,
            "4x oversampling should significantly suppress foldback for {mode:?}: 1x={alias_1x:.1} dB, 4x={alias_4x:.1} dB"
        );
    }

    // Exact PDC latency impulse verification across all oversample factors (including dry/wet mix=0.5).
    for os in [
        OversampleFactor::X1,
        OversampleFactor::X2,
        OversampleFactor::X4,
        OversampleFactor::X8,
    ] {
        let mut ws = Waveshaper::new(
            WaveshaperConfig {
                shape_mode: ShapeMode::AsymmetricClip,
                oversample_factor: os,
            },
            WaveshaperParams {
                drive_db: 0.0,
                asymmetry: 0.0,
                mix: 0.5,
            },
        )
        .unwrap();
        ws.prepare(&prep(sr, "ws_lat", 1, 0)).unwrap();
        let lat = ws.latency_samples();
        assert_eq!(lat, os.round_trip_latency_samples());

        let mut imp = vec![0.0f32; 256];
        imp[40] = 0.5;
        let out = render_mono(&mut ws, sr, Some(&imp), 256);
        let (peak_idx, _) = out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .unwrap();
        assert_eq!(peak_idx, 40 + lat, "Waveshaper latency mismatch for {os:?}");
    }

    // Verify all 4 shape modes produce distinct finite deterministic waveforms
    let mut outputs = Vec::new();
    for mode in [
        ShapeMode::Tanh,
        ShapeMode::AsymmetricClip,
        ShapeMode::Wavefold,
        ShapeMode::RingMod,
    ] {
        let mut ws = Waveshaper::new(
            WaveshaperConfig {
                shape_mode: mode,
                oversample_factor: OversampleFactor::X4,
            },
            WaveshaperParams {
                drive_db: 12.0,
                asymmetry: 0.25,
                mix: 1.0,
            },
        )
        .unwrap();
        ws.prepare(&prep(sr, "ws_m", 1, 0)).unwrap();
        let y1 = render_mono(&mut ws, sr, Some(&sine[..512]), 512);
        ws.reset();
        let y2 = render_mono(&mut ws, sr, Some(&sine[..512]), 512);
        assert_eq!(y1, y2);
        outputs.push(y1);
    }
    for i in 0..outputs.len() {
        for j in (i + 1)..outputs.len() {
            assert_ne!(outputs[i], outputs[j]);
        }
    }
}

#[test]
fn control_mix_all_operations_and_params() {
    let sr = SampleRate::HZ_48000;
    let in0 = [1.0, 2.0, 3.0, 4.0];
    let in1 = [10.0, 20.0, 30.0, 40.0];
    let in2 = [0.0, 0.25, 0.5, 1.0];
    let mut out = [0.0f64; 4];

    // 1. Sum
    let mut cm = ControlMix::new(
        ControlMixConfig {
            op: ControlMixOp::Sum,
            input_count: 2,
        },
        ControlMixParams {
            weight_0: 2.0,
            weight_1: 0.5,
            bias: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    cm.prepare(&prep(sr, "cm_sum", 1, 0)).unwrap();
    {
        let ins: [&[f64]; 2] = [&in0, &in1];
        let mut outs: [&mut [f64]; 1] = [&mut out];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: 4,
            sample_cursor: 0,
            audio_in: &[],
            audio_out: &mut [],
            control_in: &ins,
            control_out: &mut outs,
            events: &[],
        };
        cm.process(&mut ctx).unwrap();
    }
    assert_eq!(out, [8.0, 15.0, 22.0, 29.0]);

    // 2. Multiply
    let mut cm_mul = ControlMix::new(
        ControlMixConfig {
            op: ControlMixOp::Multiply,
            input_count: 2,
        },
        ControlMixParams {
            weight_0: 1.0,
            weight_1: 0.5,
            bias: 2.0,
            ..Default::default()
        },
    )
    .unwrap();
    cm_mul.prepare(&prep(sr, "cm_mul", 1, 0)).unwrap();
    {
        let ins: [&[f64]; 2] = [&in0, &in1];
        let mut outs: [&mut [f64]; 1] = [&mut out];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: 4,
            sample_cursor: 0,
            audio_in: &[],
            audio_out: &mut [],
            control_in: &ins,
            control_out: &mut outs,
            events: &[],
        };
        cm_mul.process(&mut ctx).unwrap();
    }
    assert_eq!(out, [7.0, 22.0, 47.0, 82.0]);

    // 3. Clamp
    let mut cm_cl = ControlMix::new(
        ControlMixConfig {
            op: ControlMixOp::Clamp,
            input_count: 2,
        },
        ControlMixParams {
            min_out: 12.0,
            max_out: 30.0,
            ..Default::default()
        },
    )
    .unwrap();
    cm_cl.prepare(&prep(sr, "cm_cl", 1, 0)).unwrap();
    {
        let ins: [&[f64]; 2] = [&in0, &in1];
        let mut outs: [&mut [f64]; 1] = [&mut out];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: 4,
            sample_cursor: 0,
            audio_in: &[],
            audio_out: &mut [],
            control_in: &ins,
            control_out: &mut outs,
            events: &[],
        };
        cm_cl.process(&mut ctx).unwrap();
    }
    assert_eq!(out, [12.0, 22.0, 30.0, 30.0]);

    // 4. Lerp (3-input: in_2 drives t)
    let mut cm_lerp = ControlMix::new(
        ControlMixConfig {
            op: ControlMixOp::Lerp,
            input_count: 3,
        },
        ControlMixParams::default(),
    )
    .unwrap();
    cm_lerp.prepare(&prep(sr, "cm_lerp", 1, 0)).unwrap();
    {
        let ins: [&[f64]; 3] = [&in0, &in1, &in2];
        let mut outs: [&mut [f64]; 1] = [&mut out];
        let mut ctx = ProcessContext {
            sample_rate: sr,
            block_frames: 4,
            sample_cursor: 0,
            audio_in: &[],
            audio_out: &mut [],
            control_in: &ins,
            control_out: &mut outs,
            events: &[],
        };
        cm_lerp.process(&mut ctx).unwrap();
    }
    assert_eq!(out, [1.0, 6.5, 16.5, 40.0]);
}

#[test]
fn extreme_parameter_stability_sweep_all_utilities() {
    let sr = SampleRate::HZ_48000;
    let hot_in: Vec<f32> = (0..256)
        .map(|i| if i % 2 == 0 { 10_000.0 } else { -10_000.0 })
        .collect();

    // Oscillator extremes
    for wf in [
        Waveform::Sine,
        Waveform::Saw,
        Waveform::Square,
        Waveform::Triangle,
    ] {
        for freq in [0.01, 24000.0] {
            let mut osc = Oscillator::new(
                OscillatorConfig {
                    waveform: wf,
                    oversample_factor: OversampleFactor::X2,
                },
                OscillatorParams {
                    freq_hz: freq,
                    fm_depth_hz: 24000.0,
                    phase_offset: -1.0,
                    amplitude_pa: 100000.0,
                },
            )
            .unwrap();
            osc.prepare(&prep(sr, "oe", 1, 0)).unwrap();
            let y = render_mono(&mut osc, sr, Some(&hot_in), 256);
            assert!(y.iter().all(|s| s.is_finite()));
        }
    }

    // Noise extremes
    for color in [
        NoiseColor::White,
        NoiseColor::Pink,
        NoiseColor::Brown,
        NoiseColor::Velvet,
    ] {
        for density in [1.0, 48000.0] {
            let mut n = Noise::new(
                NoiseConfig { color },
                NoiseParams {
                    density_hz: density,
                    amplitude_pa: 100000.0,
                },
            )
            .unwrap();
            n.prepare(&prep(sr, "ne", 1, 0)).unwrap();
            let y = render_mono(&mut n, sr, None, 256);
            assert!(y.iter().all(|s| s.is_finite()));
        }
    }

    // Filter extremes
    for ft in [
        FilterType::LowPass,
        FilterType::HighPass,
        FilterType::BandPass,
        FilterType::Notch,
        FilterType::Peak,
        FilterType::LowShelf,
        FilterType::HighShelf,
    ] {
        for cutoff in [10.0, 24000.0] {
            for q in [0.1, 50.0] {
                for gain in [-36.0, 36.0] {
                    let mut f = Filter::new(
                        FilterConfig {
                            filter_type: ft,
                            slope_db_oct: 24,
                        },
                        FilterParams {
                            cutoff_hz: cutoff,
                            q,
                            gain_db: gain,
                        },
                    )
                    .unwrap();
                    f.prepare(&prep(SampleRate::HZ_44100, "fe", 1, 0)).unwrap();
                    let y = render_mono(&mut f, SampleRate::HZ_44100, Some(&hot_in), 256);
                    assert!(y.iter().all(|s| s.is_finite()));
                }
            }
        }
    }

    // Waveshaper extremes
    for mode in [
        ShapeMode::Tanh,
        ShapeMode::AsymmetricClip,
        ShapeMode::Wavefold,
        ShapeMode::RingMod,
    ] {
        for drive in [-24.0, 60.0] {
            for asym in [-1.0, 1.0] {
                let mut ws = Waveshaper::new(
                    WaveshaperConfig {
                        shape_mode: mode,
                        oversample_factor: OversampleFactor::X4,
                    },
                    WaveshaperParams {
                        drive_db: drive,
                        asymmetry: asym,
                        mix: 1.0,
                    },
                )
                .unwrap();
                ws.prepare(&prep(sr, "we", 1, 0)).unwrap();
                let y = render_mono(&mut ws, sr, Some(&hot_in), 256);
                assert!(y.iter().all(|s| s.is_finite()));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency serde test harness verifying `deny_unknown_fields`,
// integer `oversample_factor` (1|2|4|8), `slope_db_oct` (12|24), `input_count`.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum TestVal {
    U64(u64),
    F64(f64),
    Str(&'static str),
}

#[derive(Debug)]
struct TestDeErr(String);

impl fmt::Display for TestDeErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TestDeErr {}

impl de::Error for TestDeErr {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

impl serde::ser::Error for TestDeErr {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

struct ValDe(TestVal);

impl<'de> Deserializer<'de> for ValDe {
    type Error = TestDeErr;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.0 {
            TestVal::U64(v) => visitor.visit_u64(v),
            TestVal::F64(v) => visitor.visit_f64(v),
            TestVal::Str(s) => visitor.visit_str(s),
        }
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        match self.0 {
            TestVal::Str(s) => visitor.visit_enum(s.into_deserializer()),
            _ => Err(TestDeErr(String::from("expected string enum variant"))),
        }
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf
        option unit unit_struct newtype_struct seq tuple tuple_struct map struct identifier ignored_any
    }
}

struct MapDe {
    entries: Vec<(&'static str, TestVal)>,
}

struct MapAcc {
    iter: std::vec::IntoIter<(&'static str, TestVal)>,
    cur_val: Option<TestVal>,
}

impl<'de> MapAccess<'de> for MapAcc {
    type Error = TestDeErr;

    fn next_key_seed<K: de::DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Self::Error> {
        match self.iter.next() {
            Some((k, v)) => {
                self.cur_val = Some(v);
                seed.deserialize(ValDe(TestVal::Str(k))).map(Some)
            }
            None => Ok(None),
        }
    }

    fn next_value_seed<V: de::DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, Self::Error> {
        let v = self.cur_val.take().expect("value without key");
        seed.deserialize(ValDe(v))
    }
}

impl<'de> Deserializer<'de> for MapDe {
    type Error = TestDeErr;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_map(MapAcc {
            iter: self.entries.into_iter(),
            cur_val: None,
        })
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf
        option unit unit_struct newtype_struct seq tuple tuple_struct map struct enum identifier ignored_any
    }
}

fn de_map<T: for<'de> Deserialize<'de>>(
    entries: Vec<(&'static str, TestVal)>,
) -> Result<T, TestDeErr> {
    T::deserialize(MapDe { entries })
}

#[test]
fn serde_accepts_integers_defaults_and_denies_unknown_fields() {
    // GameFeelMasterConfig accepts integer 1|2|4|8 and string "X4", rejects 3 and unknown fields.
    let cfg: GameFeelMasterConfig = de_map(vec![
        ("oversample_factor", TestVal::U64(4)),
        ("lookahead_ms", TestVal::F64(3.5)),
    ])
    .unwrap();
    assert_eq!(cfg.oversample_factor, OversampleFactor::X4);
    assert_eq!(cfg.lookahead_ms, 3.5);

    for (n, expected) in [
        (1, OversampleFactor::X1),
        (2, OversampleFactor::X2),
        (4, OversampleFactor::X4),
        (8, OversampleFactor::X8),
    ] {
        let c: GameFeelMasterConfig = de_map(vec![("oversample_factor", TestVal::U64(n))]).unwrap();
        assert_eq!(c.oversample_factor, expected);
    }
    assert!(de_map::<GameFeelMasterConfig>(vec![("oversample_factor", TestVal::U64(3))]).is_err());

    let c_str: WaveshaperConfig = de_map(vec![
        ("shape_mode", TestVal::Str("Wavefold")),
        ("oversample_factor", TestVal::Str("X8")),
    ])
    .unwrap();
    assert_eq!(c_str.shape_mode, ShapeMode::Wavefold);
    assert_eq!(c_str.oversample_factor, OversampleFactor::X8);

    // FilterConfig slope_db_oct 12|24 validation
    let fc: FilterConfig = de_map(vec![
        ("filter_type", TestVal::Str("BandPass")),
        ("slope_db_oct", TestVal::U64(24)),
    ])
    .unwrap();
    assert_eq!(fc.filter_type, FilterType::BandPass);
    assert_eq!(fc.slope_db_oct, 24);
    assert!(de_map::<FilterConfig>(vec![("slope_db_oct", TestVal::U64(18))]).is_err());

    // ControlMixConfig input_count 1..=4 validation
    let cmc: ControlMixConfig = de_map(vec![
        ("op", TestVal::Str("Lerp")),
        ("input_count", TestVal::U64(3)),
    ])
    .unwrap();
    assert_eq!(cmc.op, ControlMixOp::Lerp);
    assert_eq!(cmc.input_count, 3);
    assert!(de_map::<ControlMixConfig>(vec![("input_count", TestVal::U64(0))]).is_err());
    assert!(de_map::<ControlMixConfig>(vec![("input_count", TestVal::U64(5))]).is_err());

    // Verify #[serde(deny_unknown_fields)] on ALL 20 Config & Params structs!
    let bad = || vec![("definitely_unknown_field", TestVal::F64(1.0))];
    assert!(de_map::<GameFeelMasterConfig>(bad()).is_err());
    assert!(de_map::<GameFeelMasterParams>(bad()).is_err());
    assert!(de_map::<OscillatorConfig>(bad()).is_err());
    assert!(de_map::<OscillatorParams>(bad()).is_err());
    assert!(de_map::<NoiseConfig>(bad()).is_err());
    assert!(de_map::<NoiseParams>(bad()).is_err());
    assert!(de_map::<FilterConfig>(bad()).is_err());
    assert!(de_map::<FilterParams>(bad()).is_err());
    assert!(de_map::<EnvelopeConfig>(bad()).is_err());
    assert!(de_map::<EnvelopeParams>(bad()).is_err());
    assert!(de_map::<WaveshaperConfig>(bad()).is_err());
    assert!(de_map::<WaveshaperParams>(bad()).is_err());
    assert!(de_map::<ControlMixConfig>(bad()).is_err());
    assert!(de_map::<ControlMixParams>(bad()).is_err());
    assert!(de_map::<AtmosphericPropagationConfig>(bad()).is_err());
    assert!(de_map::<AtmosphericPropagationParams>(bad()).is_err());
    assert!(de_map::<AcousticSpaceConfig>(bad()).is_err());
    assert!(de_map::<AcousticSpaceParams>(bad()).is_err());
    assert!(de_map::<SpatialPannerConfig>(bad()).is_err());
    assert!(de_map::<SpatialPannerParams>(bad()).is_err());

    // Verify Serialize emits oversample_factor as integer (1|2|4|8), not string "X4".
    struct CaptureOversampleField(Option<u64>);
    struct IntSer;
    impl serde::Serializer for IntSer {
        type Ok = Option<u64>;
        type Error = TestDeErr;
        type SerializeSeq = serde::ser::Impossible<Option<u64>, TestDeErr>;
        type SerializeTuple = serde::ser::Impossible<Option<u64>, TestDeErr>;
        type SerializeTupleStruct = serde::ser::Impossible<Option<u64>, TestDeErr>;
        type SerializeTupleVariant = serde::ser::Impossible<Option<u64>, TestDeErr>;
        type SerializeMap = serde::ser::Impossible<Option<u64>, TestDeErr>;
        type SerializeStruct = CaptureOversampleField;
        type SerializeStructVariant = serde::ser::Impossible<Option<u64>, TestDeErr>;

        fn serialize_bool(self, _: bool) -> Result<Option<u64>, TestDeErr> {
            Ok(None)
        }
        fn serialize_i8(self, v: i8) -> Result<Option<u64>, TestDeErr> {
            Ok(Some(v as u64))
        }
        fn serialize_i16(self, v: i16) -> Result<Option<u64>, TestDeErr> {
            Ok(Some(v as u64))
        }
        fn serialize_i32(self, v: i32) -> Result<Option<u64>, TestDeErr> {
            Ok(Some(v as u64))
        }
        fn serialize_i64(self, v: i64) -> Result<Option<u64>, TestDeErr> {
            Ok(Some(v as u64))
        }
        fn serialize_u8(self, v: u8) -> Result<Option<u64>, TestDeErr> {
            Ok(Some(v as u64))
        }
        fn serialize_u16(self, v: u16) -> Result<Option<u64>, TestDeErr> {
            Ok(Some(v as u64))
        }
        fn serialize_u32(self, v: u32) -> Result<Option<u64>, TestDeErr> {
            Ok(Some(v as u64))
        }
        fn serialize_u64(self, v: u64) -> Result<Option<u64>, TestDeErr> {
            Ok(Some(v))
        }
        fn serialize_f32(self, _: f32) -> Result<Option<u64>, TestDeErr> {
            Ok(None)
        }
        fn serialize_f64(self, _: f64) -> Result<Option<u64>, TestDeErr> {
            Ok(None)
        }
        fn serialize_char(self, _: char) -> Result<Option<u64>, TestDeErr> {
            Ok(None)
        }
        fn serialize_str(self, _: &str) -> Result<Option<u64>, TestDeErr> {
            Ok(None)
        }
        fn serialize_bytes(self, _: &[u8]) -> Result<Option<u64>, TestDeErr> {
            Ok(None)
        }
        fn serialize_none(self) -> Result<Option<u64>, TestDeErr> {
            Ok(None)
        }
        fn serialize_some<T: ?Sized + serde::Serialize>(
            self,
            v: &T,
        ) -> Result<Option<u64>, TestDeErr> {
            v.serialize(self)
        }
        fn serialize_unit(self) -> Result<Option<u64>, TestDeErr> {
            Ok(None)
        }
        fn serialize_unit_struct(self, _: &'static str) -> Result<Option<u64>, TestDeErr> {
            Ok(None)
        }
        fn serialize_unit_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
        ) -> Result<Option<u64>, TestDeErr> {
            Ok(None)
        }
        fn serialize_newtype_struct<T: ?Sized + serde::Serialize>(
            self,
            _: &'static str,
            v: &T,
        ) -> Result<Option<u64>, TestDeErr> {
            v.serialize(self)
        }
        fn serialize_newtype_variant<T: ?Sized + serde::Serialize>(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            v: &T,
        ) -> Result<Option<u64>, TestDeErr> {
            v.serialize(self)
        }
        fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, TestDeErr> {
            Err(TestDeErr(String::new()))
        }
        fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, TestDeErr> {
            Err(TestDeErr(String::new()))
        }
        fn serialize_tuple_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleStruct, TestDeErr> {
            Err(TestDeErr(String::new()))
        }
        fn serialize_tuple_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleVariant, TestDeErr> {
            Err(TestDeErr(String::new()))
        }
        fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, TestDeErr> {
            Err(TestDeErr(String::new()))
        }
        fn serialize_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeStruct, TestDeErr> {
            Ok(CaptureOversampleField(None))
        }
        fn serialize_struct_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeStructVariant, TestDeErr> {
            Err(TestDeErr(String::new()))
        }
    }
    impl serde::ser::SerializeStruct for CaptureOversampleField {
        type Ok = Option<u64>;
        type Error = TestDeErr;
        fn serialize_field<T: ?Sized + serde::Serialize>(
            &mut self,
            key: &'static str,
            value: &T,
        ) -> Result<(), TestDeErr> {
            if key == "oversample_factor" {
                self.0 = value.serialize(IntSer)?;
            }
            Ok(())
        }
        fn end(self) -> Result<Option<u64>, TestDeErr> {
            Ok(self.0)
        }
    }
    let serialized = serde::Serialize::serialize(&GameFeelMasterConfig::default(), IntSer).unwrap();
    assert_eq!(serialized, Some(4));
}
