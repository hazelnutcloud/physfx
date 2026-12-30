//! Integration tests for `mastering::GameFeelMaster`:
//! - Exact `latency_samples()` PDC impulse verification across all oversample factors & lookaheads
//! - Calibrated `Pa -> dBFS` conversion accuracy
//! - True-peak brickwall ceiling enforcement (including 4x inter-sample true peaks)
//! - Sub-harmonic punch trigger & downward pitch sweep verification
//! - Transient shaper, asymmetric capsule overload, multiband glue, determinism, extreme sweep

use physfx_core::math::{PI, TAU, cos, db_to_lin, lin_to_db, sin, spl_to_pa};
use physfx_core::prelude::*;
use physfx_fx::mastering::{GameFeelMaster, GameFeelMasterConfig, GameFeelMasterParams};

fn prep(sr: SampleRate, block: usize) -> PrepareContext {
    PrepareContext {
        sample_rate: sr,
        max_block_size: block,
        global_seed: 1337,
        variation_index: 0,
        node_id: String::from("master"),
    }
}

fn render_stereo(
    node: &mut GameFeelMaster,
    sr: SampleRate,
    in_l: &[f32],
    in_r: &[f32],
    block_size: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n = in_l.len();
    assert_eq!(n, in_r.len());
    let mut out_l = vec![0.0f32; n];
    let mut out_r = vec![0.0f32; n];
    let mut pos = 0usize;
    while pos < n {
        let len = (n - pos).min(block_size);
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

/// Measures 4x oversampled true peak and its sample index (16-tap Hann-windowed sinc).
fn measure_true_peak_4x(samples: &[f32]) -> (f64, usize) {
    let mut max_tp = 0.0f64;
    let mut max_idx = 0usize;
    for (i, &s) in samples.iter().enumerate() {
        let a = (s as f64).abs();
        if a > max_tp {
            max_tp = a;
            max_idx = i;
        }
    }
    let half = 8isize;
    for frac in [0.25f64, 0.5, 0.75] {
        // Build normalized 16-tap Hann-windowed sinc kernel for phase `frac`.
        let mut h = [0.0f64; 16];
        let mut sum = 0.0;
        for (k, slot) in h.iter_mut().enumerate() {
            let m = (k as isize - half + 1) as f64;
            let x = frac - m;
            let sinc = if x.abs() < 1e-12 {
                1.0
            } else {
                sin(PI * x) / (PI * x)
            };
            let w = 0.5 * (1.0 - cos(TAU * (k as f64 + 0.5) / 16.0));
            *slot = sinc * w;
            sum += *slot;
        }
        for slot in &mut h {
            *slot /= sum;
        }
        for i in 8..samples.len().saturating_sub(8) {
            let mut acc = 0.0;
            for (k, &coeff) in h.iter().enumerate() {
                let idx = (i as isize + k as isize - half + 1) as usize;
                acc += (samples[idx] as f64) * coeff;
            }
            if acc.abs() > max_tp {
                max_tp = acc.abs();
                max_idx = i;
            }
        }
    }
    (max_tp, max_idx)
}

#[test]
fn latency_samples_matches_exact_impulse_peak_across_configs() {
    let sr_cases = [SampleRate::HZ_48000, SampleRate::HZ_96000];
    let os_cases = [
        OversampleFactor::X1,
        OversampleFactor::X2,
        OversampleFactor::X4,
        OversampleFactor::X8,
    ];
    let la_cases = [0.0, 1.0, 2.0, 5.0];

    for sr in sr_cases {
        for os in os_cases {
            for lookahead_ms in la_cases {
                let mut node = GameFeelMaster::new(
                    GameFeelMasterConfig {
                        oversample_factor: os,
                        lookahead_ms,
                    },
                    GameFeelMasterParams {
                        mic_sensitivity_spl_db: 140.0,
                        mic_overload: 0.0,
                        transient_attack: 0.0,
                        sub_punch_db: 0.0,
                        true_peak_dbtp: -1.0,
                        ..GameFeelMasterParams::default()
                    },
                )
                .unwrap();
                node.prepare(&prep(sr, DEFAULT_BLOCK_SIZE)).unwrap();

                let expected_latency = node.latency_samples();
                let expected_la = ((lookahead_ms * 0.001) * sr.as_f64()).round() as usize;
                assert_eq!(
                    expected_latency,
                    os.round_trip_latency_samples() + expected_la,
                    "latency formula mismatch for sr={} os={:?} la={}ms",
                    sr.as_u32(),
                    os,
                    lookahead_ms
                );

                // Fire a moderate impulse well below threshold (0.25 linear = 50 Pa @ 140 dB SPL).
                let total = expected_latency + 256;
                let mut in_l = vec![0.0f32; total];
                let mut in_r = vec![0.0f32; total];
                let fire_idx = 37usize;
                let amp_pa = (0.25 * spl_to_pa(140.0)) as f32;
                in_l[fire_idx] = amp_pa;
                in_r[fire_idx] = amp_pa;

                let (out_l, out_r) = render_stereo(&mut node, sr, &in_l, &in_r, DEFAULT_BLOCK_SIZE);

                let (peak_idx_l, peak_val_l) = out_l
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
                    .unwrap();
                let (peak_idx_r, _) = out_r
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
                    .unwrap();

                assert_eq!(
                    peak_idx_l,
                    fire_idx + expected_latency,
                    "left impulse peak misaligned for sr={} os={:?} la={}ms (peak_val={})",
                    sr.as_u32(),
                    os,
                    lookahead_ms,
                    peak_val_l
                );
                assert_eq!(peak_idx_r, fire_idx + expected_latency);
            }
        }
    }
}

#[test]
fn pa_to_dbfs_calibration_is_accurate() {
    let sr = SampleRate::HZ_48000;
    for sens_spl in [120.0, 140.0, 160.0] {
        let mut node = GameFeelMaster::new(
            GameFeelMasterConfig {
                oversample_factor: OversampleFactor::X4,
                lookahead_ms: 2.0,
            },
            GameFeelMasterParams {
                mic_sensitivity_spl_db: sens_spl,
                mic_overload: 0.0,
                transient_attack: 0.0,
                sub_punch_db: 0.0,
                true_peak_dbtp: -1.0,
                ..GameFeelMasterParams::default()
            },
        )
        .unwrap();
        node.prepare(&prep(sr, DEFAULT_BLOCK_SIZE)).unwrap();

        // Feed a 1 kHz sine at -12 dBFS relative to mic_sensitivity_spl_db (well below glue & limiter).
        let target_lin = db_to_lin(-12.0);
        let peak_pa = target_lin * spl_to_pa(sens_spl);
        let n = 4096usize;
        let mut in_l = vec![0.0f32; n];
        let mut in_r = vec![0.0f32; n];
        for i in 0..n {
            let s = (peak_pa * sin(TAU * 1000.0 * (i as f64) / sr.as_f64())) as f32;
            in_l[i] = s;
            in_r[i] = s;
        }

        let (out_l, out_r) = render_stereo(&mut node, sr, &in_l, &in_r, DEFAULT_BLOCK_SIZE);
        // Measure steady-state peak after latency + settling.
        let peak_l = out_l[512..]
            .iter()
            .fold(0.0f64, |m, &x| m.max((x as f64).abs()));
        let peak_r = out_r[512..]
            .iter()
            .fold(0.0f64, |m, &x| m.max((x as f64).abs()));

        let err_db_l = (lin_to_db(peak_l) - (-12.0)).abs();
        let err_db_r = (lin_to_db(peak_r) - (-12.0)).abs();
        assert!(
            err_db_l < 0.05 && err_db_r < 0.05,
            "calibration error too large at {sens_spl} dB SPL: peak_l={peak_l} ({err_db_l} dB), peak_r={peak_r} ({err_db_r} dB)"
        );
    }
}

#[test]
fn true_peak_ceiling_enforced_under_overload_and_intersample_peaks() {
    let sr = SampleRate::HZ_48000;
    let ref_pa = spl_to_pa(140.0);

    for ceiling_db in [-1.0, -3.0, -6.0, -12.0] {
        // Lookahead modes (0.5 ms, 2.0 ms) must strictly enforce 4x inter-sample true-peak ceiling
        // across sudden +30 dB blast steps, Fs/4 inter-sample peaks, and dense tones.
        for lookahead_ms in [0.5, 2.0] {
            let mut node = GameFeelMaster::new(
                GameFeelMasterConfig {
                    oversample_factor: OversampleFactor::X4,
                    lookahead_ms,
                },
                GameFeelMasterParams {
                    mic_sensitivity_spl_db: 140.0,
                    mic_overload: 0.35,
                    transient_attack: 0.5,
                    sub_punch_db: 12.0,
                    sub_start_hz: 90.0,
                    sub_end_hz: 40.0,
                    sub_decay_ms: 75.0,
                    true_peak_dbtp: ceiling_db,
                },
            )
            .unwrap();
            node.prepare(&prep(sr, DEFAULT_BLOCK_SIZE)).unwrap();

            // Build brutal test signal:
            // - First section: +30 dB blast transient (31.6x full scale!)
            // - Second section: worst-case Fs/4 (12 kHz) cosine at 45 deg phase (+20 dB inter-sample peak)
            // - Third section: loud 1 kHz sine (+18 dB)
            let n = 8192usize;
            let mut in_l = vec![0.0f32; n];
            let mut in_r = vec![0.0f32; n];
            for i in 0..n {
                let sig = if i < 2048 {
                    let t = i as f64 / sr.as_f64();
                    31.6 * ref_pa * (-t / 0.008).exp() * (1.0 - t / 0.004)
                } else if i < 5120 {
                    // Worst-case Fs/4 inter-sample peak signal: cos(pi/2 * i - pi/4)
                    10.0 * ref_pa * cos(0.5 * PI * (i as f64) - 0.25 * PI)
                } else {
                    8.0 * ref_pa * sin(TAU * 1000.0 * (i as f64) / sr.as_f64())
                };
                in_l[i] = sig as f32;
                in_r[i] = (sig * 0.9) as f32;
            }

            let (out_l, out_r) = render_stereo(&mut node, sr, &in_l, &in_r, DEFAULT_BLOCK_SIZE);
            let sp_l = out_l.iter().fold(0.0f64, |m, &x| m.max((x as f64).abs()));
            let sp_r = out_r.iter().fold(0.0f64, |m, &x| m.max((x as f64).abs()));
            let (tp_l, idx_l) = measure_true_peak_4x(&out_l);
            let (tp_r, idx_r) = measure_true_peak_4x(&out_r);
            let (tp_max, tp_idx) = if tp_l >= tp_r {
                (tp_l, idx_l)
            } else {
                (tp_r, idx_r)
            };
            let tp_db = lin_to_db(tp_max);
            let sp_db = lin_to_db(sp_l.max(sp_r));

            assert!(
                sp_db <= ceiling_db + 0.05,
                "sample peak {sp_db:.3} dBFS exceeded ceiling {ceiling_db:.1} (lookahead={lookahead_ms}ms)"
            );
            assert!(
                tp_db <= ceiling_db + 0.1,
                "true peak {tp_db:.3} dBTP at idx={tp_idx} (sample_peak={sp_db:.3} dBFS) exceeded ceiling {ceiling_db:.1} + 0.1 dB (lookahead={lookahead_ms}ms)"
            );
            assert!(
                tp_db > ceiling_db - 6.0,
                "output overly attenuated: {tp_db:.3} dBTP vs ceiling {ceiling_db:.1}"
            );
        }

        // Zero-lookahead mode (0.0 ms): enforces strict sample-peak ceiling everywhere and
        // steady-state 4x true-peak ceiling on the continuous Fs/4 inter-sample section.
        {
            let mut node = GameFeelMaster::new(
                GameFeelMasterConfig {
                    oversample_factor: OversampleFactor::X4,
                    lookahead_ms: 0.0,
                },
                GameFeelMasterParams {
                    mic_sensitivity_spl_db: 140.0,
                    mic_overload: 0.35,
                    true_peak_dbtp: ceiling_db,
                    ..GameFeelMasterParams::default()
                },
            )
            .unwrap();
            node.prepare(&prep(sr, DEFAULT_BLOCK_SIZE)).unwrap();
            let n = 4096usize;
            let in_l: Vec<f32> = (0..n)
                .map(|i| (10.0 * ref_pa * cos(0.5 * PI * (i as f64) - 0.25 * PI)) as f32)
                .collect();
            let (out_l, out_r) = render_stereo(&mut node, sr, &in_l, &in_l, DEFAULT_BLOCK_SIZE);
            let sp = out_l
                .iter()
                .chain(out_r.iter())
                .fold(0.0f64, |m, &x| m.max((x as f64).abs()));
            assert!(
                lin_to_db(sp) <= ceiling_db + 0.05,
                "zero-lookahead sample peak exceeded ceiling {ceiling_db:.1}"
            );
            // Steady-state inter-sample peak after initial 128-sample step transient.
            let (tp_ss, _) = measure_true_peak_4x(&out_l[128..]);
            assert!(
                lin_to_db(tp_ss) <= ceiling_db + 0.1,
                "zero-lookahead steady-state true peak {:.3} exceeded ceiling {ceiling_db:.1} + 0.1 dB",
                lin_to_db(tp_ss)
            );
        }
    }
}

#[test]
fn sub_punch_activates_on_transient_and_sweeps_downward() {
    let sr = SampleRate::HZ_48000;
    let ref_pa = spl_to_pa(140.0);
    let n = 12000usize; // 250 ms

    // High-frequency (2.5 kHz) sharp 4 ms transient burst — zero native energy below 200 Hz!
    let mut in_l = vec![0.0f32; n];
    let mut in_r = vec![0.0f32; n];
    for i in 100..300 {
        let env = (-(i as f64 - 100.0) / 50.0).exp();
        let s = (0.45 * ref_pa * env * sin(TAU * 2500.0 * (i as f64) / sr.as_f64())) as f32;
        in_l[i] = s;
        in_r[i] = s;
    }

    let mut dry_master = GameFeelMaster::new(
        GameFeelMasterConfig::default(),
        GameFeelMasterParams {
            sub_punch_db: 0.0,
            ..GameFeelMasterParams::default()
        },
    )
    .unwrap();
    dry_master.prepare(&prep(sr, DEFAULT_BLOCK_SIZE)).unwrap();
    let (dry_l, _) = render_stereo(&mut dry_master, sr, &in_l, &in_r, DEFAULT_BLOCK_SIZE);

    let mut punch_master = GameFeelMaster::new(
        GameFeelMasterConfig::default(),
        GameFeelMasterParams {
            sub_punch_db: 12.0,
            sub_start_hz: 100.0,
            sub_end_hz: 40.0,
            sub_decay_ms: 80.0,
            ..GameFeelMasterParams::default()
        },
    )
    .unwrap();
    punch_master.prepare(&prep(sr, DEFAULT_BLOCK_SIZE)).unwrap();
    let (punch_l, _) = render_stereo(&mut punch_master, sr, &in_l, &in_r, DEFAULT_BLOCK_SIZE);

    // Measure sub-band energy (30..130 Hz) via direct DFT over the post-onset tail (samples 400..6000).
    let band_energy = |sig: &[f32], f_lo: f64, f_hi: f64| -> f64 {
        let slice = &sig[400..6000];
        let mut energy = 0.0;
        let mut f = f_lo;
        while f <= f_hi {
            let mut re = 0.0;
            let mut im = 0.0;
            for (k, &x) in slice.iter().enumerate() {
                let ang = TAU * f * (k as f64) / sr.as_f64();
                re += (x as f64) * cos(ang);
                im += (x as f64) * sin(ang);
            }
            energy += re * re + im * im;
            f += 5.0;
        }
        energy
    };

    let sub_dry = band_energy(&dry_l, 35.0, 120.0);
    let sub_punch = band_energy(&punch_l, 35.0, 120.0);
    assert!(
        sub_punch > sub_dry * 100.0 + 1.0,
        "sub punch failed to generate strong low-frequency energy: dry={sub_dry}, punch={sub_punch}"
    );

    // Verify pitch sweeps downward: early window (250..1200) has higher zero-crossing rate than late window (2000..4500).
    let zcr = |slice: &[f32]| -> f64 {
        let mut crossings = 0usize;
        for w in slice.windows(2) {
            if (w[0] >= 0.0 && w[1] < 0.0) || (w[0] < 0.0 && w[1] >= 0.0) {
                crossings += 1;
            }
        }
        (crossings as f64) * 0.5 * sr.as_f64() / (slice.len() as f64)
    };
    let diff: Vec<f32> = punch_l
        .iter()
        .zip(dry_l.iter())
        .map(|(p, d)| p - d)
        .collect();
    let f_early = zcr(&diff[450..1650]);
    let f_late = zcr(&diff[2400..5000]);
    assert!(
        f_early > f_late + 10.0,
        "expected downward sub pitch sweep: f_early={f_early:.1} Hz, f_late={f_late:.1} Hz"
    );
}

#[test]
fn transient_shaper_and_asymmetric_overload_behave_as_designed() {
    let sr = SampleRate::HZ_48000;
    let ref_pa = spl_to_pa(140.0);
    let n = 4096usize;

    // 1. Transient shaper: sharp onset + sustain
    let mut in_l = vec![0.0f32; n];
    for (i, slot) in in_l.iter_mut().enumerate().skip(200) {
        let env = if i < 600 { 0.2 } else { 0.05 };
        *slot = (env * ref_pa * sin(TAU * 800.0 * (i as f64) / sr.as_f64())) as f32;
    }

    let run_trans = |amt: f64| -> f32 {
        let mut m = GameFeelMaster::new(
            GameFeelMasterConfig::default(),
            GameFeelMasterParams {
                transient_attack: amt,
                ..GameFeelMasterParams::default()
            },
        )
        .unwrap();
        m.prepare(&prep(sr, DEFAULT_BLOCK_SIZE)).unwrap();
        let (out, _) = render_stereo(&mut m, sr, &in_l, &in_l, DEFAULT_BLOCK_SIZE);
        out[200..750]
            .iter()
            .fold(0.0f32, |acc, &x| acc.max(x.abs()))
    };
    let peak_cut = run_trans(-0.8);
    let peak_flat = run_trans(0.0);
    let peak_boost = run_trans(0.8);
    assert!(
        peak_boost > peak_flat * 1.25 && peak_cut < peak_flat * 0.85,
        "transient shaper failed: cut={peak_cut}, flat={peak_flat}, boost={peak_boost}"
    );

    // 2. Asymmetric capsule overload: positive vs negative peak asymmetry on symmetric hot sine
    let mut hot = vec![0.0f32; n];
    for (i, slot) in hot.iter_mut().enumerate() {
        *slot = (1.5 * ref_pa * sin(TAU * 300.0 * (i as f64) / sr.as_f64())) as f32;
    }
    let mut ov_node = GameFeelMaster::new(
        GameFeelMasterConfig {
            oversample_factor: OversampleFactor::X4,
            lookahead_ms: 2.0,
        },
        GameFeelMasterParams {
            mic_overload: 0.9,
            true_peak_dbtp: 0.0,
            ..GameFeelMasterParams::default()
        },
    )
    .unwrap();
    ov_node.prepare(&prep(sr, DEFAULT_BLOCK_SIZE)).unwrap();
    let (ov_out, _) = render_stereo(&mut ov_node, sr, &hot, &hot, DEFAULT_BLOCK_SIZE);
    let max_pos = ov_out[1024..].iter().copied().fold(0.0f32, f32::max);
    let max_neg = ov_out[1024..].iter().copied().fold(0.0f32, f32::min).abs();
    assert!(
        (max_pos - max_neg).abs() > 0.05,
        "expected asymmetric saturation between + and - peaks: max_pos={max_pos}, max_neg={max_neg}"
    );

    // 3. Multiband glue compressor: compresses hot mid-band signal above -3 dBFS without hitting limiter
    let mut glue_node = GameFeelMaster::new(
        GameFeelMasterConfig {
            oversample_factor: OversampleFactor::X1,
            lookahead_ms: 2.0,
        },
        GameFeelMasterParams {
            mic_sensitivity_spl_db: 140.0,
            mic_overload: 0.0,
            transient_attack: 0.0,
            sub_punch_db: 0.0,
            true_peak_dbtp: 0.0,
            ..GameFeelMasterParams::default()
        },
    )
    .unwrap();
    glue_node.prepare(&prep(sr, DEFAULT_BLOCK_SIZE)).unwrap();
    // Feed a 700 Hz sine at -1.5 dBFS (above -3 dBFS glue threshold, below 0 dBTP limiter)
    let target_amp = db_to_lin(-1.5);
    let hot_mid: Vec<f32> = (0..n)
        .map(|i| (target_amp * ref_pa * sin(TAU * 700.0 * (i as f64) / sr.as_f64())) as f32)
        .collect();
    let (glue_out, _) = render_stereo(&mut glue_node, sr, &hot_mid, &hot_mid, DEFAULT_BLOCK_SIZE);
    let glue_peak = glue_out[2048..]
        .iter()
        .fold(0.0f64, |m, &x| m.max((x as f64).abs()));
    assert!(
        glue_peak < target_amp * 0.985,
        "multiband glue compressor should attenuate -1.5 dBFS tone: in={target_amp:.3}, out={glue_peak:.3}"
    );
}

#[test]
fn determinism_reset_and_extreme_parameter_stability() {
    let sr = SampleRate::HZ_48000;
    let n = 2048usize;
    let mut in_l = vec![0.0f32; n];
    let mut in_r = vec![0.0f32; n];
    for i in 0..n {
        // 45 kPa muzzle blast pressure + rapid alternating spikes
        in_l[i] = if i % 17 == 0 {
            45_000.0
        } else {
            -12_000.0 * ((i as f32) * 0.3).sin()
        };
        in_r[i] = -in_l[i] * 0.7;
    }

    let cfg = GameFeelMasterConfig {
        oversample_factor: OversampleFactor::X4,
        lookahead_ms: 2.0,
    };
    let params = GameFeelMasterParams {
        mic_sensitivity_spl_db: 138.0,
        mic_overload: 0.75,
        transient_attack: 0.85,
        sub_punch_db: 15.0,
        sub_start_hz: 110.0,
        sub_end_hz: 35.0,
        sub_decay_ms: 60.0,
        true_peak_dbtp: -1.0,
    };

    let mut a = GameFeelMaster::new(cfg.clone(), params.clone()).unwrap();
    let mut b = GameFeelMaster::new(cfg, params).unwrap();
    a.prepare(&prep(sr, DEFAULT_BLOCK_SIZE)).unwrap();
    b.prepare(&prep(sr, DEFAULT_BLOCK_SIZE)).unwrap();

    let (al1, ar1) = render_stereo(&mut a, sr, &in_l, &in_r, DEFAULT_BLOCK_SIZE);
    let (bl1, br1) = render_stereo(&mut b, sr, &in_l, &in_r, DEFAULT_BLOCK_SIZE);
    assert_eq!(al1, bl1);
    assert_eq!(ar1, br1);

    a.reset();
    let (al2, ar2) = render_stereo(&mut a, sr, &in_l, &in_r, DEFAULT_BLOCK_SIZE);
    assert_eq!(al1, al2);
    assert_eq!(ar1, ar2);

    // Extreme boundary combinations: zero NaN/Inf.
    let extreme_params = [
        GameFeelMasterParams {
            mic_sensitivity_spl_db: 60.0,
            mic_overload: 1.0,
            transient_attack: 1.0,
            sub_punch_db: 18.0,
            sub_start_hz: 250.0,
            sub_end_hz: 15.0,
            sub_decay_ms: 10.0,
            true_peak_dbtp: -24.0,
        },
        GameFeelMasterParams {
            mic_sensitivity_spl_db: 200.0,
            mic_overload: 0.0,
            transient_attack: -1.0,
            sub_punch_db: 0.0,
            sub_start_hz: 30.0,
            sub_end_hz: 150.0,
            sub_decay_ms: 500.0,
            true_peak_dbtp: 0.0,
        },
    ];
    for p in extreme_params {
        for os in [OversampleFactor::X1, OversampleFactor::X8] {
            for la in [0.0, 10.0] {
                let mut m = GameFeelMaster::new(
                    GameFeelMasterConfig {
                        oversample_factor: os,
                        lookahead_ms: la,
                    },
                    p.clone(),
                )
                .unwrap();
                m.prepare(&prep(sr, DEFAULT_BLOCK_SIZE)).unwrap();
                let (ol, or) = render_stereo(&mut m, sr, &in_l, &in_r, DEFAULT_BLOCK_SIZE);
                assert!(ol.iter().all(|s| s.is_finite()));
                assert!(or.iter().all(|s| s.is_finite()));
            }
        }
    }
}

#[test]
fn oversampled_master_suppresses_hf_aliasing_foldback_below_minus_75db() {
    // Regression guard for Stage 2 steep 95-tap Kaiser polyphase FIR oversampler:
    // Drive GameFeelMaster hard into mic_overload with a high-frequency tone (17,530 Hz @ 48 kHz)
    // whose 2nd/3rd harmonics (35,060 Hz & 52,590 Hz) would fold back to 12,940 Hz & 4,590 Hz
    // without steep >90 dB stopband decimation!
    let sr = SampleRate::HZ_48000;
    let ref_pa = spl_to_pa(140.0);
    let f0 = 17_530.0;
    let n = 16_384usize;

    let in_l: Vec<f32> = (0..n)
        .map(|i| (2.5 * ref_pa * sin(TAU * f0 * (i as f64) / sr.as_f64())) as f32)
        .collect();

    let mut master = GameFeelMaster::new(
        GameFeelMasterConfig {
            oversample_factor: OversampleFactor::X4,
            lookahead_ms: 2.0,
        },
        GameFeelMasterParams {
            mic_sensitivity_spl_db: 140.0,
            mic_overload: 0.85,
            transient_attack: 0.0,
            sub_punch_db: 0.0,
            true_peak_dbtp: -1.0,
            ..GameFeelMasterParams::default()
        },
    )
    .unwrap();
    master.prepare(&prep(sr, DEFAULT_BLOCK_SIZE)).unwrap();
    let (out_l, _) = render_stereo(&mut master, sr, &in_l, &in_l, DEFAULT_BLOCK_SIZE);

    let seg = &out_l[4096..];
    let dft_mag = |freq_hz: f64| -> f64 {
        let m = seg.len();
        let inv_m = 1.0 / ((m - 1) as f64);
        let omega = TAU * freq_hz / sr.as_f64();
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for (k, &x) in seg.iter().enumerate() {
            let w = 0.5 * (1.0 - cos(TAU * (k as f64) * inv_m));
            let s = (x as f64) * w;
            let ph = omega * (k as f64);
            re += s * cos(ph);
            im -= s * sin(ph);
        }
        (re * re + im * im).sqrt()
    };

    let mag_fund = dft_mag(f0);
    let mag_fold2 = dft_mag(sr.as_f64() - 2.0 * f0); // 12,940 Hz
    let mag_fold3 = dft_mag(3.0 * f0 - sr.as_f64()); // 4,590 Hz
    let alias_db2 = lin_to_db(mag_fold2 / mag_fund.max(1.0e-15));
    let alias_db3 = lin_to_db(mag_fold3 / mag_fund.max(1.0e-15));

    assert!(
        alias_db2 < -75.0 && alias_db3 < -75.0,
        "4x GameFeelMaster aliasing foldback must stay < -75 dB: fold2(12.94kHz)={alias_db2:.1} dB, fold3(4.59kHz)={alias_db3:.1} dB"
    );
}
