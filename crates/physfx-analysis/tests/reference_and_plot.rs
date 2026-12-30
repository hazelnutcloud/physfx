//! Integration tests for onset-aligned reference diff (`reference.rs`) and PNG spectrogram
//! plotter (`plot.rs`) in `physfx-analysis`.

use std::io::Cursor;

use physfx_analysis::{
    AnalysisError, AnalyzeOptions, PlotOptions, analyze_buffer, analyze_with_reference,
    compute_reference_diff, render_diff_spectrogram_png, render_spectrogram_png,
    write_diff_spectrogram_png, write_spectrogram_png,
};
use physfx_core::math::{TAU, db_to_lin, exp, fabs, sin};
use physfx_core::signal::SampleRate;

const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

/// Synthesizes a deterministic multi-band exponentially decaying pulse starting at `onset_s`.
#[allow(clippy::too_many_arguments)]
fn make_multiband_pulse(
    sr: u32,
    duration_s: f64,
    onset_s: f64,
    attack_s: f64,
    decay_tau_s: f64,
    band_amps: [f64; 5],
    gain: f64,
) -> Vec<f32> {
    let n = (duration_s * (sr as f64)) as usize;
    let sr_f = sr as f64;
    // Representative frequencies in sub (<60), bass (60-250), mid (250-2k), high (2k-8k), air (>=8k)
    let freqs = [45.0, 140.0, 900.0, 4200.0, 11500.0];
    let mut out = vec![0.0f32; n];

    for (i, dst) in out.iter_mut().enumerate() {
        let t = (i as f64) / sr_f;
        if t < onset_s {
            continue;
        }
        let dt = t - onset_s;
        let atk = if attack_s > 1.0e-9 && dt < attack_s {
            dt / attack_s
        } else {
            1.0
        };
        let env = atk * exp(-dt / decay_tau_s);

        let mut sample = 0.0f64;
        for (freq, &amp) in freqs.iter().zip(band_amps.iter()) {
            sample += amp * sin(TAU * freq * dt);
        }
        *dst = (sample * env * gain) as f32;
    }
    out
}

/// Decodes PNG bytes via `png::Decoder`, verifies signature and exact `(width, height)` RGB8
/// layout, and returns the decoded RGB8 pixel buffer.
fn decode_and_verify_rgb8_png(bytes: &[u8], expected_w: u32, expected_h: u32) -> Vec<u8> {
    assert!(
        bytes.len() >= 8 && bytes[..8] == PNG_SIGNATURE,
        "invalid PNG signature"
    );

    let decoder = png::Decoder::new(Cursor::new(bytes));
    let mut reader = decoder.read_info().expect("PNG header must decode cleanly");
    let info = reader.info();
    assert_eq!(info.width, expected_w);
    assert_eq!(info.height, expected_h);
    assert_eq!(info.color_type, png::ColorType::Rgb);
    assert_eq!(info.bit_depth, png::BitDepth::Eight);

    let expected_len = (expected_w as usize) * (expected_h as usize) * 3;
    let buf_size = reader
        .output_buffer_size()
        .expect("output buffer size should be known");
    let mut buf = vec![0u8; buf_size];
    let frame_info = reader
        .next_frame(&mut buf)
        .expect("PNG frame must decode cleanly");
    assert_eq!(frame_info.width, expected_w);
    assert_eq!(frame_info.height, expected_h);
    assert_eq!(frame_info.buffer_size(), expected_len);
    buf.truncate(frame_info.buffer_size());
    buf
}

fn rgb_luma_variance(pixels: &[u8], width: usize, y0: usize, y1: usize) -> f64 {
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut count = 0u64;
    for y in y0..y1 {
        for x in 0..width {
            let idx = (y * width + x) * 3;
            let luma = 0.299 * (pixels[idx] as f64)
                + 0.587 * (pixels[idx + 1] as f64)
                + 0.114 * (pixels[idx + 2] as f64);
            sum += luma;
            sum_sq += luma * luma;
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    let mean = sum / (count as f64);
    (sum_sq / (count as f64) - mean * mean).max(0.0)
}

#[test]
fn identical_target_and_reference_yields_exact_zero_losses_and_deltas() {
    let sr = SampleRate::HZ_48000;
    let pulse = make_multiband_pulse(
        sr.as_u32(),
        0.8,
        0.020,
        0.002,
        0.120,
        [0.18, 0.22, 0.20, 0.14, 0.08],
        0.8,
    );

    // Stereo with a slight ITD on right channel to verify multi-channel self-comparison too.
    let mut right = vec![0.0f32; pulse.len()];
    right[12..].copy_from_slice(&pulse[..pulse.len() - 12]);
    let stereo: [&[f32]; 2] = [&pulse, &right];

    let report = analyze_with_reference(&stereo, &stereo, sr, &AnalyzeOptions::default())
        .expect("analyze_with_reference must succeed");

    let diff = &report.reference_diff;
    assert!(diff.enabled);
    assert!(
        fabs(diff.onset_alignment_offset_ms.unwrap()) < 1.0e-12,
        "expected 0.0 ms offset, got {:?}",
        diff.onset_alignment_offset_ms
    );
    assert!(
        diff.mr_stft_loss.unwrap() < 1.0e-12,
        "expected exact 0.0 mr_stft_loss, got {:?}",
        diff.mr_stft_loss
    );
    assert!(
        diff.log_mel_distance.unwrap() < 1.0e-12,
        "expected exact 0.0 log_mel_distance, got {:?}",
        diff.log_mel_distance
    );
    assert!(
        diff.envelope_l1_db.unwrap() < 1.0e-12,
        "expected exact 0.0 envelope_l1_db, got {:?}",
        diff.envelope_l1_db
    );

    let deltas = diff.signed_deltas.as_ref().expect("signed_deltas present");
    assert!(fabs(deltas.momentary_lufs_delta) < 1.0e-12);
    assert!(fabs(deltas.attack_ms_delta) < 1.0e-12);
    assert!(fabs(deltas.decay_t60_ms_delta) < 1.0e-12);
    for d in [
        deltas.onset_band_delta_db.sub,
        deltas.onset_band_delta_db.bass,
        deltas.onset_band_delta_db.mid,
        deltas.onset_band_delta_db.high,
        deltas.onset_band_delta_db.air,
        deltas.body_band_delta_db.sub,
        deltas.body_band_delta_db.bass,
        deltas.body_band_delta_db.mid,
        deltas.body_band_delta_db.high,
        deltas.body_band_delta_db.air,
    ] {
        assert!(fabs(d) < 1.0e-12, "expected 0.0 band delta, got {d}");
    }

    // Also verify standalone compute_reference_diff produces identical metrics.
    let single = analyze_buffer(&stereo, sr, &AnalyzeOptions::default()).unwrap();
    let standalone = compute_reference_diff(&stereo, &stereo, sr, &single, &single).unwrap();
    assert_eq!(standalone.mr_stft_loss, diff.mr_stft_loss);
    assert_eq!(standalone.log_mel_distance, diff.log_mel_distance);
    assert_eq!(standalone.envelope_l1_db, diff.envelope_l1_db);
}

#[test]
fn delayed_identical_pulse_detects_exact_15ms_offset_and_near_zero_aligned_loss() {
    let sr = SampleRate::HZ_48000;
    let delay_samples = 720usize; // exact +15.0 ms at 48 kHz

    let reference = make_multiband_pulse(
        sr.as_u32(),
        0.8,
        0.015,
        0.001,
        0.060,
        [0.15, 0.22, 0.24, 0.18, 0.10],
        0.8,
    );

    // Case A: delayed pulse in an equal-length buffer (trailing 15 ms tail is ~ -116 dB).
    let mut delayed_same_len = vec![0.0f32; reference.len()];
    delayed_same_len[delay_samples..]
        .copy_from_slice(&reference[..reference.len() - delay_samples]);

    let report_pos = analyze_with_reference(
        &[&delayed_same_len],
        &[&reference],
        sr,
        &AnalyzeOptions::default(),
    )
    .expect("delayed reference diff must succeed");

    let diff_pos = &report_pos.reference_diff;
    let offset_ms = diff_pos.onset_alignment_offset_ms.unwrap();
    assert!(
        fabs(offset_ms - 15.0) < 0.05,
        "expected onset offset ≈ +15.0 ms, got {offset_ms:.4} ms"
    );
    assert!(
        diff_pos.mr_stft_loss.unwrap() < 5.0e-3,
        "expected near-zero aligned mr_stft_loss, got {:?}",
        diff_pos.mr_stft_loss
    );
    assert!(
        diff_pos.log_mel_distance.unwrap() < 5.0e-3,
        "expected near-zero aligned log_mel_distance, got {:?}",
        diff_pos.log_mel_distance
    );
    assert!(
        diff_pos.envelope_l1_db.unwrap() < 0.05,
        "expected near-zero aligned envelope_l1_db, got {:?}",
        diff_pos.envelope_l1_db
    );

    // Case B: exact zero-padded delayed pulse (length N + 720) -> exact 0.0 aligned loss.
    let mut delayed_padded = vec![0.0f32; reference.len() + delay_samples];
    delayed_padded[delay_samples..].copy_from_slice(&reference);

    let report_exact = analyze_with_reference(
        &[&delayed_padded],
        &[&reference],
        sr,
        &AnalyzeOptions::default(),
    )
    .expect("padded delayed diff must succeed");
    assert!(
        fabs(
            report_exact
                .reference_diff
                .onset_alignment_offset_ms
                .unwrap()
                - 15.0
        ) < 0.05
    );
    assert!(report_exact.reference_diff.mr_stft_loss.unwrap() < 1.0e-12);
    assert!(report_exact.reference_diff.log_mel_distance.unwrap() < 1.0e-12);
    assert!(report_exact.reference_diff.envelope_l1_db.unwrap() < 1.0e-12);

    // Case C: negative delay (target arrives 15 ms earlier than reference).
    let report_neg = analyze_with_reference(
        &[&reference],
        &[&delayed_padded],
        sr,
        &AnalyzeOptions::default(),
    )
    .expect("negative delay diff must succeed");
    let neg_offset_ms = report_neg.reference_diff.onset_alignment_offset_ms.unwrap();
    assert!(
        fabs(neg_offset_ms + 15.0) < 0.05,
        "expected onset offset ≈ -15.0 ms, got {neg_offset_ms:.4} ms"
    );
    assert!(report_neg.reference_diff.mr_stft_loss.unwrap() < 1.0e-12);

    // Case D: quiet pre-click (-30 dB) before primary blast, shifted by +15 ms -> locks onto primary blast.
    let mut ref_with_preclick = reference.clone();
    for s in ref_with_preclick.iter_mut().take(24) {
        *s += 0.025;
    }
    let mut target_with_preclick = vec![0.0f32; ref_with_preclick.len() + delay_samples];
    target_with_preclick[delay_samples..].copy_from_slice(&ref_with_preclick);

    let report_pre = analyze_with_reference(
        &[&target_with_preclick],
        &[&ref_with_preclick],
        sr,
        &AnalyzeOptions::default(),
    )
    .expect("pre-click delayed diff must succeed");
    assert!(
        fabs(report_pre.reference_diff.onset_alignment_offset_ms.unwrap() - 15.0) < 0.05,
        "expected +15.0 ms alignment despite pre-click, got {:?}",
        report_pre.reference_diff.onset_alignment_offset_ms
    );
    assert!(report_pre.reference_diff.mr_stft_loss.unwrap() < 1.0e-12);
}

#[test]
fn spectral_and_loudness_shift_produces_expected_loss_and_directional_deltas() {
    let sr = SampleRate::HZ_48000;

    // Warm/balanced reference pulse (duration 0.9 s so momentary_max_lufs is populated).
    let reference = make_multiband_pulse(
        sr.as_u32(),
        0.9,
        0.020,
        0.002,
        0.180,
        [0.32, 0.30, 0.18, 0.08, 0.04],
        0.30,
    );

    // Pure +6 dB gain shift first: verify exact +6 dB momentary LUFS & envelope L1 delta.
    let gain_6db = db_to_lin(6.0) as f32;
    let louder_same_spec: Vec<f32> = reference.iter().map(|&s| s * gain_6db).collect();
    let gain_report = analyze_with_reference(
        &[&louder_same_spec],
        &[&reference],
        sr,
        &AnalyzeOptions::default(),
    )
    .expect("+6 dB diff must succeed");
    let gain_diff = &gain_report.reference_diff;
    let gain_deltas = gain_diff.signed_deltas.as_ref().unwrap();
    assert!(gain_diff.mr_stft_loss.unwrap() > 0.2);
    assert!(gain_diff.log_mel_distance.unwrap() > 0.1);
    assert!(
        fabs(gain_diff.envelope_l1_db.unwrap() - 6.0) < 0.25,
        "expected envelope_l1_db ≈ 6.0 dB, got {:?}",
        gain_diff.envelope_l1_db
    );
    assert!(
        fabs(gain_deltas.momentary_lufs_delta - 6.0) < 0.15,
        "expected momentary_lufs_delta ≈ +6.0 dB, got {:.4}",
        gain_deltas.momentary_lufs_delta
    );

    // Brighter + louder (~+6 dB) target with slower attack and longer decay vs reference.
    // Note: keep target amplitude scaled so K-weighted momentary LUFS is ~+6 dB above reference.
    let brighter_target = make_multiband_pulse(
        sr.as_u32(),
        0.9,
        0.020,
        0.008, // slower attack -> positive attack_ms_delta
        0.320, // longer decay -> positive decay_t60_ms_delta
        [0.08, 0.10, 0.20, 0.34, 0.26],
        0.36,
    );

    let report = analyze_with_reference(
        &[&brighter_target],
        &[&reference],
        sr,
        &AnalyzeOptions::default(),
    )
    .expect("brighter target diff must succeed");

    let diff = &report.reference_diff;
    assert!(diff.enabled);
    assert!(
        diff.mr_stft_loss.unwrap() > 0.25,
        "expected strictly positive mr_stft_loss, got {:?}",
        diff.mr_stft_loss
    );
    assert!(
        diff.log_mel_distance.unwrap() > 0.15,
        "expected strictly positive log_mel_distance, got {:?}",
        diff.log_mel_distance
    );
    assert!(
        diff.envelope_l1_db.unwrap() > 1.0,
        "expected strictly positive envelope_l1_db, got {:?}",
        diff.envelope_l1_db
    );

    let deltas = diff.signed_deltas.as_ref().unwrap();
    assert!(
        deltas.momentary_lufs_delta > 3.5 && deltas.momentary_lufs_delta < 9.5,
        "expected positive momentary_lufs_delta (~+6 dB), got {:.2}",
        deltas.momentary_lufs_delta
    );
    assert!(
        deltas.attack_ms_delta > 1.0,
        "expected positive attack_ms_delta, got {:.2}",
        deltas.attack_ms_delta
    );
    assert!(
        deltas.decay_t60_ms_delta > 100.0,
        "expected positive decay_t60_ms_delta, got {:.2}",
        deltas.decay_t60_ms_delta
    );

    // Onset and body signed band deltas: target has MORE high/air and LESS sub/bass.
    assert!(
        deltas.onset_band_delta_db.high > 3.0,
        "expected positive onset high delta, got {:.2}",
        deltas.onset_band_delta_db.high
    );
    assert!(
        deltas.onset_band_delta_db.air > 3.0,
        "expected positive onset air delta, got {:.2}",
        deltas.onset_band_delta_db.air
    );
    assert!(
        deltas.onset_band_delta_db.sub < -3.0,
        "expected negative onset sub delta, got {:.2}",
        deltas.onset_band_delta_db.sub
    );
    assert!(
        deltas.onset_band_delta_db.bass < -3.0,
        "expected negative onset bass delta, got {:.2}",
        deltas.onset_band_delta_db.bass
    );

    assert!(deltas.body_band_delta_db.high > 3.0);
    assert!(deltas.body_band_delta_db.air > 3.0);
    assert!(deltas.body_band_delta_db.sub < -3.0);
    assert!(deltas.body_band_delta_db.bass < -3.0);
}

#[test]
fn short_clip_falls_back_to_peak_rms_50ms_for_momentary_delta() {
    let sr = SampleRate::HZ_48000;
    // 150 ms (< 400 ms) so momentary_max_lufs is None; fallback to peak_rms_50ms_dbfs delta.
    let reference = make_multiband_pulse(
        sr.as_u32(),
        0.15,
        0.010,
        0.001,
        0.050,
        [0.1, 0.2, 0.3, 0.2, 0.1],
        0.25,
    );
    let gain = db_to_lin(6.0) as f32;
    let target: Vec<f32> = reference.iter().map(|&s| s * gain).collect();

    let report =
        analyze_with_reference(&[&target], &[&reference], sr, &AnalyzeOptions::default()).unwrap();
    assert!(report.loudness.momentary_max_lufs.is_none());
    let delta = report
        .reference_diff
        .signed_deltas
        .as_ref()
        .unwrap()
        .momentary_lufs_delta;
    assert!(
        fabs(delta - 6.0) < 0.05,
        "expected +6.0 dB peak_rms_50ms_dbfs fallback delta, got {delta:.4}"
    );
}

#[test]
fn single_and_diff_png_rendering_decodes_cleanly_has_variance_and_is_deterministic() {
    let sr = SampleRate::HZ_48000;
    let opts = PlotOptions {
        width: 512,
        height: 256,
        min_db: -90.0,
        max_db: 0.0,
    };

    let reference = make_multiband_pulse(
        sr.as_u32(),
        0.6,
        0.015,
        0.002,
        0.120,
        [0.30, 0.30, 0.18, 0.06, 0.03],
        0.50,
    );
    let target = make_multiband_pulse(
        sr.as_u32(),
        0.6,
        0.030, // +15 ms delayed & brighter
        0.002,
        0.120,
        [0.05, 0.08, 0.20, 0.35, 0.28],
        0.65,
    );

    // Single spectrogram + waveform PNG (default and custom sizes)
    let png_a = render_spectrogram_png(&[&target], sr, &opts).expect("single PNG must render");
    let png_b =
        render_spectrogram_png(&[&target], sr, &opts).expect("second single PNG must render");
    assert_eq!(png_a, png_b, "single PNG encoding must be bit-identical");

    let pixels = decode_and_verify_rgb8_png(&png_a, opts.width, opts.height);
    let w = opts.width as usize;
    let h = opts.height as usize;
    let wave_var = rgb_luma_variance(&pixels, w, 0, h / 5);
    let spec_var = rgb_luma_variance(&pixels, w, h / 4, h);
    assert!(
        wave_var > 20.0,
        "waveform panel should have non-trivial pixel variance, got {wave_var:.2}"
    );
    assert!(
        spec_var > 50.0,
        "spectrogram panel should have non-trivial pixel variance, got {spec_var:.2}"
    );

    // Default PlotOptions check (1024 x 512)
    let default_opts = PlotOptions::default();
    assert_eq!(default_opts.width, 1024);
    assert_eq!(default_opts.height, 512);
    assert_eq!(default_opts.min_db, -90.0);
    assert_eq!(default_opts.max_db, 0.0);
    let default_png =
        render_spectrogram_png(&[&target], sr, &default_opts).expect("default size PNG");
    let _ = decode_and_verify_rgb8_png(&default_png, 1024, 512);

    // 3-panel aligned diff PNG
    let diff_a = render_diff_spectrogram_png(&[&target], &[&reference], sr, &opts)
        .expect("diff PNG must render");
    let diff_b = render_diff_spectrogram_png(&[&target], &[&reference], sr, &opts)
        .expect("second diff PNG must render");
    assert_eq!(diff_a, diff_b, "diff PNG encoding must be bit-identical");

    let diff_pixels = decode_and_verify_rgb8_png(&diff_a, opts.width, opts.height);
    let panel_h = h / 3;
    let p0_var = rgb_luma_variance(&diff_pixels, w, 2, panel_h - 2);
    let p1_var = rgb_luma_variance(&diff_pixels, w, panel_h + 4, 2 * panel_h - 2);
    let p2_var = rgb_luma_variance(&diff_pixels, w, 2 * panel_h + 4, h - 2);
    assert!(p0_var > 40.0, "target panel variance too low: {p0_var:.2}");
    assert!(
        p1_var > 40.0,
        "reference panel variance too low: {p1_var:.2}"
    );
    assert!(
        p2_var > 40.0,
        "signed diff panel variance too low on distinct signals: {p2_var:.2}"
    );

    // Verify diverging colormap direction: brighter target vs warmer reference yields
    // warm orange (R > B) pixels in high frequencies and cool blue (B > R) in low frequencies.
    let diff_y0 = 2 * panel_h + 4;
    let diff_y1 = h - 2;
    let diff_mid = (diff_y0 + diff_y1) / 2;
    let mut warm_high_pixels = 0u64;
    let mut cool_low_pixels = 0u64;
    for y in diff_y0..diff_mid {
        for x in 2..(w - 2) {
            let idx = (y * w + x) * 3;
            if diff_pixels[idx] > diff_pixels[idx + 2].saturating_add(40) {
                warm_high_pixels += 1;
            }
        }
    }
    for y in diff_mid..diff_y1 {
        for x in 2..(w - 2) {
            let idx = (y * w + x) * 3;
            if diff_pixels[idx + 2] > diff_pixels[idx].saturating_add(40) {
                cool_low_pixels += 1;
            }
        }
    }
    assert!(
        warm_high_pixels > 50,
        "expected warm orange pixels in high-freq diff region, got {warm_high_pixels}"
    );
    assert!(
        cool_low_pixels > 50,
        "expected cool blue pixels in low-freq diff region, got {cool_low_pixels}"
    );

    // Verify self-diff PNG has much lower bottom-panel variance than distinct diff.
    let self_diff_png = render_diff_spectrogram_png(&[&reference], &[&reference], sr, &opts)
        .expect("self-diff PNG must render");
    let self_diff_pixels = decode_and_verify_rgb8_png(&self_diff_png, opts.width, opts.height);
    let self_p2_var = rgb_luma_variance(&self_diff_pixels, w, 2 * panel_h + 4, h - 2);
    assert!(
        self_p2_var < p2_var * 0.25,
        "self-diff bottom panel should be mostly black (var={self_p2_var:.2} vs distinct {p2_var:.2})"
    );

    // Verify file writers write bit-identical bytes.
    let tmp_dir = std::env::temp_dir();
    let single_path = tmp_dir.join("physfx_analysis_test_single.png");
    let diff_path = tmp_dir.join("physfx_analysis_test_diff.png");
    write_spectrogram_png(&single_path, &[&target], sr, &opts).expect("write single PNG");
    write_diff_spectrogram_png(&diff_path, &[&target], &[&reference], sr, &opts)
        .expect("write diff PNG");

    let disk_single = std::fs::read(&single_path).expect("read single PNG back");
    let disk_diff = std::fs::read(&diff_path).expect("read diff PNG back");
    assert_eq!(disk_single, png_a);
    assert_eq!(disk_diff, diff_a);

    let _ = std::fs::remove_file(&single_path);
    let _ = std::fs::remove_file(&diff_path);
}

#[test]
fn reference_and_plot_handle_silent_short_nan_and_invalid_inputs_safely() {
    let sr = SampleRate::HZ_48000;
    let opts = PlotOptions {
        width: 256,
        height: 128,
        min_db: -90.0,
        max_db: 0.0,
    };

    // 1. Silent buffer
    let silent = vec![0.0f32; 4096];
    let silent_report =
        analyze_with_reference(&[&silent], &[&silent], sr, &AnalyzeOptions::default())
            .expect("silent reference diff must not panic");
    assert!(silent_report.reference_diff.enabled);
    assert_eq!(silent_report.reference_diff.mr_stft_loss, Some(0.0));
    assert_eq!(silent_report.reference_diff.log_mel_distance, Some(0.0));
    assert_eq!(silent_report.reference_diff.envelope_l1_db, Some(0.0));
    assert_eq!(
        silent_report.reference_diff.onset_alignment_offset_ms,
        Some(0.0)
    );
    let silent_png = render_spectrogram_png(&[&silent], sr, &opts).unwrap();
    let _ = decode_and_verify_rgb8_png(&silent_png, opts.width, opts.height);
    let silent_diff_png = render_diff_spectrogram_png(&[&silent], &[&silent], sr, &opts).unwrap();
    let _ = decode_and_verify_rgb8_png(&silent_diff_png, opts.width, opts.height);

    // 2. Ultra-short 32-sample buffer (< 256 samples) and 1-sample buffer
    let short_32: Vec<f32> = (0..32)
        .map(|i| (0.6 * sin(TAU * 1000.0 * (i as f64) / 48000.0)) as f32)
        .collect();
    let short_report =
        analyze_with_reference(&[&short_32], &[&short_32], sr, &AnalyzeOptions::default())
            .expect("32-sample reference diff must succeed");
    assert!(short_report.reference_diff.mr_stft_loss.unwrap() < 1.0e-12);
    let short_png = render_spectrogram_png(&[&short_32], sr, &opts).unwrap();
    let _ = decode_and_verify_rgb8_png(&short_png, opts.width, opts.height);
    let short_diff_png =
        render_diff_spectrogram_png(&[&short_32], &[&short_32], sr, &opts).unwrap();
    let _ = decode_and_verify_rgb8_png(&short_diff_png, opts.width, opts.height);

    let one_sample = [0.5f32];
    let one_png = render_spectrogram_png(&[&one_sample], sr, &opts).unwrap();
    let _ = decode_and_verify_rgb8_png(&one_png, opts.width, opts.height);

    // 3. NaN / Inf containing buffer (mixed mono vs stereo)
    let mut dirty = vec![0.0f32; 512];
    for (i, v) in dirty.iter_mut().enumerate() {
        *v = (0.4 * sin(TAU * 440.0 * (i as f64) / 48000.0)) as f32;
    }
    dirty[10] = f32::NAN;
    dirty[25] = f32::INFINITY;
    dirty[40] = f32::NEG_INFINITY;

    let clean_ref = vec![0.25f32; 512];
    let dirty_report = analyze_with_reference(
        &[&dirty, &dirty],
        &[&clean_ref],
        sr,
        &AnalyzeOptions::default(),
    )
    .expect("NaN/Inf buffer diff must not panic");
    assert!(dirty_report.sanity.has_nan_or_inf);
    assert!(
        dirty_report
            .reference_diff
            .mr_stft_loss
            .unwrap()
            .is_finite()
    );
    assert!(
        dirty_report
            .reference_diff
            .log_mel_distance
            .unwrap()
            .is_finite()
    );
    assert!(
        dirty_report
            .reference_diff
            .envelope_l1_db
            .unwrap()
            .is_finite()
    );

    let dirty_png = render_spectrogram_png(&[&dirty], sr, &opts).unwrap();
    let _ = decode_and_verify_rgb8_png(&dirty_png, opts.width, opts.height);
    let dirty_diff_png = render_diff_spectrogram_png(&[&dirty], &[&clean_ref], sr, &opts).unwrap();
    let _ = decode_and_verify_rgb8_png(&dirty_diff_png, opts.width, opts.height);

    // 4. Invalid PlotOptions & invalid audio buffers return clean errors
    assert!(matches!(
        render_spectrogram_png(
            &[&short_32],
            sr,
            &PlotOptions {
                width: 0,
                height: 64,
                min_db: -90.0,
                max_db: 0.0
            }
        ),
        Err(AnalysisError::Plot(_))
    ));
    assert!(matches!(
        render_spectrogram_png(
            &[&short_32],
            sr,
            &PlotOptions {
                width: 64,
                height: 64,
                min_db: 0.0,
                max_db: -90.0
            }
        ),
        Err(AnalysisError::Plot(_))
    ));
    assert!(matches!(
        render_spectrogram_png(&[&[]], sr, &opts),
        Err(AnalysisError::EmptyBuffer)
    ));
    assert!(matches!(
        analyze_with_reference(
            &[&short_32],
            &[&short_32],
            SampleRate(0),
            &AnalyzeOptions::default()
        ),
        Err(AnalysisError::InvalidSampleRate(0))
    ));
    let bad_path = std::env::temp_dir()
        .join("physfx_nonexistent_dir_analysis_test")
        .join("out.png");
    assert!(matches!(
        write_spectrogram_png(&bad_path, &[&short_32], sr, &opts),
        Err(AnalysisError::Io(_))
    ));
}
