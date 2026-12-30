use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::time::{SystemTime, UNIX_EPOCH};

use physfx_core::math::{cos, sin};
use physfx_core::signal::{ChannelCount, SampleRate};
use physfx_io::{
    BextMetadata, CueMarker, DecodedAudio, IoError, LoopRegion, ManifestEntry, WavBitDepth,
    WavWriteOptions, inspect_wav_chunks, read_audio_bytes, read_audio_file, read_manifest,
    resample_audio, sha256_hex, write_manifest, write_wav_file, write_wav_to_writer,
};

fn unique_temp_path(name: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time after unix epoch")
        .as_nanos();
    let pid = std::process::id();
    std::env::temp_dir().join(format!("physfx_io_test_{pid}_{nanos}_{name}"))
}

fn generate_sine(sr: u32, freq_hz: f64, amplitude: f64, frames: usize) -> Vec<f32> {
    (0..frames)
        .map(|n| {
            let t = (n as f64) / f64::from(sr);
            (amplitude * sin(TAU * freq_hz * t)) as f32
        })
        .collect()
}

/// Computes exact single-frequency DFT amplitude (2/N * |X(f)|) at arbitrary frequency `freq_hz`.
fn dft_tone_amplitude(samples: &[f32], sr: u32, freq_hz: f64) -> f64 {
    let n = samples.len() as f64;
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    for (i, &x) in samples.iter().enumerate() {
        let phase = TAU * freq_hz * (i as f64) / f64::from(sr);
        re += f64::from(x) * cos(phase);
        im -= f64::from(x) * sin(phase);
    }
    2.0 * (re * re + im * im).sqrt() / n
}

// ============================================================================
// 1. Round-trip WAV write -> symphonia decode (Pcm16, Pcm24, F32; mono/stereo)
// ============================================================================

#[test]
fn wav_round_trip_all_bit_depths_mono_and_stereo() {
    let cases = [
        (
            WavBitDepth::Pcm16,
            SampleRate::HZ_44100,
            ChannelCount::Mono,
            1.5e-4_f32,
        ),
        (
            WavBitDepth::Pcm16,
            SampleRate::HZ_48000,
            ChannelCount::Stereo,
            1.5e-4_f32,
        ),
        (
            WavBitDepth::Pcm24,
            SampleRate::HZ_48000,
            ChannelCount::Mono,
            2.0e-6_f32,
        ),
        (
            WavBitDepth::Pcm24,
            SampleRate::HZ_96000,
            ChannelCount::Stereo,
            2.0e-6_f32,
        ),
        (
            WavBitDepth::F32,
            SampleRate::HZ_44100,
            ChannelCount::Mono,
            0.0_f32,
        ),
        (
            WavBitDepth::F32,
            SampleRate::HZ_96000,
            ChannelCount::Stereo,
            0.0_f32,
        ),
    ];

    let frames = 2048usize;

    for (bit_depth, sample_rate, channels, max_err) in cases {
        let left = generate_sine(sample_rate.as_u32(), 440.0, 0.85, frames);
        let right = generate_sine(sample_rate.as_u32(), 1320.0, 0.60, frames);
        let input_slices: Vec<&[f32]> = match channels {
            ChannelCount::Mono => vec![left.as_slice()],
            ChannelCount::Stereo => vec![left.as_slice(), right.as_slice()],
        };

        let opts = WavWriteOptions {
            sample_rate,
            channels,
            bit_depth,
            loop_region: None,
            cue_markers: Vec::new(),
            bext: None,
        };

        let mut wav_bytes = Vec::new();
        write_wav_to_writer(&mut wav_bytes, &input_slices, &opts, 0xCAFE_BABE)
            .expect("write_wav_to_writer succeeds");

        // Decode from memory via symphonia
        let decoded =
            read_audio_bytes(&wav_bytes, Some("wav")).expect("symphonia decodes in-memory WAV");
        assert_eq!(decoded.sample_rate, sample_rate);
        assert_eq!(decoded.channels, channels);
        assert_eq!(decoded.frames(), frames);

        for (ch_idx, (expected, actual)) in
            input_slices.iter().zip(decoded.planes.iter()).enumerate()
        {
            let mut worst_err = 0.0f32;
            for (&e, &a) in expected.iter().zip(actual.iter()) {
                let err = (e - a).abs();
                if err > worst_err {
                    worst_err = err;
                }
            }
            assert!(
                worst_err <= max_err,
                "bit_depth={bit_depth:?} sr={} ch={ch_idx}: worst error {worst_err} > {max_err}",
                sample_rate.as_u32()
            );

            // For F32, verify bit-exact sample identity.
            if bit_depth == WavBitDepth::F32 {
                for (i, (&e, &a)) in expected.iter().zip(actual.iter()).enumerate() {
                    assert_eq!(
                        e.to_bits(),
                        a.to_bits(),
                        "F32 bit mismatch at ch={ch_idx} frame={i}"
                    );
                }
            }
        }

        // For stereo, explicitly verify distinct channel separation (no swap or mono collapse).
        if channels == ChannelCount::Stereo {
            let l_440 = dft_tone_amplitude(&decoded.planes[0], sample_rate.as_u32(), 440.0);
            let l_1320 = dft_tone_amplitude(&decoded.planes[0], sample_rate.as_u32(), 1320.0);
            let r_440 = dft_tone_amplitude(&decoded.planes[1], sample_rate.as_u32(), 440.0);
            let r_1320 = dft_tone_amplitude(&decoded.planes[1], sample_rate.as_u32(), 1320.0);
            assert!(
                l_440 > 0.80 && l_1320 < 0.02,
                "left channel bleed/swap: 440={l_440}, 1320={l_1320}"
            );
            assert!(
                r_1320 > 0.55 && r_440 < 0.02,
                "right channel bleed/swap: 440={r_440}, 1320={r_1320}"
            );
        }
    }
}

#[test]
fn wav_file_disk_round_trip_with_all_metadata_chunks() {
    let path = unique_temp_path("full_metadata.wav");
    let frames = 1024usize;
    let left = generate_sine(48_000, 1000.0, 0.75, frames);
    let right = generate_sine(48_000, 2000.0, 0.5, frames);

    let opts = WavWriteOptions {
        sample_rate: SampleRate::HZ_48000,
        channels: ChannelCount::Stereo,
        bit_depth: WavBitDepth::F32,
        loop_region: Some(LoopRegion {
            start_sample: 128,
            end_sample: 896,
            midi_unity_note: 60,
            midi_pitch_fraction: 0x4000_0000,
        }),
        cue_markers: vec![
            CueMarker {
                id: 1,
                sample_offset: 32,
                label: "muzzle".into(), // 6 bytes + NUL = 7 + 4 = 11 (odd -> padded!)
            },
            CueMarker {
                id: 2,
                sample_offset: 512,
                label: "crack".into(), // 5 bytes + NUL = 6 + 4 = 10 (even -> unpadded)
            },
        ],
        bext: Some(BextMetadata {
            description: "5.56mm rifle downrange test".into(),
            originator: "physfx".into(),
            originator_reference: "REF-0001".into(),
            patch_sha256: sha256_hex(b"patch-content"),
            seed: 42019,
        }),
    };

    write_wav_file(&path, &[&left, &right], &opts, 999).expect("write_wav_file succeeds");

    // Symphonia must decode the full-metadata WAV cleanly with exact frame count.
    let decoded = read_audio_file(&path).expect("read_audio_file decodes WAV");
    assert_eq!(decoded.sample_rate, SampleRate::HZ_48000);
    assert_eq!(decoded.channels, ChannelCount::Stereo);
    assert_eq!(decoded.frames(), frames);
    assert_eq!(decoded.planes[0], left);
    assert_eq!(decoded.planes[1], right);

    let _ = std::fs::remove_file(&path);
}

// ============================================================================
// 2. Binary RIFF chunk parser assertions (offsets, values, word alignment)
// ============================================================================

#[test]
fn binary_riff_chunks_exact_layout_and_even_padding_f32() {
    let frames = 100usize;
    let mono = generate_sine(48_000, 480.0, 0.5, frames);
    let patch_hash = sha256_hex(b"{\"schema_version\":\"2.0\"}");

    let opts = WavWriteOptions {
        sample_rate: SampleRate::HZ_48000,
        channels: ChannelCount::Mono,
        bit_depth: WavBitDepth::F32,
        loop_region: Some(LoopRegion {
            start_sample: 10,
            end_sample: 90,
            midi_unity_note: 69,
            midi_pitch_fraction: 123_456,
        }),
        cue_markers: vec![
            CueMarker {
                id: 10,
                sample_offset: 12,
                label: "oddlab".into(), // len 6 -> subchunk size = 4 + 6 + 1 = 11 (odd!)
            },
            CueMarker {
                id: 20,
                sample_offset: 77,
                label: "evenl".into(), // len 5 -> subchunk size = 4 + 5 + 1 = 10 (even!)
            },
        ],
        bext: Some(BextMetadata {
            description: "Artillery Blast".into(),
            originator: "physfx-engine".into(),
            originator_reference: "ARTY-01".into(),
            patch_sha256: patch_hash.clone(),
            seed: 777_888,
        }),
    };

    let mut bytes = Vec::new();
    write_wav_to_writer(&mut bytes, &[&mono], &opts, 12345).expect("write succeeds");

    // Raw RIFF header assertions
    assert_eq!(&bytes[0..4], b"RIFF");
    let declared_riff_size = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    assert_eq!(8 + declared_riff_size as usize, bytes.len());
    assert_eq!(&bytes[8..12], b"WAVE");

    // Inspect via helper
    let info = inspect_wav_chunks(&bytes).expect("inspect_wav_chunks succeeds");
    assert_eq!(info.riff_size, declared_riff_size);

    let chunk_ids: Vec<&[u8; 4]> = info.chunks.iter().map(|c| &c.id).collect();
    assert_eq!(
        chunk_ids,
        vec![
            b"fmt ", b"fact", b"bext", b"data", b"smpl", b"cue ", b"LIST"
        ]
    );

    // Every top-level chunk MUST start on an even byte offset (RIFF 2-byte word alignment).
    for c in &info.chunks {
        assert_eq!(
            c.offset % 2,
            0,
            "chunk {:?} starts at odd offset {}",
            c.id,
            c.offset
        );
        if c.has_pad_byte {
            assert_eq!(
                bytes[c.data_offset + c.size as usize],
                0u8,
                "pad byte for chunk {:?} must be 0x00",
                c.id
            );
        }
    }

    // `fmt ` chunk assertions (IEEE Float = 3, 18 bytes with cbSize = 0)
    assert_eq!(info.chunks[0].offset, 12);
    assert_eq!(info.chunks[0].size, 18);
    assert_eq!(info.fmt.format_tag, 3);
    assert_eq!(info.fmt.channels, 1);
    assert_eq!(info.fmt.sample_rate, 48_000);
    assert_eq!(info.fmt.block_align, 4);
    assert_eq!(info.fmt.avg_bytes_per_sec, 48_000 * 4);
    assert_eq!(info.fmt.bits_per_sample, 32);
    assert_eq!(info.fmt.extra_size, Some(0));

    // `fact` chunk assertions (immediately after 18-byte `fmt ` -> offset 12 + 8 + 18 = 38)
    assert_eq!(info.chunks[1].offset, 38);
    assert_eq!(info.chunks[1].size, 4);
    assert_eq!(info.fact_sample_length, Some(frames as u32));

    // `bext` chunk raw byte-offset assertions (starts at 38 + 8 + 4 = 50)
    let bext_rec = &info.chunks[2];
    assert_eq!(bext_rec.offset, 50);
    let bext_raw = &bytes[bext_rec.data_offset..bext_rec.data_offset + bext_rec.size as usize];
    assert!(bext_raw.len() > 602);
    assert_eq!(&bext_raw[0..15], b"Artillery Blast");
    assert!(bext_raw[15..256].iter().all(|&b| b == 0));
    assert_eq!(&bext_raw[256..269], b"physfx-engine");
    assert!(bext_raw[269..288].iter().all(|&b| b == 0));
    assert_eq!(&bext_raw[288..295], b"ARTY-01");
    assert!(bext_raw[295..320].iter().all(|&b| b == 0));
    assert_eq!(&bext_raw[320..330], b"1970-01-01");
    assert_eq!(&bext_raw[330..338], b"00:00:00");
    assert_eq!(
        u64::from_le_bytes(bext_raw[338..346].try_into().unwrap()),
        0
    );
    assert_eq!(
        u16::from_le_bytes(bext_raw[346..348].try_into().unwrap()),
        1
    );
    assert!(
        bext_raw[348..412].iter().any(|&b| b != 0),
        "UMID should be non-zero hash"
    );
    assert!(
        bext_raw[412..602].iter().all(|&b| b == 0),
        "190-byte reserved must be zero"
    );

    let bext = info.bext.as_ref().expect("bext parsed");
    assert_eq!(bext.description, "Artillery Blast");
    assert_eq!(bext.originator, "physfx-engine");
    assert_eq!(bext.originator_reference, "ARTY-01");
    assert_eq!(bext.version, 1);
    assert_eq!(bext.time_reference, 0);
    assert!(
        bext.coding_history
            .contains(&format!("patch_sha256={patch_hash}")),
        "CodingHistory missing patch_sha256: {}",
        bext.coding_history
    );
    assert!(
        bext.coding_history.contains("seed=777888"),
        "CodingHistory missing seed: {}",
        bext.coding_history
    );

    // `data` chunk assertions
    assert_eq!(info.data_size, (frames * 4) as u32);

    // `smpl` chunk assertions (exact 60 bytes: 36-byte header + 24-byte loop)
    let smpl_rec = &info.chunks[4];
    assert_eq!(smpl_rec.size, 60);
    let smpl = info.smpl.as_ref().expect("smpl parsed");
    assert_eq!(smpl.sample_period, 1_000_000_000 / 48_000);
    assert_eq!(smpl.midi_unity_note, 69);
    assert_eq!(smpl.midi_pitch_fraction, 123_456);
    assert_eq!(smpl.loops.len(), 1);
    assert_eq!(smpl.loops[0].identifier, 0);
    assert_eq!(smpl.loops[0].loop_type, 0);
    assert_eq!(smpl.loops[0].start, 10);
    assert_eq!(smpl.loops[0].end, 90);
    assert_eq!(smpl.loops[0].fraction, 0);
    assert_eq!(smpl.loops[0].play_count, 0);

    // `cue ` chunk assertions (4 + 2 * 24 = 52 bytes)
    let cue_rec = &info.chunks[5];
    assert_eq!(cue_rec.size, 52);
    assert_eq!(info.cue_points.len(), 2);
    assert_eq!(info.cue_points[0].id, 10);
    assert_eq!(info.cue_points[0].position, 12);
    assert_eq!(&info.cue_points[0].fcc_chunk, b"data");
    assert_eq!(info.cue_points[0].chunk_start, 0);
    assert_eq!(info.cue_points[0].block_start, 0);
    assert_eq!(info.cue_points[0].sample_offset, 12);
    assert_eq!(info.cue_points[1].id, 20);
    assert_eq!(info.cue_points[1].position, 77);
    assert_eq!(info.cue_points[1].sample_offset, 77);

    // `LIST/adtl/labl` chunk assertions including raw byte padding check!
    let list_rec = &info.chunks[6];
    let list_raw = &bytes[list_rec.data_offset..list_rec.data_offset + list_rec.size as usize];
    assert_eq!(&list_raw[0..4], b"adtl");
    // Subchunk 0: "labl" + size=11 + id=10 + "oddlab\0" + pad=0x00 -> 20 bytes
    assert_eq!(&list_raw[4..8], b"labl");
    assert_eq!(u32::from_le_bytes(list_raw[8..12].try_into().unwrap()), 11);
    assert_eq!(u32::from_le_bytes(list_raw[12..16].try_into().unwrap()), 10);
    assert_eq!(&list_raw[16..23], b"oddlab\0");
    assert_eq!(list_raw[23], 0x00); // word-alignment pad byte
    // Subchunk 1 starts at even offset 24: "labl" + size=10 + id=20 + "evenl\0" -> 18 bytes
    assert_eq!(&list_raw[24..28], b"labl");
    assert_eq!(u32::from_le_bytes(list_raw[28..32].try_into().unwrap()), 10);
    assert_eq!(u32::from_le_bytes(list_raw[32..36].try_into().unwrap()), 20);
    assert_eq!(&list_raw[36..42], b"evenl\0");
    assert_eq!(list_raw.len(), 42);

    assert_eq!(info.labels.len(), 2);
    assert_eq!(info.labels[0].cue_point_id, 10);
    assert_eq!(info.labels[0].label, "oddlab");
    assert_eq!(info.labels[1].cue_point_id, 20);
    assert_eq!(info.labels[1].label, "evenl");
}

#[test]
fn odd_sized_pcm24_mono_data_chunk_is_word_aligned_before_trailing_chunks() {
    // 17 mono PCM24 frames = 51 bytes (ODD!) -> MUST emit 1 pad byte before `smpl`/`cue `.
    let frames = 17usize;
    let mono = generate_sine(44_100, 1000.0, 0.5, frames);
    let opts = WavWriteOptions {
        sample_rate: SampleRate::HZ_44100,
        channels: ChannelCount::Mono,
        bit_depth: WavBitDepth::Pcm24,
        loop_region: Some(LoopRegion {
            start_sample: 0,
            end_sample: 16,
            midi_unity_note: 60,
            midi_pitch_fraction: 0,
        }),
        cue_markers: vec![CueMarker {
            id: 1,
            sample_offset: 5,
            label: "hit".into(),
        }],
        bext: None,
    };

    let mut bytes = Vec::new();
    write_wav_to_writer(&mut bytes, &[&mono], &opts, 0).expect("write succeeds");

    let info = inspect_wav_chunks(&bytes).expect("inspect succeeds");
    assert_eq!(8 + info.riff_size as usize, bytes.len());
    // PCM format_tag == 1, 16-byte fmt chunk, NO fact chunk
    assert_eq!(info.fmt.format_tag, 1);
    assert_eq!(info.fmt.bits_per_sample, 24);
    assert_eq!(info.fmt.block_align, 3);
    assert_eq!(info.fmt.extra_size, None);
    assert_eq!(info.fact_sample_length, None);

    let data_rec = info
        .chunks
        .iter()
        .find(|c| &c.id == b"data")
        .expect("data chunk");
    assert_eq!(data_rec.size, 51);
    assert!(data_rec.has_pad_byte);
    assert_eq!(bytes[data_rec.data_offset + 51], 0u8);

    let smpl_rec = info
        .chunks
        .iter()
        .find(|c| &c.id == b"smpl")
        .expect("smpl chunk");
    assert_eq!(smpl_rec.offset, data_rec.data_offset + 52);
    assert_eq!(smpl_rec.offset % 2, 0);

    // Symphonia must also decode all 17 frames accurately without reading the pad byte or `smpl`.
    let decoded = read_audio_bytes(&bytes, Some("wav")).expect("symphonia decodes odd PCM24");
    assert_eq!(decoded.frames(), 17);
    assert_eq!(decoded.sample_rate, SampleRate::HZ_44100);
    assert_eq!(decoded.channels, ChannelCount::Mono);
    for (&expected, &actual) in mono.iter().zip(decoded.planes[0].iter()) {
        assert!((expected - actual).abs() < 2.0e-6);
    }
}

// ============================================================================
// 3. Pcm16 TPDF dithering: determinism & distortion reduction vs truncation
// ============================================================================

#[test]
fn pcm16_tpdf_dither_is_deterministic_and_seed_sensitive() {
    let mono = generate_sine(48_000, 1000.0, 0.25, 1024);
    let opts = WavWriteOptions {
        sample_rate: SampleRate::HZ_48000,
        channels: ChannelCount::Mono,
        bit_depth: WavBitDepth::Pcm16,
        loop_region: Some(LoopRegion {
            start_sample: 0,
            end_sample: 1023,
            midi_unity_note: 60,
            midi_pitch_fraction: 0,
        }),
        cue_markers: vec![CueMarker {
            id: 1,
            sample_offset: 100,
            label: "peak".into(),
        }],
        bext: Some(BextMetadata {
            description: "Determinism check".into(),
            originator: "physfx".into(),
            originator_reference: "DET-1".into(),
            patch_sha256: sha256_hex(b"det"),
            seed: 42,
        }),
    };

    let mut run_a = Vec::new();
    let mut run_b = Vec::new();
    let mut run_diff_seed = Vec::new();

    write_wav_to_writer(&mut run_a, &[&mono], &opts, 0x1234_5678).unwrap();
    write_wav_to_writer(&mut run_b, &[&mono], &opts, 0x1234_5678).unwrap();
    write_wav_to_writer(&mut run_diff_seed, &[&mono], &opts, 0x8765_4321).unwrap();

    assert_eq!(
        run_a, run_b,
        "identical inputs + seed MUST be bit-identical"
    );
    assert_ne!(
        run_a, run_diff_seed,
        "different dither_seed MUST produce different dithered LSBs"
    );
}

#[test]
fn pcm16_tpdf_dither_reduces_quantization_distortion_vs_truncation() {
    let sr = 48_000u32;
    let frames = 48_000usize; // 1.0 second -> exact 1 Hz DFT resolution
    let freq_hz = 1000.0;

    // Case A: Low-level 2-LSB sine wave (~-84 dBFS).
    // Plain truncation creates strong odd-harmonic distortion (3kHz, 5kHz, 7kHz, 9kHz),
    // whereas TPDF dithering decorrelates the quantization error so harmonic spurs collapse.
    let low_amp = 2.0 / 32_767.0;
    let signal = generate_sine(sr, freq_hz, low_amp, frames);

    let truncated: Vec<f32> = signal
        .iter()
        .map(|&s| {
            let q = (f64::from(s) * 32_767.0).trunc() as i16;
            (f64::from(q) / 32_768.0) as f32
        })
        .collect();

    let opts = WavWriteOptions {
        sample_rate: SampleRate(sr),
        channels: ChannelCount::Mono,
        bit_depth: WavBitDepth::Pcm16,
        loop_region: None,
        cue_markers: Vec::new(),
        bext: None,
    };
    let mut wav_bytes = Vec::new();
    write_wav_to_writer(&mut wav_bytes, &[&signal], &opts, 2026).unwrap();
    let dithered = read_audio_bytes(&wav_bytes, Some("wav"))
        .unwrap()
        .planes
        .remove(0);

    let harmonics = [3.0 * freq_hz, 5.0 * freq_hz, 7.0 * freq_hz, 9.0 * freq_hz];
    let trunc_fund = dft_tone_amplitude(&truncated, sr, freq_hz);
    let dither_fund = dft_tone_amplitude(&dithered, sr, freq_hz);

    let trunc_harm_rms = (harmonics
        .iter()
        .map(|&h| dft_tone_amplitude(&truncated, sr, h).powi(2))
        .sum::<f64>())
    .sqrt();
    let dither_harm_rms = (harmonics
        .iter()
        .map(|&h| dft_tone_amplitude(&dithered, sr, h).powi(2))
        .sum::<f64>())
    .sqrt();

    let trunc_thd = trunc_harm_rms / trunc_fund;
    let dither_thd = dither_harm_rms / dither_fund;

    assert!(
        dither_thd < trunc_thd * 0.1,
        "expected TPDF dither THD ({dither_thd:.5}) to be >20 dB below truncation THD ({trunc_thd:.5})"
    );
    // Fundamental amplitude should also be recovered accurately (not attenuated like truncation).
    assert!(
        (dither_fund - low_amp).abs() / low_amp < 0.05,
        "TPDF dither should preserve fundamental amplitude: expected {low_amp:.6e}, got {dither_fund:.6e}"
    );

    // Case B: Sub-LSB sine wave (0.4 LSB): truncation produces exact silence, while TPDF
    // preserves the tone cleanly above the noise floor.
    let sub_lsb_amp = 0.4 / 32_767.0;
    let sub_signal = generate_sine(sr, freq_hz, sub_lsb_amp, frames);
    let sub_trunc_max = sub_signal
        .iter()
        .map(|&s| (f64::from(s) * 32_767.0).trunc() as i16)
        .map(i16::unsigned_abs)
        .max()
        .unwrap();
    assert_eq!(sub_trunc_max, 0, "0.4 LSB sine truncates to all zeros");

    let mut sub_wav = Vec::new();
    write_wav_to_writer(&mut sub_wav, &[&sub_signal], &opts, 9001).unwrap();
    let sub_dithered = read_audio_bytes(&sub_wav, Some("wav"))
        .unwrap()
        .planes
        .remove(0);
    let recovered = dft_tone_amplitude(&sub_dithered, sr, freq_hz);
    assert!(
        (recovered - sub_lsb_amp).abs() / sub_lsb_amp < 0.15,
        "TPDF should recover sub-LSB tone: expected {sub_lsb_amp:.6e}, got {recovered:.6e}"
    );
}

// ============================================================================
// 4. NIST FIPS 180-4 SHA-256 test vectors & manifest JSON round-trip
// ============================================================================

#[test]
fn sha256_matches_nist_fips_180_4_test_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    // 56 bytes: forces padding into a second 64-byte block.
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    // 112 bytes: spans three blocks after padding.
    assert_eq!(
        sha256_hex(
            b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno\
              ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
        ),
        "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
    );
    // 1,000,000 'a' bytes (standard NIST long vector).
    let million_a = vec![b'a'; 1_000_000];
    assert_eq!(
        sha256_hex(&million_a),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
    // 55 bytes (exact single-block padding boundary), 56 bytes (2-block boundary), & 64 bytes (exact block boundary).
    assert_eq!(
        sha256_hex(&[b'x'; 55]),
        "d5e285683cd4efc02d021a5c62014694958901005d6f71e89e0989fac77e4072"
    );
    assert_eq!(
        sha256_hex(&[b'x'; 56]),
        "04c26261370ee7541549d16dee320c723e3fd14671e66a099afe0a377c16888e"
    );
    assert_eq!(
        sha256_hex(&[b'x'; 64]),
        "7ce100971f64e7001e8fe5a51973ecdfe1ced42befe7ee8d5fd6219506b5393c"
    );
}

#[test]
fn manifest_write_and_read_round_trip() {
    let path = unique_temp_path("manifest.json");
    let mut macros = BTreeMap::new();
    macros.insert("barrel_length_m".into(), 0.40);
    macros.insert("listener_distance_m".into(), 25.0);

    let entries = vec![ManifestEntry {
        file: "rifle_00.wav".into(),
        stem: "main".into(),
        variation_index: 0,
        seed: 42019,
        patch_sha256: sha256_hex(b"rifle-patch"),
        resolved_macros: macros,
        original_peak_time_s: 0.0348,
        trimmed_peak_time_s: 0.0348,
        physical_arrival_delay_s: Some(0.0729),
        momentary_max_lufs: Some(-14.0),
        integrated_lufs: Some(-21.4),
        fundamental_hz: None,
        loop_region: Some(LoopRegion {
            start_sample: 0,
            end_sample: 47_999,
            midi_unity_note: 60,
            midi_pitch_fraction: 0,
        }),
    }];

    write_manifest(&path, &entries).expect("write_manifest succeeds");
    let raw_json = std::fs::read_to_string(&path).expect("read manifest text");
    assert!(
        raw_json.contains('\n'),
        "manifest should be pretty-printed JSON"
    );
    assert!(raw_json.contains("\"rifle_00.wav\""));

    let loaded = read_manifest(&path).expect("read_manifest succeeds");
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].file, "rifle_00.wav");
    assert_eq!(loaded[0].seed, 42019);
    assert_eq!(loaded[0].patch_sha256, entries[0].patch_sha256);
    assert_eq!(loaded[0].loop_region, entries[0].loop_region);
    assert_eq!(
        loaded[0].resolved_macros.get("barrel_length_m"),
        Some(&0.40)
    );

    let _ = std::fs::remove_file(&path);
}

// ============================================================================
// 5. Resampler tests (`rubato` 44.1 kHz -> 48 kHz frequency preservation & more)
// ============================================================================

#[test]
fn resample_44100_to_48000_preserves_stereo_sine_frequencies_and_phase() {
    let in_sr = SampleRate::HZ_44100;
    let out_sr = SampleRate::HZ_48000;
    let duration_s = 0.5;
    let in_frames = (f64::from(in_sr.as_u32()) * duration_s) as usize; // 22050 frames

    let freq_l = 1000.0;
    let freq_r = 2500.0;
    let amp_l = 0.8;
    let amp_r = 0.6;

    let input = DecodedAudio {
        sample_rate: in_sr,
        channels: ChannelCount::Stereo,
        planes: vec![
            generate_sine(in_sr.as_u32(), freq_l, amp_l, in_frames),
            generate_sine(in_sr.as_u32(), freq_r, amp_r, in_frames),
        ],
    };

    let resampled = resample_audio(&input, out_sr).expect("resample 44.1k -> 48k succeeds");
    assert_eq!(resampled.sample_rate, out_sr);
    assert_eq!(resampled.channels, ChannelCount::Stereo);

    let expected_out_frames = (f64::from(out_sr.as_u32()) * duration_s).round() as usize; // 24000
    assert!(
        resampled.frames().abs_diff(expected_out_frames) <= 2,
        "expected ~{expected_out_frames} frames, got {}",
        resampled.frames()
    );

    // Inspect interior (trim 1024 samples on each end to exclude edge transient of FIR/FFT filter).
    let trim = 1024usize;
    let l_mid = &resampled.planes[0][trim..resampled.frames() - trim];
    let r_mid = &resampled.planes[1][trim..resampled.frames() - trim];

    // Peak tone must be preserved at 1000 Hz (L) and 2500 Hz (R), with negligible off-frequency energy.
    let l_target = dft_tone_amplitude(l_mid, out_sr.as_u32(), freq_l);
    let l_shifted = dft_tone_amplitude(l_mid, out_sr.as_u32(), freq_l * 48_000.0 / 44_100.0);
    let r_target = dft_tone_amplitude(r_mid, out_sr.as_u32(), freq_r);
    let r_shifted = dft_tone_amplitude(r_mid, out_sr.as_u32(), freq_r * 48_000.0 / 44_100.0);

    assert!(
        (l_target - amp_l).abs() < 0.01,
        "left 1kHz amplitude mismatch: expected {amp_l}, got {l_target}"
    );
    assert!(
        l_shifted < 0.01,
        "left channel should NOT have pitch-shifted energy at 1088 Hz: {l_shifted}"
    );
    assert!(
        (r_target - amp_r).abs() < 0.01,
        "right 2.5kHz amplitude mismatch: expected {amp_r}, got {r_target}"
    );
    assert!(
        r_shifted < 0.01,
        "right channel should NOT have pitch-shifted energy at 2721 Hz: {r_shifted}"
    );

    // Fit a pure sinusoid `a*sin(w*t) + b*cos(w*t)` at exact target frequency in the interior.
    // This verifies both purity (SNR > 60 dB, zero frequency drift) and sub-sample delay alignment
    // (< 1 sample residual after rubato's integer-sample delay trimming).
    for (label, plane, freq, expected_amp) in [
        ("left", &resampled.planes[0], freq_l, amp_l),
        ("right", &resampled.planes[1], freq_r, amp_r),
    ] {
        let slice = &plane[trim..resampled.frames() - trim];
        let n = slice.len() as f64;
        let mut s_proj = 0.0f64;
        let mut c_proj = 0.0f64;
        for (k, &x) in slice.iter().enumerate() {
            let idx = (trim + k) as f64;
            let phase = TAU * freq * idx / f64::from(out_sr.as_u32());
            s_proj += f64::from(x) * sin(phase);
            c_proj += f64::from(x) * cos(phase);
        }
        let a = 2.0 * s_proj / n;
        let b = 2.0 * c_proj / n;
        let amp = (a * a + b * b).sqrt();
        let phase_offset_rad = b.atan2(a);
        let delay_samples = phase_offset_rad.abs() * f64::from(out_sr.as_u32()) / (TAU * freq);

        let mut max_residual = 0.0f64;
        for (k, &x) in slice.iter().enumerate() {
            let idx = (trim + k) as f64;
            let phase = TAU * freq * idx / f64::from(out_sr.as_u32());
            let fitted = a * sin(phase) + b * cos(phase);
            max_residual = max_residual.max((f64::from(x) - fitted).abs());
        }

        assert!(
            (amp - expected_amp).abs() < 1.0e-3,
            "{label}: amplitude mismatch: expected {expected_amp}, got {amp}"
        );
        assert!(
            delay_samples < 1.0,
            "{label}: delay mismatch exceeded 1 sample: {delay_samples:.3} samples"
        );
        assert!(
            max_residual < 1.0e-3,
            "{label}: sinusoidal purity residual too high: {max_residual:.6}"
        );
    }
}

#[test]
fn resample_downsample_96000_to_48000_attenuates_above_nyquist() {
    let in_sr = SampleRate::HZ_96000;
    let out_sr = SampleRate::HZ_48000;
    let frames = 24_000usize; // 0.25s

    // Mix a passband tone (2 kHz) and an ultrasonic tone (32 kHz, above 24 kHz output Nyquist).
    let passband = generate_sine(in_sr.as_u32(), 2_000.0, 0.5, frames);
    let ultrasonic = generate_sine(in_sr.as_u32(), 32_000.0, 0.5, frames);
    let mixed: Vec<f32> = passband
        .iter()
        .zip(ultrasonic.iter())
        .map(|(&a, &b)| a + b)
        .collect();

    let input = DecodedAudio {
        sample_rate: in_sr,
        channels: ChannelCount::Mono,
        planes: vec![mixed],
    };
    let resampled = resample_audio(&input, out_sr).expect("downsample 96k -> 48k succeeds");
    let mid = &resampled.planes[0][1024..resampled.frames() - 1024];

    let tone_2k = dft_tone_amplitude(mid, out_sr.as_u32(), 2_000.0);
    // 32 kHz would alias to 48 - 32 = 16 kHz without proper anti-aliasing filtering.
    let alias_16k = dft_tone_amplitude(mid, out_sr.as_u32(), 16_000.0);
    assert!(
        (tone_2k - 0.5).abs() < 0.01,
        "2 kHz passband tone should be preserved: got {tone_2k}"
    );
    assert!(
        alias_16k < 1.0e-3,
        "32 kHz ultrasonic tone must be attenuated below -54 dB at 16 kHz alias: got {alias_16k}"
    );
}

#[test]
fn wav_edge_cases_empty_frames_odd_bext_and_utf8_truncation() {
    // 1. Odd-length `bext` chunk (verify pad byte before `data`) + multi-byte UTF-8 > 256 bytes.
    let long_utf8 = "é".repeat(200); // 400 bytes of 2-byte UTF-8 chars -> must truncate cleanly <= 256
    let opts = WavWriteOptions {
        sample_rate: SampleRate::HZ_48000,
        channels: ChannelCount::Mono,
        bit_depth: WavBitDepth::Pcm16,
        loop_region: None,
        cue_markers: vec![CueMarker {
            id: 42,
            sample_offset: 0,
            label: "a\0b".into(), // embedded NUL stripped cleanly -> "ab"
        }],
        bext: Some(BextMetadata {
            description: long_utf8,
            originator: "physfx".into(),
            originator_reference: "EDGE-1".into(),
            // Choose length so CodingHistory has odd byte length -> odd bext chunk!
            patch_sha256: "abc".into(),
            seed: 7,
        }),
    };

    let mut bytes = Vec::new();
    write_wav_to_writer(&mut bytes, &[&[0.1, -0.2, 0.3, -0.4]], &opts, 55).unwrap();
    let info = inspect_wav_chunks(&bytes).expect("inspect succeeds on odd bext");
    assert_eq!(8 + info.riff_size as usize, bytes.len());
    for chunk in &info.chunks {
        assert_eq!(chunk.offset % 2, 0);
    }
    let bext_rec = info.chunks.iter().find(|c| &c.id == b"bext").unwrap();
    assert_eq!(bext_rec.size % 2, 1, "test requires odd bext chunk size");
    assert!(bext_rec.has_pad_byte);
    assert_eq!(bytes[bext_rec.data_offset + bext_rec.size as usize], 0u8);

    let bext = info.bext.as_ref().unwrap();
    assert_eq!(bext.description.len(), 256); // 128 * 2-byte 'é'
    assert_eq!(info.labels.len(), 1);
    assert_eq!(info.labels[0].label, "ab");

    // Symphonia decodes cleanly even with odd padded `bext` before `data`.
    let decoded = read_audio_bytes(&bytes, Some("wav")).unwrap();
    assert_eq!(decoded.frames(), 4);

    // 2. Zero-frame WAV file writes valid RIFF/WAVE and inspects cleanly.
    let empty_opts = WavWriteOptions {
        sample_rate: SampleRate::HZ_48000,
        channels: ChannelCount::Stereo,
        bit_depth: WavBitDepth::F32,
        loop_region: None,
        cue_markers: Vec::new(),
        bext: None,
    };
    let mut empty_wav = Vec::new();
    write_wav_to_writer(&mut empty_wav, &[&[], &[]], &empty_opts, 0).unwrap();
    let empty_info = inspect_wav_chunks(&empty_wav).unwrap();
    assert_eq!(empty_info.data_size, 0);
    assert_eq!(empty_info.fact_sample_length, Some(0));
    let empty_dec = read_audio_bytes(&empty_wav, Some("wav")).unwrap();
    assert_eq!(empty_dec.frames(), 0);
    assert_eq!(empty_dec.channels, ChannelCount::Stereo);
    assert_eq!(empty_dec.sample_rate, SampleRate::HZ_48000);
}

#[test]
fn resample_edge_cases_identity_empty_and_coprime_fallback() {
    let mono = DecodedAudio {
        sample_rate: SampleRate::HZ_48000,
        channels: ChannelCount::Mono,
        planes: vec![generate_sine(48_000, 1000.0, 0.5, 4800)],
    };

    // Identity sample rate returns an exact clone.
    let same = resample_audio(&mono, SampleRate::HZ_48000).unwrap();
    assert_eq!(same, mono);

    // Empty audio resamples cleanly to empty audio at target rate.
    let empty = DecodedAudio {
        sample_rate: SampleRate::HZ_44100,
        channels: ChannelCount::Stereo,
        planes: vec![Vec::new(), Vec::new()],
    };
    let empty_out = resample_audio(&empty, SampleRate::HZ_48000).unwrap();
    assert_eq!(empty_out.sample_rate, SampleRate::HZ_48000);
    assert_eq!(empty_out.frames(), 0);
    assert_eq!(empty_out.planes.len(), 2);

    // Coprime sample rates (44100 -> 48001) exercise the sinc resampler fallback.
    let coprime_in = DecodedAudio {
        sample_rate: SampleRate::HZ_44100,
        channels: ChannelCount::Mono,
        planes: vec![generate_sine(44_100, 1000.0, 0.7, 11_025)],
    };
    let coprime_out = resample_audio(&coprime_in, SampleRate(48_001))
        .expect("sinc fallback handles coprime sample rates");
    assert_eq!(coprime_out.sample_rate, SampleRate(48_001));
    let mid = &coprime_out.planes[0][512..coprime_out.frames() - 512];
    let tone = dft_tone_amplitude(mid, 48_001, 1000.0);
    assert!(
        (tone - 0.7).abs() < 0.02,
        "coprime sinc fallback should preserve 1kHz tone: got {tone}"
    );
}

// ============================================================================
// 6. Error handling, clamping, and NaN safety
// ============================================================================

#[test]
fn wav_writer_validates_inputs_and_clamps_extreme_values() {
    let base_opts = WavWriteOptions {
        sample_rate: SampleRate::HZ_48000,
        channels: ChannelCount::Stereo,
        bit_depth: WavBitDepth::Pcm16,
        loop_region: None,
        cue_markers: Vec::new(),
        bext: None,
    };

    // Channel count mismatch
    let mut out = Vec::new();
    let err = write_wav_to_writer(&mut out, &[&[0.0; 4]], &base_opts, 0).unwrap_err();
    assert!(matches!(err, IoError::InvalidInput(_)));

    // Unequal stereo channel lengths
    let err = write_wav_to_writer(&mut out, &[&[0.0; 4], &[0.0; 5]], &base_opts, 0).unwrap_err();
    assert!(matches!(err, IoError::InvalidInput(_)));

    // Zero sample rate
    let mut zero_sr = base_opts.clone();
    zero_sr.sample_rate = SampleRate(0);
    let err = write_wav_to_writer(&mut out, &[&[0.0; 4], &[0.0; 4]], &zero_sr, 0).unwrap_err();
    assert!(matches!(err, IoError::InvalidInput(_)));

    // Invalid loop region (start > end)
    let mut bad_loop = base_opts.clone();
    bad_loop.loop_region = Some(LoopRegion {
        start_sample: 100,
        end_sample: 50,
        midi_unity_note: 60,
        midi_pitch_fraction: 0,
    });
    let err = write_wav_to_writer(&mut out, &[&[0.0; 4], &[0.0; 4]], &bad_loop, 0).unwrap_err();
    assert!(matches!(err, IoError::InvalidInput(_)));

    // Out-of-range & NaN samples clamp safely without wraparound in Pcm16 & Pcm24.
    let extreme = [
        2.5_f32,
        -2.5_f32,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
    ];
    for bit_depth in [WavBitDepth::Pcm16, WavBitDepth::Pcm24] {
        let opts = WavWriteOptions {
            sample_rate: SampleRate::HZ_48000,
            channels: ChannelCount::Mono,
            bit_depth,
            loop_region: None,
            cue_markers: Vec::new(),
            bext: None,
        };
        let mut buf = Vec::new();
        write_wav_to_writer(&mut buf, &[&extreme], &opts, 42).unwrap();
        let dec = read_audio_bytes(&buf, Some("wav")).unwrap();
        let s = &dec.planes[0];
        assert!(s[0] > 0.99, "+2.5 must clamp to +FS, got {}", s[0]);
        assert!(s[1] < -0.99, "-2.5 must clamp to -FS, got {}", s[1]);
        assert!(s[2].abs() < 1e-3, "NaN must sanitize near 0, got {}", s[2]);
        assert!(s[3] > 0.99, "+Inf must clamp to +FS, got {}", s[3]);
        assert!(s[4] < -0.99, "-Inf must clamp to -FS, got {}", s[4]);
    }

    // Truncated / non-RIFF buffers are rejected cleanly by inspect_wav_chunks.
    assert!(matches!(
        inspect_wav_chunks(b"short"),
        Err(IoError::Decode(_))
    ));
    assert!(matches!(
        inspect_wav_chunks(b"XXXX\x04\x00\x00\x00WAVE"),
        Err(IoError::Decode(_))
    ));
}
