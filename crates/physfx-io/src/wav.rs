//! Deterministic custom RIFF/WAV writer supporting `fmt `, `fact`, `bext`, `data`, `smpl`,
//! `cue `, and `LIST` (`adtl`/`labl`) chunks.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use physfx_core::math::{clamp, round};
use physfx_core::rng::NodeRng;
use physfx_core::signal::ChannelCount;

use crate::manifest::sha256;
use crate::{BextMetadata, CueMarker, IoError, LoopRegion, WavBitDepth, WavWriteOptions};

const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;

const PCM16_SCALE: f64 = 32_767.0;
const PCM24_SCALE: f64 = 8_388_607.0;

/// Deterministic fixed BWF origination date/time so identical inputs yield bit-identical bytes.
const BEXT_DEFAULT_DATE: &[u8; 10] = b"1970-01-01";
const BEXT_DEFAULT_TIME: &[u8; 8] = b"00:00:00";
const BEXT_VERSION: u16 = 1;
const BEXT_FIXED_HEADER_LEN: usize = 602;

/// Number of interleaved sample bytes buffered per write call while streaming `data`.
const DATA_WRITE_BUF_BYTES: usize = 8192;

impl WavBitDepth {
    #[inline]
    pub(crate) const fn bits_per_sample(self) -> u16 {
        match self {
            Self::Pcm16 => 16,
            Self::Pcm24 => 24,
            Self::F32 => 32,
        }
    }

    #[inline]
    pub(crate) const fn bytes_per_sample(self) -> u16 {
        self.bits_per_sample() / 8
    }

    #[inline]
    pub(crate) const fn format_tag(self) -> u16 {
        match self {
            Self::Pcm16 | Self::Pcm24 => WAVE_FORMAT_PCM,
            Self::F32 => WAVE_FORMAT_IEEE_FLOAT,
        }
    }
}

/// Writes planar mono or stereo `f32` audio buffers to any [`Write`] sink as a standards-compliant
/// RIFF/WAVE stream.
///
/// Output is strictly deterministic: identical audio, options, and `dither_seed` always yield
/// bit-identical WAV bytes.
pub fn write_wav_to_writer<W: Write>(
    writer: &mut W,
    channels: &[&[f32]],
    opts: &WavWriteOptions,
    dither_seed: u64,
) -> Result<(), IoError> {
    let sample_rate = opts.sample_rate.as_u32();
    if sample_rate == 0 {
        return Err(IoError::InvalidInput(
            "sample rate must be greater than zero".into(),
        ));
    }

    let expected_channels = opts.channels.as_usize();
    if channels.len() != expected_channels {
        return Err(IoError::InvalidInput(format!(
            "channel count mismatch: options specify {expected_channels}, got {} slices",
            channels.len()
        )));
    }

    let frames = channels[0].len();
    for (idx, ch) in channels.iter().enumerate().skip(1) {
        if ch.len() != frames {
            return Err(IoError::InvalidInput(format!(
                "channel {idx} length ({}) does not match channel 0 length ({frames})",
                ch.len()
            )));
        }
    }

    if let Some(loop_region) = &opts.loop_region
        && loop_region.start_sample > loop_region.end_sample
    {
        return Err(IoError::InvalidInput(format!(
            "invalid loop region: start_sample ({}) > end_sample ({})",
            loop_region.start_sample, loop_region.end_sample
        )));
    }

    let bytes_per_sample = opts.bit_depth.bytes_per_sample();
    let num_channels_u16 = expected_channels as u16;
    let block_align = num_channels_u16 * bytes_per_sample;
    let avg_bytes_per_sec = sample_rate
        .checked_mul(u32::from(block_align))
        .ok_or_else(|| IoError::InvalidInput("byte rate exceeds u32 range".into()))?;

    // Compute exact payload sizes for every chunk before streaming so we never need `Seek`.
    let fmt_payload = build_fmt_chunk(opts, num_channels_u16, avg_bytes_per_sec, block_align);

    let fact_payload: Option<[u8; 4]> = match opts.bit_depth {
        WavBitDepth::F32 => {
            let frames_u32 = u32::try_from(frames)
                .map_err(|_| IoError::InvalidInput("frame count exceeds WAV u32 limit".into()))?;
            Some(frames_u32.to_le_bytes())
        }
        WavBitDepth::Pcm16 | WavBitDepth::Pcm24 => None,
    };

    let bext_payload = opts.bext.as_ref().map(|bext| build_bext_chunk(bext, opts));

    let data_size_u64 = (frames as u64)
        .checked_mul(u64::from(block_align))
        .ok_or_else(|| IoError::InvalidInput("audio data size overflows u64".into()))?;
    let data_size = u32::try_from(data_size_u64)
        .map_err(|_| IoError::InvalidInput("audio data exceeds 4 GiB RIFF/WAV limit".into()))?;

    let smpl_payload = opts
        .loop_region
        .as_ref()
        .map(|lr| build_smpl_chunk(lr, sample_rate));

    let (cue_payload, adtl_list_payload) = if opts.cue_markers.is_empty() {
        (None, None)
    } else {
        (
            Some(build_cue_chunk(&opts.cue_markers)?),
            Some(build_adtl_list_chunk(&opts.cue_markers)?),
        )
    };

    // Total RIFF payload size = 4 ("WAVE") + sum of padded chunk sizes.
    let mut riff_size: u64 = 4;
    riff_size = add_chunk_total(riff_size, fmt_payload.len())?;
    if let Some(ref fact) = fact_payload {
        riff_size = add_chunk_total(riff_size, fact.len())?;
    }
    if let Some(ref bext) = bext_payload {
        riff_size = add_chunk_total(riff_size, bext.len())?;
    }
    riff_size = add_chunk_total_u32(riff_size, data_size)?;
    if let Some(ref smpl) = smpl_payload {
        riff_size = add_chunk_total(riff_size, smpl.len())?;
    }
    if let Some(ref cue) = cue_payload {
        riff_size = add_chunk_total(riff_size, cue.len())?;
    }
    if let Some(ref list) = adtl_list_payload {
        riff_size = add_chunk_total(riff_size, list.len())?;
    }

    let riff_size_u32 = u32::try_from(riff_size)
        .map_err(|_| IoError::InvalidInput("total WAV file exceeds 4 GiB RIFF limit".into()))?;

    // RIFF header
    writer.write_all(b"RIFF")?;
    writer.write_all(&riff_size_u32.to_le_bytes())?;
    writer.write_all(b"WAVE")?;

    // 1. `fmt ` chunk
    write_chunk(writer, b"fmt ", &fmt_payload)?;

    // 2. `fact` chunk (required for non-PCM IEEE float)
    if let Some(ref fact) = fact_payload {
        write_chunk(writer, b"fact", fact)?;
    }

    // 3. `bext` chunk (EBU Broadcast Wave Format)
    if let Some(ref bext) = bext_payload {
        write_chunk(writer, b"bext", bext)?;
    }

    // 4. `data` chunk (streamed sample payload + optional word-alignment pad)
    writer.write_all(b"data")?;
    writer.write_all(&data_size.to_le_bytes())?;
    write_sample_data(writer, channels, opts.bit_depth, dither_seed)?;
    if data_size & 1 == 1 {
        writer.write_all(&[0u8])?;
    }

    // 5. `smpl` chunk (sampler loop metadata)
    if let Some(ref smpl) = smpl_payload {
        write_chunk(writer, b"smpl", smpl)?;
    }

    // 6. `cue ` + `LIST` (`adtl`/`labl`) chunks (transient/VFX markers & names)
    if let Some(ref cue) = cue_payload {
        write_chunk(writer, b"cue ", cue)?;
    }
    if let Some(ref list) = adtl_list_payload {
        write_chunk(writer, b"LIST", list)?;
    }

    Ok(())
}

/// Writes planar mono or stereo `f32` audio buffers to a `.wav` file on disk.
pub fn write_wav_file(
    path: &Path,
    channels: &[&[f32]],
    opts: &WavWriteOptions,
    dither_seed: u64,
) -> Result<(), IoError> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    write_wav_to_writer(&mut writer, channels, opts, dither_seed)?;
    writer.flush()?;
    Ok(())
}

fn add_chunk_total(acc: u64, payload_len: usize) -> Result<u64, IoError> {
    let payload_u32 = u32::try_from(payload_len)
        .map_err(|_| IoError::InvalidInput("chunk payload exceeds u32 size limit".into()))?;
    add_chunk_total_u32(acc, payload_u32)
}

fn add_chunk_total_u32(acc: u64, payload_len: u32) -> Result<u64, IoError> {
    let padded = u64::from(payload_len) + u64::from(payload_len & 1);
    acc.checked_add(8 + padded)
        .ok_or_else(|| IoError::InvalidInput("RIFF container size overflow".into()))
}

fn write_chunk<W: Write>(writer: &mut W, id: &[u8; 4], payload: &[u8]) -> Result<(), IoError> {
    let size = u32::try_from(payload.len())
        .map_err(|_| IoError::InvalidInput("chunk payload exceeds u32 size limit".into()))?;
    writer.write_all(id)?;
    writer.write_all(&size.to_le_bytes())?;
    writer.write_all(payload)?;
    if payload.len() & 1 == 1 {
        writer.write_all(&[0u8])?;
    }
    Ok(())
}

fn build_fmt_chunk(
    opts: &WavWriteOptions,
    num_channels: u16,
    avg_bytes_per_sec: u32,
    block_align: u16,
) -> Vec<u8> {
    let capacity = match opts.bit_depth {
        WavBitDepth::Pcm16 | WavBitDepth::Pcm24 => 16,
        WavBitDepth::F32 => 18,
    };
    let mut buf = Vec::with_capacity(capacity);
    buf.extend_from_slice(&opts.bit_depth.format_tag().to_le_bytes());
    buf.extend_from_slice(&num_channels.to_le_bytes());
    buf.extend_from_slice(&opts.sample_rate.as_u32().to_le_bytes());
    buf.extend_from_slice(&avg_bytes_per_sec.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&opts.bit_depth.bits_per_sample().to_le_bytes());
    // Per Microsoft WAVE specification, non-PCM formats (`WAVE_FORMAT_IEEE_FLOAT`)
    // include the 2-byte `cbSize = 0` extension size field (18-byte `fmt ` chunk).
    if opts.bit_depth == WavBitDepth::F32 {
        buf.extend_from_slice(&0u16.to_le_bytes());
    }
    buf
}

fn write_fixed_ascii(dst: &mut [u8], text: &str) {
    let mut end = text.len().min(dst.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    dst[..end].copy_from_slice(&text.as_bytes()[..end]);
}

fn derive_deterministic_umid(bext: &BextMetadata, opts: &WavWriteOptions) -> [u8; 64] {
    let mut material = Vec::with_capacity(
        64 + bext.patch_sha256.len()
            + bext.description.len()
            + bext.originator.len()
            + bext.originator_reference.len(),
    );
    material.extend_from_slice(&bext.seed.to_le_bytes());
    material.extend_from_slice(&opts.sample_rate.as_u32().to_le_bytes());
    material.push(opts.channels.as_usize() as u8);
    material.push(opts.bit_depth.bits_per_sample() as u8);
    for field in [
        bext.patch_sha256.as_str(),
        bext.description.as_str(),
        bext.originator.as_str(),
        bext.originator_reference.as_str(),
    ] {
        material.extend_from_slice(&(field.len() as u32).to_le_bytes());
        material.extend_from_slice(field.as_bytes());
    }

    let mut block0 = Vec::with_capacity(18 + material.len());
    block0.extend_from_slice(b"physfx:bext:umid:0");
    block0.extend_from_slice(&material);

    let mut block1 = Vec::with_capacity(18 + material.len());
    block1.extend_from_slice(b"physfx:bext:umid:1");
    block1.extend_from_slice(&material);

    let h0 = sha256(&block0);
    let h1 = sha256(&block1);
    let mut umid = [0u8; 64];
    umid[0..32].copy_from_slice(&h0);
    umid[32..64].copy_from_slice(&h1);
    umid
}

fn build_bext_chunk(bext: &BextMetadata, opts: &WavWriteOptions) -> Vec<u8> {
    let algo = match opts.bit_depth {
        WavBitDepth::Pcm16 | WavBitDepth::Pcm24 => "PCM",
        WavBitDepth::F32 => "IEEE_FLOAT",
    };
    let mode = match opts.channels {
        ChannelCount::Mono => "mono",
        ChannelCount::Stereo => "stereo",
    };
    let coding_history = format!(
        "A={algo},F={},W={},M={mode},T=physfx;patch_sha256={};seed={}\r\n\0",
        opts.sample_rate.as_u32(),
        opts.bit_depth.bits_per_sample(),
        bext.patch_sha256,
        bext.seed,
    );

    let mut buf = vec![0u8; BEXT_FIXED_HEADER_LEN + coding_history.len()];
    // [0..256] Description
    write_fixed_ascii(&mut buf[0..256], &bext.description);
    // [256..288] Originator
    write_fixed_ascii(&mut buf[256..288], &bext.originator);
    // [288..320] OriginatorReference
    write_fixed_ascii(&mut buf[288..320], &bext.originator_reference);
    // [320..330] OriginationDate (YYYY-MM-DD)
    buf[320..330].copy_from_slice(BEXT_DEFAULT_DATE);
    // [330..338] OriginationTime (HH:MM:SS)
    buf[330..338].copy_from_slice(BEXT_DEFAULT_TIME);
    // [338..346] TimeReference (u64 LE = 0)
    buf[338..346].copy_from_slice(&0u64.to_le_bytes());
    // [346..348] Version = 1
    buf[346..348].copy_from_slice(&BEXT_VERSION.to_le_bytes());
    // [348..412] UMID (64 bytes, deterministic)
    let umid = derive_deterministic_umid(bext, opts);
    buf[348..412].copy_from_slice(&umid);
    // [412..602] Reserved (190 zero bytes already initialized)
    // [602..] CodingHistory
    buf[BEXT_FIXED_HEADER_LEN..].copy_from_slice(coding_history.as_bytes());

    buf
}

fn build_smpl_chunk(loop_region: &LoopRegion, sample_rate: u32) -> [u8; 60] {
    let sample_period = 1_000_000_000u32 / sample_rate;
    let mut buf = [0u8; 60];
    // 36-byte sampler header:
    // [0..4]   dwManufacturer = 0
    // [4..8]   dwProduct = 0
    // [8..12]  dwSamplePeriod
    buf[8..12].copy_from_slice(&sample_period.to_le_bytes());
    // [12..16] dwMIDIUnityNote
    buf[12..16].copy_from_slice(&loop_region.midi_unity_note.to_le_bytes());
    // [16..20] dwMIDIPitchFraction
    buf[16..20].copy_from_slice(&loop_region.midi_pitch_fraction.to_le_bytes());
    // [20..24] dwSMPTEFormat = 0
    // [24..28] dwSMPTEOffset = 0
    // [28..32] cSampleLoops = 1
    buf[28..32].copy_from_slice(&1u32.to_le_bytes());
    // [32..36] cbSamplerData = 0

    // 24-byte SampleLoop struct:
    // [36..40] dwIdentifier = 0
    // [40..44] dwType = 0 (forward loop)
    // [44..48] dwStart
    buf[44..48].copy_from_slice(&loop_region.start_sample.to_le_bytes());
    // [48..52] dwEnd
    buf[48..52].copy_from_slice(&loop_region.end_sample.to_le_bytes());
    // [52..56] dwFraction = 0
    // [56..60] dwPlayCount = 0 (infinite)
    buf
}

fn build_cue_chunk(markers: &[CueMarker]) -> Result<Vec<u8>, IoError> {
    let count = u32::try_from(markers.len())
        .map_err(|_| IoError::InvalidInput("too many cue markers".into()))?;
    let total_len = 4usize
        .checked_add(
            markers
                .len()
                .checked_mul(24)
                .ok_or_else(|| IoError::InvalidInput("cue chunk size overflow".into()))?,
        )
        .ok_or_else(|| IoError::InvalidInput("cue chunk size overflow".into()))?;

    let mut buf = Vec::with_capacity(total_len);
    buf.extend_from_slice(&count.to_le_bytes());
    for marker in markers {
        // dwIdentifier
        buf.extend_from_slice(&marker.id.to_le_bytes());
        // dwPosition
        buf.extend_from_slice(&marker.sample_offset.to_le_bytes());
        // fccChunk
        buf.extend_from_slice(b"data");
        // dwChunkStart = 0
        buf.extend_from_slice(&0u32.to_le_bytes());
        // dwBlockStart = 0
        buf.extend_from_slice(&0u32.to_le_bytes());
        // dwSampleOffset
        buf.extend_from_slice(&marker.sample_offset.to_le_bytes());
    }
    Ok(buf)
}

fn build_adtl_list_chunk(markers: &[CueMarker]) -> Result<Vec<u8>, IoError> {
    let mut buf = Vec::with_capacity(4 + markers.len() * 32);
    buf.extend_from_slice(b"adtl");

    for marker in markers {
        // Strip any embedded NUL bytes so the C-string label is never truncated prematurely.
        let clean_bytes: Vec<u8> = marker
            .label
            .as_bytes()
            .iter()
            .copied()
            .filter(|&b| b != 0)
            .collect();
        let subchunk_size = u32::try_from(4 + clean_bytes.len() + 1)
            .map_err(|_| IoError::InvalidInput("cue label exceeds u32 size limit".into()))?;

        buf.extend_from_slice(b"labl");
        buf.extend_from_slice(&subchunk_size.to_le_bytes());
        buf.extend_from_slice(&marker.id.to_le_bytes());
        buf.extend_from_slice(&clean_bytes);
        buf.push(0u8); // NUL terminator
        if subchunk_size & 1 == 1 {
            buf.push(0u8); // RIFF even-byte word-alignment pad
        }
    }

    Ok(buf)
}

#[inline]
fn sanitize_sample_f64(raw: f32) -> f64 {
    if raw.is_nan() {
        0.0
    } else {
        clamp(f64::from(raw), -1.0, 1.0)
    }
}

#[inline]
fn quantize_pcm16_tpdf(raw: f32, rng: &mut NodeRng) -> i16 {
    let sample = sanitize_sample_f64(raw);
    // Triangular PDF dither with peak-to-peak width of 2 LSB (amplitude +/-1 LSB),
    // eliminating both mean and variance signal-dependence in quantization error.
    let tpdf_lsb = rng.next_f64() - rng.next_f64();
    let dithered = clamp(sample + tpdf_lsb / PCM16_SCALE, -1.0, 1.0);
    round(dithered * PCM16_SCALE) as i16
}

#[inline]
fn quantize_pcm24(raw: f32) -> [u8; 3] {
    let sample = sanitize_sample_f64(raw);
    let q = (round(sample * PCM24_SCALE) as i32).clamp(-8_388_608, 8_388_607);
    let le = q.to_le_bytes();
    [le[0], le[1], le[2]]
}

fn write_sample_data<W: Write>(
    writer: &mut W,
    channels: &[&[f32]],
    bit_depth: WavBitDepth,
    dither_seed: u64,
) -> Result<(), IoError> {
    let frames = channels[0].len();
    if frames == 0 {
        return Ok(());
    }

    let mut out = Vec::with_capacity(DATA_WRITE_BUF_BYTES);
    match bit_depth {
        WavBitDepth::Pcm16 => {
            let mut rng = NodeRng::from_seed(NodeRng::derive_seed(
                dither_seed,
                "io.wav.dither",
                "tpdf_pcm16",
                0,
            ));
            for frame in 0..frames {
                for ch in channels {
                    let q = quantize_pcm16_tpdf(ch[frame], &mut rng);
                    out.extend_from_slice(&q.to_le_bytes());
                }
                if out.len() >= DATA_WRITE_BUF_BYTES {
                    writer.write_all(&out)?;
                    out.clear();
                }
            }
        }
        WavBitDepth::Pcm24 => {
            for frame in 0..frames {
                for ch in channels {
                    let bytes = quantize_pcm24(ch[frame]);
                    out.extend_from_slice(&bytes);
                }
                if out.len() >= DATA_WRITE_BUF_BYTES {
                    writer.write_all(&out)?;
                    out.clear();
                }
            }
        }
        WavBitDepth::F32 => {
            for frame in 0..frames {
                for ch in channels {
                    out.extend_from_slice(&ch[frame].to_le_bytes());
                }
                if out.len() >= DATA_WRITE_BUF_BYTES {
                    writer.write_all(&out)?;
                    out.clear();
                }
            }
        }
    }

    if !out.is_empty() {
        writer.write_all(&out)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm24_signed_le_packing_boundaries() {
        assert_eq!(quantize_pcm24(0.0), [0x00, 0x00, 0x00]);
        assert_eq!(quantize_pcm24(1.0), [0xFF, 0xFF, 0x7F]); // +8_388_607
        assert_eq!(quantize_pcm24(-1.0), [0x01, 0x00, 0x80]); // -8_388_607
        assert_eq!(quantize_pcm24(2.0), [0xFF, 0xFF, 0x7F]); // clamped +FS
        assert_eq!(quantize_pcm24(-2.0), [0x01, 0x00, 0x80]); // clamped -FS
        assert_eq!(quantize_pcm24(f32::NAN), [0x00, 0x00, 0x00]);
        // -1 LSB -> 0xFF_FF_FF in 24-bit two's complement
        assert_eq!(
            quantize_pcm24((-1.0 / PCM24_SCALE) as f32),
            [0xFF, 0xFF, 0xFF]
        );
    }

    #[test]
    fn pcm16_tpdf_dither_on_zero_has_bounded_lsb_and_near_zero_mean() {
        let mut rng =
            NodeRng::from_seed(NodeRng::derive_seed(42, "io.wav.dither", "tpdf_pcm16", 0));
        let n = 10_000usize;
        let mut sum = 0i64;
        let mut counts = [0usize; 3]; // -1, 0, +1
        for _ in 0..n {
            let q = quantize_pcm16_tpdf(0.0, &mut rng);
            assert!(
                (-1..=1).contains(&q),
                "dithered zero must stay in [-1, 1], got {q}"
            );
            sum += i64::from(q);
            counts[(q + 1) as usize] += 1;
        }
        let mean = (sum as f64) / (n as f64);
        assert!(
            mean.abs() < 0.02,
            "expected zero-mean TPDF, got mean {mean}"
        );
        // Theoretical TPDF on 0.0: P(-1)=0.125, P(0)=0.75, P(+1)=0.125
        assert!((counts[0] as f64 / n as f64 - 0.125).abs() < 0.02);
        assert!((counts[1] as f64 / n as f64 - 0.75).abs() < 0.02);
        assert!((counts[2] as f64 / n as f64 - 0.125).abs() < 0.02);
    }
}
