//! Unified audio decoding (`symphonia`), offline sample-rate conversion (`rubato`),
//! and binary RIFF/WAVE chunk inspection.

use std::fs::File;
use std::io::Cursor;
use std::path::Path;

use physfx_core::signal::{ChannelCount, SampleRate};
use rubato::audioadapter_buffers::direct::SequentialSliceOfVecs;
use rubato::{
    Async, Fft, FixedAsync, FixedSync, Resampler, SincInterpolationParameters,
    SincInterpolationType, WindowFunction,
};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::{MediaSource, MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;

use crate::IoError;

/// Maximum minimum-block size for the FFT synchronous resampler before falling back to
/// asynchronous sinc resampling (prevents huge FFT sizes on coprime/unusual sample rates).
const MAX_FFT_MIN_BLOCK: usize = 4096;

/// Decoded planar `f32` audio buffer with sample rate and channel layout.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedAudio {
    pub sample_rate: SampleRate,
    pub channels: ChannelCount,
    /// Planar channel buffers (`planes.len() == channels.as_usize()`), all equal length.
    pub planes: Vec<Vec<f32>>,
}

impl DecodedAudio {
    /// Returns the number of sample frames per channel.
    #[inline]
    pub fn frames(&self) -> usize {
        self.planes.first().map_or(0, Vec::len)
    }

    /// Borrows planar channel slices suitable for passing to [`crate::write_wav_to_writer`].
    pub fn as_slices(&self) -> Vec<&[f32]> {
        self.planes.iter().map(Vec::as_slice).collect()
    }
}

/// Decodes a WAV, FLAC, or OGG/Vorbis audio file from disk into planar `f32` buffers.
pub fn read_audio_file(path: &Path) -> Result<DecodedAudio, IoError> {
    let file = File::open(path)?;
    let ext = path.extension().and_then(|e| e.to_str());
    decode_media_source(Box::new(file), ext)
}

/// Decodes an in-memory WAV, FLAC, or OGG/Vorbis byte slice into planar `f32` buffers.
pub fn read_audio_bytes(
    bytes: &[u8],
    extension_hint: Option<&str>,
) -> Result<DecodedAudio, IoError> {
    let cursor = Cursor::new(bytes);
    decode_media_source(Box::new(cursor), extension_hint)
}

fn decode_media_source<'s>(
    source: Box<dyn MediaSource + 's>,
    extension_hint: Option<&str>,
) -> Result<DecodedAudio, IoError> {
    let mss = MediaSourceStream::new(source, MediaSourceStreamOptions::default());

    let mut hint = Hint::new();
    if let Some(ext) = extension_hint {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|err| IoError::Decode(format!("failed to probe audio stream: {err}")))?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| IoError::UnsupportedFormat("no audio track found".into()))?;

    let track_id = track.id;
    let audio_params = track
        .codec_params
        .as_ref()
        .and_then(|cp| cp.audio())
        .ok_or_else(|| IoError::UnsupportedFormat("audio track missing codec parameters".into()))?
        .clone();

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&audio_params, &AudioDecoderOptions::default())
        .map_err(|err| IoError::Decode(format!("failed to create audio decoder: {err}")))?;

    let mut sample_rate = audio_params.sample_rate;
    let mut declared_channels = audio_params
        .channels
        .as_ref()
        .map(|c| c.count())
        .filter(|&count| count > 0);
    let mut planes: Vec<Vec<f32>> = Vec::new();
    let mut scratch: Vec<Vec<f32>> = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(err) => return Err(IoError::Decode(format!("demux error: {err}"))),
        };

        if packet.track_id != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(buf) => buf,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(err) => return Err(IoError::Decode(format!("codec decode error: {err}"))),
        };

        if decoded.is_empty() {
            continue;
        }

        let spec = decoded.spec();
        let nch = decoded.num_planes();

        if sample_rate.is_none() {
            sample_rate = Some(spec.rate());
        }
        if declared_channels.is_none() {
            declared_channels = Some(nch);
        }

        if planes.is_empty() {
            let channel_count = map_channel_count(nch)?;
            planes = vec![Vec::new(); channel_count.as_usize()];
        } else if planes.len() != nch {
            return Err(IoError::Decode(format!(
                "mid-stream channel count change: expected {}, got {nch}",
                planes.len()
            )));
        }

        decoded.copy_to_vecs_planar::<f32>(&mut scratch);
        for (dst, src) in planes.iter_mut().zip(scratch.iter()) {
            dst.extend_from_slice(src);
        }
    }

    let _ = decoder.finalize();

    let sr = sample_rate
        .filter(|&r| r > 0)
        .ok_or_else(|| IoError::Decode("unable to determine audio sample rate".into()))?;
    let nch = declared_channels
        .ok_or_else(|| IoError::Decode("unable to determine audio channel count".into()))?;
    let channels = map_channel_count(nch)?;

    if planes.is_empty() {
        planes = vec![Vec::new(); channels.as_usize()];
    }

    Ok(DecodedAudio {
        sample_rate: SampleRate(sr),
        channels,
        planes,
    })
}

fn map_channel_count(nch: usize) -> Result<ChannelCount, IoError> {
    match nch {
        1 => Ok(ChannelCount::Mono),
        2 => Ok(ChannelCount::Stereo),
        other => Err(IoError::UnsupportedFormat(format!(
            "unsupported channel count: {other} (expected 1 or 2)"
        ))),
    }
}

/// Resamples a [`DecodedAudio`] buffer offline to `target_sr` using `rubato`.
///
/// Uses a linear-phase FFT synchronous resampler (`BlackmanHarris2` window) for standard rational
/// sample-rate ratios, and falls back to high-order sinc interpolation for unusual coprime ratios.
pub fn resample_audio(
    audio: &DecodedAudio,
    target_sr: SampleRate,
) -> Result<DecodedAudio, IoError> {
    let in_sr = audio.sample_rate.as_u32();
    let out_sr = target_sr.as_u32();
    if in_sr == 0 || out_sr == 0 {
        return Err(IoError::InvalidInput(format!(
            "sample rates must be non-zero (in={in_sr}, out={out_sr})"
        )));
    }

    let nch = audio.channels.as_usize();
    if audio.planes.len() != nch {
        return Err(IoError::InvalidInput(format!(
            "planes length ({}) does not match channel count ({nch})",
            audio.planes.len()
        )));
    }
    let input_len = audio.frames();
    for (idx, plane) in audio.planes.iter().enumerate().skip(1) {
        if plane.len() != input_len {
            return Err(IoError::InvalidInput(format!(
                "plane {idx} length ({}) does not match plane 0 length ({input_len})",
                plane.len()
            )));
        }
    }

    if in_sr == out_sr {
        return Ok(audio.clone());
    }

    if input_len == 0 {
        return Ok(DecodedAudio {
            sample_rate: target_sr,
            channels: audio.channels,
            planes: vec![Vec::new(); nch],
        });
    }

    let in_sr_usize = in_sr as usize;
    let out_sr_usize = out_sr as usize;
    let g = gcd_usize(in_sr_usize, out_sr_usize);
    let min_block = (in_sr_usize / g).max(out_sr_usize / g);

    let input_adapter = SequentialSliceOfVecs::new(&audio.planes, nch, input_len)
        .map_err(|err| IoError::Resample(format!("failed to wrap input buffer: {err}")))?;

    let mut out_planes = if min_block <= MAX_FFT_MIN_BLOCK {
        let mut resampler = Fft::<f32>::new(in_sr_usize, out_sr_usize, 1024, nch, FixedSync::Both)
            .map_err(|err| {
                IoError::Resample(format!("failed to construct FFT resampler: {err}"))
            })?;
        run_resampler(&mut resampler, &input_adapter, nch, input_len)?
    } else {
        let ratio = f64::from(out_sr) / f64::from(in_sr);
        let params = SincInterpolationParameters {
            sinc_len: 256,
            f_cutoff: Some(0.95),
            oversampling_factor: 256,
            interpolation: SincInterpolationType::Cubic,
            window: WindowFunction::BlackmanHarris2,
        };
        let mut resampler =
            Async::<f32>::new_sinc(ratio, 1.0, &params, 1024, nch, FixedAsync::Input).map_err(
                |err| IoError::Resample(format!("failed to construct sinc resampler: {err}")),
            )?;
        run_resampler(&mut resampler, &input_adapter, nch, input_len)?
    };

    // Guard against any non-finite numerical edge cases.
    for plane in &mut out_planes {
        for s in plane.iter_mut() {
            if !s.is_finite() {
                *s = 0.0;
            }
        }
    }

    Ok(DecodedAudio {
        sample_rate: target_sr,
        channels: audio.channels,
        planes: out_planes,
    })
}

fn run_resampler<R: Resampler<f32>>(
    resampler: &mut R,
    input_adapter: &SequentialSliceOfVecs<&[Vec<f32>]>,
    nch: usize,
    input_len: usize,
) -> Result<Vec<Vec<f32>>, IoError> {
    let needed_len = resampler.process_all_needed_output_len(input_len);
    let mut out_planes = vec![vec![0.0f32; needed_len]; nch];
    let produced = {
        let mut output_adapter =
            SequentialSliceOfVecs::new_mut(&mut out_planes, nch, needed_len)
                .map_err(|err| IoError::Resample(format!("failed to wrap output buffer: {err}")))?;
        let (_consumed, produced) = resampler
            .process_all_into_buffer(input_adapter, &mut output_adapter, input_len, None)
            .map_err(|err| IoError::Resample(format!("resampling failed: {err}")))?;
        produced
    };
    for plane in &mut out_planes {
        plane.truncate(produced);
    }
    Ok(out_planes)
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

// ============================================================================
// Lightweight RIFF/WAVE binary chunk inspector
// ============================================================================

/// Structural record for a single top-level RIFF chunk inside a WAVE container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RiffChunkRecord {
    pub id: [u8; 4],
    pub offset: usize,
    pub size: u32,
    pub data_offset: usize,
    pub has_pad_byte: bool,
}

/// Parsed fields from the `fmt ` chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WavFormatInfo {
    pub format_tag: u16,
    pub channels: u16,
    pub sample_rate: u32,
    pub avg_bytes_per_sec: u32,
    pub block_align: u16,
    pub bits_per_sample: u16,
    pub extra_size: Option<u16>,
}

/// Parsed fields from an EBU Broadcast Wave Format (`bext`) chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WavBextInfo {
    pub description: String,
    pub originator: String,
    pub originator_reference: String,
    pub origination_date: String,
    pub origination_time: String,
    pub time_reference: u64,
    pub version: u16,
    pub umid: [u8; 64],
    pub coding_history: String,
}

/// Parsed `SampleLoop` struct inside a `smpl` chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WavSampleLoopInfo {
    pub identifier: u32,
    pub loop_type: u32,
    pub start: u32,
    pub end: u32,
    pub fraction: u32,
    pub play_count: u32,
}

/// Parsed fields from a `smpl` (Sampler) chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WavSmplInfo {
    pub manufacturer: u32,
    pub product: u32,
    pub sample_period: u32,
    pub midi_unity_note: u32,
    pub midi_pitch_fraction: u32,
    pub smpte_format: u32,
    pub smpte_offset: u32,
    pub loops: Vec<WavSampleLoopInfo>,
}

/// Parsed cue point entry from a `cue ` chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WavCuePointInfo {
    pub id: u32,
    pub position: u32,
    pub fcc_chunk: [u8; 4],
    pub chunk_start: u32,
    pub block_start: u32,
    pub sample_offset: u32,
}

/// Parsed marker label from a `LIST` (`adtl`) `labl` subchunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WavLabelInfo {
    pub cue_point_id: u32,
    pub label: String,
}

/// Complete structural inspection of a RIFF/WAVE byte buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WavChunkInfo {
    pub riff_size: u32,
    pub chunks: Vec<RiffChunkRecord>,
    pub fmt: WavFormatInfo,
    pub fact_sample_length: Option<u32>,
    pub data_size: u32,
    pub data_offset: usize,
    pub bext: Option<WavBextInfo>,
    pub smpl: Option<WavSmplInfo>,
    pub cue_points: Vec<WavCuePointInfo>,
    pub labels: Vec<WavLabelInfo>,
}

/// Inspects a raw RIFF/WAVE byte buffer and parses `fmt `, `fact`, `data`, `bext`, `smpl`, `cue `,
/// and `LIST` (`adtl`/`labl`) chunks while validating sizes and 2-byte word alignment.
pub fn inspect_wav_chunks(bytes: &[u8]) -> Result<WavChunkInfo, IoError> {
    if bytes.len() < 12 {
        return Err(IoError::Decode(
            "WAV buffer shorter than 12-byte RIFF header".into(),
        ));
    }
    if &bytes[0..4] != b"RIFF" {
        return Err(IoError::Decode("missing RIFF header magic".into()));
    }
    let riff_size = read_u32_le(bytes, 4)?;
    if riff_size < 4 {
        return Err(IoError::Decode(format!("invalid RIFF size: {riff_size}")));
    }
    if &bytes[8..12] != b"WAVE" {
        return Err(IoError::Decode("RIFF form type is not WAVE".into()));
    }

    let riff_end = 8usize
        .checked_add(riff_size as usize)
        .ok_or_else(|| IoError::Decode("RIFF size overflow".into()))?;
    if riff_end > bytes.len() {
        return Err(IoError::Decode(format!(
            "truncated WAV buffer: header declares {} bytes, buffer has {} bytes",
            riff_end,
            bytes.len()
        )));
    }

    let mut chunks = Vec::new();
    let mut fmt_info = None;
    let mut fact_sample_length = None;
    let mut data_info: Option<(u32, usize)> = None;
    let mut bext_info = None;
    let mut smpl_info = None;
    let mut cue_points = Vec::new();
    let mut labels = Vec::new();

    let mut pos = 12usize;
    while pos < riff_end {
        if pos + 8 > riff_end {
            return Err(IoError::Decode(format!(
                "truncated chunk header at byte offset {pos}"
            )));
        }
        let id: [u8; 4] = bytes[pos..pos + 4].try_into().expect("4 bytes");
        let size = read_u32_le(bytes, pos + 4)?;
        let data_offset = pos + 8;
        let data_end = data_offset
            .checked_add(size as usize)
            .ok_or_else(|| IoError::Decode("chunk size overflow".into()))?;
        if data_end > riff_end {
            return Err(IoError::Decode(format!(
                "chunk `{}` at offset {pos} extends past RIFF boundary ({data_end} > {riff_end})",
                String::from_utf8_lossy(&id)
            )));
        }

        let has_pad_byte = (size & 1) == 1;
        let padded_end = if has_pad_byte {
            if data_end + 1 > riff_end {
                return Err(IoError::Decode(format!(
                    "chunk `{}` at offset {pos} missing word-alignment pad byte",
                    String::from_utf8_lossy(&id)
                )));
            }
            data_end + 1
        } else {
            data_end
        };

        let payload = &bytes[data_offset..data_end];
        chunks.push(RiffChunkRecord {
            id,
            offset: pos,
            size,
            data_offset,
            has_pad_byte,
        });

        match &id {
            b"fmt " => fmt_info = Some(parse_fmt_chunk(payload)?),
            b"fact" => {
                if payload.len() < 4 {
                    return Err(IoError::Decode("malformed fact chunk (< 4 bytes)".into()));
                }
                fact_sample_length = Some(read_u32_le(payload, 0)?);
            }
            b"data" => data_info = Some((size, data_offset)),
            b"bext" => bext_info = Some(parse_bext_chunk(payload)?),
            b"smpl" => smpl_info = Some(parse_smpl_chunk(payload)?),
            b"cue " => cue_points = parse_cue_chunk(payload)?,
            b"LIST" => parse_list_chunk(payload, &mut labels)?,
            _ => {}
        }

        pos = padded_end;
    }

    let fmt =
        fmt_info.ok_or_else(|| IoError::Decode("WAV missing required `fmt ` chunk".into()))?;
    let (data_size, data_offset) =
        data_info.ok_or_else(|| IoError::Decode("WAV missing required `data` chunk".into()))?;

    Ok(WavChunkInfo {
        riff_size,
        chunks,
        fmt,
        fact_sample_length,
        data_size,
        data_offset,
        bext: bext_info,
        smpl: smpl_info,
        cue_points,
        labels,
    })
}

fn read_u16_le(buf: &[u8], offset: usize) -> Result<u16, IoError> {
    let slice: [u8; 2] = buf
        .get(offset..offset + 2)
        .ok_or_else(|| IoError::Decode(format!("unexpected EOF reading u16 at offset {offset}")))?
        .try_into()
        .expect("2 bytes");
    Ok(u16::from_le_bytes(slice))
}

fn read_u32_le(buf: &[u8], offset: usize) -> Result<u32, IoError> {
    let slice: [u8; 4] = buf
        .get(offset..offset + 4)
        .ok_or_else(|| IoError::Decode(format!("unexpected EOF reading u32 at offset {offset}")))?
        .try_into()
        .expect("4 bytes");
    Ok(u32::from_le_bytes(slice))
}

fn read_u64_le(buf: &[u8], offset: usize) -> Result<u64, IoError> {
    let slice: [u8; 8] = buf
        .get(offset..offset + 8)
        .ok_or_else(|| IoError::Decode(format!("unexpected EOF reading u64 at offset {offset}")))?
        .try_into()
        .expect("8 bytes");
    Ok(u64::from_le_bytes(slice))
}

fn decode_nul_padded_str(slice: &[u8]) -> String {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

fn parse_fmt_chunk(payload: &[u8]) -> Result<WavFormatInfo, IoError> {
    if payload.len() < 16 {
        return Err(IoError::Decode(format!(
            "malformed `fmt ` chunk: expected >= 16 bytes, got {}",
            payload.len()
        )));
    }
    let extra_size = if payload.len() >= 18 {
        Some(read_u16_le(payload, 16)?)
    } else {
        None
    };
    Ok(WavFormatInfo {
        format_tag: read_u16_le(payload, 0)?,
        channels: read_u16_le(payload, 2)?,
        sample_rate: read_u32_le(payload, 4)?,
        avg_bytes_per_sec: read_u32_le(payload, 8)?,
        block_align: read_u16_le(payload, 12)?,
        bits_per_sample: read_u16_le(payload, 14)?,
        extra_size,
    })
}

fn parse_bext_chunk(payload: &[u8]) -> Result<WavBextInfo, IoError> {
    if payload.len() < 602 {
        return Err(IoError::Decode(format!(
            "malformed `bext` chunk: expected >= 602 bytes, got {}",
            payload.len()
        )));
    }
    let mut umid = [0u8; 64];
    umid.copy_from_slice(&payload[348..412]);

    Ok(WavBextInfo {
        description: decode_nul_padded_str(&payload[0..256]),
        originator: decode_nul_padded_str(&payload[256..288]),
        originator_reference: decode_nul_padded_str(&payload[288..320]),
        origination_date: decode_nul_padded_str(&payload[320..330]),
        origination_time: decode_nul_padded_str(&payload[330..338]),
        time_reference: read_u64_le(payload, 338)?,
        version: read_u16_le(payload, 346)?,
        umid,
        coding_history: decode_nul_padded_str(&payload[602..]),
    })
}

fn parse_smpl_chunk(payload: &[u8]) -> Result<WavSmplInfo, IoError> {
    if payload.len() < 36 {
        return Err(IoError::Decode(format!(
            "malformed `smpl` chunk: expected >= 36 bytes, got {}",
            payload.len()
        )));
    }
    let num_loops = read_u32_le(payload, 28)? as usize;
    let needed = 36usize
        .checked_add(
            num_loops
                .checked_mul(24)
                .ok_or_else(|| IoError::Decode("smpl loop count overflow".into()))?,
        )
        .ok_or_else(|| IoError::Decode("smpl size overflow".into()))?;
    if payload.len() < needed {
        return Err(IoError::Decode(format!(
            "truncated `smpl` chunk: expected {needed} bytes for {num_loops} loops, got {}",
            payload.len()
        )));
    }

    let mut loops = Vec::with_capacity(num_loops);
    for i in 0..num_loops {
        let base = 36 + i * 24;
        loops.push(WavSampleLoopInfo {
            identifier: read_u32_le(payload, base)?,
            loop_type: read_u32_le(payload, base + 4)?,
            start: read_u32_le(payload, base + 8)?,
            end: read_u32_le(payload, base + 12)?,
            fraction: read_u32_le(payload, base + 16)?,
            play_count: read_u32_le(payload, base + 20)?,
        });
    }

    Ok(WavSmplInfo {
        manufacturer: read_u32_le(payload, 0)?,
        product: read_u32_le(payload, 4)?,
        sample_period: read_u32_le(payload, 8)?,
        midi_unity_note: read_u32_le(payload, 12)?,
        midi_pitch_fraction: read_u32_le(payload, 16)?,
        smpte_format: read_u32_le(payload, 20)?,
        smpte_offset: read_u32_le(payload, 24)?,
        loops,
    })
}

fn parse_cue_chunk(payload: &[u8]) -> Result<Vec<WavCuePointInfo>, IoError> {
    if payload.len() < 4 {
        return Err(IoError::Decode("malformed `cue ` chunk (< 4 bytes)".into()));
    }
    let count = read_u32_le(payload, 0)? as usize;
    let needed = 4usize
        .checked_add(
            count
                .checked_mul(24)
                .ok_or_else(|| IoError::Decode("cue point count overflow".into()))?,
        )
        .ok_or_else(|| IoError::Decode("cue chunk size overflow".into()))?;
    if payload.len() < needed {
        return Err(IoError::Decode(format!(
            "truncated `cue ` chunk: expected {needed} bytes for {count} points, got {}",
            payload.len()
        )));
    }

    let mut points = Vec::with_capacity(count);
    for i in 0..count {
        let base = 4 + i * 24;
        let fcc_chunk: [u8; 4] = payload[base + 8..base + 12].try_into().expect("4 bytes");
        points.push(WavCuePointInfo {
            id: read_u32_le(payload, base)?,
            position: read_u32_le(payload, base + 4)?,
            fcc_chunk,
            chunk_start: read_u32_le(payload, base + 12)?,
            block_start: read_u32_le(payload, base + 16)?,
            sample_offset: read_u32_le(payload, base + 20)?,
        });
    }
    Ok(points)
}

fn parse_list_chunk(payload: &[u8], labels: &mut Vec<WavLabelInfo>) -> Result<(), IoError> {
    if payload.len() < 4 {
        return Err(IoError::Decode("malformed `LIST` chunk (< 4 bytes)".into()));
    }
    if &payload[0..4] != b"adtl" {
        return Ok(());
    }

    let mut pos = 4usize;
    while pos < payload.len() {
        if pos + 8 > payload.len() {
            return Err(IoError::Decode(format!(
                "truncated subchunk header inside `LIST/adtl` at offset {pos}"
            )));
        }
        let sub_id = &payload[pos..pos + 4];
        let sub_size = read_u32_le(payload, pos + 4)? as usize;
        let sub_start = pos + 8;
        let sub_end = sub_start
            .checked_add(sub_size)
            .ok_or_else(|| IoError::Decode("LIST subchunk size overflow".into()))?;
        if sub_end > payload.len() {
            return Err(IoError::Decode(
                "LIST/adtl subchunk extends past LIST payload".into(),
            ));
        }

        if sub_id == b"labl" {
            if sub_size < 4 {
                return Err(IoError::Decode(
                    "malformed `labl` subchunk (< 4 bytes)".into(),
                ));
            }
            let cue_point_id = read_u32_le(payload, sub_start)?;
            let label = decode_nul_padded_str(&payload[sub_start + 4..sub_end]);
            labels.push(WavLabelInfo {
                cue_point_id,
                label,
            });
        }

        let padded_end = if (sub_size & 1) == 1 {
            if sub_end + 1 > payload.len() {
                return Err(IoError::Decode(
                    "LIST/adtl subchunk missing word-alignment pad byte".into(),
                ));
            }
            sub_end + 1
        } else {
            sub_end
        };
        pos = padded_end;
    }

    Ok(())
}
