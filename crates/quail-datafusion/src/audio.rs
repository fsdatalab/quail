use std::f64::consts::PI;
use std::io::Cursor;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::{FormatOptions, FormatReader};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::quiet::quietly;

const SINC_LOBES: f64 = 16.0;
const SINC_CUTOFF_FACTOR: f64 = 0.92;
const MAX_PHASE_TABLE: usize = 512;

pub fn is_audio_bytes(bytes: &[u8]) -> bool {
    (bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE")
        || (bytes.len() >= 5 && bytes.starts_with(b"OggS") && bytes[4] == 0)
        || (bytes.len() >= 5 && bytes.starts_with(b"fLaC") && (bytes[4] & 0x7f) == 0)
        || is_id3v2_header(bytes)
        || is_mp3_frame_header(bytes)
}

fn is_id3v2_header(bytes: &[u8]) -> bool {
    bytes.len() >= 10
        && &bytes[0..3] == b"ID3"
        && matches!(bytes[3], 2..=4)
        && bytes[4] != 0xff
        && (bytes[5] & 0x0f) == 0
        && bytes[6..10].iter().all(|&byte| byte < 0x80)
}

fn is_mp3_frame_header(bytes: &[u8]) -> bool {
    bytes.len() >= 4
        && bytes[0] == 0xff
        && (bytes[1] & 0xe0) == 0xe0
        && (bytes[1] & 0x18) != 0x08
        && (bytes[1] & 0x06) == 0x02
        && (bytes[2] & 0xf0) != 0x00
        && (bytes[2] & 0xf0) != 0xf0
        && (bytes[2] & 0x0c) != 0x0c
}

struct WavInfo<'a> {
    format_tag: u16,
    channels: usize,
    sample_rate: u32,
    block_align: usize,
    bits_per_sample: u16,
    data: &'a [u8],
}

fn is_supported_wav_format(format_tag: u16, bits_per_sample: u16) -> bool {
    matches!(
        (format_tag, bits_per_sample),
        (1, 8) | (1, 16) | (1, 24) | (1, 32) | (3, 32)
    )
}

fn parse_uncompressed_wav(bytes: &[u8]) -> Option<WavInfo<'_>> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut offset = 12usize;
    let mut format_tag = 0u16;
    let mut channels = 0usize;
    let mut sample_rate = 0u32;
    let mut block_align = 0usize;
    let mut bits_per_sample = 0u16;
    let mut data: Option<&[u8]> = None;
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().ok()?) as usize;
        let payload = offset + 8;
        if id == b"fmt " && payload + 16 <= bytes.len() && size >= 16 {
            let raw_tag = u16::from_le_bytes(bytes[payload..payload + 2].try_into().ok()?);
            format_tag = if raw_tag == 0xfffe && size >= 40 && payload + 26 <= bytes.len() {
                u16::from_le_bytes(bytes[payload + 24..payload + 26].try_into().ok()?)
            } else {
                raw_tag
            };
            channels = usize::from(u16::from_le_bytes(
                bytes[payload + 2..payload + 4].try_into().ok()?,
            ));
            sample_rate = u32::from_le_bytes(bytes[payload + 4..payload + 8].try_into().ok()?);
            block_align = usize::from(u16::from_le_bytes(
                bytes[payload + 12..payload + 14].try_into().ok()?,
            ));
            bits_per_sample =
                u16::from_le_bytes(bytes[payload + 14..payload + 16].try_into().ok()?);
        } else if id == b"data" {
            let available = bytes.len().saturating_sub(payload);
            if size == 0 && available > 0 {
                return None;
            }
            data = Some(&bytes[payload..payload + size.min(available)]);
        }
        let step = size.saturating_add(size & 1);
        offset = match payload.checked_add(step) {
            Some(next) => next,
            None => break,
        };
    }
    if !is_supported_wav_format(format_tag, bits_per_sample)
        || channels == 0
        || sample_rate == 0
        || block_align != channels * usize::from(bits_per_sample / 8)
    {
        return None;
    }
    Some(WavInfo {
        format_tag,
        channels,
        sample_rate,
        block_align,
        bits_per_sample,
        data: data?,
    })
}

fn decode_uncompressed_wav(info: &WavInfo<'_>) -> Vec<f32> {
    let num_frames = info.data.len() / info.block_align;
    let mut mono = Vec::with_capacity(num_frames);
    let scale = 1.0 / (info.channels as f32);
    match (info.format_tag, info.bits_per_sample) {
        (1, 16) => {
            for frame in info.data[..num_frames * info.block_align].chunks_exact(info.block_align) {
                let mut sum = 0.0f32;
                for &sample in frame.as_chunks::<2>().0 {
                    sum += f32::from(i16::from_le_bytes(sample)) / 32768.0;
                }
                mono.push(sum * scale);
            }
        }
        (1, 8) => {
            for frame in info.data[..num_frames * info.block_align].chunks_exact(info.block_align) {
                let mut sum = 0.0f32;
                for &raw in frame {
                    sum += (f32::from(raw) - 128.0) / 128.0;
                }
                mono.push(sum * scale);
            }
        }
        (1, 24) => {
            for frame in info.data[..num_frames * info.block_align].chunks_exact(info.block_align) {
                let mut sum = 0.0f32;
                for &sample in frame.as_chunks::<3>().0 {
                    let raw = i32::from_le_bytes([0, sample[0], sample[1], sample[2]]) >> 8;
                    sum += (raw as f32) / 8_388_608.0;
                }
                mono.push(sum * scale);
            }
        }
        (1, 32) => {
            for frame in info.data[..num_frames * info.block_align].chunks_exact(info.block_align) {
                let mut sum = 0.0f32;
                for &sample in frame.as_chunks::<4>().0 {
                    sum += (i32::from_le_bytes(sample) as f32) / 2_147_483_648.0;
                }
                mono.push(sum * scale);
            }
        }
        (3, 32) => {
            for frame in info.data[..num_frames * info.block_align].chunks_exact(info.block_align) {
                let mut sum = 0.0f32;
                for &sample in frame.as_chunks::<4>().0 {
                    sum += f32::from_le_bytes(sample);
                }
                mono.push(sum * scale);
            }
        }
        _ => unreachable!("parse_uncompressed_wav validates supported formats"),
    }
    mono
}

fn probe_format(bytes: &[u8]) -> Result<Box<dyn FormatReader>, String> {
    quietly(|| {
        let source =
            MediaSourceStream::new(Box::new(Cursor::new(bytes.to_vec())), Default::default());
        symphonia::default::get_probe()
            .format(
                &Hint::new(),
                source,
                &FormatOptions::default(),
                &MetadataOptions::default(),
            )
            .map(|probed| probed.format)
            .map_err(|error| format!("an audio document could not be probed: {error}"))
    })
    .unwrap_or_else(|| Err("an audio document is malformed and could not be probed".to_string()))
}

fn walk_decoded_packets(
    mut format: Box<dyn FormatReader>,
    mut on_decoded: impl FnMut(symphonia::core::audio::AudioBufferRef<'_>),
) -> Result<u32, String> {
    quietly(|| {
        let track = format
            .default_track()
            .ok_or_else(|| "an audio document has no audio track".to_string())?;
        let track_id = track.id;
        let sample_rate = track
            .codec_params
            .sample_rate
            .filter(|&rate| rate > 0)
            .ok_or_else(|| "an audio document has no sample rate".to_string())?;
        let mut decoder = symphonia::default::get_codecs()
            .make(&track.codec_params, &DecoderOptions::default())
            .map_err(|error| format!("an audio document uses an unsupported codec: {error}"))?;
        loop {
            let packet = match format.next_packet() {
                Ok(packet) => packet,
                Err(SymphoniaError::IoError(err))
                    if err.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    break;
                }
                Err(SymphoniaError::ResetRequired) => {
                    decoder.reset();
                    continue;
                }
                Err(error) => return Err(format!("an audio document failed to demux: {error}")),
            };
            if packet.track_id() != track_id {
                continue;
            }
            let decoded = match decoder.decode(&packet) {
                Ok(decoded) => decoded,
                Err(SymphoniaError::DecodeError(_)) => continue,
                Err(SymphoniaError::IoError(err))
                    if err.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    break;
                }
                Err(error) => return Err(format!("an audio document failed to decode: {error}")),
            };
            on_decoded(decoded);
        }
        Ok(sample_rate)
    })
    .unwrap_or_else(|| Err("an audio document is malformed and could not be decoded".to_string()))
}

fn decode_format(format: Box<dyn FormatReader>) -> Result<(Vec<f32>, u32), String> {
    let mut mono = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;
    let sample_rate = walk_decoded_packets(format, |decoded| {
        let spec = *decoded.spec();
        let channels = spec.channels.count().max(1);
        let capacity = decoded.capacity() as u64;
        let buf = sample_buf.get_or_insert_with(|| SampleBuffer::<f32>::new(capacity, spec));
        if buf.capacity() < decoded.frames() * channels {
            *buf = SampleBuffer::<f32>::new(capacity, spec);
        }
        buf.copy_interleaved_ref(decoded);
        let samples = buf.samples();
        if channels == 1 {
            mono.extend_from_slice(samples);
        } else {
            let scale = 1.0 / (channels as f32);
            for frame in samples.chunks_exact(channels) {
                let sum: f32 = frame.iter().copied().sum();
                mono.push(sum * scale);
            }
        }
    })?;
    Ok((mono, sample_rate))
}

pub(crate) fn decode_mono_f32(bytes: &[u8]) -> Result<(Vec<f32>, u32), String> {
    if let Some(info) = parse_uncompressed_wav(bytes) {
        return Ok((decode_uncompressed_wav(&info), info.sample_rate));
    }
    decode_format(probe_format(bytes)?)
}

pub fn audio_samples_at_rate(bytes: &[u8], target_rate: u32) -> Result<u64, String> {
    if let Some(info) = parse_uncompressed_wav(bytes) {
        let frames = (info.data.len() / info.block_align) as u64;
        return Ok(scale_frames(frames, info.sample_rate, target_rate));
    }
    let format = probe_format(bytes)?;
    let mut total_frames = 0u64;
    let sample_rate = walk_decoded_packets(format, |decoded| {
        total_frames = total_frames.saturating_add(decoded.frames() as u64);
    })?;
    Ok(scale_frames(total_frames, sample_rate, target_rate))
}

pub fn decode_audio_at_rate(bytes: &[u8], target_rate: u32) -> Result<Vec<f32>, String> {
    let (mono, sample_rate) = decode_mono_f32(bytes)?;
    if sample_rate == target_rate || mono.is_empty() {
        return Ok(mono);
    }
    let out_len = scale_frames(mono.len() as u64, sample_rate, target_rate) as usize;
    Ok(resample_range(&mono, sample_rate, target_rate, 0, out_len))
}

pub(crate) fn scale_frames(frames: u64, source_rate: u32, target_rate: u32) -> u64 {
    if source_rate == target_rate {
        return frames;
    }
    let scaled = (u128::from(frames) * u128::from(target_rate)).div_ceil(u128::from(source_rate));
    scaled as u64
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn sinc_weight(distance: f64, cutoff: f64, half_width: f64) -> f64 {
    if distance.abs() >= half_width {
        return 0.0;
    }
    let window = 0.5 * (1.0 + (PI * distance / half_width).cos());
    let arg = PI * cutoff * distance;
    let sinc = if arg.abs() < 1e-12 {
        1.0
    } else {
        arg.sin() / arg
    };
    cutoff * sinc * window
}

pub(crate) fn resample_range(
    samples: &[f32],
    source_rate: u32,
    target_rate: u32,
    start_out: usize,
    end_out: usize,
) -> Vec<f32> {
    if samples.is_empty() || start_out >= end_out {
        return Vec::new();
    }
    if source_rate == target_rate {
        let end = end_out.min(samples.len());
        let start = start_out.min(end);
        return samples[start..end].to_vec();
    }
    let ratio = f64::from(source_rate) / f64::from(target_rate);
    let cutoff = (f64::from(target_rate) / f64::from(source_rate)).min(1.0) * SINC_CUTOFF_FACTOR;
    let half_width_f = if target_rate < source_rate {
        (SINC_LOBES * ratio).ceil()
    } else {
        SINC_LOBES
    };
    let half_width = half_width_f as isize;
    let taps = (2 * half_width + 1) as usize;
    let num_samples = samples.len() as isize;
    let common = gcd(source_rate, target_rate);
    let num_phases = (target_rate / common) as usize;
    let step_num = u64::from(source_rate / common);
    let step_den = u64::from(target_rate / common);

    let mut out = Vec::with_capacity(end_out - start_out);
    if num_phases <= MAX_PHASE_TABLE {
        let mut table = vec![0.0f32; num_phases * taps];
        for phase in 0..num_phases {
            let frac = ((phase as u64 * step_num) % step_den) as f64 / (step_den as f64);
            let row = &mut table[phase * taps..(phase + 1) * taps];
            let mut sum = 0.0f64;
            for offset in -half_width..=half_width {
                let w = sinc_weight(frac - offset as f64, cutoff, half_width_f);
                row[(offset + half_width) as usize] = w as f32;
                sum += w;
            }
            if sum.abs() > 1e-12 {
                let inv = (1.0 / sum) as f32;
                for value in row.iter_mut() {
                    *value *= inv;
                }
            }
        }
        for index in start_out..end_out {
            let phase = index % num_phases;
            let center = ((index as u64 * step_num) / step_den) as isize;
            let weights = &table[phase * taps..(phase + 1) * taps];
            let lo = center - half_width;
            let hi = center + half_width;
            if lo >= 0 && hi < num_samples {
                let slice = &samples[lo as usize..=hi as usize];
                let mut acc = 0.0f32;
                for (&s, &w) in slice.iter().zip(weights) {
                    acc += s * w;
                }
                out.push(acc);
            } else {
                let mut acc = 0.0f64;
                let mut w_sum = 0.0f64;
                for (tap, &w) in weights.iter().enumerate() {
                    let source = lo + tap as isize;
                    if source >= 0 && source < num_samples {
                        let wf = f64::from(w);
                        acc += f64::from(samples[source as usize]) * wf;
                        w_sum += wf;
                    }
                }
                out.push(if w_sum.abs() > 1e-12 {
                    (acc / w_sum) as f32
                } else {
                    0.0
                });
            }
        }
        return out;
    }

    for index in start_out..end_out {
        let position = index as f64 * ratio;
        let center = position.floor() as isize;
        let frac = position - center as f64;
        let mut acc = 0.0f64;
        let mut w_sum = 0.0f64;
        for offset in -half_width..=half_width {
            let source = center + offset;
            if source >= 0 && source < num_samples {
                let w = sinc_weight(frac - offset as f64, cutoff, half_width_f);
                acc += f64::from(samples[source as usize]) * w;
                w_sum += w;
            }
        }
        out.push(if w_sum.abs() > 1e-12 {
            (acc / w_sum) as f32
        } else {
            0.0
        });
    }
    out
}
