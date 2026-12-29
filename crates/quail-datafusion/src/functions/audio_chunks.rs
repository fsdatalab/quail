use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, Float64Builder, Int32Builder, LargeBinaryBuilder, ListBuilder,
    StructBuilder,
};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Fields};
use datafusion::common::{Result, ScalarValue, exec_err, plan_err};
use datafusion::logical_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature,
    Volatility,
};
use rayon::prelude::*;

use crate::audio::{decode_mono_f32, resample_range, scale_frames};

const TARGET_SAMPLE_RATE: u32 = 16_000;
const DEFAULT_CHUNK_SECONDS: f64 = 30.0;
const MAX_CHUNK_SECONDS: f64 = 2400.0;

struct ChunkSlice {
    index: i32,
    start_seconds: f64,
    end_seconds: f64,
    wav: Vec<u8>,
}

struct ChunkWindow {
    chunk_seconds: f64,
    overlap_seconds: f64,
    start_seconds: f64,
    end_seconds: Option<f64>,
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct AudioChunks {
    signature: Signature,
    aliases: Vec<String>,
}

impl ScalarUDFImpl for AudioChunks {
    fn name(&self) -> &str {
        "ai_audio_chunks"
    }

    fn aliases(&self) -> &[String] {
        &self.aliases
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        match arg_types {
            [] | [_, _, _, _, _, _, ..] => plan_err!(
                "AI.AUDIO_CHUNKS takes a binary column of audio, and optionally chunk_seconds, \
                 overlap_seconds, start_seconds, and end_seconds; it takes {} arguments",
                arg_types.len()
            ),
            [
                DataType::Binary | DataType::LargeBinary | DataType::BinaryView,
                ..,
            ] => Ok(chunks_type()),
            [other, ..] => plan_err!("AI.AUDIO_CHUNKS reads a binary column of audio, not {other}"),
        }
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let arg_types: Vec<DataType> = args
            .arg_fields
            .iter()
            .map(|field| field.data_type().clone())
            .collect();
        let chunks = self.return_type(&arg_types)?;
        parse_window(
            args.scalar_arguments.get(1).copied().flatten(),
            args.scalar_arguments.get(2).copied().flatten(),
            args.scalar_arguments.get(3).copied().flatten(),
            args.scalar_arguments.get(4).copied().flatten(),
            args.arg_fields.len(),
        )?;
        Ok(Arc::new(Field::new(self.name(), chunks, true)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let literal = |index: usize| match args.args.get(index) {
            Some(ColumnarValue::Scalar(literal)) => Some(literal),
            _ => None,
        };
        let Some(audio) = args.args.first() else {
            return exec_err!("AI.AUDIO_CHUNKS takes a binary column of audio");
        };
        let window = parse_window(
            literal(1),
            literal(2),
            literal(3),
            literal(4),
            args.args.len(),
        )?;
        let clips = audio.to_array(args.number_rows)?;
        Ok(ColumnarValue::Array(audio_chunks(&clips, &window)?))
    }
}

fn chunks_type() -> DataType {
    DataType::List(Arc::new(Field::new(
        "item",
        DataType::Struct(chunk_fields()),
        true,
    )))
}

fn chunk_fields() -> Fields {
    Fields::from(vec![
        Field::new("chunk", DataType::Int32, true),
        Field::new("start_seconds", DataType::Float64, true),
        Field::new("end_seconds", DataType::Float64, true),
        Field::new("audio", DataType::LargeBinary, true),
    ])
}

fn parse_number(value: Option<&ScalarValue>, name: &str) -> Result<f64> {
    let Some(literal) = value else {
        return plan_err!("AI.AUDIO_CHUNKS takes {name} as a numeric literal, in seconds");
    };
    let parsed = match literal {
        ScalarValue::Int8(Some(v)) => f64::from(*v),
        ScalarValue::Int16(Some(v)) => f64::from(*v),
        ScalarValue::Int32(Some(v)) => f64::from(*v),
        ScalarValue::Int64(Some(v)) => *v as f64,
        ScalarValue::UInt8(Some(v)) => f64::from(*v),
        ScalarValue::UInt16(Some(v)) => f64::from(*v),
        ScalarValue::UInt32(Some(v)) => f64::from(*v),
        ScalarValue::UInt64(Some(v)) => *v as f64,
        ScalarValue::Float32(Some(v)) => f64::from(*v),
        ScalarValue::Float64(Some(v)) => *v,
        _ => return plan_err!("AI.AUDIO_CHUNKS takes {name} as a numeric literal, in seconds"),
    };
    if !parsed.is_finite() {
        return plan_err!("AI.AUDIO_CHUNKS takes a finite {name}");
    }
    Ok(parsed)
}

fn parse_window(
    chunk: Option<&ScalarValue>,
    overlap: Option<&ScalarValue>,
    start: Option<&ScalarValue>,
    end: Option<&ScalarValue>,
    arity: usize,
) -> Result<ChunkWindow> {
    let chunk_seconds = if arity > 1 {
        parse_number(chunk, "chunk_seconds")?
    } else {
        DEFAULT_CHUNK_SECONDS
    };
    if chunk_seconds <= 0.0 || chunk_seconds > MAX_CHUNK_SECONDS {
        return plan_err!(
            "AI.AUDIO_CHUNKS takes chunk_seconds between 0 and {MAX_CHUNK_SECONDS}, not {chunk_seconds}"
        );
    }
    let overlap_seconds = if arity > 2 {
        parse_number(overlap, "overlap_seconds")?
    } else {
        0.0
    };
    if overlap_seconds < 0.0 || overlap_seconds >= chunk_seconds {
        return plan_err!(
            "AI.AUDIO_CHUNKS takes overlap_seconds in [0, chunk_seconds), not {overlap_seconds}"
        );
    }
    let start_seconds = if arity > 3 {
        parse_number(start, "start_seconds")?
    } else {
        0.0
    };
    if start_seconds < 0.0 {
        return plan_err!("AI.AUDIO_CHUNKS takes start_seconds >= 0, not {start_seconds}");
    }
    let end_seconds = if arity > 4 {
        let value = parse_number(end, "end_seconds")?;
        if value <= start_seconds {
            return plan_err!("AI.AUDIO_CHUNKS takes end_seconds greater than start_seconds");
        }
        Some(value)
    } else {
        None
    };
    Ok(ChunkWindow {
        chunk_seconds,
        overlap_seconds,
        start_seconds,
        end_seconds,
    })
}

fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32.saturating_add(data_bytes)).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        let value = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

fn slice_one_audio(bytes: &[u8], window: &ChunkWindow) -> Option<Vec<ChunkSlice>> {
    let (mono, sample_rate) = decode_mono_f32(bytes).ok()?;
    if mono.is_empty() {
        return Some(Vec::new());
    }
    let total = scale_frames(mono.len() as u64, sample_rate, TARGET_SAMPLE_RATE) as usize;
    let rate = f64::from(TARGET_SAMPLE_RATE);
    let start_sample = ((window.start_seconds * rate).round() as usize).min(total);
    let end_sample = match window.end_seconds {
        Some(end) => ((end * rate).round() as usize).min(total),
        None => total,
    };
    if start_sample >= end_sample {
        return Some(Vec::new());
    }
    let resampled_buf;
    let windowed: &[f32] = if sample_rate == TARGET_SAMPLE_RATE {
        &mono[start_sample..end_sample]
    } else {
        resampled_buf = resample_range(
            &mono,
            sample_rate,
            TARGET_SAMPLE_RATE,
            start_sample,
            end_sample,
        );
        &resampled_buf
    };
    let chunk_len = ((window.chunk_seconds * rate).round() as usize).max(1);
    let step_len =
        (((window.chunk_seconds - window.overlap_seconds) * rate).round() as usize).max(1);
    let mut slices = Vec::new();
    let mut offset = 0usize;
    let mut index = 1i32;
    let window_len = windowed.len();
    while offset < window_len {
        let finish = (offset + chunk_len).min(window_len);
        slices.push(ChunkSlice {
            index,
            start_seconds: (start_sample + offset) as f64 / rate,
            end_seconds: (start_sample + finish) as f64 / rate,
            wav: encode_wav_pcm16(&windowed[offset..finish], TARGET_SAMPLE_RATE),
        });
        if finish == window_len {
            break;
        }
        offset = offset.saturating_add(step_len);
        index += 1;
    }
    Some(slices)
}

fn audio_chunks(clips: &ArrayRef, window: &ChunkWindow) -> Result<ArrayRef> {
    let raw: Vec<Option<&[u8]>> = match clips.data_type() {
        DataType::Binary => clips.as_binary::<i32>().iter().collect(),
        DataType::LargeBinary => clips.as_binary::<i64>().iter().collect(),
        DataType::BinaryView => clips.as_binary_view().iter().collect(),
        other => return exec_err!("AI.AUDIO_CHUNKS reads a binary column, not {other}"),
    };
    let chunked: Vec<Option<Vec<ChunkSlice>>> = raw
        .par_iter()
        .map(|entry| entry.and_then(|bytes| slice_one_audio(bytes, window)))
        .collect();
    let mut list = ListBuilder::new(StructBuilder::new(
        chunk_fields(),
        vec![
            Box::new(Int32Builder::new()),
            Box::new(Float64Builder::new()),
            Box::new(Float64Builder::new()),
            Box::new(LargeBinaryBuilder::new()),
        ],
    ));
    for row in chunked {
        let Some(slices) = row else {
            list.append_null();
            continue;
        };
        let entry = list.values();
        for slice in slices {
            entry
                .field_builder::<Int32Builder>(0)
                .expect("chunk index builder")
                .append_value(slice.index);
            entry
                .field_builder::<Float64Builder>(1)
                .expect("start_seconds builder")
                .append_value(slice.start_seconds);
            entry
                .field_builder::<Float64Builder>(2)
                .expect("end_seconds builder")
                .append_value(slice.end_seconds);
            entry
                .field_builder::<LargeBinaryBuilder>(3)
                .expect("audio bytes builder")
                .append_value(&slice.wav);
            entry.append(true);
        }
        list.append(true);
    }
    Ok(Arc::new(list.finish()))
}

pub(crate) fn audio_chunks_function() -> Arc<ScalarUDF> {
    Arc::new(ScalarUDF::new_from_impl(AudioChunks {
        signature: Signature::variadic_any(Volatility::Immutable),
        aliases: vec!["AI.AUDIO_CHUNKS".to_string(), "ai.audio_chunks".to_string()],
    }))
}
