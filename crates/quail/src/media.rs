use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};

use arrow::array::{Array, ArrayRef, AsArray, Int32Builder, LargeListArray, LargeListBuilder};
use arrow::datatypes::DataType;
use quail_datafusion::audio::{audio_samples_at_rate, is_audio_bytes};
use quail_planner::constants::{AUDIO_TOKEN_BASE, IMAGE_TOKEN_BASE};
use quail_planner::error::CompileError;
use quail_planner::inputs::HfTokenizer;
use rayon::prelude::*;

pub(crate) const PAGE_IMAGE: &str = "image";
pub(crate) const CHUNK_AUDIO: &str = "audio";
pub(crate) const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
pub(crate) const JPEG_SIGNATURE: &[u8] = b"\xff\xd8\xff";
const TOKEN_IDS: &str = "__quail_token_ids";
const WHISPER_HOP_LENGTH: u64 = 160;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioSizing {
    pub sample_rate: u32,
    pub samples_per_token: u64,
    pub max_seconds: u64,
    pub encoder: String,
    pub start_token: String,
    pub end_token: String,
}

impl AudioSizing {
    pub fn of_model(model: &serde_json::Value) -> Option<Self> {
        let field = |name: &str| model[name].as_u64().unwrap_or(0);
        if !model["audio_tower"].as_bool().unwrap_or(false)
            || model["role"].as_str() == Some("decision")
            || field("checkpoint_layers") != 0
        {
            return None;
        }
        let sample_rate = u32::try_from(field("audio_sample_rate")).ok()?;
        let max_seconds = field("audio_max_seconds");
        let encoder = model["audio_encoder"].as_str()?.to_string();
        let start_token = model["audio_start_token"].as_str()?.to_string();
        let end_token = model["audio_end_token"].as_str()?.to_string();
        if sample_rate == 0
            || max_seconds == 0
            || encoder.is_empty()
            || start_token.is_empty()
            || end_token.is_empty()
        {
            return None;
        }
        Some(Self {
            sample_rate,
            samples_per_token: field("audio_samples_per_token"),
            max_seconds,
            encoder,
            start_token,
            end_token,
        })
    }
}

pub fn audio_tokens(bytes: &[u8], sizing: &AudioSizing) -> Result<i64, CompileError> {
    if !is_audio_bytes(bytes) {
        return Err(CompileError::new(
            "an audio document must be a WAV, OGG, FLAC, or MP3 recording, such as a clip \
             AI.AUDIO_CHUNKS produces",
        ));
    }
    let samples = audio_samples_at_rate(bytes, sizing.sample_rate).map_err(CompileError::new)?;
    if samples == 0 {
        return Err(CompileError::new("an audio document is empty"));
    }
    let max_samples = sizing
        .max_seconds
        .saturating_mul(u64::from(sizing.sample_rate));
    if samples > max_samples {
        let seconds = samples as f64 / f64::from(sizing.sample_rate);
        return Err(CompileError::new(format!(
            "an audio document is {seconds:.1} seconds long, above the model's {} second limit; \
             split it with AI.AUDIO_CHUNKS(audio, {})",
            sizing.max_seconds, sizing.max_seconds
        )));
    }
    let count = match sizing.encoder.as_str() {
        "gemma4_unified" => {
            if sizing.samples_per_token == 0 {
                return Err(CompileError::new(
                    "gemma4_unified audio requires audio_samples_per_token > 0",
                ));
            }
            samples.div_ceil(sizing.samples_per_token)
        }
        "qwen3_omni" => {
            let mel_frames = (samples / WHISPER_HOP_LENGTH).max(1);
            (mel_frames % 100).div_ceil(8) + (mel_frames / 100) * 13
        }
        other => {
            return Err(CompileError::new(format!(
                "unsupported audio encoder {other:?}"
            )));
        }
    };
    i64::try_from(count).map_err(|_| CompileError::new("audio token count overflows i64"))
}

pub(crate) fn audio_token_lists(
    values: &ArrayRef,
    tokenizer: &HfTokenizer,
    ids: &mut MediaIds,
    sizing: &AudioSizing,
) -> Result<LargeListArray, CompileError> {
    let config = MediaTokenConfig {
        start_token: &sizing.start_token,
        end_token: &sizing.end_token,
        struct_field: CHUNK_AUDIO,
        struct_missing: "an audio chunk has no audio field",
        column_label: "an audio column",
        plural_label: "audio",
        part_label: "audio",
        cap_key: 0,
    };
    media_token_lists(values, tokenizer, ids, &config, is_audio_bytes, |bytes| {
        audio_tokens(bytes, sizing)
    })
}

pub(crate) fn is_image_bytes(bytes: &[u8]) -> bool {
    bytes.starts_with(PNG_SIGNATURE) || bytes.starts_with(JPEG_SIGNATURE)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MediaKind {
    Image,
    Audio,
}

type ContentKey = (u64, usize, u64);

fn content_key(bytes: &[u8], cap_key: u64) -> ContentKey {
    let mut hasher = DefaultHasher::new();
    bytes.hash(&mut hasher);
    (hasher.finish(), bytes.len(), cap_key)
}

#[derive(Debug)]
pub(crate) struct MediaIds {
    base: i32,
    limit: i32,
    label: &'static str,
    by_content: HashMap<ContentKey, (i32, i64)>,
    used: i64,
}

impl MediaIds {
    pub(crate) fn images() -> Self {
        Self {
            base: IMAGE_TOKEN_BASE,
            limit: AUDIO_TOKEN_BASE,
            label: "image",
            by_content: HashMap::new(),
            used: 0,
        }
    }

    pub(crate) fn audio() -> Self {
        Self {
            base: AUDIO_TOKEN_BASE,
            limit: i32::MAX,
            label: "audio",
            by_content: HashMap::new(),
            used: 0,
        }
    }

    pub(crate) fn lookup(&self, key: ContentKey) -> Option<(i32, i64)> {
        self.by_content.get(&key).copied()
    }

    pub(crate) fn assign(
        &mut self,
        key: ContentKey,
        count: i64,
    ) -> Result<(i32, i64), CompileError> {
        if let Some(found) = self.by_content.get(&key) {
            return Ok(*found);
        }
        let first = i64::from(self.base) + self.used;
        if first + count > i64::from(self.limit) {
            return Err(CompileError::new(format!(
                "the session has read more {} tokens than it can number; open a new session",
                self.label
            )));
        }
        self.used += count;
        let entry = (first as i32, count);
        self.by_content.insert(key, entry);
        Ok(entry)
    }

    #[cfg(test)]
    pub(crate) fn first_id(&mut self, bytes: &[u8], count: i64) -> Result<i32, CompileError> {
        Ok(self.assign(content_key(bytes, 0), count)?.0)
    }
}

pub(crate) struct MediaTokenConfig<'a> {
    pub start_token: &'a str,
    pub end_token: &'a str,
    pub struct_field: &'a str,
    pub struct_missing: &'a str,
    pub column_label: &'a str,
    pub plural_label: &'a str,
    pub part_label: &'a str,
    pub cap_key: u64,
}

pub(crate) fn is_binary_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView
    )
}

pub(crate) fn holds_media_structs(data_type: &DataType, field_name: &str) -> bool {
    match data_type {
        DataType::List(part) | DataType::LargeList(part) => match part.data_type() {
            DataType::Struct(fields) => fields
                .find(field_name)
                .is_some_and(|(_, field)| is_binary_type(field.data_type())),
            _ => false,
        },
        _ => false,
    }
}

pub(crate) fn holds_media(data_type: &DataType) -> bool {
    is_binary_type(data_type)
        || match data_type {
            DataType::List(part) | DataType::LargeList(part) => {
                is_binary_type(part.data_type())
                    || holds_media_structs(data_type, PAGE_IMAGE)
                    || holds_media_structs(data_type, CHUNK_AUDIO)
            }
            _ => false,
        }
}

fn detect_in_bytes(bytes: &[u8]) -> Option<MediaKind> {
    let head = &bytes[..bytes.len().min(12)];
    if is_audio_bytes(head) {
        return Some(MediaKind::Audio);
    }
    if is_image_bytes(head) {
        return Some(MediaKind::Image);
    }
    None
}

fn detect_in_array(array: &ArrayRef) -> Option<MediaKind> {
    match array.data_type() {
        DataType::Binary => array
            .as_binary::<i32>()
            .iter()
            .flatten()
            .find_map(detect_in_bytes),
        DataType::LargeBinary => array
            .as_binary::<i64>()
            .iter()
            .flatten()
            .find_map(detect_in_bytes),
        DataType::BinaryView => array
            .as_binary_view()
            .iter()
            .flatten()
            .find_map(detect_in_bytes),
        DataType::List(_) => {
            for item in array.as_list::<i32>().iter().flatten() {
                if let Some(found) = detect_in_array(&item) {
                    return Some(found);
                }
            }
            None
        }
        DataType::LargeList(_) => {
            for item in array.as_list::<i64>().iter().flatten() {
                if let Some(found) = detect_in_array(&item) {
                    return Some(found);
                }
            }
            None
        }
        DataType::Struct(_) => {
            let structured = array.as_struct();
            if let Some(column) = structured.column_by_name(CHUNK_AUDIO) {
                return is_binary_type(column.data_type()).then_some(MediaKind::Audio);
            }
            if let Some(column) = structured.column_by_name(PAGE_IMAGE) {
                return is_binary_type(column.data_type()).then_some(MediaKind::Image);
            }
            None
        }
        _ => None,
    }
}

pub(crate) fn classify_media_column(
    arrays: &[ArrayRef],
    has_audio_model: bool,
    has_vision_model: bool,
) -> Option<MediaKind> {
    let first = arrays.first()?;
    let data_type = first.data_type();
    if holds_media_structs(data_type, CHUNK_AUDIO) {
        return Some(MediaKind::Audio);
    }
    if holds_media_structs(data_type, PAGE_IMAGE) {
        return Some(MediaKind::Image);
    }
    if !holds_media(data_type) {
        return None;
    }
    for array in arrays {
        if let Some(found) = detect_in_array(array) {
            return Some(found);
        }
    }
    if has_audio_model && !has_vision_model {
        Some(MediaKind::Audio)
    } else {
        Some(MediaKind::Image)
    }
}

pub(crate) fn token_table_media_kind(tokens: &crate::shared::Table) -> Option<MediaKind> {
    let index = tokens.0.index_of(TOKEN_IDS).ok()?;
    for batch in &tokens.1 {
        let column = batch.column(index);
        let values = match column.data_type() {
            DataType::LargeList(_) => column.as_list::<i64>().values(),
            DataType::List(_) => column.as_list::<i32>().values(),
            _ => continue,
        };
        let Some(ids) = values.as_primitive_opt::<arrow::datatypes::Int32Type>() else {
            continue;
        };
        for &id in ids.values() {
            if id >= AUDIO_TOKEN_BASE {
                return Some(MediaKind::Audio);
            }
            if id >= IMAGE_TOKEN_BASE {
                return Some(MediaKind::Image);
            }
        }
    }
    None
}

fn for_each_binary<'a>(
    array: &'a ArrayRef,
    config: &MediaTokenConfig<'_>,
    mut visit: impl FnMut(Option<&'a [u8]>) -> Result<(), CompileError>,
) -> Result<(), CompileError> {
    let target = match array.data_type() {
        DataType::Struct(_) => array
            .as_struct()
            .column_by_name(config.struct_field)
            .ok_or_else(|| CompileError::new(config.struct_missing))?,
        _ => array,
    };
    match target.data_type() {
        DataType::Binary => {
            for item in target.as_binary::<i32>().iter() {
                visit(item)?;
            }
        }
        DataType::LargeBinary => {
            for item in target.as_binary::<i64>().iter() {
                visit(item)?;
            }
        }
        DataType::BinaryView => {
            for item in target.as_binary_view().iter() {
                visit(item)?;
            }
        }
        other => {
            return Err(CompileError::new(format!(
                "{} is binary, not {other}",
                config.column_label
            )));
        }
    }
    Ok(())
}

pub(crate) fn media_token_lists(
    values: &ArrayRef,
    tokenizer: &HfTokenizer,
    ids: &mut MediaIds,
    config: &MediaTokenConfig<'_>,
    is_media: impl Fn(&[u8]) -> bool,
    count_tokens: impl Fn(&[u8]) -> Result<i64, CompileError> + Sync,
) -> Result<LargeListArray, CompileError> {
    let special = |token: &str| {
        tokenizer.added_token_id(token).ok_or_else(|| {
            CompileError::new(format!(
                "the model's tokenizer has no {token}, so the model reads no {}",
                config.plural_label
            ))
        })
    };
    let start = special(config.start_token)? as i32;
    let end = special(config.end_token)? as i32;
    let documents: Option<Vec<Option<ArrayRef>>> = match values.data_type() {
        DataType::List(_) => Some(values.as_list::<i32>().iter().collect()),
        DataType::LargeList(_) => Some(values.as_list::<i64>().iter().collect()),
        _ => None,
    };
    let mut seen = HashSet::new();
    let mut uncached: Vec<(ContentKey, &[u8])> = Vec::new();
    if let Some(docs) = &documents {
        for document in docs.iter().flatten() {
            for_each_binary(document, config, |item| {
                if let Some(bytes) = item
                    && is_media(bytes)
                {
                    let key = content_key(bytes, config.cap_key);
                    if ids.lookup(key).is_none() && seen.insert(key) {
                        uncached.push((key, bytes));
                    }
                }
                Ok(())
            })?;
        }
    } else {
        for_each_binary(values, config, |item| {
            if let Some(bytes) = item {
                let key = content_key(bytes, config.cap_key);
                if ids.lookup(key).is_none() && seen.insert(key) {
                    uncached.push((key, bytes));
                }
            }
            Ok(())
        })?;
    }
    let sized: Vec<(ContentKey, i64)> = if uncached.len() <= 1 {
        uncached
            .into_iter()
            .map(|(key, bytes)| Ok((key, count_tokens(bytes)?)))
            .collect::<Result<Vec<_>, CompileError>>()?
    } else {
        uncached
            .par_iter()
            .map(|&(key, bytes)| Ok((key, count_tokens(bytes)?)))
            .collect::<Result<Vec<_>, CompileError>>()?
    };
    for (key, count) in sized {
        ids.assign(key, count)?;
    }

    let mut lists = LargeListBuilder::new(Int32Builder::new());
    let emit_part = |bytes: &[u8], tokens: &mut Int32Builder, allow_text: bool| {
        if allow_text && !is_media(bytes) {
            let text = std::str::from_utf8(bytes).map_err(|_| {
                CompileError::new(format!(
                    "a document part is neither {} nor UTF-8 text",
                    config.part_label
                ))
            })?;
            let found = tokenizer.encode(text).map_err(|error| {
                CompileError::new(format!("a document part does not tokenize: {error}"))
            })?;
            for id in found {
                tokens.append_value(id as i32);
            }
            return Ok(());
        }
        let (first, count) = ids
            .lookup(content_key(bytes, config.cap_key))
            .expect("every media clip was sized before emitting");
        tokens.append_value(start);
        for token in first..first + count as i32 {
            tokens.append_value(token);
        }
        tokens.append_value(end);
        Ok::<(), CompileError>(())
    };
    if let Some(docs) = &documents {
        for document in docs {
            if let Some(found) = document {
                for_each_binary(found, config, |item| {
                    if let Some(bytes) = item {
                        emit_part(bytes, lists.values(), true)?;
                    }
                    Ok(())
                })?;
            }
            lists.append(true);
        }
    } else {
        for_each_binary(values, config, |item| {
            if let Some(bytes) = item {
                emit_part(bytes, lists.values(), false)?;
            }
            lists.append(true);
            Ok(())
        })?;
    }
    Ok(lists.finish())
}
