use arrow::array::{ArrayRef, LargeListArray};
use arrow::datatypes::DataType;
use quail_planner::error::CompileError;
use quail_planner::inputs::HfTokenizer;

use crate::media::{
    JPEG_SIGNATURE, MediaIds, MediaTokenConfig, PAGE_IMAGE, PNG_SIGNATURE, holds_media_structs,
    is_image_bytes, media_token_lists,
};

const MAX_ASPECT: u32 = 200;
const DEFAULT_IMAGE_MAX_TOKENS: u64 = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSizing {
    pub token_pixels: u32,
    pub min_pixels: u64,
    pub max_pixels: u64,
    pub unified: bool,
}

impl ImageSizing {
    pub(crate) fn of_model(model: &serde_json::Value) -> Option<Self> {
        let field = |name: &str| model[name].as_u64().unwrap_or(0);
        if !model["vision_tower"].as_bool().unwrap_or(false)
            || model["role"].as_str() == Some("decision")
            || field("checkpoint_layers") != 0
        {
            return None;
        }
        let token_pixels =
            u32::try_from(field("image_patch_pixels") * field("image_merge")).ok()?;
        let (min_pixels, max_pixels) = (field("image_min_pixels"), field("image_max_pixels"));
        (token_pixels > 0 && max_pixels > 0).then_some(Self {
            token_pixels,
            min_pixels,
            max_pixels,
            unified: model["image_encoder"] == "gemma4_unified",
        })
    }

    pub(crate) fn for_column(self, data_type: &DataType, cap_pixels: u64) -> Self {
        let max_pixels = if cap_pixels > 0 {
            cap_pixels.min(self.max_pixels)
        } else if holds_media_structs(data_type, PAGE_IMAGE) {
            self.max_pixels
        } else {
            let side = u64::from(self.token_pixels);
            (DEFAULT_IMAGE_MAX_TOKENS * side * side).min(self.max_pixels)
        };
        Self { max_pixels, ..self }
    }
}

fn png_size(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 24 || !bytes.starts_with(PNG_SIGNATURE) || &bytes[12..16] != b"IHDR" {
        return None;
    }
    let width = u32::from_be_bytes(bytes[16..20].try_into().ok()?);
    let height = u32::from_be_bytes(bytes[20..24].try_into().ok()?);
    Some((width, height))
}

fn jpeg_size(bytes: &[u8]) -> Option<(u32, u32)> {
    if !bytes.starts_with(JPEG_SIGNATURE) {
        return None;
    }
    let mut at = 2;
    while at + 4 <= bytes.len() {
        if bytes[at] != 0xff {
            return None;
        }
        let marker = bytes[at + 1];
        if marker == 0xff {
            at += 1;
            continue;
        }
        if (0xd0..=0xd8).contains(&marker) || marker == 0x01 {
            at += 2;
            continue;
        }
        let length = usize::from(u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]));
        if (0xc0..=0xcf).contains(&marker) && ![0xc4, 0xc8, 0xcc].contains(&marker) {
            let frame = bytes.get(at + 5..at + 9)?;
            let height = u32::from(u16::from_be_bytes([frame[0], frame[1]]));
            let width = u32::from(u16::from_be_bytes([frame[2], frame[3]]));
            return Some((width, height));
        }
        at += 2 + length;
    }
    None
}

pub fn image_size(bytes: &[u8], sizing: ImageSizing) -> Result<(u32, u32), CompileError> {
    let Some((width, height)) = png_size(bytes).or_else(|| jpeg_size(bytes)) else {
        return Err(CompileError::new(
            "an image document must be a PNG or a JPEG, such as a page AI.PDF_PAGES renders",
        ));
    };
    if width == 0
        || height == 0
        || (!sizing.unified && width.max(height) > width.min(height).saturating_mul(MAX_ASPECT))
    {
        return Err(CompileError::new(format!(
            "an image document must have a side at most {MAX_ASPECT} times its other \
             side; one is {width} by {height}"
        )));
    }
    let factor = f64::from(sizing.token_pixels);
    let (min_pixels, max_pixels) = (sizing.min_pixels as f64, sizing.max_pixels as f64);
    let (width, height) = (f64::from(width), f64::from(height));
    if sizing.unified {
        let scale = (max_pixels / (width * height)).sqrt();
        let [mut columns, mut rows] = [width, height].map(|side| (scale * side / factor).floor());
        let limit = (max_pixels / (factor * factor)).floor();
        if rows == 0.0 {
            rows = 1.0;
            columns = (width / height).floor().min(limit);
        } else if columns == 0.0 {
            columns = 1.0;
            rows = (height / width).floor().min(limit);
        }
        return Ok(((columns * factor) as u32, (rows * factor) as u32));
    }
    let mut sides =
        [height, width].map(|side| factor.max((side / factor).round_ties_even() * factor));
    if sides[0] * sides[1] > max_pixels {
        let beta = (height * width / max_pixels).sqrt();
        sides = [height, width].map(|side| factor.max((side / beta / factor).floor() * factor));
    } else if sides[0] * sides[1] < min_pixels {
        let beta = (min_pixels / (height * width)).sqrt();
        sides = [height, width].map(|side| (side * beta / factor).ceil() * factor);
    }
    Ok((sides[1] as u32, sides[0] as u32))
}

pub(crate) fn image_token_lists(
    values: &ArrayRef,
    tokenizer: &HfTokenizer,
    ids: &mut MediaIds,
    sizing: ImageSizing,
) -> Result<LargeListArray, CompileError> {
    let (start_token, end_token) = if sizing.unified {
        ("<|image>", "<image|>")
    } else {
        ("<|vision_start|>", "<|vision_end|>")
    };
    let config = MediaTokenConfig {
        start_token,
        end_token,
        struct_field: PAGE_IMAGE,
        struct_missing: "a page has no image field",
        column_label: "an image column",
        plural_label: "images",
        part_label: "an image",
        cap_key: sizing.max_pixels,
    };
    media_token_lists(values, tokenizer, ids, &config, is_image_bytes, |bytes| {
        image_tokens(bytes, sizing)
    })
}

fn image_tokens(bytes: &[u8], sizing: ImageSizing) -> Result<i64, CompileError> {
    let (width, height) = image_size(bytes, sizing)?;
    let side = sizing.token_pixels;
    Ok(i64::from(width / side) * i64::from(height / side))
}

#[cfg(test)]
mod tests {
    use super::*;
    use quail_planner::constants::IMAGE_TOKEN_BASE;

    fn png(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = PNG_SIGNATURE.to_vec();
        bytes.extend_from_slice(&13u32.to_be_bytes());
        bytes.extend_from_slice(b"IHDR");
        bytes.extend_from_slice(&width.to_be_bytes());
        bytes.extend_from_slice(&height.to_be_bytes());
        bytes
    }

    fn jpeg(width: u16, height: u16) -> Vec<u8> {
        let mut bytes = vec![0xff, 0xd8, 0xff, 0xe0, 0x00, 0x04, 0x4a, 0x46];
        bytes.extend_from_slice(&[0xff, 0xc0, 0x00, 0x11, 0x08]);
        bytes.extend_from_slice(&height.to_be_bytes());
        bytes.extend_from_slice(&width.to_be_bytes());
        bytes
    }

    const QWEN: ImageSizing = ImageSizing {
        token_pixels: 32,
        min_pixels: 65_536,
        max_pixels: 16_777_216,
        unified: false,
    };

    #[test]
    fn an_image_is_one_token_per_32_pixels_square() {
        assert_eq!(image_tokens(&png(320, 256), QWEN).unwrap(), 80);
        assert_eq!(image_tokens(&jpeg(320, 256), QWEN).unwrap(), 80);
        assert!(image_tokens(b"not an image at all, longer than 24", QWEN).is_err());
        assert!(image_tokens(&png(64, 64 * 201), QWEN).is_err());
    }

    #[test]
    fn a_model_with_other_patches_sizes_an_image_its_own_way() {
        let other = ImageSizing {
            token_pixels: 28,
            min_pixels: 3_136,
            max_pixels: 1_000_000,
            unified: false,
        };
        assert_eq!(image_size(&png(1000, 750), other).unwrap(), (1008, 756));
        assert_eq!(image_tokens(&png(1000, 750), other).unwrap(), 36 * 27);
        let (width, height) = image_size(&png(4000, 3000), other).unwrap();
        assert!(width * height <= 1_000_000, "{width} by {height}");
    }

    #[test]
    fn a_spec_reads_images_only_when_it_loads_its_vision_tower() {
        let spec = serde_json::json!({"vision_tower": true, "image_patch_pixels": 16,
                                      "image_merge": 2, "image_min_pixels": 65_536,
                                      "image_max_pixels": 16_777_216});
        assert_eq!(ImageSizing::of_model(&spec), Some(QWEN));
        let mut partial = spec.clone();
        partial["checkpoint_layers"] = 24.into();
        assert_eq!(ImageSizing::of_model(&partial), None);
        let mut decision = spec;
        decision["role"] = "decision".into();
        assert_eq!(ImageSizing::of_model(&decision), None);
        assert_eq!(
            ImageSizing::of_model(&serde_json::json!({"vision_tower": false})),
            None
        );
    }

    #[test]
    fn an_image_is_resized_as_qwens_image_processor_resizes_it() {
        for ((width, height), resized) in [
            ((1184, 1536), (1184, 1536)),
            ((1000, 750), (992, 736)),
            ((60, 96), (224, 352)),
            ((20000, 15000), (4704, 3520)),
            ((1040, 1040), (1024, 1024)),
        ] {
            assert_eq!(image_size(&png(width, height), QWEN).unwrap(), resized);
        }
        assert_eq!(image_size(&jpeg(1000, 750), QWEN).unwrap(), (992, 736));
    }

    #[test]
    fn the_same_image_takes_the_same_ids_and_another_takes_new_ones() {
        let mut ids = MediaIds::images();
        let first = ids.first_id(&png(64, 64), 4).unwrap();
        assert_eq!(first, IMAGE_TOKEN_BASE);
        assert_eq!(ids.first_id(&png(64, 64), 4).unwrap(), first);
        assert_eq!(ids.first_id(&png(32, 64), 2).unwrap(), first + 4);
    }
}
