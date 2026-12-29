use std::io::Cursor;
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray, LargeBinaryBuilder};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{Result, ScalarValue, exec_err, plan_err};
use datafusion::logical_expr::{
    ColumnarValue, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{DynamicImage, ImageFormat};

use super::quiet::quietly;

const MAX_LONGEST_EDGE: u32 = 8192;

const JPEG_QUALITY: u8 = 90;

#[derive(Debug, PartialEq, Eq, Hash)]
struct ShrinkImage {
    signature: Signature,
    aliases: Vec<String>,
}

impl ScalarUDFImpl for ShrinkImage {
    fn name(&self) -> &str {
        "ai_image"
    }

    fn aliases(&self) -> &[String] {
        &self.aliases
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        match arg_types {
            [
                DataType::Binary | DataType::LargeBinary | DataType::BinaryView,
                longest_edge,
            ] if longest_edge.is_integer() => Ok(DataType::LargeBinary),
            [
                DataType::Binary | DataType::LargeBinary | DataType::BinaryView,
                _,
            ] => {
                plan_err!("AI.IMAGE takes longest_edge as an integer literal, in pixels")
            }
            [other, _] => plan_err!("AI.IMAGE reads a binary column of images, not {other}"),
            _ => plan_err!(
                "AI.IMAGE takes a binary column of images and longest_edge; it takes {} \
                 arguments",
                arg_types.len()
            ),
        }
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [image, longest_edge] = args.args.as_slice() else {
            return exec_err!("AI.IMAGE takes a binary column of images and longest_edge");
        };
        let ColumnarValue::Scalar(longest_edge) = longest_edge else {
            return plan_err!("AI.IMAGE takes longest_edge as an integer literal, in pixels");
        };
        let longest_edge = longest_edge_pixels(longest_edge)?;
        let images = image.to_array(args.number_rows)?;
        Ok(ColumnarValue::Array(shrunk_images(&images, longest_edge)?))
    }
}

fn longest_edge_pixels(longest_edge: &ScalarValue) -> Result<u32> {
    let ScalarValue::Int64(Some(pixels)) = longest_edge.cast_to(&DataType::Int64)? else {
        return plan_err!("AI.IMAGE takes longest_edge as an integer literal, in pixels");
    };
    match u32::try_from(pixels) {
        Ok(pixels) if (1..=MAX_LONGEST_EDGE).contains(&pixels) => Ok(pixels),
        _ => plan_err!(
            "AI.IMAGE takes a longest_edge from 1 to {MAX_LONGEST_EDGE} pixels, not {pixels}"
        ),
    }
}

fn shrunk_images(images: &ArrayRef, longest_edge: u32) -> Result<ArrayRef> {
    let mut shrunk = LargeBinaryBuilder::new();
    let mut append =
        |bytes: Option<&[u8]>| shrunk.append_option(bytes.and_then(|b| shrink(b, longest_edge)));
    match images.data_type() {
        DataType::Binary => images.as_binary::<i32>().iter().for_each(&mut append),
        DataType::LargeBinary => images.as_binary::<i64>().iter().for_each(&mut append),
        DataType::BinaryView => images.as_binary_view().iter().for_each(&mut append),
        other => return exec_err!("AI.IMAGE reads a binary column, not {other}"),
    }
    Ok(Arc::new(shrunk.finish()))
}

fn shrink(bytes: &[u8], longest_edge: u32) -> Option<Vec<u8>> {
    let format = image::guess_format(bytes).ok()?;
    if !matches!(format, ImageFormat::Png | ImageFormat::Jpeg) {
        return None;
    }
    let decoded = quietly(|| image::load_from_memory_with_format(bytes, format).ok())??;
    let (width, height) = (decoded.width(), decoded.height());
    if width.max(height) <= longest_edge {
        return Some(bytes.to_vec());
    }
    let scale = f64::from(longest_edge) / f64::from(width.max(height));
    let side = |pixels: u32| ((f64::from(pixels) * scale).round() as u32).max(1);
    let resized = decoded.resize_exact(side(width), side(height), FilterType::CatmullRom);
    encoded(resized, format)
}

fn encoded(image: DynamicImage, format: ImageFormat) -> Option<Vec<u8>> {
    let mut bytes = Cursor::new(Vec::new());
    if format == ImageFormat::Jpeg {
        let encoder = JpegEncoder::new_with_quality(&mut bytes, JPEG_QUALITY);
        DynamicImage::ImageRgb8(image.to_rgb8())
            .write_with_encoder(encoder)
            .ok()?;
    } else {
        image.write_to(&mut bytes, ImageFormat::Png).ok()?;
    }
    Some(bytes.into_inner())
}

pub(crate) fn image_function() -> Arc<ScalarUDF> {
    Arc::new(ScalarUDF::new_from_impl(ShrinkImage {
        signature: Signature::any(2, Volatility::Immutable),
        aliases: vec!["AI.IMAGE".to_string(), "ai.image".to_string()],
    }))
}
