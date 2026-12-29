use std::io::Cursor;
use std::sync::Arc;

use datafusion::arrow::array::{Array, AsArray, BinaryArray, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Int32Type, Schema};
use datafusion::common::{Result, exec_err};
use datafusion::datasource::MemTable;
use datafusion::prelude::SessionContext;
use image::{DynamicImage, GenericImageView, ImageFormat, RgbImage};
use quail_datafusion::{ModelRegion, RegionRunner, session_context};

#[derive(Debug)]
struct NotRun;

impl RegionRunner for NotRun {
    fn run(
        &self,
        _region: &ModelRegion,
        _inputs: Vec<quail_datafusion::InputStream>,
        _fetch: Option<usize>,
        _hint: &quail_datafusion::RegionHint,
    ) -> Result<quail_datafusion::RegionBatches> {
        exec_err!("document function tests do not run model regions")
    }
}

fn line(text: &str) -> String {
    format!("BT /F1 12 Tf 72 540 Td ({text}) Tj ET")
}

fn pdf(pages: &[&str], width: u32, height: u32, rotate: u32) -> Vec<u8> {
    let font = 3 + 2 * pages.len();
    let kids: Vec<String> = (0..pages.len())
        .map(|index| format!("{} 0 R", 3 + 2 * index))
        .collect();
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!(
            "<< /Type /Pages /Kids [{}] /Count {} >>",
            kids.join(" "),
            pages.len()
        ),
    ];
    for (index, content) in pages.iter().enumerate() {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] \
             /Rotate {rotate} /Contents {} 0 R \
             /Resources << /Font << /F1 {font} 0 R >> >> >>",
            4 + 2 * index
        ));
        objects.push(format!(
            "<< /Length {} >>\nstream\n{content}\nendstream",
            content.len()
        ));
    }
    objects.push(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
         /Encoding /WinAnsiEncoding >>"
            .to_string(),
    );
    let mut out = "%PDF-1.4\n".to_string();
    let mut offsets = Vec::new();
    for (index, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out += &format!("{} 0 obj\n{body}\nendobj\n", index + 1);
    }
    let xref = out.len();
    out += &format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for offset in offsets {
        out += &format!("{offset:010} 00000 n \n");
    }
    out += &format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
        objects.len() + 1
    );
    out.into_bytes()
}

fn decoded_png(image: &[u8]) -> (u32, u32, Vec<u8>) {
    let mut reader = png::Decoder::new(Cursor::new(image)).read_info().unwrap();
    let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut pixels).unwrap();
    pixels.truncate(info.buffer_size());
    (info.width, info.height, pixels)
}

fn raster(width: u32, height: u32, format: ImageFormat) -> Vec<u8> {
    let mut bytes = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(RgbImage::new(width, height))
        .write_to(&mut bytes, format)
        .unwrap();
    bytes.into_inner()
}

fn binary_context(rows: Vec<Option<Vec<u8>>>) -> Result<SessionContext> {
    let context = session_context(Arc::new(NotRun))?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("bytes", DataType::Binary, true),
    ]));
    let ids: Vec<String> = (0..rows.len()).map(|i| format!("d{i}")).collect();
    let values: Vec<Option<&[u8]>> = rows.iter().map(|r| r.as_deref()).collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(ids)),
            Arc::new(BinaryArray::from(values)),
        ],
    )?;
    context.register_table(
        "files",
        Arc::new(MemTable::try_new(schema, vec![vec![batch]])?),
    )?;
    Ok(context)
}

#[tokio::test]
async fn ai_pdf_pages_and_parse_document_run_through_sql() -> Result<()> {
    let lease = pdf(
        &[&line("Lease from March 2025."), &line("Rent is $2,400.")],
        612,
        792,
        0,
    );
    let landscape = pdf(&[&line("Invoice for one desk.")], 792, 612, 0);
    let rotated = pdf(&[&line("Rotated invoice.")], 612, 792, 90);
    let tall = pdf(&["0 0 1 rg 0 0 100 1000 re f"], 100, 1000, 0);
    let context = binary_context(vec![
        Some(lease),
        None,
        Some(b"not a pdf".to_vec()),
        Some(landscape),
        Some(rotated),
        Some(tall),
    ])?;

    let parsed = context
        .sql("SELECT id, AI.PARSE_DOCUMENT(bytes) AS text FROM files ORDER BY id")
        .await?
        .collect()
        .await?;
    let texts = parsed[0].column(1).as_string::<i32>();
    assert!(texts.value(0).contains("March 2025"));
    assert!(texts.is_null(1) && texts.is_null(2));

    let rendered = context
        .sql("SELECT id, AI.PDF_PAGES(bytes, 1024) AS pages FROM files ORDER BY id")
        .await?
        .collect()
        .await?;
    let pages = rendered[0].column(1).as_list::<i32>();
    assert!(pages.is_null(1) && pages.is_null(2));
    let lease_pages = pages.value(0);
    assert_eq!(
        lease_pages
            .as_struct()
            .column(0)
            .as_primitive::<Int32Type>()
            .values()
            .to_vec(),
        vec![1, 2]
    );
    let (w0, h0, pixels0) = decoded_png(
        lease_pages
            .as_struct()
            .column(1)
            .as_binary::<i32>()
            .value(0),
    );
    assert_eq!((w0, h0), (800, 1024));
    assert_eq!(pixels0[..3], [255, 255, 255]);
    assert!(
        pixels0
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|rgb| rgb[0] < 128)
            .count()
            > 100
    );

    for row in [3, 4] {
        let entry = pages.value(row);
        let (w, h, _) = decoded_png(entry.as_struct().column(1).as_binary::<i32>().value(0));
        assert_eq!((w, h), (1024, 800));
    }
    let tall_entry = pages.value(5);
    let (tw, th, tall_pixels) =
        decoded_png(tall_entry.as_struct().column(1).as_binary::<i32>().value(0));
    assert_eq!((tw, th), (96, 1024));
    assert_eq!(&tall_pixels[3 * (16 * 96 + 48)..][..3], [255, 255, 255]);
    assert_eq!(&tall_pixels[3 * (512 * 96 + 48)..][..3], [0, 0, 255]);

    let ranged = context
        .sql("SELECT AI.PDF_PAGES(bytes, 64, 2, 3) AS pages FROM files WHERE id = 'd0'")
        .await?
        .collect()
        .await?;
    let range_pages = ranged[0].column(0).as_list::<i32>().value(0);
    assert_eq!(
        range_pages
            .as_struct()
            .column(0)
            .as_primitive::<Int32Type>()
            .values()
            .to_vec(),
        vec![2]
    );

    let bad_edge = match context
        .sql("SELECT AI.PDF_PAGES(bytes, 1000) FROM files")
        .await
    {
        Ok(frame) => frame.collect().await.is_err(),
        Err(_) => true,
    };
    assert!(bad_edge);
    Ok(())
}

#[tokio::test]
async fn ai_image_shrinks_preserves_and_validates_through_sql() -> Result<()> {
    let big_png = raster(2000, 1500, ImageFormat::Png);
    let big_jpeg = raster(1500, 3000, ImageFormat::Jpeg);
    let small_png = raster(300, 200, ImageFormat::Png);
    let context = binary_context(vec![
        Some(big_png),
        Some(big_jpeg),
        Some(small_png.clone()),
        Some(b"GIF89a".to_vec()),
        None,
    ])?;

    let batches = context
        .sql("SELECT id, AI.IMAGE(bytes, 1024) AS img FROM files ORDER BY id")
        .await?
        .collect()
        .await?;
    let imgs = batches[0].column(1).as_binary::<i64>();
    assert_eq!(
        image::guess_format(imgs.value(0)).unwrap(),
        ImageFormat::Png
    );
    assert_eq!(
        image::load_from_memory(imgs.value(0)).unwrap().dimensions(),
        (1024, 768)
    );
    assert_eq!(
        image::guess_format(imgs.value(1)).unwrap(),
        ImageFormat::Jpeg
    );
    assert_eq!(
        image::load_from_memory(imgs.value(1)).unwrap().dimensions(),
        (512, 1024)
    );
    assert_eq!(imgs.value(2), small_png.as_slice());
    assert!(imgs.is_null(3) && imgs.is_null(4));

    for edge in [0, 9000] {
        let query = format!("SELECT AI.IMAGE(bytes, {edge}) FROM files");
        let rejected = match context.sql(&query).await {
            Ok(frame) => frame.collect().await.is_err(),
            Err(_) => true,
        };
        assert!(rejected, "{edge}");
    }
    Ok(())
}

#[tokio::test]
async fn regexp_like_honors_snowflake_and_bigquery_dialects_through_sql() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("value", DataType::Utf8, false),
        Field::new("pattern", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec!["end", "ending"])),
            Arc::new(StringArray::from(vec!["en.", "en."])),
        ],
    )?;
    for (dialect, expected) in [
        (datafusion::config::Dialect::Snowflake, vec![true, false]),
        (datafusion::config::Dialect::BigQuery, vec![true, true]),
    ] {
        let context = session_context(Arc::new(NotRun))?;
        context
            .state_ref()
            .write()
            .config_mut()
            .options_mut()
            .sql_parser
            .dialect = dialect;
        context.register_table(
            "words",
            Arc::new(MemTable::try_new(
                Arc::clone(&schema),
                vec![vec![batch.clone()]],
            )?),
        )?;
        let batches = context
            .sql("SELECT REGEXP_LIKE(value, 'en.'), REGEXP_LIKE(value, pattern) FROM words")
            .await?
            .collect()
            .await?;
        let lit_col = batches[0].column(0).as_boolean();
        let dyn_col = batches[0].column(1).as_boolean();
        let got_lit: Vec<bool> = (0..lit_col.len()).map(|i| lit_col.value(i)).collect();
        let got_dyn: Vec<bool> = (0..dyn_col.len()).map(|i| dyn_col.value(i)).collect();
        assert_eq!(got_lit, expected, "{dialect}");
        assert_eq!(got_dyn, expected, "{dialect}");
    }
    Ok(())
}

fn wav_sine(sample_rate: u32, seconds: f64, channels: u16) -> Vec<u8> {
    let frames = (f64::from(sample_rate) * seconds).round() as usize;
    let data_bytes = (frames * usize::from(channels) * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * u32::from(channels) * 2).to_le_bytes());
    out.extend_from_slice(&(channels * 2).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..frames {
        let v = ((i as f64 / f64::from(sample_rate) * 440.0 * std::f64::consts::TAU).sin()
            * 16000.0) as i16;
        for _ in 0..channels {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

#[tokio::test]
async fn ai_audio_chunks_splits_resamples_and_validates_through_sql() -> Result<()> {
    let mut zero_rate_wav = wav_sine(16_000, 0.1, 1);
    zero_rate_wav[24..28].copy_from_slice(&0u32.to_le_bytes());
    let context = binary_context(vec![
        Some(wav_sine(8_000, 5.0, 2)),
        Some(b"not audio".to_vec()),
        None,
        Some(zero_rate_wav),
    ])?;

    let batches = context
        .sql("SELECT id, AI.AUDIO_CHUNKS(bytes, 2, 0.5) AS chunks FROM files ORDER BY id")
        .await?
        .collect()
        .await?;
    let list = batches[0].column(1).as_list::<i32>();
    assert!(!list.is_null(0));
    let first = list.value(0);
    let rows = first.as_struct();
    assert_eq!(rows.len(), 3);
    let indices: Vec<i32> = rows
        .column(0)
        .as_primitive::<datafusion::arrow::datatypes::Int32Type>()
        .values()
        .to_vec();
    assert_eq!(indices, vec![1, 2, 3]);
    let starts: Vec<f64> = rows
        .column(1)
        .as_primitive::<datafusion::arrow::datatypes::Float64Type>()
        .values()
        .to_vec();
    let ends: Vec<f64> = rows
        .column(2)
        .as_primitive::<datafusion::arrow::datatypes::Float64Type>()
        .values()
        .to_vec();
    assert_eq!(starts, vec![0.0, 1.5, 3.0]);
    assert_eq!(ends, vec![2.0, 3.5, 5.0]);
    let wavs = rows.column(3).as_binary::<i64>();
    assert_eq!(&wavs.value(0)[0..4], b"RIFF");
    assert_eq!(
        quail_datafusion::audio::audio_samples_at_rate(wavs.value(0), 16_000).unwrap(),
        32_000
    );
    assert!(list.is_null(1) && list.is_null(2) && list.is_null(3));

    let window = context
        .sql(
            "SELECT UNNEST(AI.AUDIO_CHUNKS(bytes, 2, 0, 1, 4))['start_seconds'] AS s \
             FROM files WHERE id = 'd0'",
        )
        .await?
        .collect()
        .await?;
    let sliced: Vec<f64> = window[0]
        .column(0)
        .as_primitive::<datafusion::arrow::datatypes::Float64Type>()
        .values()
        .to_vec();
    assert_eq!(sliced, vec![1.0, 3.0]);

    for bad in [
        "SELECT AI.AUDIO_CHUNKS(bytes, 0) FROM files",
        "SELECT AI.AUDIO_CHUNKS(bytes, 2, 2) FROM files",
        "SELECT AI.AUDIO_CHUNKS(bytes, 2, 0, 3, 2) FROM files",
    ] {
        let rejected = match context.sql(bad).await {
            Ok(frame) => frame.collect().await.is_err(),
            Err(_) => true,
        };
        assert!(rejected, "{bad}");
    }
    Ok(())
}
