use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Arc;

use arrow::buffer::Buffer;
use arrow::ipc::convert::try_fb_to_schema;
use arrow::ipc::reader::{FileDecoder, read_footer_length};
use arrow::ipc::writer::{FileWriter, IpcWriteOptions};
use arrow::ipc::{MetadataVersion, root_as_footer};
use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::{DataFusionError, Result};
use memmap2::Mmap;

pub type Table = (SchemaRef, Vec<RecordBatch>);

const TRAILER: usize = 10;

const ALIGNMENT: usize = 64;

fn failure(error: impl std::fmt::Display) -> DataFusionError {
    DataFusionError::Execution(error.to_string())
}

pub fn write_table(path: &Path, (schema, batches): &Table) -> Result<()> {
    let file = File::create_new(path)?;
    let options = IpcWriteOptions::try_new(ALIGNMENT, false, MetadataVersion::V5)?;
    let mut writer = FileWriter::try_new_with_options(BufWriter::new(file), schema, options)?;
    for batch in batches {
        writer.write(batch)?;
    }
    writer.finish()?;
    Ok(())
}

pub fn read_table(path: &Path, remove: bool) -> Result<Table> {
    let file = File::open(path)?;
    let mapped = unsafe { Mmap::map(&file) }?;
    if remove {
        std::fs::remove_file(path)?;
    }
    let length = mapped.len();
    let start = NonNull::new(mapped.as_ptr().cast_mut())
        .ok_or_else(|| failure("a shared table mapped at no address"))?;
    let buffer = unsafe { Buffer::from_custom_allocation(start, length, Arc::new(mapped)) };
    let malformed = || failure("a shared table is not an Arrow IPC file");
    let trailer = length.checked_sub(TRAILER).ok_or_else(malformed)?;
    let footer_length = read_footer_length(buffer[trailer..].try_into().map_err(|_| malformed())?)?;
    let footer_start = trailer.checked_sub(footer_length).ok_or_else(malformed)?;
    let footer = root_as_footer(&buffer[footer_start..trailer]).map_err(failure)?;
    let schema = Arc::new(try_fb_to_schema(footer.schema().ok_or_else(malformed)?)?);
    let mut decoder =
        FileDecoder::new(Arc::clone(&schema), footer.version()).with_require_alignment(true);
    let block = |offset: i64, metadata: i32, body: i64| -> Result<Buffer> {
        let offset = usize::try_from(offset).map_err(|_| malformed())?;
        let size = usize::try_from(metadata)
            .ok()
            .zip(usize::try_from(body).ok())
            .and_then(|(metadata, body)| metadata.checked_add(body))
            .ok_or_else(malformed)?;
        if offset.checked_add(size).is_none_or(|end| end > length) {
            return Err(malformed());
        }
        Ok(buffer.slice_with_length(offset, size))
    };
    for found in footer.dictionaries().iter().flatten() {
        let data = block(found.offset(), found.metaDataLength(), found.bodyLength())?;
        decoder.read_dictionary(found, &data)?;
    }
    let mut batches = Vec::new();
    for found in footer.recordBatches().iter().flatten() {
        let data = block(found.offset(), found.metaDataLength(), found.bodyLength())?;
        batches.extend(decoder.read_record_batch(found, &data)?);
    }
    Ok((schema, batches))
}
