use byteorder::{LittleEndian, ReadBytesExt};
use memmap2::Mmap;
use std::fs::File;
use std::io::{self, Cursor};
use std::path::Path;

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian

#[derive(Debug, Clone)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
    pub file_bytes: u64,
}

/// Zero-copy mmap GGUF header reader (modeled after bitarray/large).
pub fn inspect_gguf(path: &Path) -> io::Result<GgufHeader> {
    let file = File::open(path)?;
    let file_bytes = file.metadata()?.len();
    let mmap = unsafe { Mmap::map(&file)? };
    if mmap.len() < 24 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "file smaller than 24-byte GGUF header",
        ));
    }

    let mut cur = Cursor::new(&mmap[..24]);
    let magic = cur.read_u32::<LittleEndian>()?;
    if magic != GGUF_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid GGUF magic: 0x{magic:08x}"),
        ));
    }
    let version = cur.read_u32::<LittleEndian>()?;
    let tensor_count = cur.read_u64::<LittleEndian>()?;
    let metadata_kv_count = cur.read_u64::<LittleEndian>()?;

    Ok(GgufHeader {
        version,
        tensor_count,
        metadata_kv_count,
        file_bytes,
    })
}
