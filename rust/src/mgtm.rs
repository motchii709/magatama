//! Zero-dependency `.mgtm` (v1) binary parser and 3-level SHA-256 verifier.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use crate::sha256::{hex_encode, Sha256};

pub const MGTM_MAGIC: &[u8; 8] = b"MGTM\0\0\0\0";
pub const MGTM_FORMAT_VERSION: u32 = 1;
pub const MGTM_HEADER_SIZE: usize = 256;
pub const MGTM_TENSOR_DESC_SIZE: usize = 128;
pub const MGTM_ALIGN_BYTES: u64 = 128;

#[derive(Debug, Clone)]
pub struct MgtmHeader {
    pub format_version: u32,
    pub header_size: u32,
    pub flags: u32,
    pub tensor_count: u32,
    pub file_size: u64,
    pub metadata_offset: u64,
    pub metadata_size: u64,
    pub tensor_dir_offset: u64,
    pub tensor_dir_size: u64,
    pub string_table_offset: u64,
    pub string_table_size: u64,
    pub vram_data_offset: u64,
    pub vram_data_size: u64,
    pub host_data_offset: u64,
    pub host_data_size: u64,
    pub header_meta_sha256: [u8; 32],
    pub file_sha256: [u8; 32],
}

#[derive(Debug, Clone)]
pub struct MgtmTensorInfo {
    pub name: String,
    pub dtype: u16,
    pub ndim: u8,
    pub location: u8,
    pub role: u16,
    pub group_size: u16,
    pub tensor_flags: u32,
    pub layer_index: i32,
    pub shape: [u64; 4],
    pub data_offset: u64,
    pub data_bytes: u64,
    pub padded_bytes: u64,
    pub sha256: [u8; 32],
}

#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub header: MgtmHeader,
    pub metadata_json: String,
    pub tensors: Vec<MgtmTensorInfo>,
    pub full_verified: bool,
}

fn read_u16_le(b: &[u8], off: usize) -> u16 { u16::from_le_bytes([b[off], b[off + 1]]) }
fn read_u32_le(b: &[u8], off: usize) -> u32 { u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]) }
fn read_i32_le(b: &[u8], off: usize) -> i32 { i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]) }
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([b[off], b[off+1], b[off+2], b[off+3], b[off+4], b[off+5], b[off+6], b[off+7]])
}

pub fn dtype_name(d: u16) -> &'static str {
    match d {
        0 => "FP32", 1 => "FP16", 2 => "BF16", 3 => "Q8_0",
        10 => "Q2_DP4A", 11 => "Q3_DP4A", 12 => "Q4_DP4A", _ => "UNKNOWN",
    }
}

pub fn location_name(loc: u8) -> &'static str {
    match loc { 0 => "DEVICE_VRAM", 1 => "HOST_PINNED", _ => "UNKNOWN" }
}

pub fn verify_file(path: &Path, full_verify: bool) -> Result<VerifyReport, String> {
    let mut f = File::open(path).map_err(|e| format!("open failed: {e}"))?;
    let actual_size = f.metadata().map_err(|e| format!("stat failed: {e}"))?.len();
    if actual_size < MGTM_HEADER_SIZE as u64 {
        return Err("File smaller than 256-byte MgtmHeader".into());
    }
    let mut hdr_raw = [0u8; MGTM_HEADER_SIZE];
    f.read_exact(&mut hdr_raw).map_err(|e| format!("header read failed: {e}"))?;
    if &hdr_raw[0..8] != MGTM_MAGIC { return Err("Invalid magic bytes".into()); }
    let format_version = read_u32_le(&hdr_raw, 8);
    let header_size = read_u32_le(&hdr_raw, 12);
    if format_version != MGTM_FORMAT_VERSION || header_size != MGTM_HEADER_SIZE as u32 {
        return Err(format!("Unsupported version/header_size: v{format_version}, {header_size}B"));
    }
    if hdr_raw[176..256].iter().any(|&b| b != 0) { return Err("Non-zero reserved header bytes".into()); }

    let mut header_meta_sha256 = [0u8; 32];
    header_meta_sha256.copy_from_slice(&hdr_raw[112..144]);
    let mut file_sha256 = [0u8; 32];
    file_sha256.copy_from_slice(&hdr_raw[144..176]);

    let hdr = MgtmHeader {
        format_version, header_size,
        flags: read_u32_le(&hdr_raw, 16),
        tensor_count: read_u32_le(&hdr_raw, 20),
        file_size: read_u64_le(&hdr_raw, 24),
        metadata_offset: read_u64_le(&hdr_raw, 32),
        metadata_size: read_u64_le(&hdr_raw, 40),
        tensor_dir_offset: read_u64_le(&hdr_raw, 48),
        tensor_dir_size: read_u64_le(&hdr_raw, 56),
        string_table_offset: read_u64_le(&hdr_raw, 64),
        string_table_size: read_u64_le(&hdr_raw, 72),
        vram_data_offset: read_u64_le(&hdr_raw, 80),
        vram_data_size: read_u64_le(&hdr_raw, 88),
        host_data_offset: read_u64_le(&hdr_raw, 96),
        host_data_size: read_u64_le(&hdr_raw, 104),
        header_meta_sha256, file_sha256,
    };
    if hdr.file_size != actual_size {
        return Err(format!("File size mismatch: header={} actual={}", hdr.file_size, actual_size));
    }

    let mut meta_bytes = vec![0u8; hdr.metadata_size as usize];
    f.seek(SeekFrom::Start(hdr.metadata_offset)).map_err(|e| e.to_string())?;
    f.read_exact(&mut meta_bytes).map_err(|e| e.to_string())?;
    let mut dir_bytes = vec![0u8; hdr.tensor_dir_size as usize];
    f.seek(SeekFrom::Start(hdr.tensor_dir_offset)).map_err(|e| e.to_string())?;
    f.read_exact(&mut dir_bytes).map_err(|e| e.to_string())?;
    let mut str_bytes = vec![0u8; hdr.string_table_size as usize];
    f.seek(SeekFrom::Start(hdr.string_table_offset)).map_err(|e| e.to_string())?;
    f.read_exact(&mut str_bytes).map_err(|e| e.to_string())?;

    let mut h_meta = Sha256::new();
    h_meta.update(&hdr_raw[0..112]);
    h_meta.update(&meta_bytes);
    h_meta.update(&dir_bytes);
    h_meta.update(&str_bytes);
    let got_meta = h_meta.finalize();
    if got_meta != hdr.header_meta_sha256 {
        return Err(format!("header_meta_sha256 mismatch: expected {} got {}", hex_encode(&hdr.header_meta_sha256), hex_encode(&got_meta)));
    }

    let mut tensors = Vec::with_capacity(hdr.tensor_count as usize);
    let mut io_buf = vec![0u8; 4 * 1024 * 1024];

    for i in 0..hdr.tensor_count as usize {
        let rec = &dir_bytes[i * MGTM_TENSOR_DESC_SIZE..(i + 1) * MGTM_TENSOR_DESC_SIZE];
        let noff = read_u32_le(rec, 0) as usize;
        let nlen = read_u32_le(rec, 4) as usize;
        let name = String::from_utf8(str_bytes[noff..noff + nlen].to_vec()).map_err(|e| e.to_string())?;
        let data_offset = read_u64_le(rec, 56);
        let data_bytes = read_u64_le(rec, 64);
        let padded_bytes = read_u64_le(rec, 72);
        let mut tsha = [0u8; 32];
        tsha.copy_from_slice(&rec[80..112]);

        if full_verify {
            f.seek(SeekFrom::Start(data_offset)).map_err(|e| e.to_string())?;
            let mut h_t = Sha256::new();
            let mut rem = data_bytes;
            while rem > 0 {
                let n = (rem as usize).min(io_buf.len());
                f.read_exact(&mut io_buf[..n]).map_err(|e| e.to_string())?;
                h_t.update(&io_buf[..n]);
                rem -= n as u64;
            }
            let got_t = h_t.finalize();
            if got_t != tsha {
                return Err(format!("Tensor SHA-256 mismatch for {name}"));
            }
        }
        tensors.push(MgtmTensorInfo {
            name, dtype: read_u16_le(rec, 8), ndim: rec[10], location: rec[11],
            role: read_u16_le(rec, 12), group_size: read_u16_le(rec, 14),
            tensor_flags: read_u32_le(rec, 16), layer_index: read_i32_le(rec, 20),
            shape: [read_u64_le(rec, 24), read_u64_le(rec, 32), read_u64_le(rec, 40), read_u64_le(rec, 48)],
            data_offset, data_bytes, padded_bytes, sha256: tsha,
        });
    }

    if full_verify {
        let mut h_file = Sha256::new();
        h_file.update(&hdr_raw[0..144]);
        h_file.update(&[0u8; 32]);
        h_file.update(&hdr_raw[176..256]);
        f.seek(SeekFrom::Start(MGTM_HEADER_SIZE as u64)).map_err(|e| e.to_string())?;
        loop {
            match f.read(&mut io_buf) {
                Ok(0) => break,
                Ok(n) => h_file.update(&io_buf[..n]),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.to_string()),
            }
        }
        let got_file = h_file.finalize();
        if got_file != hdr.file_sha256 {
            return Err(format!("file_sha256 mismatch: expected {} got {}", hex_encode(&hdr.file_sha256), hex_encode(&got_file)));
        }
    }

    Ok(VerifyReport {
        header: hdr,
        metadata_json: String::from_utf8(meta_bytes).map_err(|e| e.to_string())?,
        tensors,
        full_verified: full_verify,
    })
}
