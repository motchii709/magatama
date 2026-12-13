use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::sha256::{hex_encode, Sha256};

pub const MGTM_MAGIC: &[u8; 8] = b"MGTM\0\0\0\0";
pub const MGTM_FORMAT_VERSION: u32 = 1;
pub const MGTM_HEADER_SIZE: usize = 256;
pub const MGTM_TENSOR_DESC_SIZE: usize = 128;
pub const MGTM_ALIGN_BYTES: u64 = 128;
pub const MGTM_MAX_NDIM: u8 = 4;
pub const MGTM_MAX_TENSORS: u32 = 65_536;
pub const MGTM_MAX_META_SECTION: u64 = 64 * 1024 * 1024;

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

fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn read_i32_le(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off], b[off + 1], b[off + 2], b[off + 3], b[off + 4], b[off + 5], b[off + 6], b[off + 7],
    ])
}

fn align_up(v: u64, align: u64) -> Option<u64> {
    if v == 0 {
        return Some(0);
    }
    let rem = v % align;
    if rem == 0 {
        Some(v)
    } else {
        v.checked_add(align - rem)
    }
}

fn range_in_file(offset: u64, size: u64, file_size: u64) -> bool {
    if size == 0 {
        return offset <= file_size;
    }
    offset
        .checked_add(size)
        .is_some_and(|end| end <= file_size)
}

pub fn dtype_name(d: u16) -> &'static str {
    match d {
        0 => "FP32",
        1 => "FP16",
        2 => "BF16",
        3 => "Q8_0",
        10 => "Q2_DP4A",
        11 => "Q3_DP4A",
        12 => "Q4_DP4A",
        _ => "UNKNOWN",
    }
}

pub fn location_name(loc: u8) -> &'static str {
    match loc {
        0 => "DEVICE_VRAM",
        1 => "HOST_PINNED",
        _ => "UNKNOWN",
    }
}

pub fn verify_file(path: &Path, full_verify: bool) -> Result<VerifyReport, String> {
    let raw_file = File::open(path).map_err(|e| format!("open failed: {e}"))?;
    let actual_size = raw_file.metadata().map_err(|e| format!("stat failed: {e}"))?.len();
    let mut f = BufReader::with_capacity(4 * 1024 * 1024, raw_file);
    if actual_size < MGTM_HEADER_SIZE as u64 {
        return Err("File smaller than 256-byte MgtmHeader".into());
    }
    let mut hdr_raw = [0u8; MGTM_HEADER_SIZE];
    f.read_exact(&mut hdr_raw)
        .map_err(|e| format!("header read failed: {e}"))?;
    if &hdr_raw[0..8] != MGTM_MAGIC {
        return Err("Invalid magic bytes".into());
    }
    let format_version = read_u32_le(&hdr_raw, 8);
    let header_size = read_u32_le(&hdr_raw, 12);
    if format_version != MGTM_FORMAT_VERSION || header_size != MGTM_HEADER_SIZE as u32 {
        return Err(format!(
            "Unsupported version/header_size: v{format_version}, {header_size}B"
        ));
    }
    if hdr_raw[176..256].iter().any(|&b| b != 0) {
        return Err("Non-zero reserved header bytes".into());
    }

    let mut header_meta_sha256 = [0u8; 32];
    header_meta_sha256.copy_from_slice(&hdr_raw[112..144]);
    let mut file_sha256 = [0u8; 32];
    file_sha256.copy_from_slice(&hdr_raw[144..176]);

    let hdr = MgtmHeader {
        format_version,
        header_size,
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
        header_meta_sha256,
        file_sha256,
    };
    if hdr.file_size != actual_size {
        return Err(format!(
            "File size mismatch: header={} actual={}",
            hdr.file_size, actual_size
        ));
    }

    // Pre-allocation & pre-SHA bounds validation (Issue #12)
    if hdr.tensor_count > MGTM_MAX_TENSORS {
        return Err(format!("invalid tensor_count: {}", hdr.tensor_count));
    }
    if hdr.metadata_size > MGTM_MAX_META_SECTION
        || hdr.tensor_dir_size > MGTM_MAX_META_SECTION
        || hdr.string_table_size > MGTM_MAX_META_SECTION
    {
        return Err("invalid metadata/directory/strtab section size exceeds 64 MiB limit".into());
    }
    let min_dir_bytes = (hdr.tensor_count as u64) * (MGTM_TENSOR_DESC_SIZE as u64);
    if hdr.tensor_dir_size < min_dir_bytes {
        return Err(format!(
            "invalid tensor_dir_size {} < tensor_count({}) * 128",
            hdr.tensor_dir_size, hdr.tensor_count
        ));
    }
    if !range_in_file(hdr.metadata_offset, hdr.metadata_size, actual_size)
        || !range_in_file(hdr.tensor_dir_offset, hdr.tensor_dir_size, actual_size)
        || !range_in_file(hdr.string_table_offset, hdr.string_table_size, actual_size)
        || !range_in_file(hdr.vram_data_offset, hdr.vram_data_size, actual_size)
        || !range_in_file(hdr.host_data_offset, hdr.host_data_size, actual_size)
    {
        return Err("invalid header section offset/size out of file bounds".into());
    }

    let mut meta_bytes = vec![0u8; hdr.metadata_size as usize];
    f.seek(SeekFrom::Start(hdr.metadata_offset))
        .map_err(|e| e.to_string())?;
    f.read_exact(&mut meta_bytes).map_err(|e| e.to_string())?;
    let mut dir_bytes = vec![0u8; hdr.tensor_dir_size as usize];
    f.seek(SeekFrom::Start(hdr.tensor_dir_offset))
        .map_err(|e| e.to_string())?;
    f.read_exact(&mut dir_bytes).map_err(|e| e.to_string())?;
    let mut str_bytes = vec![0u8; hdr.string_table_size as usize];
    f.seek(SeekFrom::Start(hdr.string_table_offset))
        .map_err(|e| e.to_string())?;
    f.read_exact(&mut str_bytes).map_err(|e| e.to_string())?;

    let mut h_meta = Sha256::new();
    h_meta.update(&hdr_raw[0..112]);
    h_meta.update(&meta_bytes);
    h_meta.update(&dir_bytes);
    h_meta.update(&str_bytes);
    let got_meta = h_meta.finalize();
    if got_meta != hdr.header_meta_sha256 {
        return Err(format!(
            "header_meta_sha256 mismatch: expected {} got {}",
            hex_encode(&hdr.header_meta_sha256),
            hex_encode(&got_meta)
        ));
    }

    // Parse & cross-field validate all tensor descriptors (Issue #52)
    let mut tensors = Vec::with_capacity(hdr.tensor_count as usize);
    for i in 0..hdr.tensor_count as usize {
        let rec = &dir_bytes[i * MGTM_TENSOR_DESC_SIZE..(i + 1) * MGTM_TENSOR_DESC_SIZE];
        let noff = read_u32_le(rec, 0) as usize;
        let nlen = read_u32_le(rec, 4) as usize;
        let nend = noff
            .checked_add(nlen)
            .ok_or_else(|| format!("invalid tensor[{i}] name offset overflow"))?;
        if nend > str_bytes.len() {
            return Err(format!(
                "invalid tensor[{i}] name range {noff}..{nend} exceeds string table ({})",
                str_bytes.len()
            ));
        }
        let name = String::from_utf8(str_bytes[noff..nend].to_vec())
            .map_err(|e| format!("invalid tensor[{i}] UTF-8 name: {e}"))?;

        let dtype = read_u16_le(rec, 8);
        let ndim = rec[10];
        let location = rec[11];
        if ndim == 0 || ndim > MGTM_MAX_NDIM {
            return Err(format!(
                "invalid ndim={} for tensor {name} (expected 1..={MGTM_MAX_NDIM})",
                ndim
            ));
        }
        if location > 1 {
            return Err(format!("invalid location={} for tensor {name}", location));
        }

        let data_offset = read_u64_le(rec, 56);
        let data_bytes = read_u64_le(rec, 64);
        let padded_bytes = read_u64_le(rec, 72);
        let expected_padded = align_up(data_bytes, MGTM_ALIGN_BYTES)
            .ok_or_else(|| format!("invalid data_bytes overflow for tensor {name}"))?;
        if padded_bytes != 0 && padded_bytes != expected_padded {
            return Err(format!(
                "invalid padded_bytes={padded_bytes} (expected {expected_padded}) for tensor {name}"
            ));
        }
        let span = padded_bytes.max(data_bytes);
        if data_offset < MGTM_HEADER_SIZE as u64 || !range_in_file(data_offset, span, actual_size) {
            return Err(format!(
                "invalid data range [{data_offset}..+{span}) out of bounds for tensor {name}"
            ));
        }
        // Issue #83: validate tensor payload falls strictly within its declared VRAM or Host section
        let (sec_off, sec_size, sec_label) = if location == 0 {
            (hdr.vram_data_offset, hdr.vram_data_size, "VRAM")
        } else {
            (hdr.host_data_offset, hdr.host_data_size, "HOST")
        };
        let in_section = data_offset.checked_sub(sec_off).and_then(|rel| rel.checked_add(span).map(|end| end <= sec_size && (span > 0 || rel < sec_size || sec_size == 0))).unwrap_or(false);
        if !in_section {
            return Err(format!(
                "tensor {name} (location={location}/{sec_label}) range [{data_offset}..+{span}) outside {sec_label} section [{sec_off}..+{sec_size})"
            ));
        }

        let mut tsha = [0u8; 32];
        tsha.copy_from_slice(&rec[80..112]);

        tensors.push(MgtmTensorInfo {
            name,
            dtype,
            ndim,
            location,
            role: read_u16_le(rec, 12),
            group_size: read_u16_le(rec, 14),
            tensor_flags: read_u32_le(rec, 16),
            layer_index: read_i32_le(rec, 20),
            shape: [
                read_u64_le(rec, 24),
                read_u64_le(rec, 32),
                read_u64_le(rec, 40),
                read_u64_le(rec, 48),
            ],
            data_offset,
            data_bytes,
            padded_bytes,
            sha256: tsha,
        });
    }

    // Single-pass streaming verification for full_verify (Issue #17)
    if full_verify {
        let mut io_buf = vec![0u8; 4 * 1024 * 1024];
        let mut h_file = Sha256::new();
        h_file.update(&hdr_raw[0..144]);
        h_file.update(&[0u8; 32]);
        h_file.update(&hdr_raw[176..256]);

        // Check whether tensors are non-overlapping and sorted by data_offset
        let mut sorted_non_overlap = true;
        for w in tensors.windows(2) {
            let end0 = w[0].data_offset.saturating_add(w[0].data_bytes);
            if end0 > w[1].data_offset {
                sorted_non_overlap = false;
                break;
            }
        }

        f.seek(SeekFrom::Start(MGTM_HEADER_SIZE as u64))
            .map_err(|e| e.to_string())?;
        let mut file_pos = MGTM_HEADER_SIZE as u64;
        let mut cur_t: usize = 0;
        let mut h_tensor = Sha256::new();

        loop {
            let n = match f.read(&mut io_buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.to_string()),
            };
            let chunk = &io_buf[..n];
            let chunk_start = file_pos;
            let chunk_end = file_pos + n as u64;
            h_file.update(chunk);

            if sorted_non_overlap {
                while cur_t < tensors.len() {
                    let t = &tensors[cur_t];
                    let t_start = t.data_offset;
                    let t_end = t_start + t.data_bytes;
                    if t_end <= chunk_start {
                        // Zero-byte tensor already passed
                        let got_t = h_tensor.finalize();
                        if got_t != t.sha256 {
                            return Err(format!("Tensor SHA-256 mismatch for {}", t.name));
                        }
                        h_tensor = Sha256::new();
                        cur_t += 1;
                        continue;
                    }
                    if t_start >= chunk_end {
                        break;
                    }
                    let ov_start = t_start.max(chunk_start);
                    let ov_end = t_end.min(chunk_end);
                    if ov_end > ov_start {
                        let lo = (ov_start - chunk_start) as usize;
                        let hi = (ov_end - chunk_start) as usize;
                        h_tensor.update(&chunk[lo..hi]);
                    }
                    if chunk_end >= t_end {
                        let got_t = h_tensor.finalize();
                        if got_t != t.sha256 {
                            return Err(format!("Tensor SHA-256 mismatch for {}", t.name));
                        }
                        h_tensor = Sha256::new();
                        cur_t += 1;
                    } else {
                        break;
                    }
                }
            }
            file_pos = chunk_end;
        }

        // Handle any trailing zero-byte tensors
        if sorted_non_overlap {
            while cur_t < tensors.len() {
                let t = &tensors[cur_t];
                let got_t = h_tensor.finalize();
                if got_t != t.sha256 {
                    return Err(format!("Tensor SHA-256 mismatch for {}", t.name));
                }
                h_tensor = Sha256::new();
                cur_t += 1;
            }
        } else {
            // Fallback for out-of-order/overlapping tensor layouts
            for t in &tensors {
                f.seek(SeekFrom::Start(t.data_offset))
                    .map_err(|e| e.to_string())?;
                let mut h_t = Sha256::new();
                let mut rem = t.data_bytes;
                while rem > 0 {
                    let n = (rem as usize).min(io_buf.len());
                    f.read_exact(&mut io_buf[..n]).map_err(|e| e.to_string())?;
                    h_t.update(&io_buf[..n]);
                    rem -= n as u64;
                }
                let got_t = h_t.finalize();
                if got_t != t.sha256 {
                    return Err(format!("Tensor SHA-256 mismatch for {}", t.name));
                }
            }
        }

        let got_file = h_file.finalize();
        if got_file != hdr.file_sha256 {
            return Err(format!(
                "file_sha256 mismatch: expected {} got {}",
                hex_encode(&hdr.file_sha256),
                hex_encode(&got_file)
            ));
        }
    }

    Ok(VerifyReport {
        header: hdr,
        metadata_json: String::from_utf8(meta_bytes).map_err(|e| e.to_string())?,
        tensors,
        full_verified: full_verify,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn build_synthetic_mgtm(ndim: u8, name_off: u32, name_len: u32, corrupt_data: bool) -> Vec<u8> {
        let meta = b"{}";
        let strtab = b"weight.0";
        let payload = vec![0xABu8; 16];
        let mut padded = payload.clone();
        padded.resize(128, 0);

        let meta_off = 256u64;
        let dir_off = meta_off + meta.len() as u64;
        let str_off = dir_off + 128;
        let vram_off = align_up(str_off + strtab.len() as u64, 128).unwrap();
        let file_size = vram_off + padded.len() as u64;

        let mut tsha_h = Sha256::new();
        tsha_h.update(&payload);
        let tsha = tsha_h.finalize();

        let mut desc = [0u8; 128];
        desc[0..4].copy_from_slice(&name_off.to_le_bytes());
        desc[4..8].copy_from_slice(&name_len.to_le_bytes());
        desc[8..10].copy_from_slice(&0u16.to_le_bytes()); // FP32
        desc[10] = ndim;
        desc[11] = 0; // VRAM
        desc[24..32].copy_from_slice(&4u64.to_le_bytes());
        desc[56..64].copy_from_slice(&vram_off.to_le_bytes());
        desc[64..72].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        desc[72..80].copy_from_slice(&(padded.len() as u64).to_le_bytes());
        desc[80..112].copy_from_slice(&tsha);

        let mut hdr = [0u8; 256];
        hdr[0..8].copy_from_slice(MGTM_MAGIC);
        hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
        hdr[12..16].copy_from_slice(&256u32.to_le_bytes());
        hdr[20..24].copy_from_slice(&1u32.to_le_bytes());
        hdr[24..32].copy_from_slice(&file_size.to_le_bytes());
        hdr[32..40].copy_from_slice(&meta_off.to_le_bytes());
        hdr[40..48].copy_from_slice(&(meta.len() as u64).to_le_bytes());
        hdr[48..56].copy_from_slice(&dir_off.to_le_bytes());
        hdr[56..64].copy_from_slice(&128u64.to_le_bytes());
        hdr[64..72].copy_from_slice(&str_off.to_le_bytes());
        hdr[72..80].copy_from_slice(&(strtab.len() as u64).to_le_bytes());
        hdr[80..88].copy_from_slice(&vram_off.to_le_bytes());
        hdr[88..96].copy_from_slice(&(padded.len() as u64).to_le_bytes());
        hdr[96..104].copy_from_slice(&file_size.to_le_bytes());
        hdr[104..112].copy_from_slice(&0u64.to_le_bytes());

        let mut hm = Sha256::new();
        hm.update(&hdr[0..112]);
        hm.update(meta);
        hm.update(&desc);
        hm.update(strtab);
        let hmeta = hm.finalize();
        hdr[112..144].copy_from_slice(&hmeta);

        let mut buf = vec![0u8; file_size as usize];
        buf[0..256].copy_from_slice(&hdr);
        buf[meta_off as usize..meta_off as usize + meta.len()].copy_from_slice(meta);
        buf[dir_off as usize..dir_off as usize + 128].copy_from_slice(&desc);
        buf[str_off as usize..str_off as usize + strtab.len()].copy_from_slice(strtab);
        buf[vram_off as usize..vram_off as usize + padded.len()].copy_from_slice(&padded);

        let mut hf = Sha256::new();
        hf.update(&buf[0..144]);
        hf.update(&[0u8; 32]);
        hf.update(&buf[176..]);
        let fsha = hf.finalize();
        buf[144..176].copy_from_slice(&fsha);

        if corrupt_data {
            buf[vram_off as usize] ^= 0xFF;
        }
        buf
    }

    fn test_tmp_path(name: &str) -> std::path::PathBuf {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target");
        let _ = std::fs::create_dir_all(&dir);
        dir.join(format!("{name}_{}.mgtm", std::process::id()))
    }

    #[test]
    fn test_valid_single_pass_verify() {
        let data = build_synthetic_mgtm(1, 0, 8, false);
        let p = test_tmp_path("mgtm_test_valid");
        File::create(&p).unwrap().write_all(&data).unwrap();
        let rep = verify_file(&p, true).unwrap();
        assert!(rep.full_verified);
        assert_eq!(rep.tensors.len(), 1);
        assert_eq!(rep.tensors[0].name, "weight.0");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn test_reject_corrupt_payload() {
        let data = build_synthetic_mgtm(1, 0, 8, true);
        let p = test_tmp_path("mgtm_test_corrupt");
        File::create(&p).unwrap().write_all(&data).unwrap();
        let err = verify_file(&p, true).unwrap_err();
        assert!(err.contains("Tensor SHA-256 mismatch"), "got: {err}");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn test_reject_invalid_ndim_without_panic() {
        let data = build_synthetic_mgtm(200, 0, 8, false);
        let p = test_tmp_path("mgtm_test_bad_ndim");
        File::create(&p).unwrap().write_all(&data).unwrap();
        let err = verify_file(&p, false).unwrap_err();
        assert!(err.contains("invalid ndim"), "got: {err}");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn test_reject_oob_name_offset_without_panic() {
        let data = build_synthetic_mgtm(1, 99999, 8, false);
        let p = test_tmp_path("mgtm_test_bad_name");
        File::create(&p).unwrap().write_all(&data).unwrap();
        let err = verify_file(&p, false).unwrap_err();
        assert!(err.contains("name range"), "got: {err}");
        let _ = std::fs::remove_file(&p);
    }
}
