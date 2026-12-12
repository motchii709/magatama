# Magatama `.mgtm` v1 Binary Format Specification

Canonical source of truth: [`include/mgtm_format.h`](../include/mgtm_format.h) (C/C++), [`rust/src/mgtm.rs`](../rust/src/mgtm.rs) (Rust), and [`tools/mgtm_format.py`](../tools/mgtm_format.py) (Python).

All multi-byte integers are **little-endian**. Every section and tensor payload is aligned to **`MGTM_ALIGN_BYTES = 128` bytes** for zero-copy `mmap` and CUDA 128-bit vectorized loads (data sections may additionally start on 4096-byte page boundaries).

## 1. File Layout

| Offset | Section | Notes |
| :--- | :--- | :--- |
| `0` | `MgtmHeader` (256 bytes) | Magic `MGTM\x00\x00\x00\x00` (`8 bytes`), separate `format_version = 1` (`uint32_t`), offsets/sizes, SHA-256 digests |
| `metadata_offset` | UTF-8 JSON Metadata | Model name, `quant_profile`, layer count, `max_ctx_supported`, `eos_token_ids` |
| `tensor_dir_offset` | `MgtmTensorDesc[tensor_count]` | `128 bytes` per tensor descriptor |
| `string_table_offset` | String Table | UTF-8 tensor names addressed by `(name_offset, name_length)` (NUL terminator optional) |
| `vram_data_offset` | `DEVICE_VRAM` Tensor Payloads | Contiguous 128-byte aligned payloads copied to GPU VRAM |
| `host_data_offset` | `HOST_PINNED` Tensor Payloads | Contiguous 128-byte aligned payloads (e.g. `embed_tokens`) |

## 2. Header & Tensor Flags

- **Header Flags (`MgtmHeaderFlags`, `uint32_t`)**:
  - `1 << 0`: `HAS_MTP` — `mtp.*` tensors included.
  - `1 << 1`: `HAS_HOST_EMBED` — `embed_tokens` placed in `HOST_PINNED` RAM.
  - `1 << 2`: `VISION_EXCLUDED` — `model.visual.*` tensors excluded.
  - `1 << 3`: `HAS_TENSOR_SHA256` — per-tensor SHA-256 populated in every `MgtmTensorDesc`.
  - `1 << 4`: `GSQ_RCO_CALIBRATED` — weights quantized with Hessian-weighted AWM-RCO / Cholesky compensation.
- **Tensor Flags (`MgtmTensorFlags`, `uint32_t`)**:
  - `1 << 0`: `ROW_MAJOR`
  - `1 << 1`: `HAS_SHA256`
  - `1 << 2`: `GSQ_RCO_APPLIED`

## 3. Data Types (`MgtmDtype`) & Odd-Grid `__dp4a` Packing

| ID | Name (Aliases) | Group Size | Bits/Weight | Formula / Bit Layout |
| :---: | :--- | :---: | :---: | :--- |
| `0` | `FP32` | 1 | 32.0 | IEEE-754 float32 |
| `1` | `FP16` | 1 | 16.0 | IEEE-754 float16 |
| `2` | `BF16` | 1 | 16.0 | bfloat16 |
| `3` | `Q8_0` | 32 | 8.5 | `int8[numel]` + `fp16[numel/32]` scales; $w \approx s \cdot q$ |
| `10` | `Q2_DP4A` (`Q2_SM75`) | 64 | 2.25 | `uint32[numel/16]` (`sub` in 2-bit slices per byte lane) + `fp16[numel/64]`; $w \approx s(2q - 3), q \in \{0..3\}$ |
| `11` | `Q3_DP4A` (`Q3_SM75`) | 128 | 3.125 | `uint32[numel/16]` low 2b + `uint16[numel/16]` high 1b (`bit = sub*4 + lane`) + `fp16[numel/128]`; $w \approx s(2q - 7), q \in \{0..7\}$ |
| `12` | `Q4_DP4A` (`Q4_SM75`) | 128 | 4.125 | `uint32[numel/8]` (2 nibbles per byte lane) + `fp16[numel/128]`; $w \approx s(2q - 15), q \in \{0..15\}$ |

Algebraic identity for `__dp4a` odd-grid inner products ($K$-group dot product with INT8 activation $\hat{x}_i$):
$$\sum_i w_i x_i \approx s_w s_x \left(2 \sum_i q_i \hat{x}_i - (2^b - 1) \sum_i \hat{x}_i\right)$$

## 4. 3-Stage SHA-256 Integrity Chain

1. **Stage 1 (`header_meta_sha256`, header bytes `112..144`)**: SHA-256 over the first 112 header bytes + metadata JSON + tensor directory + string table.
2. **Stage 2 (`MgtmTensorDesc.sha256`, descriptor bytes `80..112`)**: SHA-256 over each tensor's exact unpadded `data_bytes` payload.
3. **Stage 3 (`file_sha256`, header bytes `144..176`)**: Full-file SHA-256 with bytes `144..176` zeroed.
