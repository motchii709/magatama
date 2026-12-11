#!/usr/bin/env python3
"""Generate a tiny spec-compliant v1 .mgtm toy model for CI & E2E smoke tests (Issue #32).

Produces a valid 2-layer synthetic Magatama binary with:
  - 256-byte MgtmHeader
  - JSON metadata (architecture, dimensions, quantization)
  - 128-byte MgtmTensorDesc directory + string table
  - 128-byte aligned DEVICE_VRAM (FP16/FP32/Q3_DP4A) and HOST_PINNED (Q8_0) tensor payloads
  - Full 3-level SHA-256 digests (per-tensor, header_meta_sha256, file_sha256)
"""

import hashlib
import json
import os
import struct
import sys
from pathlib import Path

MGTM_MAGIC = b"MGTM\x00\x00\x00\x00"
MGTM_FORMAT_VERSION = 1
MGTM_HEADER_SIZE = 256
MGTM_TENSOR_DESC_SIZE = 128
MGTM_ALIGN = 128

DTYPE_FP32 = 0
DTYPE_FP16 = 1
DTYPE_Q8_0 = 3
DTYPE_Q3_DP4A = 11

LOC_VRAM = 0
LOC_HOST = 1

ROLE_BODY = 0
ROLE_EMBED = 1
ROLE_LM_HEAD = 2
ROLE_NORM = 4
ROLE_SSM = 5

FLAG_HAS_HOST_EMBED = 1 << 1
FLAG_HAS_TENSOR_SHA256 = 1 << 3

TFLAG_ROW_MAJOR = 1 << 0
TFLAG_HAS_SHA256 = 1 << 1


def align_up(v: int, a: int = MGTM_ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def det_bytes(seed_tag: str, nbytes: int) -> bytes:
    """Deterministic pseudo-random bytes using SHA-256 counter mode."""
    out = bytearray()
    ctr = 0
    while len(out) < nbytes:
        out.extend(hashlib.sha256(f"{seed_tag}:{ctr}".encode("utf-8")).digest())
        ctr += 1
    return bytes(out[:nbytes])


def make_toy_mgtm(out_path: str) -> dict:
    hidden = 128
    vocab = 256
    num_layers = 2

    # Build synthetic tensors covering both DEVICE_VRAM and HOST_PINNED regions
    # Q3_DP4A group size = 128, 50 bytes/group
    # Q8_0 group size = 32, 34 bytes/group
    specs = [
        # (name, dtype, shape, location, role, group_size, layer_idx, payload_bytes)
        (
            "model.layers.0.linear_attn.in_proj.weight",
            DTYPE_Q3_DP4A,
            [hidden, hidden],
            LOC_VRAM,
            ROLE_BODY,
            128,
            0,
            (hidden * hidden // 128) * 50,
        ),
        (
            "model.layers.0.linear_attn.A_log",
            DTYPE_FP32,
            [4],
            LOC_VRAM,
            ROLE_SSM,
            0,
            0,
            4 * 4,
        ),
        (
            "model.layers.0.input_layernorm.weight",
            DTYPE_FP16,
            [hidden],
            LOC_VRAM,
            ROLE_NORM,
            0,
            0,
            hidden * 2,
        ),
        (
            "model.layers.1.self_attn.q_proj.weight",
            DTYPE_Q3_DP4A,
            [hidden, hidden],
            LOC_VRAM,
            ROLE_BODY,
            128,
            1,
            (hidden * hidden // 128) * 50,
        ),
        (
            "model.layers.1.input_layernorm.weight",
            DTYPE_FP16,
            [hidden],
            LOC_VRAM,
            ROLE_NORM,
            0,
            1,
            hidden * 2,
        ),
        (
            "model.norm.weight",
            DTYPE_FP16,
            [hidden],
            LOC_VRAM,
            ROLE_NORM,
            0,
            -1,
            hidden * 2,
        ),
        (
            "lm_head.weight",
            DTYPE_Q3_DP4A,
            [vocab, hidden],
            LOC_VRAM,
            ROLE_LM_HEAD,
            128,
            -1,
            (vocab * hidden // 128) * 50,
        ),
        (
            "model.embed_tokens.weight",
            DTYPE_Q8_0,
            [vocab, hidden],
            LOC_HOST,
            ROLE_EMBED,
            32,
            -1,
            (vocab * hidden // 32) * 34,
        ),
    ]

    metadata = {
        "architecture": "qwen3_5_toy",
        "num_layers": num_layers,
        "hidden_size": hidden,
        "vocab_size": vocab,
        "max_context": 512,
        "toy_model": True,
    }
    meta_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")

    # Build string table
    str_buf = bytearray()
    name_spans = []
    for s in specs:
        nb = s[0].encode("utf-8")
        name_spans.append((len(str_buf), len(nb)))
        str_buf.extend(nb)
        str_buf.append(0)
    str_bytes = bytes(str_buf)

    tensor_count = len(specs)
    metadata_offset = MGTM_HEADER_SIZE
    metadata_size = len(meta_bytes)
    tensor_dir_offset = align_up(metadata_offset + metadata_size)
    tensor_dir_size = tensor_count * MGTM_TENSOR_DESC_SIZE
    string_table_offset = align_up(tensor_dir_offset + tensor_dir_size)
    string_table_size = len(str_bytes)

    vram_data_offset = align_up(string_table_offset + string_table_size)
    vram_cur = vram_data_offset
    vram_payloads = []
    host_payloads = []

    # First pass: allocate VRAM offsets
    descs_meta = []
    for idx, (name, dtype, shape, loc, role, gs, layer_idx, nbytes) in enumerate(specs):
        data = det_bytes(name, nbytes)
        padded = align_up(nbytes)
        tsha = hashlib.sha256(data).digest()
        if loc == LOC_VRAM:
            off = vram_cur
            vram_cur += padded
            vram_payloads.append((off, data, padded))
            descs_meta.append((idx, name_spans[idx], dtype, shape, loc, role, gs, layer_idx, off, nbytes, padded, tsha))
        else:
            descs_meta.append((idx, name_spans[idx], dtype, shape, loc, role, gs, layer_idx, 0, nbytes, padded, tsha))
            host_payloads.append((idx, data, padded))

    vram_data_size = vram_cur - vram_data_offset
    host_data_offset = align_up(vram_data_offset + vram_data_size)
    host_cur = host_data_offset
    host_chunks = []
    host_off_map = {}
    for idx, data, padded in host_payloads:
        host_off_map[idx] = host_cur
        host_chunks.append((host_cur, data, padded))
        host_cur += padded
    host_data_size = host_cur - host_data_offset
    file_size = host_cur

    # Pack 128-byte MgtmTensorDesc records
    dir_buf = bytearray()
    for (idx, (noff, nlen), dtype, shape, loc, role, gs, layer_idx, off, nbytes, padded, tsha) in descs_meta:
        if loc == LOC_HOST:
            off = host_off_map[idx]
        sh4 = [0, 0, 0, 0]
        for i, d in enumerate(shape[:4]):
            sh4[i] = d
        rec = struct.pack(
            "<IIHBBHHIi4QQQQ32s16s",
            noff,
            nlen,
            dtype,
            len(shape),
            loc,
            role,
            gs,
            TFLAG_ROW_MAJOR | TFLAG_HAS_SHA256,
            layer_idx,
            sh4[0],
            sh4[1],
            sh4[2],
            sh4[3],
            off,
            nbytes,
            padded,
            tsha,
            b"\x00" * 16,
        )
        assert len(rec) == MGTM_TENSOR_DESC_SIZE
        dir_buf.extend(rec)
    dir_bytes = bytes(dir_buf)

    # Build header prefix [0..112]
    flags = FLAG_HAS_HOST_EMBED | FLAG_HAS_TENSOR_SHA256
    hdr_prefix = struct.pack(
        "<8sIIII11Q",
        MGTM_MAGIC,
        MGTM_FORMAT_VERSION,
        MGTM_HEADER_SIZE,
        flags,
        tensor_count,
        file_size,
        metadata_offset,
        metadata_size,
        tensor_dir_offset,
        tensor_dir_size,
        string_table_offset,
        string_table_size,
        vram_data_offset,
        vram_data_size,
        host_data_offset,
        host_data_size,
    )
    assert len(hdr_prefix) == 112

    h_meta = hashlib.sha256()
    h_meta.update(hdr_prefix)
    h_meta.update(meta_bytes)
    h_meta.update(dir_bytes)
    h_meta.update(str_bytes)
    header_meta_sha256 = h_meta.digest()

    # Assemble full file image in memory (tiny: ~60 KiB)
    img = bytearray(file_size)
    img[0:112] = hdr_prefix
    img[112:144] = header_meta_sha256
    # [144:176] = file_sha256 (zeroed while hashing)
    # [176:256] = reserved zeros
    img[metadata_offset : metadata_offset + metadata_size] = meta_bytes
    img[tensor_dir_offset : tensor_dir_offset + tensor_dir_size] = dir_bytes
    img[string_table_offset : string_table_offset + string_table_size] = str_bytes
    for off, data, _padded in vram_payloads:
        img[off : off + len(data)] = data
    for off, data, _padded in host_chunks:
        img[off : off + len(data)] = data

    # Compute whole-file SHA-256 with [144:176] zeroed
    file_sha256 = hashlib.sha256(img).digest()
    img[144:176] = file_sha256

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(img)
    return {
        "path": str(out),
        "file_size": file_size,
        "tensor_count": tensor_count,
        "vram_bytes": vram_data_size,
        "host_bytes": host_data_size,
        "file_sha256": file_sha256.hex(),
    }


def main() -> int:
    out_path = sys.argv[1] if len(sys.argv) > 1 else "build/toy_model.mgtm"
    info = make_toy_mgtm(out_path)
    print(
        f"[TOY-MGTM] wrote {info['path']} ({info['file_size']} bytes, "
        f"{info['tensor_count']} tensors, vram={info['vram_bytes']}B, host={info['host_bytes']}B, "
        f"sha256={info['file_sha256'][:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
