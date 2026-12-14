#!/usr/bin/env python3
"""Shared safetensors I/O, config parsing, tensor classification, GPU packing,
and streaming SHA-256 helpers for Magatama `.mgtm` v1 converters.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import numpy as np

from mgtm_format import (
    HEADER_STRUCT,
    MGTM_FORMAT_VERSION,
    MGTM_HEADER_SIZE,
    MGTM_MAGIC,
    MgtmDtype,
    MgtmHeaderFlags,
    MgtmLocation,
    MgtmTensorRole,
)

LAYER_RE = re.compile(r"\.layers\.(\d+)\.")
FILE_SHA256_OFFSET = 144  # 8+4*4+8*11+32 = 144..176 inside 256-byte MgtmHeader


def read_st_header(path: Path) -> Tuple[dict, int]:
    """Read a safetensors JSON header and return `(header_dict, data_base_offset)`."""
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return hdr, 8 + hlen


def raw_to_f32_np(raw: bytes, st_dtype: str, shape: Tuple[int, ...]) -> np.ndarray:
    """Decode raw safetensors bytes (`BF16`, `F16`, or `F32`) into a float32 ndarray."""
    if st_dtype == "BF16":
        u32 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape)
    if st_dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if st_dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape)
    raise ValueError(f"Unsupported safetensors dtype: {st_dtype}")


def load_tensor_f32(model_dir: Path, entry: dict) -> np.ndarray:
    """Load a single safetensors entry as float32 using `raw_to_f32_np`."""
    with open(model_dir / entry["shard"], "rb") as f:
        f.seek(entry["src_off"])
        raw = f.read(entry["src_len"])
    return raw_to_f32_np(raw, entry["st_dtype"], entry["shape"])


def parse_model_config(model_dir: Path) -> dict:
    """Parse HuggingFace `config.json` (flat or nested `text_config`) into model metadata."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = raw_cfg.get("text_config", raw_cfg)

    if "num_hidden_layers" not in tc:
        raise KeyError(f"config.json in {model_dir} is missing num_hidden_layers")
    num_layers = int(tc["num_hidden_layers"])
    hidden_size = int(tc.get("hidden_size", 4096))
    intermediate_size = int(tc.get("intermediate_size", 12288))
    max_ctx = int(tc.get("max_position_embeddings", 262144))
    model_name = (
        raw_cfg.get("_name_or_path")
        or raw_cfg.get("model_name")
        or model_dir.name
    )

    layer_types = tc.get("layer_types")
    full_attn_layers: Set[int] = set()
    if isinstance(layer_types, list) and len(layer_types) == num_layers:
        for i, lt in enumerate(layer_types):
            if "full" in str(lt).lower() or str(lt).lower() == "attention":
                full_attn_layers.add(i)
    else:
        interval = int(tc.get("full_attention_interval", 4))
        if interval > 0:
            full_attn_layers = {i for i in range(num_layers) if (i + 1) % interval == 0}

    eos_ids = []
    def _add_eos(val):
        if isinstance(val, int) and val >= 0 and val not in eos_ids:
            eos_ids.append(val)
        elif isinstance(val, list):
            for x in val:
                if isinstance(x, int) and x >= 0 and x not in eos_ids:
                    eos_ids.append(x)

    _add_eos(tc.get("eos_token_id"))
    _add_eos(raw_cfg.get("eos_token_id"))
    gen_cfg_path = model_dir / "generation_config.json"
    if gen_cfg_path.exists():
        try:
            gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
            _add_eos(gen_cfg.get("eos_token_id"))
        except Exception:
            pass

    tie_word_embeddings = bool(
        tc.get("tie_word_embeddings", raw_cfg.get("tie_word_embeddings", False))
    )

    return {
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "tie_word_embeddings": tie_word_embeddings,
        "max_ctx_supported": max_ctx,
        "full_attention_layers": full_attn_layers,
        "model_name": str(model_name),
        "eos_token_ids": eos_ids,
        "raw_config": raw_cfg,
    }


def classify_tensor_profile(
    name: str,
    shape: Tuple[int, ...],
    profile: str,
) -> Optional[Tuple[MgtmDtype, MgtmLocation, MgtmTensorRole, int]]:
    """Unified tensor classifier across `q3`, `q4h`, `q3-rco`, `q4m-rco`, `qep-q2m`, `qep-q2`, and `qep-q2-all` profiles."""
    if name.startswith("model.visual.") or ".visual." in name or name.startswith("mtp."):
        return None
    m = LAYER_RE.search(name)
    layer_idx = int(m.group(1)) if m else -1
    if name == "model.language_model.embed_tokens.weight" or name.endswith("embed_tokens.weight"):
        return (MgtmDtype.Q8_0, MgtmLocation.HOST_PINNED, MgtmTensorRole.EMBED_TOKENS, -1)
    if name == "lm_head.weight":
        if profile == "q4h":
            lm_dt = MgtmDtype.Q4_DP4A
        elif profile == "qep-q2-all":
            lm_dt = MgtmDtype.Q2_DP4A
        else:
            lm_dt = MgtmDtype.Q3_DP4A
        return (lm_dt, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.LM_HEAD, -1)
    if len(shape) == 2 and shape[0] >= 1024 and (shape[1] % 128 == 0):
        if profile == "q4h" and (".self_attn." in name or ".linear_attn." in name):
            return (MgtmDtype.Q4_DP4A, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.BODY, layer_idx)
        if profile == "q4m-rco" and ".self_attn." in name:
            return (MgtmDtype.Q4_DP4A, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.BODY, layer_idx)
        if profile in ("qep-q2", "qep-q2-all"):
            return (MgtmDtype.Q2_DP4A, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.BODY, layer_idx)
        if profile == "qep-q2m" and (2 <= layer_idx <= 29) and ".mlp." in name:
            return (MgtmDtype.Q2_DP4A, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.BODY, layer_idx)
        return (MgtmDtype.Q3_DP4A, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.BODY, layer_idx)
    if name.endswith(("A_log", "dt_bias", "linear_attn.norm.weight")):
        return (MgtmDtype.FP32, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.SSM_PARAM, layer_idx)
    return (MgtmDtype.FP16, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.NORM_OR_BIAS, layer_idx)


def compute_file_sha256_streaming(file_obj, file_size: Optional[int] = None) -> bytes:
    """Compute Stage 3 `.mgtm` file SHA-256 with bytes [144:176] zeroed, streaming 4 MiB chunks."""
    file_obj.seek(0)
    hdr = bytearray(file_obj.read(MGTM_HEADER_SIZE))
    if len(hdr) != MGTM_HEADER_SIZE:
        raise ValueError(f"Short .mgtm header: {len(hdr)} bytes")
    hdr[FILE_SHA256_OFFSET : FILE_SHA256_OFFSET + 32] = b"\x00" * 32
    h = hashlib.sha256()
    h.update(hdr)
    remaining = (file_size - MGTM_HEADER_SIZE) if file_size is not None else None
    while True:
        to_read = 4 * 1024 * 1024 if remaining is None else min(4 * 1024 * 1024, remaining)
        if to_read <= 0:
            break
        buf = file_obj.read(to_read)
        if not buf:
            break
        h.update(buf)
        if remaining is not None:
            remaining -= len(buf)
    return h.digest()


def format_header_flags(flags: int) -> str:
    """Format `MgtmHeaderFlags` bitmask as a human-readable list."""
    names = [f.name for f in MgtmHeaderFlags if flags & int(f)]
    return "|".join(names) if names else "NONE"


def pack_q8_0_gpu(fin, data_off: int, st_dtype: str, shape: Tuple[int, ...], device) -> bytes:
    """Row-chunked GPU/CPU Q8_0 packer reading directly from a safetensors file handle."""
    import torch

    rows, cols = shape
    elem_b = 2 if st_dtype in ("BF16", "F16") else 4
    chunk = 16384
    q_parts, sc_parts = [], []
    fin.seek(data_off)
    with torch.no_grad():
        for r0 in range(0, rows, chunk):
            rc = min(chunk, rows - r0)
            raw = fin.read(rc * cols * elem_b)
            arr = raw_to_f32_np(raw, st_dtype, (rc, cols))
            g = torch.from_numpy(arr).to(device=device, dtype=torch.float32).reshape(-1, 32)
            amax = g.abs().amax(dim=1, keepdim=True)
            s_f16 = torch.where(amax > 0, amax / 127.0, torch.zeros_like(amax)).to(torch.float16).reshape(-1)
            s_eff = s_f16.to(torch.float32)[:, None]
            q = torch.where(
                s_eff > 0,
                torch.clamp(torch.round(g / torch.clamp(s_eff, min=1e-12)), -127, 127),
                torch.zeros_like(g),
            ).to(torch.int8)
            q_parts.append(q.cpu().numpy())
            sc_parts.append(s_f16.cpu().numpy())
    return np.concatenate(q_parts).tobytes() + np.concatenate(sc_parts).tobytes()


def pack_q3_dp4a_gpu(fin, data_off: int, st_dtype: str, shape: Tuple[int, ...], device) -> bytes:
    """Row-chunked GPU/CPU Q3_DP4A packer reading directly from a safetensors file handle."""
    import torch

    rows, cols = shape
    elem_b = 2 if st_dtype in ("BF16", "F16") else 4
    chunk = 16384
    ql_parts, qh_parts, sc_parts = [], [], []
    fin.seek(data_off)
    with torch.no_grad():
        for r0 in range(0, rows, chunk):
            rc = min(chunk, rows - r0)
            raw = fin.read(rc * cols * elem_b)
            arr = raw_to_f32_np(raw, st_dtype, (rc, cols))
            g = torch.from_numpy(arr).to(device=device, dtype=torch.float32).reshape(-1, 128)
            amax = g.abs().amax(dim=1, keepdim=True)
            s = torch.clamp(amax / 7.0, min=1e-8)
            for _ in range(3):
                u = torch.clamp(torch.round((g / s + 7.0) * 0.5), 0.0, 7.0)
                c = 2.0 * u - 7.0
                denom = (c * c).sum(dim=1, keepdim=True)
                numer = (g * c).sum(dim=1, keepdim=True)
                s = torch.where(denom > 1e-12, torch.clamp(numer / denom, min=1e-8), s)
            scales_f16 = s.to(torch.float16).reshape(-1)
            scales_eff = scales_f16.to(torch.float32)[:, None]
            q = torch.clamp(torch.round((g / torch.clamp(scales_eff, min=1e-12) + 7.0) * 0.5), 0.0, 7.0).to(torch.int32)
            q16 = q.reshape(-1, 4, 4)
            ql_bytes = (
                (q16[:, 0, :] & 0x3)
                | ((q16[:, 1, :] & 0x3) << 2)
                | ((q16[:, 2, :] & 0x3) << 4)
                | ((q16[:, 3, :] & 0x3) << 6)
            ).to(torch.uint8)
            hi_shifts = torch.arange(16, device=device, dtype=torch.int32)
            qh = (((q16 >> 2) & 0x1).reshape(-1, 16) << hi_shifts).sum(dim=1, dtype=torch.int32)
            ql_parts.append(ql_bytes.contiguous().cpu().numpy())
            qh_parts.append(qh.to(torch.int16).cpu().numpy().view(np.uint16))
            sc_parts.append(scales_f16.cpu().numpy())
    return np.concatenate(ql_parts, axis=0).tobytes() + np.concatenate(qh_parts).tobytes() + np.concatenate(sc_parts).tobytes()


def pack_q4_dp4a_gpu(fin, data_off: int, st_dtype: str, shape: Tuple[int, ...], device) -> bytes:
    """Row-chunked GPU/CPU Q4_DP4A packer reading directly from a safetensors file handle."""
    import torch

    rows, cols = shape
    elem_b = 2 if st_dtype in ("BF16", "F16") else 4
    chunk = 16384
    w_parts, sc_parts = [], []
    fin.seek(data_off)
    with torch.no_grad():
        for r0 in range(0, rows, chunk):
            rc = min(chunk, rows - r0)
            raw = fin.read(rc * cols * elem_b)
            arr = raw_to_f32_np(raw, st_dtype, (rc, cols))
            g = torch.from_numpy(arr).to(device=device, dtype=torch.float32).reshape(-1, 128)
            amax = g.abs().amax(dim=1, keepdim=True)
            s = torch.clamp(amax / 15.0, min=1e-8)
            for _ in range(3):
                u = torch.clamp(torch.round((g / s + 15.0) * 0.5), 0.0, 15.0)
                c = 2.0 * u - 15.0
                denom = (c * c).sum(dim=1, keepdim=True)
                numer = (g * c).sum(dim=1, keepdim=True)
                s = torch.where(denom > 1e-12, torch.clamp(numer / denom, min=1e-8), s)
            scales_f16 = s.to(torch.float16).reshape(-1)
            scales_eff = scales_f16.to(torch.float32)[:, None]
            q = torch.clamp(torch.round((g / torch.clamp(scales_eff, min=1e-12) + 15.0) * 0.5), 0.0, 15.0).to(torch.int32)
            q16 = q.reshape(-1, 4, 4)
            b0 = ((q16[:, 0, :] & 0xF) | ((q16[:, 1, :] & 0xF) << 4)).to(torch.uint8)
            b1 = ((q16[:, 2, :] & 0xF) | ((q16[:, 3, :] & 0xF) << 4)).to(torch.uint8)
            packed = torch.cat([b0, b1], dim=1).contiguous().cpu().numpy()
            w_parts.append(packed)
            sc_parts.append(scales_f16.cpu().numpy())
    return np.concatenate(w_parts, axis=0).tobytes() + np.concatenate(sc_parts).tobytes()
