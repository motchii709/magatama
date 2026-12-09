#!/usr/bin/env python3
"""Magatama `.mgtm` (v1) Binary Format Reader, Writer & Verifier (sm_61+ __dp4a)."""

from __future__ import annotations

import enum
import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

MGTM_MAGIC = b"MGTM\x00\x00\x00\x00"
MGTM_FORMAT_VERSION = 1
MGTM_HEADER_SIZE = 256
MGTM_TENSOR_DESC_SIZE = 128
MGTM_ALIGN_BYTES = 128

HEADER_STRUCT = struct.Struct("<8sIIIIQQQQQQQQQQQ32s32s80s")
TENSOR_DESC_STRUCT = struct.Struct("<IIHBBHHIi4Q3Q32s16s")

assert HEADER_STRUCT.size == MGTM_HEADER_SIZE
assert TENSOR_DESC_STRUCT.size == MGTM_TENSOR_DESC_SIZE


class MgtmDtype(enum.IntEnum):
    FP32 = 0
    FP16 = 1
    BF16 = 2
    Q8_0 = 3
    Q2_DP4A = 10
    Q3_DP4A = 11
    Q4_DP4A = 12
    Q2_SM75 = 10
    Q3_SM75 = 11
    Q4_SM75 = 12


class MgtmLocation(enum.IntEnum):
    DEVICE_VRAM = 0
    HOST_PINNED = 1


class MgtmTensorRole(enum.IntEnum):
    BODY = 0
    EMBED_TOKENS = 1
    LM_HEAD = 2
    MTP_HEAD = 3
    NORM_OR_BIAS = 4
    SSM_PARAM = 5


class MgtmHeaderFlags(enum.IntFlag):
    NONE = 0
    HAS_MTP = 1 << 0
    HAS_HOST_EMBED = 1 << 1
    VISION_EXCLUDED = 1 << 2
    HAS_TENSOR_SHA256 = 1 << 3
    GSQ_RCO_CALIBRATED = 1 << 4


class MgtmTensorFlags(enum.IntFlag):
    NONE = 0
    ROW_MAJOR = 1 << 0
    HAS_SHA256 = 1 << 1
    GSQ_RCO_APPLIED = 1 << 2


def align_up(value: int, alignment: int = MGTM_ALIGN_BYTES) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def dtype_group_size(dtype: MgtmDtype) -> int:
    return {
        MgtmDtype.Q8_0: 32,
        MgtmDtype.Q2_DP4A: 64,
        MgtmDtype.Q3_DP4A: 128,
        MgtmDtype.Q4_DP4A: 128,
    }.get(dtype, 0)


def dtype_bytes_per_group(dtype: MgtmDtype) -> int:
    return {
        MgtmDtype.Q8_0: 34,
        MgtmDtype.Q2_DP4A: 18,
        MgtmDtype.Q3_DP4A: 50,
        MgtmDtype.Q4_DP4A: 66,
    }.get(dtype, 0)


def calc_tensor_bytes(dtype: MgtmDtype, shape: Sequence[int]) -> int:
    if not (1 <= len(shape) <= 4) or any(d <= 0 for d in shape):
        raise ValueError(f"Invalid shape: {shape}")
    numel = 1
    for d in shape:
        numel *= d
    if dtype == MgtmDtype.FP32:
        return numel * 4
    if dtype in (MgtmDtype.FP16, MgtmDtype.BF16):
        return numel * 2
    g = dtype_group_size(dtype)
    if g == 0 or (shape[-1] % g) != 0:
        raise ValueError(f"Innermost dim {shape[-1]} not divisible by G={g} for {dtype.name}")
    return (numel // g) * dtype_bytes_per_group(dtype)


def _quantize_odd_grid(w_fp32: np.ndarray, bits: int, group_size: int) -> Tuple[np.ndarray, np.ndarray]:
    w = np.ascontiguousarray(w_fp32, dtype=np.float32)
    assert w.shape[-1] % group_size == 0
    Z = (1 << bits) - 1
    g = w.reshape(-1, group_size)
    amax = np.max(np.abs(g), axis=1, keepdims=True)
    s = np.maximum(amax / float(Z), 1e-8)
    for _ in range(3):
        u = np.clip(np.round((g / s + float(Z)) * 0.5), 0.0, float(Z))
        c = 2.0 * u - float(Z)
        denom = np.sum(c * c, axis=1, keepdims=True)
        numer = np.sum(g * c, axis=1, keepdims=True)
        s = np.where(denom > 1e-12, np.maximum(numer / denom, 1e-8), s)
    scales_f16 = s.astype(np.float16).reshape(-1)
    scales_eff = scales_f16.astype(np.float32)[:, None]
    q = np.clip(np.round((g / np.maximum(scales_eff, 1e-12) + float(Z)) * 0.5), 0.0, float(Z)).astype(np.uint8)
    return q.reshape(w.shape), scales_f16


def pack_q2_dp4a(weights_fp32: np.ndarray) -> bytes:
    q, scales_f16 = _quantize_odd_grid(weights_fp32, bits=2, group_size=64)
    q16 = q.reshape(-1, 4, 4).astype(np.uint32)
    words = np.zeros(q16.shape[0], dtype=np.uint32)
    for sub in range(4):
        for lane in range(4):
            words |= (q16[:, sub, lane] & 0x3) << (lane * 8 + sub * 2)
    return words.tobytes() + scales_f16.tobytes()


def pack_q3_dp4a(weights_fp32: np.ndarray) -> bytes:
    q, scales_f16 = _quantize_odd_grid(weights_fp32, bits=3, group_size=128)
    q16 = q.reshape(-1, 4, 4).astype(np.uint32)
    ql = np.zeros(q16.shape[0], dtype=np.uint32)
    qh = np.zeros(q16.shape[0], dtype=np.uint16)
    for sub in range(4):
        for lane in range(4):
            v = q16[:, sub, lane]
            ql |= (v & 0x3) << (lane * 8 + sub * 2)
            qh |= (((v >> 2) & 0x1) << (sub * 4 + lane)).astype(np.uint16)
    return ql.tobytes() + qh.tobytes() + scales_f16.tobytes()


def pack_q4_dp4a(weights_fp32: np.ndarray) -> bytes:
    q, scales_f16 = _quantize_odd_grid(weights_fp32, bits=4, group_size=128)
    q8 = q.reshape(-1, 2, 4).astype(np.uint32)
    words = np.zeros(q8.shape[0], dtype=np.uint32)
    for sub in range(2):
        for lane in range(4):
            words |= (q8[:, sub, lane] & 0xF) << (lane * 8 + sub * 4)
    return words.tobytes() + scales_f16.tobytes()


def pack_q8_0(weights_fp32: np.ndarray) -> bytes:
    w = np.ascontiguousarray(weights_fp32, dtype=np.float32)
    assert w.shape[-1] % 32 == 0
    g = w.reshape(-1, 32)
    amax = np.max(np.abs(g), axis=1, keepdims=True)
    scales_f16 = np.where(amax > 0, amax / 127.0, 0.0).astype(np.float16).reshape(-1)
    scales_eff = scales_f16.astype(np.float32)[:, None]
    q = np.where(scales_eff > 0, np.clip(np.round(g / np.maximum(scales_eff, 1e-12)), -127, 127), 0).astype(np.int8)
    return q.tobytes() + scales_f16.tobytes()


@dataclass
class _StagedTensor:
    name: str
    dtype: MgtmDtype
    shape: Tuple[int, ...]
    location: MgtmLocation
    role: MgtmTensorRole
    layer_index: int
    tensor_flags: MgtmTensorFlags
    payload: bytes
    sha256: bytes


class MgtmWriter:
    def __init__(self, metadata: dict, flags: MgtmHeaderFlags = MgtmHeaderFlags.NONE):
        self.metadata = dict(metadata)
        self.flags = flags | MgtmHeaderFlags.HAS_TENSOR_SHA256 | MgtmHeaderFlags.VISION_EXCLUDED
        self._tensors: List[_StagedTensor] = []

    def add_tensor(
        self,
        name: str,
        dtype: MgtmDtype,
        shape: Sequence[int],
        payload: bytes,
        location: MgtmLocation = MgtmLocation.DEVICE_VRAM,
        role: MgtmTensorRole = MgtmTensorRole.BODY,
        layer_index: int = -1,
        tensor_flags: MgtmTensorFlags = MgtmTensorFlags.ROW_MAJOR,
    ) -> None:
        if name.startswith("model.visual."):
            raise ValueError(f"Vision tensor forbidden in .mgtm v1: {name}")
        expected = calc_tensor_bytes(dtype, shape)
        if len(payload) != expected:
            raise ValueError(f"Payload size mismatch for {name}: got {len(payload)}, expected {expected}")
        if role == MgtmTensorRole.MTP_HEAD:
            self.flags |= MgtmHeaderFlags.HAS_MTP
        if location == MgtmLocation.HOST_PINNED and role == MgtmTensorRole.EMBED_TOKENS:
            self.flags |= MgtmHeaderFlags.HAS_HOST_EMBED
        digest = hashlib.sha256(payload).digest()
        self._tensors.append(_StagedTensor(
            name=name,
            dtype=dtype,
            shape=tuple(int(d) for d in shape),
            location=location,
            role=role,
            layer_index=int(layer_index),
            tensor_flags=tensor_flags | MgtmTensorFlags.HAS_SHA256,
            payload=payload,
            sha256=digest,
        ))

    def save(self, path: str | Path) -> Dict[str, int]:
        out_path = Path(path)
        vram_tensors = [t for t in self._tensors if t.location == MgtmLocation.DEVICE_VRAM]
        host_tensors = [t for t in self._tensors if t.location == MgtmLocation.HOST_PINNED]
        ordered = vram_tensors + host_tensors

        meta_bytes = json.dumps(self.metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
        strtab = bytearray()
        name_spans: List[Tuple[int, int]] = []
        for t in ordered:
            nb = t.name.encode("utf-8")
            name_spans.append((len(strtab), len(nb)))
            strtab.extend(nb)
            strtab.append(0)

        meta_offset = MGTM_HEADER_SIZE
        tensor_dir_offset = align_up(meta_offset + len(meta_bytes))
        tensor_dir_size = len(ordered) * MGTM_TENSOR_DESC_SIZE
        strtab_offset = align_up(tensor_dir_offset + tensor_dir_size)
        vram_data_offset = align_up(strtab_offset + len(strtab))

        cursor = vram_data_offset
        offsets: List[int] = []
        for t in vram_tensors:
            offsets.append(cursor)
            cursor += align_up(len(t.payload))
        vram_data_size = cursor - vram_data_offset

        host_data_offset = cursor
        for t in host_tensors:
            offsets.append(cursor)
            cursor += align_up(len(t.payload))
        host_data_size = cursor - host_data_offset
        file_size = cursor

        dir_bytes = bytearray()
        for t, (noff, nlen), doff in zip(ordered, name_spans, offsets):
            shape4 = list(t.shape) + [0] * (4 - len(t.shape))
            padded = align_up(len(t.payload))
            dir_bytes.extend(TENSOR_DESC_STRUCT.pack(
                noff, nlen, int(t.dtype), len(t.shape), int(t.location),
                int(t.role), dtype_group_size(t.dtype), int(t.tensor_flags),
                t.layer_index,
                shape4[0], shape4[1], shape4[2], shape4[3],
                doff, len(t.payload), padded,
                t.sha256, b"\x00" * 16,
            ))

        hdr_prefix = struct.pack(
            "<8sIIIIQQQQQQQQQQQ",
            MGTM_MAGIC, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, int(self.flags),
            len(ordered), file_size,
            meta_offset, len(meta_bytes),
            tensor_dir_offset, tensor_dir_size,
            strtab_offset, len(strtab),
            vram_data_offset, vram_data_size,
            host_data_offset, host_data_size,
        )
        h_meta = hashlib.sha256()
        h_meta.update(hdr_prefix)
        h_meta.update(meta_bytes)
        h_meta.update(dir_bytes)
        h_meta.update(strtab)
        header_meta_sha256 = h_meta.digest()

        h_file = hashlib.sha256()
        hdr_zero_fsha = HEADER_STRUCT.pack(
            MGTM_MAGIC, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, int(self.flags),
            len(ordered), file_size,
            meta_offset, len(meta_bytes),
            tensor_dir_offset, tensor_dir_size,
            strtab_offset, len(strtab),
            vram_data_offset, vram_data_size,
            host_data_offset, host_data_size,
            header_meta_sha256, b"\x00" * 32, b"\x00" * 80,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            def _write(chunk: bytes) -> None:
                f.write(chunk)
                h_file.update(chunk)

            _write(hdr_zero_fsha)
            _write(meta_bytes)
            _write(b"\x00" * (tensor_dir_offset - (meta_offset + len(meta_bytes))))
            _write(bytes(dir_bytes))
            _write(b"\x00" * (strtab_offset - (tensor_dir_offset + tensor_dir_size)))
            _write(bytes(strtab))
            _write(b"\x00" * (vram_data_offset - (strtab_offset + len(strtab))))
            for t in ordered:
                _write(t.payload)
                pad = align_up(len(t.payload)) - len(t.payload)
                if pad:
                    _write(b"\x00" * pad)

            f.seek(144)
            f.write(h_file.digest())

        return {
            "file_size": file_size,
            "tensor_count": len(ordered),
            "vram_data_size": vram_data_size,
            "host_data_size": host_data_size,
        }
