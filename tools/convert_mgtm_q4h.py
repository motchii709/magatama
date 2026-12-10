#!/usr/bin/env python3
"""Crash-Free Pure-IO + GPU-Accelerated Qwen3.5-9B -> .mgtm v1 (Q4-Attn/LMHead + Q3-MLP Hybrid, ~3.13 GiB VRAM)."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from mgtm_format import (
    HEADER_STRUCT,
    MGTM_FORMAT_VERSION,
    MGTM_HEADER_SIZE,
    MGTM_MAGIC,
    MGTM_TENSOR_DESC_SIZE,
    TENSOR_DESC_STRUCT,
    MgtmDtype,
    MgtmHeaderFlags,
    MgtmLocation,
    MgtmTensorFlags,
    MgtmTensorRole,
    align_up,
    calc_tensor_bytes,
    dtype_group_size,
)


def read_st_header(path: Path) -> Tuple[dict, int]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return hdr, 8 + hlen


def raw_to_f32_np(raw: bytes, st_dtype: str, shape: Tuple[int, ...]) -> np.ndarray:
    if st_dtype == "BF16":
        u32 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape)
    if st_dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if st_dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    raise ValueError(f"Unsupported safetensors dtype: {st_dtype}")


@torch.no_grad()
def pack_q4_dp4a_gpu(fin, data_off: int, st_dtype: str, shape: Tuple[int, ...], device: torch.device) -> bytes:
    rows, cols = shape
    elem_b = 2 if st_dtype in ("BF16", "F16") else 4
    chunk = 16384
    w_parts, sc_parts = [], []
    fin.seek(data_off)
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
        q16 = q.reshape(-1, 4, 4)  # [nw, sub=4, lane=4]
        px = torch.zeros(q16.shape[0], dtype=torch.int32, device=device)
        py = torch.zeros(q16.shape[0], dtype=torch.int32, device=device)
        for lane in range(4):
            px |= (q16[:, 0, lane] & 0xF) << (lane * 8)
            px |= (q16[:, 1, lane] & 0xF) << (lane * 8 + 4)
            py |= (q16[:, 2, lane] & 0xF) << (lane * 8)
            py |= (q16[:, 3, lane] & 0xF) << (lane * 8 + 4)
        packed = torch.stack([px, py], dim=1).cpu().numpy().view(np.uint32)
        w_parts.append(packed)
        sc_parts.append(scales_f16.cpu().numpy())
    return np.concatenate(w_parts, axis=0).tobytes() + np.concatenate(sc_parts).tobytes()


@torch.no_grad()
def pack_q3_dp4a_gpu(fin, data_off: int, st_dtype: str, shape: Tuple[int, ...], device: torch.device) -> bytes:
    rows, cols = shape
    elem_b = 2 if st_dtype in ("BF16", "F16") else 4
    chunk = 16384
    ql_parts, qh_parts, sc_parts = [], [], []
    fin.seek(data_off)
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
        ql = torch.zeros(q16.shape[0], dtype=torch.int32, device=device)
        qh = torch.zeros(q16.shape[0], dtype=torch.int32, device=device)
        for sub in range(4):
            for lane in range(4):
                v = q16[:, sub, lane]
                ql |= (v & 0x3) << (lane * 8 + sub * 2)
                qh |= ((v >> 2) & 0x1) << (sub * 4 + lane)
        ql_parts.append(ql.cpu().numpy().view(np.uint32))
        qh_parts.append(qh.to(torch.int16).cpu().numpy().view(np.uint16))
        sc_parts.append(scales_f16.cpu().numpy())
    return np.concatenate(ql_parts).tobytes() + np.concatenate(qh_parts).tobytes() + np.concatenate(sc_parts).tobytes()


@torch.no_grad()
def pack_q2_dp4a_gpu(fin, data_off: int, st_dtype: str, shape: Tuple[int, ...], device: torch.device) -> bytes:
    rows, cols = shape
    elem_b = 2 if st_dtype in ("BF16", "F16") else 4
    chunk = 16384
    ql_parts, sc_parts = [], []
    fin.seek(data_off)
    for r0 in range(0, rows, chunk):
        rc = min(chunk, rows - r0)
        raw = fin.read(rc * cols * elem_b)
        arr = raw_to_f32_np(raw, st_dtype, (rc, cols))
        g = torch.from_numpy(arr).to(device=device, dtype=torch.float32).reshape(-1, 64)
        amax = g.abs().amax(dim=1, keepdim=True)
        s = torch.clamp(amax / 3.0, min=1e-8)
        for _ in range(3):
            u = torch.clamp(torch.round((g / s + 3.0) * 0.5), 0.0, 3.0)
            c = 2.0 * u - 3.0
            denom = (c * c).sum(dim=1, keepdim=True)
            numer = (g * c).sum(dim=1, keepdim=True)
            s = torch.where(denom > 1e-12, torch.clamp(numer / denom, min=1e-8), s)
        scales_f16 = s.to(torch.float16).reshape(-1)
        scales_eff = scales_f16.to(torch.float32)[:, None]
        q = torch.clamp(torch.round((g / torch.clamp(scales_eff, min=1e-12) + 3.0) * 0.5), 0.0, 3.0).to(torch.int32)
        q16 = q.reshape(-1, 4, 4)
        ql = torch.zeros(q16.shape[0], dtype=torch.int32, device=device)
        for sub in range(4):
            for lane in range(4):
                v = q16[:, sub, lane]
                ql |= (v & 0x3) << (lane * 8 + sub * 2)
        ql_parts.append(ql.cpu().numpy().view(np.uint32))
        sc_parts.append(scales_f16.cpu().numpy())
    return np.concatenate(ql_parts).tobytes() + np.concatenate(sc_parts).tobytes()


@torch.no_grad()
def pack_q8_0_gpu(fin, data_off: int, st_dtype: str, shape: Tuple[int, ...], device: torch.device) -> bytes:
    rows, cols = shape
    elem_b = 2 if st_dtype in ("BF16", "F16") else 4
    chunk = 16384
    q_parts, sc_parts = [], []
    fin.seek(data_off)
    for r0 in range(0, rows, chunk):
        rc = min(chunk, rows - r0)
        raw = fin.read(rc * cols * elem_b)
        arr = raw_to_f32_np(raw, st_dtype, (rc, cols))
        g = torch.from_numpy(arr).to(device=device, dtype=torch.float32).reshape(-1, 32)
        amax = g.abs().amax(dim=1, keepdim=True)
        s_f16 = torch.where(amax > 0, amax / 127.0, torch.zeros_like(amax)).to(torch.float16).reshape(-1)
        s_eff = s_f16.to(torch.float32)[:, None]
        q = torch.where(s_eff > 0, torch.clamp(torch.round(g / torch.clamp(s_eff, min=1e-12)), -127, 127), torch.zeros_like(g)).to(torch.int8)
        q_parts.append(q.cpu().numpy())
        sc_parts.append(s_f16.cpu().numpy())
    return np.concatenate(q_parts).tobytes() + np.concatenate(sc_parts).tobytes()


def classify_tensor(name: str, shape: Tuple[int, ...], profile: str = "q4h") -> Tuple[MgtmDtype, MgtmLocation, MgtmTensorRole, int] | None:
    if name.startswith("model.visual.") or name.startswith("mtp."):
        return None
    layer_idx = -1
    if name.startswith("model.language_model.layers."):
        layer_idx = int(name.split(".")[3])
    if name == "model.language_model.embed_tokens.weight":
        return (MgtmDtype.Q8_0, MgtmLocation.HOST_PINNED, MgtmTensorRole.EMBED_TOKENS, -1)
    if name == "lm_head.weight":
        return (MgtmDtype.Q4_DP4A, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.LM_HEAD, -1)
    if len(shape) == 2 and shape[0] >= 1024 and (shape[1] % 128 == 0):
        if ".mlp." in name:
            if profile == "q4s" and 4 <= layer_idx <= 27:
                return (MgtmDtype.Q2_DP4A, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.BODY, layer_idx)
            return (MgtmDtype.Q3_DP4A, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.BODY, layer_idx)
        return (MgtmDtype.Q4_DP4A, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.BODY, layer_idx)
    if name.endswith(("A_log", "dt_bias", "linear_attn.norm.weight")):
        return (MgtmDtype.FP32, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.SSM_PARAM, layer_idx)
    return (MgtmDtype.FP16, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.NORM_OR_BIAS, layer_idx)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path(r"E:\LLM\models\qwen3.5-9b"))
    ap.add_argument("--output", type=Path, default=Path(r"E:\LLM\models\qwen3.5-9b-magatama-q4h.mgtm"))
    ap.add_argument("--profile", choices=["q4h", "q4s"], default="q4h")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.model_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
        wm: Dict[str, str] = json.load(f)["weight_map"]

    shards = sorted(set(wm.values()))
    plan = []
    for sh in shards:
        hdr, base = read_st_header(args.model_dir / sh)
        for k, info in hdr.items():
            if k == "__metadata__":
                continue
            shape = tuple(int(d) for d in info["shape"])
            cls = classify_tensor(k, shape, args.profile)
            if cls is None:
                continue
            dt, loc, role, lidx = cls
            nbytes = calc_tensor_bytes(dt, shape)
            off0, off1 = info["data_offsets"]
            plan.append({
                "name": k, "shard": sh, "st_dtype": info["dtype"],
                "src_off": base + off0, "src_len": off1 - off0,
                "dtype": dt, "shape": shape, "location": loc, "role": role,
                "layer_index": lidx, "data_bytes": nbytes, "padded_bytes": align_up(nbytes),
            })

    vram_items = sorted([p for p in plan if p["location"] == MgtmLocation.DEVICE_VRAM], key=lambda x: x["name"])
    host_items = sorted([p for p in plan if p["location"] == MgtmLocation.HOST_PINNED], key=lambda x: x["name"])
    ordered = vram_items + host_items

    meta = {
        "model_name": "Qwen/Qwen3.5-9B",
        "quant_profile": "Q4_ATTN_LMHEAD_Q3_EDGE_Q2_MID_MLP" if args.profile == "q4s" else "Q4_ATTN_LMHEAD_Q3_MLP_HYBRID",
        "vision_excluded": True,
        "mtp_included": False,
    }
    meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    strtab = bytearray()
    for p in ordered:
        nb = p["name"].encode("utf-8")
        p["name_offset"] = len(strtab)
        p["name_len"] = len(nb)
        strtab.extend(nb)
        strtab.append(0)

    meta_offset = MGTM_HEADER_SIZE
    dir_offset = align_up(meta_offset + len(meta_bytes))
    dir_size = len(ordered) * MGTM_TENSOR_DESC_SIZE
    str_offset = align_up(dir_offset + dir_size)
    vram_offset = align_up(str_offset + len(strtab))

    cursor = vram_offset
    for p in vram_items:
        p["data_offset"] = cursor
        cursor += p["padded_bytes"]
    vram_size = cursor - vram_offset
    host_offset = cursor
    for p in host_items:
        p["data_offset"] = cursor
        cursor += p["padded_bytes"]
    host_size = cursor - host_offset
    file_size = cursor

    print(
        f"[PLAN] tensors={len(ordered)} | VRAM={vram_size/1048576:.2f} MiB | "
        f"HOST={host_size/1048576:.2f} MiB | TOTAL={file_size/1073741824:.3f} GiB | device={device}",
        flush=True,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as fout:
        done = 0
        for sh in shards:
            sh_items = sorted([p for p in ordered if p["shard"] == sh], key=lambda x: x["src_off"])
            print(f"  [shard] {sh} ({len(sh_items)} tensors)...", flush=True)
            with open(args.model_dir / sh, "rb") as fin:
                for p in sh_items:
                    dt = p["dtype"]
                    if dt == MgtmDtype.Q4_DP4A:
                        payload = pack_q4_dp4a_gpu(fin, p["src_off"], p["st_dtype"], p["shape"], device)
                    elif dt == MgtmDtype.Q3_DP4A:
                        payload = pack_q3_dp4a_gpu(fin, p["src_off"], p["st_dtype"], p["shape"], device)
                    elif dt == MgtmDtype.Q2_DP4A:
                        payload = pack_q2_dp4a_gpu(fin, p["src_off"], p["st_dtype"], p["shape"], device)
                    elif dt == MgtmDtype.Q8_0:
                        payload = pack_q8_0_gpu(fin, p["src_off"], p["st_dtype"], p["shape"], device)
                    else:
                        fin.seek(p["src_off"])
                        arr = raw_to_f32_np(fin.read(p["src_len"]), p["st_dtype"], p["shape"])
                        payload = arr.astype(np.float32 if dt == MgtmDtype.FP32 else np.float16).tobytes()
                    assert len(payload) == p["data_bytes"], f"{p['name']}: {len(payload)} != {p['data_bytes']}"
                    p["sha256"] = hashlib.sha256(payload).digest()
                    fout.seek(p["data_offset"])
                    fout.write(payload)
                    pad = p["padded_bytes"] - p["data_bytes"]
                    if pad:
                        fout.write(b"\x00" * pad)
                    done += 1
                    if done % 64 == 0 or done == len(ordered):
                        print(f"  packed {done}/{len(ordered)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        flags = (
            MgtmHeaderFlags.HAS_HOST_EMBED
            | MgtmHeaderFlags.VISION_EXCLUDED
            | MgtmHeaderFlags.HAS_TENSOR_SHA256
        )
        dir_bytes = bytearray()
        for p in ordered:
            shape4 = list(p["shape"]) + [0] * (4 - len(p["shape"]))
            dir_bytes.extend(TENSOR_DESC_STRUCT.pack(
                p["name_offset"], p["name_len"], int(p["dtype"]), len(p["shape"]),
                int(p["location"]), int(p["role"]), dtype_group_size(p["dtype"]),
                int(MgtmTensorFlags.ROW_MAJOR | MgtmTensorFlags.HAS_SHA256),
                p["layer_index"],
                shape4[0], shape4[1], shape4[2], shape4[3],
                p["data_offset"], p["data_bytes"], p["padded_bytes"],
                p["sha256"], b"\x00" * 16,
            ))

        hdr_prefix = struct.pack(
            "<8sIIIIQQQQQQQQQQQ",
            MGTM_MAGIC, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, int(flags),
            len(ordered), file_size,
            meta_offset, len(meta_bytes),
            dir_offset, dir_size,
            str_offset, len(strtab),
            vram_offset, vram_size,
            host_offset, host_size,
        )
        h_meta = hashlib.sha256()
        h_meta.update(hdr_prefix)
        h_meta.update(meta_bytes)
        h_meta.update(dir_bytes)
        h_meta.update(strtab)
        header_meta_sha256 = h_meta.digest()

        hdr_zero_fsha = HEADER_STRUCT.pack(
            MGTM_MAGIC, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, int(flags),
            len(ordered), file_size,
            meta_offset, len(meta_bytes),
            dir_offset, dir_size,
            str_offset, len(strtab),
            vram_offset, vram_size,
            host_offset, host_size,
            header_meta_sha256, b"\x00" * 32, b"\x00" * 80,
        )
        fout.seek(0)
        fout.write(hdr_zero_fsha)
        fout.write(meta_bytes)
        fout.write(b"\x00" * (dir_offset - (meta_offset + len(meta_bytes))))
        fout.write(bytes(dir_bytes))
        fout.write(b"\x00" * (str_offset - (dir_offset + dir_size)))
        fout.write(bytes(strtab))
        fout.write(b"\x00" * (vram_offset - (str_offset + len(strtab))))

    h_file = hashlib.sha256()
    with open(args.output, "r+b") as f:
        while True:
            buf = f.read(16 * 1024 * 1024)
            if not buf:
                break
            h_file.update(buf)
        f.seek(144)
        f.write(h_file.digest())

    print(f"[DONE] Saved {args.output} in {time.perf_counter()-t0:.1f}s (sha256={h_file.hexdigest()[:16]}...)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
