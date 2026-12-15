#!/usr/bin/env python3
"""Magatama Gate 4: Real-Model BF16 vs .mgtm v1 Fidelity & KL-Divergence Verifier.

Row-chunked streaming (<= 16,384 rows / ~256 MiB peak) so 1B-param vocab tensors
(embed_tokens, lm_head) verify cleanly in seconds on 4 GB VRAM GPUs without paging.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from mgtm_convert_common import compute_file_sha256_streaming, format_header_flags
from mgtm_format import (
    HEADER_STRUCT,
    MGTM_HEADER_SIZE,
    MGTM_MAGIC,
    MGTM_TENSOR_DESC_SIZE,
    TENSOR_DESC_STRUCT,
    MgtmDtype,
    MgtmHeaderFlags,
    MgtmTensorFlags,
    calc_tensor_bytes,
    dtype_bytes_per_group,
    dtype_group_size,
)

# Per-dtype minimum acceptance thresholds for Gate 4:
#   (min_cos_w, min_out_cos, max_rel_l2)
DTYPE_THRESHOLDS: Dict[str, Tuple[float, float, float]] = {
    "FP32":    (0.9999, 0.9999, 0.01),
    "FP16":    (0.9990, 0.9990, 0.02),
    "BF16":    (0.9990, 0.9990, 0.03),
    "Q8_0":    (0.9990, 0.9990, 0.03),
    "Q4_DP4A": (0.9900, 0.9900, 0.16),
    "Q3_DP4A": (0.9700, 0.9700, 0.28),
    "Q2_DP4A": (0.9200, 0.9200, 0.42),
}


def parse_mgtm_index(mgtm_path: Path, verify_file_sha: bool = True) -> Tuple[dict, List[dict], int]:
    """Parse and cryptographically verify a `.mgtm` v1 file (Stages 1-3 + bounds)."""
    actual_size = mgtm_path.stat().st_size
    if actual_size < MGTM_HEADER_SIZE:
        raise ValueError(f"Truncated .mgtm file: {actual_size} < {MGTM_HEADER_SIZE}")
    with open(mgtm_path, "rb") as f:
        hdr_raw = f.read(MGTM_HEADER_SIZE)
        hdr = HEADER_STRUCT.unpack(hdr_raw)
        magic, ver, hsize, flags, tcount, fsize = hdr[0:6]
        meta_off, meta_sz, dir_off, dir_sz, str_off, str_sz = hdr[6:12]
        vram_off, vram_sz, host_off, host_sz = hdr[12:16]
        header_meta_sha, file_sha = hdr[16], hdr[17]
        if magic != MGTM_MAGIC or ver != 1 or hsize != MGTM_HEADER_SIZE:
            raise ValueError(f"Invalid .mgtm header: magic={magic!r} ver={ver} hsize={hsize}")
        if fsize != actual_size:
            raise ValueError(f"File size mismatch: header={fsize} actual={actual_size}")
        if dir_sz != tcount * MGTM_TENSOR_DESC_SIZE:
            raise ValueError(f"Directory size mismatch: dir_sz={dir_sz} expected={tcount * MGTM_TENSOR_DESC_SIZE}")
        for label, off, sz in [
            ("metadata", meta_off, meta_sz),
            ("directory", dir_off, dir_sz),
            ("strtab", str_off, str_sz),
            ("vram", vram_off, vram_sz),
            ("host", host_off, host_sz),
        ]:
            if off > fsize or sz > fsize or off + sz > fsize:
                raise ValueError(f"Section {label} out of bounds: off={off} sz={sz} fsize={fsize}")

        f.seek(meta_off)
        meta_bytes = f.read(meta_sz)
        f.seek(str_off)
        strtab = f.read(str_sz)
        f.seek(dir_off)
        dir_raw = f.read(dir_sz)

        # Stage 1: header_meta_sha256
        hdr_prefix = struct.pack(
            "<8sIIIIQQQQQQQQQQQ",
            magic, ver, hsize, flags, tcount, fsize,
            meta_off, meta_sz, dir_off, dir_sz, str_off, str_sz,
            vram_off, vram_sz, host_off, host_sz,
        )
        h_meta = hashlib.sha256()
        h_meta.update(hdr_prefix)
        h_meta.update(meta_bytes)
        h_meta.update(dir_raw)
        h_meta.update(strtab)
        if h_meta.digest() != header_meta_sha:
            raise ValueError(
                f"Stage 1 header_meta_sha256 mismatch: expected={header_meta_sha.hex()[:16]} got={h_meta.digest().hex()[:16]}"
            )

        # Stage 3: full-file SHA-256 (with file_sha256 field zeroed)
        if verify_file_sha:
            calc_file_sha = compute_file_sha256_streaming(f, fsize)
            if calc_file_sha != file_sha:
                raise ValueError(
                    f"Stage 3 file_sha256 mismatch: expected={file_sha.hex()[:16]} got={calc_file_sha.hex()[:16]}"
                )

    meta = json.loads(meta_bytes.decode("utf-8"))
    tensors = []
    for i in range(tcount):
        rec = TENSOR_DESC_STRUCT.unpack_from(dir_raw, i * MGTM_TENSOR_DESC_SIZE)
        noff, nlen, dtype_id, ndim, loc, role, gsz, tflags, layer_idx = rec[0:9]
        if ndim < 1 or ndim > 4:
            raise ValueError(f"Tensor #{i} invalid ndim={ndim}")
        if noff + nlen > len(strtab):
            raise ValueError(f"Tensor #{i} name out of strtab bounds")
        shape = tuple(int(d) for d in rec[9:13][:ndim])
        doff, dbytes, padded = rec[13:16]
        tsha = rec[16]
        dt = MgtmDtype(dtype_id)
        if doff > fsize or dbytes > fsize or doff + dbytes > fsize or padded < dbytes or doff + padded > fsize:
            raise ValueError(f"Tensor #{i} data out of bounds: off={doff} bytes={dbytes} padded={padded} fsize={fsize}")
        expected_bytes = calc_tensor_bytes(dt, shape)
        if dbytes != expected_bytes:
            raise ValueError(f"Tensor #{i} byte size mismatch: desc={dbytes} expected={expected_bytes} ({dt.name} {shape})")
        tensors.append({
            "name": strtab[noff : noff + nlen].decode("utf-8"),
            "dtype": dt,
            "shape": shape,
            "location": loc,
            "role": role,
            "flags": tflags,
            "layer_index": layer_idx,
            "data_offset": doff,
            "data_bytes": dbytes,
            "sha256": tsha,
        })
    return meta, tensors, flags


def unpack_mgtm_tensor(raw: bytes, dtype: MgtmDtype, shape: Tuple[int, ...]) -> np.ndarray:
    numel = 1
    for d in shape:
        numel *= d
    if dtype == MgtmDtype.FP32:
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dtype == MgtmDtype.FP16:
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if dtype == MgtmDtype.BF16:
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u16.view(np.float32).reshape(shape)
    if dtype == MgtmDtype.Q8_0:
        n_groups = numel // 32
        q = np.frombuffer(raw, dtype=np.int8, count=numel).astype(np.float32).reshape(n_groups, 32)
        s = np.frombuffer(raw, dtype=np.float16, count=n_groups, offset=numel).astype(np.float32)[:, None]
        return (q * s).reshape(shape)
    if dtype == MgtmDtype.Q2_DP4A:
        n_words, n_groups = numel // 16, numel // 64
        words = np.frombuffer(raw, dtype=np.uint32, count=n_words)
        s = np.frombuffer(raw, dtype=np.float16, count=n_groups, offset=n_words * 4).astype(np.float32)[:, None]
        q16 = np.empty((n_words, 4, 4), dtype=np.float32)
        for sub in range(4):
            for lane in range(4):
                q16[:, sub, lane] = ((words >> (lane * 8 + sub * 2)) & 0x3).astype(np.float32)
        return ((2.0 * q16.reshape(n_groups, 64) - 3.0) * s).reshape(shape)
    if dtype == MgtmDtype.Q3_DP4A:
        n_words, n_groups = numel // 16, numel // 128
        ql = np.frombuffer(raw, dtype=np.uint32, count=n_words)
        qh = np.frombuffer(raw, dtype=np.uint16, count=n_words, offset=n_words * 4)
        s = np.frombuffer(raw, dtype=np.float16, count=n_groups, offset=n_words * 6).astype(np.float32)[:, None]
        q16 = np.empty((n_words, 4, 4), dtype=np.float32)
        for sub in range(4):
            for lane in range(4):
                lo = (ql >> (lane * 8 + sub * 2)) & 0x3
                hi = (qh >> (sub * 4 + lane)) & 0x1
                q16[:, sub, lane] = (lo | (hi << 2)).astype(np.float32)
        return ((2.0 * q16.reshape(n_groups, 128) - 7.0) * s).reshape(shape)
    if dtype == MgtmDtype.Q4_DP4A:
        n_words, n_groups = numel // 8, numel // 128
        words = np.frombuffer(raw, dtype=np.uint32, count=n_words)
        s = np.frombuffer(raw, dtype=np.float16, count=n_groups, offset=n_words * 4).astype(np.float32)[:, None]
        q8 = np.empty((n_words, 2, 4), dtype=np.float32)
        for sub in range(2):
            for lane in range(4):
                q8[:, sub, lane] = ((words >> (lane * 8 + sub * 4)) & 0xF).astype(np.float32)
        return ((2.0 * q8.reshape(n_groups, 128) - 15.0) * s).reshape(shape)
    raise ValueError(f"Unsupported dtype: {dtype}")


def unpack_mgtm_row_slice(fm, t: dict, r0: int, r1: int) -> np.ndarray:
    """Zero-copy row slice unpacker for huge 2D tensors (e.g. embed_tokens, lm_head)."""
    dt = t["dtype"]
    rows, cols = t["shape"]
    rcount = r1 - r0
    base = t["data_offset"]
    if dt == MgtmDtype.Q8_0:
        g_row = cols // 32
        fm.seek(base + r0 * cols)
        q = np.frombuffer(fm.read(rcount * cols), dtype=np.int8).astype(np.float32).reshape(rcount * g_row, 32)
        fm.seek(base + rows * cols + r0 * g_row * 2)
        s = np.frombuffer(fm.read(rcount * g_row * 2), dtype=np.float16).astype(np.float32)[:, None]
        return (q * s).reshape(rcount, cols)
    if dt == MgtmDtype.Q4_DP4A:
        w_row, g_row = cols // 8, cols // 128
        fm.seek(base + r0 * w_row * 4)
        words = np.frombuffer(fm.read(rcount * w_row * 4), dtype=np.uint32)
        fm.seek(base + rows * w_row * 4 + r0 * g_row * 2)
        s = np.frombuffer(fm.read(rcount * g_row * 2), dtype=np.float16).astype(np.float32)[:, None]
        q8 = np.empty((rcount * w_row, 2, 4), dtype=np.float32)
        for sub in range(2):
            for lane in range(4):
                q8[:, sub, lane] = ((words >> (lane * 8 + sub * 4)) & 0xF).astype(np.float32)
        return ((2.0 * q8.reshape(rcount * g_row, 128) - 15.0) * s).reshape(rcount, cols)
    if dt == MgtmDtype.Q3_DP4A:
        w_row, g_row = cols // 16, cols // 128
        fm.seek(base + r0 * w_row * 4)
        ql = np.frombuffer(fm.read(rcount * w_row * 4), dtype=np.uint32)
        fm.seek(base + rows * w_row * 4 + r0 * w_row * 2)
        qh = np.frombuffer(fm.read(rcount * w_row * 2), dtype=np.uint16)
        fm.seek(base + rows * w_row * 6 + r0 * g_row * 2)
        s = np.frombuffer(fm.read(rcount * g_row * 2), dtype=np.float16).astype(np.float32)[:, None]
        q16 = np.empty((rcount * w_row, 4, 4), dtype=np.float32)
        for sub in range(4):
            for lane in range(4):
                lo = (ql >> (lane * 8 + sub * 2)) & 0x3
                hi = (qh >> (sub * 4 + lane)) & 0x1
                q16[:, sub, lane] = (lo | (hi << 2)).astype(np.float32)
        return ((2.0 * q16.reshape(rcount * g_row, 128) - 7.0) * s).reshape(rcount, cols)
    if dt == MgtmDtype.Q2_DP4A:
        w_row, g_row = cols // 16, cols // 64
        fm.seek(base + r0 * w_row * 4)
        words = np.frombuffer(fm.read(rcount * w_row * 4), dtype=np.uint32)
        fm.seek(base + rows * w_row * 4 + r0 * g_row * 2)
        s = np.frombuffer(fm.read(rcount * g_row * 2), dtype=np.float16).astype(np.float32)[:, None]
        q16 = np.empty((rcount * w_row, 4, 4), dtype=np.float32)
        for sub in range(4):
            for lane in range(4):
                q16[:, sub, lane] = ((words >> (lane * 8 + sub * 2)) & 0x3).astype(np.float32)
        return ((2.0 * q16.reshape(rcount * g_row, 64) - 3.0) * s).reshape(rcount, cols)
    raise ValueError(f"Row-slice unpack not implemented for {dt.name}")


def _kl_div_logits(logits_ref, logits_q) -> Tuple[float, float, float]:
    import torch
    import torch.nn.functional as F
    log_p = F.log_softmax(logits_ref.float(), dim=-1)
    p = log_p.exp()
    log_q = F.log_softmax(logits_q.float(), dim=-1)
    kl = torch.sum(p * (log_p - log_q), dim=-1).mean().item()
    top1 = (logits_ref.argmax(dim=-1) == logits_q.argmax(dim=-1)).float().mean().item()
    top5_ref = logits_ref.topk(5, dim=-1).indices
    top5_q = logits_q.topk(5, dim=-1).indices
    matches = (top5_ref.unsqueeze(-1) == top5_q.unsqueeze(-2)).any(dim=-1).float().mean().item()
    return float(kl), float(top1), float(matches)


def run_self_test() -> int:
    from mgtm_format import pack_q2_dp4a, pack_q3_dp4a, pack_q4_dp4a, pack_q8_0
    rng = np.random.default_rng(42)
    w = (rng.standard_normal((256, 256)).astype(np.float32) * 0.05)
    for dt, fn, min_cos in [
        (MgtmDtype.Q2_DP4A, pack_q2_dp4a, 0.90),
        (MgtmDtype.Q3_DP4A, pack_q3_dp4a, 0.97),
        (MgtmDtype.Q4_DP4A, pack_q4_dp4a, 0.99),
        (MgtmDtype.Q8_0, pack_q8_0, 0.9999),
    ]:
        rec = unpack_mgtm_tensor(fn(w), dt, w.shape)
        cos = float(np.sum(w * rec) / (np.linalg.norm(w) * np.linalg.norm(rec) + 1e-12))
        if cos < min_cos:
            print(f"[FAIL] self-test {dt.name}: cos={cos:.6f} < {min_cos}")
            return 1
        print(f"[PASS] self-test {dt.name}: cos={cos:.6f}")
    return 0


def _verify_tensor_sha256(fm, t: dict) -> None:
    if not (t["flags"] & int(MgtmTensorFlags.HAS_SHA256)):
        return
    fm.seek(t["data_offset"])
    h = hashlib.sha256()
    rem = t["data_bytes"]
    while rem > 0:
        buf = fm.read(min(4 * 1024 * 1024, rem))
        if not buf:
            raise ValueError(f"Unexpected EOF while hashing tensor {t['name']}")
        h.update(buf)
        rem -= len(buf)
    if h.digest() != t["sha256"]:
        raise ValueError(
            f"Stage 2 tensor SHA-256 mismatch for {t['name']}: "
            f"expected={t['sha256'].hex()[:16]} got={h.digest().hex()[:16]}"
        )


def run_real_check(
    bf16_dir: Path,
    mgtm_path: Path,
    device_str: str,
    max_per_dtype: int,
    verify_file_sha: bool = True,
    max_lm_kl: float = 0.50,
) -> int:
    import torch
    from safetensors import safe_open

    t0 = time.perf_counter()
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    with open(bf16_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
        weight_map: Dict[str, str] = json.load(f)["weight_map"]

    try:
        meta, tensors, hdr_flags = parse_mgtm_index(mgtm_path, verify_file_sha=verify_file_sha)
    except ValueError as exc:
        print(f"[GATE 4 FAIL] Integrity check failed: {exc}", file=sys.stderr, flush=True)
        return 1

    print(
        f"Device: {device} | Model: {meta.get('model_name', 'unknown')} | "
        f"Tensors: {len(tensors)} | Flags: {format_header_flags(hdr_flags)}",
        flush=True,
    )

    by_dtype: Dict[MgtmDtype, List[dict]] = defaultdict(list)
    for t in tensors:
        by_dtype[t["dtype"]].append(t)

    selected: List[dict] = []
    for dt, items in by_dtype.items():
        if max_per_dtype <= 0 or len(items) <= max_per_dtype:
            selected.extend(items)
        else:
            must = [x for x in items if ("lm_head" in x["name"] or "embed_tokens" in x["name"] or "mtp." in x["name"])]
            rest = [x for x in items if x not in must]
            step = max(1, len(rest) // max(1, max_per_dtype - len(must)))
            selected.extend(must + rest[::step][: max(0, max_per_dtype - len(must))])

    shard_handles = {}
    stats_by_dtype: Dict[str, List[dict]] = defaultdict(list)
    violations: List[str] = []
    lm_head_report = None
    gen = torch.Generator(device=device).manual_seed(2026)

    with open(mgtm_path, "rb") as fm:
        for t in selected:
            name = t["name"]
            if name not in weight_map:
                continue
            try:
                _verify_tensor_sha256(fm, t)
            except ValueError as exc:
                violations.append(str(exc))
                continue
            shard_name = weight_map[name]
            if shard_name not in shard_handles:
                shard_handles[shard_name] = safe_open(str(bf16_dir / shard_name), framework="pt", device="cpu")
            sh = shard_handles[shard_name]

            # Row-chunked path for huge vocab matrices (embed_tokens / lm_head)
            if len(t["shape"]) == 2 and t["shape"][0] > 32768 and t["dtype"] in (
                MgtmDtype.Q8_0,
                MgtmDtype.Q4_DP4A,
                MgtmDtype.Q3_DP4A,
                MgtmDtype.Q2_DP4A,
            ):
                rows, cols = t["shape"]
                chunk = 16384
                sl = sh.get_slice(name)
                sum_ref2 = sum_q2 = sum_diff2 = sum_dot = 0.0
                is_lm = "lm_head" in name
                x_probe = None
                logits_ref_chunks, logits_q_chunks = [], []
                if is_lm:
                    x_probe = torch.randn((32, cols), generator=gen, device=device, dtype=torch.float32)
                    x_probe = x_probe / (torch.linalg.norm(x_probe, dim=-1, keepdim=True) + 1e-8) * math.sqrt(cols)
                for r0 in range(0, rows, chunk):
                    r1 = min(r0 + chunk, rows)
                    w_ref = sl[r0:r1].to(device=device, dtype=torch.float32)
                    w_q = torch.from_numpy(unpack_mgtm_row_slice(fm, t, r0, r1)).to(device=device, dtype=torch.float32)
                    sum_ref2 += torch.sum(w_ref * w_ref).item()
                    sum_q2 += torch.sum(w_q * w_q).item()
                    sum_diff2 += torch.sum((w_ref - w_q) ** 2).item()
                    sum_dot += torch.sum(w_ref * w_q).item()
                    if is_lm and x_probe is not None:
                        logits_ref_chunks.append((x_probe @ w_ref.T).cpu())
                        logits_q_chunks.append((x_probe @ w_q.T).cpu())
                    del w_ref, w_q
                ref_norm = math.sqrt(sum_ref2) + 1e-12
                diff_norm = math.sqrt(sum_diff2)
                rel_l2 = diff_norm / ref_norm
                snr_db = 20.0 * math.log10(ref_norm / max(diff_norm, 1e-12))
                cos_w = sum_dot / (ref_norm * (math.sqrt(sum_q2) + 1e-12))
                out_cos = cos_w
                if is_lm:
                    lr = torch.cat(logits_ref_chunks, dim=-1).to(device)
                    lq = torch.cat(logits_q_chunks, dim=-1).to(device)
                    kl, top1, top5 = _kl_div_logits(lr, lq)
                    out_cos = float((torch.sum(lr * lq) / (torch.linalg.norm(lr) * torch.linalg.norm(lq) + 1e-12)).item())
                    lm_head_report = {"name": name, "dtype": t["dtype"].name, "kl": kl, "top1": top1, "top5": top5}
                    del lr, lq
            else:
                w_ref = sh.get_tensor(name).to(device=device, dtype=torch.float32)
                fm.seek(t["data_offset"])
                w_q = torch.from_numpy(unpack_mgtm_tensor(fm.read(t["data_bytes"]), t["dtype"], t["shape"])).to(device=device, dtype=torch.float32)
                diff = w_ref - w_q
                ref_norm = torch.linalg.norm(w_ref).item() + 1e-12
                diff_norm = torch.linalg.norm(diff).item()
                rel_l2 = diff_norm / ref_norm
                snr_db = 20.0 * math.log10(ref_norm / max(diff_norm, 1e-12))
                cos_w = float((torch.sum(w_ref * w_q) / (ref_norm * (torch.linalg.norm(w_q).item() + 1e-12))).item())
                out_cos = cos_w
                if w_ref.ndim == 2:
                    x = torch.randn((32, w_ref.shape[1]), generator=gen, device=device, dtype=torch.float32)
                    x = x / (torch.linalg.norm(x, dim=-1, keepdim=True) + 1e-8) * math.sqrt(w_ref.shape[1])
                    y_ref = x @ w_ref.T
                    y_q = x @ w_q.T
                    out_cos = float((torch.sum(y_ref * y_q) / (torch.linalg.norm(y_ref) * torch.linalg.norm(y_q) + 1e-12)).item())
                del w_ref, w_q, diff

            stats_by_dtype[t["dtype"].name].append({
                "name": name, "cos_w": cos_w, "out_cos": out_cos, "rel_l2": rel_l2, "snr_db": snr_db
            })
            thresh = DTYPE_THRESHOLDS.get(t["dtype"].name)
            if thresh is not None:
                min_cw, min_oc, max_l2 = thresh
                if not (math.isfinite(cos_w) and math.isfinite(out_cos) and math.isfinite(rel_l2)):
                    violations.append(f"{name} ({t['dtype'].name}): non-finite metric")
                elif cos_w < min_cw or out_cos < min_oc or rel_l2 > max_l2:
                    violations.append(
                        f"{name} ({t['dtype'].name}): cos_w={cos_w:.4f} (min {min_cw}), "
                        f"out_cos={out_cos:.4f} (min {min_oc}), rel_l2={rel_l2:.4f} (max {max_l2})"
                    )

    elapsed = time.perf_counter() - t0
    print(f"\n=== Gate 4 Fidelity Summary ({elapsed:.2f}s, {sum(len(v) for v in stats_by_dtype.values())} tensors checked) ===", flush=True)
    print(f"{'DTYPE':<10} {'N':>4} {'MEAN_W_COS':>11} {'MEAN_Y_COS':>11} {'MEAN_REL_L2':>12} {'MEAN_SNR_DB':>12}", flush=True)
    for dt_name in sorted(stats_by_dtype.keys()):
        rows = stats_by_dtype[dt_name]
        mw = sum(r["cos_w"] for r in rows) / len(rows)
        my = sum(r["out_cos"] for r in rows) / len(rows)
        ml = sum(r["rel_l2"] for r in rows) / len(rows)
        ms = sum(r["snr_db"] for r in rows) / len(rows)
        print(f"{dt_name:<10} {len(rows):>4d} {mw:>11.6f} {my:>11.6f} {ml:>12.6f} {ms:>12.2f}", flush=True)

    if lm_head_report:
        print(
            f"\nLM_HEAD ({lm_head_report['name']}, {lm_head_report['dtype']}): "
            f"KL={lm_head_report['kl']:.6f} | Top-1={lm_head_report['top1']*100:.2f}% | Top-5={lm_head_report['top5']*100:.2f}%",
            flush=True,
        )
        if not math.isfinite(lm_head_report["kl"]) or lm_head_report["kl"] > max_lm_kl:
            violations.append(f"LM_HEAD KL={lm_head_report['kl']:.4f} exceeds limit {max_lm_kl:.3f}")

    if violations:
        print(f"\n[GATE 4 FAIL] {len(violations)} violation(s) detected:", file=sys.stderr, flush=True)
        for v in violations[:20]:
            print(f"  - {v}", file=sys.stderr, flush=True)
        return 1
    if not stats_by_dtype:
        print("[GATE 4 FAIL] No matching tensors were verified.", file=sys.stderr, flush=True)
        return 1
    print("[GATE 4 PASS] Real-model .mgtm v1 integrity & fidelity verified on hardware.", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Magatama Gate 4 Fidelity & KL Verifier")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--bf16-dir", type=Path)
    ap.add_argument("--mgtm", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-per-dtype", type=int, default=0, help="Max tensors per dtype (default: 0=all)")
    ap.add_argument("--max-lm-kl", type=float, default=0.50, help="Max allowed LM_HEAD KL divergence in nats (default: 0.50)")
    ap.add_argument("--skip-file-sha", action="store_true", help="Skip Stage 3 full-file SHA-256 (still checks Stage 1 & Stage 2)")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if not args.bf16_dir or not args.mgtm:
        ap.error("--bf16-dir and --mgtm are required unless --self-test is set")
    return run_real_check(args.bf16_dir, args.mgtm, args.device, args.max_per_dtype, verify_file_sha=not args.skip_file_sha, max_lm_kl=args.max_lm_kl)


if __name__ == "__main__":
    sys.exit(main())
