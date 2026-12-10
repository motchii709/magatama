#!/usr/bin/env python3
"""
Magatama Activation-Weighted GSQ-RCO Streaming Converter (4 GB GTX 1650 Friendly)
=================================================================================
Streams Qwen/Qwen3.5-9B layer-by-layer from BF16 safetensors, propagates a
multilingual (EN + JA + Code) calibration batch through exact DeltaNet &
Full-Attention layers to capture real input Hessians H = X^T X, and applies
Activation-Weighted Clipped Scale Search + Blocked Cholesky RCO Error
Compensation on Magatama's exact odd-grid __dp4a formats (Q3_DP4A / Q4_DP4A).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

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


def load_tensor_f32(model_dir: Path, entry: dict) -> np.ndarray:
    with open(model_dir / entry["shard"], "rb") as f:
        f.seek(entry["src_off"])
        raw = f.read(entry["src_len"])
    dt = entry["st_dtype"]
    shape = entry["shape"]
    if dt == "BF16":
        u32 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape)
    if dt == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if dt == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    raise ValueError(f"Unsupported dtype: {dt}")


@torch.no_grad()
def pack_q4_from_qs(q: torch.Tensor, scales_f16: torch.Tensor) -> bytes:
    q16 = q.to(torch.int32).reshape(-1, 4, 4)
    px = torch.zeros(q16.shape[0], dtype=torch.int32, device=q.device)
    py = torch.zeros(q16.shape[0], dtype=torch.int32, device=q.device)
    for lane in range(4):
        px |= (q16[:, 0, lane] & 0xF) << (lane * 8)
        px |= (q16[:, 1, lane] & 0xF) << (lane * 8 + 4)
        py |= (q16[:, 2, lane] & 0xF) << (lane * 8)
        py |= (q16[:, 3, lane] & 0xF) << (lane * 8 + 4)
    packed = torch.stack([px, py], dim=1).cpu().numpy().view(np.uint32)
    return packed.tobytes() + scales_f16.reshape(-1).cpu().numpy().tobytes()


@torch.no_grad()
def pack_q3_from_qs(q: torch.Tensor, scales_f16: torch.Tensor) -> bytes:
    q16 = q.to(torch.int32).reshape(-1, 4, 4)
    ql = torch.zeros(q16.shape[0], dtype=torch.int32, device=q.device)
    qh = torch.zeros(q16.shape[0], dtype=torch.int32, device=q.device)
    for sub in range(4):
        for lane in range(4):
            v = q16[:, sub, lane]
            ql |= (v & 0x3) << (lane * 8 + sub * 2)
            qh |= ((v >> 2) & 0x1) << (sub * 4 + lane)
    return (
        ql.cpu().numpy().view(np.uint32).tobytes()
        + qh.to(torch.int16).cpu().numpy().view(np.uint16).tobytes()
        + scales_f16.reshape(-1).cpu().numpy().tobytes()
    )


@torch.no_grad()
def build_hessian_inv(X_2d: torch.Tensor, damp_ratio: float = 0.01) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute H = (X^T X)/T + damp*I and its Cholesky inverse H_inv_upper on GPU."""
    T, K = X_2d.shape
    H = (X_2d.T @ X_2d) / float(max(1, T))
    h_diag = torch.diagonal(H).clamp(min=1e-8).clone()
    dead = h_diag <= 1e-7
    if dead.any():
        H[dead, dead] = 1.0
    damp = damp_ratio * torch.mean(torch.diagonal(H)).item()
    if damp < 1e-6:
        damp = 1e-6
    idx = torch.arange(K, device=X_2d.device)
    H[idx, idx] += damp
    # Cholesky with automatic damping escalation if ill-conditioned
    for scale in (1.0, 10.0, 100.0):
        try:
            L = torch.linalg.cholesky(H)
            Hinv = torch.cholesky_inverse(L)
            Hinv_u = torch.linalg.cholesky(Hinv, upper=True)
            return h_diag, Hinv_u
        except RuntimeError:
            H[idx, idx] += damp * scale
    Hinv_u = torch.eye(K, device=X_2d.device, dtype=torch.float32)
    return h_diag, Hinv_u


@torch.no_grad()
def fit_group_scale_weighted(W_blk: torch.Tensor, h_blk: torch.Tensor, Z: float) -> torch.Tensor:
    """Activation-weighted clipped scale search + 2-step weighted L2 polish for [N, G]."""
    amax = W_blk.abs().amax(dim=1, keepdim=True)
    base_s = torch.clamp(amax / Z, min=1e-8)
    best_s = base_s.clone()
    best_err = torch.full((W_blk.shape[0], 1), float("inf"), device=W_blk.device, dtype=torch.float32)
    hw = h_blk.unsqueeze(0)  # [1, G]

    for alpha in (1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76):
        s_cand = torch.clamp(base_s * alpha, min=1e-8)
        q = torch.clamp(torch.round((W_blk / s_cand + Z) * 0.5), 0.0, Z)
        wh = s_cand * (2.0 * q - Z)
        err = ((W_blk - wh) ** 2 * hw).sum(dim=1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s_cand, best_s)

    s = best_s
    for _ in range(2):
        q = torch.clamp(torch.round((W_blk / s + Z) * 0.5), 0.0, Z)
        c = 2.0 * q - Z
        denom = (hw * c * c).sum(dim=1, keepdim=True)
        numer = (hw * W_blk * c).sum(dim=1, keepdim=True)
        s = torch.where(denom > 1e-12, torch.clamp(numer / denom, min=1e-8), s)
    return s.to(torch.float16).squeeze(1)


@torch.no_grad()
def gsq_rco_quantize_matrix(
    W_in: torch.Tensor,
    h_diag: torch.Tensor,
    Hinv_u: torch.Tensor,
    bits: int,
    group_size: int = 128,
    return_dequant: bool = False,
) -> Tuple[bytes, torch.Tensor | None]:
    """Blocked Cholesky RCO + Activation-Weighted Clipped GSQ on GPU."""
    N, K = W_in.shape
    Z = float((1 << bits) - 1)
    W = W_in.clone()
    n_groups = K // group_size
    Q_all = torch.empty((N, K), dtype=torch.uint8, device=W.device)
    S_all = torch.empty((N, n_groups), dtype=torch.float16, device=W.device)
    W_hat = torch.empty_like(W) if return_dequant else None

    for g in range(n_groups):
        j0 = g * group_size
        j1 = j0 + group_size
        W_blk = W[:, j0:j1].clone()
        H_blk = Hinv_u[j0:j1, j0:j1]
        s_f16 = fit_group_scale_weighted(W_blk, h_diag[j0:j1], Z)
        S_all[:, g] = s_f16
        s_eff = torch.clamp(s_f16.to(torch.float32), min=1e-12)
        Err_blk = torch.empty_like(W_blk)

        for j in range(group_size):
            w_col = W_blk[:, j]
            q_col = torch.clamp(torch.round((w_col / s_eff + Z) * 0.5), 0.0, Z)
            wh_col = s_eff * (2.0 * q_col - Z)
            Q_all[:, j0 + j] = q_col.to(torch.uint8)
            if return_dequant:
                W_hat[:, j0 + j] = wh_col
            d = H_blk[j, j]
            err = (w_col - wh_col) / d
            Err_blk[:, j] = err
            if j + 1 < group_size:
                W_blk[:, j + 1:] -= err.unsqueeze(1) * H_blk[j, j + 1:].unsqueeze(0)

        if j1 < K:
            W[:, j1:] -= Err_blk @ Hinv_u[j0:j1, j1:]

    if bits == 4:
        payload = pack_q4_from_qs(Q_all, S_all)
    elif bits == 3:
        payload = pack_q3_from_qs(Q_all, S_all)
    else:
        raise ValueError(f"Unsupported bits={bits}")
    return payload, W_hat


@torch.no_grad()
def gemma_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * inv_rms * (1.0 + w)


@torch.no_grad()
def deltanet_core(
    qkv: torch.Tensor,      # [S, L, 8192]
    z: torch.Tensor,        # [S, L, 4096]
    a: torch.Tensor,        # [S, L, 32]
    b: torch.Tensor,        # [S, L, 32]
    conv_w: torch.Tensor,   # [8192, 1, 4] or [8192, 4]
    A_log: torch.Tensor,    # [32]
    dt_bias: torch.Tensor,  # [32]
    lin_norm: torch.Tensor, # [128]
) -> torch.Tensor:
    S, L, _ = qkv.shape
    cw = conv_w.reshape(8192, 1, 4)
    qkv_t = F.pad(qkv.transpose(1, 2), (3, 0))
    qkv_c = F.silu(F.conv1d(qkv_t, cw, groups=8192)).transpose(1, 2)

    q = qkv_c[..., :2048].reshape(S, L, 16, 128)
    k = qkv_c[..., 2048:4096].reshape(S, L, 16, 128)
    v = qkv_c[..., 4096:].reshape(S, L, 32, 128)

    q = F.normalize(q, p=2, dim=-1, eps=1e-6) * (128.0 ** -0.5)
    k = F.normalize(k, p=2, dim=-1, eps=1e-6)
    q = q.repeat_interleave(2, dim=2)
    k = k.repeat_interleave(2, dim=2)

    alpha = torch.exp(-torch.exp(A_log) * F.softplus(a + dt_bias))  # [S, L, 32]
    beta = torch.sigmoid(b)                                          # [S, L, 32]

    state = torch.zeros((S, 32, 128, 128), device=qkv.device, dtype=torch.float32)
    outs = []
    for t in range(L):
        at = alpha[:, t, :, None, None]
        bt = beta[:, t, :, None]
        kt = k[:, t]  # [S, 32, 128]
        vt = v[:, t]
        qt = q[:, t]
        state = state * at
        v_pred = torch.einsum("shij,shi->shj", state, kt)
        delta = bt * (vt - v_pred)
        state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        ot = torch.einsum("shij,shi->shj", state, qt)
        outs.append(ot)

    out = torch.stack(outs, dim=1)  # [S, L, 32, 128]
    inv_rms = torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    out = out * inv_rms * lin_norm.view(1, 1, 1, 128)
    out = out.reshape(S, L, 4096) * F.silu(z)
    return out


@torch.no_grad()
def full_attn_core(
    q_and_gate: torch.Tensor,  # [S, L, 8192]
    k_in: torch.Tensor,        # [S, L, 1024]
    v_in: torch.Tensor,        # [S, L, 1024]
    q_norm: torch.Tensor,      # [256]
    k_norm: torch.Tensor,      # [256]
) -> torch.Tensor:
    S, L, _ = q_and_gate.shape
    qg = q_and_gate.reshape(S, L, 16, 2, 256)
    q = gemma_rmsnorm(qg[:, :, :, 0, :], q_norm)
    gate = qg[:, :, :, 1, :]
    k = gemma_rmsnorm(k_in.reshape(S, L, 4, 256), k_norm)
    v = v_in.reshape(S, L, 4, 256)

    # Partial RoPE (rotary_dim=64, theta=1e7)
    pos = torch.arange(L, device=q.device, dtype=torch.float32)[:, None]
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, 64, 2, device=q.device, dtype=torch.float32) / 64.0))
    ang = pos * inv_freq[None, :]  # [L, 32]
    cos = torch.cos(ang)[None, :, None, :]
    sin = torch.sin(ang)[None, :, None, :]

    def apply_rope(t: torch.Tensor) -> torch.Tensor:
        t0 = t[..., :32]
        t1 = t[..., 32:64]
        return torch.cat([t0 * cos - t1 * sin, t1 * cos + t0 * sin, t[..., 64:]], dim=-1)

    q = apply_rope(q)
    k = apply_rope(k).repeat_interleave(4, dim=2)
    v = v.repeat_interleave(4, dim=2)

    # Causal attention [S, 16, L, 256]
    qh = q.transpose(1, 2)
    kh = k.transpose(1, 2)
    vh = v.transpose(1, 2)
    scores = torch.matmul(qh, kh.transpose(-2, -1)) * 0.0625
    mask = torch.triu(torch.ones((L, L), device=q.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask[None, None, :, :], -1e30)
    probs = F.softmax(scores, dim=-1)
    out = torch.matmul(probs, vh).transpose(1, 2)  # [S, L, 16, 256]
    return (out * torch.sigmoid(gate)).reshape(S, L, 4096)


@torch.no_grad()
def pack_q8_0_embed(model_dir: Path, entry: dict, device: torch.device) -> bytes:
    rows, cols = entry["shape"]
    elem_b = 2 if entry["st_dtype"] in ("BF16", "F16") else 4
    chunk = 16384
    q_parts, sc_parts = [], []
    with open(model_dir / entry["shard"], "rb") as fin:
        fin.seek(entry["src_off"])
        for r0 in range(0, rows, chunk):
            rc = min(chunk, rows - r0)
            raw = fin.read(rc * cols * elem_b)
            if entry["st_dtype"] == "BF16":
                arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(rc, cols)
            else:
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(rc, cols)
            g = torch.from_numpy(arr).to(device=device, dtype=torch.float32).reshape(-1, 32)
            amax = g.abs().amax(dim=1, keepdim=True)
            s_f16 = torch.where(amax > 0, amax / 127.0, torch.zeros_like(amax)).to(torch.float16).reshape(-1)
            s_eff = s_f16.to(torch.float32)[:, None]
            q = torch.where(s_eff > 0, torch.clamp(torch.round(g / torch.clamp(s_eff, min=1e-12)), -127, 127), torch.zeros_like(g)).to(torch.int8)
            q_parts.append(q.cpu().numpy())
            sc_parts.append(s_f16.cpu().numpy())
    return np.concatenate(q_parts).tobytes() + np.concatenate(sc_parts).tobytes()


def classify_tensor(name: str, shape: Tuple[int, ...], profile: str) -> Tuple[MgtmDtype, MgtmLocation, MgtmTensorRole, int] | None:
    if name.startswith("model.visual.") or name.startswith("mtp."):
        return None
    layer_idx = -1
    if name.startswith("model.language_model.layers."):
        layer_idx = int(name.split(".")[3])
    if name == "model.language_model.embed_tokens.weight":
        return (MgtmDtype.Q8_0, MgtmLocation.HOST_PINNED, MgtmTensorRole.EMBED_TOKENS, -1)
    if name == "lm_head.weight":
        return (MgtmDtype.Q3_DP4A, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.LM_HEAD, -1)
    if len(shape) == 2 and shape[0] >= 1024 and (shape[1] % 128 == 0):
        if profile == "q4m-rco" and ".self_attn." in name:
            return (MgtmDtype.Q4_DP4A, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.BODY, layer_idx)
        return (MgtmDtype.Q3_DP4A, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.BODY, layer_idx)
    if name.endswith(("A_log", "dt_bias", "linear_attn.norm.weight")):
        return (MgtmDtype.FP32, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.SSM_PARAM, layer_idx)
    return (MgtmDtype.FP16, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.NORM_OR_BIAS, layer_idx)


def build_calib_tokens(model_dir: Path, seq_len: int = 48) -> np.ndarray:
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    texts = [
        "The capital of France is Paris, and it is also the largest city in France. Science, mathematics, and engineering rely on precise reasoning and clear explanations.",
        "こんにちは！私はAIアシスタントのQwen3.5です。日本の首都は東京で、技術や文化、経済の中心地として世界中で広く知られています。自己紹介を短くお願いします。",
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot]) + [pivot] + quicksort([x for x in arr if x > pivot])\n",
        "<|im_start|>user\n量子化とニューラルネットワークの高速化について、初心者にも分かりやすく説明してください。<|im_end|>\n<|im_start|>assistant\n量子化とは、モデルの重みを少ないビット数で表現し、メモリ消費と計算時間を大幅に削減する技術です。",
    ]
    seqs = []
    for txt in texts:
        ids = tok.encode(txt).ids
        while len(ids) < seq_len:
            ids = ids + ids
        seqs.append(ids[:seq_len])
    return np.array(seqs, dtype=np.int64)  # [4, seq_len]


@torch.no_grad()
def quantize_lm_head_rco_chunked(
    model_dir: Path,
    entry: dict,
    h_diag: torch.Tensor,
    Hinv_u: torch.Tensor,
    bits: int,
    device: torch.device,
) -> bytes:
    """Chunked GSQ-RCO for lm_head [248320, 4096] (fits in < 600 MB VRAM)."""
    rows, cols = entry["shape"]
    elem_b = 2 if entry["st_dtype"] in ("BF16", "F16") else 4
    chunk = 16384
    Z = float((1 << bits) - 1)
    G = 128
    n_groups = cols // G
    ql_parts, qh_parts, sc_parts = [], [], []

    with open(model_dir / entry["shard"], "rb") as fin:
        fin.seek(entry["src_off"])
        for r0 in range(0, rows, chunk):
            rc = min(chunk, rows - r0)
            raw = fin.read(rc * cols * elem_b)
            if entry["st_dtype"] == "BF16":
                arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(rc, cols)
            else:
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(rc, cols)
            W = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
            Q_all = torch.empty((rc, cols), dtype=torch.uint8, device=device)
            S_all = torch.empty((rc, n_groups), dtype=torch.float16, device=device)

            for g in range(n_groups):
                j0 = g * G
                j1 = j0 + G
                W_blk = W[:, j0:j1].clone()
                H_blk = Hinv_u[j0:j1, j0:j1]
                s_f16 = fit_group_scale_weighted(W_blk, h_diag[j0:j1], Z)
                S_all[:, g] = s_f16
                s_eff = torch.clamp(s_f16.to(torch.float32), min=1e-12)
                Err_blk = torch.empty_like(W_blk)
                for j in range(G):
                    w_col = W_blk[:, j]
                    q_col = torch.clamp(torch.round((w_col / s_eff + Z) * 0.5), 0.0, Z)
                    wh_col = s_eff * (2.0 * q_col - Z)
                    Q_all[:, j0 + j] = q_col.to(torch.uint8)
                    err = (w_col - wh_col) / H_blk[j, j]
                    Err_blk[:, j] = err
                    if j + 1 < G:
                        W_blk[:, j + 1:] -= err.unsqueeze(1) * H_blk[j, j + 1:].unsqueeze(0)
                if j1 < cols:
                    W[:, j1:] -= Err_blk @ Hinv_u[j0:j1, j1:]

            q16 = Q_all.to(torch.int32).reshape(-1, 4, 4)
            ql = torch.zeros(q16.shape[0], dtype=torch.int32, device=device)
            qh = torch.zeros(q16.shape[0], dtype=torch.int32, device=device)
            for sub in range(4):
                for lane in range(4):
                    v = q16[:, sub, lane]
                    ql |= (v & 0x3) << (lane * 8 + sub * 2)
                    qh |= ((v >> 2) & 0x1) << (sub * 4 + lane)
            ql_parts.append(ql.cpu().numpy().view(np.uint32))
            qh_parts.append(qh.to(torch.int16).cpu().numpy().view(np.uint16))
            sc_parts.append(S_all.reshape(-1).cpu().numpy())
            del W, Q_all, S_all
            torch.cuda.empty_cache()

    return (
        np.concatenate(ql_parts).tobytes()
        + np.concatenate(qh_parts).tobytes()
        + np.concatenate(sc_parts).tobytes()
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path(r"E:\LLM\models\qwen3.5-9b"))
    ap.add_argument("--output", type=Path, default=Path(r"E:\LLM\models\qwen3.5-9b-magatama-q3-rco.mgtm"))
    ap.add_argument("--profile", choices=["q3-rco", "q4m-rco"], default="q3-rco")
    ap.add_argument("--seq-len", type=int, default=48)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.model_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
        wm: Dict[str, str] = json.load(f)["weight_map"]

    shards = sorted(set(wm.values()))
    plan_by_name: Dict[str, dict] = {}
    plan: List[dict] = []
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
            rec = {
                "name": k, "shard": sh, "st_dtype": info["dtype"],
                "src_off": base + off0, "src_len": off1 - off0,
                "dtype": dt, "shape": shape, "location": loc, "role": role,
                "layer_index": lidx, "data_bytes": nbytes, "padded_bytes": align_up(nbytes),
            }
            plan.append(rec)
            plan_by_name[k] = rec

    vram_items = sorted([p for p in plan if p["location"] == MgtmLocation.DEVICE_VRAM], key=lambda x: x["name"])
    host_items = sorted([p for p in plan if p["location"] == MgtmLocation.HOST_PINNED], key=lambda x: x["name"])
    ordered = vram_items + host_items

    meta = {
        "model_name": "Qwen/Qwen3.5-9B",
        "quant_profile": f"GSQ_RCO_{args.profile.upper()}",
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
    host_offset = align_up(cursor)
    cursor = host_offset
    for p in host_items:
        p["data_offset"] = cursor
        cursor += p["padded_bytes"]
    host_size = cursor - host_offset
    file_size = cursor

    print(
        f"[PLAN] profile={args.profile} tensors={len(ordered)} | "
        f"VRAM={vram_size/1048576:.2f} MiB | HOST={host_size/1048576:.2f} MiB | "
        f"TOTAL={file_size/1073741824:.3f} GiB | device={device}",
        flush=True,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    calib_ids = build_calib_tokens(args.model_dir, args.seq_len)  # [4, L]
    S, L = calib_ids.shape

    def write_rec(fout, rec: dict, payload: bytes) -> None:
        assert len(payload) == rec["data_bytes"], f"{rec['name']}: {len(payload)} != {rec['data_bytes']}"
        rec["sha256"] = hashlib.sha256(payload).digest()
        fout.seek(rec["data_offset"])
        fout.write(payload)
        pad = rec["padded_bytes"] - rec["data_bytes"]
        if pad:
            fout.write(b"\x00" * pad)

    with open(args.output, "wb") as fout:
        fout.truncate(file_size)

        # 1. Embed tokens (Q8_0) + extract calibration hidden states [S, L, 4096]
        emb_rec = plan_by_name["model.language_model.embed_tokens.weight"]
        print("  [embed] packing Q8_0 + loading calibration embeddings...", flush=True)
        write_rec(fout, emb_rec, pack_q8_0_embed(args.model_dir, emb_rec, device))
        hidden_dim = emb_rec["shape"][1]
        elem_b = 2 if emb_rec["st_dtype"] in ("BF16", "F16") else 4
        x_np = np.zeros((S, L, hidden_dim), dtype=np.float32)
        with open(args.model_dir / emb_rec["shard"], "rb") as fin:
            for si in range(S):
                for ti in range(L):
                    tid = int(calib_ids[si, ti])
                    fin.seek(emb_rec["src_off"] + tid * hidden_dim * elem_b)
                    raw = fin.read(hidden_dim * elem_b)
                    if emb_rec["st_dtype"] == "BF16":
                        x_np[si, ti] = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
                    else:
                        x_np[si, ti] = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        X_hidden = torch.from_numpy(x_np).to(device=device, dtype=torch.float32)

        def load_t(name: str) -> torch.Tensor:
            return torch.from_numpy(load_tensor_f32(args.model_dir, plan_by_name[name])).to(device=device, dtype=torch.float32)

        def save_fp(name: str, t: torch.Tensor) -> None:
            rec = plan_by_name[name]
            arr = t.cpu().numpy().astype(np.float32 if rec["dtype"] == MgtmDtype.FP32 else np.float16)
            write_rec(fout, rec, arr.tobytes())

        def quant_and_save(name: str, h_diag: torch.Tensor, Hinv_u: torch.Tensor, return_dequant: bool = True) -> torch.Tensor:
            rec = plan_by_name[name]
            bits = 4 if rec["dtype"] == MgtmDtype.Q4_DP4A else 3
            W = load_t(name)
            payload, W_hat = gsq_rco_quantize_matrix(W, h_diag, Hinv_u, bits=bits, group_size=128, return_dequant=return_dequant)
            write_rec(fout, rec, payload)
            del W
            return W_hat

        # 2. Stream layers 0..31 sequentially
        for l in range(32):
            tl = time.perf_counter()
            pfx = f"model.language_model.layers.{l}"
            in_ln = load_t(f"{pfx}.input_layernorm.weight")
            post_ln = load_t(f"{pfx}.post_attention_layernorm.weight")
            save_fp(f"{pfx}.input_layernorm.weight", in_ln)
            save_fp(f"{pfx}.post_attention_layernorm.weight", post_ln)

            X_n1 = gemma_rmsnorm(X_hidden, in_ln)
            h_d1, Hinv1 = build_hessian_inv(X_n1.reshape(-1, 4096))

            is_full = ((l + 1) % 4 == 0)
            if not is_full:
                W_qkv = quant_and_save(f"{pfx}.linear_attn.in_proj_qkv.weight", h_d1, Hinv1)
                W_z = quant_and_save(f"{pfx}.linear_attn.in_proj_z.weight", h_d1, Hinv1)
                W_a = load_t(f"{pfx}.linear_attn.in_proj_a.weight")
                W_b = load_t(f"{pfx}.linear_attn.in_proj_b.weight")
                conv_w = load_t(f"{pfx}.linear_attn.conv1d.weight")
                A_log = load_t(f"{pfx}.linear_attn.A_log")
                dt_bias = load_t(f"{pfx}.linear_attn.dt_bias")
                lin_norm = load_t(f"{pfx}.linear_attn.norm.weight")
                for nm, tt in [
                    (f"{pfx}.linear_attn.in_proj_a.weight", W_a),
                    (f"{pfx}.linear_attn.in_proj_b.weight", W_b),
                    (f"{pfx}.linear_attn.conv1d.weight", conv_w),
                    (f"{pfx}.linear_attn.A_log", A_log),
                    (f"{pfx}.linear_attn.dt_bias", dt_bias),
                    (f"{pfx}.linear_attn.norm.weight", lin_norm),
                ]:
                    save_fp(nm, tt)
                qkv = F.linear(X_n1, W_qkv)
                z = F.linear(X_n1, W_z)
                a = F.linear(X_n1, W_a)
                b = F.linear(X_n1, W_b)
                del W_qkv, W_z, W_a, W_b, h_d1, Hinv1
                attn_out = deltanet_core(qkv, z, a, b, conv_w, A_log, dt_bias, lin_norm)
                del qkv, z, a, b, conv_w, A_log, dt_bias, lin_norm
                h_do, Hinvo = build_hessian_inv(attn_out.reshape(-1, 4096))
                W_out = quant_and_save(f"{pfx}.linear_attn.out_proj.weight", h_do, Hinvo)
                proj = F.linear(attn_out, W_out)
                del attn_out, W_out, h_do, Hinvo
            else:
                W_q = quant_and_save(f"{pfx}.self_attn.q_proj.weight", h_d1, Hinv1)
                W_k = quant_and_save(f"{pfx}.self_attn.k_proj.weight", h_d1, Hinv1)
                W_v = quant_and_save(f"{pfx}.self_attn.v_proj.weight", h_d1, Hinv1)
                q_norm = load_t(f"{pfx}.self_attn.q_norm.weight")
                k_norm = load_t(f"{pfx}.self_attn.k_norm.weight")
                save_fp(f"{pfx}.self_attn.q_norm.weight", q_norm)
                save_fp(f"{pfx}.self_attn.k_norm.weight", k_norm)
                qg = F.linear(X_n1, W_q)
                kv_k = F.linear(X_n1, W_k)
                kv_v = F.linear(X_n1, W_v)
                del W_q, W_k, W_v, h_d1, Hinv1
                attn_out = full_attn_core(qg, kv_k, kv_v, q_norm, k_norm)
                del qg, kv_k, kv_v, q_norm, k_norm
                h_do, Hinvo = build_hessian_inv(attn_out.reshape(-1, 4096))
                W_o = quant_and_save(f"{pfx}.self_attn.o_proj.weight", h_do, Hinvo)
                proj = F.linear(attn_out, W_o)
                del attn_out, W_o, h_do, Hinvo

            X_mid = X_hidden + proj
            del X_n1, proj
            X_n2 = gemma_rmsnorm(X_mid, post_ln)
            h_d2, Hinv2 = build_hessian_inv(X_n2.reshape(-1, 4096))
            W_gate = quant_and_save(f"{pfx}.mlp.gate_proj.weight", h_d2, Hinv2)
            W_up = quant_and_save(f"{pfx}.mlp.up_proj.weight", h_d2, Hinv2)
            X_swi = F.silu(F.linear(X_n2, W_gate)) * F.linear(X_n2, W_up)
            del X_n2, W_gate, W_up, h_d2, Hinv2
            torch.cuda.empty_cache()

            h_dn, Hinv_dn = build_hessian_inv(X_swi.reshape(-1, 12288))
            W_dn = quant_and_save(f"{pfx}.mlp.down_proj.weight", h_dn, Hinv_dn)
            X_hidden = X_mid + F.linear(X_swi, W_dn)
            del X_mid, X_swi, W_dn, h_dn, Hinv_dn, in_ln, post_ln
            torch.cuda.empty_cache()
            print(f"  [layer {l:02d}/31] GSQ-RCO done in {time.perf_counter()-tl:.1f}s (total {time.perf_counter()-t0:.1f}s)", flush=True)

        # 3. Final norm + chunked lm_head GSQ-RCO
        final_norm = load_t("model.language_model.norm.weight")
        save_fp("model.language_model.norm.weight", final_norm)
        X_fin = gemma_rmsnorm(X_hidden, final_norm)
        h_fin, Hinv_fin = build_hessian_inv(X_fin.reshape(-1, 4096))
        lm_rec = plan_by_name["lm_head.weight"]
        print("  [lm_head] running chunked GSQ-RCO...", flush=True)
        lm_payload = quantize_lm_head_rco_chunked(args.model_dir, lm_rec, h_fin, Hinv_fin, bits=3, device=device)
        write_rec(fout, lm_rec, lm_payload)
        del X_hidden, X_fin, final_norm, h_fin, Hinv_fin
        torch.cuda.empty_cache()

        # Verify all planned tensors were written
        missing = [p["name"] for p in ordered if "sha256" not in p]
        assert not missing, f"Missing tensors: {missing[:5]}"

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
        fout.seek(meta_offset)
        fout.write(meta_bytes)
        fout.seek(dir_offset)
        fout.write(dir_bytes)
        fout.seek(str_offset)
        fout.write(strtab)

    # Full-file SHA-256 (with file_sha256 field zeroed)
    h_file = hashlib.sha256()
    with open(args.output, "rb") as f:
        while True:
            buf = f.read(16 * 1024 * 1024)
            if not buf:
                break
            h_file.update(buf)
    file_sha256 = h_file.digest()
    hdr_final = HEADER_STRUCT.pack(
        MGTM_MAGIC, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, int(flags),
        len(ordered), file_size,
        meta_offset, len(meta_bytes),
        dir_offset, dir_size,
        str_offset, len(strtab),
        vram_offset, vram_size,
        host_offset, host_size,
        header_meta_sha256, file_sha256, b"\x00" * 80,
    )
    with open(args.output, "r+b") as f:
        f.seek(0)
        f.write(hdr_final)

    print(f"[DONE] Saved {args.output} in {time.perf_counter()-t0:.1f}s (sha256={file_sha256.hex()[:16]}...)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
