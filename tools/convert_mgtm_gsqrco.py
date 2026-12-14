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

from mgtm_convert_common import (
    classify_tensor_profile,
    compute_file_sha256_streaming,
    load_tensor_f32,
    pack_q8_0_gpu,
    parse_model_config,
    raw_to_f32_np,
    read_st_header,
)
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


@torch.no_grad()
def pack_q4_from_qs(q: torch.Tensor, scales_f16: torch.Tensor) -> bytes:
    q16 = q.to(torch.int32).reshape(-1, 4, 4)
    b0 = ((q16[:, 0, :] & 0xF) | ((q16[:, 1, :] & 0xF) << 4)).to(torch.uint8)
    b1 = ((q16[:, 2, :] & 0xF) | ((q16[:, 3, :] & 0xF) << 4)).to(torch.uint8)
    packed = torch.cat([b0, b1], dim=1).contiguous().cpu().numpy()
    return packed.tobytes() + scales_f16.reshape(-1).cpu().numpy().tobytes()


@torch.no_grad()
def pack_q3_from_qs(q: torch.Tensor, scales_f16: torch.Tensor) -> bytes:
    q16 = q.to(torch.int32).reshape(-1, 4, 4)
    ql_bytes = (
        (q16[:, 0, :] & 0x3)
        | ((q16[:, 1, :] & 0x3) << 2)
        | ((q16[:, 2, :] & 0x3) << 4)
        | ((q16[:, 3, :] & 0x3) << 6)
    ).to(torch.uint8)
    hi_shifts = torch.arange(16, device=q.device, dtype=torch.int32)
    qh = (((q16 >> 2) & 0x1).reshape(-1, 16) << hi_shifts).sum(dim=1, dtype=torch.int32)
    return (
        ql_bytes.contiguous().cpu().numpy().tobytes()
        + qh.to(torch.int16).cpu().numpy().view(np.uint16).tobytes()
        + scales_f16.reshape(-1).cpu().numpy().tobytes()
    )


@torch.no_grad()
def pack_q2_from_qs(q: torch.Tensor, scales_f16: torch.Tensor) -> bytes:
    q16 = q.to(torch.int32).reshape(-1, 4, 4)
    ql_bytes = (
        (q16[:, 0, :] & 0x3)
        | ((q16[:, 1, :] & 0x3) << 2)
        | ((q16[:, 2, :] & 0x3) << 4)
        | ((q16[:, 3, :] & 0x3) << 6)
    ).to(torch.uint8)
    return (
        ql_bytes.contiguous().cpu().numpy().tobytes()
        + scales_f16.reshape(-1).cpu().numpy().tobytes()
    )


@torch.no_grad()
def build_hessian_inv(X_2d: torch.Tensor, damp_ratio: float = 0.01) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute H = (X^T X)/T + damp*I, its Cholesky L, and upper Cholesky inverse H_inv_upper on GPU."""
    # Channels with variance <= DEAD_DIAG_EPS carry negligible calibration signal; pin diag=1.0 for conditioning
    DEAD_DIAG_EPS = 1e-7
    T, K = X_2d.shape
    H = (X_2d.T @ X_2d) / float(max(1, T))
    h_diag = torch.diagonal(H).clamp(min=1e-8).clone()
    dead = h_diag <= DEAD_DIAG_EPS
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
            del Hinv
            return h_diag, Hinv_u, L
        except RuntimeError:
            H[idx, idx] += damp * scale
    import warnings
    warnings.warn(
        f"build_hessian_inv: Cholesky failed after damping escalation (K={K}, T={T}, damp={damp:.3e}); falling back to identity",
        RuntimeWarning,
        stacklevel=2,
    )
    I = torch.eye(K, device=X_2d.device, dtype=torch.float32)
    return h_diag, I, I


@torch.no_grad()
def apply_qep_correction(
    W: torch.Tensor,
    Xq_2d: torch.Tensor,
    Xfp_2d: torch.Tensor,
    L_chol: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Fujitsu OneCompression QEP (NeurIPS 2025): W_adj = W + alpha * ((W @ dX^T) @ Xq / T) @ H^{-1}."""
    if alpha <= 0.0:
        return W
    dX = Xfp_2d - Xq_2d
    if float(dX.abs().max().item()) < 1e-7:
        return W
    T = float(max(1, Xq_2d.shape[0]))
    # [N, T] @ [T, K] -> [N, K], solved via Cholesky L without materializing KxK Hinv
    rhs = ((W @ dX.T) @ Xq_2d) * (alpha / T)
    delta_W = torch.cholesky_solve(rhs.T, L_chol).T
    return W + delta_W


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
        inv_s_eff = 1.0 / s_eff
        inv_d = 1.0 / torch.clamp(torch.diagonal(H_blk), min=1e-12)
        Err_blk = torch.empty_like(W_blk)
        Q_blk = torch.empty((N, group_size), dtype=torch.uint8, device=W.device)

        for j in range(group_size):
            w_col = W_blk[:, j]
            q_col = torch.clamp(torch.round((w_col * inv_s_eff + Z) * 0.5), 0.0, Z)
            wh_col = s_eff * (2.0 * q_col - Z)
            Q_blk[:, j] = q_col.to(torch.uint8)
            if return_dequant:
                W_hat[:, j0 + j] = wh_col
            err = (w_col - wh_col) * inv_d[j]
            Err_blk[:, j] = err
            if j + 1 < group_size:
                W_blk[:, j + 1:].addr_(err, H_blk[j, j + 1:], alpha=-1.0)
        Q_all[:, j0:j1] = Q_blk

        if j1 < K:
            W[:, j1:].addmm_(Err_blk, Hinv_u[j0:j1, j1:], beta=1.0, alpha=-1.0)

    if bits == 4:
        payload = pack_q4_from_qs(Q_all, S_all)
    elif bits == 3:
        payload = pack_q3_from_qs(Q_all, S_all)
    elif bits == 2:
        payload = pack_q2_from_qs(Q_all, S_all)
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
    with open(model_dir / entry["shard"], "rb") as fin:
        return pack_q8_0_gpu(fin, entry["src_off"], entry["st_dtype"], entry["shape"], device)


def classify_tensor(name: str, shape: Tuple[int, ...], profile: str) -> Tuple[MgtmDtype, MgtmLocation, MgtmTensorRole, int] | None:
    return classify_tensor_profile(name, shape, profile)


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
    st_dtype = entry["st_dtype"]
    if st_dtype in ("BF16", "F16"):
        elem_b = 2
    elif st_dtype == "F32":
        elem_b = 4
    else:
        raise ValueError(f"Unsupported lm_head safetensors dtype: {st_dtype}")
    chunk = 16384
    Z = float((1 << bits) - 1)
    G = 64 if bits == 2 else 128
    n_groups = cols // G
    ql_parts, qh_parts, sc_parts = [], [], []

    with open(model_dir / entry["shard"], "rb") as fin:
        fin.seek(entry["src_off"])
        for r0 in range(0, rows, chunk):
            rc = min(chunk, rows - r0)
            raw = fin.read(rc * cols * elem_b)
            arr = raw_to_f32_np(raw, st_dtype, (rc, cols))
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
                inv_s_eff = 1.0 / s_eff
                inv_d = 1.0 / torch.clamp(torch.diagonal(H_blk), min=1e-12)
                Err_blk = torch.empty_like(W_blk)
                Q_blk = torch.empty((rc, G), dtype=torch.uint8, device=device)
                for j in range(G):
                    w_col = W_blk[:, j]
                    q_col = torch.clamp(torch.round((w_col * inv_s_eff + Z) * 0.5), 0.0, Z)
                    wh_col = s_eff * (2.0 * q_col - Z)
                    Q_blk[:, j] = q_col.to(torch.uint8)
                    err = (w_col - wh_col) * inv_d[j]
                    Err_blk[:, j] = err
                    if j + 1 < G:
                        W_blk[:, j + 1:].addr_(err, H_blk[j, j + 1:], alpha=-1.0)
                Q_all[:, j0:j1] = Q_blk
                if j1 < cols:
                    W[:, j1:].addmm_(Err_blk, Hinv_u[j0:j1, j1:], beta=1.0, alpha=-1.0)

            if bits == 4:
                q8 = Q_all.to(torch.int32).reshape(-1, 2, 4)
                q4_bytes = ((q8[:, 0, :] & 0xF) | ((q8[:, 1, :] & 0xF) << 4)).to(torch.uint8)
                ql_parts.append(q4_bytes.contiguous().cpu().numpy())
            else:
                q16 = Q_all.to(torch.int32).reshape(-1, 4, 4)
                ql_bytes = (
                    (q16[:, 0, :] & 0x3)
                    | ((q16[:, 1, :] & 0x3) << 2)
                    | ((q16[:, 2, :] & 0x3) << 4)
                    | ((q16[:, 3, :] & 0x3) << 6)
                ).to(torch.uint8)
                ql_parts.append(ql_bytes.contiguous().cpu().numpy())
                if bits == 3:
                    hi_shifts = torch.arange(16, device=device, dtype=torch.int32)
                    qh = (((q16 >> 2) & 0x1).reshape(-1, 16) << hi_shifts).sum(dim=1, dtype=torch.int32)
                    qh_parts.append(qh.to(torch.int16).cpu().numpy().view(np.uint16))
            sc_parts.append(S_all.reshape(-1).cpu().numpy())
            del W, Q_all, S_all
            torch.cuda.empty_cache()

    if bits == 3:
        return (
            np.concatenate(ql_parts).tobytes()
            + np.concatenate(qh_parts).tobytes()
            + np.concatenate(sc_parts).tobytes()
        )
    return (
        np.concatenate(ql_parts).tobytes()
        + np.concatenate(sc_parts).tobytes()
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path(r"E:\LLM\models\qwen3.5-9b"))
    ap.add_argument("--output", type=Path, default=Path(r"E:\LLM\models\qwen3.5-9b-magatama-q3-rco.mgtm"))
    ap.add_argument("--profile", choices=["q3-rco", "q4m-rco", "qep-q2m", "qep-q2", "qep-q2-all"], default="q3-rco")
    ap.add_argument("--seq-len", type=int, default=48)
    ap.add_argument("--qep-alpha", type=float, default=-1.0, help="QEP error-propagation alpha (default: 0.5 for qep-q2*, 0.0 otherwise)")
    ap.add_argument("--model-name", type=str, default=None, help="Override model_name written into metadata JSON")
    args = ap.parse_args()
    qep_alpha = args.qep_alpha if args.qep_alpha >= 0.0 else (0.5 if args.profile.startswith("qep-q2") else 0.0)

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = parse_model_config(args.model_dir)
    num_layers = model_cfg["num_hidden_layers"]
    hidden_size = model_cfg["hidden_size"]
    intermediate_size = model_cfg["intermediate_size"]
    full_attn_layers = model_cfg["full_attention_layers"]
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

    # Detect tensor prefix ("model.language_model" for VL-packaged Qwen3.5 vs "model" for text-only checkpoints)
    if "model.language_model.embed_tokens.weight" in plan_by_name:
        model_pfx = "model.language_model"
    elif "model.embed_tokens.weight" in plan_by_name:
        model_pfx = "model"
    else:
        raise KeyError("Could not find embed_tokens.weight under 'model.language_model.' or 'model.'")

    # Tied embeddings support (e.g. Qwen3.5-4B, DR-Tulu2-4B): synthesize lm_head.weight from embed_tokens.weight
    tied_lm_head = False
    if "lm_head.weight" not in plan_by_name:
        emb_src = plan_by_name[f"{model_pfx}.embed_tokens.weight"]
        cls = classify_tensor("lm_head.weight", emb_src["shape"], args.profile)
        assert cls is not None
        dt, loc, role, lidx = cls
        nbytes = calc_tensor_bytes(dt, emb_src["shape"])
        lm_rec = {
            "name": "lm_head.weight", "shard": emb_src["shard"], "st_dtype": emb_src["st_dtype"],
            "src_off": emb_src["src_off"], "src_len": emb_src["src_len"],
            "dtype": dt, "shape": emb_src["shape"], "location": loc, "role": role,
            "layer_index": lidx, "data_bytes": nbytes, "padded_bytes": align_up(nbytes),
        }
        plan.append(lm_rec)
        plan_by_name["lm_head.weight"] = lm_rec
        tied_lm_head = True
        print(f"[PLAN] tie_word_embeddings=True: synthesizing lm_head.weight ({dt.name}) from {emb_src['name']}", flush=True)

    vram_items = sorted([p for p in plan if p["location"] == MgtmLocation.DEVICE_VRAM], key=lambda x: x["name"])
    host_items = sorted([p for p in plan if p["location"] == MgtmLocation.HOST_PINNED], key=lambda x: x["name"])
    ordered = vram_items + host_items

    meta = {
        "model_name": args.model_name or model_cfg["model_name"],
        "quant_profile": f"AWM_RCO_{args.profile.upper()}",
        "calibration_method": "AWM-RCO (Activation-Weighted Clipped Scale + Blocked Cholesky Compensation)",
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "tie_word_embeddings": tied_lm_head or model_cfg.get("tie_word_embeddings", False),
        "max_ctx_supported": model_cfg["max_ctx_supported"],
        "eos_token_ids": model_cfg["eos_token_ids"],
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

        # 1. Embed tokens (Q8_0) + extract calibration hidden states [S, L, hidden_size]
        emb_rec = plan_by_name[f"{model_pfx}.embed_tokens.weight"]
        print("  [embed] packing Q8_0 + loading calibration embeddings...", flush=True)
        write_rec(fout, emb_rec, pack_q8_0_embed(args.model_dir, emb_rec, device))
        hidden_dim = emb_rec["shape"][1]
        st_dt = emb_rec["st_dtype"]
        mm_dtype = np.uint16 if st_dt == "BF16" else (np.float16 if st_dt == "F16" else np.float32)
        emb_mm = np.memmap(
            args.model_dir / emb_rec["shard"],
            mode="r",
            offset=emb_rec["src_off"],
            shape=tuple(emb_rec["shape"]),
            dtype=mm_dtype,
        )
        raw_sel = np.asarray(emb_mm[calib_ids])
        del emb_mm
        if st_dt == "BF16":
            x_np = (raw_sel.astype(np.uint32) << 16).view(np.float32)
        else:
            x_np = raw_sel.astype(np.float32, copy=False)
        X_hidden = torch.from_numpy(x_np).to(device=device, dtype=torch.float32)
        X_hidden_fp = X_hidden.clone() if qep_alpha > 0.0 else None

        def load_t(name: str) -> torch.Tensor:
            return torch.from_numpy(load_tensor_f32(args.model_dir, plan_by_name[name])).to(device=device, dtype=torch.float32)

        def save_fp(name: str, t: torch.Tensor) -> None:
            rec = plan_by_name[name]
            arr = t.cpu().numpy().astype(np.float32 if rec["dtype"] == MgtmDtype.FP32 else np.float16)
            write_rec(fout, rec, arr.tobytes())

        def quant_and_project(
            name: str,
            Xq: torch.Tensor,
            Xfp: torch.Tensor | None,
            h_diag: torch.Tensor,
            Hinv_u: torch.Tensor,
            L_chol: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor | None]:
            rec = plan_by_name[name]
            dt = rec["dtype"]
            bits = 4 if dt == MgtmDtype.Q4_DP4A else (2 if dt == MgtmDtype.Q2_DP4A else 3)
            gsz = dtype_group_size(dt)
            W = load_t(name)
            Y_fp = F.linear(Xfp, W) if Xfp is not None else None
            if Xfp is not None and qep_alpha > 0.0:
                W_target = apply_qep_correction(W, Xq.reshape(-1, W.shape[1]), Xfp.reshape(-1, W.shape[1]), L_chol, qep_alpha)
                del W
            else:
                W_target = W
            payload, W_hat = gsq_rco_quantize_matrix(W_target, h_diag, Hinv_u, bits=bits, group_size=gsz, return_dequant=True)
            write_rec(fout, rec, payload)
            Y_q = F.linear(Xq, W_hat)
            del W_target, W_hat
            return Y_q, Y_fp

        # 2. Stream layers 0..num_layers-1 sequentially (derived from config.json)
        for l in range(num_layers):
            tl = time.perf_counter()
            pfx = f"{model_pfx}.layers.{l}"
            if f"{pfx}.input_layernorm.weight" not in plan_by_name:
                raise KeyError(f"Expected layer {l} tensor {pfx}.input_layernorm.weight missing from safetensors index (config num_hidden_layers={num_layers})")
            in_ln = load_t(f"{pfx}.input_layernorm.weight")
            post_ln = load_t(f"{pfx}.post_attention_layernorm.weight")
            save_fp(f"{pfx}.input_layernorm.weight", in_ln)
            save_fp(f"{pfx}.post_attention_layernorm.weight", post_ln)

            X_n1 = gemma_rmsnorm(X_hidden, in_ln)
            X_n1_fp = gemma_rmsnorm(X_hidden_fp, in_ln) if X_hidden_fp is not None else None
            h_d1, Hinv1, L1 = build_hessian_inv(X_n1.reshape(-1, hidden_size))

            is_full = (l in full_attn_layers)
            if not is_full:
                qkv, qkv_fp = quant_and_project(f"{pfx}.linear_attn.in_proj_qkv.weight", X_n1, X_n1_fp, h_d1, Hinv1, L1)
                z, z_fp = quant_and_project(f"{pfx}.linear_attn.in_proj_z.weight", X_n1, X_n1_fp, h_d1, Hinv1, L1)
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
                a = F.linear(X_n1, W_a)
                b = F.linear(X_n1, W_b)
                attn_out = deltanet_core(qkv, z, a, b, conv_w, A_log, dt_bias, lin_norm)
                del qkv, z, a, b, h_d1, Hinv1, L1
                if X_n1_fp is not None:
                    a_fp = F.linear(X_n1_fp, W_a)
                    b_fp = F.linear(X_n1_fp, W_b)
                    attn_out_fp = deltanet_core(qkv_fp, z_fp, a_fp, b_fp, conv_w, A_log, dt_bias, lin_norm)
                    del qkv_fp, z_fp, a_fp, b_fp
                else:
                    attn_out_fp = None
                del W_a, W_b, conv_w, A_log, dt_bias, lin_norm
                h_do, Hinvo, Lo = build_hessian_inv(attn_out.reshape(-1, 4096))
                proj, proj_fp = quant_and_project(f"{pfx}.linear_attn.out_proj.weight", attn_out, attn_out_fp, h_do, Hinvo, Lo)
                del attn_out, attn_out_fp, h_do, Hinvo, Lo
            else:
                qg, qg_fp = quant_and_project(f"{pfx}.self_attn.q_proj.weight", X_n1, X_n1_fp, h_d1, Hinv1, L1)
                kv_k, kv_k_fp = quant_and_project(f"{pfx}.self_attn.k_proj.weight", X_n1, X_n1_fp, h_d1, Hinv1, L1)
                kv_v, kv_v_fp = quant_and_project(f"{pfx}.self_attn.v_proj.weight", X_n1, X_n1_fp, h_d1, Hinv1, L1)
                q_norm = load_t(f"{pfx}.self_attn.q_norm.weight")
                k_norm = load_t(f"{pfx}.self_attn.k_norm.weight")
                save_fp(f"{pfx}.self_attn.q_norm.weight", q_norm)
                save_fp(f"{pfx}.self_attn.k_norm.weight", k_norm)
                del h_d1, Hinv1, L1
                attn_out = full_attn_core(qg, kv_k, kv_v, q_norm, k_norm)
                del qg, kv_k, kv_v
                if X_n1_fp is not None:
                    attn_out_fp = full_attn_core(qg_fp, kv_k_fp, kv_v_fp, q_norm, k_norm)
                    del qg_fp, kv_k_fp, kv_v_fp
                else:
                    attn_out_fp = None
                del q_norm, k_norm
                h_do, Hinvo, Lo = build_hessian_inv(attn_out.reshape(-1, 4096))
                proj, proj_fp = quant_and_project(f"{pfx}.self_attn.o_proj.weight", attn_out, attn_out_fp, h_do, Hinvo, Lo)
                del attn_out, attn_out_fp, h_do, Hinvo, Lo

            X_mid = X_hidden + proj
            X_mid_fp = (X_hidden_fp + proj_fp) if X_hidden_fp is not None else None
            del X_n1, X_n1_fp, proj, proj_fp
            X_n2 = gemma_rmsnorm(X_mid, post_ln)
            X_n2_fp = gemma_rmsnorm(X_mid_fp, post_ln) if X_mid_fp is not None else None
            h_d2, Hinv2, L2 = build_hessian_inv(X_n2.reshape(-1, hidden_size))
            g_out, g_out_fp = quant_and_project(f"{pfx}.mlp.gate_proj.weight", X_n2, X_n2_fp, h_d2, Hinv2, L2)
            u_out, u_out_fp = quant_and_project(f"{pfx}.mlp.up_proj.weight", X_n2, X_n2_fp, h_d2, Hinv2, L2)
            X_swi = F.silu(g_out) * u_out
            X_swi_fp = (F.silu(g_out_fp) * u_out_fp) if X_n2_fp is not None else None
            del X_n2, X_n2_fp, g_out, g_out_fp, u_out, u_out_fp, h_d2, Hinv2, L2
            torch.cuda.empty_cache()

            h_dn, Hinv_dn, L_dn = build_hessian_inv(X_swi.reshape(-1, intermediate_size))
            dn_out, dn_out_fp = quant_and_project(f"{pfx}.mlp.down_proj.weight", X_swi, X_swi_fp, h_dn, Hinv_dn, L_dn)
            X_hidden = X_mid + dn_out
            X_hidden_fp = (X_mid_fp + dn_out_fp) if X_mid_fp is not None else None
            del X_mid, X_mid_fp, X_swi, X_swi_fp, dn_out, dn_out_fp, h_dn, Hinv_dn, L_dn, in_ln, post_ln
            torch.cuda.empty_cache()
            qep_tag = f" QEP(a={qep_alpha})" if qep_alpha > 0.0 else ""
            print(f"  [layer {l:02d}/{num_layers-1:02d}] AWM-RCO{qep_tag} done in {time.perf_counter()-tl:.1f}s (total {time.perf_counter()-t0:.1f}s)", flush=True)

        # 3. Final norm + chunked lm_head AWM-RCO
        final_norm = load_t(f"{model_pfx}.norm.weight")
        save_fp(f"{model_pfx}.norm.weight", final_norm)
        X_fin = gemma_rmsnorm(X_hidden, final_norm)
        h_fin, Hinv_fin, _ = build_hessian_inv(X_fin.reshape(-1, hidden_size))
        lm_rec = plan_by_name["lm_head.weight"]
        lm_bits = 4 if lm_rec["dtype"] == MgtmDtype.Q4_DP4A else (2 if lm_rec["dtype"] == MgtmDtype.Q2_DP4A else 3)
        print(f"  [lm_head] running chunked AWM-RCO (Q{lm_bits})...", flush=True)
        lm_payload = quantize_lm_head_rco_chunked(args.model_dir, lm_rec, h_fin, Hinv_fin, bits=lm_bits, device=device)
        write_rec(fout, lm_rec, lm_payload)
        del X_hidden, X_hidden_fp, X_fin, final_norm, h_fin, Hinv_fin
        torch.cuda.empty_cache()

        # Verify all planned tensors were written
        missing = [p["name"] for p in ordered if "sha256" not in p]
        assert not missing, f"Missing tensors: {missing[:5]}"

        flags = (
            MgtmHeaderFlags.HAS_HOST_EMBED
            | MgtmHeaderFlags.VISION_EXCLUDED
            | MgtmHeaderFlags.HAS_TENSOR_SHA256
            | MgtmHeaderFlags.GSQ_RCO_CALIBRATED
        )
        dir_bytes = bytearray()
        for p in ordered:
            shape4 = list(p["shape"]) + [0] * (4 - len(p["shape"]))
            tflags = MgtmTensorFlags.ROW_MAJOR | MgtmTensorFlags.HAS_SHA256
            if p["dtype"] in (MgtmDtype.Q2_DP4A, MgtmDtype.Q3_DP4A, MgtmDtype.Q4_DP4A):
                tflags |= MgtmTensorFlags.GSQ_RCO_APPLIED
            dir_bytes.extend(TENSOR_DESC_STRUCT.pack(
                p["name_offset"], p["name_len"], int(p["dtype"]), len(p["shape"]),
                int(p["location"]), int(p["role"]), dtype_group_size(p["dtype"]),
                int(tflags),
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
    with open(args.output, "rb") as f:
        file_sha256 = compute_file_sha256_streaming(f, file_size)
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
