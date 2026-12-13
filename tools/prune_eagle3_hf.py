#!/usr/bin/env python3
"""Activation-aware structured pruning + closed-form down_proj refit for HF EAGLE-3.

Compresses BLR2/Qwen3.5-9B-Eagle3-ShareGPT (149 MiB Q3, inter=12288, V_d=32000)
down to 65-95 MiB so it fits 100% in 4 GB GTX 1650 VRAM alongside q3-rco
without WDDM paging, while preserving the public checkpoint's generalization.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from train_eagle3_gtx1650_offline import MgtmHostEmbedTable


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def apply_partial_rope(x: torch.Tensor, rotary_dim: int, theta: float) -> torch.Tensor:
    # x: [B, H, T, D]
    B, H, T, D = x.shape
    r = rotary_dim
    half = r // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, r, 2, device=x.device, dtype=torch.float32) / r))
    pos = torch.arange(T, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, half]
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    x_rot = x[..., :r].float()
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    out = torch.cat([y1, y2], dim=-1).to(x.dtype)
    if r < D:
        out = torch.cat([out, x[..., r:]], dim=-1)
    return out


@torch.no_grad()
def calibrate_and_prune_mlp(
    sd: Dict[str, torch.Tensor],
    cfg: dict,
    cache_dir: Path,
    model_path: Path,
    new_inter: int,
    calib_seqs: int,
    ridge_lambda: float,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    t0 = time.perf_counter()
    H = int(cfg["hidden_size"])
    HQ = int(cfg["num_attention_heads"])
    HKV = int(cfg["num_key_value_heads"])
    HD = int(cfg.get("head_dim", H // HQ))
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    rp = cfg.get("rope_parameters") or {}
    prf = float(cfg.get("partial_rotary_factor", rp.get("partial_rotary_factor", 1.0)))
    rotary_dim = int(round(HD * prf))
    rope_theta = float(cfg.get("rope_theta", rp.get("rope_theta", 1e7)))

    # Move weights to GPU in FP16
    w_fc = sd["fc.weight"].to(device=device, dtype=torch.float16)
    w_in = sd["midlayer.input_layernorm.weight"].to(device=device, dtype=torch.float16)
    w_hn = sd["midlayer.hidden_norm.weight"].to(device=device, dtype=torch.float16)
    w_q = sd["midlayer.self_attn.q_proj.weight"].to(device=device, dtype=torch.float16)
    w_k = sd["midlayer.self_attn.k_proj.weight"].to(device=device, dtype=torch.float16)
    w_v = sd["midlayer.self_attn.v_proj.weight"].to(device=device, dtype=torch.float16)
    w_o = sd["midlayer.self_attn.o_proj.weight"].to(device=device, dtype=torch.float16)
    w_pn = sd["midlayer.post_attention_layernorm.weight"].to(device=device, dtype=torch.float16)
    w_gate = sd["midlayer.mlp.gate_proj.weight"].to(device=device, dtype=torch.float16)
    w_up = sd["midlayer.mlp.up_proj.weight"].to(device=device, dtype=torch.float16)
    w_down = sd["midlayer.mlp.down_proj.weight"].to(device=device, dtype=torch.float16)

    old_inter = w_gate.shape[0]
    down_col_norm = w_down.float().norm(dim=0)  # [old_inter]

    embed_tbl = MgtmHostEmbedTable(model_path)
    taps_all = np.load(cache_dir / "taps_fp16.npy", mmap_mode="r")
    ids_all = np.load(cache_dir / "input_ids.npy", mmap_mode="r")
    n_seqs = min(calib_seqs, int(taps_all.shape[0]))
    print(f"[prune] Calibrating MLP ({old_inter} -> {new_inter}) on {n_seqs} seqs (shape={taps_all.shape})...")

    act_sum = torch.zeros(old_inter, device=device, dtype=torch.float64)
    total_toks = 0
    mlp_inputs_cpu = []

    for si in range(n_seqs):
        taps = torch.from_numpy(np.array(taps_all[si, :-1], copy=True)).to(device=device, dtype=torch.float16)
        taps = taps.reshape(taps.shape[0], -1)  # [T, 3*H]
        toks_next = np.array(ids_all[si, 1:], dtype=np.int64)
        emb_np = embed_tbl.lookup(toks_next)
        emb = torch.from_numpy(emb_np).to(device=device, dtype=torch.float16)
        T = taps.shape[0]

        h = F.linear(taps, w_fc)  # [T, H]
        res = h
        qkv_in = torch.cat([rms_norm(emb, w_in, eps), rms_norm(h, w_hn, eps)], dim=-1).unsqueeze(0)  # [1, T, 2H]
        q = F.linear(qkv_in, w_q).view(1, T, HQ, HD).transpose(1, 2)
        k = F.linear(qkv_in, w_k).view(1, T, HKV, HD).transpose(1, 2)
        v = F.linear(qkv_in, w_v).view(1, T, HKV, HD).transpose(1, 2)
        q = apply_partial_rope(q, rotary_dim, rope_theta)
        k = apply_partial_rope(k, rotary_dim, rope_theta)
        # Expand KV heads for GQA
        rep = HQ // HKV
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(T, HQ * HD)
        h = res + F.linear(attn_out, w_o)
        x_mlp = rms_norm(h, w_pn, eps)  # [T, H]

        mid = F.silu(F.linear(x_mlp, w_gate)) * F.linear(x_mlp, w_up)  # [T, old_inter]
        act_sum += mid.float().abs().sum(dim=0).double()
        total_toks += T
        mlp_inputs_cpu.append(x_mlp.cpu())

    embed_tbl.close()
    importance = (act_sum / max(1, total_toks)).float() * down_col_norm
    keep_idx = torch.topk(importance, k=new_inter, largest=True).indices.sort().values
    keep_cpu = keep_idx.cpu()
    print(f"[prune] Selected {new_inter}/{old_inter} neurons from {total_toks} tokens ({time.perf_counter()-t0:.1f}s)")

    # Closed-form Ridge regression refit of down_proj:
    # Minimize || H_kept @ W_down_new^T - Y_full ||_F^2 + lambda * || W_down_new - W_down_kept ||_F^2
    w_gate_new = w_gate[keep_idx]
    w_up_new = w_up[keep_idx]
    w_down_kept = w_down[:, keep_idx].float()  # [H, new_inter]

    if ridge_lambda >= 0.0:
        t_refit = time.perf_counter()
        HtH = torch.zeros((new_inter, new_inter), device=device, dtype=torch.float32)
        HtY = torch.zeros((new_inter, H), device=device, dtype=torch.float32)
        mse_before = 0.0
        y_norm2 = 0.0

        for x_cpu in mlp_inputs_cpu:
            x = x_cpu.to(device=device, dtype=torch.float16)
            mid_full = F.silu(F.linear(x, w_gate)) * F.linear(x, w_up)
            y_full = F.linear(mid_full, w_down).float()  # [T, H]
            mid_kept = mid_full[:, keep_idx].float()     # [T, new_inter]
            y_kept = mid_kept @ w_down_kept.t()
            mse_before += (y_full - y_kept).pow(2).sum().item()
            y_norm2 += y_full.pow(2).sum().item()
            HtH += mid_kept.t() @ mid_kept
            HtY += mid_kept.t() @ y_full

        # Adaptive ridge damping scaled by mean diagonal of HtH
        diag_mean = HtH.diagonal().mean().item()
        lam = max(1e-4, ridge_lambda * diag_mean)
        HtH.diagonal().add_(lam)
        # Shrink toward original kept weights (MAP ridge around w_down_kept)
        rhs = HtY + lam * w_down_kept.t()
        w_down_refit = torch.linalg.solve(HtH, rhs).t()  # [H, new_inter]

        mse_after = 0.0
        for x_cpu in mlp_inputs_cpu:
            x = x_cpu.to(device=device, dtype=torch.float16)
            mid_full = F.silu(F.linear(x, w_gate)) * F.linear(x, w_up)
            y_full = F.linear(mid_full, w_down).float()
            y_new = mid_full[:, keep_idx].float() @ w_down_refit.t()
            mse_after += (y_full - y_new).pow(2).sum().item()

        rel_before = math.sqrt(mse_before / max(1e-12, y_norm2))
        rel_after = math.sqrt(mse_after / max(1e-12, y_norm2))
        print(f"[refit] down_proj Ridge refit (lam={lam:.2e}) in {time.perf_counter()-t_refit:.1f}s | relRMSE: {rel_before:.4f} -> {rel_after:.4f}")
        w_down_final = w_down_refit.to(torch.bfloat16).cpu()
    else:
        w_down_final = sd["midlayer.mlp.down_proj.weight"][:, keep_cpu].contiguous()

    out = dict(sd)
    out["midlayer.mlp.gate_proj.weight"] = sd["midlayer.mlp.gate_proj.weight"][keep_cpu].contiguous()
    out["midlayer.mlp.up_proj.weight"] = sd["midlayer.mlp.up_proj.weight"][keep_cpu].contiguous()
    out["midlayer.mlp.down_proj.weight"] = w_down_final
    return out


def prune_vocab(
    sd: Dict[str, torch.Tensor],
    cache_dir: Path,
    new_vocab: int,
) -> Dict[str, torch.Tensor]:
    lm = sd["lm_head.weight"]
    d2t = sd["d2t"].long()  # [old_V], target_id = i + d2t[i]
    old_v = lm.shape[0]
    if new_vocab <= 0 or new_vocab >= old_v:
        return sd

    target_ids = torch.arange(old_v, dtype=torch.long) + d2t
    tid_to_draft = {int(tid): i for i, tid in enumerate(target_ids.tolist())}

    # Score draft tokens by frequency in q3-rco cache + weak prior for lower target_id (higher BPE freq)
    counts = np.zeros(old_v, dtype=np.float64)
    if cache_dir and cache_dir.exists():
        for fname in ("teacher_next_ids.npy", "input_ids.npy"):
            p = cache_dir / fname
            if p.exists():
                arr = np.load(p).ravel()
                uniq, cnts = np.unique(arr, return_counts=True)
                for tid, c in zip(uniq.tolist(), cnts.tolist()):
                    di = tid_to_draft.get(int(tid))
                    if di is not None:
                        counts[di] += float(c)

    # Combine cache counts with rank prior (earlier target_ids in Qwen BPE are more common)
    rank_prior = 1.0 / (1.0 + np.arange(old_v, dtype=np.float64) / 2000.0)
    score = np.log1p(counts) + 0.35 * rank_prior
    keep_idx = np.sort(np.argpartition(-score, new_vocab)[:new_vocab])
    keep_t = torch.from_numpy(keep_idx).long()

    kept_tids = target_ids[keep_t]
    new_d2t = kept_tids - torch.arange(new_vocab, dtype=torch.long)

    out = dict(sd)
    out["lm_head.weight"] = lm[keep_t].contiguous()
    out["d2t"] = new_d2t.to(sd["d2t"].dtype).contiguous()
    if "t2d" in out:
        t2d = torch.zeros_like(out["t2d"])
        t2d[kept_tids] = True
        out["t2d"] = t2d
    cov = counts[keep_idx].sum() / max(1.0, counts.sum()) * 100.0
    print(f"[prune] Pruned draft_vocab {old_v} -> {new_vocab} (cache token coverage: {cov:.2f}%)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Structured pruning + closed-form refit for HF EAGLE-3")
    ap.add_argument("--src", default=r"E:\LLM\models\qwen3.5-9b-eagle3-hf", help="Source HF EAGLE-3 dir")
    ap.add_argument("--out-dir", required=True, help="Output pruned HF checkpoint dir")
    ap.add_argument("--cache-dir", default=r"E:\LLM\eagle3_cache", help="Stage-1 q3-rco cache dir")
    ap.add_argument("--model", default=r"E:\LLM\models\qwen3.5-9b-magatama-q3-rco.mgtm", help="Target .mgtm for host embeddings")
    ap.add_argument("--inter-size", type=int, default=4096, help="Target MLP intermediate size (multiple of 128)")
    ap.add_argument("--draft-vocab", type=int, default=32000, help="Target draft vocab size (multiple of 128, 32000=no vocab prune)")
    ap.add_argument("--calib-seqs", type=int, default=96, help="Calibration sequences from cache-dir")
    ap.add_argument("--ridge-lambda", type=float, default=0.05, help="Relative ridge damping for down_proj refit (<0 disables)")
    args = ap.parse_args()

    assert args.inter_size % 128 == 0, "inter_size must be multiple of 128"
    assert args.draft_vocab % 128 == 0, "draft_vocab must be multiple of 128"

    src = Path(args.src)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    sd: Dict[str, torch.Tensor] = {}
    with safe_open(str(src / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            sd[k] = f.get_tensor(k)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.inter_size < sd["midlayer.mlp.gate_proj.weight"].shape[0]:
        sd = calibrate_and_prune_mlp(
            sd, cfg, Path(args.cache_dir), Path(args.model),
            args.inter_size, args.calib_seqs, args.ridge_lambda, device,
        )
    if args.draft_vocab < sd["lm_head.weight"].shape[0]:
        sd = prune_vocab(sd, Path(args.cache_dir), args.draft_vocab)

    cfg["intermediate_size"] = int(sd["midlayer.mlp.gate_proj.weight"].shape[0])
    cfg["draft_vocab_size"] = int(sd["lm_head.weight"].shape[0])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    save_file(sd, str(out_dir / "model.safetensors"))
    tot = sum(t.numel() for t in sd.values())
    print(f"[done] Saved pruned HF checkpoint to {out_dir} ({tot/1e6:.2f}M params)")


if __name__ == "__main__":
    main()
