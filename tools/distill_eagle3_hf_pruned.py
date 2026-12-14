#!/usr/bin/env python3
"""Distill / heal a pruned public HF EAGLE-3 checkpoint on cached q3-rco Target traces.

Fits comfortably inside 4 GB GTX 1650 VRAM (~1.4 GB peak) by:
  - Full-rank FP32 training of the pruned MLP (gate/up/down) + all RMSNorms
  - Frozen FP16 base + trainable FP32 LoRA (r=32) on pretrained fc, q/k/v/o_proj, lm_head
  - Merging LoRA back into standard HF safetensors for direct export via tools/export_eagle3.py
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_eagle3_gtx1650_offline import MgtmHostEmbedTable


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight).to(x.dtype)


class FrozenLoRALinear(nn.Module):
    def __init__(self, base_w: torch.Tensor, rank: int = 32, alpha: float = 64.0):
        super().__init__()
        out_f, in_f = base_w.shape
        self.register_buffer("base_w", base_w.to(torch.float16).contiguous())
        self.rank = rank
        self.scale = alpha / float(rank) if rank > 0 else 0.0
        if rank > 0:
            self.lora_a = nn.Parameter(torch.empty(rank, in_f, dtype=torch.float32))
            self.lora_b = nn.Parameter(torch.zeros(out_f, rank, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.lora_a = None
            self.lora_b = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x.to(self.base_w.dtype), self.base_w)
        if self.rank > 0:
            h = F.linear(x.float(), self.lora_a)
            delta = F.linear(h, self.lora_b) * self.scale
            y = y + delta.to(y.dtype)
        return y

    @torch.no_grad()
    def merged_weight_bf16(self) -> torch.Tensor:
        w = self.base_w.float()
        if self.rank > 0:
            w = w + (self.lora_b @ self.lora_a) * self.scale
        return w.cpu().contiguous().to(torch.bfloat16)


class PrunedHFMidLayer(nn.Module):
    def __init__(self, sd: dict, cfg: dict, lora_r: int, lora_alpha: float, lora_mlp: bool = False):
        super().__init__()
        H = int(cfg["hidden_size"])
        inter = int(cfg["intermediate_size"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.n_qh = int(cfg["num_attention_heads"])
        self.n_kvh = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.rotary_dim = int(round(self.head_dim * float(cfg.get("partial_rotary_factor", 1.0))))
        self.lora_mlp = lora_mlp

        self.input_layernorm = RMSNorm(H, eps)
        self.input_layernorm.weight.data.copy_(sd["midlayer.input_layernorm.weight"].float())
        self.hidden_norm = RMSNorm(H, eps)
        self.hidden_norm.weight.data.copy_(sd["midlayer.hidden_norm.weight"].float())

        self.q_proj = FrozenLoRALinear(sd["midlayer.self_attn.q_proj.weight"], lora_r, lora_alpha)
        self.k_proj = FrozenLoRALinear(sd["midlayer.self_attn.k_proj.weight"], lora_r, lora_alpha)
        self.v_proj = FrozenLoRALinear(sd["midlayer.self_attn.v_proj.weight"], lora_r, lora_alpha)
        self.o_proj = FrozenLoRALinear(sd["midlayer.self_attn.o_proj.weight"], lora_r, lora_alpha)

        self.post_attention_layernorm = RMSNorm(H, eps)
        self.post_attention_layernorm.weight.data.copy_(sd["midlayer.post_attention_layernorm.weight"].float())

        if lora_mlp:
            self.gate_proj = FrozenLoRALinear(sd["midlayer.mlp.gate_proj.weight"], lora_r, lora_alpha)
            self.up_proj = FrozenLoRALinear(sd["midlayer.mlp.up_proj.weight"], lora_r, lora_alpha)
            self.down_proj = FrozenLoRALinear(sd["midlayer.mlp.down_proj.weight"], lora_r, lora_alpha)
        else:
            # Full-rank trainable MLP to heal pruning damage
            self.gate_proj = nn.Linear(H, inter, bias=False)
            self.up_proj = nn.Linear(H, inter, bias=False)
            self.down_proj = nn.Linear(inter, H, bias=False)
            self.gate_proj.weight.data.copy_(sd["midlayer.mlp.gate_proj.weight"].float())
            self.up_proj.weight.data.copy_(sd["midlayer.mlp.up_proj.weight"].float())
            self.down_proj.weight.data.copy_(sd["midlayer.mlp.down_proj.weight"].float())

    def apply_rope(self, x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        rd = self.rotary_dim
        hr = rd // 2
        xr, xp = x[..., :rd], x[..., rd:]
        x0, x1 = xr[..., :hr], xr[..., hr:]
        y0 = x0 * c[None, None, :, :] - x1 * s[None, None, :, :]
        y1 = x1 * c[None, None, :, :] + x0 * s[None, None, :, :]
        return torch.cat([y0, y1, xp], dim=-1)

    def forward(self, emb: torch.Tensor, hid: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        B, L, H = hid.shape
        xc = torch.cat([self.input_layernorm(emb), self.hidden_norm(hid)], dim=-1)
        q = self.q_proj(xc).view(B, L, self.n_qh, self.head_dim).transpose(1, 2)
        k = self.k_proj(xc).view(B, L, self.n_kvh, self.head_dim).transpose(1, 2)
        v = self.v_proj(xc).view(B, L, self.n_kvh, self.head_dim).transpose(1, 2)
        q = self.apply_rope(q, c, s)
        k = self.apply_rope(k, c, s)
        rep = self.n_qh // self.n_kvh
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        ao = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ao = ao.transpose(1, 2).contiguous().view(B, L, self.n_qh * self.head_dim)
        hid = hid + self.o_proj(ao)
        u = self.post_attention_layernorm(hid)
        hid = hid + self.down_proj(F.silu(self.gate_proj(u)) * self.up_proj(u))
        return hid


class PrunedHFEagle3(nn.Module):
    def __init__(self, sd: dict, cfg: dict, lora_r: int, lora_alpha: float, lora_mlp: bool = False):
        super().__init__()
        H = int(cfg["hidden_size"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.fc = FrozenLoRALinear(sd["fc.weight"], lora_r, lora_alpha)
        self.midlayer = PrunedHFMidLayer(sd, cfg, lora_r, lora_alpha, lora_mlp=lora_mlp)
        self.norm = RMSNorm(H, eps)
        self.norm.weight.data.copy_(sd["norm.weight"].float())
        self.lm_head = FrozenLoRALinear(sd["lm_head.weight"], lora_r, lora_alpha)

    @torch.no_grad()
    def export_merged_state_dict(self, d2t: torch.Tensor, t2d: torch.Tensor) -> dict:
        def mlp_w(mod):
            return mod.merged_weight_bf16() if isinstance(mod, FrozenLoRALinear) else mod.weight.detach().cpu().contiguous().to(torch.bfloat16)
        return {
            "fc.weight": self.fc.merged_weight_bf16(),
            "midlayer.input_layernorm.weight": self.midlayer.input_layernorm.weight.detach().cpu().contiguous().to(torch.bfloat16),
            "midlayer.hidden_norm.weight": self.midlayer.hidden_norm.weight.detach().cpu().contiguous().to(torch.bfloat16),
            "midlayer.self_attn.q_proj.weight": self.midlayer.q_proj.merged_weight_bf16(),
            "midlayer.self_attn.k_proj.weight": self.midlayer.k_proj.merged_weight_bf16(),
            "midlayer.self_attn.v_proj.weight": self.midlayer.v_proj.merged_weight_bf16(),
            "midlayer.self_attn.o_proj.weight": self.midlayer.o_proj.merged_weight_bf16(),
            "midlayer.post_attention_layernorm.weight": self.midlayer.post_attention_layernorm.weight.detach().cpu().contiguous().to(torch.bfloat16),
            "midlayer.mlp.gate_proj.weight": mlp_w(self.midlayer.gate_proj),
            "midlayer.mlp.up_proj.weight": mlp_w(self.midlayer.up_proj),
            "midlayer.mlp.down_proj.weight": mlp_w(self.midlayer.down_proj),
            "norm.weight": self.norm.weight.detach().cpu().contiguous().to(torch.bfloat16),
            "lm_head.weight": self.lm_head.merged_weight_bf16(),
            "d2t": d2t.cpu().contiguous(),
            "t2d": t2d.cpu().contiguous(),
        }


def main():
    p = argparse.ArgumentParser(description="Distill/heal pruned HF EAGLE-3 on cached q3-rco traces")
    p.add_argument("--init-dir", default=r"E:\LLM\eagle3_hf_pruned_i3072_v16k")
    p.add_argument("--cache-dir", default=r"E:\LLM\eagle3_cache")
    p.add_argument("--model", default=r"E:\LLM\models\qwen3.5-9b-magatama-q3-rco.mgtm")
    p.add_argument("--out-dir", default=r"E:\LLM\eagle3_hf_pruned_i3072_v16k_distilled")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--ttt-steps", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--lora-mlp", action="store_true", help="Freeze MLP base weights in FP16 and attach LoRA (for unpruned HF models on 4GB VRAM)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lora-lr", type=float, default=1.5e-4)
    p.add_argument("--val-seqs", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    init_dir = Path(args.init_dir)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((init_dir / "config.json").read_text(encoding="utf-8"))
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))

    sd = {}
    with safe_open(str(init_dir / "model.safetensors"), framework="pt") as f:
        for k in f.keys():
            sd[k] = f.get_tensor(k)

    d2t_t = sd["d2t"].clone()
    t2d_t = sd["t2d"].clone()
    V_d = int(d2t_t.numel())
    V_t = int(meta["target_vocab"])
    H_t = int(meta["target_hidden"])

    # Build target_id -> draft_id lookup from the checkpoint's OWN d2t
    d2t_np = d2t_t.numpy().astype(np.int64)
    draft_idx = np.arange(V_d, dtype=np.int64)
    target_ids = draft_idx + d2t_np
    t2d_idx = np.full(V_t, -1, dtype=np.int64)
    valid = (target_ids >= 0) & (target_ids < V_t)
    t2d_idx[target_ids[valid]] = draft_idx[valid]

    ids_mm = np.load(cache_dir / "input_ids.npy", mmap_mode="r")
    tgt_mm = np.load(cache_dir / "teacher_next_ids.npy", mmap_mode="r")
    tap_mm = np.load(cache_dir / "taps_fp16.npy", mmap_mode="r")
    embed_tbl = MgtmHostEmbedTable(args.model)
    N, T = ids_mm.shape

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    drafter = PrunedHFEagle3(sd, cfg, args.lora_rank, args.lora_alpha, lora_mlp=args.lora_mlp).to(device)
    del sd

    head_dim = int(cfg["head_dim"])
    rotary_dim = int(round(head_dim * float(cfg.get("partial_rotary_factor", 1.0))))
    rope_theta = float(cfg.get("rope_parameters", {}).get("rope_theta", cfg.get("rope_theta", 10_000_000.0)))

    def rope_cache(L: int, offset: int):
        hr = rotary_dim // 2
        pair = torch.arange(hr, device=device, dtype=torch.float32)
        inv = torch.exp((-2.0 * math.log(rope_theta) / float(rotary_dim)) * pair)
        pos = torch.arange(offset, offset + L, device=device, dtype=torch.float32)
        ang = torch.outer(pos, inv)
        return ang.cos().half(), ang.sin().half()

    mlp_params, lora_params = [], []
    for name, param in drafter.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_" in name:
            lora_params.append(param)
        else:
            mlp_params.append(param)

    n_mlp = sum(p.numel() for p in mlp_params)
    n_lora = sum(p.numel() for p in lora_params)
    print(
        f"[distill] init={init_dir.name} | N={N} T={T} V_d={V_d} | "
        f"trainable: MLP+Norm={n_mlp/1e6:.2f}M (lr={args.lr}), LoRA(r={args.lora_rank})={n_lora/1e6:.2f}M (lr={args.lora_lr})",
        flush=True,
    )

    param_groups = [
        {"params": mlp_params, "lr": args.lr, "weight_decay": 0.01},
        {"params": lora_params, "lr": args.lora_lr, "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    all_idx = list(range(N))
    val_idx = all_idx[: args.val_seqs]
    train_idx = all_idx[args.val_seqs :]
    total_steps = max(1, (len(train_idx) * args.epochs) // args.grad_accum)
    warmup = max(16, total_steps // 12)

    def lr_fn(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = (s - warmup) / float(max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    @torch.no_grad()
    def eval_split(indices):
        drafter.eval()
        loss_s = a1_s = a3_s = 0.0
        for idx in indices:
            seq_ids = np.array(ids_mm[idx], dtype=np.int32)
            tgt_ids = np.array(tgt_mm[idx], dtype=np.int32)
            taps_t = torch.from_numpy(np.array(tap_mm[idx], dtype=np.float16).reshape(1, T, 3 * H_t)).to(device)
            emb_t = torch.from_numpy(embed_tbl.lookup(seq_ids).reshape(1, T, H_t)).to(device)
            tgt_t = torch.from_numpy(t2d_idx[tgt_ids]).to(device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                g = drafter.fc(taps_t[:, :-1])
                ls = 0.0
                ws = 0.0
                for k in range(args.ttt_steps):
                    L = T - 1 - k
                    c, s = rope_cache(L, 1 + k)
                    g = drafter.midlayer(emb_t[:, 1 + k : 1 + k + L], g[:, :L], c, s)
                    logits = drafter.lm_head(drafter.norm(g)).squeeze(0)
                    y_k = tgt_t[1 + k : 1 + k + L]
                    wk = 0.8 ** k
                    ls += wk * F.cross_entropy(logits.float(), y_k, ignore_index=-1).item()
                    ws += wk
                    vm = y_k >= 0
                    if vm.any():
                        acc = (logits.argmax(-1)[vm] == y_k[vm]).float().mean().item()
                        if k == 0:
                            a1_s += acc
                        elif k == 2:
                            a3_s += acc
                loss_s += ls / ws
        n = float(len(indices))
        drafter.train()
        return loss_s / n, 100.0 * a1_s / n, 100.0 * a3_s / n

    def save_merged(dst: Path):
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        save_file(drafter.export_merged_state_dict(d2t_t, t2d_t), str(dst / "model.safetensors"))

    val_loss0, val_a1_0, val_a3_0 = eval_split(val_idx)
    print(f"[val ep 0 (0-shot)] loss={val_loss0:.4f} | top1_k1={val_a1_0:5.1f}% | top1_k3={val_a3_0:5.1f}%", flush=True)
    best_a1 = val_a1_0

    opt.zero_grad(set_to_none=True)
    step = 0
    micro = 0
    loss_sum = acc1_sum = acc3_sum = 0.0
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        random.shuffle(train_idx)
        for idx in train_idx:
            seq_ids = np.array(ids_mm[idx], dtype=np.int32)
            tgt_ids = np.array(tgt_mm[idx], dtype=np.int32)
            taps_t = torch.from_numpy(np.array(tap_mm[idx], dtype=np.float16).reshape(1, T, 3 * H_t)).to(device)
            emb_t = torch.from_numpy(embed_tbl.lookup(seq_ids).reshape(1, T, H_t)).to(device)
            tgt_t = torch.from_numpy(t2d_idx[tgt_ids]).to(device=device, dtype=torch.long)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                g = drafter.fc(taps_t[:, :-1])
                loss_seq = torch.zeros((), device=device, dtype=torch.float32)
                w_sum = 0.0
                for k in range(args.ttt_steps):
                    L = T - 1 - k
                    e_in = emb_t[:, 1 + k : 1 + k + L]
                    y_k = tgt_t[1 + k : 1 + k + L]
                    c, s = rope_cache(L, 1 + k)
                    g_next = checkpoint(drafter.midlayer, e_in, g[:, :L], c, s, use_reentrant=False)
                    logits = drafter.lm_head(drafter.norm(g_next)).squeeze(0)
                    loss_k = F.cross_entropy(logits.float(), y_k, ignore_index=-1, label_smoothing=0.02)
                    wk = 0.8 ** k
                    loss_seq = loss_seq + wk * loss_k
                    w_sum += wk
                    if k in (0, 2):
                        with torch.no_grad():
                            vm = y_k >= 0
                            if vm.any():
                                a = (logits.argmax(-1)[vm] == y_k[vm]).float().mean().item()
                                if k == 0:
                                    acc1_sum += a
                                else:
                                    acc3_sum += a
                    g = g_next
                loss = (loss_seq / w_sum) / args.grad_accum

            scaler.scale(loss).backward()
            loss_sum += loss.item() * args.grad_accum
            micro += 1

            if micro % args.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(mlp_params + lora_params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % 16 == 0 or step == 1:
                    denom = args.grad_accum if step == 1 else (16 * args.grad_accum)
                    vram_mb = torch.cuda.max_memory_allocated() / 1048576.0 if device.type == "cuda" else 0.0
                    print(
                        f"[ep {ep}/{args.epochs} step {step:4d}/{total_steps}] "
                        f"loss={loss_sum/denom:.4f} | top1_k1={100*acc1_sum/denom:5.1f}% | top1_k3={100*acc3_sum/denom:5.1f}% "
                        f"| peakVRAM={vram_mb:.0f} MiB | {time.time()-t0:.0f}s",
                        flush=True,
                    )
                    loss_sum = acc1_sum = acc3_sum = 0.0

        vl, va1, va3 = eval_split(val_idx)
        print(f"[val ep {ep}/{args.epochs}] loss={vl:.4f} | top1_k1={va1:5.1f}% | top1_k3={va3:5.1f}% | {time.time()-t0:.0f}s", flush=True)
        if va1 >= best_a1:
            best_a1 = va1
            save_merged(out_dir / "best")

    save_merged(out_dir / "final")
    embed_tbl.close()
    print(f"[distill] DONE -> {out_dir / 'best'} (best top1_k1={best_a1:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
