#!/usr/bin/env python3
"""
Magatama 100%-GTX-1650 (4 GB VRAM) 2-Stage Offline EAGLE-3 (H=2048) Trainer
===========================================================================
Stage 1 (--stage dump):
  Uses `build\\magatama_cuda.dll` with `qwen3.5-9b-magatama-q3-rco.mgtm`
  (magatama_set_vram_margin_mb(0) to prioritize VRAM) to dump exact Q3-RCO
  tapped hidden states [h_1, h_15, h_28] and exact Q3-RCO greedy next tokens
  across a Japanese + Code + English mixed corpus, plus builds top-32K d2t.

Stage 2 (--stage train):
  Unloads the 9B target and trains H=2048 EAGLE-3 (~55 MiB Q3_DP4A) on GTX 1650
  using FP16 + gradient checkpointing + 8-bit AdamW (~1.3 GB peak VRAM) with
  K=5 TTT unrolled self-distillation directly against Q3-RCO's hidden states.
"""

import argparse
import ctypes
import json
import math
import mmap
import os
import random
import struct
import time
from collections import Counter
from pathlib import Path
from typing import Iterator, Optional

import numpy as np


# =============================================================================
# 1. Zero-VRAM Q8_0 Host Embedding Table Reader (Exact MGTM v1 256B/128B Layout)
# =============================================================================

class MgtmHostEmbedTable:
    def __init__(self, mgtm_path: str):
        self._fp = open(mgtm_path, "rb")
        hdr = struct.unpack_from("<8sIIIIQQQQQQQQQQQ", self._fp.read(256))
        if hdr[0] != b"MGTM\x00\x00\x00\x00":
            raise ValueError(f"Invalid MGTM magic in {mgtm_path}")
        tc, dir_off, str_off, str_sz = hdr[4], hdr[8], hdr[10], hdr[11]
        self._fp.seek(str_off)
        strtab = self._fp.read(str_sz)
        self._fp.seek(dir_off)

        found = None
        for _ in range(tc):
            d = struct.unpack_from("<IIHBBHHIi4QQQQ", self._fp.read(128))
            name = strtab[d[0] : d[0] + d[1]].decode("utf-8", errors="ignore")
            if "embed_tokens.weight" in name:
                found = (d[9], d[10], d[13], d[14])
                break
        if found is None:
            raise RuntimeError("embed_tokens.weight not found in .mgtm")

        self.vocab, self.hidden, data_off, data_bytes = found
        q_bytes = self.vocab * self.hidden
        s_bytes = self.vocab * (self.hidden // 32) * 2
        assert data_bytes == q_bytes + s_bytes, f"Unexpected embed size {data_bytes}"

        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        self.q = np.frombuffer(self._mm, dtype=np.int8, count=q_bytes, offset=data_off).reshape(self.vocab, self.hidden)
        self.s = np.frombuffer(self._mm, dtype=np.float16, count=s_bytes // 2, offset=data_off + q_bytes).reshape(self.vocab, self.hidden // 32)

    def lookup(self, token_ids: np.ndarray) -> np.ndarray:
        flat = token_ids.reshape(-1)
        q_rows = self.q[flat].astype(np.float32).reshape(-1, self.hidden // 32, 32)
        s_rows = self.s[flat].astype(np.float32)[:, :, None]
        return (q_rows * s_rows).reshape(*token_ids.shape, self.hidden).astype(np.float16)

    def close(self):
        self.q = None
        self.s = None
        self._mm.close()
        self._fp.close()


# =============================================================================
# 2. Stage 1: Exact Q3-RCO Feature & Greedy Target Extraction
# =============================================================================

class MgtmModelInfo(ctypes.Structure):
    _fields_ = [
        ("num_layers", ctypes.c_int32),
        ("hidden_size", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("max_ctx", ctypes.c_int32),
        ("vram_weights_bytes", ctypes.c_uint64),
        ("vram_state_kv_bytes", ctypes.c_uint64),
        ("host_embed_bytes", ctypes.c_uint64),
        ("free_vram_after_load", ctypes.c_uint64),
    ]


def iter_mixed_texts(custom_jsonl: Optional[str], seed: int = 42) -> Iterator[str]:
    rng = random.Random(seed)
    streams = []
    weights = []

    if custom_jsonl and os.path.isfile(custom_jsonl):
        def _jl():
            while True:
                with open(custom_jsonl, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            row = json.loads(line)
                            if "text" in row:
                                yield str(row["text"])
                            elif "prompt" in row and "response" in row:
                                yield (
                                    f"<|im_start|>user\n{row['prompt']}<|im_end|>\n"
                                    f"<|im_start|>assistant\n<think>\n\n</think>\n\n{row['response']}<|im_end|>"
                                )
                        except Exception:
                            continue
        streams.append(_jl())
        weights.append(0.5)

    from datasets import load_dataset
    sources = [
        ("kunishou/databricks-dolly-15k-ja", "train", "alpaca", 0.35),
        ("iamtarun/python_code_instructions_18k_alpaca", "train", "alpaca", 0.35),
        ("HuggingFaceH4/ultrachat_200k", "train_sft", "messages", 0.30),
    ]
    for ds_name, split, kind, w in sources:
        try:
            ds = load_dataset(ds_name, split=split, streaming=True)
            def _mk(d, k):
                def _g():
                    while True:
                        for r in d:
                            if k == "alpaca":
                                u = (r.get("instruction") or "").strip()
                                inp = (r.get("input") or "").strip()
                                if inp:
                                    u += "\n" + inp
                                o = (r.get("output") or "").strip()
                                if u and o:
                                    yield f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{o}<|im_end|>"
                            elif k == "messages":
                                parts = []
                                for m in (r.get("messages") or [])[:4]:
                                    role = m.get("role", "user")
                                    c = (m.get("content") or "").strip()
                                    if role == "assistant":
                                        parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{c}<|im_end|>")
                                    else:
                                        parts.append(f"<|im_start|>{role}\n{c}<|im_end|>")
                                if parts:
                                    yield "\n".join(parts)
                return _g()
            streams.append(_mk(ds, kind))
            weights.append(w)
        except Exception as e:
            print(f"[WARN] Skipped {ds_name}: {e}", flush=True)

    if not streams:
        raise RuntimeError("No text sources available.")

    tot = sum(weights)
    probs = [w / tot for w in weights]
    while True:
        idx = rng.choices(range(len(streams)), weights=probs, k=1)[0]
        yield next(streams[idx])


def run_stage1_dump(args):
    from tokenizers import Tokenizer

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)
    tap_layers = [int(x) for x in args.tap_layers.split(",")]
    assert len(tap_layers) == 3

    dll = ctypes.CDLL(os.path.abspath(args.dll))
    dll.magatama_set_vram_margin_mb.argtypes = [ctypes.c_int32]
    dll.magatama_set_vram_margin_mb.restype = ctypes.c_int32
    dll.magatama_model_load.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(MgtmModelInfo)]
    dll.magatama_model_load.restype = ctypes.c_int32
    dll.magatama_model_free.argtypes = [ctypes.c_void_p]
    dll.magatama_model_reset.argtypes = [ctypes.c_void_p]
    dll.magatama_model_reset.restype = ctypes.c_int32
    dll.magatama_model_set_tap_layers.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
    dll.magatama_model_set_tap_layers.restype = ctypes.c_int32
    dll.magatama_model_step_batch.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)
    ]
    dll.magatama_model_step_batch.restype = ctypes.c_int32
    dll.magatama_model_get_tapped_hidden.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
    dll.magatama_model_get_tapped_hidden.restype = ctypes.c_int32

    # Force margin=0 so WDDM prioritizes Magatama in dedicated VRAM
    dll.magatama_set_vram_margin_mb(0)
    handle = ctypes.c_void_p()
    info = MgtmModelInfo()
    max_ctx = max(512, args.seq_len + 32)
    print(f"[stage1] Loading {args.model} (max_ctx={max_ctx}, margin=0)...", flush=True)
    rc = dll.magatama_model_load(args.model.encode("utf-8"), max_ctx, ctypes.byref(handle), ctypes.byref(info))
    if rc != 0:
        raise RuntimeError(f"magatama_model_load failed (rc={rc})")
    print(f"[stage1] Loaded: weights={info.vram_weights_bytes/1048576:.1f} MiB, state+KV={info.vram_state_kv_bytes/1048576:.1f} MiB, free={info.free_vram_after_load/1048576:.1f} MiB", flush=True)

    c_taps = (ctypes.c_int32 * 3)(*tap_layers)
    rc = dll.magatama_model_set_tap_layers(handle, c_taps, 3)
    if rc != 0:
        dll.magatama_model_free(handle)
        raise RuntimeError(f"magatama_model_set_tap_layers failed (rc={rc})")

    N = args.num_seqs
    T = args.seq_len
    H = info.hidden_size
    assert T % 16 == 0, "seq-len must be a multiple of 16"

    ids_mm = np.lib.format.open_memmap(cache_dir / "input_ids.npy", mode="w+", dtype=np.int32, shape=(N, T))
    tgt_mm = np.lib.format.open_memmap(cache_dir / "teacher_next_ids.npy", mode="w+", dtype=np.int32, shape=(N, T))
    tap_mm = np.lib.format.open_memmap(cache_dir / "taps_fp16.npy", mode="w+", dtype=np.float16, shape=(N, T, 3, H))

    c_in = (ctypes.c_int32 * 16)()
    c_out = (ctypes.c_int32 * 16)()
    c_ms = ctypes.c_float(0.0)
    tap_buf = np.empty((3, 16, H), dtype=np.float32)
    tap_ptr = tap_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    text_iter = iter_mixed_texts(args.custom_jsonl, seed=args.seed)
    vocab_counts: Counter = Counter()
    for tid in range(256):
        vocab_counts[tid] += 10**9

    t0 = time.time()
    total_toks = 0
    for seq_i in range(N):
        while True:
            txt = next(text_iter)
            enc = tok.encode(txt).ids
            if len(enc) >= T:
                start = random.randint(0, len(enc) - T)
                seq = enc[start : start + T]
                break
        ids_mm[seq_i] = seq
        vocab_counts.update(seq)

        dll.magatama_model_reset(handle)
        for pos in range(0, T, 16):
            for j in range(16):
                c_in[j] = seq[pos + j]
            rc = dll.magatama_model_step_batch(handle, c_in, 16, pos, 1, c_out, ctypes.byref(c_ms))
            if rc != 0:
                raise RuntimeError(f"step_batch failed at seq={seq_i} pos={pos} rc={rc}")
            rc = dll.magatama_model_get_tapped_hidden(handle, tap_ptr, 16)
            if rc != 0:
                raise RuntimeError(f"get_tapped_hidden failed at seq={seq_i} pos={pos} rc={rc}")
            for j in range(16):
                tgt_mm[seq_i, pos + j] = c_out[j]
            vocab_counts.update(int(c_out[j]) for j in range(16))
            tap_mm[seq_i, pos : pos + 16] = np.transpose(tap_buf, (1, 0, 2)).astype(np.float16)

        total_toks += T
        if (seq_i + 1) % 16 == 0 or seq_i == 0:
            dt = time.time() - t0
            print(f"[stage1] {seq_i+1:4d}/{N} seqs ({total_toks} tok) | {total_toks/dt:6.1f} tok/s | {dt:.0f}s", flush=True)

    dll.magatama_model_free(handle)

    V_d = args.draft_vocab_size
    V_t = info.vocab_size
    top_ids = [tid for tid, _ in vocab_counts.most_common(V_d) if 0 <= tid < V_t]
    if len(top_ids) < V_d:
        seen = set(top_ids)
        for tid in range(V_t):
            if tid not in seen:
                top_ids.append(tid)
                if len(top_ids) == V_d:
                    break
    kept = np.array(sorted(top_ids), dtype=np.int64)
    d2t = (kept - np.arange(V_d, dtype=np.int64)).astype(np.int32)
    t2d_idx = np.full(V_t, -1, dtype=np.int32)
    t2d_idx[kept] = np.arange(V_d, dtype=np.int32)
    np.savez_compressed(cache_dir / "d2t_vocab.npz", kept=kept, d2t=d2t, t2d_idx=t2d_idx)
    (cache_dir / "meta.json").write_text(json.dumps({
        "num_seqs": N, "seq_len": T, "target_hidden": H, "target_vocab": V_t,
        "draft_vocab": V_d, "tap_layers": tap_layers, "source_model": args.model,
    }, indent=2), encoding="utf-8")
    print(f"[stage1] DONE -> {cache_dir} ({total_toks} tokens dumped, d2t_vocab.npz built)", flush=True)


# =============================================================================
# 3. Stage 2: GTX 1650 (4 GB VRAM) Low-Memory EAGLE-3 H=2048 Training
# =============================================================================

def run_stage2_train(args):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from safetensors.torch import save_file

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    z = np.load(cache_dir / "d2t_vocab.npz")
    d2t_np = z["d2t"]
    t2d_idx = z["t2d_idx"]

    ids_mm = np.load(cache_dir / "input_ids.npy", mmap_mode="r")
    tgt_mm = np.load(cache_dir / "teacher_next_ids.npy", mmap_mode="r")
    tap_mm = np.load(cache_dir / "taps_fp16.npy", mmap_mode="r")
    embed_tbl = MgtmHostEmbedTable(args.model)

    N, T = ids_mm.shape
    H_t = meta["target_hidden"]
    H_d = args.draft_hidden
    inter = args.inter_size
    V_d = meta["draft_vocab"]
    V_t = meta["target_vocab"]
    tap_layers = meta["tap_layers"]
    n_qh = H_d // 128
    n_kvh = max(2, n_qh // 4)
    head_dim = 128
    rotary_dim = 64
    rope_theta = 10_000_000.0
    eps = 1e-6

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class RMSNorm(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
        def forward(self, x):
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * self.weight

    def rope_cache(L, offset):
        hr = rotary_dim // 2
        pair = torch.arange(hr, device=device, dtype=torch.float32)
        inv = torch.exp((-2.0 * math.log(rope_theta) / float(rotary_dim)) * pair)
        pos = torch.arange(offset, offset + L, device=device, dtype=torch.float32)
        ang = torch.outer(pos, inv)
        return ang.cos().half(), ang.sin().half()

    def apply_rope(x, c, s):
        hr = rotary_dim // 2
        xr, xp = x[..., :rotary_dim], x[..., rotary_dim:]
        x0, x1 = xr[..., :hr], xr[..., hr:]
        y0 = x0 * c[None, None, :, :] - x1 * s[None, None, :, :]
        y1 = x1 * c[None, None, :, :] + x0 * s[None, None, :, :]
        return torch.cat([y0, y1, xp], dim=-1)

    class MidLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = RMSNorm(H_d)
            self.hidden_norm = RMSNorm(H_d)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(2 * H_d, n_qh * head_dim, bias=False)
            self.self_attn.k_proj = nn.Linear(2 * H_d, n_kvh * head_dim, bias=False)
            self.self_attn.v_proj = nn.Linear(2 * H_d, n_kvh * head_dim, bias=False)
            self.self_attn.o_proj = nn.Linear(n_qh * head_dim, H_d, bias=False)
            self.post_attention_layernorm = RMSNorm(H_d)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(H_d, inter, bias=False)
            self.mlp.up_proj = nn.Linear(H_d, inter, bias=False)
            self.mlp.down_proj = nn.Linear(inter, H_d, bias=False)

        def forward(self, emb, hid, c, s):
            B, L, _ = hid.shape
            xc = torch.cat([self.input_layernorm(emb), self.hidden_norm(hid)], dim=-1)
            q = self.self_attn.q_proj(xc).view(B, L, n_qh, head_dim).transpose(1, 2)
            k = self.self_attn.k_proj(xc).view(B, L, n_kvh, head_dim).transpose(1, 2)
            v = self.self_attn.v_proj(xc).view(B, L, n_kvh, head_dim).transpose(1, 2)
            q = apply_rope(q, c, s)
            k = apply_rope(k, c, s)
            rep = n_qh // n_kvh
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            ao = ao.transpose(1, 2).contiguous().view(B, L, H_d)
            hid = hid + self.self_attn.o_proj(ao)
            u = self.post_attention_layernorm(hid)
            hid = hid + self.mlp.down_proj(F.silu(self.mlp.gate_proj(u)) * self.mlp.up_proj(u))
            return hid

    class Drafter(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(3 * H_t, H_d, bias=False)
            self.embed_proj = nn.Linear(H_t, H_d, bias=False) if H_d != H_t else None
            self.midlayer = MidLayer()
            self.norm = RMSNorm(H_d)
            self.lm_head = nn.Linear(H_d, V_d, bias=False)
            self.register_buffer("d2t", torch.from_numpy(d2t_np).to(torch.int32))
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0.0, 0.02)

    drafter = Drafter().to(device)
    n_params = sum(p.numel() for p in drafter.parameters())
    print(f"[stage2] Drafter H={H_d} inter={inter} V_d={V_d} | params={n_params/1e6:.1f}M | est Q3={n_params*3.125/8/1048576:.1f} MiB", flush=True)

    try:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(drafter.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
        print("[stage2] Optimizer: bitsandbytes AdamW8bit (low VRAM)", flush=True)
    except Exception:
        opt = torch.optim.Adafactor(drafter.parameters(), lr=args.lr, weight_decay=0.01) if hasattr(torch.optim, "Adafactor") else torch.optim.AdamW(drafter.parameters(), lr=args.lr, foreach=False)
        print(f"[stage2] Optimizer: {type(opt).__name__}", flush=True)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    total_steps = max(1, (N * args.epochs) // args.grad_accum)
    warmup = max(20, total_steps // 15)

    def lr_fn(s):
        if s < warmup:
            return float(s + 1) / float(warmup)
        p = (s - warmup) / float(max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    order = list(range(N))
    step = 0
    t0 = time.time()

    def save_ckpt(dst: Path):
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "config.json").write_text(json.dumps({
            "architectures": ["LlamaForCausalLMEagle3"],
            "model_type": "llama",
            "hidden_size": H_d,
            "target_hidden_size": H_t,
            "intermediate_size": inter,
            "num_hidden_layers": 1,
            "num_attention_heads": n_qh,
            "num_key_value_heads": n_kvh,
            "head_dim": head_dim,
            "partial_rotary_factor": rotary_dim / float(head_dim),
            "rope_theta": rope_theta,
            "rope_parameters": {"rope_theta": rope_theta, "partial_rotary_factor": rotary_dim / float(head_dim)},
            "rms_norm_eps": eps,
            "hidden_act": "silu",
            "vocab_size": V_t,
            "draft_vocab_size": V_d,
            "tap_layers": tap_layers,
            "gemma_norm": False,
        }, indent=2), encoding="utf-8")
        sd = {k: (v.detach().cpu().contiguous().to(torch.int32) if k == "d2t" else v.detach().cpu().contiguous().to(torch.bfloat16))
              for k, v in drafter.state_dict().items()}
        save_file(sd, str(dst / "model.safetensors"))

    drafter.train()
    opt.zero_grad(set_to_none=True)
    acc1_sum = acc3_sum = loss_sum = 0.0
    micro = 0

    for ep in range(1, args.epochs + 1):
        random.shuffle(order)
        for idx in order:
            seq_ids = np.array(ids_mm[idx], dtype=np.int32)
            tgt_ids = np.array(tgt_mm[idx], dtype=np.int32)
            taps_np = np.array(tap_mm[idx], dtype=np.float16).reshape(1, T, 3 * H_t)
            emb_np = embed_tbl.lookup(seq_ids).reshape(1, T, H_t)
            tgt_d = t2d_idx[tgt_ids]

            taps_t = torch.from_numpy(taps_np).to(device)
            emb_t = torch.from_numpy(emb_np).to(device)
            tgt_t = torch.from_numpy(tgt_d).to(device=device, dtype=torch.long)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                g = drafter.fc(taps_t[:, :-1])
                emb_proj_all = drafter.embed_proj(emb_t) if drafter.embed_proj is not None else emb_t

                loss_seq = torch.zeros((), device=device, dtype=torch.float32)
                w_sum = 0.0
                for k in range(args.ttt_steps):
                    L = T - 1 - k
                    g_in = g[:, :L]
                    e_in = emb_proj_all[:, 1 + k : 1 + k + L]
                    y_k = tgt_t[1 + k : 1 + k + L]
                    c, s = rope_cache(L, 1 + k)
                    g_next = checkpoint(drafter.midlayer, e_in, g_in, c, s, use_reentrant=False)
                    logits = drafter.lm_head(drafter.norm(g_next)).squeeze(0)
                    loss_k = F.cross_entropy(logits.float(), y_k, ignore_index=-1, label_smoothing=0.05)
                    w_k = 0.8 ** k
                    loss_seq = loss_seq + w_k * loss_k
                    w_sum += w_k
                    if k in (0, 2):
                        with torch.no_grad():
                            vm = (y_k >= 0)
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
                torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % 16 == 0 or step == 1:
                    denom = args.grad_accum if step == 1 else (16 * args.grad_accum)
                    vram_mb = torch.cuda.max_memory_allocated() / 1048576.0 if device.type == "cuda" else 0.0
                    print(
                        f"[ep {ep}/{args.epochs} step {step:5d}/{total_steps}] "
                        f"loss={loss_sum/denom:.4f} | top1_k1={100*acc1_sum/denom:5.1f}% | top1_k3={100*acc3_sum/denom:5.1f}% "
                        f"| peakVRAM={vram_mb:.0f} MiB | {time.time()-t0:.0f}s",
                        flush=True,
                    )
                    loss_sum = acc1_sum = acc3_sum = 0.0

        save_ckpt(out_dir / f"epoch_{ep}")

    save_ckpt(out_dir / "final")
    embed_tbl.close()
    print(f"[stage2] DONE -> {out_dir / 'final'}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Magatama 100%-GTX-1650 2-Stage Offline EAGLE-3 Trainer")
    p.add_argument("--stage", choices=["dump", "train"], required=True)
    p.add_argument("--dll", default=r"build\magatama_cuda.dll")
    p.add_argument("--model", default=r"E:\LLM\models\qwen3.5-9b-magatama-q3-rco.mgtm")
    p.add_argument("--tokenizer", default=r"E:\LLM\models\qwen3.5-9b\tokenizer.json")
    p.add_argument("--custom-jsonl", default=None)
    p.add_argument("--cache-dir", default=r"E:\LLM\eagle3_cache")
    p.add_argument("--out-dir", default=r"E:\LLM\eagle3_h2048_ckpt")
    p.add_argument("--num-seqs", type=int, default=512)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--draft-hidden", type=int, default=2048)
    p.add_argument("--inter-size", type=int, default=5120)
    p.add_argument("--draft-vocab-size", type=int, default=32000)
    p.add_argument("--tap-layers", default="1,15,28")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--ttt-steps", type=int, default=5)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.stage == "dump":
        run_stage1_dump(args)
    else:
        run_stage2_train(args)


if __name__ == "__main__":
    main()
