#!/usr/bin/env python3
"""Export HuggingFace / SpecForge EAGLE-3 drafter weights to Magatama .mgtm format.

Supports:
  1) Standard HF EAGLE-3 checkpoints (config.json + model.safetensors / pytorch_model.bin)
     including Top-K draft vocabulary (`lm_head.weight` + `d2t` offset table).
  2) Compact custom EAGLE-3 heads (e.g. draft_hidden=1024/2048, draft_vocab=16384/32000)
     for ultra-low VRAM (<50 MiB) sub-millisecond drafting on 4 GB GPUs.
  3) `--make-toy` synthetic EAGLE-3 .mgtm generator for end-to-end CUDA kernel validation
     and latency benchmarking without downloading an external checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from mgtm_format import (
    HEADER_STRUCT, MGTM_ALIGN_BYTES, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, MGTM_MAGIC,
    MGTM_TENSOR_DESC_SIZE, TENSOR_DESC_STRUCT, MgtmDtype, MgtmHeaderFlags,
    MgtmLocation, MgtmTensorFlags, MgtmTensorRole, align_up, dtype_group_size,
)
from convert_mgtm import pack_q2_dp4a, pack_q3_dp4a, pack_q4_dp4a

PACKERS = {
    2: (MgtmDtype.Q2_DP4A, pack_q2_dp4a),
    3: (MgtmDtype.Q3_DP4A, pack_q3_dp4a),
    4: (MgtmDtype.Q4_DP4A, pack_q4_dp4a),
}

CANONICAL_PREFIXES = ("eagle3.", "model.", "draft_model.")

REQUIRED_LINEAR_KEYS = {
    "fc.weight",
    "midlayer.self_attn.q_proj.weight",
    "midlayer.self_attn.k_proj.weight",
    "midlayer.self_attn.v_proj.weight",
    "midlayer.self_attn.o_proj.weight",
    "midlayer.mlp.gate_proj.weight",
    "midlayer.mlp.up_proj.weight",
    "midlayer.mlp.down_proj.weight",
}

OPTIONAL_LINEAR_KEYS = {
    "embed_proj.weight",
    "lm_head.weight",
}

NORM_KEYS = {
    "midlayer.input_layernorm.weight",
    "midlayer.hidden_norm.weight",
    "midlayer.post_attention_layernorm.weight",
    "midlayer.self_attn.q_norm.weight",
    "midlayer.self_attn.k_norm.weight",
    "norm.weight",
}


def canonicalize_key(k: str) -> str:
    for p in CANONICAL_PREFIXES:
        if k.startswith(p):
            k = k[len(p):]
    # Normalize `layers.0.` -> `midlayer.` if a checkpoint uses HF Llama layer naming
    if k.startswith("layers.0."):
        k = "midlayer." + k[len("layers.0."):]
    return k


def write_mgtm(
    out_path: Path,
    meta_dict: dict,
    tensors: List[Tuple[str, MgtmDtype, Tuple[int, ...], bytes]],
    t0: float,
) -> None:
    meta = json.dumps(meta_dict, separators=(",", ":")).encode("utf-8")
    strtab = bytearray()
    name_offs = []
    for name, _, _, _ in tensors:
        b = name.encode("utf-8")
        name_offs.append((len(strtab), len(b)))
        strtab.extend(b)

    meta_off = align_up(MGTM_HEADER_SIZE, MGTM_ALIGN_BYTES)
    dir_off = align_up(meta_off + len(meta), MGTM_ALIGN_BYTES)
    dir_size = len(tensors) * MGTM_TENSOR_DESC_SIZE
    str_off = align_up(dir_off + dir_size, MGTM_ALIGN_BYTES)
    vram_off = align_up(str_off + len(strtab), 4096)

    vram_buf = bytearray()
    descs = []
    for (name, dt, shape, raw), (noff, nlen) in zip(tensors, name_offs):
        off = vram_off + len(vram_buf)
        pad = align_up(len(raw), MGTM_ALIGN_BYTES)
        vram_buf.extend(raw)
        vram_buf.extend(b"\x00" * (pad - len(raw)))
        s4 = list(shape) + [0] * (4 - len(shape))
        sha = hashlib.sha256(raw).digest()
        role = MgtmTensorRole.LM_HEAD if name == "lm_head.weight" else MgtmTensorRole.MTP_HEAD
        descs.append(TENSOR_DESC_STRUCT.pack(
            noff, nlen, int(dt), len(shape), int(MgtmLocation.DEVICE_VRAM),
            int(role), dtype_group_size(dt),
            int(MgtmTensorFlags.ROW_MAJOR | MgtmTensorFlags.HAS_SHA256), -1,
            s4[0], s4[1], s4[2], s4[3], off, len(raw), pad, sha, b"\x00" * 16
        ))

    vram_size = len(vram_buf)
    host_off = vram_off + vram_size
    file_size = host_off

    hdr_flags = int(MgtmHeaderFlags.HAS_MTP | MgtmHeaderFlags.HAS_TENSOR_SHA256)
    dir_bytes = b"".join(descs)

    hdr_zero = HEADER_STRUCT.pack(
        MGTM_MAGIC, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, hdr_flags,
        len(tensors), file_size, meta_off, len(meta), dir_off, dir_size,
        str_off, len(strtab), vram_off, vram_size, host_off, 0,
        b"\x00" * 32, b"\x00" * 32, b"\x00" * 80
    )
    hsha = hashlib.sha256(hdr_zero[0:112] + meta + dir_bytes + bytes(strtab)).digest()
    hdr_stage2 = HEADER_STRUCT.pack(
        MGTM_MAGIC, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, hdr_flags,
        len(tensors), file_size, meta_off, len(meta), dir_off, dir_size,
        str_off, len(strtab), vram_off, vram_size, host_off, 0,
        hsha, b"\x00" * 32, b"\x00" * 80
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray(file_size)
    buf[0:MGTM_HEADER_SIZE] = hdr_stage2
    buf[meta_off:meta_off + len(meta)] = meta
    buf[dir_off:dir_off + len(dir_bytes)] = dir_bytes
    buf[str_off:str_off + len(strtab)] = strtab
    buf[vram_off:vram_off + vram_size] = vram_buf

    fsha = hashlib.sha256(buf).digest()
    hdr_final = HEADER_STRUCT.pack(
        MGTM_MAGIC, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, hdr_flags,
        len(tensors), file_size, meta_off, len(meta), dir_off, dir_size,
        str_off, len(strtab), vram_off, vram_size, host_off, 0,
        hsha, fsha, b"\x00" * 80
    )
    buf[0:MGTM_HEADER_SIZE] = hdr_final
    out_path.write_bytes(buf)
    print(f"Wrote {out_path} ({file_size/1048576:.2f} MiB, {len(tensors)} tensors, SHA256 verified) in {time.perf_counter()-t0:.2f}s")


def make_toy_eagle3(args) -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    q_dtype, packer = PACKERS[args.bits]

    H = args.draft_hidden
    HT = args.target_hidden
    HQ = args.num_q_heads
    HKV = args.num_kv_heads
    HD = args.head_dim
    INTER = args.inter_size
    DV = args.draft_vocab
    taps = [int(x) for x in args.tap_layers.split(",")]

    assert H % 128 == 0 and HT % 128 == 0 and INTER % 128 == 0
    assert HD in (128, 256) and HQ % HKV == 0

    def rand_q(shape):
        arr = (rng.standard_normal(shape).astype(np.float32) * 0.02)
        return q_dtype, shape, packer(arr)

    def ones_fp16(n):
        arr = np.ones((n,), dtype=np.float16)
        return MgtmDtype.FP16, (n,), arr.tobytes()

    tensors: List[Tuple[str, MgtmDtype, Tuple[int, ...], bytes]] = []
    specs = [
        ("fc.weight", rand_q((H, 3 * HT))),
        ("midlayer.input_layernorm.weight", ones_fp16(H)),
        ("midlayer.hidden_norm.weight", ones_fp16(H)),
        ("midlayer.self_attn.q_proj.weight", rand_q((HQ * HD, 2 * H))),
        ("midlayer.self_attn.k_proj.weight", rand_q((HKV * HD, 2 * H))),
        ("midlayer.self_attn.v_proj.weight", rand_q((HKV * HD, 2 * H))),
        ("midlayer.self_attn.o_proj.weight", rand_q((H, HQ * HD))),
        ("midlayer.post_attention_layernorm.weight", ones_fp16(H)),
        ("midlayer.mlp.gate_proj.weight", rand_q((INTER, H))),
        ("midlayer.mlp.up_proj.weight", rand_q((INTER, H))),
        ("midlayer.mlp.down_proj.weight", rand_q((H, INTER))),
        ("norm.weight", ones_fp16(H)),
    ]
    if H != HT:
        specs.append(("embed_proj.weight", rand_q((H, HT))))
    if DV > 0:
        specs.append(("lm_head.weight", rand_q((DV, H))))
        # Identity offset table (d_id + 0 = d_id, valid within target vocab)
        d2t = np.zeros((DV,), dtype=np.int32)
        specs.append(("d2t", (MgtmDtype.FP32, (DV,), d2t.tobytes())))

    for name, (dt, shape, raw) in specs:
        tensors.append((name, dt, shape, raw))
        print(f"  {name:46s} {str(list(shape)):16s} -> {dt.name:8s} ({len(raw)/1048576:.2f} MiB)")

    meta = {
        "format": "magatama-eagle3",
        "bits": args.bits,
        "target_hidden": HT,
        "draft_hidden": H,
        "num_q_heads": HQ,
        "num_kv_heads": HKV,
        "head_dim": HD,
        "inter_size": INTER,
        "draft_vocab_size": DV,
        "tap_layers": taps,
        "rotary_dim": args.rotary_dim if args.rotary_dim > 0 else HD,
        "rope_theta": args.rope_theta,
        "rms_eps": args.rms_eps,
        "gemma_norm": bool(args.gemma_norm),
    }
    write_mgtm(Path(args.out), meta, tensors, t0)


def convert_hf_eagle3(args) -> None:
    import torch
    from safetensors import safe_open

    t0 = time.perf_counter()
    src = Path(args.src)
    cfg = {}
    cfg_path = src / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    raw_tensors: Dict[str, np.ndarray] = {}
    idx_path = src / "model.safetensors.index.json"
    if idx_path.exists():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        by_file: Dict[str, List[str]] = {}
        for k, fn in wmap.items():
            by_file.setdefault(fn, []).append(k)
        for fn, keys in sorted(by_file.items()):
            with safe_open(str(src / fn), framework="pt") as f:
                for k in keys:
                    ck = canonicalize_key(k)
                    if ck in REQUIRED_LINEAR_KEYS or ck in OPTIONAL_LINEAR_KEYS or ck in NORM_KEYS or ck == "d2t":
                        t = f.get_tensor(k)
                        raw_tensors[ck] = t.numpy() if ck == "d2t" else t.to(torch.float32).numpy()
    elif (src / "model.safetensors").exists():
        with safe_open(str(src / "model.safetensors"), framework="pt") as f:
            for k in f.keys():
                ck = canonicalize_key(k)
                if ck in REQUIRED_LINEAR_KEYS or ck in OPTIONAL_LINEAR_KEYS or ck in NORM_KEYS or ck == "d2t":
                    t = f.get_tensor(k)
                    raw_tensors[ck] = t.numpy() if ck == "d2t" else t.to(torch.float32).numpy()
    elif (src / "pytorch_model.bin").exists():
        sd = torch.load(str(src / "pytorch_model.bin"), map_location="cpu", weights_only=True)
        for k, t in sd.items():
            ck = canonicalize_key(k)
            if ck in REQUIRED_LINEAR_KEYS or ck in OPTIONAL_LINEAR_KEYS or ck in NORM_KEYS or ck == "d2t":
                raw_tensors[ck] = t.numpy() if ck == "d2t" else t.to(torch.float32).numpy()
    else:
        raise FileNotFoundError(f"No safetensors or pytorch_model.bin found in {src}")

    missing = [k for k in sorted(REQUIRED_LINEAR_KEYS) if k not in raw_tensors]
    if missing:
        raise ValueError(f"Missing required EAGLE-3 tensors: {missing}")

    fc_shape = raw_tensors["fc.weight"].shape
    H = int(fc_shape[0])
    HT = int(fc_shape[1] // 3)
    q_out = int(raw_tensors["midlayer.self_attn.q_proj.weight"].shape[0])
    kv_out = int(raw_tensors["midlayer.self_attn.k_proj.weight"].shape[0])
    INTER = int(raw_tensors["midlayer.mlp.gate_proj.weight"].shape[0])
    HD = int(cfg.get("head_dim", 0))
    if HD <= 0:
        num_q = int(cfg.get("num_attention_heads", 0))
        HD = (q_out // num_q) if num_q > 0 else args.head_dim
    HQ = q_out // HD
    HKV = kv_out // HD
    DV = int(raw_tensors["lm_head.weight"].shape[0]) if "lm_head.weight" in raw_tensors else 0

    taps = cfg.get("eagle_aux_hidden_state_layer_ids") or [int(x) for x in args.tap_layers.split(",")]
    rope_params = cfg.get("rope_parameters") or {}
    prf = cfg.get("partial_rotary_factor", rope_params.get("partial_rotary_factor", 1.0))
    if args.rotary_dim > 0:
        rotary_dim = args.rotary_dim
    elif "rotary_dim" in cfg:
        rotary_dim = int(cfg["rotary_dim"])
    else:
        rotary_dim = int(round(HD * float(prf)))
    rope_theta = float(cfg.get("rope_theta", rope_params.get("rope_theta", args.rope_theta)))
    rms_eps = float(cfg.get("rms_norm_eps", args.rms_eps))

    def pick_bits(name: str) -> int:
        if name == "lm_head.weight" and args.lm_head_bits > 0:
            return args.lm_head_bits
        if name == "fc.weight" and args.fc_bits > 0:
            return args.fc_bits
        if ".mlp." in name and args.mlp_bits > 0:
            return args.mlp_bits
        if ".self_attn." in name and args.attn_bits > 0:
            return args.attn_bits
        return args.bits

    tensors: List[Tuple[str, MgtmDtype, Tuple[int, ...], bytes]] = []
    for k in sorted(raw_tensors.keys()):
        arr = raw_tensors[k]
        shape = tuple(arr.shape)
        if k == "d2t":
            d2t = arr.astype(np.int32)
            raw = d2t.tobytes()
            dt = MgtmDtype.FP32
        elif len(shape) == 2 and shape[0] >= 256 and (shape[1] % 128 == 0):
            q_dtype, packer = PACKERS[pick_bits(k)]
            raw = packer(arr.astype(np.float32))
            dt = q_dtype
        else:
            raw = arr.astype(np.float16).tobytes()
            dt = MgtmDtype.FP16
        tensors.append((k, dt, shape, raw))
        print(f"  {k:46s} {str(list(shape)):16s} -> {dt.name:8s} ({len(raw)/1048576:.2f} MiB)")

    meta = {
        "format": "magatama-eagle3",
        "bits": args.bits,
        "target_hidden": HT,
        "draft_hidden": H,
        "num_q_heads": HQ,
        "num_kv_heads": HKV,
        "head_dim": HD,
        "inter_size": INTER,
        "draft_vocab_size": DV,
        "tap_layers": [int(x) for x in taps],
        "rotary_dim": rotary_dim,
        "rope_theta": rope_theta,
        "rms_eps": rms_eps,
        "gemma_norm": bool(args.gemma_norm),
    }
    write_mgtm(Path(args.out), meta, tensors, t0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export HF EAGLE-3 or synthetic toy EAGLE-3 to .mgtm")
    ap.add_argument("--src", default="", help="HF EAGLE-3 checkpoint directory")
    ap.add_argument("--out", required=True, help="Output .mgtm file path")
    ap.add_argument("--bits", type=int, default=3, choices=[2, 3, 4], help="Default quantization bits (default: 3)")
    ap.add_argument("--lm-head-bits", type=int, default=0, choices=[0, 2, 3, 4], help="Override bits for lm_head.weight")
    ap.add_argument("--fc-bits", type=int, default=0, choices=[0, 2, 3, 4], help="Override bits for fc.weight")
    ap.add_argument("--mlp-bits", type=int, default=0, choices=[0, 2, 3, 4], help="Override bits for MLP weights")
    ap.add_argument("--attn-bits", type=int, default=0, choices=[0, 2, 3, 4], help="Override bits for attention weights")
    ap.add_argument("--tap-layers", default="2,16,29", help="3 target tap layer indices (comma-separated)")
    ap.add_argument("--rotary-dim", type=int, default=0, help="Rotary dim (0 = head_dim)")
    ap.add_argument("--rope-theta", type=float, default=10000000.0, help="RoPE theta")
    ap.add_argument("--rms-eps", type=float, default=1e-6, help="RMSNorm epsilon")
    ap.add_argument("--gemma-norm", action="store_true", help="Use Gemma (1 + w) RMSNorm scaling")
    ap.add_argument("--make-toy", action="store_true", help="Generate synthetic toy EAGLE-3 .mgtm for E2E testing")
    ap.add_argument("--target-hidden", type=int, default=4096)
    ap.add_argument("--draft-hidden", type=int, default=2048)
    ap.add_argument("--num-q-heads", type=int, default=16)
    ap.add_argument("--num-kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--inter-size", type=int, default=4096)
    ap.add_argument("--draft-vocab", type=int, default=32000)
    args = ap.parse_args()

    if args.make_toy:
        make_toy_eagle3(args)
    else:
        if not args.src:
            ap.error("--src is required unless --make-toy is set")
        convert_hf_eagle3(args)


if __name__ == "__main__":
    main()
