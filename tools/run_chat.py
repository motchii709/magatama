#!/usr/bin/env python3
"""Magatama End-to-End Qwen3.5-9B Inference & tok/s Benchmark Runner (via magatama_cuda.dll)."""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path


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


def main() -> int:
    ap = argparse.ArgumentParser(description="Magatama End-to-End Inference Runner")
    ap.add_argument("--dll", default=r"G:\Playgrounds\magatama\build\magatama_cuda.dll")
    ap.add_argument("--mgtm", default=r"E:\LLM\models\qwen3.5-9b-magatama-v1.mgtm")
    ap.add_argument("--tokenizer", default=r"E:\LLM\models\qwen3.5-9b\tokenizer.json")
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--prompt", default="こんにちは！自己紹介を短くお願いします。")
    ap.add_argument("--raw-prompt", action="store_true", help="Skip Qwen chat template")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)

    dll = ctypes.CDLL(args.dll)
    dll.magatama_model_load.argtypes = [
        ctypes.c_char_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(MgtmModelInfo)
    ]
    dll.magatama_model_load.restype = ctypes.c_int32
    dll.magatama_model_free.argtypes = [ctypes.c_void_p]
    dll.magatama_model_reset.argtypes = [ctypes.c_void_p]
    dll.magatama_model_reset.restype = ctypes.c_int32
    dll.magatama_model_step.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
    ]
    dll.magatama_model_step.restype = ctypes.c_int32

    handle = ctypes.c_void_p()
    info = MgtmModelInfo()
    t0 = time.perf_counter()
    rc = dll.magatama_model_load(args.mgtm.encode("utf-8"), args.max_ctx, ctypes.byref(handle), ctypes.byref(info))
    load_s = time.perf_counter() - t0
    if rc != 0:
        print(f"[ERROR] magatama_model_load failed: rc={rc}", file=sys.stderr)
        return 1

    print(
        f"[LOADED in {load_s:.2f}s] layers={info.num_layers} hidden={info.hidden_size} "
        f"vocab={info.vocab_size} max_ctx={info.max_ctx}\n"
        f"  VRAM weights={info.vram_weights_bytes/1048576:.1f} MiB | "
        f"VRAM state+KV={info.vram_state_kv_bytes/1048576:.1f} MiB | "
        f"Host embed={info.host_embed_bytes/1048576:.1f} MiB | "
        f"Free VRAM after load={info.free_vram_after_load/1048576:.1f} MiB",
        flush=True,
    )

    if args.raw_prompt:
        full_prompt = args.prompt
    else:
        full_prompt = f"<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    prompt_ids = tok.encode(full_prompt).ids
    print(f"Prompt tokens: {len(prompt_ids)} | Max new tokens: {args.max_new_tokens}", flush=True)

    next_tok = ctypes.c_int32(0)
    step_ms = ctypes.c_float(0.0)
    prefill_gpu_ms = 0.0
    t_prefill0 = time.perf_counter()

    for pos, tid in enumerate(prompt_ids):
        compute_logits = 1 if (pos == len(prompt_ids) - 1) else 0
        rc = dll.magatama_model_step(handle, int(tid), pos, compute_logits, ctypes.byref(next_tok), ctypes.byref(step_ms))
        if rc != 0:
            print(f"[ERROR] prefill step failed at pos={pos}: rc={rc}", file=sys.stderr)
            dll.magatama_model_free(handle)
            return 1
        prefill_gpu_ms += step_ms.value

    ttft_ms = (time.perf_counter() - t_prefill0) * 1000.0
    generated = [next_tok.value]
    eos_ids = {248044, 248046}  # <|endoftext|>, <|im_end|>

    decode_gpu_ms = 0.0
    t_dec0 = time.perf_counter()
    pos = len(prompt_ids)
    for _ in range(args.max_new_tokens - 1):
        if generated[-1] in eos_ids or pos >= args.max_ctx:
            break
        rc = dll.magatama_model_step(handle, int(generated[-1]), pos, 1, ctypes.byref(next_tok), ctypes.byref(step_ms))
        if rc != 0:
            print(f"[ERROR] decode step failed at pos={pos}: rc={rc}", file=sys.stderr)
            break
        decode_gpu_ms += step_ms.value
        generated.append(next_tok.value)
        pos += 1

    decode_wall_s = time.perf_counter() - t_dec0
    n_dec = max(1, len(generated) - 1)
    dec_gpu_tok_s = (n_dec * 1000.0 / decode_gpu_ms) if decode_gpu_ms > 0 else 0.0
    dec_wall_tok_s = (n_dec / decode_wall_s) if decode_wall_s > 0 else 0.0
    prefill_tok_s = (len(prompt_ids) * 1000.0 / prefill_gpu_ms) if prefill_gpu_ms > 0 else 0.0

    text = tok.decode(generated, skip_special_tokens=False)
    print("\n=== GENERATED OUTPUT ===", flush=True)
    print(text, flush=True)
    print("========================", flush=True)
    print(
        f"[BENCH] TTFT={ttft_ms:.1f} ms | Prefill={prefill_tok_s:.2f} tok/s ({len(prompt_ids)} tok) | "
        f"Decode GPU={dec_gpu_tok_s:.2f} tok/s ({decode_gpu_ms/n_dec:.2f} ms/tok) | "
        f"Decode Wall={dec_wall_tok_s:.2f} tok/s ({n_dec} tok)",
        flush=True,
    )

    dll.magatama_model_free(handle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
