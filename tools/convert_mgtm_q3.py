#!/usr/bin/env python3
"""Crash-Free Pure-IO + GPU-Accelerated Qwen3.5-9B -> .mgtm v1 (All-Q3_DP4A, 2.90 GiB VRAM)."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from mgtm_convert_common import (
    classify_tensor_profile,
    pack_q3_dp4a_gpu,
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


def classify_tensor(name: str, shape: Tuple[int, ...]) -> Tuple[MgtmDtype, MgtmLocation, MgtmTensorRole, int] | None:
    return classify_tensor_profile(name, shape, "q3")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path(r"E:\LLM\models\qwen3.5-9b"))
    ap.add_argument("--output", type=Path, default=Path(r"E:\LLM\models\qwen3.5-9b-magatama-q3.mgtm"))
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
            cls = classify_tensor(k, shape)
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

    mcfg = parse_model_config(args.model_dir)
    meta = {
        "model_name": mcfg["model_name"],
        "num_hidden_layers": mcfg["num_hidden_layers"],
        "hidden_size": mcfg["hidden_size"],
        "intermediate_size": mcfg["intermediate_size"],
        "eos_token_ids": mcfg["eos_token_ids"],
        "tie_word_embeddings": mcfg["tie_word_embeddings"],
        "max_ctx_supported": mcfg["max_ctx_supported"],
        "quant_profile": "ALL_Q3_DP4A_3.125bpw",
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
                    if dt == MgtmDtype.Q3_DP4A:
                        payload = pack_q3_dp4a_gpu(fin, p["src_off"], p["st_dtype"], p["shape"], device)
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
