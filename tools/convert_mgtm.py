#!/usr/bin/env python3
"""Low-RAM Disk-Streaming Qwen3.5-9B -> `.mgtm` (v1) Converter (Peak RAM < 1.2 GB)."""
from __future__ import annotations
import argparse, gc, hashlib, json, re, shutil, time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
from safetensors import safe_open
from mgtm_format import (
    HEADER_STRUCT, MGTM_ALIGN_BYTES, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE,
    MGTM_MAGIC, MGTM_TENSOR_DESC_SIZE, TENSOR_DESC_STRUCT,
    MgtmDtype, MgtmHeaderFlags, MgtmLocation, MgtmTensorFlags, MgtmTensorRole,
    align_up, dtype_group_size, pack_q2_dp4a, pack_q3_dp4a, pack_q4_dp4a, pack_q8_0,
)

LAYER_RE = re.compile(r"\.layers\.(\d+)\.")

def classify_tensor(name: str, body_dtype: MgtmDtype, embed_dtype: MgtmDtype) -> Tuple[MgtmDtype, MgtmLocation, MgtmTensorRole, int]:
    m = LAYER_RE.search(name)
    layer_idx = int(m.group(1)) if m else -1
    if name.endswith("embed_tokens.weight"):
        return embed_dtype, MgtmLocation.HOST_PINNED, MgtmTensorRole.EMBED_TOKENS, -1
    if name == "lm_head.weight":
        return MgtmDtype.Q4_DP4A, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.LM_HEAD, -1
    if name.startswith("mtp."):
        if "norm" in name or "bias" in name:
            return MgtmDtype.FP16, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.MTP_HEAD, layer_idx
        return MgtmDtype.Q4_DP4A, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.MTP_HEAD, layer_idx
    if name.endswith(".A_log") or name.endswith(".dt_bias") or name.endswith("linear_attn.norm.weight"):
        return MgtmDtype.FP32, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.SSM_PARAM, layer_idx
    if "norm" in name or "conv1d" in name or "bias" in name or "in_proj_a" in name or "in_proj_b" in name:
        return MgtmDtype.FP16, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.NORM_OR_BIAS, layer_idx
    if any(k in name for k in ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")):
        return MgtmDtype.Q3_DP4A, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.BODY, layer_idx
    return body_dtype, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.BODY, layer_idx

def encode_chunked(t_pt: torch.Tensor, dtype: MgtmDtype, chunk_rows: int = 4096) -> bytes:
    if dtype == MgtmDtype.FP32:
        return np.ascontiguousarray(t_pt.to(torch.float32).numpy(), dtype=np.float32).tobytes()
    if dtype == MgtmDtype.FP16:
        return np.ascontiguousarray(t_pt.to(torch.float16).numpy(), dtype=np.float16).tobytes()
    N = int(t_pt.shape[0])
    if t_pt.ndim != 2 or N <= chunk_rows:
        arr = t_pt.to(torch.float32).numpy()
        return {MgtmDtype.Q8_0: pack_q8_0, MgtmDtype.Q2_DP4A: pack_q2_dp4a, MgtmDtype.Q3_DP4A: pack_q3_dp4a, MgtmDtype.Q4_DP4A: pack_q4_dp4a}[dtype](arr)
    ql_p, qh_p, sc_p = [], [], []
    K, g = int(t_pt.shape[1]), dtype_group_size(dtype)
    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        sub = t_pt[r0:r1].to(torch.float32).numpy()
        ng = (r1 - r0) * (K // g)
        if dtype == MgtmDtype.Q8_0:
            raw = pack_q8_0(sub); ql_p.append(raw[:ng*32]); sc_p.append(raw[ng*32:])
        elif dtype == MgtmDtype.Q2_DP4A:
            raw = pack_q2_dp4a(sub); ql_p.append(raw[:ng*16]); sc_p.append(raw[ng*16:])
        elif dtype == MgtmDtype.Q3_DP4A:
            raw = pack_q3_dp4a(sub); ql_p.append(raw[:ng*32]); qh_p.append(raw[ng*32:ng*48]); sc_p.append(raw[ng*48:])
        elif dtype == MgtmDtype.Q4_DP4A:
            raw = pack_q4_dp4a(sub); ql_p.append(raw[:ng*64]); sc_p.append(raw[ng*64:])
        del sub
    return b"".join(ql_p) + b"".join(qh_p) + b"".join(sc_p)

def convert_model(model_dir: Path, out_path: Path, body_dtype: MgtmDtype, embed_dtype: MgtmDtype) -> None:
    t0 = time.time()
    weight_map: Dict[str, str] = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    hf_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    shard_to_names: Dict[str, List[str]] = {}
    visual_skipped = 0
    for name, shard in weight_map.items():
        if name.startswith("model.visual.") or ".visual." in name:
            visual_skipped += 1; continue
        shard_to_names.setdefault(shard, []).append(name)
    total_tensors = sum(len(v) for v in shard_to_names.values())
    print(f"[convert] {total_tensors} text/MTP tensors across {len(shard_to_names)} shards (excluded {visual_skipped} visual)", flush=True)
    stage_dir = out_path.parent / (out_path.stem + ".mgtm_stage")
    if stage_dir.exists(): shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    vram_tmp, host_tmp = stage_dir / "vram.bin", stage_dir / "host.bin"
    vram_recs, host_recs = [], []
    vram_cur = host_cur = done = 0
    with open(vram_tmp, "wb") as fv, open(host_tmp, "wb") as fh:
        for shard_name in sorted(shard_to_names):
            print(f"[convert] Shard {shard_name} ({len(shard_to_names[shard_name])} tensors)...", flush=True)
            with safe_open(str(model_dir / shard_name), framework="pt", device="cpu") as sf:
                for name in sorted(shard_to_names[shard_name]):
                    dtype, loc, role, lidx = classify_tensor(name, body_dtype, embed_dtype)
                    t_pt = sf.get_tensor(name)
                    shape = tuple(int(x) for x in t_pt.shape)
                    payload = encode_chunked(t_pt, dtype, chunk_rows=4096)
                    del t_pt
                    t_sha = hashlib.sha256(payload).digest()
                    nbytes = len(payload)
                    pad = align_up(nbytes, MGTM_ALIGN_BYTES) - nbytes
                    rec = {"name": name, "dtype": dtype, "location": loc, "role": role, "layer_idx": lidx, "shape": shape, "nbytes": nbytes, "sha256": t_sha}
                    if loc == MgtmLocation.DEVICE_VRAM:
                        rec["rel_offset"] = vram_cur; fv.write(payload)
                        if pad: fv.write(b"\x00" * pad)
                        vram_cur += nbytes + pad; vram_recs.append(rec)
                    else:
                        rec["rel_offset"] = host_cur; fh.write(payload)
                        if pad: fh.write(b"\x00" * pad)
                        host_cur += nbytes + pad; host_recs.append(rec)
                    del payload; done += 1
                    if done % 25 == 0 or done == total_tensors or nbytes > 50_000_000:
                        print(f"  [{done:3d}/{total_tensors}] {name:50s} {dtype.name:7s} {nbytes/1048576:6.1f} MiB | VRAM={vram_cur/1048576:6.1f} Host={host_cur/1048576:6.1f} ({time.time()-t0:.1f}s)", flush=True)
            gc.collect()
    all_recs = vram_recs + host_recs
    meta = {"format": "magatama-mgtm-v1", "model_id": "Qwen/Qwen3.5-9B", "architecture": "qwen3_5_hybrid", "visual_excluded_count": visual_skipped, "text_config": hf_cfg.get("text_config", hf_cfg), "body_dtype": body_dtype.name, "embed_dtype": embed_dtype.name, "max_ctx_supported": 262144, "vram_bytes": vram_cur, "host_bytes": host_cur}
    meta_bytes = json.dumps(meta, separators=(",", ":"), sort_keys=True).encode("utf-8")
    meta_sha = hashlib.sha256(meta_bytes).digest()
    name_blobs = [r["name"].encode("utf-8") for r in all_recs]
    strtab = b"".join(b + b"\x00" for b in name_blobs)
    meta_off = MGTM_HEADER_SIZE
    desc_off = align_up(meta_off + len(meta_bytes), MGTM_ALIGN_BYTES)
    desc_size = len(all_recs) * MGTM_TENSOR_DESC_SIZE
    str_off = align_up(desc_off + desc_size, MGTM_ALIGN_BYTES)
    vram_off = align_up(str_off + len(strtab), MGTM_ALIGN_BYTES)
    host_off = align_up(vram_off + vram_cur, MGTM_ALIGN_BYTES)
    file_size = host_off + host_cur
    descs, name_cur = bytearray(), 0
    for r, nb in zip(all_recs, name_blobs):
        abs_off = (vram_off if r["location"] == MgtmLocation.DEVICE_VRAM else host_off) + r["rel_offset"]
        s4 = list(r["shape"]) + [1] * (4 - len(r["shape"]))
        descs += TENSOR_DESC_STRUCT.pack(name_cur, len(nb), int(r["dtype"]), int(r["location"]), int(r["role"]), len(r["shape"]), int(r["layer_idx"]), int(MgtmTensorFlags.NONE), s4[0], s4[1], s4[2], s4[3], abs_off, r["nbytes"], dtype_group_size(r["dtype"]), 0, r["sha256"], b"\x00"*16)
        name_cur += len(nb) + 1
    flags = MgtmHeaderFlags.HAS_MTP_HEAD | MgtmHeaderFlags.VISUAL_EXCLUDED | MgtmHeaderFlags.EMBED_HOST_PINNED
    def pack_hdr(fsha: bytes) -> bytes:
        return HEADER_STRUCT.pack(MGTM_MAGIC, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, int(flags), MGTM_ALIGN_BYTES, 0, file_size, len(all_recs), meta_off, len(meta_bytes), desc_off, desc_size, str_off, len(strtab), vram_off, vram_cur, host_off, host_cur, meta_sha, fsha, b"\x00"*72)
    print(f"[convert] Assembling {out_path} ({file_size/1048576:.1f} MiB)...", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    def wh(f, b: bytes): f.write(b); h.update(b)
    def pad_to(f, c: int, t: int) -> int:
        if t > c: wh(f, b"\x00"*(t-c))
        return t
    with open(out_path, "wb") as fout:
        wh(fout, pack_hdr(b"\x00"*32)); cur = MGTM_HEADER_SIZE
        wh(fout, meta_bytes); cur += len(meta_bytes)
        cur = pad_to(fout, cur, desc_off); wh(fout, bytes(descs)); cur += len(descs)
        cur = pad_to(fout, cur, str_off); wh(fout, strtab); cur += len(strtab)
        cur = pad_to(fout, cur, vram_off)
        for tmp, tgt in ((vram_tmp, host_off), (host_tmp, file_size)):
            with open(tmp, "rb") as fin:
                while buf := fin.read(16*1024*1024): wh(fout, buf); cur += len(buf)
            cur = pad_to(fout, cur, tgt)
    fsha = h.digest()
    with open(out_path, "r+b") as fout: fout.seek(0); fout.write(pack_hdr(fsha))
    shutil.rmtree(stage_dir, ignore_errors=True)
    print(f"[DONE] {out_path} | tensors={len(all_recs)} | VRAM={vram_cur/1048576:.2f} MiB | Host={host_cur/1048576:.2f} MiB | Total={file_size/1048576:.2f} MiB | sha256={fsha.hex()} | elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--body-dtype", choices=["Q2_DP4A", "Q3_DP4A", "Q4_DP4A"], default="Q2_DP4A")
    ap.add_argument("--embed-dtype", choices=["Q8_0", "FP16"], default="Q8_0")
    a = ap.parse_args()
    convert_model(a.model_dir, a.output, MgtmDtype[a.body_dtype], MgtmDtype[a.embed_dtype])
