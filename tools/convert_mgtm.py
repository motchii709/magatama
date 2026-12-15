#!/usr/bin/env python3
"""Low-RAM Disk-Streaming Qwen3.5-9B -> `.mgtm` (v1) Converter (Peak RAM < 1.5 GB)."""
from __future__ import annotations
import argparse, gc, hashlib, json, re, shutil, struct, time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
from safetensors import safe_open
from mgtm_convert_common import parse_model_config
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
    if name.endswith(".A_log") or name.endswith(".dt_bias") or name.endswith("linear_attn.norm.weight"):
        return MgtmDtype.FP32, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.SSM_PARAM, layer_idx
    if "norm" in name or "conv1d" in name or "bias" in name or "in_proj_a" in name or "in_proj_b" in name:
        return MgtmDtype.FP16, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.NORM_OR_BIAS, layer_idx
    if any(k in name for k in ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")):
        return MgtmDtype.Q3_DP4A, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.BODY, layer_idx
    return body_dtype, MgtmLocation.DEVICE_VRAM, MgtmTensorRole.BODY, layer_idx

def stream_encode_tensor(
    t_pt: torch.Tensor,
    dtype: MgtmDtype,
    out_f,
    stage_dir: Path,
    chunk_rows: int = 4096,
) -> Tuple[int, bytes]:
    """Stream-quantize a tensor directly to `out_f` with O(chunk_rows) peak RAM."""
    h = hashlib.sha256()
    if dtype == MgtmDtype.FP32:
        raw = np.ascontiguousarray(t_pt.to(torch.float32).numpy(), dtype=np.float32).tobytes()
        out_f.write(raw); h.update(raw)
        return len(raw), h.digest()
    if dtype == MgtmDtype.FP16:
        raw = np.ascontiguousarray(t_pt.to(torch.float16).numpy(), dtype=np.float16).tobytes()
        out_f.write(raw); h.update(raw)
        return len(raw), h.digest()
    pack_fn = {
        MgtmDtype.Q8_0: pack_q8_0,
        MgtmDtype.Q2_DP4A: pack_q2_dp4a,
        MgtmDtype.Q3_DP4A: pack_q3_dp4a,
        MgtmDtype.Q4_DP4A: pack_q4_dp4a,
    }[dtype]
    N = int(t_pt.shape[0])
    if t_pt.ndim != 2 or N <= chunk_rows:
        raw = pack_fn(t_pt.to(torch.float32).numpy())
        out_f.write(raw); h.update(raw)
        return len(raw), h.digest()

    K, g = int(t_pt.shape[1]), dtype_group_size(dtype)
    qh_tmp = stage_dir / "_qh.part"
    sc_tmp = stage_dir / "_sc.part"
    total_bytes = 0
    has_qh = (dtype == MgtmDtype.Q3_DP4A)
    fqh = open(qh_tmp, "wb") if has_qh else None
    try:
        with open(sc_tmp, "wb") as fsc:
            for r0 in range(0, N, chunk_rows):
                r1 = min(N, r0 + chunk_rows)
                sub = t_pt[r0:r1].to(torch.float32).numpy()
                ng = (r1 - r0) * (K // g)
                raw = pack_fn(sub)
                del sub
                if dtype == MgtmDtype.Q8_0:
                    ql, sc = raw[:ng * 32], raw[ng * 32:]
                elif dtype == MgtmDtype.Q2_DP4A:
                    ql, sc = raw[:ng * 16], raw[ng * 16:]
                elif dtype == MgtmDtype.Q3_DP4A:
                    ql, qh, sc = raw[:ng * 32], raw[ng * 32:ng * 48], raw[ng * 48:]
                    fqh.write(qh)
                else:  # Q4_DP4A
                    ql, sc = raw[:ng * 64], raw[ng * 64:]
                out_f.write(ql); h.update(ql); total_bytes += len(ql)
                fsc.write(sc)
                del raw
    finally:
        if fqh is not None:
            fqh.close()

    def _copy_part(part_path: Path) -> int:
        n = 0
        with open(part_path, "rb") as fin:
            while buf := fin.read(4 * 1024 * 1024):
                out_f.write(buf); h.update(buf); n += len(buf)
        part_path.unlink(missing_ok=True)
        return n

    if has_qh:
        total_bytes += _copy_part(qh_tmp)
    total_bytes += _copy_part(sc_tmp)
    return total_bytes, h.digest()

def convert_model(model_dir: Path, out_path: Path, body_dtype: MgtmDtype, embed_dtype: MgtmDtype) -> None:
    t0 = time.time()
    wmap: Dict[str, str] = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    hf_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    mcfg = parse_model_config(model_dir)
    shard_to_names, visual_skipped, mtp_skipped = {}, 0, 0
    for name, shard in wmap.items():
        if name.startswith("model.visual.") or ".visual." in name:
            visual_skipped += 1; continue
        if name.startswith("mtp."):
            # Issue #141: MTP weights are loaded separately via magatama_mtp_load, not from the main blob.
            mtp_skipped += 1; continue
        shard_to_names.setdefault(shard, []).append(name)
    total_tensors = sum(len(v) for v in shard_to_names.values())
    stage_dir = out_path.parent / (out_path.stem + ".mgtm_stage")
    if stage_dir.exists(): shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    vram_tmp, host_tmp = stage_dir / "vram.bin", stage_dir / "host.bin"
    vram_recs, host_recs = [], []
    vram_cur = host_cur = done = 0
    has_lm_head = ("lm_head.weight" in wmap)
    with open(vram_tmp, "wb") as fv, open(host_tmp, "wb") as fh:
        for shard_name in sorted(shard_to_names):
            with safe_open(str(model_dir / shard_name), framework="pt", device="cpu") as sf:
                for name in sorted(shard_to_names[shard_name]):
                    dtype, loc, role, lidx = classify_tensor(name, body_dtype, embed_dtype)
                    t_pt = sf.get_tensor(name)
                    shape = tuple(int(x) for x in t_pt.shape)
                    target_f = fv if loc == MgtmLocation.DEVICE_VRAM else fh
                    nb, sha = stream_encode_tensor(t_pt, dtype, target_f, stage_dir, chunk_rows=4096)
                    padded = align_up(nb, MGTM_ALIGN_BYTES)
                    pad = padded - nb
                    if pad:
                        target_f.write(b"\x00" * pad)
                    rec = {"name": name, "dtype": dtype, "location": loc, "role": role, "layer_idx": lidx, "shape": shape, "nbytes": nb, "padded": padded, "sha256": sha}
                    if loc == MgtmLocation.DEVICE_VRAM:
                        rec["rel_offset"] = vram_cur
                        vram_cur += padded; vram_recs.append(rec)
                    else:
                        rec["rel_offset"] = host_cur
                        host_cur += padded; host_recs.append(rec)
                    done += 1
                    if done % 25 == 0 or done == total_tensors or nb > 50_000_000:
                        print(f"  [{done:3d}/{total_tensors}] {name:50s} {dtype.name:7s} {nb/1048576:6.1f} MiB | VRAM={vram_cur/1048576:6.1f} Host={host_cur/1048576:6.1f} ({time.time()-t0:.1f}s)", flush=True)
                    # Tied embeddings support (e.g. Qwen3.5-4B): synthesize lm_head.weight from embed_tokens.weight
                    if not has_lm_head and name.endswith("embed_tokens.weight"):
                        lm_dtype, lm_loc, lm_role, lm_lidx = classify_tensor("lm_head.weight", body_dtype, embed_dtype)
                        lm_nb, lm_sha = stream_encode_tensor(t_pt, lm_dtype, fv, stage_dir, chunk_rows=4096)
                        lm_padded = align_up(lm_nb, MGTM_ALIGN_BYTES)
                        lm_pad = lm_padded - lm_nb
                        if lm_pad:
                            fv.write(b"\x00" * lm_pad)
                        vram_recs.append({
                            "name": "lm_head.weight", "dtype": lm_dtype, "location": lm_loc,
                            "role": lm_role, "layer_idx": lm_lidx, "shape": shape,
                            "nbytes": lm_nb, "padded": lm_padded, "sha256": lm_sha, "rel_offset": vram_cur,
                        })
                        vram_cur += lm_padded
                        print(f"  [TIED]    {'lm_head.weight':50s} {lm_dtype.name:7s} {lm_nb/1048576:6.1f} MiB | VRAM={vram_cur/1048576:6.1f} (from {name})", flush=True)
                    del t_pt
            gc.collect()
    all_recs = vram_recs + host_recs
    text_cfg = hf_cfg.get("text_config", hf_cfg)
    model_id = str(hf_cfg.get("_name_or_path") or model_dir.name)
    max_ctx_supported = int(text_cfg.get("max_position_embeddings", hf_cfg.get("max_position_embeddings", 262144)))
    meta = {
        "format": "magatama-mgtm-v1",
        "model_id": model_id,
        "model_name": mcfg["model_name"],
        "architecture": str(text_cfg.get("model_type", hf_cfg.get("model_type", "qwen3_5_hybrid"))),
        "num_hidden_layers": mcfg["num_hidden_layers"],
        "hidden_size": mcfg["hidden_size"],
        "intermediate_size": mcfg["intermediate_size"],
        "eos_token_ids": mcfg["eos_token_ids"],
        "tie_word_embeddings": mcfg["tie_word_embeddings"],
        "quant_profile": f"{body_dtype.name}_BODY_{embed_dtype.name}_EMBED",
        "vision_excluded": visual_skipped > 0,
        "visual_excluded_count": visual_skipped,
        "mtp_included": False,
        "mtp_excluded_count": mtp_skipped,
        "text_config": text_cfg,
        "body_dtype": body_dtype.name,
        "embed_dtype": embed_dtype.name,
        "max_ctx_supported": max_ctx_supported,
        "vram_bytes": vram_cur,
        "host_bytes": host_cur,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":"), sort_keys=True).encode("utf-8")
    name_blobs = [r["name"].encode("utf-8") for r in all_recs]
    strtab = b"".join(b + b"\x00" for b in name_blobs)
    meta_off = MGTM_HEADER_SIZE
    dir_off = align_up(meta_off + len(meta_bytes), MGTM_ALIGN_BYTES)
    dir_size = len(all_recs) * MGTM_TENSOR_DESC_SIZE
    str_off = align_up(dir_off + dir_size, MGTM_ALIGN_BYTES)
    vram_off = align_up(str_off + len(strtab), MGTM_ALIGN_BYTES)
    host_off = align_up(vram_off + vram_cur, MGTM_ALIGN_BYTES)
    file_size = host_off + host_cur
    dir_bytes, name_cur = bytearray(), 0
    for r, nb in zip(all_recs, name_blobs):
        abs_off = (vram_off if r["location"] == MgtmLocation.DEVICE_VRAM else host_off) + r["rel_offset"]
        s4 = list(r["shape"]) + [0] * (4 - len(r["shape"]))
        tflags = int(MgtmTensorFlags.ROW_MAJOR | MgtmTensorFlags.HAS_SHA256)
        dir_bytes.extend(TENSOR_DESC_STRUCT.pack(name_cur, len(nb), int(r["dtype"]), len(r["shape"]), int(r["location"]), int(r["role"]), dtype_group_size(r["dtype"]), tflags, int(r["layer_idx"]), s4[0], s4[1], s4[2], s4[3], abs_off, r["nbytes"], r["padded"], r["sha256"], b"\x00"*16))
        name_cur += len(nb) + 1
    flags = MgtmHeaderFlags.HAS_TENSOR_SHA256
    if any(r["name"].startswith("mtp.") for r in all_recs):
        flags |= MgtmHeaderFlags.HAS_MTP
    if host_cur > 0:
        flags |= MgtmHeaderFlags.HAS_HOST_EMBED
    if visual_skipped > 0:
        flags |= MgtmHeaderFlags.VISION_EXCLUDED
    hdr_prefix = struct.pack("<8sIIIIQQQQQQQQQQQ", MGTM_MAGIC, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, int(flags), len(all_recs), file_size, meta_off, len(meta_bytes), dir_off, dir_size, str_off, len(strtab), vram_off, vram_cur, host_off, host_cur)
    h_meta = hashlib.sha256()
    h_meta.update(hdr_prefix); h_meta.update(meta_bytes); h_meta.update(dir_bytes); h_meta.update(strtab)
    header_meta_sha256 = h_meta.digest()
    def pack_hdr(fsha: bytes) -> bytes:
        return HEADER_STRUCT.pack(MGTM_MAGIC, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, int(flags), len(all_recs), file_size, meta_off, len(meta_bytes), dir_off, dir_size, str_off, len(strtab), vram_off, vram_cur, host_off, host_cur, header_meta_sha256, fsha, b"\x00"*80)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h_file = hashlib.sha256()
    def wh(f, b: bytes): f.write(b); h_file.update(b)
    with open(out_path, "wb") as fout:
        wh(fout, pack_hdr(b"\x00"*32)); wh(fout, meta_bytes)
        wh(fout, b"\x00"*(dir_off-(meta_off+len(meta_bytes)))); wh(fout, bytes(dir_bytes))
        wh(fout, b"\x00"*(str_off-(dir_off+dir_size))); wh(fout, strtab)
        wh(fout, b"\x00"*(vram_off-(str_off+len(strtab))))
        for tmp in (vram_tmp, host_tmp):
            with open(tmp, "rb") as fin:
                while buf := fin.read(16*1024*1024): wh(fout, buf)
    fsha = h_file.digest()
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
