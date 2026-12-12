#!/usr/bin/env python3
"""Export MTP (mtp.*) or DFlash draft weights to Magatama .mgtm format (Q2_DP4A / Q3_DP4A / Q4_DP4A)."""
import argparse, hashlib, json, os, struct, time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="HF model dir containing safetensors")
    ap.add_argument("--out", required=True, help="Output .mgtm file path")
    ap.add_argument("--prefix", default="mtp.", help="Key prefix filter (empty for all)")
    ap.add_argument("--bits", type=int, default=3, choices=[2, 3, 4])
    args = ap.parse_args()

    src = Path(args.src)
    idx_path = src / "model.safetensors.index.json"
    if idx_path.exists():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shards = {}
        for k, v in wmap.items():
            if not args.prefix or k.startswith(args.prefix):
                shards.setdefault(v, []).append(k)
    else:
        st_path = src / "model.safetensors"
        with safe_open(str(st_path), framework="pt") as f:
            shards = {"model.safetensors": [k for k in f.keys() if not args.prefix or k.startswith(args.prefix)]}

    q_dtype, packer = PACKERS[args.bits]
    tensors = []  # (name, dtype, shape, raw_bytes)
    t0 = time.perf_counter()
    for fn, keys in sorted(shards.items()):
        with safe_open(str(src / fn), framework="pt") as f:
            for k in sorted(keys):
                t = f.get_tensor(k)
                shape = tuple(t.shape)
                arr = t.to(torch.float32).numpy()
                if len(shape) == 2 and shape[0] >= 512 and (shape[1] % 128 == 0):
                    raw = packer(arr)
                    dt = q_dtype
                else:
                    raw = arr.astype(np.float16).tobytes()
                    dt = MgtmDtype.FP16
                tensors.append((k, dt, shape, raw))
                print(f"  {k:50s} {str(list(shape)):16s} -> {dt.name:8s} ({len(raw)/1048576:.2f} MiB)")

    # Build .mgtm layout
    meta = json.dumps({"format": "magatama-drafter", "prefix": args.prefix, "bits": args.bits}).encode("utf-8")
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
        descs.append(TENSOR_DESC_STRUCT.pack(
            noff, nlen, int(dt), len(shape), int(MgtmLocation.DEVICE_VRAM),
            int(MgtmTensorRole.BODY), dtype_group_size(dt),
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
    # Issue #49: Stage 1 header_meta_sha256 = SHA256(header[0:112] || meta || dir || strtab)
    hsha = hashlib.sha256(hdr_zero[0:112] + meta + dir_bytes + bytes(strtab)).digest()
    hdr_stage2 = HEADER_STRUCT.pack(
        MGTM_MAGIC, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, hdr_flags,
        len(tensors), file_size, meta_off, len(meta), dir_off, dir_size,
        str_off, len(strtab), vram_off, vram_size, host_off, 0,
        hsha, b"\x00" * 32, b"\x00" * 80
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray(file_size)
    buf[0:MGTM_HEADER_SIZE] = hdr_stage2
    buf[meta_off:meta_off + len(meta)] = meta
    buf[dir_off:dir_off + len(dir_bytes)] = dir_bytes
    buf[str_off:str_off + len(strtab)] = strtab
    buf[vram_off:vram_off + vram_size] = vram_buf

    # Stage 3 file_sha256 = SHA256(entire file with header[144:176] zeroed)
    fsha = hashlib.sha256(buf).digest()
    hdr_final = HEADER_STRUCT.pack(
        MGTM_MAGIC, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, hdr_flags,
        len(tensors), file_size, meta_off, len(meta), dir_off, dir_size,
        str_off, len(strtab), vram_off, vram_size, host_off, 0,
        hsha, fsha, b"\x00" * 80
    )
    buf[0:MGTM_HEADER_SIZE] = hdr_final
    out_path.write_bytes(buf)

    # Round-trip self-check
    chk_h = hashlib.sha256(bytes(buf[0:112]) + bytes(buf[meta_off:meta_off+len(meta)]) + bytes(buf[dir_off:dir_off+dir_size]) + bytes(buf[str_off:str_off+len(strtab)])).digest()
    chk_f = hashlib.sha256(bytes(buf[0:144]) + b"\x00" * 32 + bytes(buf[176:])).digest()
    if chk_h != hsha or chk_f != fsha:
        raise RuntimeError("MGTM SHA-256 self-check failed")
    print(f"Wrote {out_path} ({file_size/1048576:.2f} MiB, {len(tensors)} tensors, SHA256 verified) in {time.perf_counter()-t0:.2f}s")

if __name__ == "__main__":
    main()
