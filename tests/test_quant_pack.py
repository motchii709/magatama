#!/usr/bin/env python3
"""CPU-only unit tests for Magatama quantization packers, `.mgtm` v1 integrity
verification, config parsing, and DP4A unpack equivalence (no GPU required).
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from kl_check import parse_mgtm_index, unpack_mgtm_row_slice, unpack_mgtm_tensor  # noqa: E402
from mgtm_convert_common import (  # noqa: E402
    compute_file_sha256_streaming,
    parse_model_config,
    raw_to_f32_np,
)
from mgtm_format import (  # noqa: E402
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
    pack_q2_dp4a,
    pack_q3_dp4a,
    pack_q4_dp4a,
    pack_q8_0,
)


def _write_synthetic_mgtm(path: Path, weight: np.ndarray, dtype: MgtmDtype) -> None:
    pack_map = {
        MgtmDtype.Q2_DP4A: pack_q2_dp4a,
        MgtmDtype.Q3_DP4A: pack_q3_dp4a,
        MgtmDtype.Q4_DP4A: pack_q4_dp4a,
        MgtmDtype.Q8_0: pack_q8_0,
    }
    payload = pack_map[dtype](weight)
    tsha = hashlib.sha256(payload).digest()
    meta_bytes = json.dumps({"model_name": "synthetic-test"}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    name_b = b"test.weight"
    strtab = name_b + b"\x00"

    meta_off = MGTM_HEADER_SIZE
    dir_off = align_up(meta_off + len(meta_bytes))
    dir_sz = MGTM_TENSOR_DESC_SIZE
    str_off = align_up(dir_off + dir_sz)
    vram_off = align_up(str_off + len(strtab))
    padded = align_up(len(payload))
    vram_sz = padded
    host_off = align_up(vram_off + vram_sz)
    host_sz = 0
    fsize = host_off

    flags = int(MgtmHeaderFlags.HAS_TENSOR_SHA256 | MgtmHeaderFlags.GSQ_RCO_CALIBRATED)
    tflags = int(MgtmTensorFlags.ROW_MAJOR | MgtmTensorFlags.HAS_SHA256 | MgtmTensorFlags.GSQ_RCO_APPLIED)
    dir_bytes = TENSOR_DESC_STRUCT.pack(
        0, len(name_b), int(dtype), 2,
        int(MgtmLocation.DEVICE_VRAM), int(MgtmTensorRole.BODY), dtype_group_size(dtype),
        tflags, 0,
        weight.shape[0], weight.shape[1], 0, 0,
        vram_off, len(payload), padded, tsha, b"\x00" * 16,
    )
    hdr_prefix = struct.pack(
        "<8sIIIIQQQQQQQQQQQ",
        MGTM_MAGIC, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, flags,
        1, fsize,
        meta_off, len(meta_bytes),
        dir_off, dir_sz,
        str_off, len(strtab),
        vram_off, vram_sz,
        host_off, host_sz,
    )
    h_meta = hashlib.sha256()
    h_meta.update(hdr_prefix)
    h_meta.update(meta_bytes)
    h_meta.update(dir_bytes)
    h_meta.update(strtab)
    header_meta_sha = h_meta.digest()

    hdr_zero = HEADER_STRUCT.pack(
        MGTM_MAGIC, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, flags,
        1, fsize,
        meta_off, len(meta_bytes),
        dir_off, dir_sz,
        str_off, len(strtab),
        vram_off, vram_sz,
        host_off, host_sz,
        header_meta_sha, b"\x00" * 32, b"\x00" * 80,
    )
    with open(path, "wb") as f:
        f.truncate(fsize)
        f.seek(0)
        f.write(hdr_zero)
        f.seek(meta_off)
        f.write(meta_bytes)
        f.seek(dir_off)
        f.write(dir_bytes)
        f.seek(str_off)
        f.write(strtab)
        f.seek(vram_off)
        f.write(payload)

    with open(path, "rb") as f:
        file_sha = compute_file_sha256_streaming(f, fsize)

    hdr_final = HEADER_STRUCT.pack(
        MGTM_MAGIC, MGTM_FORMAT_VERSION, MGTM_HEADER_SIZE, flags,
        1, fsize,
        meta_off, len(meta_bytes),
        dir_off, dir_sz,
        str_off, len(strtab),
        vram_off, vram_sz,
        host_off, host_sz,
        header_meta_sha, file_sha, b"\x00" * 80,
    )
    with open(path, "r+b") as f:
        f.seek(0)
        f.write(hdr_final)


class TestQuantPack(unittest.TestCase):
    def test_roundtrip_accuracy_and_sizes(self) -> None:
        rng = np.random.default_rng(1234)
        w = (rng.standard_normal((16, 128)).astype(np.float32) * 0.1)
        specs = [
            (MgtmDtype.Q2_DP4A, pack_q2_dp4a, 0.90, 0.45),
            (MgtmDtype.Q3_DP4A, pack_q3_dp4a, 0.97, 0.25),
            (MgtmDtype.Q4_DP4A, pack_q4_dp4a, 0.992, 0.13),
            (MgtmDtype.Q8_0, pack_q8_0, 0.9999, 0.015),
        ]
        for dt, fn, min_cos, max_rel_l2 in specs:
            raw = fn(w)
            self.assertEqual(len(raw), calc_tensor_bytes(dt, w.shape))
            rec = unpack_mgtm_tensor(raw, dt, w.shape)
            cos = float(np.sum(w * rec) / (np.linalg.norm(w) * np.linalg.norm(rec) + 1e-12))
            rel_l2 = float(np.linalg.norm(w - rec) / (np.linalg.norm(w) + 1e-12))
            self.assertGreaterEqual(cos, min_cos, f"{dt.name} cos={cos:.6f}")
            self.assertLessEqual(rel_l2, max_rel_l2, f"{dt.name} rel_l2={rel_l2:.6f}")

    def test_golden_exact_odd_grid_vectors(self) -> None:
        # Exact odd-grid levels should pack and unpack with ~0 error and deterministic bytes.
        # Q2 odd grid: {-3, -1, +1, +3} * s
        q2_in = np.tile(np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float32), (1, 16))
        q2_raw = pack_q2_dp4a(q2_in)
        q2_rec = unpack_mgtm_tensor(q2_raw, MgtmDtype.Q2_DP4A, (1, 64))
        self.assertLess(float(np.max(np.abs(q2_in - q2_rec))), 1e-3)
        # First 4 uint32 words must all equal 0xFFAA5500 (lane0=0, lane1=1, lane2=2, lane3=3 across all 4 subs)
        words = np.frombuffer(q2_raw[:16], dtype=np.uint32)
        self.assertTrue(np.all(words == 0xFFAA5500), f"Unexpected Q2 golden words: {[hex(int(x)) for x in words]}")

        # Q3 odd grid: {-7, -5, -3, -1, +1, +3, +5, +7} * s
        q3_in = np.tile(np.array([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0], dtype=np.float32), (1, 16))
        q3_raw = pack_q3_dp4a(q3_in)
        q3_rec = unpack_mgtm_tensor(q3_raw, MgtmDtype.Q3_DP4A, (1, 128))
        self.assertLess(float(np.max(np.abs(q3_in - q3_rec))), 1e-3)

        # Q4 odd grid: {-15, -13, ..., +15} * s
        q4_in = np.tile(np.arange(-15, 16, 2, dtype=np.float32), (1, 8))
        q4_raw = pack_q4_dp4a(q4_in)
        q4_rec = unpack_mgtm_tensor(q4_raw, MgtmDtype.Q4_DP4A, (1, 128))
        self.assertLess(float(np.max(np.abs(q4_in - q4_rec))), 2e-3)

    def test_raw_to_f32_bf16_f16_f32_equivalence(self) -> None:
        vals = np.array([[0.5, -1.25, 2.0, 0.0]], dtype=np.float32)
        f32_bytes = vals.tobytes()
        f16_bytes = vals.astype(np.float16).tobytes()
        bf16_bytes = (vals.view(np.uint32) >> 16).astype(np.uint16).tobytes()
        np.testing.assert_allclose(raw_to_f32_np(f32_bytes, "F32", (1, 4)), vals, atol=0)
        np.testing.assert_allclose(raw_to_f32_np(f16_bytes, "F16", (1, 4)), vals, atol=0)
        np.testing.assert_allclose(raw_to_f32_np(bf16_bytes, "BF16", (1, 4)), vals, atol=0)

    def test_mgtm_integrity_row_slice_and_corruption_detection(self) -> None:
        rng = np.random.default_rng(99)
        w = (rng.standard_normal((8, 128)).astype(np.float32) * 0.05)
        with tempfile.TemporaryDirectory() as td:
            for dt in (MgtmDtype.Q2_DP4A, MgtmDtype.Q3_DP4A, MgtmDtype.Q4_DP4A, MgtmDtype.Q8_0):
                p = Path(td) / f"ok_{dt.name}.mgtm"
                _write_synthetic_mgtm(p, w, dt)
                meta, tensors, flags = parse_mgtm_index(p, verify_file_sha=True)
                self.assertEqual(meta["model_name"], "synthetic-test")
                self.assertTrue(flags & int(MgtmHeaderFlags.GSQ_RCO_CALIBRATED))
                self.assertTrue(tensors[0]["flags"] & int(MgtmTensorFlags.GSQ_RCO_APPLIED))
                with open(p, "rb") as fm:
                    fm.seek(tensors[0]["data_offset"])
                    full = unpack_mgtm_tensor(fm.read(tensors[0]["data_bytes"]), dt, w.shape)
                    sliced = unpack_mgtm_row_slice(fm, tensors[0], 2, 6)
                np.testing.assert_allclose(sliced, full[2:6], atol=0)

                # Flip one payload byte -> Stage 3 file_sha256 must fail!
                bad = bytearray(p.read_bytes())
                bad[tensors[0]["data_offset"] + 3] ^= 0xFF
                p_bad = Path(td) / f"bad_{dt.name}.mgtm"
                p_bad.write_bytes(bytes(bad))
                with self.assertRaises(ValueError):
                    parse_mgtm_index(p_bad, verify_file_sha=True)

    def test_parse_model_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "_name_or_path": "Custom/Test-12L",
                "text_config": {
                    "num_hidden_layers": 12,
                    "hidden_size": 2048,
                    "intermediate_size": 6144,
                    "max_position_embeddings": 131072,
                    "full_attention_interval": 3,
                },
            }
            (Path(td) / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            parsed = parse_model_config(Path(td))
            self.assertEqual(parsed["model_name"], "Custom/Test-12L")
            self.assertEqual(parsed["num_hidden_layers"], 12)
            self.assertEqual(parsed["hidden_size"], 2048)
            self.assertEqual(parsed["max_ctx_supported"], 131072)
            self.assertEqual(parsed["full_attention_layers"], {2, 5, 8, 11})

    def test_vectorized_packers_bit_exact_and_real_shape(self) -> None:
        import io
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        from convert_mgtm_gsqrco import pack_q2_from_qs, pack_q3_from_qs, pack_q4_from_qs
        from mgtm_convert_common import pack_q3_dp4a_gpu, pack_q4_dp4a_gpu

        # Verify vectorized pack_q2/q3/q4_from_qs bit-exactness against unpack_mgtm_tensor at real hidden=4096
        rng = np.random.default_rng(2026)
        rows, cols = 256, 4096
        for bits, dt, fn in (
            (2, MgtmDtype.Q2_DP4A, pack_q2_from_qs),
            (3, MgtmDtype.Q3_DP4A, pack_q3_from_qs),
            (4, MgtmDtype.Q4_DP4A, pack_q4_from_qs),
        ):
            levels = (1 << bits)
            gs = dtype_group_size(dt)
            q_np = rng.integers(0, levels, size=(rows, cols), dtype=np.uint8)
            sc_np = (rng.uniform(0.01, 0.25, size=(rows, cols // gs))).astype(np.float16)
            raw = fn(torch.from_numpy(q_np), torch.from_numpy(sc_np))
            self.assertEqual(len(raw), calc_tensor_bytes(dt, (rows, cols)))
            rec = unpack_mgtm_tensor(raw, dt, (rows, cols))
            z = float(levels - 1)
            expected = (2.0 * q_np.astype(np.float32) - z) * np.repeat(sc_np.astype(np.float32), gs, axis=1)
            np.testing.assert_allclose(rec, expected, rtol=1e-5, atol=1e-5)

        # Verify vectorized pack_q3_dp4a_gpu / pack_q4_dp4a_gpu match CPU reference on real shape (128, 4096)
        w = (rng.standard_normal((128, 4096)).astype(np.float32) * 0.08)
        raw_buf = w.tobytes()
        for dt, cpu_fn, gpu_fn in (
            (MgtmDtype.Q3_DP4A, pack_q3_dp4a, pack_q3_dp4a_gpu),
            (MgtmDtype.Q4_DP4A, pack_q4_dp4a, pack_q4_dp4a_gpu),
        ):
            got = gpu_fn(io.BytesIO(raw_buf), 0, "F32", w.shape, torch.device("cpu"))
            ref = cpu_fn(w)
            self.assertEqual(len(got), len(ref))
            rec_got = unpack_mgtm_tensor(got, dt, w.shape)
            rec_ref = unpack_mgtm_tensor(ref, dt, w.shape)
            cos = float(np.sum(rec_got * rec_ref) / (np.linalg.norm(rec_got) * np.linalg.norm(rec_ref) + 1e-12))
            self.assertGreaterEqual(cos, 0.9999, f"{dt.name} vectorized vs cpu cos={cos:.6f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
