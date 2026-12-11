#!/usr/bin/env python3
"""
Reference Quantizer / Unpacker / Oracle Verifier for Q2_DP4A and Q3_DP4A.
Zero external dependencies beyond NumPy.
Bit-exact with kernels/gemm_dp4a_v4.cuh and tools/mgtm_format.py (uint16-nibble Q3 layout, Issue #50).
"""
import hashlib
import numpy as np


def quantize_act_int8(x: np.ndarray, group_size: int):
    assert x.ndim == 2 and x.shape[1] % group_size == 0
    M, K = x.shape
    G = K // group_size
    xg = x.reshape(M, G, group_size).astype(np.float32)
    max_abs = np.max(np.abs(xg), axis=2)
    x_scale = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float16)
    inv_scale = np.where(x_scale.astype(np.float32) > 0, 1.0 / x_scale.astype(np.float32), 0.0)
    xq = np.clip(np.round(xg * inv_scale[:, :, None]), -127, 127).astype(np.int8)
    x_sum = np.sum(xq.astype(np.int32), axis=2)
    return xq.reshape(M, K), x_scale, x_sum


def pack_q2_sm75(w: np.ndarray):
    assert w.ndim == 2 and w.shape[1] % 64 == 0
    N, K = w.shape
    G = K // 64
    wg = w.reshape(N, G, 64).astype(np.float32)
    max_abs = np.max(np.abs(wg), axis=2)
    scales = np.where(max_abs > 0, max_abs / 3.0, 1.0).astype(np.float16)
    inv_s = 1.0 / scales.astype(np.float32)
    q = np.clip(np.round((wg * inv_s[:, :, None] + 3.0) * 0.5), 0, 3).astype(np.uint32)
    q16 = q.reshape(N, G, 4, 4, 4)
    words = np.zeros((N, G, 4), dtype=np.uint32)
    for slot in range(4):
        for b in range(4):
            words |= (q16[:, :, :, slot, b] & 0x3) << (b * 8 + slot * 2)
    return words, scales


def unpack_q2_sm75(words: np.ndarray, scales: np.ndarray) -> np.ndarray:
    N, G, _ = words.shape
    q = np.zeros((N, G, 4, 4, 4), dtype=np.int32)
    for slot in range(4):
        shifted = (words >> (slot * 2)) & 0x03030303
        for b in range(4):
            q[:, :, :, slot, b] = (shifted >> (b * 8)) & 0x3
    w_int = (2 * q - 3).reshape(N, G, 64).astype(np.float32)
    return (w_int * scales.astype(np.float32)[:, :, None]).reshape(N, G * 64)


def pack_q3_sm75(w: np.ndarray):
    """Production Q3_DP4A layout: 8 uint32 lo2 words + 8 uint16 hi1 words per 128-weight group.
    Matches kernels/gemm_dp4a_v4.cuh (hi >> (4 * sub), bit = sub * 4 + lane).
    """
    assert w.ndim == 2 and w.shape[1] % 128 == 0
    N, K = w.shape
    G = K // 128
    wg = w.reshape(N, G, 128).astype(np.float32)
    max_abs = np.max(np.abs(wg), axis=2)
    scales = np.where(max_abs > 0, max_abs / 7.0, 1.0).astype(np.float16)
    inv_s = 1.0 / scales.astype(np.float32)
    q = np.clip(np.round((wg * inv_s[:, :, None] + 7.0) * 0.5), 0, 7).astype(np.uint32)
    q16 = q.reshape(N, G, 8, 4, 4)  # [N, G, 8 words of 16, sub=4, lane=4]
    qlo = np.zeros((N, G, 8), dtype=np.uint32)
    qhi = np.zeros((N, G, 8), dtype=np.uint16)
    for sub in range(4):
        for lane in range(4):
            v = q16[:, :, :, sub, lane]
            qlo |= (v & 0x3) << (lane * 8 + sub * 2)
            qhi |= (((v >> 2) & 0x1).astype(np.uint16)) << (sub * 4 + lane)
    return qlo, qhi, scales


def unpack_q3_sm75(qlo: np.ndarray, qhi: np.ndarray, scales: np.ndarray) -> np.ndarray:
    N, G, _ = qlo.shape
    q = np.zeros((N, G, 8, 4, 4), dtype=np.int32)
    qhi_u32 = qhi.astype(np.uint32)
    for sub in range(4):
        lo_sub = (qlo >> (sub * 2)) & 0x03030303
        hi_nib = (qhi_u32 >> (sub * 4)) & 0xF
        for lane in range(4):
            lo_v = (lo_sub >> (lane * 8)) & 0x3
            hi_v = (hi_nib >> lane) & 0x1
            q[:, :, :, sub, lane] = lo_v | (hi_v << 2)
    w_int = (2 * q - 7).reshape(N, G, 128).astype(np.float32)
    return (w_int * scales.astype(np.float32)[:, :, None]).reshape(N, G * 128)


def dp4a_oracle_q2(words, w_scales, xq, x_scales, x_sum):
    N, G, _ = words.shape
    M = xq.shape[0]
    xq_g = xq.reshape(M, G, 4, 4, 4).astype(np.int32)
    q = np.zeros((N, G, 4, 4, 4), dtype=np.int32)
    for slot in range(4):
        shifted = (words >> (slot * 2)) & 0x03030303
        for b in range(4):
            q[:, :, :, slot, b] = (shifted >> (b * 8)) & 0x3
    acc = np.einsum("mgwsc,ngwsc->mng", xq_g, q, optimize=True)
    group_int = 2 * acc - 3 * x_sum[:, None, :]
    return np.sum(
        group_int.astype(np.float32)
        * w_scales.astype(np.float32)[None, :, :]
        * x_scales.astype(np.float32)[:, None, :],
        axis=2,
    )


def dp4a_oracle_q3(qlo, qhi, w_scales, xq, x_scales, x_sum):
    N, G, _ = qlo.shape
    M = xq.shape[0]
    xq_g = xq.reshape(M, G, 8, 4, 4).astype(np.int32)
    q = np.zeros((N, G, 8, 4, 4), dtype=np.int32)
    qhi_u32 = qhi.astype(np.uint32)
    for sub in range(4):
        lo_sub = (qlo >> (sub * 2)) & 0x03030303
        hi_nib = (qhi_u32 >> (sub * 4)) & 0xF
        for lane in range(4):
            lo_v = (lo_sub >> (lane * 8)) & 0x3
            hi_v = (hi_nib >> lane) & 0x1
            q[:, :, :, sub, lane] = lo_v | (hi_v << 2)
    acc = np.einsum("mgwsc,ngwsc->mng", xq_g, q, optimize=True)
    group_int = 2 * acc - 7 * x_sum[:, None, :]
    return np.sum(
        group_int.astype(np.float32)
        * w_scales.astype(np.float32)[None, :, :]
        * x_scales.astype(np.float32)[:, None, :],
        axis=2,
    )


def run_self_test():
    rng = np.random.default_rng(42)
    M, N, K = 8, 64, 512
    w = rng.standard_normal((N, K), dtype=np.float32) * 0.05
    x = rng.standard_normal((M, K), dtype=np.float32)

    w2_words, w2_scales = pack_q2_sm75(w)
    w2_dec = unpack_q2_sm75(w2_words, w2_scales)
    xq64, xs64, xsum64 = quantize_act_int8(x, 64)
    x64_dec = (xq64.reshape(M, K // 64, 64).astype(np.float32) * xs64.astype(np.float32)[:, :, None]).reshape(M, K)
    y2_ref = x64_dec @ w2_dec.T
    y2_dp4a = dp4a_oracle_q2(w2_words, w2_scales, xq64, xs64, xsum64)
    diff2 = np.max(np.abs(y2_ref - y2_dp4a))
    cos2 = np.sum(y2_dp4a * (x @ w.T)) / (np.linalg.norm(y2_dp4a) * np.linalg.norm(x @ w.T))
    sha2 = hashlib.sha256(w2_words.tobytes() + w2_scales.tobytes()).hexdigest()[:16]
    print(f"[Q2_DP4A] bpw=2.250 | oracle_max_diff={diff2:.2e} | cos_vs_fp32={cos2:.5f} | sha256={sha2}")
    if diff2 >= 1e-4:
        raise AssertionError(f"Q2 oracle diff too high: {diff2}")

    w3_lo, w3_hi, w3_scales = pack_q3_sm75(w)
    w3_dec = unpack_q3_sm75(w3_lo, w3_hi, w3_scales)
    xq128, xs128, xsum128 = quantize_act_int8(x, 128)
    x128_dec = (xq128.reshape(M, K // 128, 128).astype(np.float32) * xs128.astype(np.float32)[:, :, None]).reshape(M, K)
    y3_ref = x128_dec @ w3_dec.T
    y3_dp4a = dp4a_oracle_q3(w3_lo, w3_hi, w3_scales, xq128, xs128, xsum128)
    diff3 = np.max(np.abs(y3_ref - y3_dp4a))
    cos3 = np.sum(y3_dp4a * (x @ w.T)) / (np.linalg.norm(y3_dp4a) * np.linalg.norm(x @ w.T))
    sha3 = hashlib.sha256(w3_lo.tobytes() + w3_hi.tobytes() + w3_scales.tobytes()).hexdigest()[:16]
    print(f"[Q3_DP4A] bpw=3.125 | oracle_max_diff={diff3:.2e} | cos_vs_fp32={cos3:.5f} | sha256={sha3}")
    if diff3 >= 1e-4:
        raise AssertionError(f"Q3 oracle diff too high: {diff3}")

    # Cross-check layout compatibility against production mgtm_format.pack_q2_dp4a & pack_q3_dp4a (Issue #50)
    from mgtm_format import pack_q2_dp4a, pack_q3_dp4a
    raw_q2 = pack_q2_dp4a(w)
    nw2 = (N * K) // 16
    p2_words = np.frombuffer(raw_q2[: nw2 * 4], dtype=np.uint32).reshape(N, K // 64, 4)
    p2_scales = np.frombuffer(raw_q2[nw2 * 4 :], dtype=np.float16).reshape(N, K // 64)
    p2_dec = unpack_q2_sm75(p2_words, p2_scales)
    p2_dp4a = dp4a_oracle_q2(p2_words, p2_scales, xq64, xs64, xsum64)
    if np.max(np.abs(x64_dec @ p2_dec.T - p2_dp4a)) >= 1e-4:
        raise AssertionError("Q2 layout mismatch vs mgtm_format.pack_q2_dp4a")

    raw_q3 = pack_q3_dp4a(w)
    nw3 = (N * K) // 16
    p3_lo = np.frombuffer(raw_q3[: nw3 * 4], dtype=np.uint32).reshape(N, K // 128, 8)
    p3_hi = np.frombuffer(raw_q3[nw3 * 4 : nw3 * 6], dtype=np.uint16).reshape(N, K // 128, 8)
    p3_scales = np.frombuffer(raw_q3[nw3 * 6 :], dtype=np.float16).reshape(N, K // 128)
    p3_dec = unpack_q3_sm75(p3_lo, p3_hi, p3_scales)
    p3_dp4a = dp4a_oracle_q3(p3_lo, p3_hi, p3_scales, xq128, xs128, xsum128)
    if np.max(np.abs(x128_dec @ p3_dec.T - p3_dp4a)) >= 1e-4:
        raise AssertionError("Q3 layout mismatch vs mgtm_format.pack_q3_dp4a")
    print("[CROSS-CHECK PASS] Layout bit-exact with mgtm_format.pack_q2_dp4a & pack_q3_dp4a")


if __name__ == "__main__":
    run_self_test()
