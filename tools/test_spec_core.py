import argparse, ctypes, os, sys, time
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DLL = _REPO_ROOT / "build" / ("magatama_cuda.dll" if os.name == "nt" else "libmagatama_cuda.so")

ap = argparse.ArgumentParser(description="Verify Magatama batched step, rollback, tap, and scaling.")
ap.add_argument("--dll", type=Path, default=_DEFAULT_DLL, help="Path to magatama_cuda shared library")
ap.add_argument("--model", type=Path, default=os.environ.get("MAGATAMA_MODEL", ""), help="Path to .mgtm model file")
ap.add_argument("--tokenizer", type=Path, default=os.environ.get("MAGATAMA_TOKENIZER", ""), help="Path to tokenizer.json")
args = ap.parse_args()

if not str(args.model) or not args.model.is_file():
    sys.exit("[ERROR] Provide --model <path> (or set MAGATAMA_MODEL)")
if not str(args.tokenizer) or not args.tokenizer.is_file():
    sys.exit("[ERROR] Provide --tokenizer <path> (or set MAGATAMA_TOKENIZER)")
if not args.dll.is_file():
    sys.exit(f"[ERROR] Library not found: {args.dll} (build first or pass --dll)")

DLL = str(args.dll)
MODEL = str(args.model)
TOK = str(args.tokenizer)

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

lib = ctypes.CDLL(DLL)
lib.magatama_model_load.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(MgtmModelInfo)]
lib.magatama_model_load.restype = ctypes.c_int32
lib.magatama_model_free.argtypes = [ctypes.c_void_p]
lib.magatama_model_reset.argtypes = [ctypes.c_void_p]
lib.magatama_model_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)]
lib.magatama_model_step_batch.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)]
lib.magatama_model_snapshot_state.argtypes = [ctypes.c_void_p]
lib.magatama_model_restore_state.argtypes = [ctypes.c_void_p]
lib.magatama_model_set_tap_layers.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
lib.magatama_model_get_tapped_hidden.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32]

h = ctypes.c_void_p()
info = MgtmModelInfo()
rc = lib.magatama_model_load(MODEL.encode(), 4096, ctypes.byref(h), ctypes.byref(info))
assert rc == 0, f"load rc={rc}"
print(f"Loaded: VRAM={info.vram_weights_bytes/1048576:.2f} MiB, state+KV={info.vram_state_kv_bytes/1048576:.2f} MiB, free={info.free_vram_after_load/1048576:.2f} MiB")

tok = Tokenizer.from_file(TOK)
prompt = "<|im_start|>user\nこんにちは！自己紹介して<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
ids = tok.encode(prompt).ids[:16]
print(f"Prompt tokens ({len(ids)}): {ids}")

# 1. Reference M=1
lib.magatama_model_reset(h)
ref = []
nt = ctypes.c_int32()
ms = ctypes.c_float()
for i, tid in enumerate(ids[:8]):
    assert lib.magatama_model_step(h, tid, i, 1, ctypes.byref(nt), ctypes.byref(ms)) == 0
    ref.append(nt.value)
print("Ref M=1:", ref)

# 2. Batch M=4 (two chunks)
lib.magatama_model_reset(h)
out4 = (ctypes.c_int32 * 4)()
got4 = []
for start in (0, 4):
    arr = (ctypes.c_int32 * 4)(*ids[start:start+4])
    assert lib.magatama_model_step_batch(h, arr, 4, start, 1, out4, ctypes.byref(ms)) == 0
    got4.extend(list(out4))
print("Batch M=4:", got4, "MATCH=" + str(got4 == ref))

# 3. Batch M=8
lib.magatama_model_reset(h)
arr8 = (ctypes.c_int32 * 8)(*ids[:8])
out8 = (ctypes.c_int32 * 8)()
assert lib.magatama_model_step_batch(h, arr8, 8, 0, 1, out8, ctypes.byref(ms)) == 0
got8 = list(out8)
print("Batch M=8:", got8, "MATCH=" + str(got8 == ref))

# 4. Snapshot + Corrupt + Restore + Verify
lib.magatama_model_reset(h)
arr4a = (ctypes.c_int32 * 4)(*ids[:4])
assert lib.magatama_model_step_batch(h, arr4a, 4, 0, 1, out4, ctypes.byref(ms)) == 0
t0 = time.perf_counter()
assert lib.magatama_model_snapshot_state(h) == 0
snap_ms = (time.perf_counter() - t0) * 1000
fake = (ctypes.c_int32 * 4)(100, 200, 300, 400)
assert lib.magatama_model_step_batch(h, fake, 4, 4, 1, out4, ctypes.byref(ms)) == 0
t0 = time.perf_counter()
assert lib.magatama_model_restore_state(h) == 0
rest_ms = (time.perf_counter() - t0) * 1000
arr4b = (ctypes.c_int32 * 4)(*ids[4:8])
assert lib.magatama_model_step_batch(h, arr4b, 4, 4, 1, out4, ctypes.byref(ms)) == 0
print(f"Rollback M=4: {list(out4)} MATCH={list(out4) == ref[4:8]} (snap={snap_ms:.2f} ms, restore={rest_ms:.2f} ms)")

# 5. Hidden-state tap test (layer 31)
taps = (ctypes.c_int32 * 1)(31)
assert lib.magatama_model_set_tap_layers(h, taps, 1) == 0
assert lib.magatama_model_step_batch(h, arr4b, 4, 8, 1, out4, ctypes.byref(ms)) == 0
buf = np.zeros((1, 4, 4096), dtype=np.float32)
assert lib.magatama_model_get_tapped_hidden(h, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 4) == 0
print(f"Tap layer 31: shape={buf.shape}, norm={np.linalg.norm(buf[0, 0]):.2f}, finite={np.isfinite(buf).all()}")
lib.magatama_model_set_tap_layers(h, taps, 0)

# 6. Throughput scaling M in {1, 2, 4, 8, 16} (with & without logits)
print("\n--- Batched Verify Scaling (GTX 1650, q3-rco) ---")
for comp_l in (0, 1):
    tag = "logits=ON " if comp_l else "logits=OFF"
    for M in (1, 2, 4, 8, 16):
        lib.magatama_model_reset(h)
        arr = (ctypes.c_int32 * M)(*ids[:M])
        out = (ctypes.c_int32 * M)()
        # warmup
        lib.magatama_model_step_batch(h, arr, M, 0, comp_l, out, ctypes.byref(ms))
        times = []
        for it in range(5):
            lib.magatama_model_step_batch(h, arr, M, (it + 1) * M, comp_l, out, ctypes.byref(ms))
            times.append(ms.value)
        med = float(np.median(times))
        print(f"  [{tag}] M={M:2d}: {med:6.2f} ms/call | {med/M:6.2f} ms/tok | {1000.0*M/med:6.2f} tok/s")

lib.magatama_model_free(h)
