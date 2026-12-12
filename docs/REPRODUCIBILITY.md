# Magatama (勾玉) — End-to-End Reproducibility & Verification Guide

This document provides the complete, exact, step-by-step commands for any third party to reproduce Magatama's binaries, quantized `.mgtm` weights, speculative drafters, SHA-256 integrity checks, and multi-task benchmark results **starting from the official Hugging Face BF16 safetensors**.

No pre-baked private weights, hidden calibration sets, or single-task copy benchmarks are used.

---

## 0. Prerequisites & Official Source Weights

### Hardware & Toolchain
- **OS**: Windows 10/11 x64 (PowerShell 5.1+ / x64 Native Tools Command Prompt for Visual Studio 2022)
- **GPU**: NVIDIA Pascal (`sm_61`, e.g., GTX 1050 Ti / 1060) or Turing/Ampere/Ada (`sm_75/sm_86/sm_89`, e.g., GTX 1650 4 GB VRAM)
- **CUDA Toolkit**:
  - CUDA 12.x for full `sm_61, sm_75, sm_86, sm_89` fatbin support
  - CUDA 13.x for `sm_75, sm_86, sm_89` (`sm_61` dropped by NVCC 13+)
- **C++ Compiler**: MSVC `cl.exe` (C++17, `/std:c++17`, required by `nvcc` on Windows and used to build `magatama_infer.exe`)
- **Rust Toolchain** *(optional, for zero-dependency `magatama.exe` verifier CLI)*: `cargo` (Rust 1.75+)
- **Python 3.10+** *(offline conversion & drafter export ONLY; zero Python is required at inference time)*:
  ```powershell
  pip install torch numpy safetensors tokenizers huggingface_hub
  ```

### Download Official Source Models (Unmodified BF16)
```powershell
# 1. Official Qwen/Qwen3.5-9B BF16 weights + tokenizer.json (Apache-2.0)
huggingface-cli download Qwen/Qwen3.5-9B --local-dir E:\LLM\models\qwen3.5-9b

# 2. Official z-lab/Qwen3.5-9B-DFlash parallel block drafter (for dflash / dspark / dfly modes)
huggingface-cli download z-lab/Qwen3.5-9B-DFlash --local-dir E:\LLM\models\qwen3.5-9b-dflash
```

---

## 1. Build `magatama_cuda.dll` with the 0-Spill `ptxas` CI Gate

Run `build.ps1` from the repository root (`G:\Playgrounds\magatama`) inside an **x64 Native Tools Command Prompt** (or PowerShell with MSVC `cl.exe` and `nvcc` on `PATH`):

```powershell
# Auto-detects CUDA 12.x (sm_61,sm_75,sm_86,sm_89) vs CUDA 13.x (sm_75,sm_86,sm_89)
.\build.ps1

# Explicit sm_61..sm_89 target list on CUDA 12.x (optional -BuildBench builds bench_dp4a_v4.exe)
.\build.ps1 -Archs "sm_61,sm_75,sm_86,sm_89" -BuildBench
```

### What the 0-Spill `ptxas` CI Gate Enforces
`build.ps1` compiles `src\magatama_engine.cu` and `src\magatama_model.cu` (plus optional `kernels\norms_rope.cu` with `-UseExternalNormsRope`) with `--ptxas-options=-v`, tees the full register/memory log to `build\ptxas_dll.log`, and runs `Invoke-PtxasSpillGate`:
- Every compiled entry function across all target architectures (`sm_61/sm_75/sm_86/sm_89`) is parsed and audited.
- **Hard fail condition**: Any kernel instance with `SpillStores > 0`, `SpillLoads > 0`, or `StackBytes > 0` (unless `-AllowStackFrame` is explicitly passed) causes `build.ps1` to **delete `build\magatama_cuda.dll` and exit with code 1**.
- Verified reference output on CUDA 13.5 (`sm_75/sm_86/sm_89`):
  ```text
  ptxas 0-Spill Gate: audited=201 violations=0
  [CI GATE PASS] All 201 kernel instances have 0 bytes spill.
  ```

---

## 2. Build the Zero-Python Native C++17 Runner (`magatama_infer.exe`)

`src\magatama_infer.cpp` is a self-contained native C++17 runner with a built-in HuggingFace `tokenizer.json` BPE decoder/encoder and speculative scheduler (`include\magatama_spec_sched.hpp`). It has **zero Python dependencies** and links directly against `build\magatama_cuda.lib` produced in Step 1:

```powershell
cl.exe /nologo /O2 /std:c++17 /EHsc /MD /utf-8 /W3 `
  /Iinclude `
  src\magatama_infer.cpp `
  /Fo:build\magatama_infer.obj `
  /Fe:build\magatama_infer.exe `
  /link build\magatama_cuda.lib
```

Verify the binary launches cleanly:
```powershell
.\build\magatama_infer.exe --help
```

*(Optional)* Build the zero-dependency Rust CLI (`magatama.exe`) for 3-stage SHA-256 verification and `inspect`/`bench` commands:
```powershell
Push-Location rust
cargo test
cargo build --release
Pop-Location
```

---

## 3. Convert Official BF16 Weights to `q3-rco.mgtm` (GSQ-RCO)

Run the streaming activation-weighted GSQ-RCO converter (`tools/convert_mgtm_gsqrco.py`). It streams `Qwen/Qwen3.5-9B` layer-by-layer from BF16 safetensors so conversion itself fits within a single 4 GB GPU (e.g., GTX 1650):

```powershell
python tools\convert_mgtm_gsqrco.py `
  --profile q3-rco `
  --model-dir E:\LLM\models\qwen3.5-9b `
  --output E:\LLM\models\qwen3.5-9b-magatama-q3-rco.mgtm `
  --seq-len 48
```

*(Optional higher-precision attention profile: pass `--profile q4m-rco` to quantize `.self_attn.*` projections to `Q4_DP4A` while keeping DeltaNet/MLP/`lm_head` at `Q3_DP4A`.)*

### Exact Quantization & Calibration Specification
To ensure 100% transparency, every detail of `tools/convert_mgtm_gsqrco.py` is documented below:

1. **Tensor Placement & Exclusions**:
   - `model.visual.*` and `mtp.*` are excluded from the main `q3-rco` model archive (`VISION_EXCLUDED` header flag set; `mtp.*` is exported separately in Step 4).
   - `model.language_model.embed_tokens.weight` $\rightarrow$ `Q8_0` (`G=32`), placed in `HOST_PINNED` RAM (`~1,030.6 MiB`).
   - All 2D body projections (`shape[0] >= 1024`, `shape[1] % 128 == 0`) and `lm_head.weight` (chunked `16,384` rows at a time to stay under `< 600 MiB` VRAM) $\rightarrow$ `Q3_DP4A` (`G=128`, `3.125 bpw`, odd-grid symmetric $w \approx s(2q - 7), q \in \{0..7\}$), placed in `DEVICE_VRAM` (`~2,967.9 MiB` total VRAM weights).
   - `A_log`, `dt_bias`, `linear_attn.norm.weight` $\rightarrow$ `FP32` (`DEVICE_VRAM`).
   - Remaining norms, `conv1d.weight`, `in_proj_a`, `in_proj_b` $\rightarrow$ `FP16` (`DEVICE_VRAM`).

2. **Exact Calibration Batch (`build_calib_tokens`, `S=4`, `seq_len=48`)**:
   Four fixed multilingual prompts (English prose, Japanese prose, Python code, Japanese chat template) are tokenized with `E:\LLM\models\qwen3.5-9b\tokenizer.json` and truncated/tiled to `48` tokens each (`[4, 48]`):
   - **Prompt 1 (EN)**: `"The capital of France is Paris, and it is also the largest city in France. Science, mathematics, and engineering rely on precise reasoning and clear explanations."`
   - **Prompt 2 (JA)**: `"こんにちは！私はAIアシスタントのQwen3.5です。日本の首都は東京で、技術や文化、経済の中心地として世界中で広く知られています。自己紹介を短くお願いします。"`
   - **Prompt 3 (Code)**: `"def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot]) + [pivot] + quicksort([x for x in arr if x > pivot])\n"`
   - **Prompt 4 (JA Chat)**: `"<|im_start|>user\n量子化とニューラルネットワークの高速化について、初心者にも分かりやすく説明してください。<|im_end|>\n<|im_start|>assistant\n量子化とは、モデルの重みを少ないビット数で表現し、メモリ消費と計算時間を大幅に削減する技術です。"`

3. **Layer-by-Layer Hessian Capture (`build_hessian_inv`)**:
   - Activations `[4, 48, 4096]` are propagated sequentially through layers `0..31` using exact FP32 `deltanet_core` (24 Gated DeltaNet layers) and `full_attn_core` (8 Gated Full Attention layers, partial RoPE `rotary_dim=64`, $\theta = 10^7$).
   - At each linear projection input $X \in \mathbb{R}^{T \times K}$, the converter computes $H = \frac{1}{T} X^\top X + \lambda I$ (`damp_ratio = 0.01`, with automatic damping escalation $1\times, 10\times, 100\times$ if Cholesky fails) and its upper-triangular Cholesky inverse $H^{-1/2}$.

4. **AWM-RCO Quantization (`fit_group_scale_weighted` + `gsq_rco_quantize_matrix`)**:
   - *Algorithm note*: The production streaming converter (`tools/convert_mgtm_gsqrco.py`) implements **AWM-RCO** (Activation-Weighted Clipped Scale Search + Blocked Cholesky RCO Error Compensation) rather than Gumbel-Softmax SGD refinement (`tools/gsq_rco_quant.py` is kept as an offline research reference). Output `.mgtm` files set `MgtmHeaderFlags.GSQ_RCO_CALIBRATED` (`1 << 4`) and `MgtmTensorFlags.GSQ_RCO_APPLIED` (`1 << 2`) for binary v1 compatibility, visible in `magatama inspect`.
   - For each `G=128` group, searches clipping multipliers $\alpha \in \{1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76\}$ to minimize Hessian-diagonal-weighted error $\sum_j h_{jj}(w_j - \hat{w}_j)^2$, followed by 2 closed-form weighted L2 scale polish iterations (rounded to `FP16`).
   - Applies blocked Cholesky error compensation column-by-column inside each `G=128` block and propagates residual error to remaining columns (`W[:, j1:] -= Err_blk @ Hinv_u[j0:j1, j1:]`).

---

## 4. Export `mtp.*` and `z-lab/Qwen3.5-9B-DFlash` Drafters

Use `tools/export_mtp.py` to export both speculative drafters into `.mgtm` v1 archives (`--bits 3` for `Q3_DP4A` recommended; `--bits 2` for `Q2_DP4A` if minimizing VRAM):

```powershell
# 1. Export built-in 1-layer MTP head (mtp.*) from official Qwen/Qwen3.5-9B
python tools\export_mtp.py `
  --src E:\LLM\models\qwen3.5-9b `
  --out E:\LLM\models\qwen3.5-9b-mtp-q3.mgtm `
  --prefix mtp. `
  --bits 3

# 2. Export official z-lab/Qwen3.5-9B-DFlash block drafter (all tensors)
python tools\export_mtp.py `
  --src E:\LLM\models\qwen3.5-9b-dflash `
  --out E:\LLM\models\qwen3.5-9b-dflash-q3.mgtm `
  --prefix "" `
  --bits 3
```

`export_mtp.py` quantizes all 2D weight matrices with `shape[0] >= 512` and `shape[1] % 128 == 0` into `Q2_DP4A`/`Q3_DP4A`/`Q4_DP4A` and preserves norms and smaller projections in `FP16`.

---

## 5. Verify 3-Stage SHA-256 Integrity

Every `.mgtm` v1 file embeds a **3-stage SHA-256 integrity chain** (defined in `tools/mgtm_format.py` and verified by `rust/src/mgtm.rs`):

1. **Stage 1 (`header_meta_sha256`, header bytes `112..144`)**: SHA-256 over the 112-byte header prefix + JSON metadata + 128-byte-per-tensor directory + string table.
2. **Stage 2 (Per-tensor `sha256`, bytes `80..112` of each `MgtmTensorDesc`)**: Streaming SHA-256 over each tensor's exact unpadded payload (`data_bytes`).
3. **Stage 3 (`file_sha256`, header bytes `144..176`)**: Streaming full-file SHA-256 over the entire `.mgtm` file with the 32-byte `file_sha256` field zeroed.

### Verify with the Zero-Dependency Rust CLI (Recommended, ~8 MiB Peak RAM)
```powershell
# Full 3-stage SHA-256 verification (target model)
.\rust\target\release\magatama.exe verify E:\LLM\models\qwen3.5-9b-magatama-q3-rco.mgtm

# Fast Stage-1 metadata/directory verification
.\rust\target\release\magatama.exe verify E:\LLM\models\qwen3.5-9b-magatama-q3-rco.mgtm --fast

# Inspect tensor counts, dtypes, and VRAM/Host placement
.\rust\target\release\magatama.exe inspect E:\LLM\models\qwen3.5-9b-magatama-q3-rco.mgtm
```

Expected output for full verification:
```text
PASS [FULL-SHA256] E:\LLM\models\qwen3.5-9b-magatama-q3-rco.mgtm | tensors=... | VRAM=2967.9... MiB | Host=1030.62 MiB | ...
```

### Verify with Python (`tools/mgtm_format.py`) Without Rust
```powershell
python -c "
import hashlib, sys; from pathlib import Path
sys.path.insert(0, 'tools')
from mgtm_format import HEADER_STRUCT, MGTM_TENSOR_DESC_SIZE, TENSOR_DESC_STRUCT, MGTM_HEADER_SIZE
p = Path(r'E:\LLM\models\qwen3.5-9b-magatama-q3-rco.mgtm')
with open(p, 'rb') as f:
    raw_hdr = f.read(MGTM_HEADER_SIZE)
    hdr = HEADER_STRUCT.unpack(raw_hdr)
    magic, ver, hsz, flags, n_t, fsz, m_off, m_sz, d_off, d_sz, s_off, s_sz, v_off, v_sz, h_off, h_sz, h_sha, f_sha, _ = hdr
    assert fsz == p.stat().st_size, 'size mismatch'
    f.seek(m_off); meta = f.read(m_sz)
    f.seek(d_off); tdir = f.read(d_sz)
    f.seek(s_off); stab = f.read(s_sz)
    assert hashlib.sha256(raw_hdr[:112] + meta + tdir + stab).digest() == h_sha, 'Stage 1 FAIL'
    for i in range(n_t):
        rec = TENSOR_DESC_STRUCT.unpack(tdir[i*128:(i+1)*128])
        f.seek(rec[13]); assert hashlib.sha256(f.read(rec[14])).digest() == rec[16], f'Stage 2 FAIL tensor {i}'
    hf = hashlib.sha256(raw_hdr[:144] + b'\x00'*32 + raw_hdr[176:])
    f.seek(MGTM_HEADER_SIZE)
    while (b := f.read(16*1024*1024)): hf.update(b)
    assert hf.digest() == f_sha, 'Stage 3 FAIL'
print(f'PASS [3-STAGE SHA-256] {p.name} ({n_t} tensors, file_sha256={f_sha.hex()[:16]}...)')
"
```

---

## 6. Multi-Task Fair Benchmark Suite & Anti-Cherry-Picking Standard

### Run the Standardized Benchmark Suite
Use `tools/bench_suite.ps1` to run `build\magatama_infer.exe` across **all 3 standard tasks** and **all 5 decoding modes** (`baseline`, `mtp`, `dflash`, `dspark`, `dfly`) with deterministic greedy decoding (`--chat --no-think --bench`):

```powershell
.\tools\bench_suite.ps1 `
  -Model     E:\LLM\models\qwen3.5-9b-magatama-q3-rco.mgtm `
  -Tokenizer E:\LLM\models\qwen3.5-9b\tokenizer.json `
  -Mtp       E:\LLM\models\qwen3.5-9b-mtp-q3.mgtm `
  -Dflash    E:\LLM\models\qwen3.5-9b-dflash-q3.mgtm `
  -MaxCtx    4096
```

Optional parameters:
- `-MaxTokens 128` (tokens per run; default `128`)
- `-Modes baseline,mtp,dflash,dspark,dfly` (subset or all 5 modes)
- `-Tasks code,ja_essay,en_reasoning` (subset or all 3 tasks)
- `-LogDir build\bench_logs` (saves full raw outputs and `summary.csv` for auditability)

### The 3 Standard Tasks
1. **Code (`code`)**: Self-contained algorithmic implementation task (Python LRU cache with `get`/`put` in $O(1)$ time and edge-case handling) — measures structured code generation and syntactic accuracy.
2. **JA Essay + Repetition Check (`ja_essay`)**: Open-ended Japanese technical essay on how low-bit quantization and hybrid DeltaNet/Attention architectures enable local LLMs on 4 GB VRAM GPUs — measures multilingual fluency and runs an automated sliding-window repetition check (`PASS` vs `LOOP`) to catch 3-bit degenerate repetition loops.
3. **EN Reasoning (`en_reasoning`)**: Multi-step English quantitative/logical reasoning problem — measures non-trivial reasoning throughput where draft acceptance is naturally harder than boilerplate code.

### Why Single-Task Copy / Echo Benchmarks Are Explicitly Excluded
Magatama enforces an **anti-cherry-picking standard** for all published throughput numbers:
- **Excluded**: Verbatim prompt-copying, echo/formatting, counting sequences (`1, 2, 3, ...`), or extractive copy-paste benchmarks. On such tasks, speculative drafters trivially achieve near-100% acceptance rates ($\alpha \to 1.0$) and report artificial $3\times$–$8\times$ speedups that collapse on real-world workloads.
- **Required**: Every headline benchmark must report all 3 tasks (`code`, `ja_essay`, `en_reasoning`) side by side, include the automated repetition-loop check, report both GPU and wall-clock `tok/s`, and use identical greedy decoding against the exact same `.mgtm` file so any third party can independently reproduce or falsify every claim.
