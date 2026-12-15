# Magatama (勾玉) — Low-VRAM & Non-Tensor-Core LLM Inference Engine

**Magatama (勾玉)** is an open-source, 100% explainable, verifiable local LLM inference engine targeting **low-VRAM and non-Tensor-Core GPUs where even RustingStrata is heavy** (`sm_61+` `__dp4a`: GTX 1050 Ti / GTX 1060 3GB / GTX 1650 / 1660 / RTX 2050 / RTX 3050 Laptop 4GB, plus future Vulkan/WGPU compute backends behind the C99 ABI).

## Target Model & Architecture (`Qwen/Qwen3.5-9B` / `Qwen3.5-4B`)
- **Hybrid 32-layer architecture**: 24 Gated DeltaNet layers (`O(1)` constant state = `27.0 MiB`: FP16 recurrent `S` + FP32 conv state, regardless of context length) + 8 Gated Full Attention layers + 1-layer built-in `mtp.*` speculative head (`model.visual.*` hard-excluded).
- **User-Selectable Context (`--max-ctx <int>`)**: Users can configure any context length via `--max-ctx <int>` (native C++20 `magatama run` / `magatama_infer.exe`, e.g. `--max-ctx 4096`) or `--ctx 4k|64k|256k` (`magatama bench` synthetic GEMM + PCIe DMA microbenchmark).
  - **Current runtime KV cache (`src/magatama_model.cu`)**: contiguous **Q8_64** (`int8` + per-64-dim `FP16` scale) slab across the 8 Full-Attention layers (`16.5 KiB/tok`): `4K = 66 MiB` (`state+KV = 93.0 MiB` total), `16K = 264 MiB`, `32K = 528 MiB`, `64K = 1,056 MiB (~1.03 GiB)`, `256K = 4,224 MiB (~4.13 GiB)`. On 4 GB GPUs (GTX 1650), 4B (`q3-rco`) and 9B (`qep-q2m`) fit comfortably in VRAM at `--max-ctx 4096`–`16384`.
  - **Projected KV4 microbenchmark (`magatama bench`)**: models a planned 9.0 KiB/tok KV4 tiered ring (`64K = 576 MiB`, `256K = 2,304 MiB`) and measures real PCIe pinned-host DMA bandwidth (`~13.3 GB/s`), not runtime model KV paging.
- **Custom `__dp4a` Quantization + AWM-RCO**: `Q2_DP4A` (2.25 bpw, G=64), `Q3_DP4A` (3.125 bpw, G=128), `Q4_DP4A` (4.125 bpw, G=128), `embed_tokens` in `HOST_PINNED` `Q8_0`. Calibrated archives carry the `GSQ_RCO_CALIBRATED` header flag and `GSQ_RCO_APPLIED` per-tensor flags (Activation-Weighted Clipped Scale + Blocked Cholesky RCO Compensation). See [`docs/FORMAT.md`](docs/FORMAT.md) and [`docs/BACKEND_PORTABILITY.md`](docs/BACKEND_PORTABILITY.md) for wire format and backend portability details.

## Measured GTX 1650 (`sm_75`, CUDA 13.5) Kernel Results `[実測]`
- **ptxas 0-byte spill & 0-byte stack frame CI gate**: **100% of compiled kernel instances** (`sm_61/sm_75/sm_86/sm_89` on CUDA 12.x; `sm_75/sm_86/sm_89` on CUDA 13.x where NVCC drops `sm_61`, audited automatically by `tools/check_ptxas_spill.py` on every build & CI run) verified **0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads**.
- **Bit-exact width invariance (`wide_check`)**: `width_diff = 0.0e+00` across all 15 `(Q2/Q3/Q4_DP4A × M=1,2,4,8,16)` configurations.
- **Peak `M=1` Decode GEMV (`N=12288, K=4096`, zero barriers / zero smem)**:
  - `Q4_DP4A` `M=1`: **`170.8 GB/s`** (`0.1520 ms`, **89.0% of GTX 1650 192 GB/s GDDR6 theoretical peak**)
  - `Q3_DP4A` `M=1`: **`170.5 GB/s`** (`0.1153 ms`, up +47.5% from `115.6 GB/s`)
  - `Q2_DP4A` `M=1`: **`144.1 GB/s`** (`0.0982 ms`, `1.025 TOPS`)
- **Peak Prefill GEMM (`N=12288, K=4096`)**: `Q2_DP4A` `M=16`: **3.249 TOPS** (`0.0310 ms/tok`).

## Quick Start
```powershell
# 1. Build CUDA shared library + 0-spill CI gate (auto-detects CUDA 12.x sm_61..89 vs 13.x sm_75..89)
.\build.ps1 -BuildBench

# 2. Build zero-dependency Rust CLI (run / verify / inspect / bench; interactive --chat and --serve run via `magatama run`)
cd rust && cargo test && cargo build --release

# 3. Convert Qwen/Qwen3.5-9B -> .mgtm v1 (low-RAM streaming, excludes model.visual.*)
python tools/convert_mgtm.py --model-dir E:\LLM\models\qwen3.5-9b --output E:\LLM\models\qwen3.5-9b-magatama-v1.mgtm

# 4. Verify 3-stage SHA-256 integrity
.\rust\target\release\magatama.exe verify E:\LLM\models\qwen3.5-9b-magatama-v1.mgtm
```


## Measured End-to-End Hardware Verification (`mot1-main`, GTX 1650 4 GB VRAM) `[実測]`

### 1. Real `Qwen/Qwen3.5-9B` -> `.mgtm` v1 Binary
- **Output size**: `3,872,976,768 bytes` (`3.607 GiB`), **442 tensors** (`333` `model.visual.*` hard-excluded, `15` `mtp.*` included).
- **Memory placement**: `DEVICE_VRAM = 2,662.85 MiB` (`2.600 GiB`), `HOST_PINNED (embed_tokens Q8_0) = 1,030.62 MiB` (`1.006 GiB`).
- **Zero-dependency Rust CLI 3-stage SHA-256 verification**: `PASS [FULL-SHA256]` (peak RAM `7.9 MiB`).

### 2. Rust FFI -> `magatama_cuda.dll` Synthetic Microbenchmark (`64K` & `256K` Projected KV4 + Real PCIe DMA)
| Mode | Quant | Batch `M` | GEMM Latency | Bandwidth / Compute | `width_diff` | Projected KV4 Residency *(synthetic)* | PCIe DMA Prefetch *(measured)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `64K` (`65,536`) | `Q2_DP4A` | 16 | `0.6520 ms` | `2.470 TOPS` | `0.0e0` | `576.0 MiB` (`100%-VRAM`) | `0.00 ms` |
| `256K` (`262,144`) | `Q2_DP4A` | 16 | `0.6611 ms` | `2.436 TOPS` | `0.0e0` | `576 MiB` VRAM + `1,728 MiB` Host | `13.27 GB/s` (`17.07 ms/layer`) |
| `256K` (`262,144`) | `Q3_DP4A` | 16 | `0.7827 ms` | `2.058 TOPS` | `0.0e0` | `576 MiB` VRAM + `1,728 MiB` Host | `13.35 GB/s` (`16.97 ms/layer`) |
| `256K` (`262,144`) | `Q4_DP4A` | 16 | `0.6574 ms` | `2.450 TOPS` | `0.0e0` | `576 MiB` VRAM + `1,728 MiB` Host | `13.32 GB/s` (`17.01 ms/layer`) |
| `256K` (`262,144`) | `Q4_DP4A` | 1 | `0.1617 ms` | **`160.5 GB/s`** | `0.0e0` | `576 MiB` VRAM + `1,728 MiB` Host | `13.32 GB/s` (`17.01 ms/layer`) |

### 3. Gate 4 Real-Model Fidelity (`BF16` vs `.mgtm` v1, 74 tensors streamed on GTX 1650)
- **`lm_head.weight` (`Q4_DP4A`)**: **KL Divergence = `0.006111`**, **Top-1 = `90.62%`**, **Top-5 = `81.25%`**.
- **`Q8_0` (`embed_tokens`)**: Mean Cosine = `0.999986`, SNR = `45.40 dB`.
- **`Q4_DP4A`**: Mean Output Cosine = `0.989001`, SNR = `17.88 dB`.
- **`Q3_DP4A`**: Mean Output Cosine = `0.975531`, SNR = `13.09 dB`.
- **`Q2_DP4A`**: Mean Output Cosine = `0.936243`, SNR = `9.03 dB`.
- **`FP16` / `FP32` (norms & SSM params)**: Mean Cosine = `1.000000` (exact).


### 4. Full 32-Layer End-to-End Text Generation (`magatama_model.cu` on GTX 1650 4 GB VRAM) `[実測]`
- **ptxas 0-Spill & 0-Stack CI Gate**: All compiled kernel instances (`sm_75`, `sm_86`, `sm_89`) verified **0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads** via `tools/check_ptxas_spill.py`.
- **Optimizations**: Full 32-layer CUDA Graph capture (`cudaGraphLaunch`), dedicated zero-barrier / zero-smem `gemv_dp4a_m1_kernel` (`170.5–170.8 GB/s`), fused `residual + Gemma RMSNorm + Q8`, fused `SwiGLU + Q8`, fused `in_proj_a/b`, fused `DeltaNet/FullAttn + Q8`, and 2-stage multi-block `argmax`.

| Profile | VRAM Weights | Before (`075414e`) | After (`9aa66b3` + GSQ-RCO) | Gain | Coherence |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`q3-rco` (Recommended 4 GB)** (`Q3_DP4A` + Activation-Weighted GSQ-RCO) | **`2,967.9 MiB`** | `28.85 tok/s` *(RTN broken)* | **`46.02 tok/s`** (`21.73 ms`, JA) / **`44.29 tok/s`** (EN) | **+95% vs `q4h` baseline** | **100% EN & JA** |
| **`q4h`** (`Q4` Attn+`lm_head`, `Q3` MLP RTN) | `3,337.2 MiB` | `23.60 tok/s` (`42.37 ms`) | **`31.49–32.44 tok/s`** (`30.83–31.75 ms`) | **+37.5%** | **100% EN & JA** |
| **`v1`** (`Q2_DP4A` MLP, speed ref) | `2,662.9 MiB` | `33.11 tok/s` | **`53.86 tok/s`** (`18.57 ms`) | **+62.7%** | Speed ref |

- **Verified `q3-rco` Japanese Chat Output** (`"こんにちは！自己紹介を短くお願いします。"`, Prefill **`49.92 tok/s`**, TTFT **`454.7 ms`**, Decode GPU **`46.02 tok/s`**, Decode Wall **`45.76 tok/s`**):
  > `こんにちは！私は AI アシスタントです。質問や作業のサポート、アイデアの提案など、何でもお気軽にお使いください。<|im_end|>`
- **Verified `q3-rco` English Output** (`"The capital of France is"`, Prefill **`48.42 tok/s`**, TTFT **`149.7 ms`**, Decode GPU **`44.29 tok/s`**):
  > `Paris.`

```powershell
# Convert recommended 4 GB VRAM GSQ-RCO profile (~2.90 GiB VRAM, 46 tok/s on GTX 1650)
python tools/convert_mgtm_gsqrco.py --profile q3-rco --model-dir E:\LLM\models\qwen3.5-9b --output E:\LLM\models\qwen3.5-9b-magatama-q3-rco.mgtm

# Run end-to-end 32-layer chat on GTX 1650 (4 GB VRAM)
python tools/run_chat.py --mgtm E:\LLM\models\qwen3.5-9b-magatama-q3-rco.mgtm --max-ctx 1024 --prompt "こんにちは！自己紹介を短くお願いします。"
```

### 5. Zero-Python Native C++17 Inference & Speculative Decoding (`MTP` / `DFlash` / `DSpark` / `DFly`) `[実測]`
- **Zero-Python C++17 CLI (`build/magatama_infer.exe`, 131 KB)**: Self-contained Hugging Face `tokenizer.json` ByteLevel BPE encoder/decoder (100% token ID parity vs Python `tokenizers` on EN/JA/code), batched Prefill (`{16, 8, 4, 2, 1}`), and native CUDA speculative decoding.
- **ptxas 0-Spill & 0-Stack CI Gate**: All compiled kernel instances (`sm_75`, `sm_86`, `sm_89`) including batched verify, native 1-layer `mtp.*` drafter, and native 6-layer `z-lab/Qwen3.5-9B-DFlash` parallel block-diffusion drafter verified **0 bytes spill & 0 bytes stack frame** (`tools/check_ptxas_spill.py`).
- **Batched Prefill & Verify Scaling on GTX 1650 (`q3-rco` / `qep-q2m`)**:
  - Prefill (`logits=OFF`): `M=1` `54.04 tok/s` -> **`M=16` `154.36 tok/s` (2.86x)**; end-to-end EN Prefill **`103.59 tok/s` (TTFT `186.8 ms`)**, JA Prefill **`80.49 tok/s` (TTFT `216.4 ms`)** (2.2-2.5x faster TTFT than M=1).
  - Verify (`logits=ON`, Issue #70 zero-SMEM multi-row L1 GEMM + zero-replay DeltaNet `m=0` checkpointing): `M=1` `19.86 ms` -> **`M=2` `21.62 ms` (`1.09x` of `M=1`, down from `36.71 ms` / `1.73x`)**, rollback **`0.01 ms`** via VRAM Ping-Pong pointer flip for `accepted <= 1`.
- **Honest Multi-Task Speculative Comparison (`q3-rco`, `--max-ctx 4096 --chat --no-think`, GTX 1650 4 GB)**:
  All speculative modes verified lossless across speculative widths (`mtp` vs `dspark` bit-identical across all 3 tasks; 3/3 repetition check PASS). See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) and [`tools/bench_suite.ps1`](tools/bench_suite.ps1) to reproduce every number from official BF16 weights.

| Mode | Task 1: Code (128 tok) | Task 2: JA Essay (128 tok) | Task 3: EN Reasoning (128 tok) | Mean vs Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **`baseline` (`M=1` CUDA Graph)** | `42.34 tok/s` | `43.22 tok/s` | `42.83 tok/s` | `42.80 tok/s` (`1.00x`) |
| **`mtp-q3` (`M=2` L1-MR + 0-replay)** | **`51.60 tok/s`** (`tau=0.51`) | **`49.91 tok/s`** (`tau=0.46`) | **`55.15 tok/s`** (`tau=0.61`) | **`52.22 tok/s` (`1.22x`)** |
| **`dspark` (`mtp-q3`, dynamic `M`)** | **`50.79 tok/s`** (`tau=0.51`) | **`48.44 tok/s`** (`tau=0.46`) | **`53.46 tok/s`** (`tau=0.67`) | **`50.90 tok/s` (`1.19x`)** |

*`qep-q2m` + `mtp-q3` reference (`--max-ctx 4096 --chat --no-think`, GTX 1650 4 GB)*: `baseline` `49.29 tok/s` mean (`49.50 / 49.82 / 48.54`) -> **`mtp-q3` `55.06 tok/s` (`1.12x`, `56.89 / 52.12 / 56.16`)**, **`dspark` `52.29 tok/s` (`1.06x`, `50.72 / 51.75 / 54.41`)**, `dfly` (`mtp-q3` + `dflash-q3`) `38.01 tok/s` (loading both 3-bit drafters simultaneously exhausts 4 GB VRAM and triggers WDDM paging).

```powershell
# Reproduce full build (DLL + 0-spill CI gate + zero-Python magatama_infer.exe) and fair 3-task benchmark
.\build.ps1
.\tools\bench_suite.ps1 -Model E:\LLM\models\qwen3.5-9b-magatama-q3-rco.mgtm -Tokenizer E:\LLM\models\qwen3.5-9b\tokenizer.json -Mtp E:\LLM\models\qwen3.5-9b-mtp-q3.mgtm -Dflash E:\LLM\models\qwen3.5-9b-dflash-q3.mgtm -MaxCtx 4096 -MaxTokens 128
```

## License
Licensed under the [Apache License, Version 2.0](LICENSE).
