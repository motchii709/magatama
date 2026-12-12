# Magatama (勾玉) — Low-VRAM & Non-Tensor-Core LLM Inference Engine

**Magatama (勾玉)** is an open-source, 100% explainable, verifiable local LLM inference engine targeting **low-VRAM and non-Tensor-Core GPUs where even RustingStrata is heavy** (`sm_61+` `__dp4a`: GTX 1050 Ti / GTX 1060 3GB / GTX 1650 / 1660 / RTX 2050 / RTX 3050 Laptop 4GB, plus future Vulkan/WGPU compute backends behind the C99 ABI).

## Target Model & Architecture (`Qwen/Qwen3.5-9B`)
- **Hybrid 32-layer architecture**: 24 Gated DeltaNet layers (`O(1)` constant state = `49.5 MiB` regardless of context length) + 8 Gated Full Attention layers + 1-layer built-in `mtp.*` speculative head (`model.visual.*` hard-excluded).
- **User-Selectable Context (`--max-ctx <int>`)**: Users can configure any context length via `--max-ctx <int>` (native C++17 `magatama run` / `magatama_infer.exe`, e.g. `--max-ctx 4096`) or `--ctx 4k|64k|256k` (`magatama bench` synthetic GEMM + PCIe DMA microbenchmark).
  - **Current runtime KV cache (`src/magatama_model.cu`)**: contiguous **FP16** slab across the 8 Full-Attention layers (`8 × 2 × 4 × 256 × 2 B = 32 KiB/tok`): `4K = 128 MiB`, `16K = 512 MiB`, `32K = 1,024 MiB`, `64K = 2,048 MiB (2 GiB)`, `256K = 8,192 MiB (8 GiB)`. On 4 GB GPUs (GTX 1650) alongside ~2.9 GiB `q3-rco` weights, `--max-ctx 4096`–`16384` fits in VRAM; `64K`/`256K` FP16 requires 8 GB+ / 12 GB+ GPUs until runtime KV4 + tiered paging is implemented.
  - **Projected KV4 microbenchmark (`magatama bench`)**: models a planned 9.0 KiB/tok KV4 tiered ring (`64K = 576 MiB`, `256K = 2,304 MiB`) and measures real PCIe pinned-host DMA bandwidth (`~13.3 GB/s`), not runtime model KV paging.
- **Custom `__dp4a` Quantization + AWM-RCO**: `Q2_DP4A` (2.25 bpw, G=64), `Q3_DP4A` (3.125 bpw, G=128), `Q4_DP4A` (4.125 bpw, G=128), `embed_tokens` in `HOST_PINNED` `Q8_0`/`FP16`. Calibrated archives carry the `GSQ_RCO_CALIBRATED` header flag and `GSQ_RCO_APPLIED` per-tensor flags (Activation-Weighted Clipped Scale + Blocked Cholesky RCO Compensation).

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
- **Batched Prefill & Verify Scaling on GTX 1650 (`q3-rco`)**:
  - Prefill (`logits=OFF`): `M=1` `54.04 tok/s` -> **`M=16` `154.36 tok/s` (2.86x)**; end-to-end EN Prefill **`103.59 tok/s` (TTFT `186.8 ms`)**, JA Prefill **`80.49 tok/s` (TTFT `216.4 ms`)** (2.2-2.5x faster TTFT than M=1).
  - Verify (`logits=ON`): `M=1` `20.83 ms` (`48.01 tok/s`), `M=2` `36.71 ms` (`54.49 tok/s`), `M=4` `45.25 ms` (`88.40 tok/s`), `M=8` `71.81 ms` (`111.40 tok/s`), `M=16` `124.45 ms` (`128.56 tok/s`).
- **Honest Multi-Task Speculative Comparison (`q3-rco`, `--max-ctx 4096 --chat --no-think`, GTX 1650 4 GB)**:
  All speculative modes verified lossless (32/32 bit-identical tokens across speculative modes on Fibonacci parity check). See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) and [`tools/bench_suite.ps1`](tools/bench_suite.ps1) to reproduce every number from official BF16 weights.

| Mode | Task 1: Code (128 tok) | Task 2: JA Essay (128 tok) | Task 3: EN Reasoning (128 tok) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`baseline` (`M=1` CUDA Graph)** | **`46.46 tok/s`** | **`45.97 tok/s`** *(looped on 1 sentence)* | **`45.83 tok/s`** | Fastest current decode on 4 GB GTX 1650 |
| **`mtp-q3` (`M=2`)** | `29.08 tok/s` (tau=0.57, 57.5%) | — | — | Up to `31.57 tok/s` (66.7% acc) on short code |
| **`mtp-q2` (`M=2`)** | `26.26 tok/s` (tau=0.49) | `17.37 tok/s` (tau=0.14, no loop) | `21.71 tok/s` (tau=0.32) | 65.3 MiB VRAM; Q2 hurts accept vs Q3 |
| **`dspark` (`mtp-q2`, dynamic `M`)** | `23.38 tok/s` (tau=0.37, 20% rb) | `21.09 tok/s` (tau=0.05, 15% rb, no loop) | `20.91 tok/s` (tau=0.15, 23% rb) | Cuts rollbacks 99% -> 15% on hard JA prose |
| **`dflash-q2` (`M=8` parallel)** | `19.93 tok/s` (tau=1.65) | `10.02 tok/s` (tau=0.24, no loop) | `13.84 tok/s` (tau=0.95) | Highest tau; 346.6 MiB causes WDDM paging on 4 GB |
| **`dfly` (`mtp-q2` + `dflash-q2`)** | `23.02 tok/s` (tau=0.37, 12 sw) | `18.85 tok/s` (tau=0.05, 20 sw, no loop) | `20.02 tok/s` (tau=0.14, 14 sw) | Adaptive drafter switching verified |

*Honest bottleneck disclosure*: On non-Tensor-Core `sm_75` (GTX 1650), `M=2` verify currently costs `1.73x` of CUDA-graphed `M=1` (`36.7 ms` vs `20.8 ms`) plus rollback overhead on rejection, putting the `M=2` break-even around tau > 0.80.

```powershell
# Reproduce full build (DLL + 0-spill CI gate + zero-Python magatama_infer.exe) and fair 3-task benchmark
.\build.ps1
.\tools\bench_suite.ps1 -Model E:\LLM\models\qwen3.5-9b-magatama-q3-rco.mgtm -Tokenizer E:\LLM\models\qwen3.5-9b\tokenizer.json -Mtp E:\LLM\models\qwen3.5-9b-mtp-q3.mgtm -Dflash E:\LLM\models\qwen3.5-9b-dflash-q3.mgtm -MaxCtx 4096 -MaxTokens 128
```

## License
Licensed under the [Apache License, Version 2.0](LICENSE).
