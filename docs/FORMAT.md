# Phase 0 仕様書: GTX 1650 (`sm_75`) 特化・独自量子化フォーマット (`Q2_SM75` / `Q3_SM75`)

対象モデル: **Qwen/Qwen3.5-9B** (Apache-2.0, 32層: 24層 Gated DeltaNet + 8層 Gated Full Attention, `hidden=4096`, `ffn=12288`, `vocab=248320`)  
対象GPU: **NVIDIA GeForce GTX 1650** (Turing `sm_75`, 4 GB GDDR6 / 192 GB/s, Tensor Core 非搭載, `__dp4a` INT8 内積 12 TOPS, `hfma2` FP16 6 TFLOPS)  
量子化アルゴリズム（予定）: **GSQ-RCO**（Gumbel-Softmax Quantization + Riemannian Constrained Optimization）を `Q2_SM75` / `Q3_SM75` / `Q4_SM75` 奇数グリッドに適用

## 1. 4 GB VRAM 収容マップ（推定値・Windows WDDM 画面出力込み）

| コンポーネント | 形式 / 配置 | パラメータ規模 | 推定サイズ |
| :--- | :--- | :---: | ---: |
| `embed_tokens` | Host Pinned RAM (FP16 or Q8) | ~1.02 B | VRAM 0 MB (RAM 1.0–2.0 GB) |
| 本体 32層（FFN / DeltaNet / Attn） | `Q2_SM75` (2.25 bpw) + `Q3_SM75` (3.125 bpw) 混合 (RCO最適配分) | ~7.0 B | ~2,320 MB |
| `lm_head` | 4-bit (`Q4_SM75`, 4.125 bpw) | ~1.02 B | ~540 MB |
| Gated DeltaNet 固定状態（24層） | FP32 状態テンソル | 固定サイズ | ~48 MB |
| Full Attention KVキャッシュ（8層, 4 KV head） | 4-bit 圧縮 KV（32K 文脈） | 8 KB / tok | ~256 MB |
| CUDA Graph + Scratchpad | 静的確保（M = 1, 2, 4, 8, 16） | 固定 | ~150 MB |
| **VRAM 合計（推定）** | | | **~3,314 MB** |

## 2. 量子化の数式と `__dp4a` 展開の代数的恒等式

- `Q2_SM75` (group=64, 2.25 bpw): $w \approx s_w(2q - 3), q \in \{0..3\}$, 内積 $= s_w s_x (2 \sum q_i \hat{x}_i - 3 \sum \hat{x}_i)$
- `Q3_SM75` (group=128, 3.125 bpw): $w \approx s_w(2q - 7), q \in \{0..7\}$, 内積 $= s_w s_x (2 \sum q_i \hat{x}_i - 7 \sum \hat{x}_i)$
