# Magatama

**GTX 1650 (`sm_75` / 4 GB VRAM / Tensor Core 非搭載) 特化の、完全オープン・説明可能・検証可能な爆速ローカル LLM 推論エンジン**

- ターゲットモデル: `Qwen/Qwen3.5-9B`（Apache-2.0, 32層ハイブリッド Gated DeltaNet + Gated Full Attention + 同梱 1層 MTP ヘッド）
- 設計思想: YASAKANI に触発された垂直統合（独自 `__dp4a` ネイティブ量子化フォーマット × 専用 CUDA カーネル × CUDA Graph × 広幅一括検証）
- 量子化アルゴリズム: **GSQ-RCO**（Gumbel-Softmax Quantization + Riemannian Constrained Optimization）による厳密バイト予算割り当て
- ライセンス: Apache License 2.0（開発段階は Private Repo、準備完了後に公開）
