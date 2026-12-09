# Magatama Backend Portability Specification (CUDA `sm_61+` -> Vulkan / WGPU)

## 1. Target GPU Scope
- **CUDA Tier 1 (`sm_61+` `__dp4a`)**: GTX 1050 Ti / GTX 1060 3GB (CUDA 12.x), GTX 1650 / 1660 (`sm_75`), RTX 2050 / 3050 Laptop 4GB (`sm_86`), RTX 4050 6GB (`sm_89`).
- **Future Tier 2 (Vulkan / WGPU Compute)**: AMD RX 570 / 580 4GB, Radeon 780M/680M iGPU, Intel Arc/Iris Xe, Apple Silicon (Metal via WGPU).

## 2. Context Length & Tiered KV Architecture (User-Selectable 512..256K)
- **24 Gated DeltaNet layers**: O(1) constant state (`49.5 MiB`) regardless of context length.
- **8 Full Attention layers (KV4, 9.0 KiB/tok)**:
  - `4K` = `36 MiB`, `64K` = `576 MiB` (100% VRAM resident on 4 GB GPUs), `256K` = `2,304 MiB` (2.25 GiB: VRAM hot ring + `HOST_PINNED` cold pages prefetched asynchronously during the 3 intervening DeltaNet layers; 100% VRAM resident on 8 GB+ GPUs).
- Benchmarks default to **256K** (`64K+` recommended); users can configure any value down to `512` via `--ctx`.

## 3. Compute Primitive Mapping
- **CUDA (`sm_61+`)**: `__dp4a(int32_t a, int32_t b, int32_t c)`.
- **Vulkan**: `VK_KHR_shader_integer_dot_product` (`dotPacked4x8EXT` / `OpSDotKHR`).
- **WGPU / WGSL**: `dot4I8Packed(u32, u32) -> i32`.
- **Width-Invariance**: Fixed `KV_SPLIT_SIZE = 256` and deterministic subgroup reductions across all backends.
