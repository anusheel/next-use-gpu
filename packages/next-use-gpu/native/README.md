# use-gpu Native GPU Backends

All three native engines implement the exact same 5-layer hardware stack (`128 B` Auto-SoA, `PgoScratchSlab`, Storage-to-GPU DMA, fused threadgroup/warp top-K compute with zero-CPU-overhead replay, and `80 ms` speculative look-ahead) and verify exact parity against Layer 0.

| Backend | Source | Target Hardware | Build Command |
| :--- | :--- | :--- | :--- |
| **Apple Metal 4** | `apple_silicon_v2.mm` | macOS & iOS (Apple Silicon M1-M5, A-series) | `make metal && ./apple_silicon_v2` |
| **NVIDIA CUDA** | `cuda_v2.cu` | Linux & Windows (NVIDIA Pascal `sm_60+` through Blackwell) | `make cuda && ./cuda_v2` |
| **Vulkan 1.2 Compute** | `vulkan_v2.cpp` + `use_gpu_v2.comp` | Linux, Windows, Android (NVIDIA, AMD RDNA, Intel Arc, Adreno, Mali) | `make vulkan && ./vulkan_v2` |

For NVIDIA GPUDirect Storage (`cuFileRead` direct NVMe-to-VRAM DMA on Linux), build with `make cuda-gds`.
