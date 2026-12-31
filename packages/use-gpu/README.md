# use-gpu

Add `"use gpu"` to TypeScript and React/shadcn/ui hot loops to compile them to **WebGPU WGSL**, **SIMD WebAssembly**, **NVIDIA CUDA C++**, **Vulkan GLSL 450**, **128B-aligned Auto-SoA**, **zero-malloc PGO scratch slabs**, and **Apple Metal 4**.

- **Live interactive benchmark (Mac, iPhone, Windows, Linux, Android):** https://use-gpu.vercel.app
- **Source & native Metal 4 / CUDA / Vulkan engines (MIT):** https://github.com/anusheel/next-use-gpu

## Supported Hardware & Backends (v0.3.0)

| Backend | OS / Runtime | Hardware | Source / API |
| :--- | :--- | :--- | :--- |
| **WebGPU WGSL** | Chrome, Safari 26+, Edge, Firefox | Apple Silicon, NVIDIA, AMD, Intel, Adreno, Mali | `gpu()`, `WebGpuRankEngine`, `emitWgsl()` |
| **Wasm SIMD128 / Relaxed FMA** | All Browsers, Node.js, Edge | Any ARM64 / x86_64 CPU (auto fallback) | `wasm()`, `emitWasm()`, `probeDevice()` |
| **Apple Metal 4** | macOS, iOS | Apple Silicon (`M1`-`M5`, A-series) | `native/apple_silicon_v2.mm` |
| **NVIDIA CUDA** | Linux, Windows | NVIDIA GPUs (`sm_60+` through Blackwell) | `emitCuda()`, `native/cuda_v2.cu` |
| **Vulkan 1.2 Compute** | Linux, Windows, Android | NVIDIA, AMD RDNA, Intel Arc, Adreno, Mali | `emitVulkanGlsl()`, `native/vulkan_v2.cpp` + `.comp` |

## Install

```bash
npm install use-gpu
```

For ShadCN UI components with built-in GPU/Wasm acceleration and `useGpuLookAhead()`:

```bash
npm install use-gpu shadcn-gpu
```

## Quick Start

```ts
import { gpu, AutoSoATable, PgoScratchSlab, WebGpuRankEngine, SpeculativeLookAhead } from "use-gpu";

// 1. Zero-config GPU / Wasm loop
export const shockPrices = gpu((prices: Float32Array, beta: Float32Array, rows: number, tick: number) => {
  for (let i = 0; i < rows; i++) {
    const shock = Math.sin(i * 0.017 + tick) * 0.008 * beta[i];
    prices[i] = Math.min(Math.max(prices[i] * (1.0 + shock), 1.0), 2500.0);
  }
});

// 2. 128B-aligned Auto-SoA + persistent WebGPU compute (auto CPU-SoA fallback)
const table = AutoSoATable.synthetic(1_000_000);
const engine = new WebGpuRankEngine();
await engine.init(table);
const top40 = await engine.run({ category: 3, weight: 1.35, topK: 40 });
```

## Next.js Build Plugin (Optional)

```ts
// next.config.ts
import { withUseGpu } from "use-gpu/next";

export default withUseGpu({ reactStrictMode: true }, { auto: true });
```

## Verified Apple M5 Pro Ablation (1M rows, exact parity)

| Layer | Median latency | Speedup | Notes |
| :--- | ---: | ---: | :--- |
| Standard App (`256 B` AoS + heap growth + CPU sort) | `9.57 ms` | `1.0x` | `256 MB` touched |
| + L1/L2 Cache (`AutoSoATable` + `128 B` align + `PgoScratchSlab`) | `1.02 ms` | `9.4x` | `16 MB` touched, `0` mallocs |
| + Flash-to-GPU DMA (`MTLIOCommandQueue`) | `0.69 ms` | `19.7x` | Cold NVMe vs `13.61 ms` POSIX AoS (`23.2 GB/s`) |
| + Metal 4 Zero-Copy + GPU `MTLIndirectCommandBuffer` | **`0.43 ms`** | **`22.2x`** | `2,317 Hz` headroom, `0` CPU draw calls |
| + Touch/Hover Look-Ahead (`80 ms` tap window) | **`<0.1 ms` swap** | **pre-run** | `0.43 ms` pre-computed on press; miss discard `0` frees |

Try the live 5M-50M row race (Standard ShadCN JS vs. Blood 0.0.24 Wasm vs. `"use gpu"`) on your own Mac or iPhone at **https://use-gpu.vercel.app**.

## License

MIT
