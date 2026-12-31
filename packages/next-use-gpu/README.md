# next-use-gpu

Compile numeric TypeScript loops marked with `"use gpu"` or `"use wasm"` to **WebGPU WGSL**, **SIMD WebAssembly**, **NVIDIA CUDA C++**, and **Vulkan GLSL 450** shaders in Next.js, Node, and native apps.

Live demo: https://use-gpu.vercel.app

## What's new in v0.3.0

- **NVIDIA CUDA Compiler & Native Engine (`emitCuda()` + `native/cuda_v2.cu`):** Compiles `"use gpu"` TypeScript loops to `__global__` CUDA C++ kernels and ships a 5-layer NVIDIA CUDA ablation engine (warp-shuffle + shared-memory top-K, pinned async DMA / optional GPUDirect Storage `cuFileRead`, and CUDA Graphs replay).
- **Cross-Vendor Vulkan 1.2 Compiler & Native Engine (`emitVulkanGlsl()` + `native/vulkan_v2.cpp` + `native/use_gpu_v2.comp`):** Compiles `"use gpu"` loops to `#version 450` Vulkan Compute shaders (`std430` SSBOs + push constants) and ships a Vulkan 1.2 compute engine targeting NVIDIA, AMD RDNA, Intel Arc, Qualcomm Adreno, and ARM Mali on Linux, Windows, and Android.
- **5-Layer Hardware Primitives (`v0.2.0+`):** `AutoSoATable` (`128 B`-aligned, `16 B/row`), `PgoScratchSlab` (O(1) reset/discard, `0` mallocs), `rankFilterSoA`, `WebGpuRankEngine` (`5M-50M` rows), `SpeculativeLookAhead`, and Apple Silicon Metal 4 (`native/apple_silicon_v2.mm`).

## What it accelerates

- **Accelerated (GPU or Wasm):** Dense numeric loops over `Float32Array`, `Int32Array`, and `Uint32Array` such as row filtering, simulations, aggregations, prefix sums, and 2D pixel filters. Reused scratch and buffer pools avoid per-frame allocations.
- **Plain JavaScript:** DOM updates, string handling, object graphs, and small scalar functions. With `auto: true`, lightweight functions remain in JS automatically.

## Install

```bash
npm install next-use-gpu
```

## Quick start (zero config)

```ts
import { gpu, wasm } from "next-use-gpu";

export const shockPrices = gpu((prices: Float32Array, beta: Float32Array, rows: number, tick: number) => {
  for (let i = 0; i < rows; i++) {
    const shock = Math.sin(i * 0.017 + tick) * 0.008 * beta[i];
    prices[i] = Math.min(Math.max(prices[i] * (1.0 + shock), 1.0), 2500.0);
  }
});

shockPrices(prices, beta, prices.length, tick);
```

## Build-time compilation (Next.js)

To compile `"use gpu"` / `"use wasm"` files at build time with zero parser in the browser bundle, wrap `next.config.ts`:

```ts
// next.config.ts
import { withUseGpu } from "next-use-gpu/next";

export default withUseGpu({ reactStrictMode: true }, { auto: true });
```

```ts
// src/kernels/prices.gpu.ts
import { clamp } from "next-use-gpu/runtime";

export function shockPrices(
  prices: Float32Array,
  beta: Float32Array,
  rows: number,
  tick: number
): void {
  "use gpu";
  for (let i = 0; i < rows; i++) {
    const shock = Math.sin(i * 0.017 + tick) * 0.008 * beta[i];
    prices[i] = clamp(prices[i] * (1.0 + shock), 1.0, 2500.0);
  }
}
```

## Subpath exports

- **`next-use-gpu`:** Zero-config `gpu(fn)` / `wasm(fn)` wrappers plus compiler API (`compileKernelBundle`, `analyzeModuleAuto`, `transformSource`, `probeDevice`).
- **`next-use-gpu/next`:** `withUseGpu` Next.js Webpack and Turbopack plugin.
- **`next-use-gpu/runtime`:** Browser-safe runtime (`WasmKernelRuntime`, `WebGpuKernelRuntime`, `WasmResidentBuffer`, `clamp`, `select`, `f32`, `i32`, `u32`). Zero compiler or Node dependencies.

## License

MIT
