# next-use-gpu

Compile numeric TypeScript loops marked with `"use gpu"` or `"use wasm"` to WebGPU WGSL shaders and SIMD WebAssembly in Next.js.

Live playground: https://next-use-gpu-preview.vercel.app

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
