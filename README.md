# next-use-gpu

Compile numeric TypeScript loops marked with `"use gpu"` or `"use wasm"` to WebGPU WGSL shaders and SIMD WebAssembly inside Next.js, with an optional 68-component ShadCN UI library (`shadcn-gpu`).

Live demo: https://use-gpu-v2.vercel.app (v1 playground: https://next-use-gpu-preview.vercel.app)

## What's new in v0.2.0

- **`AutoSoATable` (`128 B` cache-line aligned):** Packs hot numeric columns (`price`, `delta`, `flags`, `id`) at `16 B/row` instead of `256 B/row` AoS objects (`16x` less memory traffic).
- **`PgoScratchSlab` (`0` per-frame mallocs):** Reusable `128 B`-aligned bump slab with O(1) `reset()` and `discard()`.
- **`rankFilterSoA` & `WebGpuRankEngine`:** L1-tiled (`64 KB`) filter+score+top-K kernel plus a persistent WebGPU WGSL threadgroup-SRAM shader supporting `5M-50M` rows inside default `128 MB` WebGPU storage limits (with automatic CPU-SoA fallback).
- **`SpeculativeLookAhead` & `useGpuLookAhead` (`shadcn-gpu`):** Pre-computes heavy view updates during pointer hover / touch-down (`~80 ms` tap window) so clicks swap in `<0.1 ms` and misses discard in O(1) with `0` frees.
- **Native Apple Silicon reference (`packages/next-use-gpu/native/apple_silicon_v2.mm`):** App-Store-legal macOS/iOS Metal 4 + `MTLIOCommandQueue` Flash-to-GPU DMA + `MTLIndirectCommandBuffer` + `vm_allocate` zero-copy + `QOS_CLASS_USER_INTERACTIVE` engine.

### Apple M5 Pro v0.2.0 Ablation (1M rows, exact parity)

| Layer | Median latency | Speedup | Notes |
| :--- | ---: | ---: | :--- |
| Standard App (`256 B` AoS + heap growth + CPU sort) | `9.57 ms` | `1.0x` | `256 MB` touched |
| + L1/L2 Cache (`AutoSoATable` + `128 B` align + `64 KB` L1 tile + `PgoScratchSlab`) | `1.02 ms` | `9.4x` | `16 MB` touched, `0` mallocs |
| + Direct Flash-to-GPU DMA (`MTLIOCommandQueue`) | `0.69 ms` | `19.7x` | Cold NVMe load vs `13.61 ms` POSIX AoS (`23.2 GB/s`, `0` CPU `read()`) |
| + Metal 4 Zero-Copy + GPU `MTLIndirectCommandBuffer` | **`0.43 ms`** | **`22.2x`** | `2,317 Hz` headroom, `0` CPU draw calls, `0` mallocs |
| + Touch/Hover Look-Ahead (`80 ms` tap window) | **`<0.1 ms` swap** | **pre-run** | `0.43 ms` compute finishes `185x` before finger lift; miss discard `0` frees |

## What it does

- **`next-use-gpu` (`packages/next-use-gpu`):** Compiles a typed subset of TypeScript loops over `Float32Array`, `Int32Array`, and `Uint32Array` into WebGPU compute shaders (WGSL) and WebAssembly SIMD modules. Includes a Next.js Webpack and Turbopack plugin (`withUseGpu`), runtime hardware detection, and reused memory buffers to avoid per-frame allocations.
- **`shadcn-gpu` (`packages/shadcn-gpu`):** 68 ShadCN UI components for React and Next.js. 13 compute-heavy components (`DataTable`, `Chart`, `Command`, `Calendar`, `ScrollArea`, `Slider`, `Carousel`, `Progress`, `Resizable`, `Combobox`, `DatePicker`, `MessageScroller`, `Trace`) run their hot loops on GPU or Wasm. The other 55 standard UI controls stay plain React and DOM.

## Scope

Use `"use gpu"` or `"use wasm"` for tight numeric loops over typed arrays (table filtering, waveform generation, fuzzy ranking, prefix sums, 2D grids). Keep DOM updates, string manipulation, object graphs, and small scalar work in plain JavaScript. When `auto: true` is enabled, small functions automatically stay in JS instead of paying dispatch overhead.

## How it works

<p align="center">
  <img src="docs/architecture.svg" alt="next-use-gpu architecture: build-time compilation to WGSL and 7 hardware-tuned Wasm targets, browser hardware probe, and per-thread zero-lock memory allocator" width="100%" />
</p>

### Hardware-specific Wasm binaries

Instead of shipping one lowest-common-denominator Wasm file, `next-use-gpu` compiles up to 7 hardware-tuned targets per kernel so every device runs the widest vector instructions its CPU supports:

| Target binary | Vector instructions | Floats / loop | Typical devices |
| :--- | :--- | ---: | :--- |
| `scalar-u1.wasm` | Scalar fallback | 1 | Older browsers, restricted WebViews, environments without Wasm SIMD |
| `simd128-u1.wasm` | 128-bit SIMD | 4 | Older phones and low-core Safari/Firefox |
| `simd128-u2.wasm` | 128-bit SIMD (2x unroll) | 8 | Older Intel, AMD, and Snapdragon laptops without Relaxed SIMD |
| `simd128-u4.wasm` | 128-bit SIMD (4x unroll) | 16 | High-core CPUs without Relaxed SIMD |
| `relaxed-fma-u1.wasm` | Relaxed SIMD FMA | 4 | iPhone and iPad Safari, mobile Chrome |
| `relaxed-fma-u2.wasm` | Relaxed SIMD FMA (2x unroll) | 8 | Mainstream x86-64 and ARM64 laptops |
| `relaxed-fma-u4.wasm` | Relaxed SIMD FMA (4x unroll) | 16 | Apple Silicon (M-series) and modern desktop AVX2/AVX-512 CPUs |

**How binaries are served:**
- **With `withUseGpu` (Next.js build plugin):** Compact per-tier Wasm binaries (`relaxed-fma-u4`, `simd128-u2`, `scalar-u1`, typically a few hundred bytes each) are emitted at build time; `selectBestWasmArtifact()` validates and activates the fastest supported binary automatically on load.
- **With static CDN hosting (`probeDevice` + `selectTargetBinary`):** Host all 7 pre-built `.wasm` files statically; the browser runs a quick once-per-device probe (cached in `localStorage`) and downloads only the single binary matched to that hardware.

### Per-thread browser memory allocator

Standard Wasm wrappers allocate and copy JS typed arrays on every call, triggering OS `malloc` locks and GC pauses. Each `WasmKernelRuntime` gives each thread its own isolated memory layout so hot frames run with zero locks and zero JS heap churn:
- **Reusable memory pool (`ThreadSlabPool` + `WasmResidentBuffer`):** Pre-warms size-bucketed buffers inside Wasm linear memory. Long-lived datasets (tables, charts, canvas shapes) stay resident across frames with zero JS-to-Wasm copies.
- **Per-call scratch buffer (`FrameBumpArena`):** Local temporary arrays inside a kernel bump a single pointer and reset in O(1) when the call returns.
- **GPU ring buffer (`GpuRingAllocator`):** Reuses pre-allocated read, read-write, and uniform GPU buffers across WebGPU compute dispatches.

## Install

```bash
npm install use-gpu
# or directly:
npm install next-use-gpu shadcn-gpu
```

## Quick start (zero config)

Import `gpu` or `wasm` and call your function directly. No `next.config.ts` changes required:

```ts
import { gpu, wasm } from "next-use-gpu";

export const shockPrices = gpu((prices: Float32Array, beta: Float32Array, rows: number, tick: number) => {
  for (let i = 0; i < rows; i++) {
    const shock = Math.sin(i * 0.017 + tick) * 0.008 * beta[i];
    prices[i] = Math.min(Math.max(prices[i] * (1.0 + shock), 1.0), 2500.0);
  }
});

export const sumSquared = wasm((values: Float32Array, n: number) => {
  let sum = 0.0;
  for (let i = 0; i < n; i++) sum += values[i] * values[i];
  return sum;
});

shockPrices(prices, beta, prices.length, tick);
```

## Production Next.js setup (optional build-time compilation)

For zero-parser browser bundles, add 1 line to `next.config.ts` so `"use gpu"` and `"use wasm"` files compile at build time:

1. Wrap your Next.js config:

```ts
// next.config.ts
import { withUseGpu } from "next-use-gpu/next";

export default withUseGpu({ reactStrictMode: true }, { auto: true });
```

2. Write a numeric loop with `"use gpu"` or `"use wasm"`:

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

3. Import `shadcn-gpu` styles and components (no `next.config.ts` needed):

```css
/* app/globals.css (Tailwind v4) */
@import "tailwindcss";
@import "shadcn-gpu/styles.css";
```

```tsx
// app/page.tsx
import { DataTable } from "shadcn-gpu";

export default function Page() {
  return <DataTable rowCount={100_000} visibleRows={14} />;
}
```

## Benchmarks (4 threads, 1M rows per tick x 40 = 40M updates)

Measured with `./scripts/bench-alloc-profile.sh --threads 4 --rows 250000 --iters 40` using macOS `DYLD_INTERPOSE` (`libmalloc` and `pthread_mutex_lock`) and Linux `bpftrace` (`libc:malloc` and `futex`):

### Apple M5 Pro (macOS 27.3, SIP enabled)
| Implementation | 1M-row tick | Relative | OS `malloc` calls | Bytes allocated | OS mutex locks | RSS delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| JS object loop (`rows.map`) | `4.87 ms` | `25.0x` slower | `551,571` | `170.8 MB` | `5,169` (`123` cont.) | `+813.1 MB` |
| Typed `Float32Array` JS | `2.88 ms` | `14.1x` slower | `24,807` | `34.3 MB` | `645` (`16` cont.) | `+8.09 MB` |
| Base Wasm SIMD (per-tick copy) | `0.58 ms` | `2.85x` slower | `12,493` | `327.2 MB` | `542` | `+275.6 MB` |
| **`next-use-gpu` (Wasm SIMD + reused buffers)** | **`0.20 ms`** | **`1.0x`** | **`3,503`** (`-99.4%`) | **`2.93 MB`** (`-99.1%` vs. Wasm) | **`61`** (`-98.8%`) | **`+0.02 MB`** |

### Linux Intel Xeon Platinum 8468 (`bpftrace`)
| Implementation | 1M-row tick | Relative | OS `malloc` calls | Bytes allocated | OS futex locks | RSS delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| JS object loop (`rows.map`) | `47.89 ms` | `31.1x` slower | `632,848` | `242.3 MB` | `9,298` (`7.98s`) | `+726.2 MB` |
| Typed `Float32Array` JS | `10.64 ms` | `6.9x` slower | `22,418` | `30.4 MB` | `519` (`2.55s`) | `+0.50 MB` |
| Base Wasm SIMD (per-tick copy) | `6.15 ms` | `4.0x` slower | `14,364` | `329.0 MB` | `567` (`0.64s`) | `+228.8 MB` |
| **`next-use-gpu` (Wasm SIMD + reused buffers)** | **`1.54 ms`** | **`1.0x`** | **`2,688`** (`-99.6%`) | **`2.61 MB`** (`-99.2%` vs. Wasm) | **`69`** (`-99.3%`) | **`0.00 MB`** |

## Verify locally

```bash
npm install
npm test
./scripts/bench-alloc-profile.sh --threads 4 --rows 250000 --iters 40
```

## License

MIT
