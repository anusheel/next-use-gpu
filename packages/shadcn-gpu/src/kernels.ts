import {
  WasmKernelRuntime,
  compileKernelBundle,
  probeDevice,
  type AutoDecision,
  type CompiledKernelArtifact,
} from "next-use-gpu";

export const SHADCN_KERNEL_NAMES = [
  "stepFinancialBlotter",
  "computeBlotterVwap",
  "filterBlotterMask",
  "rasterizeChartPoints",
  "scoreFuzzyCommand",
  "aggregateCalendarHeatmap",
  "computeScrollOffsets",
  "stepWaveSobel2D",
] as const;

export type ShadcnKernelName = (typeof SHADCN_KERNEL_NAMES)[number];

/**
 * TypeScript kernels compiled by next-use-gpu (`auto: true`).
 * All WGSL shaders and WebAssembly modules are generated from this source.
 */
export const SHADCN_KERNEL_SOURCE = `
export function stepFinancialBlotter(
  prices: Float32Array,
  deltas: Float32Array,
  beta: Float32Array,
  rows: i32,
  tick: f32
): void {
  "use gpu";
  for (let i = 0; i < rows; i++) {
    const p = prices[i];
    const b = beta[i];
    const shock = Math.sin(f32(i) * 0.017 + tick) * 0.008 * b;
    const next = clamp(p * (1.0 + shock), 1.0, 2500.0);
    prices[i] = next;
    deltas[i] = shock * 100.0;
  }
}

export function computeBlotterVwap(
  prices: Float32Array,
  qty: Float32Array,
  rows: i32
): f32 {
  "use wasm";
  const acc = new Float32Array(16);
  for (let k = 0; k < 16; k++) {
    acc[k] = 0.0;
  }
  for (let i = 0; i < rows; i++) {
    const lane = i & 7;
    const p = prices[i];
    const q = qty[i];
    acc[lane] = acc[lane] + p * q;
    acc[lane + 8] = acc[lane + 8] + q;
  }
  let notional: f32 = 0.0;
  let volume: f32 = 0.0;
  for (let k = 0; k < 8; k++) {
    notional += acc[k];
    volume += acc[k + 8];
  }
  return volume > 0.0 ? notional / volume : 0.0;
}

export function filterBlotterMask(
  prices: Float32Array,
  deltas: Float32Array,
  mask: Uint32Array,
  rows: i32,
  minPrice: f32,
  onlyGainers: i32
): void {
  "use gpu";
  for (let i = 0; i < rows; i++) {
    const p = prices[i];
    const d = deltas[i];
    const passPrice = p >= minPrice;
    const passGain = onlyGainers == 0 || d > 0.0;
    mask[i] = passPrice && passGain ? u32(1) : u32(0);
  }
}

export function rasterizeChartPoints(
  outY: Float32Array,
  points: i32,
  tick: f32,
  freq: f32,
  amp: f32
): void {
  "use gpu";
  for (let i = 0; i < points; i++) {
    const t = f32(i) * freq + tick;
    const primary = Math.sin(t) * amp;
    const harmonic = Math.cos(t * 2.5 - tick * 0.5) * (amp * 0.35);
    outY[i] = primary + harmonic;
  }
}

export function scoreFuzzyCommand(
  charMasks: Uint32Array,
  prefixHashes: Uint32Array,
  scores: Int32Array,
  items: i32,
  queryMask: u32,
  queryHash: u32
): i32 {
  "use wasm";
  let matches: i32 = 0;
  for (let i = 0; i < items; i++) {
    const cm = charMasks[i];
    if ((cm & queryMask) == queryMask) {
      const ph = prefixHashes[i];
      const prefixBonus = ph == queryHash ? 100 : 0;
      const extraBits = Math.clz32(i32(cm ^ queryMask));
      scores[i] = 50 + prefixBonus + extraBits;
      matches += 1;
    } else {
      scores[i] = 0;
    }
  }
  return matches;
}

export function aggregateCalendarHeatmap(
  dayHits: Uint32Array,
  intensities: Float32Array,
  rows: i32,
  maxHits: f32
): void {
  const denom = Math.max(maxHits, 1.0);
  for (let i = 0; i < rows; i++) {
    const hits = f32(dayHits[i]);
    const ratio = clamp(hits / denom, 0.0, 1.0);
    intensities[i] = Math.sqrt(ratio);
  }
}

export function computeScrollOffsets(
  heights: Float32Array,
  offsets: Float32Array,
  rows: i32
): f32 {
  let cursor: f32 = 0.0;
  for (let i = 0; i < rows; i++) {
    offsets[i] = cursor;
    cursor = cursor + heights[i];
  }
  return cursor;
}

export function stepWaveSobel2D(
  outRgba: Uint32Array,
  width: i32,
  height: i32,
  tick: f32,
  edgeGain: f32
): void {
  "use gpu";
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const fx = f32(x) * 0.06;
      const fy = f32(y) * 0.06;
      const c = Math.sin(fx + tick) + Math.cos(fy - tick * 0.7) + Math.sin((fx + fy) * 0.7 + tick * 0.5);
      const l = Math.sin(fx - 0.06 + tick) + Math.cos(fy - tick * 0.7) + Math.sin((fx + fy - 0.06) * 0.7 + tick * 0.5);
      const r = Math.sin(fx + 0.06 + tick) + Math.cos(fy - tick * 0.7) + Math.sin((fx + fy + 0.06) * 0.7 + tick * 0.5);
      const t = Math.sin(fx + tick) + Math.cos(fy - 0.06 - tick * 0.7) + Math.sin((fx + fy - 0.06) * 0.7 + tick * 0.5);
      const b = Math.sin(fx + tick) + Math.cos(fy + 0.06 - tick * 0.7) + Math.sin((fx + fy + 0.06) * 0.7 + tick * 0.5);
      const gx = r - l;
      const gy = b - t;
      const edge = clamp(Math.sqrt(gx * gx + gy * gy) * edgeGain, 0.0, 1.0);
      const base = clamp((c + 3.0) * 0.1666667, 0.0, 1.0);
      const red = u32(clamp(Math.floor(base * 16.0 + edge * 220.0), 0.0, 255.0));
      const grn = u32(clamp(Math.floor(base * 163.0 + edge * 240.0), 0.0, 255.0));
      const blu = u32(clamp(Math.floor(base * 199.0 + edge * 255.0), 0.0, 255.0));
      outRgba[y * width + x] = red | (grn << u32(8)) | (blu << u32(16)) | (u32(255) << u32(24));
    }
  }
}

export function formatTinyBadgeCount(count: i32): i32 {
  return clamp(count, 0, 99);
}
`.trim();

export interface CompiledShadcnKernels {
  kernels: CompiledKernelArtifact[];
  kernelsByName: Record<ShadcnKernelName, CompiledKernelArtifact>;
  decisions: AutoDecision[];
  wasmRuntime: WasmKernelRuntime;
}

let cachedBundle: CompiledShadcnKernels | null = null;

export function getCompiledShadcnKernels(): CompiledShadcnKernels {
  if (cachedBundle) return cachedBundle;
  const profile = probeDevice({ probeRows: 16_384, probeIters: 4 });
  const bundle = compileKernelBundle(SHADCN_KERNEL_SOURCE, "shadcn-kernels.gpu.ts", {
    auto: true,
    deviceProfile: profile,
  });
  const map = new Map(bundle.kernels.map((k) => [k.ir.name, k]));
  const byName = {} as Record<ShadcnKernelName, CompiledKernelArtifact>;
  for (const name of SHADCN_KERNEL_NAMES) {
    const found = map.get(name);
    if (!found) throw new Error(`[shadcn-gpu] Expected compiled kernel '${name}' missing from bundle.`);
    byName[name] = found;
  }
  cachedBundle = {
    kernels: bundle.kernels,
    kernelsByName: byName,
    decisions: bundle.decisions,
    wasmRuntime: new WasmKernelRuntime(0, 512),
  };
  return cachedBundle;
}

/** ASCII a-z / 0-9 character bitmask and 2-character prefix hash for fuzzy search. */
export function encodeCommandQuery(text: string): { charMask: number; prefixHash: number } {
  const lower = text.trim().toLowerCase();
  let mask = 0;
  for (let i = 0; i < lower.length; i++) {
    const code = lower.charCodeAt(i);
    if (code >= 97 && code <= 122) mask |= 1 << (code - 97);
    else if (code >= 48 && code <= 57) mask |= 1 << (26 + (code % 6));
  }
  const c0 = lower.length > 0 ? lower.charCodeAt(0) : 0;
  const c1 = lower.length > 1 ? lower.charCodeAt(1) : 0;
  return { charMask: mask >>> 0, prefixHash: ((c0 << 8) | c1) >>> 0 };
}

const f = Math.fround;
const clampNum = (x: number, lo: number, hi: number): number => (x < lo ? lo : x > hi ? hi : x);

/** Plain JS reference implementations for parity testing and benchmarking. */
export const jsReferenceKernels = {
  stepFinancialBlotter(prices: Float32Array, deltas: Float32Array, beta: Float32Array, rows: number, tick: number): void {
    const t = f(tick);
    for (let i = 0; i < rows; i++) {
      const shock = f(f(f(Math.sin(f(f(i) * f(0.017) + t))) * f(0.008)) * beta[i]!);
      prices[i] = clampNum(f(prices[i]! * f(1.0 + shock)), 1.0, 2500.0);
      deltas[i] = f(shock * 100.0);
    }
  },

  computeBlotterVwap(prices: Float32Array, qty: Float32Array, rows: number): number {
    const acc = new Float32Array(16);
    for (let i = 0; i < rows; i++) {
      const lane = i & 7;
      const q = qty[i]!;
      acc[lane] = f(acc[lane]! + f(prices[i]! * q));
      acc[lane + 8] = f(acc[lane + 8]! + q);
    }
    let notional = 0;
    let volume = 0;
    for (let k = 0; k < 8; k++) {
      notional = f(notional + acc[k]!);
      volume = f(volume + acc[k + 8]!);
    }
    return volume > 0 ? f(notional / volume) : 0;
  },

  filterBlotterMask(prices: Float32Array, deltas: Float32Array, mask: Uint32Array, rows: number, minPrice: number, onlyGainers: number): void {
    const mp = f(minPrice);
    for (let i = 0; i < rows; i++) {
      mask[i] = prices[i]! >= mp && (onlyGainers === 0 || deltas[i]! > 0) ? 1 : 0;
    }
  },

  rasterizeChartPoints(outY: Float32Array, points: number, tick: number, freq: number, amp: number): void {
    const tf = f(tick);
    const ff = f(freq);
    const af = f(amp);
    const harmAmp = f(af * f(0.35));
    const halfTick = f(tf * f(0.5));
    for (let i = 0; i < points; i++) {
      const t = f(f(i) * ff + tf);
      outY[i] = f(f(f(Math.sin(t)) * af) + f(f(Math.cos(f(f(t * f(2.5)) - halfTick))) * harmAmp));
    }
  },

  scoreFuzzyCommand(charMasks: Uint32Array, prefixHashes: Uint32Array, scores: Int32Array, items: number, queryMask: number, queryHash: number): number {
    const qm = queryMask >>> 0;
    const qh = queryHash >>> 0;
    let matches = 0;
    for (let i = 0; i < items; i++) {
      const cm = charMasks[i]! >>> 0;
      if (((cm & qm) >>> 0) === qm) {
        const prefixBonus = (prefixHashes[i]! >>> 0) === qh ? 100 : 0;
        scores[i] = 50 + prefixBonus + Math.clz32((cm ^ qm) | 0);
        matches += 1;
      } else {
        scores[i] = 0;
      }
    }
    return matches;
  },

  aggregateCalendarHeatmap(dayHits: Uint32Array, intensities: Float32Array, rows: number, maxHits: number): void {
    const denom = Math.max(f(maxHits), 1.0);
    for (let i = 0; i < rows; i++) {
      intensities[i] = f(Math.sqrt(clampNum(f(dayHits[i]! / denom), 0.0, 1.0)));
    }
  },

  computeScrollOffsets(heights: Float32Array, offsets: Float32Array, rows: number): number {
    let cursor = 0;
    for (let i = 0; i < rows; i++) {
      offsets[i] = cursor;
      cursor = f(cursor + heights[i]!);
    }
    return cursor;
  },

  stepWaveSobel2D(outRgba: Uint32Array, width: number, height: number, tick: number, edgeGain: number): void {
    const tf = f(tick);
    const eg = f(edgeGain);
    const t07 = f(tf * f(0.7));
    const t05 = f(tf * f(0.5));
    const step = f(0.06);
    const wave = (px: number, py: number, sum: number) =>
      f(f(f(Math.sin(f(px + tf))) + f(Math.cos(f(py - t07)))) + f(Math.sin(f(f(sum * f(0.7)) + t05))));

    for (let y = 0; y < height; y++) {
      const fy = f(f(y) * step);
      for (let x = 0; x < width; x++) {
        const fx = f(f(x) * step);
        const s = f(fx + fy);
        const c = wave(fx, fy, s);
        const gx = f(wave(f(fx + step), fy, f(s + step)) - wave(f(fx - step), fy, f(s - step)));
        const gy = f(wave(fx, f(fy + step), f(s + step)) - wave(fx, f(fy - step), f(s - step)));
        const edge = clampNum(f(f(Math.sqrt(f(f(gx * gx) + f(gy * gy)))) * eg), 0.0, 1.0);
        const base = clampNum(f(f(c + 3.0) * f(0.1666667)), 0.0, 1.0);
        const red = clampNum(Math.floor(f(f(base * 16.0) + f(edge * 220.0))), 0, 255) >>> 0;
        const grn = clampNum(Math.floor(f(f(base * 163.0) + f(edge * 240.0))), 0, 255) >>> 0;
        const blu = clampNum(Math.floor(f(f(base * 199.0) + f(edge * 255.0))), 0, 255) >>> 0;
        outRgba[y * width + x] = (red | (grn << 8) | (blu << 16) | (255 << 24)) >>> 0;
      }
    }
  },

  formatTinyBadgeCount(count: number): number {
    return clampNum(count | 0, 0, 99);
  },
};
