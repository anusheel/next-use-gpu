// Device speed probe: runs once (~10-20ms), caches per device fingerprint, and picks Wasm SIMD,
// unroll width (1x/2x/4x), thread count, arena size, and GPU workgroup settings.

import { compileKernelBundle, WasmKernelRuntime } from "./runtime.js";

export interface DeviceProfile {
  fingerprint: string;
  platform: string;
  arch: string;
  logicalCores: number;
  wasmSimd128: boolean;
  wasmRelaxedSimd: boolean;
  recommendedUnroll: 1 | 2 | 4;
  recommendedThreads: number;
  recommendedArenaPages: number;
  recommendedWgslWorkgroupSize: 32 | 64 | 128 | 256;
  calibratedGpuMinRows: number;
  measuredUnrollMs: { u1: number; u2: number; u4: number };
  measuredRelaxedGain: number;
  probeDurationMs: number;
}

const PROBE_KERNEL_SRC = `
export function probeShock(prices: Float32Array, deltas: Float32Array, beta: Float32Array, rows: i32, tick: f32): void {
  "use gpu";
  for (let i = 0; i < rows; i++) {
    const shock = Math.sin(f32(i) * 0.017 + tick) * 0.008 * beta[i];
    prices[i] = clamp(prices[i] * (1.0 + shock), 1.0, 2500.0);
    deltas[i] = shock * 100.0;
  }
}
export function probeVwap(prices: Float32Array, qty: Float32Array, rows: i32): f32 {
  "use wasm";
  const acc = new Float32Array(16);
  for (let k = 0; k < 16; k++) { acc[k] = 0.0; }
  for (let i = 0; i < rows; i++) {
    const lane = i & 7;
    const p = prices[i];
    const q = qty[i];
    acc[lane] = acc[lane] + p * q;
    acc[lane + 8] = acc[lane + 8] + q;
  }
  let num: f32 = 0.0; let den: f32 = 0.0;
  for (let k = 0; k < 8; k++) { num += acc[k]; den += acc[k + 8]; }
  return den > 0.0 ? num / den : 0.0;
}`;

// Minimal Wasm modules checking SIMD128 (f32x4.splat) and Relaxed SIMD FMA (f32x4.relaxed_madd)
const SIMD128_PROBE = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 6, 1, 96, 1, 125, 1, 125, 3, 2, 1, 0, 10, 11, 1, 9, 0, 32, 0, 253, 19, 253, 31, 0, 11]);
const RELAXED_SIMD_PROBE = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 8, 1, 96, 3, 125, 125, 125, 1, 125, 3, 2, 1, 0, 10, 22, 1, 20, 0, 32, 0, 253, 19, 32, 1, 253, 19, 32, 2, 253, 19, 253, 133, 2, 253, 31, 0, 11]);

const validateWasmProbe = (bytes: Uint8Array): boolean => {
  try {
    return typeof WebAssembly !== "undefined" && WebAssembly.validate(bytes as unknown as BufferSource);
  } catch {
    return false;
  }
};

export const detectWasmSimd128 = (): boolean => validateWasmProbe(SIMD128_PROBE);
export const detectWasmRelaxedSimd = (): boolean => validateWasmProbe(RELAXED_SIMD_PROBE);

function getBrowserStorage(): Storage | null {
  if (typeof (globalThis as { window?: unknown }).window === "undefined") return null;
  try {
    return (globalThis as unknown as { localStorage?: Storage }).localStorage ?? null;
  } catch {
    return null;
  }
}

function detectHostInfo() {
  const proc = (globalThis as unknown as { process?: { platform?: string; arch?: string } }).process;
  const nav = (globalThis as unknown as {
    navigator?: { hardwareConcurrency?: number; deviceMemory?: number; userAgent?: string; platform?: string; userAgentData?: { architecture?: string; platform?: string } };
  }).navigator;
  const platform = proc?.platform ?? nav?.userAgentData?.platform ?? nav?.platform ?? "browser";
  const ua = (nav?.userAgent ?? "").replace(/AppleWebKit\/[\d.]+/gi, "");
  const uaArch = nav?.userAgentData?.architecture ?? "";
  const arch =
    proc?.arch ??
    (/arm64|aarch64/i.test(uaArch) || /arm64|aarch64|iphone|ipad|ipod/i.test(ua)
      ? "arm64"
      : /x86|x64/i.test(uaArch) || /x86_64|win64|x64|amd64|wow64/i.test(ua)
        ? "x64"
        : "unknown");
  const isApple = platform === "darwin" || /mac|iphone|ipad/i.test(platform);
  return { platform, arch, isApple, logicalCores: Math.max(1, nav?.hardwareConcurrency ?? 4), deviceMemoryGB: nav?.deviceMemory ?? (isApple ? 16 : 8) };
}

function isValidDeviceProfile(v: unknown, expectedFingerprint: string): v is DeviceProfile {
  if (!v || typeof v !== "object") return false;
  const p = v as Record<string, unknown>;
  const m = p.measuredUnrollMs as Record<string, unknown> | undefined;
  const posInt = (x: unknown): x is number => typeof x === "number" && Number.isInteger(x) && x >= 1;
  const posFin = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x) && x > 0;
  return (
    p.fingerprint === expectedFingerprint &&
    typeof p.platform === "string" &&
    typeof p.arch === "string" &&
    posInt(p.logicalCores) &&
    typeof p.wasmSimd128 === "boolean" &&
    typeof p.wasmRelaxedSimd === "boolean" &&
    [1, 2, 4].includes(p.recommendedUnroll as number) &&
    posInt(p.recommendedThreads) &&
    posInt(p.recommendedArenaPages) &&
    [32, 64, 128, 256].includes(p.recommendedWgslWorkgroupSize as number) &&
    posFin(p.calibratedGpuMinRows) &&
    Boolean(m && typeof m === "object" && posFin(m.u1) && posFin(m.u2) && posFin(m.u4)) &&
    posFin(p.measuredRelaxedGain) &&
    typeof p.probeDurationMs === "number" && Number.isFinite(p.probeDurationMs) && p.probeDurationMs >= 0
  );
}

let cachedProfile: DeviceProfile | null = null;
const STORAGE_KEY = "next-use-gpu:device-profile:v2";

/**
 * Probes the active CPU/runtime (~10-20ms) and caches a DeviceProfile.
 * Benchmarks 1x/2x/4x SIMD unrolling and Relaxed SIMD FMA, or falls back to scalar Wasm when SIMD128 is unavailable.
 */
export function probeDevice(opts: { force?: boolean; probeRows?: number; probeIters?: number } = {}): DeviceProfile {
  if (!opts.force && cachedProfile) return cachedProfile;
  const tStart = performance.now();
  const host = detectHostInfo();
  const wasmSimd128 = detectWasmSimd128();
  const wasmRelaxedSimd = wasmSimd128 && detectWasmRelaxedSimd();
  const fingerprint = `${host.platform}:${host.arch}:c${host.logicalCores}:s${wasmSimd128 ? 1 : 0}:r${wasmRelaxedSimd ? 1 : 0}`;
  const storage = getBrowserStorage();

  if (!opts.force && storage) {
    try {
      const raw = storage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed: unknown = JSON.parse(raw);
        if (isValidDeviceProfile(parsed, fingerprint)) return (cachedProfile = parsed);
      }
    } catch { /* ignore storage errors */ }
  }

  const rows = Number.isInteger(opts.probeRows) && opts.probeRows! >= 1 ? Math.min(opts.probeRows!, 262_144) : 32_768;
  const iters = Number.isInteger(opts.probeIters) && opts.probeIters! >= 1 ? Math.min(opts.probeIters!, 64) : 8;
  const rt = new WasmKernelRuntime(0, Math.max(64, Math.ceil((rows * 32) / 65536) + 16));
  const pBuf = rt.allocResident(Float32Array, rows), dBuf = rt.allocResident(Float32Array, rows);
  const bBuf = rt.allocResident(Float32Array, rows), qBuf = rt.allocResident(Float32Array, rows);

  const resetInputs = (): void => {
    for (let i = 0; i < rows; i++) {
      pBuf.view[i] = 50 + (i % 450);
      dBuf.view[i] = 0;
      bBuf.view[i] = 0.5 + (i % 10) * 0.1;
      qBuf.view[i] = 10 + (i % 90);
    }
  };

  let baseU1NoFma = 1, u1 = 1, u2 = 1, u4 = 1;
  try {
    const timeConfig = (simd: boolean, unrollFactor: 1 | 2 | 4, relaxedSimd: boolean): number => {
      resetInputs();
      const [shock, vwap] = compileKernelBundle(PROBE_KERNEL_SRC, "probe.gpu.ts", { auto: false, simd, unrollFactor, relaxedSimd }).kernels;
      const shockArgs = [pBuf, dBuf, bBuf, rows, 0.25];
      const vwapArgs = [pBuf, qBuf, rows];
      for (let w = 0; w < 2; w++) { rt.runValue(shock!, shockArgs); rt.runValue(vwap!, vwapArgs); }
      resetInputs();
      const t0 = performance.now();
      for (let it = 0; it < iters; it++) {
        shockArgs[4] = it * 0.25;
        rt.runValue(shock!, shockArgs);
        rt.runValue(vwap!, vwapArgs);
      }
      return Math.max(0.001, (performance.now() - t0) / iters);
    };

    if (!wasmSimd128) {
      baseU1NoFma = u1 = u2 = u4 = timeConfig(false, 1, false);
    } else {
      baseU1NoFma = timeConfig(true, 1, false);
      u1 = wasmRelaxedSimd ? timeConfig(true, 1, true) : baseU1NoFma;
      u2 = timeConfig(true, 2, wasmRelaxedSimd);
      u4 = timeConfig(true, 4, wasmRelaxedSimd);
    }
  } finally {
    for (const b of [pBuf, dBuf, bBuf, qBuf]) b.free();
  }

  let recommendedUnroll: 1 | 2 | 4 = 1;
  let bestMs = u1;
  if (wasmSimd128) {
    if (u2 < bestMs) { recommendedUnroll = 2; bestMs = u2; }
    if (u4 < bestMs) { recommendedUnroll = 4; bestMs = u4; }
  }

  const est1MWasmMs = bestMs * (1_000_000 / rows);
  const profile: DeviceProfile = {
    fingerprint,
    platform: host.platform,
    arch: host.arch,
    logicalCores: host.logicalCores,
    wasmSimd128,
    wasmRelaxedSimd,
    recommendedUnroll,
    recommendedThreads: Math.min(8, Math.max(1, Math.floor(host.logicalCores / 2))),
    recommendedArenaPages: host.deviceMemoryGB <= 4 ? 256 : 512,
    recommendedWgslWorkgroupSize: host.isApple && host.arch === "arm64" ? 128 : 256,
    calibratedGpuMinRows: est1MWasmMs < 4.0 ? 2_000_000 : est1MWasmMs < 12.0 ? 500_000 : 100_000,
    measuredUnrollMs: { u1: +u1.toFixed(4), u2: +u2.toFixed(4), u4: +u4.toFixed(4) },
    measuredRelaxedGain: +(baseU1NoFma / u1).toFixed(2),
    probeDurationMs: +(performance.now() - tStart).toFixed(2),
  };

  cachedProfile = profile;
  try { storage?.setItem(STORAGE_KEY, JSON.stringify(profile)); } catch { /* ignore quota errors */ }
  return profile;
}

export type WasmTargetId = "scalar" | "simd128-u1" | "simd128-u2" | "simd128-u4" | "relaxed-fma-u1" | "relaxed-fma-u2" | "relaxed-fma-u4";
export interface SelectedTargetBinary { targetId: WasmTargetId; fileName: string; vectorWidth: number; label: string; }

/** Maps a DeviceProfile to the compatible Wasm binary target for that device. */
export function selectTargetBinary(profile: DeviceProfile): SelectedTargetBinary {
  if (!profile.wasmSimd128) return { targetId: "scalar", fileName: "scalar.wasm", vectorWidth: 1, label: "1-wide Scalar" };
  const u = profile.recommendedUnroll;
  const vectorWidth = u * 4;
  const targetId = `${profile.wasmRelaxedSimd ? "relaxed-fma" : "simd128"}-u${u}` as WasmTargetId;
  return { targetId, fileName: `${targetId}.wasm`, vectorWidth, label: `${vectorWidth}-wide ${profile.wasmRelaxedSimd ? "Relaxed FMA" : "SIMD128"}` };
}
