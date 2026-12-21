import { createRequire } from "module";
import fs from "fs";
import path from "path";
import ts from "typescript";
import { describe, expect, it } from "vitest";
import {
  AllocatorError,
  CompileError,
  FrameBumpArena,
  GpuRingAllocator,
  KERNEL_GRAMMAR_EBNF,
  KernelRuntimeError,
  ThreadSlabPool,
  WasmKernelRuntime,
  WasmResidentBuffer,
  WebGpuKernelRuntime,
  analyzeModuleAuto,
  compileKernelBundle,
  emitWasm,
  f32,
  gpu,
  i32,
  probeDevice,
  selectBestWasmArtifact,
  transformSource,
  u32,
  wasm,
  type CompileBundleOptions,
  type CompiledKernelArtifact,
} from "../src/index.js";
import { withUseGpu } from "../src/next.js";

const compileOne = (src: string, fileName = "test.ts", opts?: CompileBundleOptions): CompiledKernelArtifact =>
  compileKernelBundle(src, fileName, opts).kernels[0]!;

const compileMap = (src: string, fileName = "test.ts", opts?: CompileBundleOptions): Map<string, CompiledKernelArtifact> =>
  new Map(compileKernelBundle(src, fileName, opts).kernels.map((k) => [k.ir.name, k]));

function execTransformed(code: string): Record<string, unknown> {
  const js = ts.transpileModule(code, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } }).outputText;
  const modExports: Record<string, unknown> = {};
  new Function("exports", "require", js)(modExports, (spec: string) => {
    if (spec === "next-use-gpu/runtime") return { WasmKernelRuntime, selectBestWasmArtifact };
    throw new Error(`Unexpected require: ${spec}`);
  });
  return modExports;
}

function expectErrorCode<E extends Error & { code: string }>(
  fn: () => unknown,
  Ctor: new (...args: never[]) => E,
  code: string,
  prefix = false,
  context?: string
): void {
  let caught: unknown = null;
  try { fn(); } catch (e) { caught = e; }
  expect(caught, context).toBeInstanceOf(Ctor);
  const actual = (caught as E).code;
  if (prefix) expect(actual.startsWith(code), `Expected prefix ${code}, got ${actual}`).toBe(true);
  else expect(actual, context).toBe(code);
}

async function expectAsyncErrorCode<E extends Error & { code: string }>(
  fn: () => Promise<unknown>,
  Ctor: new (...args: never[]) => E,
  code: string
): Promise<void> {
  let caught: unknown = null;
  try { await fn(); } catch (e) { caught = e; }
  expect(caught).toBeInstanceOf(Ctor);
  expect((caught as E).code).toBe(code);
}

function makeShockVwapSrc(shockName: string, vwapName: string): string {
  return `
    export function ${shockName}(prices: Float32Array, deltas: Float32Array, beta: Float32Array, rows: i32, tick: f32): void {
      "use gpu";
      for (let i = 0; i < rows; i++) {
        const shock = Math.sin(f32(i) * 0.017 + tick) * 0.008 * beta[i];
        prices[i] = clamp(prices[i] * (1.0 + shock), 1.0, 2500.0);
        deltas[i] = shock * 100.0;
      }
    }
    export function ${vwapName}(prices: Float32Array, qty: Float32Array, rows: i32): f32 {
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
}

function allocShockBuffers(rt: WasmKernelRuntime, n: number) {
  const pBuf = rt.allocResident(Float32Array, n);
  const dBuf = rt.allocResident(Float32Array, n);
  const bBuf = rt.allocResident(Float32Array, n);
  const qBuf = rt.allocResident(Float32Array, n);
  const refPrices = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    pBuf.view[i] = refPrices[i] = 50 + (i % 400);
    bBuf.view[i] = 0.5 + (i % 10) * 0.1;
    qBuf.view[i] = 10 + (i % 90);
  }
  return { pBuf, dBuf, bBuf, qBuf, refPrices };
}

function assertShockVwapParity(gotPrices: Float32Array, refPrices: Float32Array, beta: Float32Array, qty: Float32Array, tick: number, gotVwap: number): void {
  let num = 0;
  let den = 0;
  for (let i = 0; i < refPrices.length; i++) {
    const p = Math.min(2500, Math.max(1, refPrices[i]! * (1 + Math.sin(i * 0.017 + tick) * 0.008 * beta[i]!)));
    expect(Math.abs(gotPrices[i]! - p)).toBeLessThan(1e-3);
    num += p * qty[i]!;
    den += qty[i]!;
  }
  expect(Math.abs(gotVwap - num / den)).toBeLessThan(1e-3);
}

function installMockWebGpu(opts: { readbackBufferSizeOverride?: number } = {}) {
  const prev = {
    navigator: Object.getOwnPropertyDescriptor(globalThis, "navigator"),
    GPUBufferUsage: Object.getOwnPropertyDescriptor(globalThis, "GPUBufferUsage"),
    GPUMapMode: Object.getOwnPropertyDescriptor(globalThis, "GPUMapMode"),
  };
  const g = globalThis as unknown as Record<string, unknown>;
  let requestDeviceCalls = 0, pipelineCreates = 0, bufferSeq = 0, activeSubmissions = 0, maxConcurrentSubmissions = 0;
  const createdDevices: Array<{ id: number; destroyed: boolean; pipelines: number }> = [];
  const bindGroupLogs: Array<Array<{ binding: number; bufferId: number; offset: number; size: number }>> = [];
  const copyLogs: Array<{ srcBufId: number; srcOff: number; dstBufId: number; dstOff: number; size: number }> = [];

  g.GPUBufferUsage = { MAP_READ: 0x0001, COPY_SRC: 0x0004, COPY_DST: 0x0008, UNIFORM: 0x0040, STORAGE: 0x0080, QUERY_RESOLVE: 0x0200 };
  g.GPUMapMode = { READ: 0x0001 };

  const makeDevice = (deviceId: number) => {
    const devRecord = { id: deviceId, destroyed: false, pipelines: 0 };
    createdDevices.push(devRecord);
    return {
      queue: {
        writeBuffer(buf: { data: Uint8Array }, offset: number, data: ArrayBufferLike | ArrayBufferView, dataOff = 0, size?: number) {
          const src = ArrayBuffer.isView(data)
            ? new Uint8Array(data.buffer, data.byteOffset + dataOff, size ?? data.byteLength - dataOff)
            : new Uint8Array(data, dataOff, size ?? data.byteLength - dataOff);
          buf.data.set(src, offset);
        },
        submit() {
          activeSubmissions += 1;
          if (activeSubmissions > maxConcurrentSubmissions) maxConcurrentSubmissions = activeSubmissions;
        },
        async onSubmittedWorkDone() {
          await new Promise((r) => setTimeout(r, 5));
          activeSubmissions -= 1;
        },
      },
      createShaderModule: (desc: { code: string }) => ({ code: desc.code, deviceId }),
      createComputePipeline() {
        const pid = ++pipelineCreates;
        devRecord.pipelines += 1;
        return { deviceId, pipelineId: pid, getBindGroupLayout: () => ({ deviceId, pipelineId: pid }) };
      },
      createBuffer(desc: { size: number; usage: number }) {
        const id = ++bufferSeq;
        const size = (desc.usage & 0x0001) !== 0 && opts.readbackBufferSizeOverride !== undefined ? opts.readbackBufferSizeOverride : desc.size;
        const backing = new Uint8Array(size);
        let mapped = false;
        return {
          id, size, usage: desc.usage, data: backing, destroy() {},
          async mapAsync() { if (mapped) throw new Error("Buffer already mapped!"); mapped = true; },
          getMappedRange: () => backing.buffer,
          unmap() { mapped = false; },
        };
      },
      createBindGroup(desc: { layout: { deviceId: number }; entries: Array<{ binding: number; resource: { buffer: { id: number }; offset: number; size: number } }> }) {
        if (desc.layout.deviceId !== deviceId) throw new Error(`Stale pipeline from device ${desc.layout.deviceId} used on device ${deviceId}`);
        bindGroupLogs.push(desc.entries.map((e) => ({ binding: e.binding, bufferId: e.resource.buffer.id, offset: e.resource.offset, size: e.resource.size })));
        return { entries: desc.entries };
      },
      createQuerySet: () => ({ destroy() {} }),
      createCommandEncoder: () => ({
        beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
        resolveQuerySet() {},
        copyBufferToBuffer(src: { id: number; data: Uint8Array }, so: number, dst: { id: number; data: Uint8Array }, doff: number, size: number) {
          copyLogs.push({ srcBufId: src.id, srcOff: so, dstBufId: dst.id, dstOff: doff, size });
          dst.data.set(src.data.subarray(so, so + size), doff);
        },
        finish: () => ({}),
      }),
      destroy() { devRecord.destroyed = true; },
    };
  };

  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      gpu: {
        async requestAdapter() {
          return {
            features: { has: () => false },
            async requestDevice() {
              requestDeviceCalls += 1;
              await new Promise((r) => setTimeout(r, 5));
              return makeDevice(requestDeviceCalls);
            },
          };
        },
      },
    },
  });

  return {
    get requestDeviceCalls() { return requestDeviceCalls; },
    get pipelineCreates() { return pipelineCreates; },
    get maxConcurrentSubmissions() { return maxConcurrentSubmissions; },
    createdDevices, bindGroupLogs, copyLogs,
    restore() {
      for (const [k, d] of Object.entries(prev)) {
        if (d) Object.defineProperty(globalThis, k, d);
        else delete g[k];
      }
    },
  };
}

describe("next-use-gpu compiler core", () => {
  it("exports the kernel syntax grammar", () => {
    expect(KERNEL_GRAMMAR_EBNF).toContain('"use gpu"');
    expect(KERNEL_GRAMMAR_EBNF).toContain('"use wasm"');
    expect(KERNEL_GRAMMAR_EBNF).toContain("ScratchAlloc");
  });

  it("compiles a 1D 'use gpu' kernel to WGSL and Wasm, omits unused bindings, and matches JS", () => {
    const bundle = compileKernelBundle(
      `export function stepPrices(prices: Float32Array, deltas: Float32Array, beta: Float32Array, unusedQty: Float32Array, n: i32, tick: f32, unusedScalar: f32): void {
        "use gpu";
        for (let i = 0; i < n; i++) {
          const wave = Math.sin(f32(i) * 0.01 + tick) * 0.005 * beta[i];
          prices[i] = clamp(prices[i] * (1.0 + wave), 5.0, 995.0);
          deltas[i] = wave * 100.0;
        }
      }`,
      "market.gpu.ts"
    );
    expect(bundle.kernels).toHaveLength(1);
    const k = bundle.kernels[0]!;
    expect(k.ir.mode).toBe("gpu");
    expect(k.ir.dispatch.kind).toBe("1d");
    expect(k.wgsl).not.toBeNull();
    expect(k.wgsl!.wgsl).toContain("@compute @workgroup_size(256, 1, 1)");
    expect(k.wgsl!.wgsl).toContain("var<storage, read_write> buf_prices");
    expect(k.wgsl!.wgsl).toContain("var<storage, read_write> buf_deltas");
    expect(k.wgsl!.wgsl).toContain("var<storage, read> buf_beta");
    expect(k.wgsl!.wgsl).not.toContain("buf_unusedQty");
    expect(k.wgsl!.wgsl).not.toContain("unusedScalar");
    expect(k.wgsl!.referencedBuffers).toEqual(["prices", "deltas", "beta"]);
    expect(k.wgsl!.referencedScalars).toEqual(["n", "tick"]);
    expect(WebAssembly.validate(k.wasm.bytes)).toBe(true);
    expect(k.wasm.wat).toContain("call $sin");
    expect(k.wasm.wat).toContain("f32.store");

    const n = 4096;
    const pWasm = new Float32Array(n), dWasm = new Float32Array(n), beta = new Float32Array(n);
    const q = new Float32Array(n), pJs = new Float32Array(n), dJs = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      pWasm[i] = pJs[i] = 50 + (i % 400);
      beta[i] = 1.0 + (i % 5) * 0.1;
      q[i] = 10 + (i % 90);
    }

    const res = new WasmKernelRuntime(0, 64).run(k, [pWasm, dWasm, beta, q, n, 1.5, 99.0]);
    expect(res.arenaStats.lockAcquisitions).toBe(0);
    expect(res.slabStats.lockAcquisitions).toBe(0);
    for (let i = 0; i < n; i++) {
      const wave = Math.fround(Math.fround(Math.fround(Math.sin(Math.fround(Math.fround(i) * 0.01 + 1.5))) * 0.005) * beta[i]!);
      pJs[i] = Math.min(995.0, Math.max(5.0, Math.fround(pJs[i]! * Math.fround(1.0 + wave))));
      dJs[i] = Math.fround(wave * 100.0);
      expect(Math.abs(pWasm[i]! - pJs[i]!)).toBeLessThan(1e-3);
      expect(Math.abs(dWasm[i]! - dJs[i]!)).toBeLessThan(1e-3);
    }
  });

  it("auto-vectorizes flat f32 elementwise loops with real Wasm SIMD128 (0xFD) opcodes and real WAT", () => {
    const k = compileOne(
      `export function saxpy(out: Float32Array, a: Float32Array, b: Float32Array, alpha: f32, n: i32): void {
        "use wasm";
        for (let i = 0; i < n; i++) { out[i] = a[i] * alpha + b[i]; }
      }`,
      "saxpy.wasm.ts"
    );
    expect(k.wasm.simdVectorized).toBe(true);
    expect(WebAssembly.validate(k.wasm.bytes)).toBe(true);
    expect(k.wasm.bytes.includes(0xfd)).toBe(true);
    expect(k.wasm.wat).toContain("v128.load");
    expect(k.wasm.wat).toContain("f32x4.mul");
    expect(k.wasm.wat).toContain("v128.store");

    const n = 103, out = new Float32Array(n), a = new Float32Array(n), b = new Float32Array(n);
    for (let i = 0; i < n; i++) { a[i] = i * 1.5; b[i] = i * 0.25 + 3.0; }
    new WasmKernelRuntime(0, 32).run(k, [out, a, b, 2.5, n]);
    for (let i = 0; i < n; i++) expect(out[i]).toBeCloseTo(a[i]! * 2.5 + b[i]!, 4);
  });

  it("zero-initializes FrameBumpArena scratch across successive runs and inside loops (no stale data leak)", () => {
    const byName = compileMap(
      `export function dirtyScratch(val: f32): f32 { "use wasm"; const s = new Float32Array(16); s[0] = val; return s[0]; }
       export function readFreshScratch(val: f32): f32 {
         "use wasm"; const s = new Float32Array(16); s[1] = val; let total: f32 = 0.0;
         for (let i = 0; i < 16; i++) { total += s[i]; } return total;
       }
       export function loopScratch(n: i32): f32 {
         "use wasm"; let sum: f32 = 0.0;
         for (let iter = 0; iter < n; iter++) { const tmp = new Float32Array(4); tmp[0] = tmp[0] + 2.0; sum += tmp[0]; }
         return sum;
       }`,
      "scratch.wasm.ts"
    );
    const rt = new WasmKernelRuntime(0, 32);
    expect(rt.run(byName.get("dirtyScratch")!, [1.5]).returnValue).toBeCloseTo(1.5, 4);
    expect(rt.run(byName.get("readFreshScratch")!, [10.0]).returnValue).toBeCloseTo(10.0, 4);
    expect(rt.run(byName.get("loopScratch")!, [5]).returnValue).toBeCloseTo(10.0, 4);
  });

  it("compiles 2D nested loops to @workgroup_size(16, 16, 1) WGSL shaders and emits prefixStmts before bounds guard", () => {
    const k = compileOne(
      `export function sobelFilter(src: Uint32Array, dst: Uint32Array, width: i32, height: i32): void {
        "use gpu";
        const limitW = width; const limitH = height;
        for (let y = 0; y < limitH; y++) { for (let x = 0; x < limitW; x++) { const idx = y * limitW + x; dst[idx] = src[idx]; } }
      }`,
      "sobel.gpu.ts"
    );
    expect(k.ir.dispatch.kind).toBe("2d");
    const wgsl = k.wgsl!.wgsl;
    expect(wgsl).toContain("@compute @workgroup_size(16, 16, 1)");
    const declWIdx = wgsl.indexOf("let limitW: i32 = u.width;");
    const declHIdx = wgsl.indexOf("let limitH: i32 = u.height;");
    const guardIdx = wgsl.indexOf("if (x >= limitW || y >= limitH)");
    expect(declWIdx).toBeGreaterThan(-1);
    expect(declHIdx).toBeGreaterThan(-1);
    expect(guardIdx).toBeGreaterThan(declWIdx);
    expect(guardIdx).toBeGreaterThan(declHIdx);
  });

  it("emits prefixStmts before bounds guard for 1D GPU kernels as well", () => {
    const k = compileOne(
      `export function fillBounded(out: Float32Array, n: i32): void { "use gpu"; const limit = n; for (let i = 0; i < limit; i++) { out[i] = f32(i); } }`,
      "prefix1d.gpu.ts"
    );
    const wgsl = k.wgsl!.wgsl;
    const declIdx = wgsl.indexOf("let limit: i32 = u.n;");
    expect(declIdx).toBeGreaterThan(-1);
    expect(wgsl.indexOf("if (i >= limit)")).toBeGreaterThan(declIdx);
  });

  it("preserves deterministic number->f32, JS '/' float division, u32(-1)->4294967295u, WGSL shift masking, and numeric truthiness", () => {
    const k = compileOne(
      `export function semanticsCheck(out: Float32Array, uout: Uint32Array, x: number, n: i32): void {
        "use gpu";
        for (let i = 0; i < n; i++) {
          const half = i / 2; const flag = x ? 1.0 : 0.0; const negFlag = !x ? 10.0 : 0.0;
          out[i] = half + x + flag + negFlag;
          uout[i] = u32(-1) >> u32(1);
        }
      }`,
      "sem.gpu.ts"
    );
    const xParam = k.ir.params.find((p) => p.name === "x");
    expect(xParam?.kind === "scalar" && xParam.scalarType).toBe("f32");
    expect(k.wgsl!.wgsl).toContain("4294967295u");
    expect(k.wgsl!.wgsl).toContain("& 31u");
    expect(k.wgsl!.wgsl).toContain("!= 0.0f");

    const out = new Float32Array(4), uout = new Uint32Array(4);
    new WasmKernelRuntime(0, 16).run(k, [out, uout, 0.25, 4]);
    expect(out[0]).toBeCloseTo(1.25, 4);
    expect(out[1]).toBeCloseTo(1.75, 4);
    expect(out[3]).toBeCloseTo(2.75, 4);
    expect(uout[0]).toBe(0x7fffffff);
  });

  it("evaluates nested integer intrinsics and variadic min/max accurately without temp clobbering", () => {
    const byName = compileMap(
      `export function nestedMinMax(a: i32, b: i32, c: i32): i32 { "use wasm"; return Math.min(a, Math.max(b, c)); }
       export function variadicMin(a: i32, b: i32, c: i32): i32 { "use wasm"; return Math.min(a, b, c); }`,
      "minmax.wasm.ts"
    );
    const rt = new WasmKernelRuntime(0, 16);
    expect(rt.run(byName.get("nestedMinMax")!, [1, 3, 2]).returnValue).toBe(1);
    expect(rt.run(byName.get("nestedMinMax")!, [5, 3, 2]).returnValue).toBe(3);
    expect(rt.run(byName.get("variadicMin")!, [5, 4, 1]).returnValue).toBe(1);
  });

  it("short-circuits ternary, &&, and || in Wasm so guarded divide/modulo-by-zero never traps", () => {
    const byName = compileMap(
      `export function safeDivFloat(d: i32): f32 { "use wasm"; return d !== 0 ? 10 / d : 0.0; }
       export function safeDivInt(d: i32): i32 { "use wasm"; return d !== 0 ? i32(10 / d) : 0; }
       export function safeModAnd(d: i32): bool { "use wasm"; return d !== 0 && (10 % d) === 0; }
       export function safeModOr(d: i32): bool { "use wasm"; return d === 0 || (10 % d) === 0; }`,
      "shortcircuit.wasm.ts"
    );
    const rt = new WasmKernelRuntime(0, 16);
    expect(rt.run(byName.get("safeDivFloat")!, [0]).returnValue).toBe(0);
    expect(rt.run(byName.get("safeDivFloat")!, [4]).returnValue).toBeCloseTo(2.5, 4);
    expect(rt.run(byName.get("safeDivInt")!, [0]).returnValue).toBe(0);
    expect(rt.run(byName.get("safeDivInt")!, [2]).returnValue).toBe(5);
    expect(rt.run(byName.get("safeModAnd")!, [0]).returnValue).toBe(0);
    expect(rt.run(byName.get("safeModAnd")!, [5]).returnValue).toBe(1);
    expect(rt.run(byName.get("safeModOr")!, [0]).returnValue).toBe(1);
    expect(rt.run(byName.get("safeModOr")!, [3]).returnValue).toBe(0);
  });

  it("fails loudly on forbidden constructs, loop-step/iter bugs, data races, scoping/shadowing, return contracts, float-mod, and arity", () => {
    const badCases: Array<[string, string]> = [
      [`export function badDom(a: Float32Array, n: i32): void { "use gpu"; for (let i = 0; i < n; i++) { window.alert("x"); a[i] = 1.0; } }`, "E_FORBIDDEN"],
      [`export function badAny(a: any, n: i32): void { "use wasm"; for (let i = 0; i < n; i++) { a[i] = 1; } }`, "E_FORBIDDEN_ANY"],
      [`const secret = 42; export function badClosure(a: Float32Array, n: i32): void { "use wasm"; for (let i = 0; i < n; i++) { a[i] = secret; } }`, "E_UNDECLARED_OR_CLOSURE"],
      [`export function badRec(n: i32): i32 { "use wasm"; return badRec(n - 1); }`, "E_FORBIDDEN_RECURSION"],
      [`export function badGpuDep(a: Float32Array, n: i32): void { "use gpu"; let s: f32 = 0.0; for (let i = 0; i < n; i++) { s += a[i]; a[i] = s; } }`, "E_GPU_LOOP_CARRIED_DEP"],
      [`export function badRandom(a: Float32Array, n: i32): void { "use gpu"; for (let i = 0; i < n; i++) { a[i] = Math.random(); } }`, "E_FORBIDDEN_MATH"],
      [`export function badWhile(a: Float32Array, n: i32): void { "use wasm"; let i: i32 = 0; while (i < n) { a[i] = 1.0; } }`, "E_UNBOUNDED_LOOP"],
      [`export function badStepZero(a: Float32Array, n: i32): void { "use wasm"; for (let i = 0; i < n; i += 0) { a[i] = 1.0; } }`, "E_FOR_STEP"],
      [`export function badStepNeg(a: Float32Array, n: i32): void { "use wasm"; for (let i = 0; i < n; i += -1) { a[i] = 1.0; } }`, "E_FOR_STEP"],
      [`export function badStepOtherVar(a: Float32Array, n: i32): void { "use wasm"; let j: i32 = 0; for (let i = 0; i < n; j++) { a[i] = f32(j); } }`, "E_FOR_STEP"],
      [`export function badMutateIter(a: Float32Array, n: i32): void { "use wasm"; for (let i = 0; i < n; i++) { i = 5; a[i] = 1.0; } }`, "E_FOR_MUTATE_ITER"],
      [`export function badScatter(out: Float32Array, n: i32): void { "use gpu"; for (let i = 0; i < n; i++) { out[0] = f32(i); } }`, "E_GPU_DATA_RACE"],
      [`export function badRecurrence(out: Float32Array, n: i32): void { "use gpu"; for (let i = 0; i < n; i++) { out[i] = out[i - 1] + 1.0; } }`, "E_GPU_DATA_RACE"],
      [`export function bad2dScatter(dst: Uint32Array, w: i32, h: i32): void { "use gpu"; for (let y = 0; y < h; y++) { for (let x = 0; x < w; x++) { dst[y] = u32(x); } } }`, "E_GPU_DATA_RACE"],
      [`export function badScopeLeak(cond: bool): i32 { "use wasm"; if (cond) { const x: i32 = 5; } return x; }`, "E_UNDECLARED_OR_CLOSURE"],
      [`export function badShadowParam(prices: Float32Array, n: i32): void { "use wasm"; const prices: i32 = 5; for (let i = 0; i < n; i++) { prices = i; } }`, "E_SHADOW_FORBIDDEN"],
      [`export function badShadowOuter(cond: bool): i32 { "use wasm"; const x: i32 = 1; if (cond) { const x: i32 = 2; return x; } return x; }`, "E_SHADOW_FORBIDDEN"],
      [`export function badVoidReturn(x: i32): void { "use wasm"; return x; }`, "E_RETURN_TYPE_MISMATCH"],
      [`export function badGpuReturnType(a: Float32Array, n: i32): f32 { "use gpu"; for (let i = 0; i < n; i++) { a[i] = 1.0; } return 1.0; }`, "E_GPU_VOID_ONLY"],
      [`export function badGpuReturnInLoop(a: Float32Array, n: i32): void { "use gpu"; for (let i = 0; i < n; i++) { if (i == 5) { return; } a[i] = 1.0; } }`, "E_GPU_RETURN_FORBIDDEN"],
      [`export function badStepOverflow(a: Float32Array, n: i32): void { "use wasm"; for (let i = 0; i < n; i += 65536 * 65536) { a[i] = 1.0; } }`, "E_FOR_STEP"],
      [`export function badPrefixRace(out: Float32Array, n: i32): void { "use gpu"; const seed = out[0]; for (let i = 0; i < n; i++) { out[i] = seed; } }`, "E_GPU_DATA_RACE"],
      [`export function badBoundRace1d(out: Int32Array): void { "use gpu"; for (let i = 0; i < out[0]; i++) { out[i] = 1; } }`, "E_GPU_DATA_RACE"],
      [`export function badBoundRace2d(dst: Int32Array, h: i32): void { "use gpu"; for (let y = 0; y < h; y++) { for (let x = 0; x < dst[0]; x++) { dst[y * dst[0] + x] = 1; } } }`, "E_GPU_DATA_RACE"],
      [`export function badImplicitNarrowAssign(prices: Float32Array, n: i32): i32 { "use wasm"; let sum = 0; for (let i = 0; i < n; i++) { sum += prices[i]; } return sum; }`, "E_IMPLICIT_NARROWING"],
      [`export function badImplicitNarrowDiv(n: i32): i32 { "use wasm"; let x: i32 = n; x /= 2; return x; }`, "E_IMPLICIT_NARROWING"],
      [`export function badImplicitNarrowStore(src: Float32Array, dst: Int32Array, n: i32): void { "use wasm"; for (let i = 0; i < n; i++) { dst[i] = src[i]; } }`, "E_IMPLICIT_NARROWING"],
      [`export function badFloatMod(a: f32, b: f32): f32 { "use wasm"; return a % b; }`, "E_MOD_ON_FLOAT"],
      [`export function badMinArity(a: f32): f32 { "use wasm"; return Math.min(a); }`, "E_INTRINSIC_ARITY"],
      [`export function badClampArity(a: f32, b: f32): f32 { "use wasm"; return clamp(a, b); }`, "E_INTRINSIC_ARITY"],
    ];
    for (const [src, prefix] of badCases) {
      expectErrorCode(() => compileKernelBundle(src, "bad.ts"), CompileError, prefix, true, `Expected CompileError(${prefix}) for:\n${src}`);
    }
  });

  it("auto mode classifies GPU, Wasm, and JS targets and falls back safely on unsupported or racy loops", () => {
    const src = `
      export function formatButtonClick(label: string): string { return label.toUpperCase(); }
      export function tinyAdd(a: f32, b: f32): f32 { return a + b; }
      export function floatRemainderHelper(a: f32, b: f32): f32 { return a % b; }
      export function parallelMillionTicks(prices: Float32Array, rows: i32, tick: f32): void {
        for (let i = 0; i < rows; i++) { prices[i] = clamp(prices[i] * (1.0 + Math.sin(f32(i) * 0.01 + tick) * 0.005), 5.0, 995.0); }
      }
      export function sequentialSum(prices: Float32Array, rows: i32): f32 { let total: f32 = 0.0; for (let i = 0; i < rows; i++) { total += prices[i]; } return total; }
      export function racyScatter(out: Float32Array, rows: i32): void { for (let i = 0; i < rows; i++) { out[0] = f32(i); } }
      export function implicitNarrowAutoFallback(prices: Float32Array, rows: i32): i32 { let sum = 0; for (let i = 0; i < rows; i++) { sum += prices[i]; } return sum; }`;
    const byName = new Map(analyzeModuleAuto(src, "mixed.ts", true).decisions.map((d) => [d.functionName, d]));
    expect(byName.get("formatButtonClick")?.target).toBe("dom");
    expect(byName.get("tinyAdd")?.target).toBe("dom");
    expect(byName.get("floatRemainderHelper")?.target).toBe("dom");
    expect(byName.get("implicitNarrowAutoFallback")?.target).toBe("dom");
    expect(byName.get("parallelMillionTicks")?.target).toBe("gpu");
    expect(byName.get("sequentialSum")?.target).toBe("wasm");
    expect(byName.get("racyScatter")?.target).toBe("wasm");
  });

  it("enforces arena, slab pool, and GPU ring allocator invariants (full reclaim, disjoint read/write buffers, atomic reservations)", () => {
    const arena = new FrameBumpArena(0, 256);
    expect(arena.alloc(64).offset).toBe(0);
    expect(arena.alloc(128).offset).toBe(64);
    expect(() => arena.alloc(128)).toThrow(AllocatorError);
    arena.reset();
    expect(arena.usedBytes).toBe(0);
    expect(arena.stats().lockAcquisitions).toBe(0);

    const slab = new ThreadSlabPool(1, 0, 1024);
    const big = slab.alloc(900);
    slab.free(big.offset);
    expect(() => slab.free(big.offset)).toThrow(AllocatorError);
    const small1 = slab.alloc(200), small2 = slab.alloc(200);
    slab.free(small2.offset);
    const small3 = slab.alloc(200);
    expect(small3.offset).toBe(small2.offset);
    expect(slab.stats().reusedFromFreeList).toBe(1);
    expect(slab.stats().lockAcquisitions).toBe(0);
    slab.free(small1.offset);
    slab.free(small3.offset);
    expect(slab.stats().activeBlocks).toBe(0);

    let driverCreates = 0;
    const ring = new GpuRingAllocator({ createBuffer: (d) => ({ id: ++driverCreates, size: d.size, destroy() {} }) }, { storageUsage: 1, uniformUsage: 2 }, 1024, 512);
    expect(driverCreates).toBe(3);
    expect(ring.stats().totalDriverCreates).toBe(3);

    const d0 = ring.beginDispatch({ readBytes: [256], writeBytes: [768], uniformBytes: 64 });
    expect(d0.readSlices[0]!.buffer).not.toBe(d0.writeSlices[0]!.buffer);
    expect(d0.writeSlices[0]!.offset).toBe(0);
    expect(() => ring.acquireWriteStorage(512)).toThrow(AllocatorError);
    ring.endFrame();
    expect(() => ring.beginDispatch({ readBytes: [], writeBytes: [768, 512], uniformBytes: 0 })).toThrow(AllocatorError);

    for (let f = 0; f < 50; f++) {
      ring.beginDispatch({ readBytes: [256], writeBytes: [512], uniformBytes: 64 });
      ring.endFrame();
    }
    expect(driverCreates).toBe(3);
    expect(ring.stats().perFrameDriverCreates).toBe(0);
    expect(ring.stats().ringWraps).toBeGreaterThan(0);
    ring.destroy();
    expect(() => ring.acquireWriteStorage(256)).toThrow(AllocatorError);
  });

  it("WebGpuKernelRuntime uses disjoint read/rw buffers, enforces E_READBACK_OOM, deduplicates init(), serializes run(), and clears pipelines on destroy()", async () => {
    const mock = installMockWebGpu();
    try {
      const artifact = compileOne(
        `export function mixedRw(src: Float32Array, dst: Float32Array, unusedBuf: Float32Array, n: i32, scale: f32): void {
          "use gpu"; for (let i = 0; i < n; i++) { dst[i] = src[i] * scale; }
        }`,
        "mixed.gpu.ts"
      );
      const rt = new WebGpuKernelRuntime();
      await Promise.all([rt.init(4096), rt.init(4096), rt.init(4096)]);
      expect(mock.requestDeviceCalls).toBe(1);

      const a = new Float32Array(16).fill(2.0), b = new Float32Array(16), unused = new Float32Array(16);
      await rt.run(artifact, [a, b, unused, 16, 3.0], { x: 16 });
      const bgEntries = mock.bindGroupLogs[0]!;
      expect(bgEntries).toHaveLength(3);
      expect(bgEntries[0]!.bufferId).not.toBe(bgEntries[1]!.bufferId);

      await expect(rt.run(artifact, [a, b], { x: 16 })).rejects.toThrow(KernelRuntimeError);
      await expect(rt.run(artifact, [a, b, unused, 16, Number.NaN], { x: 16 })).rejects.toThrow(KernelRuntimeError);

      await Promise.all([rt.run(artifact, [a, b, unused, 16, 1.0], { x: 16 }), rt.run(artifact, [a, b, unused, 16, 2.0], { x: 16 })]);
      expect(mock.maxConcurrentSubmissions).toBe(1);

      const pipelinesBefore = mock.pipelineCreates;
      rt.destroy();
      await rt.init(4096);
      expect(mock.requestDeviceCalls).toBe(2);
      await rt.run(artifact, [a, b, unused, 16, 4.0], { x: 16 });
      expect(mock.pipelineCreates).toBe(pipelinesBefore + 1);
      rt.destroy();
    } finally {
      mock.restore();
    }

    const smallRbMock = installMockWebGpu({ readbackBufferSizeOverride: 32 });
    try {
      const artifact = compileOne(`export function writeOut(dst: Float32Array, n: i32): void { "use gpu"; for (let i = 0; i < n; i++) { dst[i] = f32(i); } }`, "rb.gpu.ts");
      const rt = new WebGpuKernelRuntime();
      await rt.init(4096);
      await expectAsyncErrorCode(() => rt.run(artifact, [new Float32Array(32), 32], { x: 32 }), KernelRuntimeError, "E_READBACK_OOM");
      rt.destroy();
    } finally {
      smallRbMock.restore();
    }
  });

  it("transforms source into an executable compiled Wasm wrapper and wires Next.js withUseGpu cleanly", async () => {
    const out = transformSource(
      `export function scaleAndSum(a: Float32Array, n: i32, k: f32): f32 {
        "use wasm"; let sum: f32 = 0.0;
        for (let i = 0; i < n; i++) { const v = a[i] * k; a[i] = v; sum += v; }
        return sum;
      }`,
      "scale.wasm.ts",
      { auto: false }
    );
    expect(out.transformed).toBe(true);
    expect(out.code).toContain("__NEXT_USE_GPU_ARTIFACTS__");
    expect(out.code).toContain("__getNextUseGpuWasmRuntime__");

    const modExports = execTransformed(out.code);
    const scaleAndSum = modExports.scaleAndSum as (a: Float32Array, n: number, k: number) => number;
    const artifacts = modExports.__NEXT_USE_GPU_ARTIFACTS__ as Record<string, CompiledKernelArtifact>;
    expect(artifacts.scaleAndSum?.wasm.bytes).toBeInstanceOf(Uint8Array);
    expect(WebAssembly.validate(artifacts.scaleAndSum!.wasm.bytes as unknown as BufferSource)).toBe(true);

    const arr = new Float32Array([1, 2, 3, 4]);
    expect(scaleAndSum(arr, 4, 2.5)).toBeCloseTo(25.0, 4);
    expect([...arr]).toEqual([2.5, 5, 7.5, 10]);

    const defaultCfg = withUseGpu({ reactStrictMode: true }, { auto: true });
    expect(await defaultCfg.headers!()).toEqual([]);
    expect(Object.keys(defaultCfg.turbopack?.rules ?? {})).toEqual(expect.arrayContaining(["*.gpu.ts", "*.gpu.tsx", "*.wasm.ts", "*.wasm.tsx"]));

    const optInCfg = withUseGpu({ reactStrictMode: true }, { auto: true, enableSharedArrayBufferHeaders: true });
    const hdrs = await optInCfg.headers!();
    expect(hdrs[0]?.headers.some((h) => h.key === "Cross-Origin-Opener-Policy")).toBe(true);
    expect(hdrs[0]?.headers.some((h) => h.key === "Cross-Origin-Embedder-Policy")).toBe(true);
  });

  it("loader.cjs rejects escaping manifestPath and replaces stale entries per file atomically", async () => {
    const loader = createRequire(import.meta.url)("../loader.cjs") as (this: Record<string, unknown>, src: string) => void;
    const runLoader = (source: string, resourcePath: string, manifestPath: string) =>
      new Promise<string>((resolve, reject) =>
        loader.call({ resourcePath, getOptions: () => ({ auto: false, manifestPath }), async: () => (err: Error | null, code?: string) => (err ? reject(err) : resolve(code ?? "")) }, source)
      );

    await expect(
      runLoader(`export function k(a: Float32Array, n: i32): void { "use wasm"; for (let i = 0; i < n; i++) { a[i] = 1.0; } }`, "escape.wasm.ts", "../../outside-manifest.json")
    ).rejects.toThrow(/outside project root/i);

    const relManifest = `.next-use-gpu-test-${process.pid}/manifest.json`;
    const absManifest = path.resolve(process.cwd(), relManifest);
    try {
      await runLoader(`export function fnA(a: Float32Array, n: i32): void { "use wasm"; for (let i = 0; i < n; i++) { a[i] = 1.0; } }`, "demo-file.wasm.ts", relManifest);
      let entries = JSON.parse(fs.readFileSync(absManifest, "utf8")) as Array<{ functionName: string }>;
      expect(entries.some((e) => e.functionName === "fnA")).toBe(true);

      await runLoader(`export function fnB(a: Float32Array, n: i32): void { "use wasm"; for (let i = 0; i < n; i++) { a[i] = 2.0; } }`, "demo-file.wasm.ts", relManifest);
      entries = JSON.parse(fs.readFileSync(absManifest, "utf8")) as Array<{ functionName: string }>;
      expect(entries.some((e) => e.functionName === "fnA")).toBe(false);
      expect(entries.some((e) => e.functionName === "fnB")).toBe(true);
    } finally {
      fs.rmSync(path.dirname(absManifest), { recursive: true, force: true });
    }
  });

  it("hoists transformed artifacts above top-level calls (zero TDZ), coerces u32 returns, and preserves Math.abs(u32)", () => {
    const out = transformSource(
      `import type { i32, u32 } from "next-use-gpu";
       export const topLevelSum = addTop(40, 2);
       export const topLevelMaxU32 = retMaxU32();
       export const topLevelAbsU32 = absU32NegOne();
       export const topLevelAbsU32Param = absU32Param(0xffffffff);
       export function addTop(a: i32, b: i32): i32 { "use wasm"; return a + b; }
       export function retMaxU32(): u32 { "use wasm"; return u32(0xffffffff); }
       export function absU32NegOne(): u32 { "use wasm"; return Math.abs(u32(-1)); }
       export function absU32Param(x: u32): u32 { "use wasm"; return Math.abs(x); }`,
      "toplevel.wasm.ts",
      { auto: false }
    );
    expect(out.transformed).toBe(true);
    expect(out.code.indexOf("__NEXT_USE_GPU_ARTIFACTS__")).toBeLessThan(out.code.indexOf("topLevelSum"));
    const modExports = execTransformed(out.code);
    expect(modExports.topLevelSum).toBe(42);
    expect(modExports.topLevelMaxU32).toBe(4294967295);
    expect(modExports.topLevelAbsU32).toBe(4294967295);
    expect(modExports.topLevelAbsU32Param).toBe(4294967295);
  });

  it("traps Wasm OOB reads/writes on scalar, SIMD128, and scratch buffers without corrupting adjacent buffers", () => {
    const byName = compileMap(
      `export function writeScalar(a: Float32Array, sentinel: Float32Array, n: i32): void {
         "use wasm"; for (let i = 0; i < n; i++) { if (i >= 0) { a[i] = 999.0; } } sentinel[0] = sentinel[0] + 1.0;
       }
       export function writeSimd(out: Float32Array, src: Float32Array, n: i32): void {
         "use wasm"; for (let i = 0; i < n; i++) { out[i] = src[i] * 2.0; }
       }
       export function badScratchOob(idx: i32): f32 { "use wasm"; const s = new Float32Array(4); s[idx] = 1.0; return s[0]; }`,
      "oob.wasm.ts"
    );
    const rt = new WasmKernelRuntime(0, 32);
    const sentinel = new Float32Array([42, 43, 44, 45]);
    expect(() => rt.run(byName.get("writeScalar")!, [new Float32Array([1, 2]), sentinel, 200])).toThrow(WebAssembly.RuntimeError);
    expect([...sentinel]).toEqual([42, 43, 44, 45]);
    expect(rt.stats().slab.activeBlocks).toBe(0);
    expect(rt.stats().arena.usedBytes).toBe(0);

    const simdArt = byName.get("writeSimd")!;
    expect(simdArt.wasm.simdVectorized).toBe(true);
    const out2 = new Float32Array(2), src2 = new Float32Array([3, 4]);
    expect(() => rt.run(simdArt, [out2, src2, 200])).toThrow(WebAssembly.RuntimeError);
    expect(() => rt.run(simdArt, [out2, src2, -4])).toThrow(WebAssembly.RuntimeError);
    rt.run(simdArt, [out2, src2, 2]);
    expect([...out2]).toEqual([6, 8]);

    expect(() => rt.run(byName.get("badScratchOob")!, [-1])).toThrow(WebAssembly.RuntimeError);
    expect(() => rt.run(byName.get("badScratchOob")!, [4])).toThrow(WebAssembly.RuntimeError);
    expect(rt.run(byName.get("badScratchOob")!, [0]).returnValue).toBeCloseTo(1.0, 4);
  });

  it("rejects aliased overlapping read_write buffer views (E_ALIASED_BUFFER) and mid-dispatch WebGPU destroy() (E_RUNTIME_DESTROYED)", async () => {
    const art = compileOne(`export function copyScaled(src: Float32Array, dst: Float32Array, n: i32, scale: f32): void { "use gpu"; for (let i = 0; i < n; i++) { dst[i] = src[i] * scale; } }`, "alias.gpu.ts");
    const backing = new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const viewA = backing.subarray(0, 6), viewOverlap = backing.subarray(2, 8), viewDisjoint = backing.subarray(6, 8);

    const wasmRt = new WasmKernelRuntime(0, 16);
    expectErrorCode(() => wasmRt.run(art, [viewA, viewOverlap, 4, 2.0]), KernelRuntimeError, "E_ALIASED_BUFFER");
    wasmRt.run(art, [backing.subarray(0, 2), viewDisjoint, 2, 3.0]);
    expect([...viewDisjoint]).toEqual([3, 6]);

    const mock = installMockWebGpu();
    try {
      const gpuRt = new WebGpuKernelRuntime();
      await gpuRt.init(4096);
      await expectAsyncErrorCode(() => gpuRt.run(art, [viewA, viewOverlap, 4, 2.0], { x: 4 }), KernelRuntimeError, "E_ALIASED_BUFFER");
      const runPromise = gpuRt.run(art, [new Float32Array(8).fill(2.0), new Float32Array(8), 8, 2.0], { x: 8 });
      setTimeout(() => gpuRt.destroy(), 1);
      await expectAsyncErrorCode(() => runPromise, KernelRuntimeError, "E_RUNTIME_DESTROYED");
    } finally {
      mock.restore();
    }
  });

  it("handles loop-counter overflow, non-literal steps, float narrowing, mutable SIMD bounds, queued GPU destroy, and shadowed Buffer globals", async () => {
    const wrt = new WasmKernelRuntime(0, 16);
    const wrapArt = compileOne(`export function wrapLoop(): i32 { "use wasm"; let hits: i32 = 0; for (let i = 0; i < 2147483647; i += 1073741824) { hits += 1; } return hits; }`, "wrap.wasm.ts");
    expect(wrt.run(wrapArt, []).returnValue).toBe(2);

    expect(() => compileKernelBundle(`export function badStepExpr(a: Float32Array, n: i32): void { "use wasm"; for (let i = 0; i < n; i += 4294967296 + 1) { a[i] = 1.0; } }`, "stepexpr.ts")).toThrow(/E_FOR_STEP/);
    expect(() => compileKernelBundle(`export function badForEnd(a: Float32Array, n: f32): void { "use wasm"; for (let i = 0; i < n; i++) { a[i] = 1.0; } }`, "forend.ts")).toThrow(/E_IMPLICIT_NARROWING/);
    expect(() => compileKernelBundle(`export function badRetNarrow(x: f32): i32 { "use wasm"; return x; }`, "retnarrow.ts")).toThrow(/E_IMPLICIT_NARROWING/);

    const mutArt = compileOne(`export function mutBound(a: Float32Array): void { "use wasm"; for (let i = 0; i < i32(a[0]); i++) { a[i] = 0.0; } }`, "mutbound.wasm.ts");
    expect(mutArt.wasm.simdVectorized).toBe(false);
    const mutArr = new Float32Array([4, 1, 2, 3, 9]);
    wrt.run(mutArt, [mutArr]);
    expect([...mutArr]).toEqual([0, 1, 2, 3, 9]);

    const tOut = transformSource(`export function tinyAdd(a: i32, b: i32): i32 { "use wasm"; return a + b; }\nexport const val = tinyAdd(7, 8);\nexport const Buffer = "shadowed";`, "shadow.wasm.ts", { auto: false });
    const tExp = execTransformed(tOut.code);
    expect(tExp.val).toBe(15);
    expect(tExp.Buffer).toBe("shadowed");

    const mock = installMockWebGpu();
    try {
      const gpuRt = new WebGpuKernelRuntime();
      await gpuRt.init(4096);
      const art = compileOne(`export function copy1(src: Float32Array, dst: Float32Array, n: i32): void { "use gpu"; for (let i = 0; i < n; i++) { dst[i] = src[i]; } }`, "q.gpu.ts");
      const s = new Float32Array(8).fill(1), d = new Float32Array(8);
      const runFirst = gpuRt.run(art, [s, d, 8], { x: 8 });
      const runSecond = gpuRt.run(art, [s, d, 8], { x: 8 });
      gpuRt.destroy();
      await expect(runFirst).rejects.toThrow(/E_RUNTIME_DESTROYED/);
      await expect(runSecond).rejects.toThrow(/E_RUNTIME_DESTROYED/);
      expect(mock.requestDeviceCalls).toBe(1);
    } finally {
      mock.restore();
    }
  });

  it("inlines Wasm trig without JS imports, vectorizes elementwise and reduction loops, and enforces WasmResidentBuffer guards", () => {
    const byName = compileMap(makeShockVwapSrc("simdShock", "simdVwap"), "simd-perf.gpu.ts");
    const shockArt = byName.get("simdShock")!, vwapArt = byName.get("simdVwap")!;
    expect(shockArt.wasm.simdVectorized).toBe(true);
    expect(shockArt.wasm.usesTrigImports).toBe(false);
    expect(vwapArt.wasm.simdVectorized).toBe(true);
    expect(WebAssembly.validate(shockArt.wasm.bytes as unknown as BufferSource)).toBe(true);
    expect(WebAssembly.validate(vwapArt.wasm.bytes as unknown as BufferSource)).toBe(true);

    const rt = new WasmKernelRuntime(0, 64), otherRt = new WasmKernelRuntime(1, 32), n = 2051;
    const { pBuf, dBuf, bBuf, qBuf, refPrices } = allocShockBuffers(rt, n);
    expect(pBuf).toBeInstanceOf(WasmResidentBuffer);

    const slabBefore = rt.stats().slab.allocCount;
    rt.runValue(shockArt, [pBuf, dBuf, bBuf, n, 1.25]);
    const gotVwap = rt.runValue(vwapArt, [pBuf, qBuf, n]);
    expect(rt.stats().slab.allocCount).toBe(slabBefore);
    expect(rt.stats().arena.usedBytes).toBe(0);
    assertShockVwapParity(pBuf.view, refPrices, bBuf.view, qBuf.view, 1.25, gotVwap);

    expect(() => rt.runValue(shockArt, [pBuf, dBuf, bBuf, n + 10, 1.0])).toThrow(WebAssembly.RuntimeError);
    expect(() => rt.runValue(shockArt, [pBuf, pBuf, bBuf, n, 1.0])).toThrow(/E_ALIASED_BUFFER/);
    const foreignBuf = otherRt.allocResident(Float32Array, n);
    expect(() => rt.runValue(shockArt, [foreignBuf, dBuf, bBuf, n, 1.0])).toThrow(/E_WRONG_RUNTIME/);
    foreignBuf.free();
    pBuf.free();
    expect(() => rt.runValue(shockArt, [pBuf, dBuf, bBuf, n, 1.0])).toThrow(/E_FREED_BUFFER/);
    dBuf.free(); bBuf.free(); qBuf.free();
    expect(rt.stats().slab.activeBlocks).toBe(0);
  });

  it("probes the device and compiles Relaxed SIMD FMA + 4x unrolled kernels with tail parity", () => {
    const profile = probeDevice({ force: true, probeRows: 4096, probeIters: 2 });
    expect(profile.wasmSimd128).toBe(true);
    expect([1, 2, 4]).toContain(profile.recommendedUnroll);
    expect(profile.probeDurationMs).toBeGreaterThan(0);

    const [shock, vwap] = compileKernelBundle(makeShockVwapSrc("tunedShock", "tunedVwap"), "tuned.gpu.ts", {
      deviceProfile: profile, unrollFactor: 4, relaxedSimd: profile.wasmRelaxedSimd,
    }).kernels;
    expect(shock!.wasm.unrollFactor).toBe(4);
    expect(vwap!.wasm.unrollFactor).toBe(4);
    if (profile.wasmRelaxedSimd) {
      expect(shock!.wasm.relaxedSimdUsed).toBe(true);
      expect(vwap!.wasm.relaxedSimdUsed).toBe(true);
      expect(shock!.wasm.wat).toContain("f32x4.relaxed_madd");
      expect(vwap!.wasm.wat).toContain("f32x4.relaxed_madd");
    }

    const n = 2055, rt = new WasmKernelRuntime(0, 64);
    const { pBuf, dBuf, bBuf, qBuf, refPrices } = allocShockBuffers(rt, n);
    rt.runValue(shock!, [pBuf, dBuf, bBuf, n, 2.25]);
    assertShockVwapParity(pBuf.view, refPrices, bBuf.view, qBuf.view, 2.25, rt.runValue(vwap!, [pBuf, qBuf, n]));
    pBuf.free(); dBuf.free(); bBuf.free(); qBuf.free();
  });

  it("pre-warms slab pool size classes and supports in-memory copyFromResident()", () => {
    const rt = new WasmKernelRuntime(7, 512);
    const bootStats = rt.stats().slab;
    expect(bootStats.prewarmedSlots).toBeGreaterThan(20);
    expect(bootStats.osMallocs).toBe(0);
    expect(bootStats.lockAcquisitions).toBe(0);

    const src = rt.allocResident(Float32Array, 1024), dst = rt.allocResident(Float32Array, 1024);
    for (let i = 0; i < 1024; i++) src.view[i] = i * 1.5;
    dst.copyFromResident(src);
    for (let i = 0; i < 1024; i++) expect(dst.view[i]).toBeCloseTo(i * 1.5, 4);

    const afterAlloc = rt.stats().slab;
    expect(afterAlloc.prewarmHits).toBeGreaterThanOrEqual(2);
    expect(afterAlloc.reusedFromFreeList).toBeGreaterThanOrEqual(2);
    expect(afterAlloc.lockAcquisitions).toBe(0);

    const freedOffset = dst.offset;
    dst.free();
    const reused = rt.allocResident(Float32Array, 1024);
    expect(reused.offset).toBe(freedOffset);

    const foreign = new WasmKernelRuntime(8, 64).allocResident(Float32Array, 1024);
    expect(() => reused.copyFromResident(foreign)).toThrow(/E_WRONG_RUNTIME/);
    foreign.free(); reused.free(); src.free();
  });

  it("preserves both halves of 8-lane SIMD reductions across 1x/2x/4x unrolling and rejects overlapping accumulators", () => {
    const src = `
      export function lane8Sum(input: Float32Array, outLanes: Float32Array, n: i32): void {
        "use wasm"; const acc = new Float32Array(8);
        for (let k = 0; k < 8; k++) { acc[k] = 0.0; }
        for (let i = 0; i < n; i++) { const lane = i & 7; acc[lane] = acc[lane] + input[i]; }
        for (let k = 0; k < 8; k++) { outLanes[k] = acc[k]; }
      }
      export function overlapReduction(input: Float32Array, outLanes: Float32Array, n: i32): void {
        "use wasm"; const acc = new Float32Array(12);
        for (let k = 0; k < 12; k++) { acc[k] = 0.0; }
        for (let i = 0; i < n; i++) { const lane = i & 7; const v = input[i]; acc[lane] = acc[lane] + v; acc[lane + 4] = acc[lane + 4] + v; }
        for (let k = 0; k < 12; k++) { outLanes[k] = acc[k]; }
      }`;
    const rt = new WasmKernelRuntime(0, 32);
    for (const unrollFactor of [1, 2, 4] as const) {
      const byName = compileMap(src, "lane8.wasm.ts", { unrollFactor });
      const lane8Art = byName.get("lane8Sum")!, overlapArt = byName.get("overlapReduction")!;
      expect(lane8Art.wasm.simdVectorized).toBe(true);
      expect(overlapArt.wasm.simdVectorized).toBe(false);

      for (const n of [8, 15, 16, 23, 27, 67]) {
        const input = new Float32Array(n), expected = new Float32Array(8), out = new Float32Array(8);
        for (let i = 0; i < n; i++) { input[i] = 1.0 + (i % 7) * 0.5; expected[i & 7] = (expected[i & 7] ?? 0) + input[i]!; }
        rt.run(lane8Art, [input, out, n]);
        for (let k = 0; k < 8; k++) expect(out[k], `unroll=${unrollFactor} n=${n} lane=${k}`).toBeCloseTo(expected[k]!, 4);
      }

      const ovOut = new Float32Array(12);
      rt.run(overlapArt, [new Float32Array(16).fill(1.0), ovOut, 16]);
      expect([...ovOut]).toEqual([2, 2, 2, 2, 4, 4, 4, 4, 2, 2, 2, 2]);
    }
  });

  it("keeps bounds checks on loop-local scratch buffers and conditional array accesses", () => {
    const byName = compileMap(
      `export function loopLocalScratchOob(n: i32): f32 {
         "use wasm"; let sum: f32 = 0.0;
         for (let i = 0; i < n; i++) { const tmp = new Float32Array(4); tmp[i] = 1.0; sum += tmp[0]; }
         return sum;
       }
       export function conditionalAccess(small: Float32Array, n: i32): f32 {
         "use wasm"; let sum: f32 = 0.0;
         for (let i = 0; i < n; i++) { if (i < 4) { small[i] = f32(i + 1); sum += small[i]; } }
         return sum;
       }`,
      "bounds-checks.wasm.ts"
    );
    const rt = new WasmKernelRuntime(0, 16);
    expect(() => rt.run(byName.get("loopLocalScratchOob")!, [8])).toThrow(WebAssembly.RuntimeError);
    expect(rt.run(byName.get("loopLocalScratchOob")!, [4]).returnValue).toBeCloseTo(1.0, 4);

    const small = new Float32Array(4);
    expect(rt.run(byName.get("conditionalAccess")!, [small, 16]).returnValue).toBeCloseTo(10.0, 4);
    expect([...small]).toEqual([1, 2, 3, 4]);
  });

  it("rejects invalid/sentinel slab frees, guards partition overflow and alignment, fits 3x 8 MiB in 28 MiB, and tracks prewarm hits", () => {
    const slab = new ThreadSlabPool(0, 0, 4096);
    slab.free(slab.alloc(64).offset);
    for (const badOffset of [-2, -1, 12, 4096]) expect(() => slab.free(badOffset)).toThrow(AllocatorError);
    expect(slab.stats().activeBlocks).toBe(0);

    expect(() => new FrameBumpArena(0, 0x80000000)).toThrow(AllocatorError);
    expect(() => new ThreadSlabPool(0, 0x7ffffff0, 64)).toThrow(AllocatorError);

    const unalignedArena = new FrameBumpArena(1, 64);
    expect(unalignedArena.baseOffset).toBe(16);
    expect(unalignedArena.endOffset).toBe(65);
    expect(() => unalignedArena.alloc(64)).toThrow(AllocatorError);
    expect(unalignedArena.alloc(48).offset).toBe(16);

    const unalignedSlab = new ThreadSlabPool(1, 1, 80);
    expect(unalignedSlab.baseOffset).toBe(16);
    expect(unalignedSlab.endOffset).toBe(81);
    const s64 = unalignedSlab.alloc(64);
    expect(s64.offset).toBe(16);
    expect(() => unalignedSlab.alloc(64)).toThrow(AllocatorError);
    unalignedSlab.free(s64.offset);

    const bigSlab = new ThreadSlabPool(2, 64, 28 * 1024 * 1024 - 64);
    const bigBlocks = [0, 1, 2].map(() => bigSlab.alloc(8 * 1024 * 1024));
    expect(bigSlab.stats().activeBlocks).toBe(3);
    for (const b of bigBlocks) bigSlab.free(b.offset);

    const pSlab = new ThreadSlabPool(3, 0, 4 * 1024 * 1024);
    pSlab.free(pSlab.alloc(64).offset);
    expect(pSlab.stats().freeCount).toBe(1);
    const second = pSlab.alloc(128);
    expect(pSlab.stats().prewarmHits).toBe(2);
    pSlab.free(second.offset);
  });

  it("validates TypedArray element types, binds logical GPU byte lengths, and skips stale async readbacks on recycled resident buffers", async () => {
    const art = compileOne(`export function doubleVals(src: Float32Array, dst: Float32Array, n: i32): void { "use gpu"; for (let i = 0; i < n; i++) { dst[i] = src[i] * 2.0; } }`, "types.gpu.ts");
    const wasmRt = new WasmKernelRuntime(0, 32), fArr = new Float32Array(4), iArr = new Int32Array(4);
    expectErrorCode(() => wasmRt.run(art, [iArr, fArr, 4]), KernelRuntimeError, "E_ARG_TYPE");

    const mock = installMockWebGpu();
    try {
      const gpuRt = new WebGpuKernelRuntime();
      await gpuRt.init(4096);
      await expectAsyncErrorCode(() => gpuRt.run(art, [iArr, fArr, 4], { x: 4 }), KernelRuntimeError, "E_ARG_TYPE");

      await gpuRt.run(art, [fArr, new Float32Array(4), 4], { x: 4 });
      const bg = mock.bindGroupLogs[mock.bindGroupLogs.length - 1]!;
      expect(bg[0]!.size).toBe(16);
      expect(bg[1]!.size).toBe(16);

      const rbSrc = wasmRt.allocResident(Float32Array, 8), rbDst1 = wasmRt.allocResident(Float32Array, 8);
      rbSrc.view.fill(5.0); rbDst1.view.fill(11.0);
      const origOffset = rbDst1.offset, origGen = rbDst1.generation;

      const pending = gpuRt.run(art, [rbSrc, rbDst1, 8], { x: 8 });
      await Promise.resolve();
      await Promise.resolve();
      rbDst1.free();
      expect(rbDst1.generation).not.toBe(origGen);
      const rbDst2 = wasmRt.allocResident(Float32Array, 8);
      expect(rbDst2.offset).toBe(origOffset);
      rbDst2.view.fill(777.0);

      await pending;
      expect([...rbDst2.view]).toEqual([777, 777, 777, 777, 777, 777, 777, 777]);
      rbSrc.free(); rbDst2.free(); gpuRt.destroy();
    } finally {
      mock.restore();
    }
  });

  it("supports scalar Wasm fallback, numeric cast helpers, 0.0 float inference, Math.imul folding, collision-free WGSL names, and Turbopack rule composition", () => {
    expect(f32(1.5)).toBe(Math.fround(1.5));
    expect(i32(-3.9)).toBe(-3);
    expect(u32(-1)).toBe(4294967295);

    const saxpySrc = `export function saxpyScalar(out: Float32Array, a: Float32Array, b: Float32Array, n: i32): void { "use wasm"; for (let i = 0; i < n; i++) { out[i] = a[i] * 2.0 + b[i]; } }`;
    const bundleSimd = compileKernelBundle(saxpySrc, "scalar-opt.wasm.ts");
    const scalarWasm = emitWasm(bundleSimd.kernels[0]!.ir, { simd: false });
    expect(scalarWasm.simdVectorized).toBe(false);
    expect(scalarWasm.relaxedSimdUsed).toBe(false);
    expect(scalarWasm.unrollFactor).toBe(1);
    expect(scalarWasm.bytes.includes(0xfd)).toBe(false);
    expect(WebAssembly.validate(scalarWasm.bytes as unknown as BufferSource)).toBe(true);

    const rt = new WasmKernelRuntime(0, 16), out = new Float32Array(10);
    rt.run({ ir: bundleSimd.kernels[0]!.ir, wasm: scalarWasm, wgsl: null }, [out, new Float32Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), new Float32Array([10, 9, 8, 7, 6, 5, 4, 3, 2, 1]), 10]);
    expect([...out]).toEqual([12, 13, 14, 15, 16, 17, 18, 19, 20, 21]);

    const fMap = compileMap(
      `export function floatZeroSum(arr: Float32Array, n: i32): f32 { "use wasm"; let sum = 0.0; for (let i = 0; i < n; i++) { sum += arr[i]; } return sum; }
       export function foldedImul(): i32 { "use wasm"; return 2147483647 * 2147483647; }`,
      "frontend-fix.wasm.ts"
    );
    expect(rt.run(fMap.get("floatZeroSum")!, [new Float32Array([0.5, 1.25, 2.5]), 3]).returnValue).toBeCloseTo(4.25, 4);
    expect(rt.run(fMap.get("foldedImul")!, []).returnValue).toBe(1);

    const wgslArt = compileOne(
      `export function collideIds(out: Float32Array, n: i32, u: f32, v_u: f32, _pad0: f32): void { "use gpu"; for (let i = 0; i < n; i++) { const u_loc = u + v_u + _pad0; out[i] = u_loc; } }`,
      "collide.gpu.ts"
    ).wgsl!;
    const structMatch = wgslArt.wgsl.match(/struct Uniforms \{([\s\S]*?)\};/);
    expect(structMatch).not.toBeNull();
    const fieldNames = [...structMatch![1]!.matchAll(/^\s+([a-zA-Z0-9_]+):/gm)].map((m) => m[1]!);
    expect(new Set(fieldNames).size).toBe(fieldNames.length);

    const tr = transformSource(saxpySrc, "meta.wasm.ts", { auto: false });
    expect(tr.code).toContain("relaxedSimdUsed");
    expect(tr.code).toContain("unrollFactor");

    const composed = withUseGpu({ turbopack: { rules: { "*.gpu.ts": { loaders: ["custom-prev-loader"], as: "*.js" } } } });
    const gpuRule = composed.turbopack!.rules!["*.gpu.ts"] as { loaders: unknown[]; as?: string };
    expect(gpuRule.as).toBe("*.js");
    expect(gpuRule.loaders).toHaveLength(2);
    expect(gpuRule.loaders[0]).toBe("custom-prev-loader");
  });

  it("compiles 100% standard TypeScript (`number` only, zero i32/f32) by inferring i32 for loop bounds & int counters", () => {
    const byName = compileMap(
      `export function scaleAndOffset(src: Float32Array, dst: Float32Array, count: number, gain: number, bias: number): void {
         "use gpu"; for (let i = 0; i < count; i++) { dst[i] = src[i] * gain + bias; }
       }
       export function compactPositive(margins: Float32Array, outIndices: Int32Array, count: number): number {
         "use wasm"; let outLen = 0;
         for (let i = 0; i < count; i++) { if (margins[i] >= 0.0) { outIndices[outLen] = i; outLen = outLen + 1; } }
         return outLen;
       }`,
      "pure-ts.gpu.ts",
      { auto: true, unrollFactor: 4, relaxedSimd: true }
    );
    const scaleK = byName.get("scaleAndOffset")!, compactK = byName.get("compactPositive")!;
    expect(scaleK.ir.params.find((p) => p.name === "count")).toMatchObject({ kind: "scalar", scalarType: "i32" });
    expect(scaleK.ir.params.find((p) => p.name === "gain")).toMatchObject({ kind: "scalar", scalarType: "f32" });
    expect(scaleK.wasm.simdVectorized).toBe(true);
    expect(compactK.ir.params.find((p) => p.name === "count")).toMatchObject({ kind: "scalar", scalarType: "i32" });
    expect(compactK.ir.returnType).toBe("i32");

    const rt = new WasmKernelRuntime(), src = new Float32Array(64), dst = new Float32Array(64), outIdx = new Int32Array(64);
    for (let i = 0; i < 64; i++) src[i] = i - 32;
    rt.run(scaleK, [src, dst, 64, 2.0, 1.0]);
    expect(dst[0]).toBeCloseTo(-63.0, 4);
    expect(dst[32]).toBeCloseTo(1.0, 4);
    expect(rt.runValue(compactK, [dst, outIdx, 64])).toBe(32);
    expect(outIdx[0]).toBe(32);
    expect(outIdx[31]).toBe(63);
  });

  it("zero-config gpu(fn) and wasm(fn) compile plain and untyped JS/TS functions on first call", () => {
    const shockPrices = gpu((prices: Float32Array, beta: Float32Array, rows: number, tick: number) => {
      for (let i = 0; i < rows; i++) {
        const s = Math.sin(i * 0.017 + tick) * 0.008 * beta[i]!;
        prices[i] = Math.min(Math.max(prices[i]! * (1.0 + s), 1.0), 2500.0);
      }
    });
    const sumSq = wasm((vals: Float32Array, n: number) => {
      let sum = 0.0;
      for (let i = 0; i < n; i++) sum += vals[i]! * vals[i]!;
      return sum;
    });

    const p = new Float32Array([100, 200, 300, 400]);
    const b = new Float32Array([1.0, 1.5, 0.5, 2.0]);
    shockPrices(p, b, 4, 0.5);
    expect(shockPrices.artifact?.wgsl?.wgsl).toContain("@compute");
    expect(shockPrices.artifact?.wasm.simdVectorized).toBe(true);
    expect(p[0]).toBeGreaterThan(100);

    // Zero-copy resident buffers via wrapper.runtime
    const rVals = sumSq.runtime.allocResident(Float32Array, 4);
    rVals.copyFrom([1, 2, 3, 4]);
    expect(sumSq(rVals as unknown as Float32Array, 4)).toBeCloseTo(30.0, 4);
    rVals.free();

    // Untyped minified JS function (as produced by bundlers stripping TS types)
    const untypedAdd = new Function("return (a,b,c)=>{for(let i=0;i<c;i++)a[i]=a[i]+b[i];}")() as (a: Float32Array, b: Float32Array, c: number) => void;
    const fastAdd = gpu(untypedAdd);
    const x = new Float32Array([1, 2, 3, 4]), y = new Float32Array([10, 20, 30, 40]);
    fastAdd(x, y, 4);
    expect([...x]).toEqual([11, 22, 33, 44]);

    // Optional JS fallback when a function uses non-kernel JS features
    const prefix = "ok:";
    const withClosure = wasm(((n: number) => `${prefix}${n}`) as unknown as (n: number) => number, { fallbackToJs: true });
    expect(withClosure(7)).toBe("ok:7");
  });
});
