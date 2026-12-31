import {
  FrameBumpArena,
  GpuRingAllocator,
  ThreadSlabPool,
  type ArenaStats,
  type GpuRingSlice,
  type GpuRingStats,
  type SlabStats,
} from "./allocator.js";
import type { CudaArtifact } from "./codegen-cuda.js";
import type { VulkanGlslArtifact } from "./codegen-vulkan.js";
import type { WasmArtifact } from "./codegen-wasm.js";
import type { WgslArtifact } from "./codegen-wgsl.js";
import type { BufferParamIR, BufferTypeName, KernelIR, ParamIR } from "./ir.js";

export { FrameBumpArena, GpuRingAllocator, ThreadSlabPool } from "./allocator.js";
export type { ArenaStats, GpuRingSlice, GpuRingStats, SlabStats } from "./allocator.js";
export {
  AutoSoATable,
  CACHE_LINE_BYTES,
  L1_TILE_ROWS,
  NATIVE_BACKENDS,
  PgoScratchSlab,
  SpeculativeLookAhead,
  USE_GPU_V2_WGSL,
  WebGpuRankEngine,
  packRowFlags,
  rankFilterSoA,
  scoreSoARow,
  type LookAheadStats,
  type NativeBackendDescriptor,
  type RankFilterOptions,
  type RankFilterResult,
  type ScratchSlabStats,
  type SoARowInput,
} from "./v2.js";

export {
  SAFETENSORS_SLAB_MAX_BYTES,
  createResidentGpuSlabs,
  parseSafetensorsHeader,
  planSafetensorsRanges,
  prepareSafetensors,
  safeOpen,
  type CoalescedByteRange,
  type GpuSlabRef,
  type ParsedSafetensorsHeader,
  type PreparedSafetensorsCheckpoint,
  type SafeOpenResult,
  type SafetensorsTensorMeta,
} from "./futuretensor.js";

// Optional numeric type aliases and runtime helpers compiled to WGSL and Wasm instructions.
export type f32 = number;
export type i32 = number;
export type u32 = number;
export const f32 = (x: number): number => Math.fround(x);
export const i32 = (x: number): number => x | 0;
export const u32 = (x: number): number => x >>> 0;
export const clamp = (x: number, lo: number, hi: number): number => (x < lo ? lo : x > hi ? hi : x);
export const select = (cond: boolean, a: number, b: number): number => (cond ? a : b);

/** Pick the fastest pre-compiled Wasm variant supported by this device via WebAssembly.validate(). */
export function selectBestWasmArtifact(variants: WasmArtifact[]): WasmArtifact {
  for (const v of variants) {
    try { if (WebAssembly.validate(v.bytes as unknown as BufferSource)) return v; } catch { /* next */ }
  }
  return variants[variants.length - 1]!;
}

export type TypedArray = Float32Array | Int32Array | Uint32Array;
export type TypedArrayConstructor<T extends TypedArray = TypedArray> = {
  new (buffer: ArrayBuffer, byteOffset: number, length: number): T;
  readonly BYTES_PER_ELEMENT: number;
};

const BUFFER_CTORS: Record<BufferTypeName, TypedArrayConstructor> = { Float32Array, Int32Array, Uint32Array };
let nextResidentGeneration = 1;

/**
 * Resident buffer stored directly inside a WasmKernelRuntime memory pool so repeated calls
 * skip JS-to-Wasm copies and per-call allocations. Calling free() invalidates the handle and
 * bumps generation so stale async GPU readbacks cannot overwrite recycled memory.
 */
export class WasmResidentBuffer<T extends TypedArray = TypedArray> {
  private _freed = false;
  private _generation = nextResidentGeneration++;

  constructor(
    readonly owner: WasmKernelRuntime,
    readonly view: T,
    readonly offset: number,
    readonly length: number,
    readonly byteLength: number,
    private readonly releaseFn: () => void
  ) {}

  get freed(): boolean { return this._freed; }
  get generation(): number { return this._generation; }

  private assertLive(op: string): void {
    if (this._freed) throw new KernelRuntimeError("E_FREED_BUFFER", `Cannot ${op} on a freed WasmResidentBuffer.`);
  }

  copyFrom(src: ArrayLike<number>): void {
    this.assertLive("copyFrom");
    this.view.set(src);
  }

  /** Copies bytes directly inside Wasm linear memory between two resident buffers on the same runtime. */
  copyFromResident(src: WasmResidentBuffer<T>): void {
    if (this._freed || src._freed) throw new KernelRuntimeError("E_FREED_BUFFER", "Cannot copyFromResident with a freed WasmResidentBuffer.");
    if (src.owner !== this.owner) throw new KernelRuntimeError("E_WRONG_RUNTIME", "copyFromResident requires buffers from the same WasmKernelRuntime.");
    if (src.byteLength !== this.byteLength) throw new KernelRuntimeError("E_BAD_LENGTH", `copyFromResident byteLength mismatch: dst=${this.byteLength}, src=${src.byteLength}.`);
    this.owner.copyWithinLinearMemory(this.offset, src.offset, this.byteLength);
  }

  copyTo(dst: TypedArray): void {
    this.assertLive("copyTo");
    dst.set(this.view);
  }

  free(): void {
    this.assertLive("free");
    this._freed = true;
    this._generation = nextResidentGeneration++;
    this.releaseFn();
  }
}

export type KernelArg = TypedArray | WasmResidentBuffer | number | boolean;

export class KernelRuntimeError extends Error {
  readonly code: string;
  constructor(code: string, message: string) {
    super(`[next-use-gpu:runtime:${code}] ${message}`);
    this.name = "KernelRuntimeError";
    this.code = code;
  }
}

export interface CompiledKernelArtifact {
  ir: KernelIR;
  wasm: WasmArtifact;
  wgsl: WgslArtifact | null;
  cuda?: CudaArtifact | null;
  vulkan?: VulkanGlslArtifact | null;
}

const asBytes = (v: TypedArray): Uint8Array => new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
const isTypedArrayArg = (a: unknown): a is TypedArray => a instanceof Float32Array || a instanceof Int32Array || a instanceof Uint32Array;
const isResidentBufferArg = (a: unknown): a is WasmResidentBuffer => a instanceof WasmResidentBuffer;

function validateScalarArg(p: Extract<ParamIR, { kind: "scalar" }>, a: unknown): number {
  if (p.scalarType === "bool") {
    if (typeof a === "boolean") return a ? 1 : 0;
    if (typeof a === "number" && !Number.isNaN(a)) return a !== 0 ? 1 : 0;
    throw new KernelRuntimeError("E_ARG_TYPE", `Param '${p.name}' expects boolean/number, got ${typeof a}.`);
  }
  if (typeof a !== "number" || Number.isNaN(a)) {
    throw new KernelRuntimeError("E_ARG_TYPE", `Param '${p.name}' expects a non-NaN number (${p.scalarType}), got ${String(a)}.`);
  }
  return a;
}

function assertNoAliasedBuffers(params: ParamIR[], args: KernelArg[], kernelName: string): void {
  const unwrap = (a: unknown): TypedArray | null => (isResidentBufferArg(a) ? a.view : isTypedArrayArg(a) ? a : null);
  for (let i = 0; i < params.length; i++) {
    const pi = params[i]!;
    if (pi.kind !== "buffer") continue;
    const vi = unwrap(args[i]);
    if (!vi) continue;
    const endI = vi.byteOffset + vi.byteLength;
    for (let j = i + 1; j < params.length; j++) {
      const pj = params[j]!;
      if (pj.kind !== "buffer" || (pi.access !== "read_write" && pj.access !== "read_write")) continue;
      const vj = unwrap(args[j]);
      if (vj && vi.buffer === vj.buffer && vi.byteOffset < vj.byteOffset + vj.byteLength && vj.byteOffset < endI) {
        throw new KernelRuntimeError(
          "E_ALIASED_BUFFER",
          `Kernel '${kernelName}' received overlapping buffer views for '${pi.name}' and '${pj.name}' (aliasing a read_write buffer is forbidden).`
        );
      }
    }
  }
}

/** Validates argument count, buffer element types, resident liveness/ownership, scalars, and aliasing. */
function validateKernelArgs(ir: KernelIR, args: KernelArg[], wasmOwner?: WasmKernelRuntime): boolean {
  const { params } = ir;
  if (args.length !== params.length) {
    throw new KernelRuntimeError("E_ARGC_MISMATCH", `Kernel '${ir.name}' expects ${params.length} args, got ${args.length}.`);
  }
  let allResident = true;
  for (let i = 0; i < params.length; i++) {
    const p = params[i]!;
    const a = args[i];
    if (p.kind !== "buffer") { validateScalarArg(p, a); continue; }
    const expectedCtor = BUFFER_CTORS[p.typeName];
    if (isResidentBufferArg(a)) {
      if (wasmOwner && a.owner !== wasmOwner) throw new KernelRuntimeError("E_WRONG_RUNTIME", `Param '${p.name}' belongs to a different WasmKernelRuntime instance.`);
      if (a.freed) throw new KernelRuntimeError("E_FREED_BUFFER", `Param '${p.name}' references a freed WasmResidentBuffer.`);
      if (!(a.view instanceof expectedCtor)) throw new KernelRuntimeError("E_ARG_TYPE", `Param '${p.name}' expects ${p.typeName}, got WasmResidentBuffer<${a.view.constructor.name}>.`);
    } else if (isTypedArrayArg(a)) {
      if (!(a instanceof expectedCtor)) throw new KernelRuntimeError("E_ARG_TYPE", `Param '${p.name}' expects ${p.typeName}, got ${a.constructor.name}.`);
      allResident = false;
    } else {
      throw new KernelRuntimeError("E_ARG_TYPE", `Param '${p.name}' must be a ${p.typeName} or WasmResidentBuffer.`);
    }
  }
  assertNoAliasedBuffers(params, args, ir.name);
  return allResident;
}

export interface WasmRunResult { returnValue: number; elapsedMs: number; arenaStats: ArenaStats; slabStats: SlabStats; }

/**
 * Isolated Wasm kernel runtime backed by a per-call scratch arena, a reusable memory pool
 * for Wasm buffers, and persistent WasmResidentBuffer views.
 */
export class WasmKernelRuntime {
  private readonly memory: WebAssembly.Memory;
  private readonly memU8: Uint8Array;
  private readonly slab: ThreadSlabPool;
  private readonly arena: FrameBumpArena;
  private readonly exportsCache = new Map<string, (...x: number[]) => number>();
  private readonly scratchCallArgs: number[] = [];
  private readonly scratchBufLens: number[] = [];

  constructor(readonly threadId = 0, totalPages = 512) {
    const totalBytes = totalPages * 65536;
    const arenaBytes = Math.min(4 * 1024 * 1024, Math.floor(totalBytes / 4));
    const slabBytes = totalBytes - arenaBytes - 64;
    this.memory = new WebAssembly.Memory({ initial: totalPages, maximum: totalPages });
    this.memU8 = new Uint8Array(this.memory.buffer);
    this.slab = new ThreadSlabPool(threadId, 64, slabBytes);
    this.arena = new FrameBumpArena(64 + slabBytes, arenaBytes);
  }

  /** Allocates a persistent TypedArray backed directly by this runtime's Wasm memory pool. */
  allocResident<T extends TypedArray>(Ctor: TypedArrayConstructor<T>, length: number): WasmResidentBuffer<T> {
    if (!Number.isInteger(length) || length < 0) {
      throw new KernelRuntimeError("E_BAD_LENGTH", `Resident buffer length must be a non-negative integer, got ${length}.`);
    }
    const byteLength = length * Ctor.BYTES_PER_ELEMENT;
    const offset = this.slab.allocOffset(Math.max(4, byteLength));
    const view = new Ctor(this.memory.buffer, offset, length);
    if (byteLength > 0) this.memU8.fill(0, offset, offset + byteLength);
    return new WasmResidentBuffer<T>(this, view, offset, length, byteLength, () => this.slab.free(offset));
  }

  /** @internal Copies bytes inside this runtime's Wasm linear memory. */
  copyWithinLinearMemory(dstOffset: number, srcOffset: number, byteLength: number): void {
    if (byteLength > 0 && dstOffset !== srcOffset) this.memU8.copyWithin(dstOffset, srcOffset, srcOffset + byteLength);
  }

  private getExportFn(artifact: WasmArtifact): (...x: number[]) => number {
    const cached = this.exportsCache.get(artifact.base64);
    if (cached) return cached;
    const mod = new WebAssembly.Module(artifact.bytes as unknown as BufferSource);
    const fn = new WebAssembly.Instance(mod, { env: { memory: this.memory } } as WebAssembly.Imports).exports[artifact.exportName] as ((...x: number[]) => number) | undefined;
    if (typeof fn !== "function") throw new KernelRuntimeError("E_MISSING_EXPORT", `Wasm export '${artifact.exportName}' missing.`);
    this.exportsCache.set(artifact.base64, fn);
    return fn;
  }

  /** Executes a kernel and returns its numeric return value (zero allocations when all buffers are resident). */
  runValue(artifact: CompiledKernelArtifact, args: KernelArg[]): number {
    const { ir, wasm } = artifact;
    const fn = this.getExportFn(wasm);
    const allResident = validateKernelArgs(ir, args, this);
    const callArgs = this.scratchCallArgs;
    const bufLens = this.scratchBufLens;
    callArgs.length = bufLens.length = 0;
    const tempSlabs: Array<{ offset: number; param: BufferParamIR; arg: TypedArray }> | null = allResident ? null : [];

    try {
      for (let i = 0; i < ir.params.length; i++) {
        const p = ir.params[i]!;
        const a = args[i];
        if (p.kind !== "buffer") {
          callArgs.push(p.scalarType === "bool" ? (a ? 1 : 0) : (a as number));
        } else if (isResidentBufferArg(a)) {
          callArgs.push(a.offset);
          bufLens.push(a.length | 0);
        } else {
          const arr = a as TypedArray;
          const offset = this.slab.allocOffset(Math.max(4, arr.byteLength));
          this.memU8.set(asBytes(arr), offset);
          tempSlabs!.push({ offset, param: p, arg: arr });
          callArgs.push(offset);
          bufLens.push(arr.length | 0);
        }
      }
      for (let i = 0; i < bufLens.length; i++) callArgs.push(bufLens[i]!);
      callArgs.push(wasm.scratchBytes > 0 ? this.arena.alloc(wasm.scratchBytes, 16).offset : this.arena.baseOffset);

      const ret = fn.apply(null, callArgs);
      if (tempSlabs) {
        for (const s of tempSlabs) {
          if (s.param.access === "read_write") asBytes(s.arg).set(this.memU8.subarray(s.offset, s.offset + s.arg.byteLength));
        }
      }
      return typeof ret === "number" ? (ir.returnType === "u32" ? ret >>> 0 : ret) : 0;
    } finally {
      if (this.arena.usedBytes > 0) {
        this.memU8.fill(0, this.arena.baseOffset, this.arena.baseOffset + this.arena.usedBytes);
        this.arena.reset();
      }
      if (tempSlabs) for (const s of tempSlabs) this.slab.free(s.offset);
    }
  }

  run(artifact: CompiledKernelArtifact, args: KernelArg[]): WasmRunResult {
    const t0 = performance.now();
    const returnValue = this.runValue(artifact, args);
    return { returnValue, elapsedMs: performance.now() - t0, arenaStats: this.arena.stats(), slabStats: this.slab.stats() };
  }

  stats(): { arena: ArenaStats; slab: SlabStats } {
    return { arena: this.arena.stats(), slab: this.slab.stats() };
  }
}

interface BrowserGpuBuffer {
  readonly size: number;
  destroy(): void;
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
}
interface BrowserGpuDevice {
  queue: { writeBuffer(b: unknown, o: number, d: ArrayBufferLike | ArrayBufferView, doff?: number, s?: number): void; submit(c: unknown[]): void; onSubmittedWorkDone(): Promise<void> };
  createShaderModule(d: { code: string }): unknown;
  createComputePipeline(d: Record<string, unknown>): { getBindGroupLayout(i: number): unknown };
  createBuffer(d: { size: number; usage: number }): BrowserGpuBuffer;
  createBindGroup(d: { layout: unknown; entries: Array<{ binding: number; resource: { buffer: unknown; offset: number; size: number } }> }): unknown;
  createQuerySet(d: { type: string; count: number }): { destroy(): void };
  createCommandEncoder(): {
    beginComputePass(d?: Record<string, unknown>): { setPipeline(p: unknown): void; setBindGroup(i: number, bg: unknown): void; dispatchWorkgroups(x: number, y?: number, z?: number): void; end(): void };
    resolveQuerySet(qs: unknown, f: number, c: number, dst: unknown, off: number): void;
    copyBufferToBuffer(src: unknown, so: number, dst: unknown, doff: number, size: number): void;
    finish(): unknown;
  };
  destroy(): void;
}

export interface WebGpuRunResult { wallMs: number; gpuMs: number | null; ipcMs: number | null; ringStats: GpuRingStats; }
interface ResolvedGpuBufArg { view: TypedArray; resident?: { buf: WasmResidentBuffer; capturedGen: number }; }

/**
 * Browser WebGPU compute runtime backed by a reusable GPU buffer ring.
 * Deduplicates concurrent init() calls, serializes dispatches, keeps read and read/write
 * storage buffers separate, and checks resident buffer generations before async readback.
 */
export class WebGpuKernelRuntime {
  private device: BrowserGpuDevice | null = null;
  private ring: GpuRingAllocator | null = null;
  private hasTimestamp = false;
  private querySet: { destroy(): void } | null = null;
  private queryResolve: { readonly size: number; destroy(): void } | null = null;
  private queryRead: BrowserGpuBuffer | null = null;
  private readbackBuf: BrowserGpuBuffer | null = null;
  private readonly pipelines = new Map<string, { getBindGroupLayout(i: number): unknown }>();
  private initPromise: Promise<void> | null = null;
  private deviceGen = 0;
  private destroyed = false;
  private queueTail: Promise<void> = Promise.resolve();

  async init(storagePoolBytes = 32 * 1024 * 1024): Promise<void> {
    if (this.device) return;
    if (this.initPromise) return this.initPromise;
    const myGen = this.deviceGen;
    const promise = this.doInit(storagePoolBytes, myGen).catch((err) => {
      if (this.initPromise === promise) this.initPromise = null;
      throw err;
    });
    return (this.initPromise = promise);
  }

  private async doInit(storagePoolBytes: number, myGen: number): Promise<void> {
    const gpu = (globalThis.navigator as unknown as {
      gpu?: { requestAdapter(o?: { powerPreference?: string }): Promise<{ features?: { has?(f: string): boolean }; requestDevice(d?: { requiredFeatures?: string[] }): Promise<BrowserGpuDevice> } | null> };
    } | undefined)?.gpu;
    if (!gpu) throw new KernelRuntimeError("E_WEBGPU_UNAVAILABLE", "WebGPU (navigator.gpu) is not available in this environment.");
    const adapter = (await gpu.requestAdapter({ powerPreference: "high-performance" })) || (await gpu.requestAdapter());
    if (!adapter) throw new KernelRuntimeError("E_WEBGPU_NO_ADAPTER", "No WebGPU adapter found.");
    const hasTs = Boolean(adapter.features?.has?.("timestamp-query"));
    const device = await adapter.requestDevice({ requiredFeatures: hasTs ? ["timestamp-query"] : [] });
    if (this.deviceGen !== myGen) {
      device.destroy();
      throw new KernelRuntimeError("E_RUNTIME_DESTROYED", "WebGpuKernelRuntime was destroyed during initialization.");
    }
    const U = (globalThis as unknown as { GPUBufferUsage: Record<string, number> }).GPUBufferUsage;
    this.destroyed = false;
    this.device = device;
    this.hasTimestamp = hasTs;
    this.ring = new GpuRingAllocator(
      device,
      { storageUsage: U.STORAGE! | U.COPY_DST! | U.COPY_SRC!, readStorageUsage: U.STORAGE! | U.COPY_DST!, uniformUsage: U.UNIFORM! | U.COPY_DST! },
      storagePoolBytes,
      1024 * 1024
    );
    this.readbackBuf = device.createBuffer({ size: storagePoolBytes, usage: U.COPY_DST! | U.MAP_READ! });
    if (hasTs) {
      this.querySet = device.createQuerySet({ type: "timestamp", count: 2 });
      this.queryResolve = device.createBuffer({ size: 16, usage: U.QUERY_RESOLVE! | U.COPY_SRC! });
      this.queryRead = device.createBuffer({ size: 16, usage: U.COPY_DST! | U.MAP_READ! });
    }
  }

  private async awaitAlive<T>(promise: Promise<T>, assertAlive: () => void): Promise<T> {
    try { const res = await promise; assertAlive(); return res; } catch (err) { assertAlive(); throw err; }
  }

  private async mapAndRead<T>(buf: BrowserGpuBuffer, readMode: number, assertAlive: () => void, reader: (m: ArrayBuffer) => T): Promise<T> {
    await this.awaitAlive(buf.mapAsync(readMode), assertAlive);
    try { return reader(buf.getMappedRange()); } finally { buf.unmap(); }
  }

  run(
    artifact: CompiledKernelArtifact,
    args: KernelArg[],
    dispatchCounts: { x: number; y?: number },
    opts: { readback?: boolean } = { readback: true }
  ): Promise<WebGpuRunResult> {
    const enqueuedGen = this.deviceGen;
    const task = this.queueTail.then(() => this.runSerialized(artifact, args, dispatchCounts, opts, enqueuedGen));
    this.queueTail = task.then(() => undefined, () => undefined);
    return task;
  }

  private async runSerialized(
    artifact: CompiledKernelArtifact,
    args: KernelArg[],
    dispatchCounts: { x: number; y?: number },
    opts: { readback?: boolean },
    enqueuedGen: number
  ): Promise<WebGpuRunResult> {
    if (this.destroyed || this.deviceGen !== enqueuedGen) {
      throw new KernelRuntimeError("E_RUNTIME_DESTROYED", "WebGpuKernelRuntime was destroyed before dispatch started.");
    }
    if (!this.device || !this.ring) await this.init();
    const myGen = this.deviceGen;
    const assertAlive = (): void => {
      if (this.destroyed || this.deviceGen !== myGen || !this.device) {
        throw new KernelRuntimeError("E_RUNTIME_DESTROYED", "WebGpuKernelRuntime was destroyed during dispatch.");
      }
    };
    assertAlive();
    const dev = this.device!;
    const ring = this.ring!;
    const { ir, wgsl } = artifact;
    if (!wgsl) throw new KernelRuntimeError("E_NO_WGSL", `Kernel '${ir.name}' has no WGSL artifact.`);

    validateKernelArgs(ir, args);
    const bufferArgs = new Map<string, ResolvedGpuBufArg>();
    const scalarValues = new Map<string, number>();
    for (let i = 0; i < ir.params.length; i++) {
      const p = ir.params[i]!;
      const a = args[i];
      if (p.kind !== "buffer") scalarValues.set(p.name, validateScalarArg(p, a));
      else bufferArgs.set(p.name, isResidentBufferArg(a) ? { view: a.view, resident: { buf: a, capturedGen: a.generation } } : { view: a as TypedArray });
    }

    const readBindings = wgsl.bufferBindings.filter((b) => b.access === "read");
    const writeBindings = wgsl.bufferBindings.filter((b) => b.access === "read_write");
    const doReadback = Boolean(opts.readback !== false && writeBindings.length > 0);
    if (doReadback) {
      let requiredReadback = 0;
      for (const b of writeBindings) requiredReadback = ((requiredReadback + 3) & ~3) + bufferArgs.get(b.name)!.view.byteLength;
      if (!this.readbackBuf || requiredReadback > this.readbackBuf.size) {
        throw new KernelRuntimeError("E_READBACK_OOM", `Kernel '${ir.name}' requires ${requiredReadback}B readback, exceeding staging buffer capacity ${this.readbackBuf?.size ?? 0}B.`);
      }
    }

    let pipe = this.pipelines.get(wgsl.wgsl);
    if (!pipe) {
      pipe = dev.createComputePipeline({ layout: "auto", compute: { module: dev.createShaderModule({ code: wgsl.wgsl }), entryPoint: wgsl.entryPoint } });
      this.pipelines.set(wgsl.wgsl, pipe);
    }

    const t0 = performance.now();
    const uniformBytes = wgsl.uniformBinding !== null && wgsl.uniformByteSize > 0 ? wgsl.uniformByteSize : 0;
    const minBytes = (b: { name: string }) => Math.max(4, bufferArgs.get(b.name)!.view.byteLength);
    const reservation = ring.beginDispatch({ readBytes: readBindings.map(minBytes), writeBytes: writeBindings.map(minBytes), uniformBytes });

    try {
      const entries: Array<{ binding: number; resource: { buffer: unknown; offset: number; size: number } }> = [];
      const rwOutputs: Array<{ slice: GpuRingSlice; byteLength: number; arg: ResolvedGpuBufArg }> = [];
      const upload = (bindings: typeof readBindings, slices: GpuRingSlice[], isOutput: boolean): void => {
        for (let i = 0; i < bindings.length; i++) {
          const b = bindings[i]!, arg = bufferArgs.get(b.name)!, arr = arg.view, slice = slices[i]!;
          dev.queue.writeBuffer(slice.buffer, slice.offset, arr.buffer, arr.byteOffset, arr.byteLength);
          // Bind logical byte length rather than the 256B-aligned slice size so WGSL arrayLength() stays exact.
          entries.push({ binding: b.binding, resource: { buffer: slice.buffer, offset: slice.offset, size: Math.max(4, arr.byteLength) } });
          if (isOutput) rwOutputs.push({ slice, byteLength: arr.byteLength, arg });
        }
      };
      upload(readBindings, reservation.readSlices, false);
      upload(writeBindings, reservation.writeSlices, true);

      if (reservation.uniformSlice && wgsl.uniformBinding !== null && uniformBytes > 0) {
        const uRaw = new ArrayBuffer(uniformBytes), dv = new DataView(uRaw);
        for (const f of wgsl.uniformFields) {
          const val = scalarValues.get(f.name) ?? 0;
          if (f.scalarType === "f32") dv.setFloat32(f.byteOffset, val, true);
          else if (f.scalarType === "u32" || f.scalarType === "bool") dv.setUint32(f.byteOffset, val >>> 0, true);
          else dv.setInt32(f.byteOffset, val | 0, true);
        }
        dev.queue.writeBuffer(reservation.uniformSlice.buffer, reservation.uniformSlice.offset, uRaw);
        entries.push({ binding: wgsl.uniformBinding, resource: { buffer: reservation.uniformSlice.buffer, offset: reservation.uniformSlice.offset, size: uniformBytes } });
      }

      entries.sort((a, b) => a.binding - b.binding);
      const enc = dev.createCommandEncoder();
      const useTs = Boolean(this.hasTimestamp && this.querySet && this.queryResolve && this.queryRead);
      const pass = enc.beginComputePass(useTs ? { timestampWrites: { querySet: this.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined);
      pass.setPipeline(pipe);
      pass.setBindGroup(0, dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries }));
      pass.dispatchWorkgroups(Math.ceil(dispatchCounts.x / wgsl.workgroupSize[0]), dispatchCounts.y ? Math.ceil(dispatchCounts.y / wgsl.workgroupSize[1]) : 1, 1);
      pass.end();

      if (useTs) {
        enc.resolveQuerySet(this.querySet, 0, 2, this.queryResolve, 0);
        enc.copyBufferToBuffer(this.queryResolve, 0, this.queryRead, 0, 16);
      }

      const rbPlan: Array<{ dstOffset: number; byteLength: number; arg: ResolvedGpuBufArg }> = [];
      if (doReadback && this.readbackBuf) {
        let rbTotal = 0;
        for (const o of rwOutputs) {
          const aligned = (rbTotal + 3) & ~3;
          enc.copyBufferToBuffer(o.slice.buffer, o.slice.offset, this.readbackBuf, aligned, o.byteLength);
          rbPlan.push({ dstOffset: aligned, byteLength: o.byteLength, arg: o.arg });
          rbTotal = aligned + o.byteLength;
        }
      }

      const { queryRead, readbackBuf } = this;
      dev.queue.submit([enc.finish()]);
      await this.awaitAlive(dev.queue.onSubmittedWorkDone(), assertAlive);

      const readMode = (globalThis as unknown as { GPUMapMode: Record<string, number> }).GPUMapMode.READ!;
      let gpuMs: number | null = null;
      if (useTs && queryRead) {
        gpuMs = await this.mapAndRead(queryRead, readMode, assertAlive, (buf) => {
          const ts = new BigInt64Array(buf), ns = Number(ts[1]! - ts[0]!);
          return ns > 0 && ns < 500_000_000 ? ns / 1e6 : null;
        });
      }

      if (doReadback && readbackBuf && rbPlan.length > 0) {
        await this.mapAndRead(readbackBuf, readMode, assertAlive, (buf) => {
          const mapped = new Uint8Array(buf);
          for (const r of rbPlan) {
            // Skip stale readback if a resident buffer was freed or recycled while GPU work was in flight.
            if (r.arg.resident && (r.arg.resident.buf.freed || r.arg.resident.buf.generation !== r.arg.resident.capturedGen)) continue;
            asBytes(r.arg.view).set(mapped.subarray(r.dstOffset, r.dstOffset + r.byteLength));
          }
        });
      }

      const wallMs = performance.now() - t0;
      return { wallMs, gpuMs, ipcMs: gpuMs !== null ? Math.max(0, wallMs - gpuMs) : null, ringStats: ring.stats() };
    } finally {
      if (this.ring === ring) ring.endFrame();
    }
  }

  destroy(): void {
    this.destroyed = true;
    this.deviceGen += 1;
    this.initPromise = null;
    this.pipelines.clear();
    for (const r of [this.ring, this.readbackBuf, this.queryResolve, this.queryRead, this.querySet, this.device]) r?.destroy();
    this.device = this.ring = this.readbackBuf = this.queryResolve = this.queryRead = this.querySet = null;
    this.hasTimestamp = false;
  }
}
