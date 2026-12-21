// Memory allocators for next-use-gpu:
//   - FrameBumpArena: scratch buffer reset in one operation after each call
//   - ThreadSlabPool: reusable memory pool for Wasm buffers
//   - GpuRingAllocator: GPU buffer ring reused across frames

export class AllocatorError extends Error {
  readonly code: string;
  constructor(code: string, message: string) {
    super(`[next-use-gpu:allocator:${code}] ${message}`);
    this.name = "AllocatorError";
    this.code = code;
  }
}

export interface ArenaStats {
  capacityBytes: number;
  usedBytes: number;
  peakBytes: number;
  allocCount: number;
  resetCount: number;
  lockAcquisitions: 0;
}

export interface SliceHandle {
  readonly offset: number;
  readonly bytes: number;
}

const MAX_LINEAR_MEM_BYTES = 0x7fffffff;

function assertPosInt(value: number, label: string, max = MAX_LINEAR_MEM_BYTES, code = "E_BAD_SIZE"): void {
  if (!Number.isInteger(value) || value <= 0 || value > max) {
    throw new AllocatorError(code, `${label} must be a positive integer, got ${value}`);
  }
}

function alignUp(n: number, align: number): number {
  if (!Number.isInteger(align) || align <= 0 || (align & (align - 1)) !== 0) {
    throw new AllocatorError("E_BAD_ALIGN", `Alignment must be a power of 2, got ${align}`);
  }
  if (!Number.isSafeInteger(n) || n < 0) {
    throw new AllocatorError("E_BAD_SIZE", `Offset/size must be a non-negative safe integer, got ${n}`);
  }
  const aligned = Math.ceil(n / align) * align;
  if (!Number.isSafeInteger(aligned)) {
    throw new AllocatorError("E_BAD_SIZE", `Aligned value overflows safe integer range for n=${n}, align=${align}`);
  }
  return aligned;
}

function validatePartition(base: number, cap: number, code: string, label: string) {
  if (!Number.isInteger(base) || !Number.isInteger(cap) || base < 0 || cap <= 0 || base + cap > MAX_LINEAR_MEM_BYTES) {
    throw new AllocatorError(code, `Invalid ${label} bounds: base=${base}, cap=${cap}`);
  }
  const endOffset = base + cap;
  const alignedBase = alignUp(base, 16);
  if (alignedBase >= endOffset) {
    throw new AllocatorError(code, `Aligned ${label} base (${alignedBase}) meets or exceeds end (${endOffset})`);
  }
  return { alignedBase, endOffset, usableBytes: endOffset - alignedBase };
}

/** Linear scratch buffer reset in one operation after each kernel call. */
export class FrameBumpArena {
  readonly baseOffset: number;
  readonly endOffset: number;
  readonly capacityBytes: number;
  private cursor: number;
  private peak = 0;
  private allocs = 0;
  private resets = 0;

  constructor(baseOffset: number, capacityBytes: number) {
    const p = validatePartition(baseOffset, capacityBytes, "E_ARENA_INIT", "arena");
    this.baseOffset = this.cursor = p.alignedBase;
    this.endOffset = p.endOffset;
    this.capacityBytes = p.usableBytes;
  }

  alloc(bytes: number, align = 16): SliceHandle {
    assertPosInt(bytes, "Allocation size");
    const aligned = alignUp(this.cursor, align);
    const next = aligned + bytes;
    if (next > this.endOffset) {
      throw new AllocatorError("E_ARENA_OOM", `FrameBumpArena overflow: requested ${bytes}B (used ${this.usedBytes}B / ${this.capacityBytes}B)`);
    }
    this.cursor = next;
    this.allocs += 1;
    if (this.usedBytes > this.peak) this.peak = this.usedBytes;
    return { offset: aligned, bytes };
  }

  reset(): void {
    this.cursor = this.baseOffset;
    this.resets += 1;
  }

  get usedBytes(): number {
    return this.cursor - this.baseOffset;
  }

  stats(): ArenaStats {
    return {
      capacityBytes: this.capacityBytes,
      usedBytes: this.usedBytes,
      peakBytes: this.peak,
      allocCount: this.allocs,
      resetCount: this.resets,
      lockAcquisitions: 0,
    };
  }
}

export interface SlabStats {
  threadId: number;
  capacityBytes: number;
  activeBytes: number;
  peakBytes: number;
  activeBlocks: number;
  allocCount: number;
  freeCount: number;
  reusedFromFreeList: number;
  prewarmedSlots: number;
  prewarmHits: number;
  osMallocs: 0;
  lockAcquisitions: 0;
}

const MIN_CLASS_EXP = 6; // 64 B
const MAX_CLASS_EXP = 24; // 16 MiB
const NUM_SLAB_CLASSES = MAX_CLASS_EXP - MIN_CLASS_EXP + 1;
const MAX_SLAB_BYTES = 1 << MAX_CLASS_EXP;
const PREWARM_BUDGET_RATIO = 0.12;
const PREWARM_TARGETS = [8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 2, 2, 2, 1, 0, 0, 0, 0] as const;

/**
 * Reusable memory pool for Wasm buffers using power-of-two size classes (64 B .. 16 MiB).
 * Pre-carves common size classes from the top of the pool (<= 12% budget), reclaims idle
 * prewarmed slots if a large allocation needs room, and resets fully when activeBlocks hits 0.
 */
export class ThreadSlabPool {
  readonly baseOffset: number;
  readonly endOffset: number;
  readonly capacityBytes: number;
  private readonly alignedEnd: number;
  private bump: number;
  private prewarmFloor: number;
  private liveInPrewarmRegion = 0;
  private readonly freeStacks: number[][] = Array.from({ length: NUM_SLAB_CLASSES }, () => []);
  private readonly prewarmedOffsets = new Set<number>();
  private readonly live = new Map<number, number>();
  private activeBytes = 0;
  private peakBytes = 0;
  private allocCount = 0;
  private freeCount = 0;
  private reused = 0;
  private prewarmedCount = 0;
  private prewarmHits = 0;

  constructor(readonly threadId: number, baseOffset: number, capacityBytes: number) {
    const p = validatePartition(baseOffset, capacityBytes, "E_SLAB_INIT", "slab");
    this.baseOffset = this.bump = p.alignedBase;
    this.endOffset = p.endOffset;
    this.capacityBytes = p.usableBytes;
    this.alignedEnd = this.prewarmFloor = Math.floor(this.endOffset / 16) * 16;
    this.prewarmSlabs();
  }

  private pickClassIndex(bytes: number): number {
    if (bytes <= 64) return 0;
    if (bytes > MAX_SLAB_BYTES) {
      throw new AllocatorError("E_SLAB_TOO_LARGE", `Requested ${bytes}B exceeds max slab class ${MAX_SLAB_BYTES}B`);
    }
    return 32 - Math.clz32(bytes - 1) - MIN_CLASS_EXP;
  }

  private prewarmSlabs(): void {
    if (this.capacityBytes < 262144) return;
    const minFloor = alignUp(this.endOffset - Math.floor(this.capacityBytes * PREWARM_BUDGET_RATIO), 16);
    for (let clsIdx = 0; clsIdx < NUM_SLAB_CLASSES; clsIdx++) {
      const clsBytes = 1 << (MIN_CLASS_EXP + clsIdx);
      for (let s = 0; s < PREWARM_TARGETS[clsIdx]!; s++) {
        const nextFloor = this.prewarmFloor - clsBytes;
        if (nextFloor < minFloor || nextFloor < this.baseOffset) break;
        this.prewarmFloor = nextFloor;
        this.freeStacks[clsIdx]!.push(nextFloor);
        this.prewarmedOffsets.add(nextFloor);
        this.prewarmedCount += 1;
      }
    }
  }

  private reclaimIdlePrewarmRegion(): void {
    const cutoff = this.prewarmFloor;
    for (const stack of this.freeStacks) {
      let write = 0;
      for (let read = 0; read < stack.length; read++) {
        if (stack[read]! < cutoff) stack[write++] = stack[read]!;
      }
      stack.length = write;
    }
    this.prewarmedOffsets.clear();
    this.prewarmFloor = this.alignedEnd;
    this.prewarmedCount = 0;
  }

  /** Allocates a 16-byte-aligned linear memory offset. */
  allocOffset(bytes: number): number {
    assertPosInt(bytes, "Slab alloc size");
    const clsIdx = this.pickClassIndex(bytes);
    const clsBytes = 1 << (MIN_CLASS_EXP + clsIdx);
    const stack = this.freeStacks[clsIdx]!;
    let offset: number;

    if (stack.length > 0) {
      offset = stack.pop()!;
      this.reused += 1;
      if (this.prewarmedOffsets.delete(offset)) this.prewarmHits += 1;
    } else {
      let aligned = alignUp(this.bump, 16);
      let next = aligned + clsBytes;
      if (next > this.prewarmFloor) {
        if (this.liveInPrewarmRegion === 0 && this.prewarmFloor < this.alignedEnd) this.reclaimIdlePrewarmRegion();
        if (next > this.prewarmFloor && this.live.size === 0) {
          this.bump = this.baseOffset;
          for (const s of this.freeStacks) s.length = 0;
          aligned = alignUp(this.bump, 16);
          next = aligned + clsBytes;
        }
        if (next > this.prewarmFloor) {
          throw new AllocatorError(
            "E_SLAB_OOM",
            `ThreadSlabPool(t=${this.threadId}) out of memory for ${clsBytes}B slab (used ${this.activeBytes}B / ${this.capacityBytes}B)`
          );
        }
      }
      offset = aligned;
      this.bump = next;
    }

    this.live.set(offset, clsIdx);
    if (offset >= this.prewarmFloor) this.liveInPrewarmRegion += 1;
    this.activeBytes += clsBytes;
    if (this.activeBytes > this.peakBytes) this.peakBytes = this.activeBytes;
    this.allocCount += 1;
    return offset;
  }

  alloc(bytes: number): SliceHandle {
    return { offset: this.allocOffset(bytes), bytes };
  }

  free(offset: number): void {
    if (!Number.isInteger(offset) || offset < this.baseOffset || offset >= this.endOffset || (offset & 15) !== 0) {
      throw new AllocatorError("E_DOUBLE_OR_INVALID_FREE", `Invalid or double free at offset ${offset}`);
    }
    const clsIdx = this.live.get(offset);
    if (clsIdx === undefined) {
      throw new AllocatorError("E_DOUBLE_OR_INVALID_FREE", `Invalid or double free at offset ${offset}`);
    }
    this.live.delete(offset);
    if (offset >= this.prewarmFloor) this.liveInPrewarmRegion -= 1;
    this.activeBytes -= 1 << (MIN_CLASS_EXP + clsIdx);
    this.freeCount += 1;
    this.freeStacks[clsIdx]!.push(offset);
  }

  stats(): SlabStats {
    return {
      threadId: this.threadId,
      capacityBytes: this.capacityBytes,
      activeBytes: this.activeBytes,
      peakBytes: this.peakBytes,
      activeBlocks: this.live.size,
      allocCount: this.allocCount,
      freeCount: this.freeCount,
      reusedFromFreeList: this.reused,
      prewarmedSlots: this.prewarmedCount,
      prewarmHits: this.prewarmHits,
      osMallocs: 0,
      lockAcquisitions: 0,
    };
  }
}

export interface GpuBufferLike { readonly size: number; destroy(): void; }
export interface GpuDeviceAllocLike { createBuffer(desc: { size: number; usage: number }): GpuBufferLike; }
export interface GpuRingSlice { readonly buffer: GpuBufferLike; readonly offset: number; readonly size: number; readonly frameGen: number; }
export interface GpuDispatchRequest { readBytes: number[]; writeBytes: number[]; uniformBytes: number; }
export interface GpuDispatchReservation {
  readonly readSlices: GpuRingSlice[];
  readonly writeSlices: GpuRingSlice[];
  readonly uniformSlice: GpuRingSlice | null;
  readonly frameGen: number;
}
export interface GpuRingStats {
  storageCapacityBytes: number;
  readStorageCapacityBytes: number;
  rwStorageCapacityBytes: number;
  uniformCapacityBytes: number;
  storageUsedBytes: number;
  readStorageUsedBytes: number;
  rwStorageUsedBytes: number;
  uniformUsedBytes: number;
  totalDriverCreates: number;
  perFrameDriverCreates: number;
  ringWraps: number;
  framesCompleted: number;
}

const GPU_RING_ALIGN = 256;

interface RingPoolState {
  readonly buffer: GpuBufferLike;
  readonly cap: number;
  readonly oomCode: string;
  readonly label: string;
  cursor: number;
  frameUsed: number;
}

/**
 * GPU buffer ring reused across frames without per-frame buffer creation.
 * Allocates 3 persistent buffers once (read storage, read/write storage, uniform) and
 * validates all slice requests before advancing any cursor.
 */
export class GpuRingAllocator {
  private readonly pools: [RingPoolState, RingPoolState, RingPoolState];
  private frameGen = 0;
  private ringWraps = 0;
  private destroyed = false;

  constructor(
    device: GpuDeviceAllocLike,
    usages: { storageUsage: number; uniformUsage: number; readStorageUsage?: number },
    storageCapacityBytes = 32 * 1024 * 1024,
    uniformCapacityBytes = 1024 * 1024
  ) {
    assertPosInt(storageCapacityBytes, "GPU storage ring capacity", Number.MAX_SAFE_INTEGER, "E_RING_INIT");
    assertPosInt(uniformCapacityBytes, "GPU uniform ring capacity", Number.MAX_SAFE_INTEGER, "E_RING_INIT");
    const storageCap = alignUp(storageCapacityBytes, GPU_RING_ALIGN);
    const uniformCap = alignUp(uniformCapacityBytes, GPU_RING_ALIGN);
    const makePool = (cap: number, usage: number, oomCode: string, label: string): RingPoolState => ({
      buffer: device.createBuffer({ size: cap, usage }), cap, oomCode, label, cursor: 0, frameUsed: 0,
    });
    this.pools = [
      makePool(storageCap, usages.readStorageUsage ?? usages.storageUsage, "E_GPU_RING_OOM", "read-storage"),
      makePool(storageCap, usages.storageUsage, "E_GPU_RING_OOM", "rw-storage"),
      makePool(uniformCap, usages.uniformUsage, "E_GPU_UNIFORM_OOM", "uniform"),
    ];
  }

  private assertAlive(): void {
    if (this.destroyed) throw new AllocatorError("E_RING_DESTROYED", "GpuRingAllocator has already been destroyed");
  }

  private alignByteList(list: number[], label: string): { aligned: number[]; total: number } {
    let total = 0;
    const aligned = list.map((b) => {
      assertPosInt(b, `GPU ${label} slice`, Number.MAX_SAFE_INTEGER);
      const a = alignUp(b, GPU_RING_ALIGN);
      total += a;
      return a;
    });
    return { aligned, total };
  }

  private preflightPool(pool: RingPoolState, totalBytes: number): boolean {
    if (totalBytes === 0) return false;
    if (totalBytes > pool.cap) {
      throw new AllocatorError(pool.oomCode, `Requested ${totalBytes}B exceeds persistent ${pool.label} ring capacity ${pool.cap}B`);
    }
    if (pool.cursor + totalBytes > pool.cap) {
      if (pool.frameUsed > 0) {
        throw new AllocatorError(
          pool.oomCode,
          `Mid-frame ${pool.label} allocation of ${totalBytes}B would wrap over live slices from frame ${this.frameGen} (used ${pool.frameUsed}B, cursor ${pool.cursor}B / ${pool.cap}B)`
        );
      }
      return true;
    }
    return false;
  }

  beginDispatch(req: GpuDispatchRequest): GpuDispatchReservation {
    this.assertAlive();
    const plans = [
      this.alignByteList(req.readBytes, "read storage"),
      this.alignByteList(req.writeBytes, "write storage"),
      req.uniformBytes === 0 ? { aligned: [], total: 0 } : this.alignByteList([req.uniformBytes], "uniform"),
    ] as const;
    // Validate all pools before advancing any cursor so failed reservations leave state untouched.
    const wraps = plans.map((p, i) => this.preflightPool(this.pools[i]!, p.total));
    const [readSlices, writeSlices, uniformSlices] = plans.map((p, i) => {
      const pool = this.pools[i]!;
      if (wraps[i]) { pool.cursor = 0; this.ringWraps += 1; }
      return p.aligned.map((size) => {
        const offset = pool.cursor;
        pool.cursor += size;
        pool.frameUsed += size;
        return { buffer: pool.buffer, offset, size, frameGen: this.frameGen };
      });
    });
    return { readSlices: readSlices!, writeSlices: writeSlices!, uniformSlice: uniformSlices![0] ?? null, frameGen: this.frameGen };
  }

  acquireReadStorage(bytes: number): GpuRingSlice {
    return this.beginDispatch({ readBytes: [bytes], writeBytes: [], uniformBytes: 0 }).readSlices[0]!;
  }

  acquireWriteStorage(bytes: number): GpuRingSlice {
    return this.beginDispatch({ readBytes: [], writeBytes: [bytes], uniformBytes: 0 }).writeSlices[0]!;
  }

  /** @deprecated Prefer beginDispatch() or acquireReadStorage()/acquireWriteStorage(). */
  acquireStorage(bytes: number): GpuRingSlice {
    return this.acquireWriteStorage(bytes);
  }

  acquireUniform(bytes: number): GpuRingSlice {
    assertPosInt(bytes, "GPU uniform slice", Number.MAX_SAFE_INTEGER);
    return this.beginDispatch({ readBytes: [], writeBytes: [], uniformBytes: bytes }).uniformSlice!;
  }

  endFrame(): void {
    this.assertAlive();
    this.frameGen += 1;
    for (const p of this.pools) p.frameUsed = 0;
  }

  resetCursors(): void {
    this.assertAlive();
    for (const p of this.pools) p.cursor = p.frameUsed = 0;
  }

  stats(): GpuRingStats {
    const [readPool, rwPool, uniformPool] = this.pools;
    return {
      storageCapacityBytes: rwPool.cap,
      readStorageCapacityBytes: readPool.cap,
      rwStorageCapacityBytes: rwPool.cap,
      uniformCapacityBytes: uniformPool.cap,
      storageUsedBytes: Math.max(readPool.cursor, rwPool.cursor),
      readStorageUsedBytes: readPool.cursor,
      rwStorageUsedBytes: rwPool.cursor,
      uniformUsedBytes: uniformPool.cursor,
      totalDriverCreates: this.pools.length,
      perFrameDriverCreates: 0,
      ringWraps: this.ringWraps,
      framesCompleted: this.frameGen,
    };
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    for (const p of this.pools) p.buffer.destroy();
  }
}
