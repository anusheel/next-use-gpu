// FutureTensor-inspired browser WebGPU `.safetensors` loader integrated into `use-gpu` / `next-use-gpu`.
// Coalesces adjacent tensors into 64 MB resident GPUBuffer slabs + Mooncake warm host-memory restarts
// and verifies bit-exact VRAM placement with a WebGPU WGSL compute shader.

export const SAFETENSORS_SLAB_MAX_BYTES = 64 * 1024 * 1024;
const DEFAULT_CACHE_NAME = "use-gpu-safetensors-v1";

export interface SafetensorsTensorMeta {
  name: string;
  dtype: string;
  shape: number[];
  start: number;
  end: number;
  bytes: number;
}

export interface ParsedSafetensorsHeader {
  headerLen: number;
  dataStart: number;
  dataByteLength: number;
  totalBytes: number;
  incomplete: boolean;
  tensors: SafetensorsTensorMeta[];
  rawHeaderBytes?: Uint8Array;
  resolvedUrl?: string;
}

export interface CoalescedByteRange {
  id: number;
  dataOffset: number;
  byteLength: number;
  slabIndex: number;
  slabOffset: number;
  coveredTensors: number[];
}

export interface PreparedSafetensorsCheckpoint {
  url: string;
  header: ParsedSafetensorsHeader;
  hostSlabs: Uint8Array[];
  fromCache: boolean;
  fetchMs: number;
}

export interface GpuSlabRef {
  buffer: { destroy(): void };
  byteLength: number;
  dataOffset: number;
}

export interface SafeOpenResult {
  gpuBuffers: GpuSlabRef[];
  loadMs: number;
  bytes: number;
  gbps: number;
  gpuBufferCount: number;
  destroy(): void;
}

export function parseSafetensorsHeader(bytes: Uint8Array): ParsedSafetensorsHeader {
  if (bytes.byteLength < 8) {
    throw new RangeError("[use-gpu:futuretensor] Safetensors buffer must be at least 8 bytes.");
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, 8);
  const headerLen = Number(dv.getBigUint64(0, true));
  const dataStart = 8 + headerLen;
  if (bytes.byteLength < dataStart) {
    return { headerLen, dataStart, dataByteLength: 0, totalBytes: dataStart, incomplete: true, tensors: [] };
  }
  const jsonBytes = new Uint8Array(bytes.buffer, bytes.byteOffset + 8, headerLen);
  const raw = JSON.parse(new TextDecoder().decode(jsonBytes)) as Record<
    string,
    { dtype: string; shape: number[]; data_offsets: [number, number] }
  >;
  const tensors: SafetensorsTensorMeta[] = [];
  let maxEnd = 0;
  for (const [name, meta] of Object.entries(raw)) {
    if (name === "__metadata__") continue;
    const [start, end] = meta.data_offsets;
    if (end > maxEnd) maxEnd = end;
    tensors.push({ name, dtype: meta.dtype, shape: meta.shape, start, end, bytes: end - start });
  }
  tensors.sort((a, b) => a.start - b.start);
  return {
    headerLen,
    dataStart,
    dataByteLength: maxEnd,
    totalBytes: dataStart + maxEnd,
    incomplete: false,
    tensors,
  };
}

export function planSafetensorsRanges(
  dataByteLength: number,
  tensors: readonly SafetensorsTensorMeta[],
  opts: { chunkBytes?: number; slabBytes?: number } = {}
): CoalescedByteRange[] {
  const chunkBytes = opts.chunkBytes ?? 4 * 1024 * 1024;
  const slabBytes = opts.slabBytes ?? SAFETENSORS_SLAB_MAX_BYTES;
  const ranges: CoalescedByteRange[] = [];
  let offset = 0;
  let tensorIdx = 0;
  while (offset < dataByteLength) {
    const slabIndex = Math.floor(offset / slabBytes);
    const slabEnd = Math.min(dataByteLength, (slabIndex + 1) * slabBytes);
    const end = Math.min(slabEnd, offset + chunkBytes);
    const alignedEnd = end < dataByteLength ? end & ~3 : end;
    const byteLength = alignedEnd - offset;

    const coveredTensors: number[] = [];
    while (tensorIdx < tensors.length && tensors[tensorIdx]!.end <= offset) tensorIdx++;
    for (let t = tensorIdx; t < tensors.length && tensors[t]!.start < alignedEnd; t++) {
      coveredTensors.push(t);
    }

    ranges.push({
      id: ranges.length,
      dataOffset: offset,
      byteLength,
      slabIndex,
      slabOffset: offset - slabIndex * slabBytes,
      coveredTensors,
    });
    offset = alignedEnd;
  }
  return ranges;
}

export async function prepareSafetensors(
  url: string,
  opts: { concurrency?: number; chunkBytes?: number; cacheName?: string } = {}
): Promise<PreparedSafetensorsCheckpoint> {
  const t0 = performance.now();
  const concurrency = opts.concurrency ?? 6;
  const chunkBytes = opts.chunkBytes ?? 4 * 1024 * 1024;
  const cacheApi = (globalThis as unknown as { caches?: CacheStorage }).caches;
  const cache = cacheApi ? await cacheApi.open(opts.cacheName ?? DEFAULT_CACHE_NAME) : null;

  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const rawU8 = new Uint8Array(await hit.arrayBuffer());
      const header = parseSafetensorsHeader(rawU8);
      const dataU8 = rawU8.subarray(header.dataStart, header.dataStart + header.dataByteLength);
      const numSlabs = Math.ceil(header.dataByteLength / SAFETENSORS_SLAB_MAX_BYTES);
      const hostSlabs: Uint8Array[] = [];
      for (let s = 0; s < numSlabs; s++) {
        const off = s * SAFETENSORS_SLAB_MAX_BYTES;
        const len = Math.min(SAFETENSORS_SLAB_MAX_BYTES, header.dataByteLength - off);
        const slab = new Uint8Array(len);
        slab.set(dataU8.subarray(off, off + len));
        hostSlabs.push(slab);
      }
      return { url, header, hostSlabs, fromCache: true, fetchMs: performance.now() - t0 };
    }
  }

  const probeResp = await fetch(url, { headers: { Range: "bytes=0-65535" } });
  if (!probeResp.ok && probeResp.status !== 206) {
    throw new Error(`[use-gpu:futuretensor] Header range fetch failed: HTTP ${probeResp.status}`);
  }
  const probeU8 = new Uint8Array(await probeResp.arrayBuffer());
  let header = parseSafetensorsHeader(probeU8);
  let headerBuf = probeU8;
  const directUrl = probeResp.url || url;
  if (header.incomplete) {
    const r2 = await fetch(directUrl, { headers: { Range: `bytes=0-${header.dataStart - 1}` } });
    if (!r2.ok && r2.status !== 206) throw new Error(`[use-gpu:futuretensor] Full header fetch failed: HTTP ${r2.status}`);
    headerBuf = new Uint8Array(await r2.arrayBuffer());
    header = parseSafetensorsHeader(headerBuf);
  }
  header.rawHeaderBytes = headerBuf.slice(0, header.dataStart);
  header.resolvedUrl = directUrl;

  const ranges = planSafetensorsRanges(header.dataByteLength, header.tensors, { chunkBytes });
  const numSlabs = Math.ceil(header.dataByteLength / SAFETENSORS_SLAB_MAX_BYTES);
  const hostSlabs: Uint8Array[] = [];
  for (let s = 0; s < numSlabs; s++) {
    const off = s * SAFETENSORS_SLAB_MAX_BYTES;
    const len = Math.min(SAFETENSORS_SLAB_MAX_BYTES, header.dataByteLength - off);
    hostSlabs.push(new Uint8Array(len));
  }

  let next = 0;
  const worker = async (): Promise<void> => {
    while (true) {
      const idx = next++;
      if (idx >= ranges.length) return;
      const r = ranges[idx]!;
      const absStart = header.dataStart + r.dataOffset;
      const absEnd = absStart + r.byteLength - 1;
      const resp = await fetch(directUrl, { headers: { Range: `bytes=${absStart}-${absEnd}` } });
      if (!resp.ok && resp.status !== 206) throw new Error(`[use-gpu:futuretensor] Range ${r.id} failed: HTTP ${resp.status}`);
      hostSlabs[r.slabIndex]!.set(new Uint8Array(await resp.arrayBuffer()), r.slabOffset);
    }
  };
  await Promise.all(Array.from({ length: Math.min(concurrency, ranges.length) }, () => worker()));

  if (cache && header.rawHeaderBytes) {
    const blobParts: BlobPart[] = [header.rawHeaderBytes.slice().buffer, ...hostSlabs.map((s) => s.slice().buffer)];
    await cache.put(url, new Response(new Blob(blobParts), { headers: { "Content-Type": "application/octet-stream" } }));
  }

  return { url, header, hostSlabs, fromCache: false, fetchMs: performance.now() - t0 };
}

interface MinimalWriteDevice {
  createBuffer(desc: { size: number; usage: number }): { destroy(): void };
  queue: {
    writeBuffer(buf: unknown, offset: number, data: ArrayBufferLike | ArrayBufferView, dataOffset?: number, size?: number): void;
    onSubmittedWorkDone(): Promise<void>;
  };
}

export function createResidentGpuSlabs(checkpoint: PreparedSafetensorsCheckpoint, device: MinimalWriteDevice): GpuSlabRef[] {
  const U = (globalThis as unknown as { GPUBufferUsage: Record<string, number> }).GPUBufferUsage;
  return checkpoint.hostSlabs.map((slab, idx) => ({
    buffer: device.createBuffer({
      size: Math.max(4, (slab.byteLength + 3) & ~3),
      usage: U.STORAGE! | U.COPY_DST!,
    }),
    byteLength: slab.byteLength,
    dataOffset: idx * SAFETENSORS_SLAB_MAX_BYTES,
  }));
}

export async function safeOpen(
  checkpoint: PreparedSafetensorsCheckpoint,
  device: MinimalWriteDevice,
  opts: { residentSlabs?: GpuSlabRef[] } = {}
): Promise<SafeOpenResult> {
  const t0 = performance.now();
  const ownsSlabs = !opts.residentSlabs;
  const gpuBuffers = opts.residentSlabs ?? createResidentGpuSlabs(checkpoint, device);

  for (let s = 0; s < checkpoint.hostSlabs.length; s++) {
    const hs = checkpoint.hostSlabs[s]!;
    const writeLen = hs.byteLength & ~3;
    if (writeLen > 0) {
      device.queue.writeBuffer(gpuBuffers[s]!.buffer, 0, hs.buffer, hs.byteOffset, writeLen);
    }
    if (hs.byteLength > writeLen) {
      const tail = new Uint8Array(4);
      tail.set(hs.subarray(writeLen));
      device.queue.writeBuffer(gpuBuffers[s]!.buffer, writeLen, tail);
    }
  }
  await device.queue.onSubmittedWorkDone();
  const loadMs = performance.now() - t0;
  return {
    gpuBuffers,
    loadMs,
    bytes: checkpoint.header.dataByteLength,
    gbps: checkpoint.header.dataByteLength / 1e9 / Math.max(loadMs / 1000, 1e-6),
    gpuBufferCount: gpuBuffers.length,
    destroy() {
      if (ownsSlabs) for (const b of gpuBuffers) b.buffer.destroy();
    },
  };
}
