import { describe, expect, it } from "vitest";
import {
  AutoSoATable,
  CACHE_LINE_BYTES,
  NATIVE_BACKENDS,
  PgoScratchSlab,
  SpeculativeLookAhead,
  USE_GPU_V2_WGSL,
  WebGpuRankEngine,
  compileKernelBundle,
  emitCuda,
  emitVulkanGlsl,
  packRowFlags,
  parseSafetensorsHeader,
  planSafetensorsRanges,
  rankFilterSoA,
  scoreSoARow,
} from "../src/index.js";

describe("next-use-gpu v0.2.0 primitives", () => {
  it("packs AoS objects into 128B-aligned AutoSoATable columns (16 B/row)", () => {
    const rows = Array.from({ length: 137 }, (_, i) => ({
      id: 1000 + i,
      price: 25.5 + i * 0.75,
      delta: ((i % 9) - 4) * 0.05,
      active: i % 3 !== 0,
      category: i % 8,
    }));

    const table = AutoSoATable.fromObjects(rows, (r) => r);
    expect(table.rowCount).toBe(137);
    expect(table.rowBytes).toBe(16);
    expect(table.alignmentBytes).toBe(CACHE_LINE_BYTES);
    expect(table.price.byteOffset % CACHE_LINE_BYTES).toBe(0);
    expect(table.delta.byteOffset % CACHE_LINE_BYTES).toBe(0);
    expect(table.flags.byteOffset % CACHE_LINE_BYTES).toBe(0);
    expect(table.id.byteOffset % CACHE_LINE_BYTES).toBe(0);

    for (let i = 0; i < rows.length; i++) {
      expect(table.id[i]).toBe(rows[i]!.id);
      expect(table.price[i]).toBe(Math.fround(rows[i]!.price));
      expect(table.delta[i]).toBe(Math.fround(rows[i]!.delta));
      expect(table.flags[i]).toBe(packRowFlags(rows[i]!.active, rows[i]!.category));
    }
  });

  it("reuses PgoScratchSlab with 128B alignment, O(1) reset/discard, and 0 OS mallocs", () => {
    const slab = new PgoScratchSlab(4096);
    const a = slab.allocFloat32(16);
    const b = slab.allocUint32(16);
    expect(a.byteOffset).toBe(0);
    expect(b.byteOffset).toBe(CACHE_LINE_BYTES);
    expect(slab.stats().usedBytes).toBe(256);
    expect(slab.stats().osMallocs).toBe(0);

    slab.reset();
    expect(slab.stats().usedBytes).toBe(0);
    expect(slab.stats().resetCount).toBe(1);

    const c = slab.allocInt32(8);
    expect(c.byteOffset).toBe(0);
    slab.discard();
    expect(slab.stats().discardCount).toBe(1);
    expect(slab.stats().usedBytes).toBe(0);

    expect(() => slab.allocFloat32(2000)).toThrow(/overflow/i);
  });

  it("matches naive JS AoS filter+sort bit-for-bit on rankFilterSoA (single and multi-pass)", () => {
    const N = 20_000;
    const table = AutoSoATable.synthetic(N);
    const category = 3;
    const weight = 1.35;
    const topK = 25;

    // Naive AoS reference
    const naive: Array<{ id: number; score: number }> = [];
    for (let i = 0; i < N; i++) {
      const fl = table.flags[i]!;
      if ((fl & 1) !== 0 && ((fl >>> 1) & 0xf) === category) {
        naive.push({ id: table.id[i]!, score: scoreSoARow(table.price[i]!, table.delta[i]!, weight) });
      }
    }
    naive.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.id - b.id));

    const slab = new PgoScratchSlab(65536);
    const res = rankFilterSoA(table, { category, weight, topK }, slab);
    expect(res.mallocs).toBe(0);
    expect(res.passes).toBe(1);
    expect(res.matches).toBe(naive.length);
    expect(res.topCount).toBe(topK);
    for (let k = 0; k < topK; k++) {
      expect(res.topIds[k]).toBe(naive[k]!.id);
      expect(res.topScores[k]).toBe(naive[k]!.score);
    }

    // Multi-pass paging (3x resident rows = 60,000 logical rows)
    const multi = rankFilterSoA(table, { category, weight, topK, logicalRows: N * 3 }, slab);
    expect(multi.passes).toBe(3);
    expect(multi.matches).toBe(naive.length * 3);
    expect(multi.topScores[0]).toBe(naive[0]!.score);
  });

  it("handles warm hit, cold miss, and O(1) cancel in SpeculativeLookAhead", () => {
    const slab = new PgoScratchSlab(4096);
    const lookAhead = new SpeculativeLookAhead<string, number>(slab);

    expect(lookAhead.isWarm("tab-charts")).toBe(false);
    lookAhead.prefetch("tab-charts", () => {
      const scratch = slab.allocFloat32(4);
      scratch[0] = 42;
      return scratch[0]!;
    });
    expect(lookAhead.isWarm("tab-charts")).toBe(true);

    const hit = lookAhead.commit("tab-charts", () => -1);
    expect(hit.hit).toBe(true);
    expect(hit.value).toBe(42);
    expect(lookAhead.stats().hits).toBe(1);
    expect(lookAhead.stats().misses).toBe(0);

    // Prefetch then cancel -> O(1) discard on slab
    lookAhead.prefetch("tab-calendar", () => {
      slab.allocUint32(8);
      return 7;
    });
    expect(lookAhead.cancel("tab-calendar")).toBe(true);
    expect(slab.stats().usedBytes).toBe(0);
    expect(slab.stats().discardCount).toBe(1);
    expect(lookAhead.stats().discards).toBe(1);

    // Cold commit -> miss computes directly
    const miss = lookAhead.commit("tab-cmd", () => 99);
    expect(miss.hit).toBe(false);
    expect(miss.value).toBe(99);
    expect(lookAhead.stats().misses).toBe(1);
  });

  it("falls back cleanly to cpu-soa in Node on WebGpuRankEngine and exports valid WGSL", async () => {
    expect(USE_GPU_V2_WGSL).toContain("@workgroup_size(256)");
    expect(USE_GPU_V2_WGSL).toContain("fn gpu_filter_score_blocks");

    const table = AutoSoATable.synthetic(5_000);
    const engine = new WebGpuRankEngine();
    const backend = await engine.init(table);
    expect(backend).toBe("cpu-soa");
    expect(engine.backend).toBe("cpu-soa");

    const res = await engine.run({ category: 3, weight: 1.35, topK: 10 });
    const direct = rankFilterSoA(table, { category: 3, weight: 1.35, topK: 10 });
    expect(res.matches).toBe(direct.matches);
    expect(Array.from(res.topIds)).toEqual(Array.from(direct.topIds));
    engine.destroy();
  });

  it("compiles 1D and 2D 'use gpu' kernels to NVIDIA CUDA C++ and Vulkan GLSL 450", () => {
    const src = `
      export function shockPrices(prices: Float32Array, beta: Float32Array, rows: i32, tick: f32): void {
        "use gpu";
        for (let i = 0; i < rows; i++) {
          const shock = Math.sin(f32(i) * 0.017 + tick) * 0.008 * beta[i];
          prices[i] = clamp(prices[i] * (1.0 + shock), 1.0, 2500.0);
        }
      }
      export function blur2d(src: Float32Array, dst: Float32Array, w: i32, h: i32): void {
        "use gpu";
        for (let y = 0; y < h; y++) {
          for (let x = 0; x < w; x++) {
            const idx = y * w + x;
            dst[idx] = src[idx] * 0.5;
          }
        }
      }
      export function sumSeq(arr: Float32Array, n: i32): f32 {
        "use wasm";
        let acc: f32 = 0.0;
        for (let i = 0; i < n; i++) { acc += arr[i]; }
        return acc;
      }
    `;

    const bundle = compileKernelBundle(src, "bench.gpu.ts", { auto: false });
    expect(bundle.kernels).toHaveLength(3);

    const k1d = bundle.kernels[0]!;
    expect(k1d.cuda).not.toBeNull();
    expect(k1d.vulkan).not.toBeNull();
    expect(k1d.cuda!.cuda).toContain('extern "C" __global__ void __launch_bounds__(256) shockPrices(');
    expect(k1d.cuda!.cuda).toContain("float* __restrict__ buf_prices");
    expect(k1d.cuda!.cuda).toContain("const float* __restrict__ buf_beta");
    expect(k1d.cuda!.cuda).toContain("sinf(");
    expect(k1d.cuda!.cuda).toContain("ug_clamp_f32(");

    expect(k1d.vulkan!.glsl).toContain("#version 450");
    expect(k1d.vulkan!.glsl).toContain("layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;");
    expect(k1d.vulkan!.glsl).toContain("layout(std430, set = 0, binding = 0) buffer Block_0");
    expect(k1d.vulkan!.glsl).toContain("layout(std430, set = 0, binding = 1) readonly buffer Block_1");
    expect(k1d.vulkan!.glsl).toContain("layout(push_constant) uniform PushConstants");
    expect(k1d.vulkan!.glsl).toContain("gl_GlobalInvocationID.x");

    const k2d = bundle.kernels[1]!;
    expect(k2d.cuda!.blockSize).toEqual([16, 16, 1]);
    expect(k2d.cuda!.cuda).toContain("blockIdx.y * blockDim.y + threadIdx.y");
    expect(k2d.vulkan!.workgroupSize).toEqual([16, 16, 1]);
    expect(k2d.vulkan!.glsl).toContain("gl_GlobalInvocationID.y");

    const kSeq = bundle.kernels[2]!;
    expect(kSeq.cuda).toBeNull();
    expect(kSeq.vulkan).toBeNull();
    expect(() => emitCuda(kSeq.ir)).toThrow(/sequential/i);
    expect(() => emitVulkanGlsl(kSeq.ir)).toThrow(/sequential/i);

    expect(NATIVE_BACKENDS.map((b) => b.id)).toEqual(["webgpu", "wasm-simd", "metal", "cuda", "vulkan"]);
  });

  it("parses .safetensors headers and plans aligned coalesced GPU slab ranges", () => {
    const meta = JSON.stringify({
      __metadata__: { format: "pt" },
      "b.weight": { dtype: "F32", shape: [256], data_offsets: [1024, 2048] },
      "a.weight": { dtype: "F32", shape: [256], data_offsets: [0, 1024] },
    });
    const jsonBytes = new TextEncoder().encode(meta);
    const buf = new Uint8Array(8 + jsonBytes.byteLength);
    new DataView(buf.buffer).setBigUint64(0, BigInt(jsonBytes.byteLength), true);
    buf.set(jsonBytes, 8);

    const parsed = parseSafetensorsHeader(buf);
    expect(parsed.incomplete).toBe(false);
    expect(parsed.dataByteLength).toBe(2048);
    expect(parsed.tensors.map((t) => t.name)).toEqual(["a.weight", "b.weight"]);

    const ranges = planSafetensorsRanges(parsed.dataByteLength, parsed.tensors, { chunkBytes: 1024, slabBytes: 2048 });
    expect(ranges).toHaveLength(2);
    expect(ranges[0]!.coveredTensors).toEqual([0]);
    expect(ranges[1]!.coveredTensors).toEqual([1]);
  });
});
