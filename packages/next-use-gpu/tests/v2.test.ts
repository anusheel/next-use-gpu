import { describe, expect, it } from "vitest";
import {
  AutoSoATable,
  CACHE_LINE_BYTES,
  PgoScratchSlab,
  SpeculativeLookAhead,
  USE_GPU_V2_WGSL,
  WebGpuRankEngine,
  packRowFlags,
  rankFilterSoA,
  scoreSoARow,
} from "../src/v2.js";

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
});
