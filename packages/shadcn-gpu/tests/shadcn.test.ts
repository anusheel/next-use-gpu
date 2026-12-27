import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import * as ShadcnGpu from "../src/index.js";
import {
  SHADCN_GPU_REGISTRY,
  SHADCN_KERNEL_NAMES,
  encodeCommandQuery,
  getCompiledShadcnKernels,
  jsReferenceKernels,
} from "../src/index.js";

describe("shadcn-gpu 68-component library", () => {
  it("registers all 68 unique components (13 accelerated, 55 DOM) and exports every one", () => {
    expect(SHADCN_GPU_REGISTRY).toHaveLength(68);
    const names = new Set(SHADCN_GPU_REGISTRY.map((entry) => entry.name));
    expect(names.size).toBe(68);

    const accelerated = SHADCN_GPU_REGISTRY.filter((e) => e.target !== "dom");
    const domOnly = SHADCN_GPU_REGISTRY.filter((e) => e.target === "dom");
    expect(accelerated).toHaveLength(13);
    expect(domOnly).toHaveLength(55);

    const exportedRecord = ShadcnGpu as unknown as Record<string, unknown>;
    for (const entry of SHADCN_GPU_REGISTRY) {
      const comp = exportedRecord[entry.name];
      expect(comp, `Missing export for component '${entry.name}'`).toBeDefined();
      const isCallableOrForwardRef =
        typeof comp === "function" || (typeof comp === "object" && comp !== null && "$$typeof" in comp);
      expect(isCallableOrForwardRef, `Export '${entry.name}' is not a valid React component`).toBe(true);
      if (entry.target === "dom") {
        expect(entry.kernelName).toBeNull();
      } else {
        expect(SHADCN_KERNEL_NAMES).toContain(entry.kernelName);
      }
    }
  });

  it("renders all 68 registered components deterministically via React SSR", () => {
    const exportedRecord = ShadcnGpu as unknown as Record<string, React.ComponentType<Record<string, unknown>>>;
    for (const entry of SHADCN_GPU_REGISTRY) {
      const Comp = exportedRecord[entry.name]!;
      const html1 = renderToStaticMarkup(React.createElement(Comp));
      const html2 = renderToStaticMarkup(React.createElement(Comp));
      expect(typeof html1).toBe("string");
      expect(html1, `SSR markup for '${entry.name}' must be deterministic`).toBe(html2);
    }
  });

  it("compiles all 8 kernels to valid Wasm and WGSL and classifies auto targets accurately", () => {
    const { kernels, kernelsByName, decisions } = getCompiledShadcnKernels();
    expect(kernels).toHaveLength(8);
    expect(decisions).toHaveLength(9);

    for (const k of kernels) {
      expect(WebAssembly.validate(k.wasm.bytes)).toBe(true);
    }

    // GPU and auto-GPU kernels emit valid WGSL
    for (const gpuName of [
      "stepFinancialBlotter",
      "filterBlotterMask",
      "rasterizeChartPoints",
      "aggregateCalendarHeatmap",
      "stepWaveSobel2D",
    ] as const) {
      const art = kernelsByName[gpuName];
      expect(art.wgsl).not.toBeNull();
      expect(art.wgsl!.wgsl).toContain("@compute @workgroup_size");
      expect(art.wgsl!.wgsl).toContain("fn main(");
    }

    // 2D nested loop kernel uses a 16x16 workgroup
    expect(kernelsByName.stepWaveSobel2D.ir.dispatch.kind).toBe("2d");
    expect(kernelsByName.stepWaveSobel2D.wgsl!.wgsl).toContain("@workgroup_size(16, 16, 1)");

    // 16-float scratch buffer on computeBlotterVwap
    expect(kernelsByName.computeBlotterVwap.wasm.scratchBytes).toBe(64);
    expect(
      kernelsByName.computeBlotterVwap.ir.escapes.some((e) => e.name === "acc" && e.kind === "frame_arena")
    ).toBe(true);

    // Automatic target selection classifications
    const decisionByName = new Map(decisions.map((d) => [d.functionName, d]));
    expect(decisionByName.get("formatTinyBadgeCount")).toMatchObject({ target: "dom", origin: "auto" });
    expect(decisionByName.get("aggregateCalendarHeatmap")).toMatchObject({ target: "gpu", origin: "auto" });
    expect(decisionByName.get("computeScrollOffsets")).toMatchObject({ target: "wasm", origin: "auto" });
  });

  it("runs 1M-row table kernels (update, filter, weighted average) with JS parity and no lock contention", () => {
    const { kernelsByName, wasmRuntime } = getCompiledShadcnKernels();
    const rows = 1_000_000;

    const pricesWasm = new Float32Array(rows);
    const deltasWasm = new Float32Array(rows);
    const pricesJs = new Float32Array(rows);
    const deltasJs = new Float32Array(rows);
    const beta = new Float32Array(rows);
    const qty = new Float32Array(rows);

    for (let i = 0; i < rows; i++) {
      const p = 25 + (i % 500) * 1.25;
      pricesWasm[i] = p;
      pricesJs[i] = p;
      beta[i] = 0.5 + (i % 20) * 0.08;
      qty[i] = 10 + (i % 50);
    }

    const stepRes = wasmRuntime.run(kernelsByName.stepFinancialBlotter, [pricesWasm, deltasWasm, beta, rows, 1.25]);
    jsReferenceKernels.stepFinancialBlotter(pricesJs, deltasJs, beta, rows, 1.25);

    expect(stepRes.arenaStats.lockAcquisitions).toBe(0);
    expect(stepRes.slabStats.lockAcquisitions).toBe(0);

    // Sample parity across 1M rows
    for (let i = 0; i < rows; i += 997) {
      expect(Math.abs(pricesWasm[i]! - pricesJs[i]!)).toBeLessThan(1e-2);
      expect(Math.abs(deltasWasm[i]! - deltasJs[i]!)).toBeLessThan(1e-3);
    }

    // 1M-row filter mask parity
    const maskWasm = new Uint32Array(rows);
    const maskJs = new Uint32Array(rows);
    wasmRuntime.run(kernelsByName.filterBlotterMask, [pricesWasm, deltasWasm, maskWasm, rows, 200.0, 1]);
    jsReferenceKernels.filterBlotterMask(pricesWasm, deltasWasm, maskJs, rows, 200.0, 1);
    for (let i = 0; i < rows; i += 1009) {
      expect(maskWasm[i]).toBe(maskJs[i]);
    }

    // 1M-row weighted average using reusable 64-byte scratch space
    const vwapRes = wasmRuntime.run(kernelsByName.computeBlotterVwap, [pricesWasm, qty, rows]);
    const vwapJs = jsReferenceKernels.computeBlotterVwap(pricesWasm, qty, rows);
    expect(vwapRes.arenaStats.lockAcquisitions).toBe(0);
    expect(vwapRes.arenaStats.usedBytes).toBe(0);
    expect(vwapRes.arenaStats.peakBytes).toBeGreaterThanOrEqual(64);
    expect(Math.abs(vwapRes.returnValue - vwapJs)).toBeLessThan(1e-2);
  });

  it("runs 250K-item fuzzy command search with exact match count and score parity", () => {
    const { kernelsByName, wasmRuntime } = getCompiledShadcnKernels();
    const items = 250_000;
    const charMasks = new Uint32Array(items);
    const prefixHashes = new Uint32Array(items);
    const scoresWasm = new Int32Array(items);
    const scoresJs = new Int32Array(items);

    const vocab = ["deploy gpu shader", "open order table", "format badge", "debug trace", "calendar heatmap"];
    for (let i = 0; i < items; i++) {
      const enc = encodeCommandQuery(vocab[i % vocab.length]!);
      charMasks[i] = enc.charMask | (1 << (i % 26));
      prefixHashes[i] = enc.prefixHash;
    }

    const q = encodeCommandQuery("deploy");
    const wasmRes = wasmRuntime.run(kernelsByName.scoreFuzzyCommand, [
      charMasks,
      prefixHashes,
      scoresWasm,
      items,
      q.charMask,
      q.prefixHash,
    ]);
    const jsMatches = jsReferenceKernels.scoreFuzzyCommand(
      charMasks,
      prefixHashes,
      scoresJs,
      items,
      q.charMask,
      q.prefixHash
    );

    expect(wasmRes.returnValue).toBe(jsMatches);
    expect(wasmRes.returnValue).toBeGreaterThan(0);
    for (let i = 0; i < items; i += 257) {
      expect(scoresWasm[i]).toBe(scoresJs[i]);
    }
  });

  it("matches JS reference output for chart, calendar heatmap, scroll offsets, and 2D wave filter", () => {
    const { kernelsByName, wasmRuntime } = getCompiledShadcnKernels();

    // 100K-point chart waveform
    const pts = 100_000;
    const yWasm = new Float32Array(pts);
    const yJs = new Float32Array(pts);
    wasmRuntime.run(kernelsByName.rasterizeChartPoints, [yWasm, pts, 0.75, 0.015, 1.2]);
    jsReferenceKernels.rasterizeChartPoints(yJs, pts, 0.75, 0.015, 1.2);
    for (let i = 0; i < pts; i += 503) {
      expect(Math.abs(yWasm[i]! - yJs[i]!)).toBeLessThan(1e-4);
    }

    // Calendar heatmap (auto-gpu)
    const days = 365;
    const hits = Uint32Array.from({ length: days }, (_, i) => (i * 13) % 100);
    const intWasm = new Float32Array(days);
    const intJs = new Float32Array(days);
    wasmRuntime.run(kernelsByName.aggregateCalendarHeatmap, [hits, intWasm, days, 100.0]);
    jsReferenceKernels.aggregateCalendarHeatmap(hits, intJs, days, 100.0);
    for (let i = 0; i < days; i++) {
      expect(Math.abs(intWasm[i]! - intJs[i]!)).toBeLessThan(1e-5);
    }

    // Scroll offsets prefix sum (auto-wasm)
    const rows = 50_000;
    const heights = Float32Array.from({ length: rows }, (_, i) => 32 + (i % 5) * 8);
    const offWasm = new Float32Array(rows);
    const offJs = new Float32Array(rows);
    const totWasm = wasmRuntime.run(kernelsByName.computeScrollOffsets, [heights, offWasm, rows]).returnValue;
    const totJs = jsReferenceKernels.computeScrollOffsets(heights, offJs, rows);
    expect(Math.abs(totWasm - totJs)).toBeLessThan(1e-2);
    for (let i = 0; i < rows; i += 499) {
      expect(Math.abs(offWasm[i]! - offJs[i]!)).toBeLessThan(1e-2);
    }

    // 2D wave edge-filter RGBA
    const w = 64;
    const h = 64;
    const rgbaWasm = new Uint32Array(w * h);
    const rgbaJs = new Uint32Array(w * h);
    wasmRuntime.run(kernelsByName.stepWaveSobel2D, [rgbaWasm, w, h, 1.5, 2.0]);
    jsReferenceKernels.stepWaveSobel2D(rgbaJs, w, h, 1.5, 2.0);
    for (let i = 0; i < w * h; i++) {
      // Allow +-1 channel LSB due to libm sin/cos vs JS f64->f32 rounding
      const a = rgbaWasm[i]!;
      const b = rgbaJs[i]!;
      expect(Math.abs((a & 0xff) - (b & 0xff))).toBeLessThanOrEqual(1);
      expect(Math.abs(((a >>> 8) & 0xff) - ((b >>> 8) & 0xff))).toBeLessThanOrEqual(1);
      expect(Math.abs(((a >>> 16) & 0xff) - ((b >>> 16) & 0xff))).toBeLessThanOrEqual(1);
      expect((a >>> 24) & 0xff).toBe(255);
    }

    // Small scalar helper stays in plain JS
    expect(jsReferenceKernels.formatTinyBadgeCount(142)).toBe(99);
    expect(jsReferenceKernels.formatTinyBadgeCount(-4)).toBe(0);
  });

  it("InputOTP preserves positional slots when clearing a non-trailing digit", () => {
    const cleared = ShadcnGpu.updateOtpSlot("123456", 6, 2, "");
    expect(cleared).toBe("12 456");

    const html = renderToStaticMarkup(
      React.createElement(ShadcnGpu.InputOTP, { maxLength: 6, value: cleared })
    );
    const renderedSlots = Array.from(
      html.matchAll(/aria-label="Digit (\d+)"[^>]*value="([^"]*)"/g),
      (m) => [Number(m[1]), m[2]]
    );
    expect(renderedSlots).toEqual([
      [1, "1"],
      [2, "2"],
      [3, ""],
      [4, "4"],
      [5, "5"],
      [6, "6"],
    ]);

    expect(ShadcnGpu.updateOtpSlot(cleared, 6, 2, "9")).toBe("129456");
    expect(ShadcnGpu.updateOtpSlot("123456", 6, 5, "")).toBe("12345");
  });

  it("Trace handles 250,000 spans without Math.max spread RangeError", () => {
    const spans = Array.from({ length: 250_000 }, (_, i) => ({
      id: `s-${i}`,
      name: `span-${i}`,
      durationMs: (i % 100) * 0.25 + 0.1,
    }));
    const html = renderToStaticMarkup(React.createElement(ShadcnGpu.Trace, { spans, viewportHeight: 160 }));
    expect(html).toContain("250,000 items");
    expect(html).toContain("span-0");
  });

  it("Resizable preserves total sum and untouched third pane on 3+ pane layouts", () => {
    const base = [30, 30, 40];
    const expanded = ShadcnGpu.resizePanePair(base, 0, 5);
    expect(expanded).toEqual([35, 25, 40]);
    expect(expanded.reduce((a, b) => a + b, 0)).toBe(100);
    expect(expanded[2]).toBe(40);

    const shrunk = ShadcnGpu.resizePanePair(base, 0, -10);
    expect(shrunk).toEqual([20, 40, 40]);
    expect(shrunk.reduce((a, b) => a + b, 0)).toBe(100);
    expect(shrunk[2]).toBe(40);

    const secondDivider = ShadcnGpu.resizePanePair(base, 1, 5);
    expect(secondDivider).toEqual([30, 35, 35]);
    expect(secondDivider.reduce((a, b) => a + b, 0)).toBe(100);

    const html = renderToStaticMarkup(
      React.createElement(ShadcnGpu.Resizable, { initialSizes: base })
    );
    expect(html).toContain("width:30.0%");
    expect(html).toContain("width:40.0%");
  });

  it("ScrollArea uses a stable module-level default heights array and renders deterministically", () => {
    expect(ShadcnGpu.DEFAULT_SCROLL_HEIGHTS.length).toBeGreaterThan(0);
    const html1 = renderToStaticMarkup(React.createElement(ShadcnGpu.ScrollArea));
    const html2 = renderToStaticMarkup(React.createElement(ShadcnGpu.ScrollArea));
    expect(html1).toBe(html2);
    expect(html1).toContain(`${ShadcnGpu.DEFAULT_SCROLL_HEIGHTS.length} items`);
  });

  it("composeEventHandlers preserves user onClick and respects defaultPrevented", () => {
    const calls: string[] = [];
    const composed = ShadcnGpu.composeEventHandlers(
      (e: { defaultPrevented: boolean }) => {
        calls.push("user");
        void e;
      },
      () => {
        calls.push("internal");
      }
    );
    composed({ defaultPrevented: false });
    expect(calls).toEqual(["user", "internal"]);

    const preventedCalls: string[] = [];
    const prevented = ShadcnGpu.composeEventHandlers(
      (e: { defaultPrevented: boolean }) => {
        preventedCalls.push("user");
        e.defaultPrevented = true;
      },
      () => {
        preventedCalls.push("internal");
      }
    );
    prevented({ defaultPrevented: false });
    expect(preventedCalls).toEqual(["user"]);
  });

  it("formats numeric labels deterministically with en-US locale and hides TooltipContent when closed", () => {
    const dtHtml = renderToStaticMarkup(React.createElement(ShadcnGpu.DataTable, { rowCount: 4096 }));
    expect(dtHtml).toContain("4,096 rows");
    const chartHtml = renderToStaticMarkup(React.createElement(ShadcnGpu.Chart, { points: 2048 }));
    expect(chartHtml).toContain("2,048 pts");

    const tooltipHtml = renderToStaticMarkup(
      React.createElement(
        ShadcnGpu.Tooltip,
        null,
        React.createElement(ShadcnGpu.TooltipTrigger, null, "Hover me"),
        React.createElement(ShadcnGpu.TooltipContent, null, "Hidden until hover")
      )
    );
    expect(tooltipHtml).toContain("Hover me");
    expect(tooltipHtml).not.toContain("Hidden until hover");

    // Multiple Combobox instances generate distinct aria-controls listbox IDs
    const comboPairHtml = renderToStaticMarkup(
      React.createElement(
        "div",
        null,
        React.createElement(ShadcnGpu.Combobox),
        React.createElement(ShadcnGpu.Combobox)
      )
    );
    const controlsIds = Array.from(comboPairHtml.matchAll(/aria-controls="([^"]+)"/g), (m) => m[1]);
    expect(controlsIds).toHaveLength(2);
    expect(controlsIds[0]).not.toBe(controlsIds[1]);
  });

  it("exports v0.2.0 look-ahead hook and Auto-SoA / PGO-Alloc primitives", () => {
    expect(typeof ShadcnGpu.useGpuLookAhead).toBe("function");
    expect(typeof ShadcnGpu.AutoSoATable).toBe("function");
    expect(typeof ShadcnGpu.PgoScratchSlab).toBe("function");
    expect(typeof ShadcnGpu.SpeculativeLookAhead).toBe("function");
    expect(typeof ShadcnGpu.WebGpuRankEngine).toBe("function");
    expect(typeof ShadcnGpu.rankFilterSoA).toBe("function");

    const table = ShadcnGpu.AutoSoATable.synthetic(1024);
    const res = ShadcnGpu.rankFilterSoA(table, { category: 3, weight: 1.35, topK: 10 });
    expect(res.mallocs).toBe(0);
    expect(res.topCount).toBeGreaterThan(0);
  });
});
