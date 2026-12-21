"use client";

import * as React from "react";
import type { KernelArg } from "next-use-gpu";
import { useControllableState, useHydrated } from "../hooks.js";
import { encodeCommandQuery, getCompiledShadcnKernels, type ShadcnKernelName } from "../kernels.js";
import { cn } from "../utils.js";
import { Badge, Button, Input } from "./primitives.js";

function runKernel(name: ShadcnKernelName, args: KernelArg[]) {
  const { wasmRuntime, kernelsByName } = getCompiledShadcnKernels();
  return wasmRuntime.run(kernelsByName[name], args);
}

function formatMs(ms: number, hydrated: boolean): string {
  return hydrated ? `${ms.toFixed(2)}ms` : "--";
}

function useScrollOffsets(values: readonly number[]) {
  return React.useMemo(() => {
    const heights = Float32Array.from(values);
    const offsets = new Float32Array(heights.length);
    const res = runKernel("computeScrollOffsets", [heights, offsets, heights.length]);
    return { heights, offsets, totalHeight: res.returnValue, elapsedMs: res.elapsedMs };
  }, [values]);
}

function useFuzzyListbox<T>(items: readonly T[], getLabel: (item: T) => string, maxResults: number) {
  const listboxId = React.useId();
  const [query, setQuery] = React.useState("");
  const [activeIdx, setActiveIdx] = React.useState(0);

  const indexed = React.useMemo(() => {
    const n = items.length;
    const charMasks = new Uint32Array(n);
    const prefixHashes = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      const enc = encodeCommandQuery(getLabel(items[i]!));
      charMasks[i] = enc.charMask;
      prefixHashes[i] = enc.prefixHash;
    }
    return { charMasks, prefixHashes };
  }, [getLabel, items]);

  const ranked = React.useMemo(() => {
    const scores = new Int32Array(items.length);
    const { charMask, prefixHash } = encodeCommandQuery(query);
    const res = runKernel("scoreFuzzyCommand", [indexed.charMasks, indexed.prefixHashes, scores, items.length, charMask, prefixHash]);
    const top: Array<{ item: T; score: number }> = [];
    for (let i = 0; i < items.length; i++) {
      const sc = scores[i] ?? 0;
      if (sc <= 0) continue;
      if (top.length < maxResults) {
        top.push({ item: items[i]!, score: sc });
        top.sort((a, b) => b.score - a.score);
      } else {
        const tail = top[top.length - 1];
        if (tail && sc > tail.score) {
          top[top.length - 1] = { item: items[i]!, score: sc };
          top.sort((a, b) => b.score - a.score);
        }
      }
    }
    return { matches: res.returnValue, top, elapsedMs: res.elapsedMs };
  }, [indexed, items, maxResults, query]);

  const safeIdx = ranked.top.length > 0 ? Math.min(activeIdx, ranked.top.length - 1) : -1;
  const activeOptionId = safeIdx >= 0 ? `${listboxId}-opt-${safeIdx}` : undefined;
  const stepActive = (dir: 1 | -1) => {
    if (ranked.top.length > 0) setActiveIdx((prev) => (prev + dir + ranked.top.length) % ranked.top.length);
  };
  const updateQuery = (next: string) => { setQuery(next); setActiveIdx(0); };

  return { listboxId, query, updateQuery, ranked, safeIdx, setActiveIdx, activeOptionId, stepActive };
}

// --- 1. DataTable ---

export interface DataTableProps { rowCount?: number; initialTick?: number; visibleRows?: number; className?: string; }

export function DataTable({ rowCount = 4096, initialTick = 0, visibleRows = 12, className }: DataTableProps) {
  const hydrated = useHydrated();
  const [tick, setTick] = React.useState(initialTick);
  const [minPrice, setMinPrice] = React.useState(0);
  const [onlyGainers, setOnlyGainers] = React.useState(false);

  const base = React.useMemo(() => {
    const initialPrices = new Float32Array(rowCount);
    const beta = new Float32Array(rowCount);
    const qty = new Float32Array(rowCount);
    for (let i = 0; i < rowCount; i++) {
      initialPrices[i] = 40 + (i % 460) * 1.15;
      beta[i] = 0.6 + (i % 15) * 0.1;
      qty[i] = 10 + (i % 90);
    }
    return { initialPrices, beta, qty };
  }, [rowCount]);

  // Runs only when data size or simulation tick changes, never on filter edits.
  const sim = React.useMemo(() => {
    const prices = new Float32Array(base.initialPrices);
    const deltas = new Float32Array(rowCount);
    const stepRes = runKernel("stepFinancialBlotter", [prices, deltas, base.beta, rowCount, tick * 0.25]);
    const vwapRes = runKernel("computeBlotterVwap", [prices, base.qty, rowCount]);
    return { prices, deltas, vwap: vwapRes.returnValue, elapsedMs: stepRes.elapsedMs + vwapRes.elapsedMs };
  }, [base, rowCount, tick]);

  const filtered = React.useMemo(() => {
    const mask = new Uint32Array(rowCount);
    const filterRes = runKernel("filterBlotterMask", [sim.prices, sim.deltas, mask, rowCount, minPrice, onlyGainers ? 1 : 0]);
    const rows: Array<{ id: number; price: number; delta: number; qty: number }> = [];
    let matched = 0;
    for (let i = 0; i < rowCount; i++) {
      if (mask[i] === 1) {
        matched += 1;
        if (rows.length < visibleRows) rows.push({ id: i, price: sim.prices[i] ?? 0, delta: sim.deltas[i] ?? 0, qty: base.qty[i] ?? 0 });
      }
    }
    return { rows, matched, elapsedMs: filterRes.elapsedMs };
  }, [base.qty, minPrice, onlyGainers, rowCount, sim, visibleRows]);

  return (
    <div className={cn("rounded-xl border border-[#E5E5E5] bg-[#FFFFFF] p-4", className)}>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Badge variant="gpu">use gpu + wasm</Badge>
          <span className="font-mono text-xs text-[#6E6E80]">
            {filtered.matched.toLocaleString("en-US")} / {rowCount.toLocaleString("en-US")} rows · VWAP ${sim.vwap.toFixed(2)} · {formatMs(sim.elapsedMs + filtered.elapsedMs, hydrated)}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <Input type="number" aria-label="Minimum price" value={minPrice} onChange={(e) => setMinPrice(Number(e.target.value) || 0)} className="h-8 w-24 text-xs" />
          <Button size="sm" variant={onlyGainers ? "accent" : "outline"} onClick={() => setOnlyGainers((v) => !v)}>Gainers</Button>
          <Button size="sm" onClick={() => setTick((t) => t + 1)}>Step Tick</Button>
        </div>
      </div>
      <div className="overflow-auto rounded-lg border border-[#E5E5E5]">
        <table className="w-full text-left text-xs">
          <thead className="bg-[#F7F7F8] text-[#6E6E80]">
            <tr><th className="px-3 py-2">Row</th><th className="px-3 py-2">Price</th><th className="px-3 py-2">Delta %</th><th className="px-3 py-2">Qty</th></tr>
          </thead>
          <tbody>
            {filtered.rows.map((r) => (
              <tr key={r.id} className="border-t border-[#E5E5E5] font-mono">
                <td className="px-3 py-1.5 text-[#6E6E80]">#{r.id}</td>
                <td className="px-3 py-1.5 text-[#0D0D0D]">${r.price.toFixed(2)}</td>
                <td className={cn("px-3 py-1.5", r.delta >= 0 ? "text-[#2563EB]" : "text-[#DC2626]")}>{r.delta >= 0 ? "+" : ""}{r.delta.toFixed(3)}%</td>
                <td className="px-3 py-1.5 text-[#0D0D0D]">{r.qty.toFixed(0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// --- 2. Chart ---

export interface ChartProps { points?: number; tick?: number; freq?: number; amp?: number; width?: number; height?: number; className?: string; }

export function Chart({ points = 2048, tick = 0.4, freq = 0.025, amp = 0.85, width = 480, height = 160, className }: ChartProps) {
  const hydrated = useHydrated();
  const canvasRef = React.useRef<HTMLCanvasElement | null>(null);

  const computed = React.useMemo(() => {
    const outY = new Float32Array(points);
    const res = runKernel("rasterizeChartPoints", [outY, points, tick, freq, amp]);
    return { outY, elapsedMs: res.elapsedMs };
  }, [points, tick, freq, amp]);

  React.useEffect(() => {
    const ctx = canvasRef.current?.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, width, height);
    ctx.strokeStyle = "#2563EB";
    ctx.lineWidth = 1.75;
    ctx.beginPath();
    const stride = Math.max(1, Math.floor(points / width));
    for (let i = 0; i < points; i += stride) {
      const x = (i / Math.max(1, points - 1)) * width;
      const y = height * 0.5 - (computed.outY[i] ?? 0) * (height * 0.36);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }, [computed.outY, height, points, width]);

  return (
    <div className={cn("rounded-xl border border-[#E5E5E5] bg-[#FFFFFF] p-4", className)}>
      <div className="mb-2 flex items-center justify-between">
        <Badge variant="gpu">use gpu · rasterizeChartPoints</Badge>
        <span className="font-mono text-xs text-[#6E6E80]">{points.toLocaleString("en-US")} pts · {formatMs(computed.elapsedMs, hydrated)}</span>
      </div>
      <canvas ref={canvasRef} width={width} height={height} aria-label="Streaming GPU waveform chart" className="h-auto w-full rounded-lg bg-[#F7F7F8]" />
    </div>
  );
}

// --- 3. Command ---

export interface CommandItemEntry { id: string; label: string; group?: string; }
export interface CommandProps { items?: CommandItemEntry[]; placeholder?: string; onSelect?: (item: CommandItemEntry) => void; maxResults?: number; className?: string; }

const DEFAULT_COMMAND_ITEMS: CommandItemEntry[] = [
  { id: "table", label: "Open Order Table", group: "GPU" },
  { id: "waveform", label: "Stream Chart Waveform", group: "GPU" },
  { id: "heatmap", label: "Calendar Activity Heatmap", group: "Auto-GPU" },
  { id: "scroll", label: "Inspect Virtual Scroll Offsets", group: "Auto-Wasm" },
];
const getCommandLabel = (item: CommandItemEntry): string => item.label;

export function Command({ items = DEFAULT_COMMAND_ITEMS, placeholder = "Search commands...", onSelect, maxResults = 10, className }: CommandProps) {
  const hydrated = useHydrated();
  const lb = useFuzzyListbox(items, getCommandLabel, maxResults);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (lb.ranked.top.length === 0) return;
    if (e.key === "ArrowDown") { e.preventDefault(); lb.stepActive(1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); lb.stepActive(-1); }
    else if (e.key === "Enter" && lb.safeIdx >= 0) {
      e.preventDefault();
      const target = lb.ranked.top[lb.safeIdx];
      if (target) onSelect?.(target.item);
    }
  };

  return (
    <div className={cn("rounded-xl border border-[#E5E5E5] bg-[#FFFFFF] p-3", className)}>
      <div className="mb-2 flex items-center gap-2">
        <Input
          value={lb.query}
          onChange={(e) => lb.updateQuery(e.target.value)}
          onKeyDown={handleKeyDown}
          role="combobox"
          aria-expanded={lb.ranked.top.length > 0}
          aria-controls={lb.listboxId}
          aria-activedescendant={lb.activeOptionId}
          placeholder={placeholder}
          aria-label={placeholder}
        />
        <Badge variant="wasm">wasm</Badge>
      </div>
      <div className="mb-2 font-mono text-[11px] text-[#6E6E80]">{lb.ranked.matches.toLocaleString("en-US")} matches in {formatMs(lb.ranked.elapsedMs, hydrated)}</div>
      <div id={lb.listboxId} role="listbox" className="divide-y divide-[#E5E5E5] rounded-lg border border-[#E5E5E5]">
        {lb.ranked.top.map(({ item, score }, idx) => (
          <button
            key={item.id}
            id={`${lb.listboxId}-opt-${idx}`}
            type="button"
            role="option"
            aria-selected={idx === lb.safeIdx}
            onMouseEnter={() => lb.setActiveIdx(idx)}
            onClick={() => { lb.setActiveIdx(idx); onSelect?.(item); }}
            className={cn("flex w-full items-center justify-between px-3 py-2 text-left text-xs text-[#0D0D0D] hover:bg-[#F7F7F8]", idx === lb.safeIdx && "bg-[#F7F7F8]")}
          >
            <span>{item.label}</span>
            <span className="font-mono text-[11px] text-[#6E6E80]">{score}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

// --- 4. Calendar ---

export interface CalendarProps { dayHits?: Uint32Array | number[]; selectedDay?: number; onSelectDay?: (dayIndex: number) => void; className?: string; }
const DEFAULT_DAY_HITS = Uint32Array.from({ length: 28 }, (_, i) => (i * 19 + 7) % 64);

export function Calendar({ dayHits = DEFAULT_DAY_HITS, selectedDay, onSelectDay, className }: CalendarProps) {
  const hydrated = useHydrated();
  const [activeDay, setActiveDay] = useControllableState(selectedDay, 0, onSelectDay);

  const heatmap = React.useMemo(() => {
    const arr = dayHits instanceof Uint32Array ? dayHits : Uint32Array.from(dayHits);
    const intensities = new Float32Array(arr.length);
    let maxHits = 1;
    for (let i = 0; i < arr.length; i++) if ((arr[i] ?? 0) > maxHits) maxHits = arr[i]!;
    const res = runKernel("aggregateCalendarHeatmap", [arr, intensities, arr.length, maxHits]);
    return { intensities, elapsedMs: res.elapsedMs };
  }, [dayHits]);

  return (
    <div className={cn("rounded-xl border border-[#E5E5E5] bg-[#FFFFFF] p-4", className)}>
      <div className="mb-3 flex items-center justify-between">
        <Badge variant="gpu">auto-gpu · aggregateCalendarHeatmap</Badge>
        <span className="font-mono text-[11px] text-[#6E6E80]">{formatMs(heatmap.elapsedMs, hydrated)}</span>
      </div>
      <div className="grid grid-cols-7 gap-1.5" role="grid" aria-label="Activity heatmap calendar">
        {Array.from(heatmap.intensities, (intensity, idx) => (
          <button
            key={idx}
            type="button"
            aria-pressed={activeDay === idx}
            onClick={() => setActiveDay(idx)}
            style={{ backgroundColor: `rgba(16, 163, 127, ${(0.08 + intensity * 0.78).toFixed(2)})` }}
            className={cn("flex h-9 items-center justify-center rounded-md font-mono text-xs font-medium text-[#0D0D0D] transition-transform", activeDay === idx && "ring-2 ring-[#0D0D0D]")}
          >
            {idx + 1}
          </button>
        ))}
      </div>
    </div>
  );
}

// --- 5. ScrollArea ---

export const DEFAULT_SCROLL_HEIGHTS: readonly number[] = [36, 44, 36, 52, 40, 36, 48, 36];
export interface ScrollAreaProps {
  itemHeights?: readonly number[];
  viewportHeight?: number;
  renderItem?: (index: number, offset: number, height: number) => React.ReactNode;
  className?: string;
}

export function ScrollArea({ itemHeights = DEFAULT_SCROLL_HEIGHTS, viewportHeight = 200, renderItem, className }: ScrollAreaProps) {
  const hydrated = useHydrated();
  const [scrollTop, setScrollTop] = React.useState(0);
  const layout = useScrollOffsets(itemHeights);

  const visible: number[] = [];
  for (let i = 0; i < layout.heights.length; i++) {
    const top = layout.offsets[i] ?? 0;
    const h = layout.heights[i] ?? 0;
    if (top + h >= scrollTop && top <= scrollTop + viewportHeight) visible.push(i);
  }

  return (
    <div className={cn("rounded-xl border border-[#EBEBEB] bg-[#FFFFFF]", className)}>
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#F0F0F0] px-3 py-2">
        <Badge variant="wasm">auto-wasm</Badge>
        <span className="font-mono text-[11px] tabular-nums text-[#71717A]">{itemHeights.length.toLocaleString("en-US")} items · {formatMs(layout.elapsedMs, hydrated)}</span>
      </div>
      <div style={{ height: viewportHeight }} onScroll={(e) => setScrollTop(e.currentTarget.scrollTop)} className="relative overflow-y-auto">
        <div style={{ height: layout.totalHeight }} className="relative w-full">
          {visible.map((idx) => {
            const top = layout.offsets[idx] ?? 0;
            const h = layout.heights[idx] ?? 0;
            return (
              <div key={idx} style={{ top, height: h }} className="absolute inset-x-0 flex items-center border-b border-[#F3F4F6] px-3 text-xs text-[#0D0D0D]">
                {renderItem ? renderItem(idx, top, h) : `Row #${idx + 1} (y=${top.toFixed(0)}px)`}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

// --- Shared 2D wave edge-filter canvas (Slider & Carousel) ---

function WaveSobelCanvas({ width, height, tick, edgeGain }: { width: number; height: number; tick: number; edgeGain: number }) {
  const hydrated = useHydrated();
  const canvasRef = React.useRef<HTMLCanvasElement | null>(null);
  const imageDataRef = React.useRef<ImageData | null>(null);

  const frame = React.useMemo(() => {
    const outRgba = new Uint32Array(width * height);
    const res = runKernel("stepWaveSobel2D", [outRgba, width, height, tick, edgeGain]);
    return { outRgba, elapsedMs: res.elapsedMs };
  }, [width, height, tick, edgeGain]);

  React.useEffect(() => {
    const ctx = canvasRef.current?.getContext("2d");
    if (!ctx) return;
    let img = imageDataRef.current;
    if (!img || img.width !== width || img.height !== height) {
      img = ctx.createImageData(width, height);
      imageDataRef.current = img;
    }
    img.data.set(new Uint8ClampedArray(frame.outRgba.buffer, frame.outRgba.byteOffset, frame.outRgba.byteLength));
    ctx.putImageData(img, 0, 0);
  }, [frame.outRgba, height, width]);

  return (
    <div className="space-y-1">
      <canvas ref={canvasRef} width={width} height={height} aria-label="2D wave edge filter output" className="h-auto w-full rounded-lg border border-[#E5E5E5]" />
      <div className="font-mono text-[11px] text-[#6E6E80]">{width}×{height} · edgeGain {edgeGain.toFixed(2)} · {formatMs(frame.elapsedMs, hydrated)}</div>
    </div>
  );
}

// --- 6. Slider ---

export interface SliderProps {
  value?: number;
  defaultValue?: number;
  min?: number;
  max?: number;
  step?: number;
  onValueChange?: (val: number) => void;
  showPreview?: boolean;
  label?: string;
  className?: string;
}

export function Slider({ value, defaultValue = 1.4, min = 0, max = 4, step = 0.1, onValueChange, showPreview = false, label = "Edge gain", className }: SliderProps) {
  const [current, setCurrent] = useControllableState(value, defaultValue, onValueChange);
  return (
    <div className={cn("space-y-2 rounded-xl border border-[#E5E5E5] bg-[#FFFFFF] p-3", className)}>
      <div className="flex items-center justify-between text-xs">
        <span className="font-medium text-[#0D0D0D]">{label}</span>
        <span className="font-mono text-[#2563EB]">{current.toFixed(2)}</span>
      </div>
      <input type="range" aria-label={label} min={min} max={max} step={step} value={current} onChange={(e) => setCurrent(Number(e.target.value))} className="h-2 w-full cursor-pointer accent-[#2563EB]" />
      {showPreview ? <WaveSobelCanvas width={96} height={48} tick={1.2} edgeGain={current} /> : null}
    </div>
  );
}

// --- 7. Carousel ---

export interface CarouselSlide { title: string; tick: number; edgeGain: number; }
export interface CarouselProps { slides?: CarouselSlide[]; className?: string; }

const DEFAULT_SLIDES: CarouselSlide[] = [
  { title: "Wave Field · Calm", tick: 0.5, edgeGain: 0.8 },
  { title: "Edge Filter · Crisp", tick: 1.8, edgeGain: 2.2 },
  { title: "Harmonic Shear · High", tick: 3.1, edgeGain: 3.2 },
];

export function Carousel({ slides = DEFAULT_SLIDES, className }: CarouselProps) {
  const [index, setIndex] = React.useState(0);
  const safeIdx = slides.length > 0 ? ((index % slides.length) + slides.length) % slides.length : 0;
  const active = slides[safeIdx] ?? DEFAULT_SLIDES[0]!;
  return (
    <div className={cn("rounded-xl border border-[#E5E5E5] bg-[#FFFFFF] p-4", className)}>
      <div className="mb-2 flex items-center justify-between">
        <div>
          <p className="text-xs font-semibold text-[#0D0D0D]">{active.title}</p>
          <Badge variant="gpu" className="mt-1">use gpu · 2D shader</Badge>
        </div>
        <div className="flex items-center gap-1.5">
          <Button size="sm" variant="outline" onClick={() => setIndex((i) => i - 1)} aria-label="Previous slide">←</Button>
          <Button size="sm" variant="outline" onClick={() => setIndex((i) => i + 1)} aria-label="Next slide">→</Button>
        </div>
      </div>
      <WaveSobelCanvas width={128} height={64} tick={active.tick} edgeGain={active.edgeGain} />
    </div>
  );
}

// --- 8. Progress ---

export interface ProgressProps { value?: number; max?: number; prices?: Float32Array; qty?: Float32Array; className?: string; }

export function Progress({ value, max = 100, prices, qty, className }: ProgressProps) {
  const computedValue = React.useMemo(() => {
    if (prices && qty && prices.length > 0 && prices.length === qty.length) {
      return runKernel("computeBlotterVwap", [prices, qty, prices.length]).returnValue;
    }
    return value ?? 0;
  }, [prices, qty, value]);
  const pct = Math.max(0, Math.min(100, (computedValue / Math.max(1e-6, max)) * 100));
  return (
    <div className={cn("w-full space-y-1", className)}>
      <div role="progressbar" aria-valuemin={0} aria-valuemax={max} aria-valuenow={Math.round(computedValue)} className="h-2.5 w-full overflow-hidden rounded-full bg-[#ECECF1]">
        <div style={{ width: `${pct.toFixed(1)}%` }} className="h-full rounded-full bg-[#2563EB] transition-all" />
      </div>
    </div>
  );
}

// --- 9. Resizable ---

const DEFAULT_RESIZABLE_SIZES: readonly number[] = [50, 50];

/** Adjusts only panes `dividerIndex` and `dividerIndex + 1`, preserving the total sum. */
export function resizePanePair(sizes: readonly number[], dividerIndex: number, delta: number, minSize = 15): number[] {
  if (dividerIndex < 0 || dividerIndex + 1 >= sizes.length) return Array.from(sizes);
  const pairSum = sizes[dividerIndex]! + sizes[dividerIndex + 1]!;
  const effMin = Math.min(minSize, pairSum / 2);
  const nextA = Math.max(effMin, Math.min(pairSum - effMin, sizes[dividerIndex]! + delta));
  const next = Array.from(sizes);
  next[dividerIndex] = nextA;
  next[dividerIndex + 1] = pairSum - nextA;
  return next;
}

export interface ResizableProps { initialSizes?: readonly number[]; children?: React.ReactNode; className?: string; }

export function Resizable({ initialSizes = DEFAULT_RESIZABLE_SIZES, children, className }: ResizableProps) {
  const [sizes, setSizes] = React.useState<number[]>(() => Array.from(initialSizes));
  const { totalHeight: total } = useScrollOffsets(sizes);
  const nudge = (dividerIndex: number, delta: number) => setSizes((prev) => resizePanePair(prev, dividerIndex, delta));
  const childList = React.Children.toArray(children);
  const panels = childList.length > 0 ? childList : sizes.map((_, idx) => <ResizablePanel key={idx}>Pane {idx + 1}</ResizablePanel>);

  return (
    <div className={cn("rounded-xl border border-[#EBEBEB] bg-[#FFFFFF] p-3", className)}>
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <Badge variant="wasm">auto-wasm</Badge>
        <div className="flex shrink-0 items-center gap-1">
          <Button size="sm" variant="outline" onClick={() => nudge(0, -5)} aria-label="Shrink first pane" className="h-7 px-2 text-[11px]">−5%</Button>
          <Button size="sm" variant="outline" onClick={() => nudge(0, 5)} aria-label="Expand first pane" className="h-7 px-2 text-[11px]">+5%</Button>
        </div>
      </div>
      <div className="flex w-full overflow-hidden rounded-lg border border-[#EBEBEB]">
        {panels.map((child, idx) => (
          <div key={idx} style={{ width: `${(((sizes[idx] ?? 50) / Math.max(1, total)) * 100).toFixed(1)}%` }} className="min-w-0 border-r border-[#EBEBEB] last:border-r-0">
            {child}
          </div>
        ))}
      </div>
    </div>
  );
}

export function ResizablePanel({ className, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("p-3 text-xs text-[#0D0D0D]", className)} {...props} />;
}

export function ResizableHandle({ className, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return <div role="separator" aria-orientation="vertical" className={cn("w-1 cursor-col-resize bg-[#E5E5E5]", className)} {...props} />;
}

// --- 10. Combobox ---

export interface ComboboxOption { value: string; label: string; }
export interface ComboboxProps {
  options?: ComboboxOption[];
  value?: string;
  defaultValue?: string;
  onValueChange?: (value: string) => void;
  placeholder?: string;
  className?: string;
}

const DEFAULT_COMBOBOX_OPTIONS: ComboboxOption[] = [
  { value: "gpu", label: "WebGPU Compute Shader" },
  { value: "wasm", label: "WebAssembly SIMD" },
  { value: "dom", label: "Plain DOM" },
];
const getComboboxLabel = (opt: ComboboxOption): string => opt.label;

export function Combobox({ options = DEFAULT_COMBOBOX_OPTIONS, value, defaultValue = "", onValueChange, placeholder = "Filter options...", className }: ComboboxProps) {
  const [open, setOpen] = React.useState(false);
  const [current, setCurrent] = useControllableState(value, defaultValue, onValueChange);
  const triggerRef = React.useRef<HTMLButtonElement | null>(null);
  const inputRef = React.useRef<HTMLInputElement | null>(null);
  const lb = useFuzzyListbox(options, getComboboxLabel, 12);
  const activeOptionId = open ? lb.activeOptionId : undefined;

  React.useEffect(() => { if (open) inputRef.current?.focus(); }, [open]);

  const selectOption = (optValue: string) => { setCurrent(optValue); setOpen(false); triggerRef.current?.focus(); };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Escape" && open) { e.preventDefault(); setOpen(false); triggerRef.current?.focus(); }
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!open) { setOpen(true); lb.setActiveIdx(e.key === "ArrowDown" ? 0 : Math.max(0, lb.ranked.top.length - 1)); }
      else lb.stepActive(e.key === "ArrowDown" ? 1 : -1);
    } else if (e.key === "Enter" && open && lb.safeIdx >= 0) {
      e.preventDefault();
      const target = lb.ranked.top[lb.safeIdx];
      if (target) selectOption(target.item.value);
    }
  };

  const currentLabel = options.find((o) => o.value === current)?.label ?? placeholder;

  return (
    <div className={cn("relative w-full", className)}>
      <button
        ref={triggerRef}
        type="button"
        role="combobox"
        aria-expanded={open}
        aria-controls={lb.listboxId}
        aria-activedescendant={activeOptionId}
        onClick={() => setOpen((o) => !o)}
        onKeyDown={handleKeyDown}
        className="flex h-9 w-full items-center justify-between rounded-lg border border-[#E5E5E5] bg-[#FFFFFF] px-3 text-sm text-[#0D0D0D]"
      >
        <span>{currentLabel}</span>
        <Badge variant="wasm">wasm</Badge>
      </button>
      {open ? (
        <div className="absolute z-50 mt-1 w-full rounded-xl border border-[#E5E5E5] bg-[#FFFFFF] p-2 shadow-md">
          <Input ref={inputRef} value={lb.query} onChange={(e) => lb.updateQuery(e.target.value)} onKeyDown={handleKeyDown} aria-controls={lb.listboxId} aria-activedescendant={activeOptionId} placeholder={placeholder} className="mb-2 h-8 text-xs" />
          <div id={lb.listboxId} role="listbox" className="max-h-48 overflow-auto">
            {lb.ranked.top.map(({ item: opt }, idx) => {
              const isSelected = opt.value === current;
              return (
                <button
                  key={opt.value}
                  id={`${lb.listboxId}-opt-${idx}`}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  onMouseEnter={() => lb.setActiveIdx(idx)}
                  onClick={() => selectOption(opt.value)}
                  className={cn("flex w-full items-center justify-between rounded-md px-2.5 py-1.5 text-left text-xs text-[#0D0D0D] hover:bg-[#F7F7F8]", idx === lb.safeIdx && "bg-[#F7F7F8]")}
                >
                  <span>{opt.label}</span>
                  {isSelected ? <span className="text-[#2563EB]">✓</span> : null}
                </button>
              );
            })}
          </div>
        </div>
      ) : null}
    </div>
  );
}

// --- 11. DatePicker ---

export interface DatePickerProps { dayHits?: Uint32Array | number[]; monthLabel?: string; onSelectDay?: (dayIndex: number) => void; className?: string; }

export function DatePicker({ dayHits, monthLabel = "Dec 2026", onSelectDay, className }: DatePickerProps) {
  const [open, setOpen] = React.useState(false);
  const [day, setDay] = React.useState(0);
  return (
    <div className={cn("relative inline-block w-full max-w-xs", className)}>
      <Button variant="outline" onClick={() => setOpen((o) => !o)} className="w-full justify-between font-mono text-xs">
        <span>{monthLabel} · Day {day + 1}</span>
        <Badge variant="gpu">auto-gpu</Badge>
      </Button>
      {open ? (
        <div className="mt-2">
          <Calendar dayHits={dayHits} selectedDay={day} onSelectDay={(d) => { setDay(d); onSelectDay?.(d); setOpen(false); }} />
        </div>
      ) : null}
    </div>
  );
}

// --- 12. MessageScroller ---

export interface ChatTurn { id: string; role: "user" | "assistant"; text: string; height?: number; }
export interface MessageScrollerProps { messages?: ChatTurn[]; viewportHeight?: number; className?: string; }

const DEFAULT_MESSAGES: ChatTurn[] = [
  { id: "m1", role: "user", text: "Compile the 1M-row table kernel to WGSL + Wasm.", height: 48 },
  { id: "m2", role: "assistant", text: "Compiled table price-update (GPU) and weighted-average (Wasm) kernels.", height: 64 },
];

export function MessageScroller({ messages = DEFAULT_MESSAGES, viewportHeight = 220, className }: MessageScrollerProps) {
  const heights = React.useMemo(() => messages.map((m) => m.height ?? 56), [messages]);
  return (
    <ScrollArea
      itemHeights={heights}
      viewportHeight={viewportHeight}
      className={className}
      renderItem={(idx) => {
        const msg = messages[idx];
        return msg ? (
          <div className="flex w-full items-center gap-2 truncate">
            <Badge variant={msg.role === "assistant" ? "gpu" : "secondary"}>{msg.role}</Badge>
            <span className="truncate text-xs text-[#0D0D0D]">{msg.text}</span>
          </div>
        ) : null;
      }}
    />
  );
}

// --- 13. Trace ---

export interface TraceSpan { id: string; name: string; durationMs: number; status?: "ok" | "error"; }
export interface TraceProps { spans?: TraceSpan[]; viewportHeight?: number; className?: string; }

const DEFAULT_SPANS: TraceSpan[] = [
  { id: "s1", name: "compileKernelBundle", durationMs: 3.2, status: "ok" },
  { id: "s2", name: "tablePriceUpdate (GPU)", durationMs: 0.45, status: "ok" },
  { id: "s3", name: "weightedAverage (Wasm)", durationMs: 0.31, status: "ok" },
];

export function Trace({ spans = DEFAULT_SPANS, viewportHeight = 200, className }: TraceProps) {
  const heights = React.useMemo(() => new Array<number>(spans.length).fill(40), [spans.length]);
  const maxDur = React.useMemo(() => {
    let max = 0.01;
    for (let i = 0; i < spans.length; i++) if (spans[i]!.durationMs > max) max = spans[i]!.durationMs;
    return max;
  }, [spans]);

  return (
    <ScrollArea
      itemHeights={heights}
      viewportHeight={viewportHeight}
      className={className}
      renderItem={(idx) => {
        const span = spans[idx];
        if (!span) return null;
        const pct = Math.min(100, (span.durationMs / maxDur) * 100);
        return (
          <div className="flex w-full items-center gap-3">
            <span className="w-48 truncate font-mono text-xs text-[#0D0D0D]">{span.name}</span>
            <div className="h-2 flex-1 overflow-hidden rounded-full bg-[#F7F7F8]">
              <div style={{ width: `${pct.toFixed(1)}%` }} className={cn("h-full rounded-full", span.status === "error" ? "bg-[#DC2626]" : "bg-[#0284C7]")} />
            </div>
            <span className="w-16 text-right font-mono text-[11px] text-[#6E6E80]">{span.durationMs.toFixed(2)}ms</span>
          </div>
        );
      }}
    />
  );
}
