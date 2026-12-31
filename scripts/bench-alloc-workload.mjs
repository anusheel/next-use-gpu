import { performance, PerformanceObserver } from "node:perf_hooks";
import v8 from "node:v8";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");
const KERNELS_MODULE = path.join(ROOT_DIR, "packages", "shadcn-gpu", "dist", "kernels.js");
const COMPILER_MODULE = path.join(ROOT_DIR, "packages", "next-use-gpu", "dist", "index.js");

function parseArgs(argv) {
  const out = {
    mode: "wasm-arena",
    rows: 250_000,
    iters: 40,
    threads: 4,
    readyFile: null,
    waitGoFile: null,
    doneFile: null,
    releaseFile: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--mode" && argv[i + 1]) out.mode = argv[++i];
    else if (a === "--rows" && argv[i + 1]) out.rows = Number(argv[++i]);
    else if (a === "--iters" && argv[i + 1]) out.iters = Number(argv[++i]);
    else if (a === "--threads" && argv[i + 1]) out.threads = Math.max(1, Number(argv[++i]));
    else if (a === "--ready-file" && argv[i + 1]) out.readyFile = argv[++i];
    else if (a === "--wait-go-file" && argv[i + 1]) out.waitGoFile = argv[++i];
    else if (a === "--done-file" && argv[i + 1]) out.doneFile = argv[++i];
    else if (a === "--release-file" && argv[i + 1]) out.releaseFile = argv[++i];
  }
  return out;
}

async function runWorkerTask({ mode, rows, iters, workerIndex, syncBuf }) {
  const { getCompiledShadcnKernels, jsReferenceKernels, SHADCN_KERNEL_SOURCE } = await import(KERNELS_MODULE);
  const { compileKernelBundle, WasmKernelRuntime } = await import(COMPILER_MODULE);

  const basePrices = new Float32Array(rows);
  const beta = new Float32Array(rows);
  const qty = new Float32Array(rows);
  for (let i = 0; i < rows; i++) {
    basePrices[i] = 50 + ((i + workerIndex * 13) % 450);
    beta[i] = 0.5 + (((i + workerIndex) * 17) % 100) * 0.01;
    qty[i] = 10 + (i % 90);
  }

  const prices = new Float32Array(basePrices);
  const deltas = new Float32Array(rows);
  const compiled = mode === "wasm-arena" ? getCompiledShadcnKernels() : null;
  const blotter = compiled?.kernelsByName.stepFinancialBlotter;
  const vwapKernel = compiled?.kernelsByName.computeBlotterVwap;

  // Realistic Base Wasm (generic 4-wide SIMD128 u1, no FMA, per-tick JS<->Wasm boundary copy)
  let baseWasmRt = null;
  let baseWasmBlotter = null;
  let baseWasmVwap = null;
  if (mode === "wasm-base") {
    const genericBundle = compileKernelBundle(SHADCN_KERNEL_SOURCE, "base-wasm.gpu.ts", {
      auto: true,
      unrollFactor: 1,
      relaxedSimd: false,
    });
    baseWasmBlotter = genericBundle.kernels.find((k) => k.ir.name === "stepFinancialBlotter");
    baseWasmVwap = genericBundle.kernels.find((k) => k.ir.name === "computeBlotterVwap");
    baseWasmRt = new WasmKernelRuntime(workerIndex, 512);
  }

  // Allocate zero-copy resident buffers ONCE inside this worker's reusable per-thread memory pool
  let resBasePrices = null;
  let resPrices = null;
  let resDeltas = null;
  let resBeta = null;
  let resQty = null;
  let blotterArgs = null;
  let vwapArgs = null;
  if (mode === "wasm-arena") {
    const rt = compiled.wasmRuntime;
    resBasePrices = rt.allocResident(Float32Array, rows);
    resPrices = rt.allocResident(Float32Array, rows);
    resDeltas = rt.allocResident(Float32Array, rows);
    resBeta = rt.allocResident(Float32Array, rows);
    resQty = rt.allocResident(Float32Array, rows);
    resBasePrices.copyFrom(basePrices);
    resPrices.copyFromResident(resBasePrices);
    resBeta.copyFrom(beta);
    resQty.copyFrom(qty);
    blotterArgs = [resPrices, resDeltas, resBeta, rows, 0];
    vwapArgs = [resPrices, resQty, rows];
  }

  // Warmup BEFORE profiling barrier (excludes worker spawn, TS compile, Wasm JIT warm-up)
  if (mode === "js-objects") {
    const warm = new Array(Math.min(rows, 50_000));
    for (let w = 0; w < 3; w++) {
      for (let i = 0; i < warm.length; i++) {
        warm[i] = { id: i, price: basePrices[i], delta: 0, qty: qty[i] };
      }
    }
  } else if (mode === "js-typed") {
    for (let w = 0; w < 5; w++) {
      prices.set(basePrices);
      jsReferenceKernels.stepFinancialBlotter(prices, deltas, beta, rows, 0);
      jsReferenceKernels.computeBlotterVwap(prices, qty, rows);
    }
  } else if (mode === "wasm-base") {
    for (let w = 0; w < 5; w++) {
      const pCopy = new Float32Array(basePrices);
      const dCopy = new Float32Array(rows);
      baseWasmRt.runValue(baseWasmBlotter, [pCopy, dCopy, beta, rows, 0]);
      baseWasmRt.runValue(baseWasmVwap, [pCopy, qty, rows]);
    }
  } else if (mode === "wasm-arena") {
    for (let w = 0; w < 5; w++) {
      resPrices.copyFromResident(resBasePrices);
      blotterArgs[4] = 0;
      compiled.wasmRuntime.runValue(blotter, blotterArgs);
      compiled.wasmRuntime.runValue(vwapKernel, vwapArgs);
    }
  }

  if (typeof globalThis.gc === "function") {
    globalThis.gc();
    globalThis.gc();
  }

  // Set up GC observer & heap baseline BEFORE arming the OS profiler so observer init isn't counted
  let gcCount = 0;
  let gcPauseMs = 0;
  const obs = new PerformanceObserver((list) => {
    for (const entry of list.getEntries()) {
      gcCount += 1;
      gcPauseMs += entry.duration;
    }
  });
  obs.observe({ entryTypes: ["gc"] });
  const heapStart = v8.getHeapStatistics().used_heap_size;

  // Start barrier: announce ready, then sleep cleanly until profiler is armed (single futex, no 50ms poll)
  const sync = syncBuf ? new Int32Array(syncBuf) : null;
  if (sync) {
    Atomics.add(sync, 0, 1);
    Atomics.notify(sync, 0);
    while (Atomics.load(sync, 1) === 0) {
      Atomics.wait(sync, 1, 0);
    }
  }

  const t0 = performance.now();
  let vwap = 0;

  if (mode === "js-objects") {
    let sink = 0;
    for (let it = 1; it <= iters; it++) {
      const nextRows = new Array(rows);
      let num = 0;
      let den = 0;
      for (let i = 0; i < rows; i++) {
        const p = basePrices[i];
        const b = beta[i];
        const shock = Math.sin(i * 0.017 + it * 0.25) * 0.008 * b;
        const np = Math.min(2500, Math.max(1, p * (1 + shock)));
        const q = qty[i];
        nextRows[i] = { id: i, price: np, delta: shock * 100, qty: q };
        num += np * q;
        den += q;
      }
      vwap = den > 0 ? num / den : 0;
      sink += nextRows[it % rows].price;
    }
    if (sink < 0) console.log(sink);
  } else if (mode === "js-typed") {
    for (let it = 1; it <= iters; it++) {
      prices.set(basePrices);
      jsReferenceKernels.stepFinancialBlotter(prices, deltas, beta, rows, it * 0.25);
      vwap = jsReferenceKernels.computeBlotterVwap(prices, qty, rows);
    }
  } else if (mode === "wasm-base") {
    // Standard Wasm bridge pattern (wasm-bindgen / Emscripten): per-tick Float32Array alloc + JS<->Wasm copy
    for (let it = 1; it <= iters; it++) {
      const pCopy = new Float32Array(basePrices);
      const dCopy = new Float32Array(rows);
      baseWasmRt.runValue(baseWasmBlotter, [pCopy, dCopy, beta, rows, it * 0.25]);
      vwap = baseWasmRt.runValue(baseWasmVwap, [pCopy, qty, rows]);
    }
  } else if (mode === "wasm-arena") {
    // next-use-gpu: reusable per-thread memory pool + in-memory copy + 16-wide SIMD
    const rt = compiled.wasmRuntime;
    for (let it = 1; it <= iters; it++) {
      resPrices.copyFromResident(resBasePrices);
      blotterArgs[4] = it * 0.25;
      rt.runValue(blotter, blotterArgs);
      vwap = rt.runValue(vwapKernel, vwapArgs);
    }
  } else {
    throw new Error(`Unknown mode: ${mode}`);
  }

  const totalMs = performance.now() - t0;

  // Post-loop barrier: pause before worker teardown so profiler disarms strictly at hot-loop end!
  if (sync) {
    Atomics.add(sync, 2, 1);
    Atomics.notify(sync, 2);
    while (Atomics.load(sync, 3) === 0) {
      Atomics.wait(sync, 3, 0);
    }
  }

  const heapDeltaMB = (v8.getHeapStatistics().used_heap_size - heapStart) / (1024 * 1024);
  obs.disconnect();

  let arenaLocks = 0;
  let slabLocks = 0;
  let slabReused = 0;
  let prewarmHits = 0;
  let simdBlotter = false;
  let simdVwap = false;
  if (mode === "wasm-arena") {
    const st = compiled.wasmRuntime.stats();
    arenaLocks = st.arena.lockAcquisitions;
    slabLocks = st.slab.lockAcquisitions;
    slabReused = st.slab.reusedFromFreeList;
    prewarmHits = st.slab.prewarmHits;
    simdBlotter = blotter.wasm.simdVectorized;
    simdVwap = vwapKernel.wasm.simdVectorized;
    resBasePrices.free();
    resPrices.free();
    resDeltas.free();
    resBeta.free();
    resQty.free();
  }

  return {
    totalMs,
    msPerTick: totalMs / iters,
    heapDeltaMB,
    gcCount,
    gcPauseMs,
    vwap,
    arenaLocks,
    slabLocks,
    slabReused,
    prewarmHits,
    simdBlotter,
    simdVwap,
  };
}

if (!isMainThread) {
  runWorkerTask(workerData)
    .then((res) => parentPort.postMessage(res))
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
} else {
  const args = parseArgs(process.argv.slice(2));
  const scriptPath = fileURLToPath(import.meta.url);
  // sync[0] = readyCount, sync[1] = goFlag, sync[2] = finishedCount, sync[3] = exitFlag
  const syncBuf = new SharedArrayBuffer(16);
  const sync = new Int32Array(syncBuf);

  const workerPromises = Array.from({ length: args.threads }, (_, workerIndex) =>
    new Promise((resolve, reject) => {
      const w = new Worker(scriptPath, {
        workerData: {
          mode: args.mode,
          rows: args.rows,
          iters: args.iters,
          workerIndex,
          syncBuf,
        },
      });
      w.on("message", resolve);
      w.on("error", reject);
      w.on("exit", (code) => {
        if (code !== 0) reject(new Error(`Worker exited with ${code}`));
      });
    })
  );

  while (Atomics.load(sync, 0) < args.threads) {
    Atomics.wait(sync, 0, Atomics.load(sync, 0), 50);
  }

  const rssStart = process.memoryUsage().rss;

  if (args.readyFile) {
    fs.writeFileSync(args.readyFile, `${process.pid}\n`);
  }
  if (args.waitGoFile) {
    const goWaitBuf = new Int32Array(new SharedArrayBuffer(4));
    const deadline = Date.now() + 20_000;
    while (!fs.existsSync(args.waitGoFile) && Date.now() < deadline) {
      Atomics.wait(goWaitBuf, 0, 0, 10);
    }
  }

  if (process.env.MAC_PROBE_SIGNALS === "1") {
    process.kill(process.pid, "SIGUSR2");
  }
  const tWall0 = performance.now();
  Atomics.store(sync, 1, 1);
  Atomics.notify(sync, 1);

  // Wait until ALL workers finish the hot loop BEFORE disarming profiler & allowing worker teardown!
  while (Atomics.load(sync, 2) < args.threads) {
    Atomics.wait(sync, 2, Atomics.load(sync, 2));
  }
  const wallMs = performance.now() - tWall0;
  if (process.env.MAC_PROBE_SIGNALS === "1") {
    process.kill(process.pid, "SIGUSR2");
  }
  if (args.doneFile) {
    fs.writeFileSync(args.doneFile, "done\n");
  }
  const rssDeltaMB = (process.memoryUsage().rss - rssStart) / (1024 * 1024);

  // Wait for external profiler (e.g., Linux bpftrace) to detach BEFORE releasing workers to tear down!
  if (args.releaseFile) {
    const waitBuf = new Int32Array(new SharedArrayBuffer(4));
    const deadline = Date.now() + 10_000;
    while (!fs.existsSync(args.releaseFile) && Date.now() < deadline) {
      Atomics.wait(waitBuf, 0, 0, 10);
    }
  }

  // Release workers to report results and exit cleanly
  Atomics.store(sync, 3, 1);
  Atomics.notify(sync, 3);

  const results = await Promise.all(workerPromises);
  const avgMsPerTick =
    results.reduce((acc, r) => acc + r.msPerTick, 0) / results.length;
  const totalHeapDeltaMB = results.reduce((acc, r) => acc + r.heapDeltaMB, 0);
  const totalGcCount = results.reduce((acc, r) => acc + r.gcCount, 0);
  const totalGcPauseMs = results.reduce((acc, r) => acc + r.gcPauseMs, 0);

  console.log(
    JSON.stringify(
      {
        platform: process.platform,
        arch: process.arch,
        mode: args.mode,
        threads: args.threads,
        rowsPerThread: args.rows,
        iters: args.iters,
        wallMs: +wallMs.toFixed(2),
        msPerTick: +avgMsPerTick.toFixed(2),
        v8HeapDeltaMB: +totalHeapDeltaMB.toFixed(2),
        rssDeltaMB: +rssDeltaMB.toFixed(2),
        gcCount: totalGcCount,
        gcPauseMs: +totalGcPauseMs.toFixed(2),
        vwap: +results[0].vwap.toFixed(4),
        simdVectorized: args.mode === "wasm-arena" ? { blotter: results[0].simdBlotter, vwap: results[0].simdVwap } : false,
        arenaLockAcquisitions: results.reduce((a, r) => a + r.arenaLocks, 0),
        slabLockAcquisitions: results.reduce((a, r) => a + r.slabLocks, 0),
        slabPrewarmHits: results.reduce((a, r) => a + r.prewarmHits, 0),
      },
      null,
      2
    )
  );
}
