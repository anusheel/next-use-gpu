import { performance } from "node:perf_hooks";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");
const COMPILER_MOD = path.join(ROOT_DIR, "packages", "next-use-gpu", "dist", "index.js");
const SHADCN_MOD = path.join(ROOT_DIR, "packages", "shadcn-gpu", "dist", "kernels.js");

const ROWS = 250_000;
const ITERS = 80; // 4 threads x 250K x 80 = 80M row updates for low-variance sub-ms timing
const THREADS = 4;

async function runWorker({ variant, unrollFactor, relaxedSimd, workerIndex, syncBuf }) {
  const { compileKernelBundle, WasmKernelRuntime } = await import(COMPILER_MOD);
  const { SHADCN_KERNEL_SOURCE, jsReferenceKernels } = await import(SHADCN_MOD);

  const basePrices = new Float32Array(ROWS);
  const beta = new Float32Array(ROWS);
  const qty = new Float32Array(ROWS);
  for (let i = 0; i < ROWS; i++) {
    basePrices[i] = 50 + ((i + workerIndex * 13) % 450);
    beta[i] = 0.5 + (((i + workerIndex) * 17) % 100) * 0.01;
    qty[i] = 10 + (i % 90);
  }

  let rt = null;
  let blotter = null;
  let vwap = null;
  let resPrices = null;
  let resDeltas = null;
  let resBeta = null;
  let resQty = null;
  let blotterArgs = null;
  let vwapArgs = null;
  const pricesJs = new Float32Array(basePrices);
  const deltasJs = new Float32Array(ROWS);

  if (variant !== "js-typed") {
    const bundle = compileKernelBundle(SHADCN_KERNEL_SOURCE, "tune.gpu.ts", {
      auto: true,
      relaxedSimd,
      unrollFactor,
    });
    blotter = bundle.kernels.find((k) => k.ir.name === "stepFinancialBlotter");
    vwap = bundle.kernels.find((k) => k.ir.name === "computeBlotterVwap");
    rt = new WasmKernelRuntime(workerIndex, 512);
    resPrices = rt.allocResident(Float32Array, ROWS);
    resDeltas = rt.allocResident(Float32Array, ROWS);
    resBeta = rt.allocResident(Float32Array, ROWS);
    resQty = rt.allocResident(Float32Array, ROWS);
    resPrices.copyFrom(basePrices);
    resBeta.copyFrom(beta);
    resQty.copyFrom(qty);
    blotterArgs = [resPrices, resDeltas, resBeta, ROWS, 0];
    vwapArgs = [resPrices, resQty, ROWS];
  }

  // 8 warmups before barrier
  for (let w = 0; w < 8; w++) {
    if (variant === "js-typed") {
      pricesJs.set(basePrices);
      jsReferenceKernels.stepFinancialBlotter(pricesJs, deltasJs, beta, ROWS, 0);
      jsReferenceKernels.computeBlotterVwap(pricesJs, qty, ROWS);
    } else {
      resPrices.view.set(basePrices);
      blotterArgs[4] = 0;
      rt.runValue(blotter, blotterArgs);
      rt.runValue(vwap, vwapArgs);
    }
  }

  const sync = new Int32Array(syncBuf);
  Atomics.add(sync, 0, 1);
  Atomics.notify(sync, 0);
  while (Atomics.load(sync, 1) === 0) {
    Atomics.wait(sync, 1, 0, 50);
  }

  const t0 = performance.now();
  let lastVwap = 0;
  if (variant === "js-typed") {
    for (let it = 1; it <= ITERS; it++) {
      pricesJs.set(basePrices);
      jsReferenceKernels.stepFinancialBlotter(pricesJs, deltasJs, beta, ROWS, it * 0.25);
      lastVwap = jsReferenceKernels.computeBlotterVwap(pricesJs, qty, ROWS);
    }
  } else {
    const pView = resPrices.view;
    for (let it = 1; it <= ITERS; it++) {
      pView.set(basePrices);
      blotterArgs[4] = it * 0.25;
      rt.runValue(blotter, blotterArgs);
      lastVwap = rt.runValue(vwap, vwapArgs);
    }
  }
  const totalMs = performance.now() - t0;

  if (rt) {
    resPrices.free();
    resDeltas.free();
    resBeta.free();
    resQty.free();
  }

  return {
    totalMs,
    msPerTick: totalMs / ITERS,
    vwap: +lastVwap.toFixed(4),
    relaxedSimdUsed: blotter?.wasm.relaxedSimdUsed ?? false,
    unrollFactor: blotter?.wasm.unrollFactor ?? 1,
  };
}

if (!isMainThread) {
  runWorker(workerData)
    .then((r) => parentPort.postMessage(r))
    .catch((e) => {
      console.error(e);
      process.exit(1);
    });
} else {
  const { probeDevice } = await import(COMPILER_MOD);
  const profile = probeDevice({ force: true });
  const scriptPath = fileURLToPath(import.meta.url);

  const runVariant = async (label, cfg) => {
    const syncBuf = new SharedArrayBuffer(8);
    const sync = new Int32Array(syncBuf);
    const ps = Array.from({ length: THREADS }, (_, workerIndex) =>
      new Promise((resolve, reject) => {
        const w = new Worker(scriptPath, {
          workerData: { ...cfg, workerIndex, syncBuf },
        });
        w.on("message", resolve);
        w.on("error", reject);
        w.on("exit", (c) => {
          if (c !== 0) reject(new Error(`Worker exited ${c}`));
        });
      })
    );
    while (Atomics.load(sync, 0) < THREADS) {
      Atomics.wait(sync, 0, Atomics.load(sync, 0), 50);
    }
    const t0 = performance.now();
    Atomics.store(sync, 1, 1);
    Atomics.notify(sync, 1);
    const res = await Promise.all(ps);
    const wallMs = performance.now() - t0;
    return {
      label,
      wallMs: +wallMs.toFixed(2),
      msPerTick: +(res.reduce((a, r) => a + r.msPerTick, 0) / res.length).toFixed(3),
      vwap: res[0].vwap,
      relaxedSimdUsed: res[0].relaxedSimdUsed,
      unrollFactor: res[0].unrollFactor,
    };
  };

  const jsTyped = await runVariant("js-typed", { variant: "js-typed", unrollFactor: 1, relaxedSimd: false });
  const genericU1 = await runVariant("wasm-generic-u1", { variant: "wasm", unrollFactor: 1, relaxedSimd: false });
  const fmaU1 = await runVariant("wasm-fma-u1", { variant: "wasm", unrollFactor: 1, relaxedSimd: profile.wasmRelaxedSimd });
  const fmaU2 = await runVariant("wasm-fma-u2", { variant: "wasm", unrollFactor: 2, relaxedSimd: profile.wasmRelaxedSimd });
  const fmaU4 = await runVariant("wasm-fma-u4", { variant: "wasm", unrollFactor: 4, relaxedSimd: profile.wasmRelaxedSimd });
  const autoProbed = await runVariant(`wasm-probed-u${profile.recommendedUnroll}`, {
    variant: "wasm",
    unrollFactor: profile.recommendedUnroll,
    relaxedSimd: profile.wasmRelaxedSimd,
  });

  console.log(
    JSON.stringify(
      {
        host: {
          cpu: os.cpus()[0]?.model ?? "unknown",
          cores: os.cpus().length,
          platform: process.platform,
          arch: process.arch,
        },
        workload: `${THREADS} threads x ${ROWS} rows x ${ITERS} iters (${(THREADS * ROWS * ITERS) / 1e6}M row updates)`,
        deviceProfile: profile,
        results: [jsTyped, genericU1, fmaU1, fmaU2, fmaU4, autoProbed],
        speedups: {
          probedVsJsTyped: +(jsTyped.wallMs / autoProbed.wallMs).toFixed(2),
          probedVsGenericWasm: +(genericU1.wallMs / autoProbed.wallMs).toFixed(2),
        },
      },
      null,
      2
    )
  );
}
