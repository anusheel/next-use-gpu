// Static target selector for `auto: true` mode.
// Classifies each top-level function as GPU, WebAssembly, or plain JavaScript based on estimated work.

import ts from "typescript";
import { emitWasm } from "./codegen-wasm.js";
import { emitWgsl } from "./codegen-wgsl.js";
import { collectTopLevelFunctions, compileFunctionNodeToIR, detectDirective, scriptKindForFile } from "./frontend.js";
import type { IrExpr, KernelIR } from "./ir.js";

export const GPU_IPC_CROSSOVER_MS = 2.0;
export const WASM_WORKER_CROSSOVER_MS = 0.25;

// Estimated per-operation runtime costs used to choose between JS, WebAssembly, and WebGPU.
const JS_MS_PER_OP = 0.0000045;
const GPU_IPC_FIXED_MS = 2.2;
const GPU_MS_PER_OP = 0.00000008;
const WASM_MS_PER_OP = 0.00000065;
const LARGE_PARAM_RE = /rows|points|cells|items|pixels|prices|len|count/i;
const LARGE_SEQ_RE = /rows|points|cells|items|len|count/i;

export type AutoTarget = "gpu" | "wasm" | "dom";

export interface AutoDecision {
  file: string;
  functionName: string;
  target: AutoTarget;
  origin: "directive" | "auto";
  reason: string;
  estimatedElements: number;
  estimatedOpsPerIter: number;
  estimatedJsMs: number;
  estimatedTargetMs: number;
  escapes: KernelIR["escapes"];
}

export interface AutoAnalysisResult {
  decisions: AutoDecision[];
  compiledKernels: KernelIR[];
}

const litNum = (e: IrExpr): number | null => (e.kind === "lit" && typeof e.value === "number" ? e.value : null);

function estimateElementCount(ir: KernelIR): number {
  if (ir.dispatch.kind === "2d") {
    return (litNum(ir.dispatch.countY) ?? 512) * (litNum(ir.dispatch.countX) ?? 512);
  }
  if (ir.dispatch.kind === "1d") {
    return litNum(ir.dispatch.countExpr) ?? (ir.params.some((p) => LARGE_PARAM_RE.test(p.name)) ? 250_000 : 10_000);
  }
  const firstLoop = ir.body.find((s) => s.kind === "for");
  if (firstLoop?.kind === "for") {
    return litNum(firstLoop.end) ?? (ir.params.some((p) => LARGE_SEQ_RE.test(p.name)) ? 250_000 : 8_000);
  }
  return 1;
}

function estimateCosts(ir: KernelIR, target: "gpu" | "wasm") {
  const elems = estimateElementCount(ir);
  const totalOps = elems * ir.estimatedOpsPerIter;
  const estJs = +(totalOps * JS_MS_PER_OP).toFixed(3);
  const estTarget = target === "gpu"
    ? +(GPU_IPC_FIXED_MS + totalOps * GPU_MS_PER_OP).toFixed(3)
    : +(totalOps * WASM_MS_PER_OP).toFixed(3);
  return { elems, estJs, estTarget };
}

function extractErrorReason(err: unknown): string {
  if (!(err instanceof Error)) return "non-kernel";
  const parts = err.message.split(" - ");
  return parts[parts.length - 1] || err.message || "non-kernel";
}

export function analyzeModuleAuto(code: string, fileName: string, enableAuto: boolean): AutoAnalysisResult {
  const sf = ts.createSourceFile(fileName, code, ts.ScriptTarget.ES2022, true, scriptKindForFile(fileName));
  const decisions: AutoDecision[] = [];
  const compiledKernels: KernelIR[] = [];

  const record = (
    fnName: string,
    target: AutoTarget,
    origin: "directive" | "auto",
    reason: string,
    ir: KernelIR | null,
    elems: number,
    estJs: number,
    estTarget: number
  ): void => {
    decisions.push({
      file: fileName,
      functionName: fnName,
      target,
      origin,
      reason,
      estimatedElements: elems,
      estimatedOpsPerIter: ir?.estimatedOpsPerIter ?? 1,
      estimatedJsMs: estJs,
      estimatedTargetMs: estTarget,
      escapes: ir?.escapes ?? [],
    });
  };

  for (const c of collectTopLevelFunctions(sf)) {
    const directive = detectDirective(c.body);

    // Functions with explicit directives always compile strictly so errors surface immediately.
    if (directive) {
      const ir = compileFunctionNodeToIR(sf, c.name, c.node, directive, "directive");
      const { elems, estJs, estTarget } = estimateCosts(ir, directive);
      compiledKernels.push(ir);
      record(c.name, directive, "directive", `Explicit "use ${directive}" directive (${ir.dispatch.kind})`, ir, elems, estJs, estTarget);
      continue;
    }

    if (!enableAuto) continue;

    // Auto mode compiles speculatively and keeps unsupported functions in JavaScript.
    let ir: KernelIR | null = null;
    let rejectReason = "";
    try {
      const candidateIr = compileFunctionNodeToIR(sf, c.name, c.node, "wasm", "auto");
      emitWasm(candidateIr);
      ir = candidateIr;
    } catch (err) {
      rejectReason = extractErrorReason(err);
    }

    if (!ir) {
      record(c.name, "dom", "auto", `Kept in JavaScript (${rejectReason})`, null, 1, 0.02, 0.02);
      continue;
    }

    const { elems, estJs, estTarget: estWasm } = estimateCosts(ir, "wasm");

    if (ir.dispatch.kind !== "sequential" && estJs >= GPU_IPC_CROSSOVER_MS) {
      let gpuIr: KernelIR | null = null;
      try {
        const candidateGpu = compileFunctionNodeToIR(sf, c.name, c.node, "gpu", "auto");
        emitWasm(candidateGpu);
        emitWgsl(candidateGpu);
        gpuIr = candidateGpu;
      } catch {
        gpuIr = null;
      }

      if (gpuIr) {
        const gpuCost = estimateCosts(gpuIr, "gpu");
        compiledKernels.push(gpuIr);
        record(
          c.name,
          "gpu",
          "auto",
          `Compiled to WebGPU: parallel ${gpuIr.dispatch.kind} loop (est JS ${estJs}ms >= ${GPU_IPC_CROSSOVER_MS}ms threshold)`,
          gpuIr,
          gpuCost.elems,
          estJs,
          gpuCost.estTarget
        );
        continue;
      }
    }

    if (estJs >= WASM_WORKER_CROSSOVER_MS) {
      compiledKernels.push(ir);
      record(
        c.name,
        "wasm",
        "auto",
        `Compiled to WebAssembly: est JS ${estJs}ms >= ${WASM_WORKER_CROSSOVER_MS}ms threshold (${ir.dispatch.kind})`,
        ir,
        elems,
        estJs,
        estWasm
      );
    } else {
      record(
        c.name,
        "dom",
        "auto",
        `Kept in JavaScript: est JS ${estJs}ms < ${WASM_WORKER_CROSSOVER_MS}ms threshold`,
        null,
        elems,
        estJs,
        estJs
      );
    }
  }

  return { decisions, compiledKernels };
}
