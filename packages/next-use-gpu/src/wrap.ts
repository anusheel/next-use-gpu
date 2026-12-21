// Zero-config runtime wrappers: import { gpu, wasm } from "next-use-gpu".
// Compiles a plain JS/TS function on its first call using runtime argument types,
// caches the compiled Wasm SIMD + WGSL artifact per signature, and runs Wasm on every call.

import ts from "typescript";
import type { KernelMode } from "./ir.js";
import { detectWasmRelaxedSimd, detectWasmSimd128 } from "./probe.js";
import {
  WasmKernelRuntime,
  WasmResidentBuffer,
  compileKernelBundle,
  type CompiledKernelArtifact,
  type KernelArg,
} from "./runtime.js";

export interface KernelWrapOptions {
  /** Optional shared WasmKernelRuntime instance (defaults to a dedicated runtime per wrapper). */
  runtime?: WasmKernelRuntime;
  /** Fall back to running the original JS function if compilation fails at runtime. */
  fallbackToJs?: boolean;
}

export type WrappedKernel<F extends (...args: never[]) => unknown> = F & {
  /** Most recently compiled Wasm + WGSL artifact (null until first call). */
  readonly artifact: CompiledKernelArtifact | null;
  /** Runtime backing this wrapper (use `.runtime.allocResident(...)` for zero-copy buffers). */
  readonly runtime: WasmKernelRuntime;
};

type AnyFn = (...args: unknown[]) => unknown;

function inferArgTypeName(arg: unknown, index: number): string {
  const value = arg instanceof WasmResidentBuffer ? arg.view : arg;
  if (value instanceof Float32Array) return "Float32Array";
  if (value instanceof Int32Array) return "Int32Array";
  if (value instanceof Uint32Array) return "Uint32Array";
  if (typeof value === "boolean") return "boolean";
  if (typeof value === "number") return "number";
  throw new TypeError(`[next-use-gpu] Argument #${index} has unsupported type '${typeof value}'. Expected Float32Array, Int32Array, Uint32Array, number, or boolean.`);
}

function hasValueReturn(body: ts.Block): boolean {
  let found = false;
  const visit = (n: ts.Node): void => {
    if (found) return;
    if (ts.isFunctionLike(n)) return;
    if (ts.isReturnStatement(n) && n.expression) {
      found = true;
      return;
    }
    ts.forEachChild(n, visit);
  };
  ts.forEachChild(body, visit);
  return found;
}

function collectFloatAccumulators(body: ts.Block, floatBufs: Set<string>): Set<ts.VariableDeclaration> {
  // Bundlers (esbuild, SWC, Terser) strip `.0` from `let sum = 0.0` -> `let sum = 0`.
  // Annotate unannotated numeric `let` vars initialized to an int literal as `: f32` when
  // they are assigned float-typed values (for example `sum += vals[i] * vals[i]`) and never used as indices.
  const candidates = new Map<string, ts.VariableDeclaration>();
  const usedAsInt = new Set<string>();
  const assignedFloat = new Set<string>();

  const exprTouchesFloat = (e: ts.Expression): boolean => {
    let hit = false;
    const scan = (n: ts.Node): void => {
      if (hit) return;
      if (ts.isElementAccessExpression(n) && ts.isIdentifier(n.expression) && floatBufs.has(n.expression.text)) { hit = true; return; }
      if (ts.isNumericLiteral(n) && /[.\u0065E]/.test(n.getText())) { hit = true; return; }
      if (ts.isCallExpression(n) && ts.isPropertyAccessExpression(n.expression) && n.expression.expression.getText() === "Math" &&
          /^(sin|cos|sqrt|fround)$/.test(n.expression.name.text)) { hit = true; return; }
      ts.forEachChild(n, scan);
    };
    scan(e);
    return hit;
  };

  const walk = (n: ts.Node): void => {
    if (ts.isFunctionLike(n)) return;
    if (ts.isVariableStatement(n)) {
      for (const d of n.declarationList.declarations) {
        if (ts.isIdentifier(d.name) && !d.type && d.initializer && ts.isNumericLiteral(d.initializer)) {
          candidates.set(d.name.text, d);
        }
      }
    } else if (ts.isElementAccessExpression(n) && ts.isIdentifier(n.argumentExpression)) {
      usedAsInt.add(n.argumentExpression.text);
    } else if (ts.isBinaryExpression(n) && ts.isIdentifier(n.left) &&
      (n.operatorToken.kind === ts.SyntaxKind.EqualsToken ||
       n.operatorToken.kind === ts.SyntaxKind.PlusEqualsToken ||
       n.operatorToken.kind === ts.SyntaxKind.MinusEqualsToken ||
       n.operatorToken.kind === ts.SyntaxKind.AsteriskEqualsToken ||
       n.operatorToken.kind === ts.SyntaxKind.SlashEqualsToken)) {
      if (exprTouchesFloat(n.right) || n.operatorToken.kind === ts.SyntaxKind.SlashEqualsToken) {
        assignedFloat.add(n.left.text);
      }
    }
    ts.forEachChild(n, walk);
  };
  ts.forEachChild(body, walk);

  const out = new Set<ts.VariableDeclaration>();
  for (const [name, decl] of candidates) {
    if (assignedFloat.has(name) && !usedAsInt.has(name)) out.add(decl);
  }
  return out;
}

function buildTypedSource(fn: AnyFn, mode: KernelMode, argTypes: string[]): { source: string; name: string } {
  const raw = fn.toString().trim();
  const sf = ts.createSourceFile("inline.ts", `const __k__ = ${raw};`, ts.ScriptTarget.ES2022, true, ts.ScriptKind.TS);
  const st = sf.statements[0];
  const decl = st && ts.isVariableStatement(st) ? st.declarationList.declarations[0] : undefined;
  const init = decl?.initializer;
  if (!init || (!ts.isArrowFunction(init) && !ts.isFunctionExpression(init))) {
    throw new Error(`[next-use-gpu] ${mode}(fn) requires a plain function or arrow function.`);
  }
  if (init.parameters.length !== argTypes.length) {
    throw new Error(`[next-use-gpu] Kernel expected ${init.parameters.length} arguments, got ${argTypes.length}.`);
  }

  const floatBufs = new Set<string>();
  const paramsText = init.parameters.map((p, idx) => {
    if (!ts.isIdentifier(p.name)) {
      throw new Error(`[next-use-gpu] Destructured parameter at index ${idx} is not supported in ${mode}(fn).`);
    }
    const existingType = p.type ? p.type.getText(sf) : argTypes[idx]!;
    if (existingType === "Float32Array") floatBufs.add(p.name.text);
    return `${p.name.text}: ${existingType}`;
  }).join(", ");

  let bodyInner: string;
  let returnsValue: boolean;
  if (ts.isBlock(init.body)) {
    returnsValue = hasValueReturn(init.body);
    const bodyStart = init.body.getStart(sf) + 1;
    const bodyEnd = init.body.getEnd() - 1;
    let rawBody = sf.text.slice(bodyStart, bodyEnd);
    const floatDecls = [...collectFloatAccumulators(init.body, floatBufs)].sort((a, b) => b.name.getEnd() - a.name.getEnd());
    for (const d of floatDecls) {
      const relPos = d.name.getEnd() - bodyStart;
      rawBody = rawBody.slice(0, relPos) + ": f32" + rawBody.slice(relPos);
    }
    bodyInner = rawBody.replace(/^\s*["']use (gpu|wasm)["']\s*;?/, "");
  } else {
    returnsValue = true;
    bodyInner = `return (${init.body.getText(sf)});`;
  }

  const retType = init.type ? init.type.getText(sf) : (returnsValue ? "number" : "void");
  const rawName = (ts.isFunctionExpression(init) && init.name?.text) || fn.name || "kernel";
  const safeName = /^[A-Za-z_$][A-Za-z0-9_$]*$/.test(rawName) ? rawName : "kernel";
  const directive = mode === "gpu" ? "use gpu" : "use wasm";
  const source = `export function ${safeName}(${paramsText}): ${retType} {\n  "${directive}";\n${bodyInner}\n}`;
  return { source, name: safeName };
}

function compileForHost(source: string, fileName: string): CompiledKernelArtifact {
  const simd = detectWasmSimd128();
  const relaxed = simd && detectWasmRelaxedSimd();
  const tiers = [
    ...(relaxed ? [{ simd: true, relaxedSimd: true, unrollFactor: 4 as const }] : []),
    ...(simd ? [{ simd: true, relaxedSimd: false, unrollFactor: 2 as const }] : []),
    { simd: false, relaxedSimd: false, unrollFactor: 1 as const },
  ];
  let lastErr: unknown;
  for (const tier of tiers) {
    try {
      const k = compileKernelBundle(source, fileName, tier).kernels[0];
      if (k) return k;
    } catch (err) {
      lastErr = err;
      if (!tier.relaxedSimd) throw err;
    }
  }
  throw lastErr ?? new Error(`[next-use-gpu] Failed to compile ${fileName}.`);
}

function createWrapper<F extends (...args: never[]) => unknown>(
  fn: F,
  mode: KernelMode,
  opts: KernelWrapOptions = {}
): WrappedKernel<F> {
  const rawFn = fn as unknown as AnyFn;
  const rt = opts.runtime ?? new WasmKernelRuntime();
  const cache = new Map<string, CompiledKernelArtifact>();
  let lastArtifact: CompiledKernelArtifact | null = null;
  let fallbackActive = false;

  const wrapped = ((...args: unknown[]) => {
    if (fallbackActive) return rawFn(...args);
    const argTypes = args.map(inferArgTypeName);
    const sig = argTypes.join(",");
    let art = cache.get(sig);
    if (!art) {
      try {
        const { source, name } = buildTypedSource(rawFn, mode, argTypes);
        art = compileForHost(source, `${name}.${mode}.ts`);
        cache.set(sig, art);
      } catch (err) {
        if (opts.fallbackToJs) {
          fallbackActive = true;
          return rawFn(...args);
        }
        throw err;
      }
    }
    lastArtifact = art;
    const val = rt.runValue(art, args as KernelArg[]);
    if (art.ir.returnType === "void") return undefined;
    if (art.ir.returnType === "bool") return val !== 0;
    return val;
  }) as unknown as WrappedKernel<F>;

  Object.defineProperty(wrapped, "artifact", { get: () => lastArtifact, enumerable: true });
  Object.defineProperty(wrapped, "runtime", { get: () => rt, enumerable: true });
  return wrapped;
}

/** Zero-config wrapper that compiles a parallel void numeric loop to WebGPU WGSL + SIMD Wasm on first call. */
export function gpu<F extends (...args: never[]) => unknown>(fn: F, opts?: KernelWrapOptions): WrappedKernel<F> {
  return createWrapper(fn, "gpu", opts);
}

/** Zero-config wrapper that compiles a numeric loop or reduction to SIMD Wasm on first call. */
export function wasm<F extends (...args: never[]) => unknown>(fn: F, opts?: KernelWrapOptions): WrappedKernel<F> {
  return createWrapper(fn, "wasm", opts);
}
