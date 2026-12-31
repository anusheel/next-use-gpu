// Build-time source transformer for Webpack and Turbopack.
// Replaces compiled kernel function bodies with calls into WasmKernelRuntime and
// exports `__NEXT_USE_GPU_ARTIFACTS__` containing the compiled IR, Wasm, and WGSL.

import ts from "typescript";
import type { AutoDecision } from "./auto.js";
import { emitWasm, type WasmArtifact } from "./codegen-wasm.js";
import { collectTopLevelFunctions, scriptKindForFile } from "./frontend.js";
import { compileKernelBundle, type CompiledKernelArtifact } from "./runtime.js";

export interface TransformOptions {
  auto?: boolean;
  /** Module specifier for runtime imports (defaults to "next-use-gpu/runtime"). */
  runtimeImport?: string;
}

export interface TransformOutput {
  code: string;
  transformed: boolean;
  kernels: CompiledKernelArtifact[];
  decisions: AutoDecision[];
}

function findHeaderInsertPos(sf: ts.SourceFile): number {
  let pos = 0;
  for (const st of sf.statements) {
    if (
      (ts.isExpressionStatement(st) && ts.isStringLiteral(st.expression)) ||
      ts.isImportDeclaration(st) ||
      ts.isImportEqualsDeclaration(st)
    ) {
      pos = st.getEnd();
    } else {
      break;
    }
  }
  return pos;
}

function serializeWasmExpr(w: WasmArtifact): string {
  // Omit bulky WAT text from client bundles and pass base64 once through a compact helper.
  const { bytes: _bytes, wat: _wat, base64, ...meta } = w;
  return `__nextUseGpuMakeWasm__(${JSON.stringify(base64)}, ${JSON.stringify(meta)})`;
}

function serializeArtifactExpr(k: CompiledKernelArtifact, isTs: boolean): { expr: string; multiVariant: boolean } {
  // Emit Relaxed SIMD (4x unrolled), SIMD128 (2x unrolled), and scalar variants so
  // each runtime picks the fastest binary supported by its WebAssembly engine.
  // Skip any variant the build host cannot validate (for example Relaxed SIMD on Node < 22).
  const variants: WasmArtifact[] = [];
  const seen = new Set<string>();
  const addVariant = (v: WasmArtifact) => {
    if (!seen.has(v.base64)) {
      seen.add(v.base64);
      variants.push(v);
    }
  };
  for (const opts of [
    { simd: true, relaxedSimd: true, unrollFactor: 4 as const },
    { simd: true, relaxedSimd: false, unrollFactor: 2 as const },
    { simd: false, relaxedSimd: false, unrollFactor: 1 as const },
  ]) {
    try {
      addVariant(emitWasm(k.ir, opts));
    } catch {
      // Build host WebAssembly engine does not support this optional feature tier; keep safer tiers.
    }
  }
  if (variants.length === 0) addVariant(k.wasm);

  const multiVariant = variants.length > 1;
  const wasmExpr = multiVariant
    ? `__nextUseGpuSelectWasm__([${variants.map(serializeWasmExpr).join(", ")}])`
    : serializeWasmExpr(variants[0]!);
  const obj = `{ ir: ${JSON.stringify(k.ir)}, wasm: ${wasmExpr}, wgsl: ${JSON.stringify(k.wgsl)} }`;
  return { expr: isTs ? `(${obj} as unknown as __NextUseGpuArtifact__)` : obj, multiVariant };
}

export function transformSource(
  source: string,
  fileName: string,
  options: TransformOptions = {}
): TransformOutput {
  const hasDirective = /["']use (gpu|wasm)["']/.test(source);
  if (!hasDirective && !options.auto) {
    return { code: source, transformed: false, kernels: [], decisions: [] };
  }

  const { kernels, decisions } = compileKernelBundle(source, fileName, { auto: options.auto });
  if (kernels.length === 0) {
    return { code: source, transformed: false, kernels: [], decisions };
  }

  const sf = ts.createSourceFile(fileName, source, ts.ScriptTarget.ES2022, true, scriptKindForFile(fileName));
  const bodySpans = new Map(
    collectTopLevelFunctions(sf).map((f) => [f.name, { start: f.body.getStart(sf), end: f.body.getEnd() }])
  );
  const isTs = /\.tsx?$/i.test(fileName);
  const runtimeImport = options.runtimeImport ?? "next-use-gpu/runtime";

  const edits: Array<{ start: number; end: number; replacement: string }> = [];
  for (const k of kernels) {
    const span = bodySpans.get(k.ir.name);
    if (!span) continue;
    const args = k.ir.params.map((p) => p.name).join(", ");
    const call = `__getNextUseGpuWasmRuntime__().runValue(__NEXT_USE_GPU_ARTIFACTS__[${JSON.stringify(k.ir.name)}], [${args}])`;
    const bodyLine =
      k.ir.returnType === "void" ? `${call};` :
      k.ir.returnType === "bool" ? `return ${call} !== 0;` :
      `return ${call};`;
    edits.push({ start: span.start, end: span.end, replacement: `{\n  ${bodyLine}\n}` });
  }

  // Apply replacements from end to start so earlier source offsets stay valid.
  edits.sort((a, b) => b.start - a.start);
  let rewritten = source;
  for (const e of edits) {
    rewritten = rewritten.slice(0, e.start) + e.replacement + rewritten.slice(e.end);
  }

  const serialized = kernels.map((k) => ({ name: k.ir.name, ...serializeArtifactExpr(k, isTs) }));
  const usesSelect = serialized.some((s) => s.multiVariant);

  // Insert generated helpers after existing imports so top-level calls can invoke compiled kernels.
  const insertPos = findHeaderInsertPos(sf);
  const selectImport = usesSelect ? ", selectBestWasmArtifact as __nextUseGpuSelectWasm__" : "";
  const typeImport = isTs ? ", type CompiledKernelArtifact as __NextUseGpuArtifact__" : "";
  const headerImport = `import { WasmKernelRuntime as __NextUseGpuWasmRuntime__${selectImport}${typeImport} } from ${JSON.stringify(runtimeImport)};\n`;

  const wasmHelper = `function __nextUseGpuDecodeBase64__(b64${isTs ? ": string): Uint8Array" : ")"} {
  const g = globalThis${isTs ? " as { Buffer?: { from(s: string, enc: string): Uint8Array }; atob?: (s: string) => string }" : ""};
  if (typeof g.Buffer !== "undefined") return new Uint8Array(g.Buffer.from(b64, "base64"));
  const bin = g.atob${isTs ? "!" : ""}(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
function __nextUseGpuMakeWasm__(base64${isTs ? ": string, meta: Record<string, unknown>" : ", meta"}) {
  return { ...meta, base64, wat: "", bytes: __nextUseGpuDecodeBase64__(base64) };
}`;

  const runtimeGetter = `\nlet __NEXT_USE_GPU_WASM_RT__${isTs ? ": __NextUseGpuWasmRuntime__ | null" : ""} = null;\nfunction __getNextUseGpuWasmRuntime__()${isTs ? ": __NextUseGpuWasmRuntime__" : ""} {\n  return (__NEXT_USE_GPU_WASM_RT__ ??= new __NextUseGpuWasmRuntime__());\n}\n`;
  const entriesCode = serialized.map((s) => `  ${JSON.stringify(s.name)}: ${s.expr},`).join("\n");
  const hoistedBlock = `${headerImport}// [next-use-gpu] Compiled artifacts (${kernels.length} kernels)\n${wasmHelper}${runtimeGetter}\nexport const __NEXT_USE_GPU_ARTIFACTS__ = {\n${entriesCode}\n};\n`;

  const prefix = rewritten.slice(0, insertPos);
  const sep = prefix.length > 0 && !prefix.endsWith("\n") ? "\n" : "";
  return { code: prefix + sep + hoistedBlock + rewritten.slice(insertPos), transformed: true, kernels, decisions };
}
