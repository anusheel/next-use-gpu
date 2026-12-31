// NVIDIA CUDA C++ kernel emitter for parallel 1D and 2D `"use gpu"` kernels.

import {
  CompileError,
  exprType,
  walkExpr,
  walkStmts,
  type BufferParamIR,
  type IrExpr,
  type IrStmt,
  type KernelIR,
  type ScalarParamIR,
  type ScalarType,
} from "./ir.js";

const CUDA_RESERVED = new Set([
  "alignas", "alignof", "auto", "bool", "break", "case", "catch", "char", "class",
  "const", "constexpr", "continue", "default", "delete", "do", "double", "else",
  "enum", "explicit", "extern", "false", "float", "for", "friend", "goto", "if",
  "inline", "int", "long", "mutable", "namespace", "new", "noexcept", "nullptr",
  "operator", "private", "protected", "public", "register", "return", "short",
  "signed", "sizeof", "static", "struct", "switch", "template", "this", "throw",
  "true", "try", "typedef", "typename", "union", "unsigned", "using", "virtual",
  "void", "volatile", "while", "int32_t", "uint32_t", "int64_t", "uint64_t",
  "threadIdx", "blockIdx", "blockDim", "gridDim", "gid_x", "gid_y",
]);

const SAFE_IDENT_RE = /^[a-zA-Z_][a-zA-Z0-9_]*$/;

function cudaScalarType(t: ScalarType): string {
  if (t === "f32") return "float";
  if (t === "i32") return "int32_t";
  if (t === "u32") return "uint32_t";
  return "bool";
}

function cudaParamScalarType(t: ScalarType): string {
  return t === "bool" ? "uint32_t" : cudaScalarType(t);
}

function allocUniqueCudaId(name: string, used: Set<string>, kernel: KernelIR, prefix = ""): string {
  if (!SAFE_IDENT_RE.test(name)) {
    throw new CompileError("E_CUDA_BAD_IDENT", `Unsafe CUDA identifier '${name}'.`, kernel.loc);
  }
  const base = prefix ? `${prefix}${name}` : CUDA_RESERVED.has(name) ? `v_${name}` : name;
  let candidate = base;
  let suffix = 1;
  while (used.has(candidate)) candidate = `${base}_${suffix++}`;
  used.add(candidate);
  return candidate;
}

export interface CudaArtifact {
  cuda: string;
  entryPoint: string;
  blockSize: [number, number, number];
  bufferParams: Array<{ name: string; elemType: string; access: "read" | "read_write" }>;
  scalarParams: Array<{ name: string; scalarType: ScalarType }>;
  referencedBuffers: string[];
  referencedScalars: string[];
}

function collectReferencedParams(
  stmts: IrStmt[],
  extraExprs: IrExpr[],
  paramBuffers: Set<string>,
  paramScalars: Set<string>
): { buffers: Set<string>; scalars: Set<string> } {
  const buffers = new Set<string>();
  const scalars = new Set<string>();
  const onExpr = (e: IrExpr): void => {
    if (e.kind === "var" && paramScalars.has(e.name)) scalars.add(e.name);
    else if (e.kind === "load" && paramBuffers.has(e.buffer)) buffers.add(e.buffer);
  };
  for (const e of extraExprs) walkExpr(e, onExpr);
  walkStmts(stmts, (s) => {
    if (s.kind === "store" && paramBuffers.has(s.buffer)) buffers.add(s.buffer);
  }, onExpr);
  return { buffers, scalars };
}

export function emitCuda(ir: KernelIR): CudaArtifact {
  if (ir.dispatch.kind === "sequential") {
    throw new CompileError("E_CUDA_NOT_PARALLEL", `Cannot emit CUDA for sequential kernel '${ir.name}'.`, ir.loc);
  }

  const allBuffers = ir.params.filter((p): p is BufferParamIR => p.kind === "buffer");
  const allScalars = ir.params.filter((p): p is ScalarParamIR => p.kind === "scalar");
  const countExprs = ir.dispatch.kind === "1d" ? [ir.dispatch.countExpr] : [ir.dispatch.countX, ir.dispatch.countY];
  const refs = collectReferencedParams(
    [...ir.dispatch.prefixStmts, ...ir.dispatch.body],
    countExprs,
    new Set(allBuffers.map((b) => b.name)),
    new Set(allScalars.map((s) => s.name))
  );

  const buffers = allBuffers.filter((b) => refs.buffers.has(b.name));
  const scalars = allScalars.filter((s) => refs.scalars.has(s.name));

  const usedIdents = new Set<string>(CUDA_RESERVED);
  const entryPoint = allocUniqueCudaId(ir.name, usedIdents, ir);
  const bufferMap = new Map<string, string>();
  const scalarParamMap = new Map<string, { id: string; scalarType: ScalarType }>();
  const localScopes: Array<Map<string, string>> = [new Map()];

  const declareLocalId = (raw: string): string => {
    const id = allocUniqueCudaId(raw, usedIdents, ir);
    localScopes[localScopes.length - 1]!.set(raw, id);
    return id;
  };
  const lookupLocalId = (raw: string): string => {
    for (let i = localScopes.length - 1; i >= 0; i--) {
      const found = localScopes[i]!.get(raw);
      if (found) return found;
    }
    return declareLocalId(raw);
  };
  const withScope = (fn: () => void): void => {
    localScopes.push(new Map());
    fn();
    localScopes.pop();
  };

  const paramDecls: string[] = [];
  const bufferParams: CudaArtifact["bufferParams"] = [];
  for (const b of buffers) {
    const id = allocUniqueCudaId(b.name, usedIdents, ir, "buf_");
    bufferMap.set(b.name, id);
    const qual = b.access === "read" ? "const " : "";
    paramDecls.push(`${qual}${cudaScalarType(b.elemType)}* __restrict__ ${id}`);
    bufferParams.push({ name: b.name, elemType: b.elemType, access: b.access });
  }
  const scalarParams: CudaArtifact["scalarParams"] = [];
  for (const s of scalars) {
    const id = allocUniqueCudaId(s.name, usedIdents, ir, "p_");
    scalarParamMap.set(s.name, { id, scalarType: s.scalarType });
    paramDecls.push(`${cudaParamScalarType(s.scalarType)} ${id}`);
    scalarParams.push({ name: s.name, scalarType: s.scalarType });
  }

  const lines: string[] = [
    `// Generated by next-use-gpu (CUDA backend) from ${ir.loc.file}:${ir.loc.line} (${ir.name})`,
    "#include <stdint.h>",
    "#include <math.h>",
    "",
    "static __device__ __forceinline__ float ug_clamp_f32(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }",
    "static __device__ __forceinline__ int32_t ug_clamp_i32(int32_t x, int32_t lo, int32_t hi) { return x < lo ? lo : (x > hi ? hi : x); }",
    "static __device__ __forceinline__ uint32_t ug_clamp_u32(uint32_t x, uint32_t lo, uint32_t hi) { return x < lo ? lo : (x > hi ? hi : x); }",
    "",
  ];

  const emitExpr = (e: IrExpr): string => {
    switch (e.kind) {
      case "lit":
        if (e.scalarType === "bool") return e.value ? "true" : "false";
        if (e.scalarType === "f32") {
          const s = Number(e.value).toString();
          return s.includes(".") || s.includes("e") || s.includes("E") ? `${s}f` : `${s}.0f`;
        }
        return e.scalarType === "u32" ? `${Math.trunc(Number(e.value)) >>> 0}u` : `${Math.trunc(Number(e.value)) | 0}`;
      case "var": {
        const sp = scalarParamMap.get(e.name);
        if (sp) return sp.scalarType === "bool" ? `(${sp.id} != 0u)` : sp.id;
        return lookupLocalId(e.name);
      }
      case "load":
        return `${bufferMap.get(e.buffer) ?? lookupLocalId(e.buffer)}[${emitExpr(e.index)}]`;
      case "un":
        return `(${e.op}(${emitExpr(e.operand)}))`;
      case "bin": {
        const l = emitExpr(e.left);
        const r = emitExpr(e.right);
        if (e.op === ">>>") return `((uint32_t)(${l}) >> ((uint32_t)(${r}) & 31u))`;
        if (e.op === "<<" || e.op === ">>") return `(${l} ${e.op} ((uint32_t)(${r}) & 31u))`;
        return `(${l} ${e.op} ${r})`;
      }
      case "cast": {
        const inner = emitExpr(e.expr);
        if (e.to === "bool") {
          const from = exprType(e.expr);
          if (from === "bool") return inner;
          return `(${inner} != ${from === "f32" ? "0.0f" : from === "u32" ? "0u" : "0"})`;
        }
        return `static_cast<${cudaScalarType(e.to)}>(${inner})`;
      }
      case "select":
        return `((${emitExpr(e.cond)}) ? (${emitExpr(e.thenExpr)}) : (${emitExpr(e.elseExpr)}))`;
      case "call": {
        const args = e.args.map(emitExpr);
        const ty = e.scalarType;
        switch (e.fn) {
          case "abs": return ty === "f32" ? `fabsf(${args[0]})` : `abs(${args[0]})`;
          case "min": return ty === "f32" ? `fminf(${args[0]}, ${args[1]})` : `((${args[0]}) < (${args[1]}) ? (${args[0]}) : (${args[1]}))`;
          case "max": return ty === "f32" ? `fmaxf(${args[0]}, ${args[1]})` : `((${args[0]}) > (${args[1]}) ? (${args[0]}) : (${args[1]}))`;
          case "floor": return `floorf(${args[0]})`;
          case "ceil": return `ceilf(${args[0]})`;
          case "sqrt": return `sqrtf(${args[0]})`;
          case "sin": return `sinf(${args[0]})`;
          case "cos": return `cosf(${args[0]})`;
          case "fround": return `static_cast<float>(${args[0]})`;
          case "imul": return `static_cast<int32_t>(static_cast<uint32_t>(${args[0]}) * static_cast<uint32_t>(${args[1]}))`;
          case "clz32": return `static_cast<int32_t>(__clz(static_cast<int32_t>(${args[0]})))`;
          case "clamp":
            return ty === "f32"
              ? `ug_clamp_f32(${args[0]}, ${args[1]}, ${args[2]})`
              : ty === "u32"
                ? `ug_clamp_u32(${args[0]}, ${args[1]}, ${args[2]})`
                : `ug_clamp_i32(${args[0]}, ${args[1]}, ${args[2]})`;
          case "select":
            return `((${args[0]}) ? (${args[1]}) : (${args[2]}))`;
        }
      }
    }
  };

  const emitStmts = (stmts: IrStmt[], indent: string): void => {
    for (const st of stmts) {
      switch (st.kind) {
        case "let": {
          const initExpr = emitExpr(st.init);
          const id = declareLocalId(st.name);
          lines.push(`${indent}${st.mutable ? "" : "const "}${cudaScalarType(st.scalarType)} ${id} = ${initExpr};`);
          break;
        }
        case "scratch": {
          const id = declareLocalId(st.name);
          bufferMap.set(st.name, id);
          lines.push(`${indent}${cudaScalarType(st.elemType)} ${id}[${st.length}];`);
          break;
        }
        case "assign":
          lines.push(`${indent}${lookupLocalId(st.name)} = ${emitExpr(st.value)};`);
          break;
        case "store":
          lines.push(`${indent}${bufferMap.get(st.buffer) ?? lookupLocalId(st.buffer)}[${emitExpr(st.index)}] = ${emitExpr(st.value)};`);
          break;
        case "if":
          lines.push(`${indent}if (${emitExpr(st.cond)}) {`);
          withScope(() => emitStmts(st.thenBody, indent + "  "));
          if (st.elseBody.length > 0) {
            lines.push(`${indent}} else {`);
            withScope(() => emitStmts(st.elseBody, indent + "  "));
          }
          lines.push(`${indent}}`);
          break;
        case "for": {
          const [startExpr, endExpr, stepExpr] = [emitExpr(st.start), emitExpr(st.end), emitExpr(st.step)];
          withScope(() => {
            const iv = declareLocalId(st.iterVar);
            lines.push(`${indent}for (int32_t ${iv} = ${startExpr}; ${iv} ${st.inclusive ? "<=" : "<"} ${endExpr}; ${iv} = ${iv} + ${stepExpr}) {`);
            emitStmts(st.body, indent + "  ");
            lines.push(`${indent}}`);
          });
          break;
        }
        case "return":
          lines.push(`${indent}return;`);
          break;
      }
    }
  };

  const blockSize: [number, number, number] =
    ir.dispatch.kind === "1d"
      ? [ir.dispatch.workgroupSize, 1, 1]
      : [ir.dispatch.workgroupX, ir.dispatch.workgroupY, 1];

  lines.push(
    `extern "C" __global__ void __launch_bounds__(${blockSize[0] * blockSize[1]}) ${entryPoint}(${paramDecls.join(", ")}) {`
  );
  emitStmts(ir.dispatch.prefixStmts, "  ");
  if (ir.dispatch.kind === "1d") {
    const iv = declareLocalId(ir.dispatch.iterVar);
    lines.push(
      `  const int32_t ${iv} = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);`,
      `  if (${iv} >= ${emitExpr(ir.dispatch.countExpr)}) return;`
    );
  } else {
    const ix = declareLocalId(ir.dispatch.iterX);
    const iy = declareLocalId(ir.dispatch.iterY);
    lines.push(
      `  const int32_t ${ix} = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);`,
      `  const int32_t ${iy} = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);`,
      `  if (${ix} >= ${emitExpr(ir.dispatch.countX)} || ${iy} >= ${emitExpr(ir.dispatch.countY)}) return;`
    );
  }
  emitStmts(ir.dispatch.body, "  ");
  lines.push("}");

  return {
    cuda: lines.join("\n") + "\n",
    entryPoint,
    blockSize,
    bufferParams,
    scalarParams,
    referencedBuffers: buffers.map((b) => b.name),
    referencedScalars: scalars.map((s) => s.name),
  };
}
