// WebAssembly binary emitter with SIMD128 vectorization, Relaxed SIMD FMA,
// in-Wasm sin/cos, hoisted loop bounds checks, and zeroed scratch buffers.

import {
  CompileError,
  exprType,
  isZeroUnitLoop,
  walkExpr,
  walkStmts,
  type IrExpr,
  type IrStmt,
  type KernelIR,
  type ScalarType,
} from "./ir.js";

const VALTYPE_I32 = 0x7f;
const VALTYPE_F32 = 0x7d;
const VALTYPE_V128 = 0x7b;

// 3-part split of 2*pi for accurate f32 range reduction (< 3.6e-6 max error across 1M rows).
const INV_TWO_PI = Math.fround(1 / (2 * Math.PI));
const TWO_PI_HI = 6.283203125;
const TWO_PI_MID = Math.fround(2 * Math.PI - TWO_PI_HI);
const TWO_PI_LO = Math.fround(2 * Math.PI - TWO_PI_HI - TWO_PI_MID);
const TWO_PI_PARTS = [TWO_PI_HI, TWO_PI_MID, TWO_PI_LO] as const;

const PI_F32 = Math.fround(Math.PI);
const NEG_PI_F32 = Math.fround(-Math.PI);
const HALF_PI_F32 = Math.fround(Math.PI / 2);
const NEG_HALF_PI_F32 = Math.fround(-Math.PI / 2);

// 9th-order minimax sin polynomial coefficients on [-pi/2, pi/2] (highest degree first).
const SIN_HORNER_COEFFS = [
  Math.fround(0.0000027526), Math.fround(-0.000198409), Math.fround(0.0083333315), Math.fround(-0.16666667), 1.0,
] as const;

const F32_BIN_OPS: Record<string, [number, string]> = {
  "+": [0x92, "f32.add"], "-": [0x93, "f32.sub"], "*": [0x94, "f32.mul"], "/": [0x95, "f32.div"],
  "==": [0x5b, "f32.eq"], "!=": [0x5c, "f32.ne"], "<": [0x5d, "f32.lt"], ">": [0x5e, "f32.gt"],
  "<=": [0x5f, "f32.le"], ">=": [0x60, "f32.ge"],
};

// [signedByte, signedWat, unsignedByte, unsignedWat]
const I32_BIN_OPS: Record<string, [number, string, number, string]> = {
  "+": [0x6a, "i32.add", 0x6a, "i32.add"], "-": [0x6b, "i32.sub", 0x6b, "i32.sub"],
  "*": [0x6c, "i32.mul", 0x6c, "i32.mul"], "/": [0x6d, "i32.div_s", 0x6e, "i32.div_u"],
  "%": [0x6f, "i32.rem_s", 0x70, "i32.rem_u"], "&": [0x71, "i32.and", 0x71, "i32.and"],
  "|": [0x72, "i32.or", 0x72, "i32.or"], "^": [0x73, "i32.xor", 0x73, "i32.xor"],
  "<<": [0x74, "i32.shl", 0x74, "i32.shl"], ">>": [0x75, "i32.shr_s", 0x76, "i32.shr_u"],
  ">>>": [0x76, "i32.shr_u", 0x76, "i32.shr_u"], "==": [0x46, "i32.eq", 0x46, "i32.eq"],
  "!=": [0x47, "i32.ne", 0x47, "i32.ne"], "<": [0x48, "i32.lt_s", 0x49, "i32.lt_u"],
  ">": [0x4a, "i32.gt_s", 0x4b, "i32.gt_u"], "<=": [0x4c, "i32.le_s", 0x4d, "i32.le_u"],
  ">=": [0x4e, "i32.ge_s", 0x4f, "i32.ge_u"],
};

const SCALAR_UNARY_CALLS: Record<string, [number, string]> = {
  sqrt: [0x91, "f32.sqrt"], floor: [0x8e, "f32.floor"], ceil: [0x8d, "f32.ceil"], clz32: [0x67, "i32.clz"],
};

const V128_BIN_OPS: Record<string, [number, string]> = {
  "+": [0xe4, "f32x4.add"], "-": [0xe5, "f32x4.sub"], "*": [0xe6, "f32x4.mul"], "/": [0xe7, "f32x4.div"],
};

const V128_UNARY_CALLS: Record<string, [number, string]> = {
  abs: [0xe0, "f32x4.abs"], sqrt: [0xe3, "f32x4.sqrt"], floor: [0x68, "f32x4.floor"], ceil: [0x67, "f32x4.ceil"],
};

const SHUFFLE_SHIFT1 = [0, 1, 2, 3, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27];
const SHUFFLE_SHIFT2 = [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23];
const SHUFFLE_SPLAT3 = [12, 13, 14, 15, 12, 13, 14, 15, 12, 13, 14, 15, 12, 13, 14, 15];

function uleb(v: number): number[] {
  const out: number[] = [];
  let n = v >>> 0;
  do { let b = n & 0x7f; n >>>= 7; if (n !== 0) b |= 0x80; out.push(b); } while (n !== 0);
  return out;
}

function sleb(v: number): number[] {
  const out: number[] = [];
  let n = v | 0;
  for (;;) {
    const b = n & 0x7f;
    n >>= 7;
    if ((n === 0 && (b & 0x40) === 0) || (n === -1 && (b & 0x40) !== 0)) { out.push(b); return out; }
    out.push(b | 0x80);
  }
}

function f32Bytes(v: number): number[] {
  const buf = new ArrayBuffer(4);
  new DataView(buf).setFloat32(0, v, true);
  return [...new Uint8Array(buf)];
}

const f32x4ConstBytes = (a: number, b: number, c: number, d: number): number[] =>
  [...f32Bytes(a), ...f32Bytes(b), ...f32Bytes(c), ...f32Bytes(d)];
const strBytes = (s: string): number[] => { const raw = [...new TextEncoder().encode(s)]; return [...uleb(raw.length), ...raw]; };
const section = (id: number, payload: number[]): number[] => [id, ...uleb(payload.length), ...payload];
const scalarToWasmType = (t: ScalarType): number => (t === "f32" ? VALTYPE_F32 : VALTYPE_I32);
const watTypeName = (t: number): string => (t === VALTYPE_F32 ? "f32" : t === VALTYPE_V128 ? "v128" : "i32");
const isVarNamed = (e: IrExpr, name: string): boolean => e.kind === "var" && e.name === name;

export interface WasmCodegenOptions {
  /** Enable WebAssembly SIMD128 vectorization (defaults to `true`). Set `false` for scalar Wasm. */
  simd?: boolean;
  /** Emit Relaxed SIMD fused multiply-add instructions (`f32x4.relaxed_madd` / `relaxed_nmadd`). */
  relaxedSimd?: boolean;
  /** SIMD loop unroll factor: 1 (4 floats/iter), 2 (8 floats/iter), or 4 (16 floats/iter). */
  unrollFactor?: 1 | 2 | 4;
}

export interface WasmArtifact {
  bytes: Uint8Array;
  base64: string;
  wat: string;
  exportName: string;
  simdVectorized: boolean;
  relaxedSimdUsed: boolean;
  unrollFactor: 1 | 2 | 4;
  scratchBytes: number;
  usesTrigImports: boolean;
}

type BufferLenBound = { kind: "param"; idx: number; watName: string } | { kind: "const"; len: number };
interface TempLocal { idx: number; watName: string }
interface LocalInfo extends TempLocal { wasmType: number; scalarType: ScalarType | "ptr"; lenBound?: BufferLenBound }

const hasTrig = (stmts: IrStmt[]): boolean => walkStmts(stmts, undefined, (e) => e.kind === "call" && (e.fn === "sin" || e.fn === "cos"));
const exprHasLoad = (e: IrExpr): boolean => walkExpr(e, (n) => n.kind === "load");
const stmtsMayReturn = (stmts: IrStmt[]): boolean => walkStmts(stmts, (s) => s.kind === "return");
const collectExprVars = (e: IrExpr, out: Set<string>): void => { walkExpr(e, (n) => { if (n.kind === "var") out.add(n.name); }); };
const collectMutatedVars = (stmts: IrStmt[], out: Set<string>): void => {
  walkStmts(stmts, (s) => { if (s.kind === "assign") out.add(s.name); else if (s.kind === "for") out.add(s.iterVar); });
};

// Collect only unconditionally executed `buf[iterName]` accesses so hoisted bounds checks never
// trap on buffer reads/writes guarded by `if`, `?:`, `&&`/`||`, or an earlier conditional return.
function collectUnconditionalCanonicalBufs(stmts: IrStmt[], iterName: string, out: Set<string>): void {
  const scanExpr = (e: IrExpr): void => {
    if (e.kind === "load") { if (isVarNamed(e.index, iterName)) out.add(e.buffer); else scanExpr(e.index); }
    else if (e.kind === "un") scanExpr(e.operand);
    else if (e.kind === "cast") scanExpr(e.expr);
    else if (e.kind === "bin") { scanExpr(e.left); if (e.op !== "&&" && e.op !== "||") scanExpr(e.right); }
    else if (e.kind === "select") scanExpr(e.cond);
    else if (e.kind === "call") for (const a of e.args) scanExpr(a);
  };
  for (const s of stmts) {
    if (s.kind === "let") scanExpr(s.init);
    else if (s.kind === "assign") scanExpr(s.value);
    else if (s.kind === "store") { if (isVarNamed(s.index, iterName)) out.add(s.buffer); else scanExpr(s.index); scanExpr(s.value); }
    else if (s.kind === "if") { scanExpr(s.cond); if (stmtsMayReturn(s.thenBody) || stmtsMayReturn(s.elseBody)) return; }
    else if (s.kind === "for") { scanExpr(s.start); scanExpr(s.end); if (stmtsMayReturn(s.body)) return; }
    else if (s.kind === "return") { if (s.value) scanExpr(s.value); return; }
  }
}

// In-Wasm scalar sin(f32) -> f32 using 3-part 2*pi reduction, quadrant fold, and 9th-order Horner.
function buildFastSinBody(): number[] {
  const b: number[] = [0x01, 0x03, VALTYPE_F32]; // locals: $k=1, $y=2, $y2=3
  b.push(0x20, 0x00, 0x43, ...f32Bytes(INV_TWO_PI), 0x94, 0x90, 0x21, 0x01, 0x20, 0x00);
  for (const part of TWO_PI_PARTS) b.push(0x20, 0x01, 0x43, ...f32Bytes(part), 0x94, 0x93);
  b.push(0x21, 0x02);
  for (const [piVal, halfVal, cmpOp] of [[PI_F32, HALF_PI_F32, 0x5e], [NEG_PI_F32, NEG_HALF_PI_F32, 0x5d]] as const) {
    b.push(0x43, ...f32Bytes(piVal), 0x20, 0x02, 0x93, 0x20, 0x02, 0x20, 0x02, 0x43, ...f32Bytes(halfVal), cmpOp, 0x1b, 0x21, 0x02);
  }
  b.push(0x20, 0x02, 0x20, 0x02, 0x94, 0x21, 0x03, 0x20, 0x02, 0x43, ...f32Bytes(SIN_HORNER_COEFFS[0]));
  for (let i = 1; i < SIN_HORNER_COEFFS.length; i++) b.push(0x20, 0x03, 0x94, 0x43, ...f32Bytes(SIN_HORNER_COEFFS[i]!), 0x92);
  b.push(0x94, 0x0b);
  return b;
}

const buildFastCosBody = (sinFnIdx: number): number[] =>
  [0x00, 0x20, 0x00, 0x43, ...f32Bytes(HALF_PI_F32), 0x92, 0x10, ...uleb(sinFnIdx), 0x0b];

export function emitWasm(ir: KernelIR, opts: WasmCodegenOptions = {}): WasmArtifact {
  const usesTrig = hasTrig(ir.body);
  const useSimd = opts.simd !== false;
  const useRelaxedSimd = useSimd && Boolean(opts.relaxedSimd);
  const unrollFactor: 1 | 2 | 4 = opts.unrollFactor === 4 ? 4 : opts.unrollFactor === 2 ? 2 : 1;
  let relaxedSimdUsed = false;
  let simdVectorized = false;
  let scratchBytes = 0;
  let labelSeq = 0;

  // ABI: user buffer pointers (i32) + scalars, hidden buffer lengths (__len_<buf>), then __arena_ptr.
  const paramTypes: number[] = [];
  const paramNames: string[] = [];
  const scopeStack: Array<Map<string, LocalInfo>> = [new Map()];

  for (const p of ir.params) {
    const idx = paramTypes.length;
    const watName = `$${p.name}`;
    const wt = p.kind === "buffer" ? VALTYPE_I32 : scalarToWasmType(p.scalarType);
    paramTypes.push(wt);
    paramNames.push(watName);
    scopeStack[0]!.set(p.name, { idx, wasmType: wt, scalarType: p.kind === "buffer" ? "ptr" : p.scalarType, watName });
  }
  for (const p of ir.params) {
    if (p.kind === "buffer") {
      const lenIdx = paramTypes.length;
      const lenWatName = `$__len_${p.name}`;
      paramTypes.push(VALTYPE_I32);
      paramNames.push(lenWatName);
      scopeStack[0]!.get(p.name)!.lenBound = { kind: "param", idx: lenIdx, watName: lenWatName };
    }
  }
  const arenaParamIdx = paramTypes.length;
  paramTypes.push(VALTYPE_I32);
  paramNames.push("$__arena_ptr");
  scopeStack[0]!.set("__arena_ptr", { idx: arenaParamIdx, wasmType: VALTYPE_I32, scalarType: "ptr", watName: "$__arena_ptr" });

  const extraLocals: number[] = [];
  const extraLocalWatNames: string[] = [];
  const allocTemp = (wasmType: number, hint = "tmp"): TempLocal => {
    const idx = paramTypes.length + extraLocals.length;
    const watName = `$${hint}_${idx}`;
    extraLocals.push(wasmType);
    extraLocalWatNames.push(watName);
    return { idx, watName };
  };
  const declareLocal = (name: string, wasmType: number, scalarType: ScalarType | "ptr"): LocalInfo => {
    const info: LocalInfo = { ...allocTemp(wasmType, name), wasmType, scalarType };
    scopeStack[scopeStack.length - 1]!.set(name, info);
    return info;
  };
  const lookupLocal = (name: string): LocalInfo | undefined => {
    for (let i = scopeStack.length - 1; i >= 0; i--) { const f = scopeStack[i]!.get(name); if (f) return f; }
    return undefined;
  };
  const withScope = <T>(fn: () => T): T => { scopeStack.push(new Map()); try { return fn(); } finally { scopeStack.pop(); } };

  // --- Bytecode + WAT emitter primitives ---
  const code: number[] = [];
  const watLines: string[] = [];
  let watDepth = 2;
  const wat = (line: string): void => { watLines.push(`${"  ".repeat(watDepth)}${line}`); };
  const op = (bytes: number | number[], mnemonic: string): void => {
    if (typeof bytes === "number") code.push(bytes); else code.push(...bytes);
    wat(mnemonic);
  };
  const i32Const = (v: number): void => op([0x41, ...sleb(v)], `i32.const ${v}`);
  const f32Const = (v: number): void => op([0x43, ...f32Bytes(v)], `f32.const ${v}`);
  const localGet = (l: TempLocal): void => op([0x20, ...uleb(l.idx)], `local.get ${l.watName}`);
  const localSet = (l: TempLocal): void => op([0x21, ...uleb(l.idx)], `local.set ${l.watName}`);
  const localTee = (l: TempLocal): void => op([0x22, ...uleb(l.idx)], `local.tee ${l.watName}`);
  const v128Op = (subOp: number, mnemonic: string): void => op([0xfd, ...uleb(subOp)], mnemonic);
  const v128Const4 = (a: number, b: number, c: number, d: number): void =>
    op([0xfd, 0x0c, ...f32x4ConstBytes(a, b, c, d)], `v128.const f32x4 ${a} ${b} ${c} ${d}`);
  const v128SplatConst = (v: number): void => v128Const4(v, v, v, v);
  const v128Shuffle = (lanes: number[], label: string): void => op([0xfd, 0x0d, ...lanes], `i8x16.shuffle ${label}`);
  const emitVecMadd = (): void => { v128Op(0x105, "f32x4.relaxed_madd"); relaxedSimdUsed = true; };
  const emitVecNmadd = (): void => { v128Op(0x106, "f32x4.relaxed_nmadd"); relaxedSimdUsed = true; };

  const emitIf = (resType: number, thenFn: () => void, elseFn?: () => void): void => {
    op([0x04, resType], resType === 0x40 ? "if" : `if (result ${watTypeName(resType)})`);
    watDepth += 1; thenFn(); watDepth -= 1;
    if (elseFn) { op(0x05, "else"); watDepth += 1; elseFn(); watDepth -= 1; }
    op(0x0b, "end");
  };

  const emitTrapIf = (cmpByte: number, cmpWat: string): void => { op(cmpByte, cmpWat); emitIf(0x40, () => op(0x00, "unreachable")); };

  const emitCountedLoop = (breakLbl: string, loopLbl: string, iterLoc: TempLocal, limLoc: TempLocal | number, step: number, bodyFn: () => void): void => {
    op([0x02, 0x40], `block $${breakLbl}`); watDepth += 1;
    op([0x03, 0x40], `loop $${loopLbl}`); watDepth += 1;
    localGet(iterLoc);
    if (typeof limLoc === "number") i32Const(limLoc); else localGet(limLoc);
    op(0x4e, "i32.ge_s");
    op([0x0d, 0x01], `br_if $${breakLbl}`);
    bodyFn();
    localGet(iterLoc); i32Const(step); op(0x6a, "i32.add"); localSet(iterLoc);
    op([0x0c, 0x00], `br $${loopLbl}`);
    watDepth -= 1; op(0x0b, "end");
    watDepth -= 1; op(0x0b, "end");
  };

  const emitAlignedLimit = (endLoc: TempLocal, mask: number, dstLoc: TempLocal): void => {
    localGet(endLoc); i32Const(mask); op(0x71, "i32.and");
    i32Const(0); localGet(endLoc); i32Const(0); op(0x4a, "i32.gt_s");
    op(0x1b, "select"); localSet(dstLoc);
  };

  const emitElemAddr = (bufLoc: TempLocal, iterLoc: TempLocal): void => {
    localGet(bufLoc); localGet(iterLoc); i32Const(2); op(0x74, "i32.shl"); op(0x6a, "i32.add");
  };
  const v128Load = (bufLoc: TempLocal, iterLoc: TempLocal, byteOff = 0): void => {
    emitElemAddr(bufLoc, iterLoc);
    op([0xfd, 0x00, 0x02, ...uleb(byteOff)], byteOff ? `v128.load offset=${byteOff} align=4` : "v128.load align=4");
  };
  const v128Store = (byteOff = 0): void => {
    op([0xfd, 0x0b, 0x02, ...uleb(byteOff)], byteOff ? `v128.store offset=${byteOff} align=4` : "v128.store align=4");
  };

  // --- Hoisted loop bounds-check proofs ---
  const fnSinIdx = 0;
  const fnCosIdx = 1;
  let idxTmpLoc: TempLocal | null = null;
  const getIdxTmp = (): TempLocal => (idxTmpLoc ??= allocTemp(VALTYPE_I32, "idx"));

  const provenBoundsStack: Array<Map<string, string>> = [];
  const isBoundsProven = (bufName: string, indexExpr: IrExpr): boolean => {
    if (indexExpr.kind !== "var") return false;
    for (let i = provenBoundsStack.length - 1; i >= 0; i--) if (provenBoundsStack[i]!.get(bufName) === indexExpr.name) return true;
    return false;
  };
  const emitLenBound = (bound: BufferLenBound): void => {
    if (bound.kind === "param") op([0x20, ...uleb(bound.idx)], `local.get ${bound.watName}`);
    else i32Const(bound.len);
  };

  const emitBoundsCheckedAddr = (bufLoc: LocalInfo, bufName: string, indexExpr: IrExpr): void => {
    if (isBoundsProven(bufName, indexExpr)) {
      localGet(bufLoc); emitExpr(indexExpr); i32Const(2); op(0x74, "i32.shl"); op(0x6a, "i32.add");
      return;
    }
    if (!bufLoc.lenBound) throw new CompileError("E_WASM_MISSING_BOUND", `Missing length bound for buffer '${bufLoc.watName}'.`, ir.loc);
    const idxTmp = getIdxTmp();
    emitExpr(indexExpr); localTee(idxTmp); emitLenBound(bufLoc.lenBound);
    emitTrapIf(0x4f, "i32.ge_u"); // unsigned >= traps on both < 0 and >= len
    emitElemAddr(bufLoc, idxTmp);
  };

  const hoistBufferBounds = (bufNames: Iterable<string>, iterName: string, endLoc: TempLocal, trapOnNegative = false): Map<string, string> => {
    const proof = new Map<string, string>();
    for (const bName of bufNames) {
      const bLoc = lookupLocal(bName);
      if (!bLoc?.lenBound) continue;
      const check = () => { localGet(endLoc); emitLenBound(bLoc.lenBound!); emitTrapIf(0x4b, "i32.gt_u"); };
      if (trapOnNegative) check();
      else { localGet(endLoc); i32Const(0); op(0x4a, "i32.gt_s"); emitIf(0x40, check); }
      proof.set(bName, iterName);
    }
    return proof;
  };

  const withBoundsProof = (proof: Map<string, string>, fn: () => void): void => {
    if (proof.size === 0) { fn(); return; }
    provenBoundsStack.push(proof);
    try { fn(); } finally { provenBoundsStack.pop(); }
  };

  const emitScalarTail = (prefix: string, lbl: number, iterLoc: TempLocal, endLoc: TempLocal, body: IrStmt[], proof: Map<string, string>): void =>
    withBoundsProof(proof, () => emitCountedLoop(`${prefix}_break_${lbl}`, `${prefix}_${lbl}`, iterLoc, endLoc, 1, () => withScope(() => emitStmts(body))));

  const emitIntSelectCmp = (tA: TempLocal, tB: TempLocal, opKey: "<" | ">", unsigned: boolean): void => {
    const cmp = I32_BIN_OPS[opKey]!;
    localGet(tA); localGet(tB); localGet(tA); localGet(tB);
    op(unsigned ? cmp[2] : cmp[0], unsigned ? cmp[3] : cmp[1]);
    op(0x1b, "select");
  };

  // --- Scalar expression emitter ---
  const emitExpr = (e: IrExpr): void => {
    switch (e.kind) {
      case "lit":
        if (e.scalarType === "f32") f32Const(Number(e.value));
        else i32Const(e.scalarType === "bool" ? (e.value ? 1 : 0) : Math.trunc(Number(e.value)) | 0);
        break;
      case "var": {
        const loc = lookupLocal(e.name);
        if (!loc) throw new CompileError("E_WASM_UNBOUND_VAR", `Unbound local '${e.name}'.`, ir.loc);
        localGet(loc);
        break;
      }
      case "load": {
        const bufLoc = lookupLocal(e.buffer);
        if (!bufLoc) throw new CompileError("E_WASM_UNBOUND_BUF", `Unbound buffer '${e.buffer}'.`, ir.loc);
        emitBoundsCheckedAddr(bufLoc, e.buffer, e.index);
        op(e.elemType === "f32" ? [0x2a, 0x02, 0x00] : [0x28, 0x02, 0x00], e.elemType === "f32" ? "f32.load" : "i32.load");
        break;
      }
      case "un":
        if (e.op === "-") {
          if (e.scalarType === "f32") { emitExpr(e.operand); op(0x8c, "f32.neg"); }
          else { i32Const(0); emitExpr(e.operand); op(0x6b, "i32.sub"); }
        } else if (e.op === "!") {
          emitExpr(e.operand);
          if (exprType(e.operand) === "f32") { f32Const(0); op(0x5b, "f32.eq"); } else op(0x45, "i32.eqz");
        } else { emitExpr(e.operand); i32Const(-1); op(0x73, "i32.xor"); }
        break;
      case "cast": {
        const from = exprType(e.expr);
        emitExpr(e.expr);
        if (from === e.to) break;
        if (e.to === "f32") op(from === "u32" ? 0xb3 : 0xb2, from === "u32" ? "f32.convert_i32_u" : "f32.convert_i32_s");
        else if (e.to === "i32" && from === "f32") op(0xa8, "i32.trunc_f32_s");
        else if (e.to === "u32" && from === "f32") op(0xa9, "i32.trunc_f32_u");
        else if (e.to === "bool") { if (from === "f32") { f32Const(0); op(0x5c, "f32.ne"); } else { i32Const(0); op(0x47, "i32.ne"); } }
        break;
      }
      case "select":
        emitExpr(e.cond);
        emitIf(scalarToWasmType(e.scalarType), () => emitExpr(e.thenExpr), () => emitExpr(e.elseExpr));
        break;
      case "bin": {
        if (e.op === "&&") { emitExpr(e.left); emitIf(VALTYPE_I32, () => emitExpr(e.right), () => i32Const(0)); break; }
        if (e.op === "||") { emitExpr(e.left); emitIf(VALTYPE_I32, () => i32Const(1), () => emitExpr(e.right)); break; }
        const lt = exprType(e.left);
        emitExpr(e.left); emitExpr(e.right);
        if (lt === "f32") {
          const entry = F32_BIN_OPS[e.op];
          if (!entry) throw new CompileError("E_WASM_FLOAT_OP", `Unsupported f32 binary op '${e.op}'.`, ir.loc);
          op(entry[0], entry[1]);
        } else {
          const entry = I32_BIN_OPS[e.op]!;
          const u = lt === "u32";
          op(u ? entry[2] : entry[0], u ? entry[3] : entry[1]);
        }
        break;
      }
      case "call": {
        const st = e.scalarType;
        const unary = SCALAR_UNARY_CALLS[e.fn];
        if (unary) { emitExpr(e.args[0]!); op(unary[0], unary[1]); }
        else if (e.fn === "fround") emitExpr(e.args[0]!);
        else if (e.fn === "imul") { emitExpr(e.args[0]!); emitExpr(e.args[1]!); op(0x6c, "i32.mul"); }
        else if (e.fn === "sin" || e.fn === "cos") { emitExpr(e.args[0]!); op([0x10, ...uleb(e.fn === "sin" ? fnSinIdx : fnCosIdx)], `call $${e.fn}`); }
        else if (e.fn === "abs") {
          emitExpr(e.args[0]!);
          if (st === "f32") op(0x8b, "f32.abs");
          else if (st === "i32") {
            const t = allocTemp(VALTYPE_I32, "abs");
            localTee(t); i32Const(0); localGet(t); op(0x6b, "i32.sub"); localGet(t); i32Const(0); op(0x4e, "i32.ge_s"); op(0x1b, "select");
          }
        } else if (e.fn === "min" || e.fn === "max") {
          const isMin = e.fn === "min";
          if (st === "f32") { emitExpr(e.args[0]!); emitExpr(e.args[1]!); op(isMin ? 0x96 : 0x97, isMin ? "f32.min" : "f32.max"); }
          else {
            const [tA, tB] = [allocTemp(VALTYPE_I32, `${e.fn}A`), allocTemp(VALTYPE_I32, `${e.fn}B`)];
            emitExpr(e.args[0]!); localSet(tA); emitExpr(e.args[1]!); localSet(tB);
            emitIntSelectCmp(tA, tB, isMin ? "<" : ">", st === "u32");
          }
        } else if (e.fn === "clamp") {
          if (st === "f32") { emitExpr(e.args[0]!); emitExpr(e.args[1]!); op(0x97, "f32.max"); emitExpr(e.args[2]!); op(0x96, "f32.min"); }
          else {
            const [tA, tB] = [allocTemp(VALTYPE_I32, "clampA"), allocTemp(VALTYPE_I32, "clampB")];
            emitExpr(e.args[0]!); localSet(tA); emitExpr(e.args[1]!); localSet(tB);
            emitIntSelectCmp(tA, tB, ">", st === "u32"); localSet(tA);
            emitExpr(e.args[2]!); localSet(tB); emitIntSelectCmp(tA, tB, "<", st === "u32");
          }
        }
        break;
      }
    }
  };

  // --- 4-wide SIMD128 inline sin(v) and vector expression emitter ---
  const emitVecSin = (vX: TempLocal, vK: TempLocal, vY: TempLocal, vY2: TempLocal): void => {
    localSet(vX); localGet(vX); v128SplatConst(INV_TWO_PI); v128Op(0xe6, "f32x4.mul"); v128Op(0x6a, "f32x4.nearest"); localSet(vK);
    if (useRelaxedSimd) {
      for (let i = 0; i < TWO_PI_PARTS.length; i++) {
        localGet(vK); v128SplatConst(TWO_PI_PARTS[i]!); localGet(i === 0 ? vX : vY); emitVecNmadd(); localSet(vY);
      }
    } else {
      localGet(vX);
      for (const part of TWO_PI_PARTS) { localGet(vK); v128SplatConst(part); v128Op(0xe6, "f32x4.mul"); v128Op(0xe5, "f32x4.sub"); }
      localSet(vY);
    }
    for (const [piVal, halfVal, cmpOp, cmpWat] of [[PI_F32, HALF_PI_F32, 0x44, "f32x4.gt"], [NEG_PI_F32, NEG_HALF_PI_F32, 0x43, "f32x4.lt"]] as const) {
      v128SplatConst(piVal); localGet(vY); v128Op(0xe5, "f32x4.sub");
      localGet(vY); localGet(vY); v128SplatConst(halfVal); v128Op(cmpOp, cmpWat);
      v128Op(0x52, "v128.bitselect"); localSet(vY);
    }
    localGet(vY); localGet(vY); v128Op(0xe6, "f32x4.mul"); localSet(vY2);
    localGet(vY); v128SplatConst(SIN_HORNER_COEFFS[0]);
    for (let i = 1; i < SIN_HORNER_COEFFS.length; i++) {
      localGet(vY2);
      if (useRelaxedSimd) { v128SplatConst(SIN_HORNER_COEFFS[i]!); emitVecMadd(); }
      else { v128Op(0xe6, "f32x4.mul"); v128SplatConst(SIN_HORNER_COEFFS[i]!); v128Op(0xe4, "f32x4.add"); }
    }
    v128Op(0xe6, "f32x4.mul");
  };

  const emitVecExpr = (
    e: IrExpr, laneOff: number, iterLoc: TempLocal, vecLocals: Map<string, TempLocal>,
    getTrigTemps?: () => { vX: TempLocal; vK: TempLocal; vY: TempLocal; vY2: TempLocal }
  ): void => {
    const rec = (sub: IrExpr) => emitVecExpr(sub, laneOff, iterLoc, vecLocals, getTrigTemps);
    switch (e.kind) {
      case "lit": v128SplatConst(Number(e.value)); break;
      case "var": {
        const vl = vecLocals.get(e.name);
        if (vl) localGet(vl); else { localGet(lookupLocal(e.name)!); v128Op(0x13, "f32x4.splat"); }
        break;
      }
      case "cast":
        if (e.expr.kind === "load" && (e.expr.elemType === "u32" || e.expr.elemType === "i32")) {
          v128Load(lookupLocal(e.expr.buffer)!, iterLoc, laneOff * 4);
          v128Op(e.expr.elemType === "u32" ? 0xfb : 0xfa, e.expr.elemType === "u32" ? "f32x4.convert_i32x4_u" : "f32x4.convert_i32x4_s");
        } else {
          localGet(iterLoc); op(0xb2, "f32.convert_i32_s"); v128Op(0x13, "f32x4.splat");
          v128Const4(laneOff, laneOff + 1, laneOff + 2, laneOff + 3); v128Op(0xe4, "f32x4.add");
        }
        break;
      case "load": v128Load(lookupLocal(e.buffer)!, iterLoc, laneOff * 4); break;
      case "un": rec(e.operand); v128Op(0xe1, "f32x4.neg"); break;
      case "bin": {
        // Fuse `a * b + c` -> relaxed_madd and `c - a * b` -> relaxed_nmadd when Relaxed SIMD is enabled.
        if (useRelaxedSimd && e.op === "+") {
          if (e.left.kind === "bin" && e.left.op === "*") { rec(e.left.left); rec(e.left.right); rec(e.right); emitVecMadd(); break; }
          if (e.right.kind === "bin" && e.right.op === "*") { rec(e.right.left); rec(e.right.right); rec(e.left); emitVecMadd(); break; }
        }
        if (useRelaxedSimd && e.op === "-" && e.right.kind === "bin" && e.right.op === "*") {
          rec(e.right.left); rec(e.right.right); rec(e.left); emitVecNmadd(); break;
        }
        rec(e.left); rec(e.right);
        const [subOp, mnemonic] = V128_BIN_OPS[e.op]!;
        v128Op(subOp, mnemonic);
        break;
      }
      case "call": {
        const unary = V128_UNARY_CALLS[e.fn];
        if (unary) { rec(e.args[0]!); v128Op(unary[0], unary[1]); }
        else if (e.fn === "fround") rec(e.args[0]!);
        else if (e.fn === "min" || e.fn === "max") {
          rec(e.args[0]!); rec(e.args[1]!); v128Op(e.fn === "min" ? 0xe8 : 0xe9, e.fn === "min" ? "f32x4.min" : "f32x4.max");
        } else if (e.fn === "clamp") {
          rec(e.args[0]!); rec(e.args[1]!); v128Op(0xe9, "f32x4.max"); rec(e.args[2]!); v128Op(0xe8, "f32x4.min");
        } else if ((e.fn === "sin" || e.fn === "cos") && getTrigTemps) {
          const tt = getTrigTemps();
          rec(e.args[0]!);
          if (e.fn === "cos") { v128SplatConst(HALF_PI_F32); v128Op(0xe4, "f32x4.add"); }
          emitVecSin(tt.vX, tt.vK, tt.vY, tt.vY2);
        }
        break;
      }
    }
  };

  // --- 1. 4-wide elementwise SIMD128 loop (with optional 2x/4x unrolling and Relaxed FMA) ---
  const tryEmitSimd128Loop = (loop: Extract<IrStmt, { kind: "for" }>, trapOnNegative: boolean): boolean => {
    if (!useSimd || !isZeroUnitLoop(loop) || exprHasLoad(loop.end)) return false;
    if (loop.end.kind === "lit" && Number(loop.end.value) <= 32) return false;

    const iterName = loop.iterVar;
    const vecLetNames = new Set<string>();
    const accessedBufs = new Set<string>();
    let hasStore = false;

    const isVecF32 = (e: IrExpr): boolean => {
      if (e.kind === "lit") return e.scalarType === "f32";
      if (e.kind === "var") return vecLetNames.has(e.name) || lookupLocal(e.name)?.scalarType === "f32";
      if (e.kind === "cast") {
        if (e.to !== "f32") return false;
        if (isVarNamed(e.expr, iterName)) return true;
        if (e.expr.kind === "load" && (e.expr.elemType === "u32" || e.expr.elemType === "i32") && isVarNamed(e.expr.index, iterName)) {
          accessedBufs.add(e.expr.buffer); return true;
        }
        return false;
      }
      if (e.kind === "load") {
        if (e.elemType !== "f32" || !isVarNamed(e.index, iterName)) return false;
        accessedBufs.add(e.buffer); return true;
      }
      if (e.kind === "un") return e.op === "-" && e.scalarType === "f32" && isVecF32(e.operand);
      if (e.kind === "bin") return e.scalarType === "f32" && e.op in V128_BIN_OPS && isVecF32(e.left) && isVecF32(e.right);
      return e.kind === "call" && e.scalarType === "f32" &&
        (e.fn in V128_UNARY_CALLS || ["fround", "min", "max", "clamp", "sin", "cos"].includes(e.fn)) && e.args.every(isVecF32);
    };

    for (const st of loop.body) {
      if (st.kind === "let") { if (st.scalarType !== "f32" || !isVecF32(st.init)) return false; vecLetNames.add(st.name); }
      else if (st.kind === "store") {
        if (st.elemType !== "f32" || !isVarNamed(st.index, iterName) || !isVecF32(st.value)) return false;
        accessedBufs.add(st.buffer); hasStore = true;
      } else return false;
    }
    if (!hasStore) return false;

    const lbl = labelSeq++;
    withScope(() => {
      const iterLoc = declareLocal(iterName, VALTYPE_I32, "i32");
      const [endLoc, simdLimLoc] = [allocTemp(VALTYPE_I32, "end"), allocTemp(VALTYPE_I32, "simdLim")];
      let trigTemps: { vX: TempLocal; vK: TempLocal; vY: TempLocal; vY2: TempLocal } | null = null;
      const getTrigTemps = () => (trigTemps ??= {
        vX: allocTemp(VALTYPE_V128, "vx"), vK: allocTemp(VALTYPE_V128, "vk"),
        vY: allocTemp(VALTYPE_V128, "vy"), vY2: allocTemp(VALTYPE_V128, "vy2"),
      });
      const vecLocals = new Map([...vecLetNames].map((n) => [n, allocTemp(VALTYPE_V128, `v_${n}`)]));
      const vecStep = 4 * unrollFactor;
      const unrollLimLoc = unrollFactor > 1 ? allocTemp(VALTYPE_I32, "unrollLim") : null;

      wat(`;; ${vecStep}-wide SIMD128 loop (f32x4 x${unrollFactor}${useRelaxedSimd ? " + Relaxed FMA" : ""}) + scalar tail`);
      emitExpr(loop.end); localSet(endLoc);

      const proof = hoistBufferBounds(accessedBufs, iterName, endLoc, trapOnNegative);
      emitAlignedLimit(endLoc, -4, simdLimLoc);
      if (unrollLimLoc) emitAlignedLimit(endLoc, -vecStep, unrollLimLoc);
      i32Const(0); localSet(iterLoc);

      const emitSlice = (laneOff: number): void => {
        for (const st of loop.body) {
          if (st.kind === "let") { emitVecExpr(st.init, laneOff, iterLoc, vecLocals, getTrigTemps); localSet(vecLocals.get(st.name)!); }
          else if (st.kind === "store") { emitElemAddr(lookupLocal(st.buffer)!, iterLoc); emitVecExpr(st.value, laneOff, iterLoc, vecLocals, getTrigTemps); v128Store(laneOff * 4); }
        }
      };

      if (unrollLimLoc) {
        emitCountedLoop(`simd_unroll_break_${lbl}`, `simd_vec${vecStep}_${lbl}`, iterLoc, unrollLimLoc, vecStep, () => {
          for (let u = 0; u < unrollFactor; u++) emitSlice(u * 4);
        });
      }
      emitCountedLoop(`simd_break_${lbl}`, `simd_vec4_${lbl}`, iterLoc, simdLimLoc, 4, () => emitSlice(0));
      emitScalarTail("tail", lbl, iterLoc, endLoc, loop.body, proof);
    });

    simdVectorized = true;
    return true;
  };

  // --- 2. 4-wide SIMD128 exclusive prefix-sum loop (`out[i] = acc; acc += in[i];`) ---
  const tryEmitSimdPrefixSumLoop = (st: Extract<IrStmt, { kind: "for" }>): boolean => {
    if (!useSimd || !isZeroUnitLoop(st) || exprHasLoad(st.end) || st.body.length !== 2) return false;
    const iterName = st.iterVar;
    const [s0, s1] = [st.body[0]!, st.body[1]!];
    if (s0.kind !== "store" || s0.elemType !== "f32" || !isVarNamed(s0.index, iterName) || s0.value.kind !== "var") return false;
    const accName = s0.value.name;
    const accLoc = lookupLocal(accName);
    if (!accLoc || accLoc.scalarType !== "f32" || s1.kind !== "assign" || s1.name !== accName || s1.value.kind !== "bin" || s1.value.op !== "+") return false;

    const inLoad = isVarNamed(s1.value.left, accName) && s1.value.right.kind === "load" ? s1.value.right :
      isVarNamed(s1.value.right, accName) && s1.value.left.kind === "load" ? s1.value.left : null;
    if (!inLoad || inLoad.elemType !== "f32" || !isVarNamed(inLoad.index, iterName)) return false;
    const [inBufLoc, outBufLoc] = [lookupLocal(inLoad.buffer), lookupLocal(s0.buffer)];
    if (!inBufLoc || !outBufLoc) return false;

    const lbl = labelSeq++;
    withScope(() => {
      const iterLoc = declareLocal(iterName, VALTYPE_I32, "i32");
      const [endLoc, simdLimLoc] = [allocTemp(VALTYPE_I32, "psEnd"), allocTemp(VALTYPE_I32, "psLim")];
      const [vZero, vCarry, vIn, vStep1, vInc] = ["psZero", "psCarry", "psIn", "psStep1", "psInc"].map((n) => allocTemp(VALTYPE_V128, n)) as [TempLocal, TempLocal, TempLocal, TempLocal, TempLocal];

      wat(`;; 4-wide SIMD128 exclusive prefix-sum loop + scalar tail`);
      emitExpr(st.end); localSet(endLoc);

      const proof = hoistBufferBounds([inLoad.buffer, s0.buffer], iterName, endLoc);
      emitAlignedLimit(endLoc, -4, simdLimLoc);
      v128SplatConst(0); localSet(vZero);
      localGet(accLoc); v128Op(0x13, "f32x4.splat"); localSet(vCarry);
      i32Const(0); localSet(iterLoc);

      emitCountedLoop(`ps_break_${lbl}`, `ps_vec4_${lbl}`, iterLoc, simdLimLoc, 4, () => {
        v128Load(inBufLoc, iterLoc); localSet(vIn);
        localGet(vIn); localGet(vZero); localGet(vIn); v128Shuffle(SHUFFLE_SHIFT1, "shift1"); v128Op(0xe4, "f32x4.add"); localSet(vStep1);
        localGet(vStep1); localGet(vZero); localGet(vStep1); v128Shuffle(SHUFFLE_SHIFT2, "shift2"); v128Op(0xe4, "f32x4.add"); localSet(vInc);
        emitElemAddr(outBufLoc, iterLoc);
        localGet(vCarry); localGet(vZero); localGet(vInc); v128Shuffle(SHUFFLE_SHIFT1, "shift1"); v128Op(0xe4, "f32x4.add"); v128Store();
        localGet(vCarry); localGet(vInc); localGet(vInc); v128Shuffle(SHUFFLE_SPLAT3, "splat3"); v128Op(0xe4, "f32x4.add"); localSet(vCarry);
      });

      localGet(vCarry); op([0xfd, 0x1f, 0x00], "f32x4.extract_lane 0"); localSet(accLoc);
      emitScalarTail("ps_tail", lbl, iterLoc, endLoc, st.body, proof);
    });

    simdVectorized = true;
    return true;
  };

  // --- 3. 4-wide SIMD128 bitmask pre-filter (`if ((in[i] & mask) == mask) { ... } else { out[i] = 0; }`) ---
  const tryEmitSimdBitmaskFilterLoop = (st: Extract<IrStmt, { kind: "for" }>): boolean => {
    if (!useSimd || !isZeroUnitLoop(st) || exprHasLoad(st.end) || st.body.length !== 2) return false;
    const iterName = st.iterVar;
    const [s0, s1] = [st.body[0]!, st.body[1]!];
    if (s0.kind !== "let" || s0.init.kind !== "load" || (s0.init.elemType !== "u32" && s0.init.elemType !== "i32") ||
      !isVarNamed(s0.init.index, iterName) || s1.kind !== "if" || s1.elseBody.length !== 1) return false;

    const cond = s1.cond;
    if (cond.kind !== "bin" || cond.op !== "==" || cond.left.kind !== "bin" || cond.left.op !== "&" ||
      !isVarNamed(cond.left.left, s0.name) || cond.left.right.kind !== "var" || cond.right.kind !== "var" ||
      cond.left.right.name !== cond.right.name) return false;

    const maskVarName = cond.right.name;
    const maskLoc = lookupLocal(maskVarName);
    const elseSt = s1.elseBody[0]!;
    if (!maskLoc || (maskLoc.scalarType !== "u32" && maskLoc.scalarType !== "i32") ||
      elseSt.kind !== "store" || (elseSt.elemType !== "i32" && elseSt.elemType !== "u32") ||
      !isVarNamed(elseSt.index, iterName) || elseSt.value.kind !== "lit" || Number(elseSt.value.value) !== 0) return false;

    const [inBufName, outBufName] = [s0.init.buffer, elseSt.buffer];
    const [inBufLoc, outBufLoc] = [lookupLocal(inBufName), lookupLocal(outBufName)];
    if (!inBufLoc || !outBufLoc || inBufName === outBufName) return false;

    const mutatedInThen = new Set<string>();
    collectMutatedVars(s1.thenBody, mutatedInThen);
    if (mutatedInThen.has(iterName) || mutatedInThen.has(maskVarName)) return false;

    const allBufs = new Set<string>([inBufName, outBufName]);
    walkStmts(
      s1.thenBody,
      (stmt) => { if (stmt.kind === "store" && isVarNamed(stmt.index, iterName)) allBufs.add(stmt.buffer); },
      (e) => { if (e.kind === "load" && isVarNamed(e.index, iterName)) allBufs.add(e.buffer); }
    );

    const lbl = labelSeq++;
    withScope(() => {
      const iterLoc = declareLocal(iterName, VALTYPE_I32, "i32");
      const [endLoc, simdLimLoc, baseLoc, chunkLimLoc] = ["bmEnd", "bmLim", "bmBase", "bmChunkLim"].map((n) => allocTemp(VALTYPE_I32, n)) as [TempLocal, TempLocal, TempLocal, TempLocal];
      const [vMask, vZero] = [allocTemp(VALTYPE_V128, "bmMask"), allocTemp(VALTYPE_V128, "bmZero")];

      wat(`;; 4-wide SIMD128 bitmask pre-filter loop + scalar tail`);
      emitExpr(st.end); localSet(endLoc);

      const proof = hoistBufferBounds(allBufs, iterName, endLoc);
      withBoundsProof(proof, () => {
        emitAlignedLimit(endLoc, -4, simdLimLoc);
        localGet(maskLoc); v128Op(0x11, "i32x4.splat"); localSet(vMask);
        v128SplatConst(0); localSet(vZero);
        i32Const(0); localSet(iterLoc);

        emitCountedLoop(`bm_break_${lbl}`, `bm_vec4_${lbl}`, iterLoc, simdLimLoc, 4, () => {
          v128Load(inBufLoc, iterLoc);
          localGet(vMask); v128Op(0x4e, "v128.and");
          localGet(vMask); v128Op(0x37, "i32x4.eq");
          v128Op(0x53, "v128.any_true");
          emitIf(
            0x40,
            () => {
              localGet(iterLoc); localSet(baseLoc);
              localGet(baseLoc); i32Const(4); op(0x6a, "i32.add"); localSet(chunkLimLoc);
              emitCountedLoop(`bm_hit_break_${lbl}`, `bm_hit_${lbl}`, iterLoc, chunkLimLoc, 1, () => withScope(() => emitStmts(st.body)));
              localGet(baseLoc); localSet(iterLoc);
            },
            () => { emitElemAddr(outBufLoc, iterLoc); localGet(vZero); v128Store(); }
          );
        });
        emitCountedLoop(`bm_tail_break_${lbl}`, `bm_tail_${lbl}`, iterLoc, endLoc, 1, () => withScope(() => emitStmts(st.body)));
      });
    });

    simdVectorized = true;
    return true;
  };

  // --- 4. 8-lane SIMD128 scratch reduction (`lane = i & 7; acc[lane + slot] += expr;`) ---
  const tryEmitSimdLaneReductionLoop = (st: Extract<IrStmt, { kind: "for" }>): boolean => {
    if (!useSimd || !isZeroUnitLoop(st) || exprHasLoad(st.end) || st.body.length < 2) return false;
    const iterName = st.iterVar;
    const first = st.body[0]!;
    if (first.kind !== "let" || first.init.kind !== "bin" || first.init.op !== "&" ||
      !isVarNamed(first.init.left, iterName) || first.init.right.kind !== "lit" || Number(first.init.right.value) !== 7) return false;

    const laneVar = first.name;
    const f32Lets = new Map<string, IrExpr>();
    const accessedInputBufs = new Set<string>();
    const accumStores: Array<{ scratchBuf: string; baseSlot: number; addend: IrExpr }> = [];

    const isPureF32Input = (e: IrExpr): boolean => {
      if (e.kind === "lit") return e.scalarType === "f32";
      if (e.kind === "var") return f32Lets.has(e.name) || lookupLocal(e.name)?.scalarType === "f32";
      if (e.kind === "load") {
        if (e.elemType !== "f32" || !isVarNamed(e.index, iterName)) return false;
        accessedInputBufs.add(e.buffer); return true;
      }
      return e.kind === "bin" && e.scalarType === "f32" && e.op in V128_BIN_OPS && isPureF32Input(e.left) && isPureF32Input(e.right);
    };

    const parseLaneSlot = (idx: IrExpr): number | null => {
      if (isVarNamed(idx, laneVar)) return 0;
      if (idx.kind === "bin" && idx.op === "+" && isVarNamed(idx.left, laneVar) && idx.right.kind === "lit") {
        const n = Number(idx.right.value);
        return Number.isInteger(n) && n >= 0 ? n : null;
      }
      return null;
    };

    for (let i = 1; i < st.body.length; i++) {
      const stmt = st.body[i]!;
      if (stmt.kind === "let") { if (stmt.scalarType !== "f32" || !isPureF32Input(stmt.init)) return false; f32Lets.set(stmt.name, stmt.init); }
      else if (stmt.kind === "store") {
        const slot = stmt.elemType === "f32" ? parseLaneSlot(stmt.index) : null;
        const sLoc = slot !== null ? lookupLocal(stmt.buffer) : undefined;
        if (slot === null || !sLoc || sLoc.lenBound?.kind !== "const" || slot + 8 > sLoc.lenBound.len) return false;
        if (stmt.value.kind !== "bin" || stmt.value.op !== "+") return false;
        const lhs = stmt.value.left;
        if (lhs.kind !== "load" || lhs.buffer !== stmt.buffer || parseLaneSlot(lhs.index) !== slot || !isPureF32Input(stmt.value.right)) return false;
        accumStores.push({ scratchBuf: stmt.buffer, baseSlot: slot, addend: stmt.value.right });
      } else return false;
    }
    if (accumStores.length === 0) return false;

    for (let i = 0; i < accumStores.length; i++) {
      const a = accumStores[i]!;
      if (accessedInputBufs.has(a.scratchBuf)) return false;
      for (let j = i + 1; j < accumStores.length; j++) {
        const b = accumStores[j]!;
        if (a.scratchBuf === b.scratchBuf && a.baseSlot < b.baseSlot + 8 && b.baseSlot < a.baseSlot + 8) return false;
      }
    }

    const lbl = labelSeq++;
    const use16Unroll = unrollFactor === 4;

    withScope(() => {
      const iterLoc = declareLocal(iterName, VALTYPE_I32, "i32");
      const [endLoc, simd8LimLoc] = [allocTemp(VALTYPE_I32, "redEnd"), allocTemp(VALTYPE_I32, "redLim8")];
      const unroll16LimLoc = use16Unroll ? allocTemp(VALTYPE_I32, "redUnrollLim16") : null;
      const vecLets = new Map([...f32Lets.keys()].map((n) => [n, allocTemp(VALTYPE_V128, `vr_${n}`)]));
      const vAccs = accumStores.map((_, k) => ({
        lo0: allocTemp(VALTYPE_V128, `vacc_${k}_lo0`), hi0: allocTemp(VALTYPE_V128, `vacc_${k}_hi0`),
        lo1: use16Unroll ? allocTemp(VALTYPE_V128, `vacc_${k}_lo1`) : null,
        hi1: use16Unroll ? allocTemp(VALTYPE_V128, `vacc_${k}_hi1`) : null,
      }));

      wat(`;; ${use16Unroll ? 16 : 8}-wide 8-lane SIMD128 reduction (f32x4 x${unrollFactor}${useRelaxedSimd ? " + Relaxed FMA" : ""}) + scalar tail`);
      emitExpr(st.end); localSet(endLoc);

      const proof = hoistBufferBounds(accessedInputBufs, iterName, endLoc);
      emitAlignedLimit(endLoc, -8, simd8LimLoc);
      if (unroll16LimLoc) emitAlignedLimit(endLoc, -16, unroll16LimLoc);

      const emitHalfAddr = (sLoc: TempLocal, byteOff: number) => { localGet(sLoc); i32Const(byteOff); op(0x6a, "i32.add"); };

      for (let k = 0; k < accumStores.length; k++) {
        const s = accumStores[k]!;
        const sLoc = lookupLocal(s.scratchBuf)!;
        const acc = vAccs[k]!;
        for (const [byteOff, dst] of [[s.baseSlot * 4, acc.lo0], [(s.baseSlot + 4) * 4, acc.hi0]] as const) {
          emitHalfAddr(sLoc, byteOff); op([0xfd, 0x00, 0x02, 0x00], "v128.load align=4"); localSet(dst);
        }
        if (acc.lo1 && acc.hi1) { v128SplatConst(0); localSet(acc.lo1); v128SplatConst(0); localSet(acc.hi1); }
      }
      i32Const(0); localSet(iterLoc);

      const emitHalfStep = (laneOff: number, pick: (a: (typeof vAccs)[number]) => TempLocal): void => {
        for (const [name, expr] of f32Lets) { emitVecExpr(expr, laneOff, iterLoc, vecLets); localSet(vecLets.get(name)!); }
        for (let k = 0; k < accumStores.length; k++) {
          const va = pick(vAccs[k]!);
          const addend = accumStores[k]!.addend;
          if (useRelaxedSimd && addend.kind === "bin" && addend.op === "*") {
            emitVecExpr(addend.left, laneOff, iterLoc, vecLets); emitVecExpr(addend.right, laneOff, iterLoc, vecLets); localGet(va); emitVecMadd();
          } else {
            localGet(va); emitVecExpr(addend, laneOff, iterLoc, vecLets); v128Op(0xe4, "f32x4.add");
          }
          localSet(va);
        }
      };

      if (unroll16LimLoc) {
        emitCountedLoop(`red_unroll_break_${lbl}`, `red_vec16_${lbl}`, iterLoc, unroll16LimLoc, 16, () => {
          emitHalfStep(0, (a) => a.lo0); emitHalfStep(4, (a) => a.hi0);
          emitHalfStep(8, (a) => a.lo1!); emitHalfStep(12, (a) => a.hi1!);
        });
        for (const acc of vAccs) {
          localGet(acc.lo0); localGet(acc.lo1!); v128Op(0xe4, "f32x4.add"); localSet(acc.lo0);
          localGet(acc.hi0); localGet(acc.hi1!); v128Op(0xe4, "f32x4.add"); localSet(acc.hi0);
        }
      }

      emitCountedLoop(`red_break_${lbl}`, `red_vec8_${lbl}`, iterLoc, simd8LimLoc, 8, () => {
        emitHalfStep(0, (a) => a.lo0); emitHalfStep(4, (a) => a.hi0);
      });

      for (let k = 0; k < accumStores.length; k++) {
        const s = accumStores[k]!;
        const sLoc = lookupLocal(s.scratchBuf)!;
        const acc = vAccs[k]!;
        for (const [byteOff, src] of [[s.baseSlot * 4, acc.lo0], [(s.baseSlot + 4) * 4, acc.hi0]] as const) {
          emitHalfAddr(sLoc, byteOff); localGet(src); v128Store();
        }
      }
      emitScalarTail("red_tail", lbl, iterLoc, endLoc, st.body, proof);
    });

    simdVectorized = true;
    return true;
  };

  // --- Statement emitter ---
  const emitStmts = (stmts: IrStmt[]): void => {
    for (const st of stmts) {
      switch (st.kind) {
        case "let":
          emitExpr(st.init);
          localSet(declareLocal(st.name, scalarToWasmType(st.scalarType), st.scalarType));
          break;
        case "scratch": {
          const off = (scratchBytes + 15) & ~15;
          const byteLen = st.length * 4;
          scratchBytes = off + byteLen;
          const loc = declareLocal(st.name, VALTYPE_I32, "ptr");
          loc.lenBound = { kind: "const", len: st.length };
          const zIdx = allocTemp(VALTYPE_I32, "zeroIdx");
          const zLbl = labelSeq++;

          wat(`;; Scratch buffer '${st.name}' = $__arena_ptr + ${off} (${byteLen}B, zeroed)`);
          op([0x20, ...uleb(arenaParamIdx)], "local.get $__arena_ptr"); i32Const(off); op(0x6a, "i32.add"); localSet(loc);
          i32Const(0); localSet(zIdx);
          emitCountedLoop(`zero_break_${zLbl}`, `zero_loop_${zLbl}`, zIdx, byteLen, 4, () => {
            localGet(loc); localGet(zIdx); op(0x6a, "i32.add"); i32Const(0); op([0x36, 0x02, 0x00], "i32.store");
          });
          break;
        }
        case "assign": {
          const loc = lookupLocal(st.name);
          if (!loc) throw new CompileError("E_WASM_UNBOUND_VAR", `Unbound local '${st.name}'.`, ir.loc);
          emitExpr(st.value); localSet(loc);
          break;
        }
        case "store": {
          const bufLoc = lookupLocal(st.buffer);
          if (!bufLoc) throw new CompileError("E_WASM_UNBOUND_BUF", `Unbound buffer '${st.buffer}'.`, ir.loc);
          emitBoundsCheckedAddr(bufLoc, st.buffer, st.index);
          emitExpr(st.value);
          op(st.elemType === "f32" ? [0x38, 0x02, 0x00] : [0x36, 0x02, 0x00], st.elemType === "f32" ? "f32.store" : "i32.store");
          break;
        }
        case "if":
          emitExpr(st.cond);
          emitIf(0x40, () => withScope(() => emitStmts(st.thenBody)), st.elseBody.length > 0 ? () => withScope(() => emitStmts(st.elseBody)) : undefined);
          break;
        case "for": {
          const isSoleTopLevelLoop = ir.body.length === 1 && ir.body[0] === st;
          if (tryEmitSimd128Loop(st, isSoleTopLevelLoop) || tryEmitSimdLaneReductionLoop(st) || tryEmitSimdPrefixSumLoop(st) || tryEmitSimdBitmaskFilterLoop(st)) break;

          const lbl = labelSeq++;
          const mutatedInBody = new Set<string>();
          collectMutatedVars(st.body, mutatedInBody);
          const endVars = new Set<string>();
          collectExprVars(st.end, endVars);
          const canHoistBounds = !st.inclusive && st.start.kind === "lit" && Number(st.start.value) === 0 &&
            st.step.kind === "lit" && Number(st.step.value) > 0 &&
            !exprHasLoad(st.end) && [...endVars].every((v) => !mutatedInBody.has(v)) && !mutatedInBody.has(st.iterVar);

          // Hoist bounds checks only for unconditionally accessed buffers already in scope.
          let proof = new Map<string, string>();
          let hoistedEndLoc: TempLocal | null = null;
          if (canHoistBounds) {
            const candidateBufs = new Set<string>();
            collectUnconditionalCanonicalBufs(st.body, st.iterVar, candidateBufs);
            const eligible = [...candidateBufs].filter((b) => lookupLocal(b)?.lenBound);
            if (eligible.length > 0) {
              hoistedEndLoc = allocTemp(VALTYPE_I32, "hoistedEnd");
              emitExpr(st.end); localSet(hoistedEndLoc);
              proof = hoistBufferBounds(eligible, st.iterVar, hoistedEndLoc);
            }
          }

          emitExpr(st.start);
          withScope(() => {
            const ivLoc = declareLocal(st.iterVar, VALTYPE_I32, "i32");
            localSet(ivLoc);
            withBoundsProof(proof, () => {
              op([0x02, 0x40], `block $break_${lbl}`); watDepth += 1;
              op([0x03, 0x40], `loop $loop_${lbl}`); watDepth += 1;
              localGet(ivLoc);
              if (hoistedEndLoc) localGet(hoistedEndLoc); else emitExpr(st.end);
              op(st.inclusive ? 0x4a : 0x4e, st.inclusive ? "i32.gt_s" : "i32.ge_s");
              op([0x0d, 0x01], `br_if $break_${lbl}`);

              emitStmts(st.body);

              // Overflow-safe increment: exit loop if (i + step) <= i in signed i32.
              const nextIdxLoc = allocTemp(VALTYPE_I32, "next");
              localGet(ivLoc); emitExpr(st.step); op(0x6a, "i32.add"); localTee(nextIdxLoc);
              localGet(ivLoc); op(0x4c, "i32.le_s"); op([0x0d, 0x01], `br_if $break_${lbl}`);
              localGet(nextIdxLoc); localSet(ivLoc);
              op([0x0c, 0x00], `br $loop_${lbl}`);
              watDepth -= 1; op(0x0b, "end");
              watDepth -= 1; op(0x0b, "end");
            });
          });
          break;
        }
        case "return":
          if (st.value) emitExpr(st.value);
          op(0x0f, "return");
          break;
      }
    }
  };

  emitStmts(ir.body);

  const retTypes: number[] = ir.returnType === "void" ? [] : [scalarToWasmType(ir.returnType)];
  if (retTypes.length === 1) { if (retTypes[0] === VALTYPE_F32) f32Const(0); else i32Const(0); }
  code.push(0x0b);

  // Assemble WebAssembly binary sections.
  const types: number[][] = [];
  if (usesTrig) types.push([0x60, 0x01, VALTYPE_F32, 0x01, VALTYPE_F32]);
  const kernelTypeIdx = types.length;
  types.push([0x60, ...uleb(paramTypes.length), ...paramTypes, ...uleb(retTypes.length), ...retTypes]);

  const localGroups: Array<[number, number]> = [];
  for (const lt of extraLocals) {
    const last = localGroups[localGroups.length - 1];
    if (last && last[1] === lt) last[0] += 1; else localGroups.push([1, lt]);
  }
  const kernelBodyBytes = [...uleb(localGroups.length), ...localGroups.flatMap(([cnt, t]) => [...uleb(cnt), t]), ...code];
  const funcTypeIndices = usesTrig ? [0, 0, kernelTypeIdx] : [kernelTypeIdx];
  const funcBodies = usesTrig ? [buildFastSinBody(), buildFastCosBody(fnSinIdx), kernelBodyBytes] : [kernelBodyBytes];

  const moduleBytes = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...section(1, [...uleb(types.length), ...types.flat()]),
    ...section(2, [0x01, ...strBytes("env"), ...strBytes("memory"), 0x02, 0x00, ...uleb(1)]),
    ...section(3, [...uleb(funcTypeIndices.length), ...funcTypeIndices.flatMap(uleb)]),
    ...section(7, [0x01, ...strBytes(ir.name), 0x00, ...uleb(usesTrig ? 2 : 0)]),
    ...section(10, [...uleb(funcBodies.length), ...funcBodies.flatMap((fb) => [...uleb(fb.length), ...fb])]),
  ]);

  if (!WebAssembly.validate(moduleBytes)) {
    throw new CompileError("E_WASM_VALIDATION_FAILED", `Generated WebAssembly binary for '${ir.name}' failed WebAssembly.validate().`, ir.loc);
  }

  const paramWat = paramTypes.map((t, i) => `(param ${paramNames[i]!} ${watTypeName(t)})`).join(" ");
  const retWat = retTypes.length ? ` (result ${watTypeName(retTypes[0]!)})` : "";
  const watOut = [
    `(module ;; generated by next-use-gpu (${moduleBytes.byteLength} bytes, valid WebAssembly, zero JS imports)`,
    `  (import "env" "memory" (memory 1))`,
    ...(usesTrig ? [
      `  (func $sin (param $x f32) (result f32) ;; in-Wasm f32 sin)`,
      `  (func $cos (param $x f32) (result f32) ;; in-Wasm f32 cos)`,
    ] : []),
    `  (func (export "${ir.name}") ${paramWat}${retWat}`,
    ...extraLocals.map((t, i) => `    (local ${extraLocalWatNames[i]!} ${watTypeName(t)})`),
    ...watLines,
    `  )`,
    `)`,
  ].join("\n");

  const base64 = typeof Buffer !== "undefined" ? Buffer.from(moduleBytes).toString("base64") : btoa(String.fromCharCode(...moduleBytes));

  return {
    bytes: moduleBytes, base64, wat: watOut, exportName: ir.name,
    simdVectorized, relaxedSimdUsed, unrollFactor: simdVectorized ? unrollFactor : 1,
    scratchBytes, usesTrigImports: false,
  };
}
