// Supported kernel syntax and typed intermediate representation (IR) for next-use-gpu.

export const KERNEL_GRAMMAR_EBNF = `
KernelModule   := FunctionDecl+
Directive      := '"use gpu"' | '"use wasm"'
FunctionDecl   := 'export'? 'function' Ident '(' ParamList? ')' (':' ReturnType)? '{' Directive Stmt* '}'
ParamList      := Param (',' Param)*
Param          := Ident ':' (BufferType | ScalarType)
BufferType     := 'Float32Array' | 'Int32Array' | 'Uint32Array'
ScalarType     := 'number' | 'boolean' | 'f32' | 'i32' | 'u32' | 'bool'
ReturnType     := 'void' | ScalarType
Stmt           := VarDecl | Assign | BufferStore | IfStmt | ForLoop | ReturnStmt
VarDecl        := ('const' | 'let') Ident (':' (ScalarType | BufferType))? '=' (Expr | ScratchAlloc) ';'
ScratchAlloc   := 'new' BufferType '(' IntLiteral ')'
Assign         := Ident ('=' | '+=' | '-=' | '*=' | '/=') Expr ';'
BufferStore    := Ident '[' Expr ']' ('=' | '+=' | '-=' | '*=' | '/=') Expr ';'
IfStmt         := 'if' '(' Expr ')' Block ('else' Block)?
ForLoop        := 'for' '(' 'let' Ident '=' Expr ';' Ident ('<' | '<=') Expr ';' Ident ('++' | '+=' PosIntLiteral) ')' Block
Expr           := Literal | Ident | BufferLoad | BinExpr | UnExpr | IntrinsicCall | Ternary
IntrinsicCall  := ('Math.abs' | 'Math.min' | 'Math.max' | 'Math.floor' | 'Math.ceil'
                  | 'Math.sqrt' | 'Math.sin' | 'Math.cos' | 'Math.imul' | 'Math.clz32'
                  | 'Math.fround' | 'clamp' | 'select') '(' ArgList ')'
`.trim();

export type KernelMode = "gpu" | "wasm";
export type ScalarType = "f32" | "i32" | "u32" | "bool";
export type BufferElemType = "f32" | "i32" | "u32";
export type BufferTypeName = "Float32Array" | "Int32Array" | "Uint32Array";
export type BufferAccess = "read" | "read_write";
export type EscapeKind = "scalar_reg" | "frame_arena" | "thread_slab" | "gpu_ring";

export type BinOp =
  | "+" | "-" | "*" | "/" | "%"
  | "&" | "|" | "^" | "<<" | ">>" | ">>>"
  | "==" | "!=" | "<" | "<=" | ">" | ">="
  | "&&" | "||";

export type UnOp = "-" | "!" | "~";

export type IntrinsicName =
  | "abs" | "min" | "max" | "floor" | "ceil" | "sqrt" | "sin" | "cos"
  | "imul" | "clz32" | "fround" | "clamp" | "select";

export interface SourceLoc {
  file: string;
  line: number;
  col: number;
}

export class CompileError extends Error {
  readonly code: string;
  readonly loc: SourceLoc;

  constructor(code: string, message: string, loc: SourceLoc) {
    super(`[next-use-gpu:${code}] ${loc.file}:${loc.line}:${loc.col} - ${message}`);
    this.name = "CompileError";
    this.code = code;
    this.loc = loc;
  }
}

export type IrExpr =
  | { kind: "lit"; scalarType: ScalarType; value: number | boolean }
  | { kind: "var"; name: string; scalarType: ScalarType }
  | { kind: "load"; buffer: string; elemType: BufferElemType; index: IrExpr }
  | { kind: "bin"; op: BinOp; left: IrExpr; right: IrExpr; scalarType: ScalarType }
  | { kind: "un"; op: UnOp; operand: IrExpr; scalarType: ScalarType }
  | { kind: "call"; fn: IntrinsicName; args: IrExpr[]; scalarType: ScalarType }
  | { kind: "cast"; expr: IrExpr; to: ScalarType }
  | { kind: "select"; cond: IrExpr; thenExpr: IrExpr; elseExpr: IrExpr; scalarType: ScalarType };

export type IrStmt =
  | { kind: "let"; name: string; scalarType: ScalarType; init: IrExpr; mutable: boolean }
  | { kind: "scratch"; name: string; elemType: BufferElemType; length: number; escape: EscapeKind }
  | { kind: "assign"; name: string; value: IrExpr }
  | { kind: "store"; buffer: string; elemType: BufferElemType; index: IrExpr; value: IrExpr }
  | { kind: "if"; cond: IrExpr; thenBody: IrStmt[]; elseBody: IrStmt[] }
  | { kind: "for"; iterVar: string; start: IrExpr; end: IrExpr; inclusive: boolean; step: IrExpr; body: IrStmt[] }
  | { kind: "return"; value: IrExpr | null };

export interface BufferParamIR {
  kind: "buffer";
  name: string;
  typeName: BufferTypeName;
  elemType: BufferElemType;
  access: BufferAccess;
  escape: EscapeKind;
}

export interface ScalarParamIR {
  kind: "scalar";
  name: string;
  scalarType: ScalarType;
  escape: "scalar_reg";
}

export type ParamIR = BufferParamIR | ScalarParamIR;

export interface EscapeEntry {
  name: string;
  kind: EscapeKind;
  bytes: number;
  reason: string;
}

export type ParallelDispatchIR =
  | { kind: "1d"; iterVar: string; countExpr: IrExpr; workgroupSize: 256; prefixStmts: IrStmt[]; body: IrStmt[] }
  | { kind: "2d"; iterY: string; countY: IrExpr; iterX: string; countX: IrExpr; workgroupX: 16; workgroupY: 16; prefixStmts: IrStmt[]; body: IrStmt[] }
  | { kind: "sequential" };

export interface KernelIR {
  name: string;
  mode: KernelMode;
  origin: "directive" | "auto";
  loc: SourceLoc;
  params: ParamIR[];
  returnType: ScalarType | "void";
  body: IrStmt[];
  escapes: EscapeEntry[];
  dispatch: ParallelDispatchIR;
  estimatedOpsPerIter: number;
}

export function bufferTypeToElem(t: BufferTypeName): BufferElemType {
  return t === "Float32Array" ? "f32" : t === "Int32Array" ? "i32" : "u32";
}

export function isBufferTypeName(s: string): s is BufferTypeName {
  return s === "Float32Array" || s === "Int32Array" || s === "Uint32Array";
}

export function exprType(e: IrExpr): ScalarType {
  return e.kind === "load" ? e.elemType : e.kind === "cast" ? e.to : e.scalarType;
}

export function isZeroUnitLoop(s: Extract<IrStmt, { kind: "for" }>): boolean {
  return !s.inclusive && s.start.kind === "lit" && s.start.value === 0 && s.step.kind === "lit" && s.step.value === 1;
}

export function walkExpr(e: IrExpr, onExpr: (node: IrExpr) => boolean | void): boolean {
  if (onExpr(e) === true) return true;
  switch (e.kind) {
    case "lit":
    case "var":
      return false;
    case "load":
      return walkExpr(e.index, onExpr);
    case "un":
      return walkExpr(e.operand, onExpr);
    case "cast":
      return walkExpr(e.expr, onExpr);
    case "bin":
      return walkExpr(e.left, onExpr) || walkExpr(e.right, onExpr);
    case "select":
      return walkExpr(e.cond, onExpr) || walkExpr(e.thenExpr, onExpr) || walkExpr(e.elseExpr, onExpr);
    case "call":
      return e.args.some((a) => walkExpr(a, onExpr));
  }
}

export function walkStmts(
  stmts: IrStmt[],
  onStmt?: (s: IrStmt) => boolean | void,
  onExpr?: (e: IrExpr) => boolean | void
): boolean {
  for (const s of stmts) {
    if (onStmt?.(s) === true) return true;
    if (s.kind === "let") {
      if (onExpr && walkExpr(s.init, onExpr)) return true;
    } else if (s.kind === "assign") {
      if (onExpr && walkExpr(s.value, onExpr)) return true;
    } else if (s.kind === "store") {
      if (onExpr && (walkExpr(s.index, onExpr) || walkExpr(s.value, onExpr))) return true;
    } else if (s.kind === "return") {
      if (onExpr && s.value && walkExpr(s.value, onExpr)) return true;
    } else if (s.kind === "if") {
      if (onExpr && walkExpr(s.cond, onExpr)) return true;
      if (walkStmts(s.thenBody, onStmt, onExpr) || walkStmts(s.elseBody, onStmt, onExpr)) return true;
    } else if (s.kind === "for") {
      if (onExpr && (walkExpr(s.start, onExpr) || walkExpr(s.end, onExpr) || walkExpr(s.step, onExpr))) return true;
      if (walkStmts(s.body, onStmt, onExpr)) return true;
    }
  }
  return false;
}
