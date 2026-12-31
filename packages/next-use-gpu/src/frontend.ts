// TypeScript-to-IR compiler frontend for "use gpu" and "use wasm" kernels.

import ts from "typescript";
import {
  CompileError,
  bufferTypeToElem,
  exprType,
  isBufferTypeName,
  isZeroUnitLoop,
  walkExpr,
  walkStmts,
  type BinOp,
  type BufferElemType,
  type BufferParamIR,
  type BufferTypeName,
  type EscapeEntry,
  type IntrinsicName,
  type IrExpr,
  type IrStmt,
  type KernelIR,
  type KernelMode,
  type ParallelDispatchIR,
  type ParamIR,
  type ScalarType,
  type SourceLoc,
  type UnOp,
} from "./ir.js";

const FORBIDDEN_IDENTS = new Set([
  "window", "document", "globalThis", "self", "fetch", "XMLHttpRequest",
  "WebSocket", "console", "eval", "Function", "setTimeout", "setInterval",
  "localStorage", "sessionStorage", "navigator", "location", "process",
  "require", "module", "exports", "Reflect", "Proxy", "Symbol",
]);

// [minArgs, maxArgs, typingKind]
const MATH_INTRINSICS: Record<string, [number, number, "unary_float" | "int32" | "polymorphic"]> = {
  abs: [1, 1, "polymorphic"], min: [2, Infinity, "polymorphic"], max: [2, Infinity, "polymorphic"],
  floor: [1, 1, "unary_float"], ceil: [1, 1, "unary_float"], sqrt: [1, 1, "unary_float"],
  sin: [1, 1, "unary_float"], cos: [1, 1, "unary_float"], fround: [1, 1, "unary_float"],
  imul: [2, 2, "int32"], clz32: [1, 1, "int32"],
};

const BIN_OP_MAP: Partial<Record<ts.SyntaxKind, BinOp>> = {
  [ts.SyntaxKind.PlusToken]: "+", [ts.SyntaxKind.MinusToken]: "-",
  [ts.SyntaxKind.AsteriskToken]: "*", [ts.SyntaxKind.SlashToken]: "/", [ts.SyntaxKind.PercentToken]: "%",
  [ts.SyntaxKind.AmpersandToken]: "&", [ts.SyntaxKind.BarToken]: "|", [ts.SyntaxKind.CaretToken]: "^",
  [ts.SyntaxKind.LessThanLessThanToken]: "<<", [ts.SyntaxKind.GreaterThanGreaterThanToken]: ">>",
  [ts.SyntaxKind.GreaterThanGreaterThanGreaterThanToken]: ">>>",
  [ts.SyntaxKind.EqualsEqualsEqualsToken]: "==", [ts.SyntaxKind.EqualsEqualsToken]: "==",
  [ts.SyntaxKind.ExclamationEqualsEqualsToken]: "!=", [ts.SyntaxKind.ExclamationEqualsToken]: "!=",
  [ts.SyntaxKind.LessThanToken]: "<", [ts.SyntaxKind.LessThanEqualsToken]: "<=",
  [ts.SyntaxKind.GreaterThanToken]: ">", [ts.SyntaxKind.GreaterThanEqualsToken]: ">=",
  [ts.SyntaxKind.AmpersandAmpersandToken]: "&&", [ts.SyntaxKind.BarBarToken]: "||",
};

const COMPOUND_ASSIGN_MAP: Partial<Record<ts.SyntaxKind, BinOp>> = {
  [ts.SyntaxKind.PlusEqualsToken]: "+", [ts.SyntaxKind.MinusEqualsToken]: "-",
  [ts.SyntaxKind.AsteriskEqualsToken]: "*", [ts.SyntaxKind.SlashEqualsToken]: "/",
};

const INT_ONLY_TOKENS = new Set([
  ts.SyntaxKind.AmpersandToken, ts.SyntaxKind.BarToken, ts.SyntaxKind.CaretToken,
  ts.SyntaxKind.LessThanLessThanToken, ts.SyntaxKind.GreaterThanGreaterThanToken,
  ts.SyntaxKind.GreaterThanGreaterThanGreaterThanToken, ts.SyntaxKind.PercentToken,
]);

const BOOL_OPS = new Set<BinOp>(["==", "!=", "<", "<=", ">", ">=", "&&", "||"]);
const BITWISE_OPS = new Set<BinOp>(["&", "|", "^", "<<", ">>", ">>>"]);
const VALID_IDENT_RE = /^[a-zA-Z_][a-zA-Z0-9_]*$/;

export type KernelFnNode = ts.FunctionDeclaration | ts.FunctionExpression | ts.ArrowFunction;
export interface ParsedDirectiveFn { name: string; mode: KernelMode; node: KernelFnNode }
export interface TopLevelFunction { name: string; node: KernelFnNode; body: ts.Block }

export function scriptKindForFile(fileName: string): ts.ScriptKind {
  if (/\.tsx$/i.test(fileName)) return ts.ScriptKind.TSX;
  if (/\.jsx$/i.test(fileName)) return ts.ScriptKind.JSX;
  return /\.(m|c)?js$/i.test(fileName) ? ts.ScriptKind.JS : ts.ScriptKind.TS;
}

function getLoc(sf: ts.SourceFile, node: ts.Node): SourceLoc {
  const { line, character } = sf.getLineAndCharacterOfPosition(node.getStart(sf));
  return { file: sf.fileName, line: line + 1, col: character + 1 };
}

export function detectDirective(body: ts.Block): KernelMode | null {
  const first = body.statements[0];
  if (!first || !ts.isExpressionStatement(first) || !ts.isStringLiteral(first.expression)) return null;
  return first.expression.text === "use gpu" ? "gpu" : first.expression.text === "use wasm" ? "wasm" : null;
}

function extractFunctions(node: ts.Node, out: TopLevelFunction[]): void {
  if (ts.isFunctionDeclaration(node) && node.name && node.body) {
    out.push({ name: node.name.text, node, body: node.body });
  } else if (ts.isVariableStatement(node)) {
    for (const decl of node.declarationList.declarations) {
      if (
        ts.isIdentifier(decl.name) && decl.initializer &&
        (ts.isArrowFunction(decl.initializer) || ts.isFunctionExpression(decl.initializer)) &&
        ts.isBlock(decl.initializer.body)
      ) {
        out.push({ name: decl.name.text, node: decl.initializer, body: decl.initializer.body });
      }
    }
  }
}

export function collectTopLevelFunctions(sf: ts.SourceFile): TopLevelFunction[] {
  const out: TopLevelFunction[] = [];
  for (const st of sf.statements) extractFunctions(st, out);
  return out;
}

export function findDirectiveFunctions(sf: ts.SourceFile): ParsedDirectiveFn[] {
  const out: ParsedDirectiveFn[] = [];
  const visit = (node: ts.Node) => {
    const found: TopLevelFunction[] = [];
    extractFunctions(node, found);
    for (const f of found) {
      const mode = detectDirective(f.body);
      if (mode) out.push({ name: f.name, mode, node: f.node });
    }
    ts.forEachChild(node, visit);
  };
  visit(sf);
  return out;
}

function parseScalarTypeNode(typeNode: ts.TypeNode | undefined, name: string, sf: ts.SourceFile, owner: ts.Node): ScalarType {
  if (!typeNode) throw new CompileError("E_MISSING_TYPE", `Parameter '${name}' must have an explicit type annotation.`, getLoc(sf, owner));
  if (typeNode.kind === ts.SyntaxKind.AnyKeyword || typeNode.kind === ts.SyntaxKind.UnknownKeyword) {
    throw new CompileError("E_FORBIDDEN_ANY", `Type 'any'/'unknown' is not allowed on '${name}'.`, getLoc(sf, typeNode));
  }
  if (typeNode.kind === ts.SyntaxKind.BooleanKeyword) return "bool";
  if (typeNode.kind === ts.SyntaxKind.NumberKeyword) return "f32";
  if (ts.isTypeReferenceNode(typeNode) && ts.isIdentifier(typeNode.typeName)) {
    const t = typeNode.typeName.text;
    if (t === "f32" || t === "i32" || t === "u32" || t === "bool") return t;
  }
  throw new CompileError(
    "E_UNSUPPORTED_TYPE",
    `Unsupported type '${typeNode.getText(sf)}' on '${name}'. Allowed: Float32Array, Int32Array, Uint32Array, number, boolean, f32, i32, u32, bool.`,
    getLoc(sf, typeNode)
  );
}

interface VarBinding { scalarType: ScalarType; mutable: boolean; isLoopIter: boolean }
interface BufferBinding { elemType: BufferElemType; written: boolean }

class ScopeEnv {
  private readonly frames: Array<{ vars: Map<string, VarBinding>; buffers: Map<string, BufferBinding> }> = [{ vars: new Map(), buffers: new Map() }];
  readonly paramBuffers = new Map<string, BufferBinding>();
  constructor(private readonly fnName: string) {}

  withScope<T>(fn: () => T): T {
    this.frames.push({ vars: new Map(), buffers: new Map() });
    try { return fn(); } finally { this.frames.pop(); }
  }
  lookupVar(name: string): VarBinding | undefined {
    for (let i = this.frames.length - 1; i >= 0; i--) { const v = this.frames[i]!.vars.get(name); if (v) return v; }
    return undefined;
  }
  lookupBuffer(name: string): BufferBinding | undefined {
    for (let i = this.frames.length - 1; i >= 0; i--) { const b = this.frames[i]!.buffers.get(name); if (b) return b; }
    return undefined;
  }
  private assertUnique(name: string, label: string, loc: SourceLoc): void {
    if (this.lookupVar(name) || this.lookupBuffer(name)) {
      throw new CompileError("E_SHADOW_FORBIDDEN", `${label} '${name}' shadows an outer binding in '${this.fnName}'.`, loc);
    }
  }
  declareParamBuffer(name: string, elemType: BufferElemType, loc: SourceLoc): void {
    this.assertUnique(name, "Buffer parameter", loc);
    const binding: BufferBinding = { elemType, written: false };
    this.frames[0]!.buffers.set(name, binding);
    this.paramBuffers.set(name, binding);
  }
  declareVar(name: string, binding: VarBinding, loc: SourceLoc): void {
    this.assertUnique(name, "Variable", loc);
    this.frames[this.frames.length - 1]!.vars.set(name, binding);
  }
  declareScratch(name: string, elemType: BufferElemType, loc: SourceLoc): void {
    this.assertUnique(name, "Scratch buffer", loc);
    this.frames[this.frames.length - 1]!.buffers.set(name, { elemType, written: true });
  }
}

const promoteNumeric = (types: ScalarType[]): ScalarType =>
  types.includes("f32") ? "f32" : types.includes("u32") ? "u32" : (types[0] ?? "i32");

function inferBinType(op: BinOp, lt: ScalarType, rt: ScalarType, loc: SourceLoc): ScalarType {
  if (BOOL_OPS.has(op)) return "bool";
  if (BITWISE_OPS.has(op)) {
    if (lt === "f32" || rt === "f32") throw new CompileError("E_BITWISE_ON_FLOAT", `Bitwise operator '${op}' requires integer operands.`, loc);
    return op === ">>>" || lt === "u32" || rt === "u32" ? "u32" : "i32";
  }
  if (op === "%") {
    if (lt === "f32" || rt === "f32") throw new CompileError("E_MOD_ON_FLOAT", `Remainder '%' requires integer operands, got '${lt}' and '${rt}'.`, loc);
    return lt === "u32" || rt === "u32" ? "u32" : "i32";
  }
  // Match JavaScript floating-point division (e.g. 1 / 2 === 0.5).
  if (op === "/" || lt === "f32" || rt === "f32") return "f32";
  return lt === "u32" || rt === "u32" ? "u32" : "i32";
}

function toBoolExpr(e: IrExpr): IrExpr {
  const cur = exprType(e);
  if (cur === "bool") return e;
  if (e.kind === "lit" && typeof e.value === "number") {
    return { kind: "lit", scalarType: "bool", value: e.value !== 0 && !Number.isNaN(e.value) };
  }
  return { kind: "bin", op: "!=", left: e, right: { kind: "lit", scalarType: cur, value: 0 }, scalarType: "bool" };
}

function coerceExpr(e: IrExpr, target: ScalarType): IrExpr {
  const cur = exprType(e);
  if (cur === target) return e;
  if (target === "bool") return toBoolExpr(e);
  if (e.kind === "lit" && typeof e.value === "number") {
    return { kind: "lit", scalarType: target, value: target === "f32" ? e.value : target === "u32" ? Math.trunc(e.value) >>> 0 : Math.trunc(e.value) | 0 };
  }
  return { kind: "cast", expr: e, to: target };
}

function assertNoImplicitNarrowing(expr: IrExpr, target: ScalarType, loc: SourceLoc): void {
  if ((target === "i32" || target === "u32") && exprType(expr) === "f32") {
    throw new CompileError("E_IMPLICIT_NARROWING", "Implicit narrowing from f32 to i32/u32; annotate as ': f32' or cast explicitly with i32()/Math.floor().", loc);
  }
}

function lowerAssignmentRhs(lhs: IrExpr, rhs: IrExpr, compoundOp: BinOp | null, target: ScalarType, loc: SourceLoc): IrExpr {
  assertNoImplicitNarrowing(rhs, target, loc);
  if (!compoundOp) return coerceExpr(rhs, target);
  const combined: IrExpr = compoundOp === "/"
    ? { kind: "bin", op: "/", left: coerceExpr(lhs, "f32"), right: coerceExpr(rhs, "f32"), scalarType: "f32" }
    : { kind: "bin", op: compoundOp, left: lhs, right: coerceExpr(rhs, target), scalarType: target };
  assertNoImplicitNarrowing(combined, target, loc);
  return coerceExpr(combined, target);
}

// Infer `i32` for plain `: number` parameters used only in integer contexts (loop bounds, indices, bitwise/mod).
function inferIntNumberParams(sf: ts.SourceFile, node: KernelFnNode, body: ts.Block): Set<string> {
  const numberParams = new Set<string>();
  const floatBufs = new Set<string>();
  for (const p of node.parameters) {
    if (!ts.isIdentifier(p.name) || !p.type) continue;
    if (p.type.kind === ts.SyntaxKind.NumberKeyword) numberParams.add(p.name.text);
    else if (ts.isTypeReferenceNode(p.type) && ts.isIdentifier(p.type.typeName) && p.type.typeName.text === "Float32Array") floatBufs.add(p.name.text);
  }
  if (numberParams.size === 0) return new Set();

  const intUsed = new Set<string>();
  const floatUsed = new Set<string>();
  const markIdents = (n: ts.Node, out: Set<string>) => {
    if (ts.isIdentifier(n) && numberParams.has(n.text)) out.add(n.text);
    ts.forEachChild(n, (c) => markIdents(c, out));
  };
  const isMathCall = (n: ts.Node): n is ts.CallExpression =>
    ts.isCallExpression(n) && ts.isPropertyAccessExpression(n.expression) && ts.isIdentifier(n.expression.expression) && n.expression.expression.text === "Math";
  const isFloatNode = (n: ts.Node): boolean =>
    (ts.isNumericLiteral(n) && !/^0[xXbBoO]/.test(n.getText(sf)) && /[eE.]/.test(n.getText(sf))) ||
    (ts.isElementAccessExpression(n) && ts.isIdentifier(n.expression) && floatBufs.has(n.expression.text)) ||
    isMathCall(n);

  const scan = (n: ts.Node) => {
    if (ts.isForStatement(n)) {
      if (n.condition && ts.isBinaryExpression(n.condition)) markIdents(n.condition.right, intUsed);
      if (n.initializer && ts.isVariableDeclarationList(n.initializer)) {
        for (const d of n.initializer.declarations) if (d.initializer) markIdents(d.initializer, intUsed);
      }
    } else if (ts.isElementAccessExpression(n)) {
      markIdents(n.argumentExpression, intUsed);
    } else if (ts.isBinaryExpression(n)) {
      const tk = n.operatorToken.kind;
      if (INT_ONLY_TOKENS.has(tk)) { markIdents(n.left, intUsed); markIdents(n.right, intUsed); }
      else if (tk === ts.SyntaxKind.SlashToken || isFloatNode(n.left) || isFloatNode(n.right)) { markIdents(n.left, floatUsed); markIdents(n.right, floatUsed); }
    } else if (isMathCall(n)) {
      for (const a of n.arguments) markIdents(a, floatUsed);
    }
    ts.forEachChild(n, scan);
  };
  scan(body);
  return new Set([...intUsed].filter((name) => !floatUsed.has(name)));
}

export function compileFunctionNodeToIR(
  sf: ts.SourceFile,
  fnName: string,
  node: KernelFnNode,
  mode: KernelMode,
  origin: "directive" | "auto"
): KernelIR {
  const fnLoc = getLoc(sf, node);
  function fail(code: string, msg: string, n: ts.Node | SourceLoc = node): never {
    throw new CompileError(code, msg, "file" in n ? n : getLoc(sf, n));
  }

  if (!VALID_IDENT_RE.test(fnName)) fail("E_BAD_IDENT", `Invalid kernel identifier '${fnName}'.`, fnLoc);
  if (node.modifiers?.some((m) => m.kind === ts.SyntaxKind.AsyncKeyword)) fail("E_FORBIDDEN_ASYNC", `Kernel '${fnName}' cannot be async.`, fnLoc);
  if (!node.body || !ts.isBlock(node.body)) fail("E_BODY_REQUIRED", `Kernel '${fnName}' must have a block body.`, fnLoc);

  const env = new ScopeEnv(fnName);
  const params: ParamIR[] = [];
  const inferredIntParams = inferIntNumberParams(sf, node, node.body);

  for (const p of node.parameters) {
    const pLoc = getLoc(sf, p);
    if (!ts.isIdentifier(p.name)) fail("E_DESTRUCTURE_PARAM", `Destructured parameter not supported in '${fnName}'.`, pLoc);
    if (p.dotDotDotToken) fail("E_REST_PARAM", `Rest parameter '...${p.name.text}' not supported in '${fnName}'.`, pLoc);
    const pname = p.name.text;
    if (!VALID_IDENT_RE.test(pname)) fail("E_BAD_IDENT", `Invalid parameter identifier '${pname}'.`, pLoc);

    if (p.type && ts.isTypeReferenceNode(p.type) && ts.isIdentifier(p.type.typeName) && isBufferTypeName(p.type.typeName.text)) {
      const typeName: BufferTypeName = p.type.typeName.text;
      const elemType = bufferTypeToElem(typeName);
      env.declareParamBuffer(pname, elemType, pLoc);
      params.push({ kind: "buffer", name: pname, typeName, elemType, access: "read", escape: mode === "gpu" ? "gpu_ring" : "thread_slab" });
    } else {
      const scalarType = p.type?.kind === ts.SyntaxKind.NumberKeyword && inferredIntParams.has(pname)
        ? "i32"
        : parseScalarTypeNode(p.type, pname, sf, p);
      env.declareVar(pname, { scalarType, mutable: false, isLoopIter: false }, pLoc);
      params.push({ kind: "scalar", name: pname, scalarType, escape: "scalar_reg" });
    }
  }

  const hasExplicitReturn = Boolean(node.type);
  const plainNumberReturn = node.type?.kind === ts.SyntaxKind.NumberKeyword;
  let returnType: ScalarType | "void" = !node.type || node.type.kind === ts.SyntaxKind.VoidKeyword || plainNumberReturn
    ? "void"
    : parseScalarTypeNode(node.type, "return", sf, node.type);

  if (mode === "gpu" && (returnType !== "void" || plainNumberReturn)) {
    fail("E_GPU_VOID_ONLY", `GPU kernel '${fnName}' must return 'void' (got '${plainNumberReturn ? "number" : returnType}').`, node.type ?? node);
  }

  let opCount = 0;

  const lowerExpr = (expr: ts.Expression, hint?: ScalarType): IrExpr => {
    const loc = getLoc(sf, expr);
    if (ts.isParenthesizedExpression(expr)) return lowerExpr(expr.expression, hint);

    if (ts.isNumericLiteral(expr)) {
      const raw = expr.getText(sf);
      const isFloat = !/^0[xXbBoO]/.test(raw) && /[eE.]/.test(raw);
      const num = Number(expr.text);
      const st: ScalarType = isFloat ? "f32" : hint && hint !== "bool" ? hint : "i32";
      return { kind: "lit", scalarType: st, value: st === "f32" ? num : st === "u32" ? Math.trunc(num) >>> 0 : Math.trunc(num) | 0 };
    }
    if (expr.kind === ts.SyntaxKind.TrueKeyword || expr.kind === ts.SyntaxKind.FalseKeyword) {
      return { kind: "lit", scalarType: "bool", value: expr.kind === ts.SyntaxKind.TrueKeyword };
    }
    if (ts.isStringLiteral(expr) || ts.isNoSubstitutionTemplateLiteral(expr) || ts.isTemplateExpression(expr)) {
      fail("E_FORBIDDEN_STRING", "Strings are not supported inside compiled kernels.", loc);
    }
    if (expr.kind === ts.SyntaxKind.ThisKeyword) fail("E_FORBIDDEN_THIS", "'this' is not supported inside compiled kernels.", loc);

    if (ts.isIdentifier(expr)) {
      const name = expr.text;
      if (FORBIDDEN_IDENTS.has(name)) fail("E_FORBIDDEN_GLOBAL", `Global '${name}' cannot be accessed inside a kernel.`, loc);
      if (name === fnName) fail("E_FORBIDDEN_RECURSION", `Recursion on '${fnName}' is not supported.`, loc);
      const v = env.lookupVar(name);
      if (!v) fail("E_UNDECLARED_OR_CLOSURE", `Identifier '${name}' is not declared in '${fnName}' (closures and globals are not supported).`, loc);
      return { kind: "var", name, scalarType: v!.scalarType };
    }

    if (ts.isElementAccessExpression(expr)) {
      if (!ts.isIdentifier(expr.expression)) fail("E_DYNAMIC_INDEX", "Only direct typed-array indexing (buf[i]) is supported.", loc);
      const bufName = expr.expression.text;
      const buf = env.lookupBuffer(bufName);
      if (!buf) fail("E_UNKNOWN_BUFFER", `Cannot index non-buffer '${bufName}'.`, loc);
      opCount += 1;
      return { kind: "load", buffer: bufName, elemType: buf!.elemType, index: coerceExpr(lowerExpr(expr.argumentExpression, "i32"), "i32") };
    }

    if (ts.isPrefixUnaryExpression(expr)) {
      const op: UnOp | null =
        expr.operator === ts.SyntaxKind.MinusToken ? "-" :
        expr.operator === ts.SyntaxKind.ExclamationToken ? "!" :
        expr.operator === ts.SyntaxKind.TildeToken ? "~" : null;
      if (!op) fail("E_UNSUPPORTED_UNARY", "Unsupported unary operator.", loc);
      if (op === "!") { opCount += 1; return { kind: "un", op: "!", operand: toBoolExpr(lowerExpr(expr.operand)), scalarType: "bool" }; }
      const operand = lowerExpr(expr.operand, hint);
      const st = exprType(operand);
      if (op === "~" && st === "f32") fail("E_BITWISE_ON_FLOAT", "Bitwise '~' requires an integer operand.", loc);
      if (op === "-" && operand.kind === "lit" && typeof operand.value === "number") {
        return { kind: "lit", scalarType: st, value: st === "u32" ? (-operand.value) >>> 0 : st === "i32" ? (-operand.value) | 0 : -operand.value };
      }
      opCount += 1;
      return { kind: "un", op: op!, operand, scalarType: st };
    }

    if (ts.isBinaryExpression(expr)) {
      const op = BIN_OP_MAP[expr.operatorToken.kind];
      if (!op) fail("E_UNSUPPORTED_OP", `Unsupported binary operator ${ts.SyntaxKind[expr.operatorToken.kind]}.`, loc);
      const [left, right] = [lowerExpr(expr.left), lowerExpr(expr.right)];
      const [lt, rt] = [exprType(left), exprType(right)];
      const scalarType = inferBinType(op!, lt, rt, loc);
      const common: ScalarType = op === "&&" || op === "||" ? "bool" : op === "/" ? "f32" :
        (op === "==" || op === "!=") && lt === "bool" && rt === "bool" ? "bool" : promoteNumeric([lt, rt]);
      opCount += 1;
      return { kind: "bin", op: op!, left: coerceExpr(left, common), right: coerceExpr(right, common), scalarType };
    }

    if (ts.isConditionalExpression(expr)) {
      const cond = toBoolExpr(lowerExpr(expr.condition));
      const [tE, fE] = [lowerExpr(expr.whenTrue), lowerExpr(expr.whenFalse)];
      const st = promoteNumeric([exprType(tE), exprType(fE)]);
      opCount += 1;
      return { kind: "select", cond, thenExpr: coerceExpr(tE, st), elseExpr: coerceExpr(fE, st), scalarType: st };
    }

    if (ts.isCallExpression(expr)) {
      if (ts.isPropertyAccessExpression(expr.expression)) {
        const { expression: obj, name } = expr.expression;
        if (!ts.isIdentifier(obj) || obj.text !== "Math") fail("E_FORBIDDEN_CALL", `Method call '${expr.expression.getText(sf)}()' is not supported.`, loc);
        const spec = MATH_INTRINSICS[name.text];
        if (!spec) fail("E_FORBIDDEN_MATH", `Math.${name.text}() is not supported inside compiled kernels.`, loc);
        const [minArgs, maxArgs, kind] = spec!;
        const argc = expr.arguments.length;
        if (argc < minArgs || argc > maxArgs) {
          fail("E_INTRINSIC_ARITY", `Math.${name.text}() expects ${maxArgs === Infinity ? `at least ${minArgs}` : `exactly ${minArgs}`} argument(s), got ${argc}.`, loc);
        }
        const fn = name.text as IntrinsicName;
        const args = expr.arguments.map((a) => lowerExpr(a));
        const retSt: ScalarType = kind === "int32" ? "i32" : kind === "unary_float" ? "f32" : promoteNumeric(args.map(exprType));
        const coerced = args.map((a) => coerceExpr(a, kind === "int32" ? "i32" : retSt));
        if ((fn === "min" || fn === "max") && coerced.length > 2) {
          return coerced.reduce((acc, a) => { opCount += 2; return { kind: "call", fn, args: [acc, a], scalarType: retSt }; });
        }
        opCount += 2;
        return { kind: "call", fn, args: coerced, scalarType: retSt };
      }

      if (ts.isIdentifier(expr.expression)) {
        const callee = expr.expression.text;
        if (callee === fnName) fail("E_FORBIDDEN_RECURSION", `Recursive call to '${fnName}' is not supported.`, loc);
        if (callee === "clamp" || callee === "select") {
          if (expr.arguments.length !== 3) fail("E_INTRINSIC_ARITY", `${callee}() expects 3 arguments, got ${expr.arguments.length}.`, loc);
          if (callee === "clamp") {
            const args = expr.arguments.map((a) => lowerExpr(a));
            const st = promoteNumeric(args.map(exprType));
            opCount += 2;
            return { kind: "call", fn: "clamp", args: args.map((a) => coerceExpr(a, st)), scalarType: st };
          }
          const cond = toBoolExpr(lowerExpr(expr.arguments[0]!));
          const [a, b] = [lowerExpr(expr.arguments[1]!), lowerExpr(expr.arguments[2]!)];
          const st = promoteNumeric([exprType(a), exprType(b)]);
          opCount += 1;
          return { kind: "select", cond, thenExpr: coerceExpr(a, st), elseExpr: coerceExpr(b, st), scalarType: st };
        }
        if (callee === "f32" || callee === "i32" || callee === "u32") {
          if (expr.arguments.length !== 1) fail("E_CAST_ARGS", `${callee}() takes 1 argument.`, loc);
          return coerceExpr(lowerExpr(expr.arguments[0]!), callee);
        }
        fail("E_FORBIDDEN_CALL", `Function call '${callee}()' is not supported inside compiled kernels.`, loc);
      }
      fail("E_FORBIDDEN_CALL", "Unsupported call expression.", loc);
    }

    if (ts.isPropertyAccessExpression(expr)) {
      const code = ts.isIdentifier(expr.expression) && FORBIDDEN_IDENTS.has(expr.expression.text) ? "E_FORBIDDEN_GLOBAL" : "E_FORBIDDEN_PROP";
      fail(code, `Property access '${expr.getText(sf)}' is not supported inside compiled kernels.`, loc);
    }
    return fail("E_UNSUPPORTED_EXPR", `Unsupported expression '${expr.getText(sf)}' (${ts.SyntaxKind[expr.kind]}).`, loc);
  };

  const lowerBlock = (st: ts.Statement): IrStmt[] =>
    ts.isBlock(st) ? lowerStmts(st.statements, false) : lowerStmts([st], false);

  const lowerForLoop = (st: ts.ForStatement, loc: SourceLoc): IrStmt => {
    if (!st.initializer || !ts.isVariableDeclarationList(st.initializer) || st.initializer.declarations.length !== 1) {
      fail("E_FOR_INIT", "For-loop must initialize a single variable: for (let i = 0; i < n; i++).", loc);
    }
    const decl = (st.initializer as ts.VariableDeclarationList).declarations[0]!;
    if (!ts.isIdentifier(decl.name) || !decl.initializer) fail("E_FOR_INIT", "For-loop variable must be an initialized identifier.", loc);
    const iterVar = (decl.name as ts.Identifier).text;
    if (!VALID_IDENT_RE.test(iterVar)) fail("E_BAD_IDENT", `Invalid loop variable '${iterVar}'.`, loc);
    const rawStart = lowerExpr(decl.initializer!);
    assertNoImplicitNarrowing(rawStart, "i32", getLoc(sf, decl.initializer!));

    if (!st.condition || !ts.isBinaryExpression(st.condition)) fail("E_FOR_COND", "For-loop must use '<' or '<='.", loc);
    const cond = st.condition as ts.BinaryExpression;
    const ck = cond.operatorToken.kind;
    if (ck !== ts.SyntaxKind.LessThanToken && ck !== ts.SyntaxKind.LessThanEqualsToken) fail("E_FOR_COND", "For-loop condition must use '<' or '<='.", loc);
    if (!ts.isIdentifier(cond.left) || cond.left.text !== iterVar) fail("E_FOR_COND", `For-loop condition left side must be '${iterVar}'.`, loc);
    const rawEnd = lowerExpr(cond.right);
    assertNoImplicitNarrowing(rawEnd, "i32", getLoc(sf, cond.right));

    const inc = st.incrementor;
    if (!inc) fail("E_FOR_STEP", "For-loop must have an explicit incrementor.", loc);
    let stepVal = 0;
    if ((ts.isPostfixUnaryExpression(inc!) || ts.isPrefixUnaryExpression(inc!)) && inc!.operator === ts.SyntaxKind.PlusPlusToken) {
      if (!ts.isIdentifier(inc!.operand) || inc!.operand.text !== iterVar) fail("E_FOR_STEP", `For-loop incrementor must update '${iterVar}'.`, loc);
      stepVal = 1;
    } else if (ts.isBinaryExpression(inc!) && inc!.operatorToken.kind === ts.SyntaxKind.PlusEqualsToken) {
      if (!ts.isIdentifier(inc!.left) || inc!.left.text !== iterVar) fail("E_FOR_STEP", `For-loop incrementor must update '${iterVar}'.`, loc);
      let rhs: ts.Expression = inc!.right;
      while (ts.isParenthesizedExpression(rhs)) rhs = rhs.expression;
      const val = ts.isNumericLiteral(rhs) ? Number(rhs.text) : NaN;
      if (!Number.isInteger(val) || val < 1 || val > 0x7fffffff) {
        fail("E_FOR_STEP", `For-loop step for '${iterVar}' must be a positive integer literal in 1..2147483647.`, loc);
      }
      stepVal = val;
    } else {
      fail("E_FOR_STEP", "For-loop incrementor must be 'i++' or 'i += <positive int>'.", loc);
    }

    const body = env.withScope(() => {
      env.declareVar(iterVar, { scalarType: "i32", mutable: false, isLoopIter: true }, loc);
      return lowerBlock(st.statement);
    });
    return {
      kind: "for", iterVar, start: coerceExpr(rawStart, "i32"), end: coerceExpr(rawEnd, "i32"),
      inclusive: ck === ts.SyntaxKind.LessThanEqualsToken, step: { kind: "lit", scalarType: "i32", value: stepVal }, body,
    };
  };

  const lowerStmts = (stmts: readonly ts.Statement[], isTopLevel: boolean): IrStmt[] => {
    const out: IrStmt[] = [];
    for (let idx = 0; idx < stmts.length; idx++) {
      const st = stmts[idx]!;
      const loc = getLoc(sf, st);
      if (isTopLevel && idx === 0 && ts.isExpressionStatement(st) && ts.isStringLiteral(st.expression) &&
        (st.expression.text === "use gpu" || st.expression.text === "use wasm")) continue;

      if (ts.isVariableStatement(st)) {
        const mutable = (st.declarationList.flags & ts.NodeFlags.Const) === 0;
        for (const decl of st.declarationList.declarations) {
          if (!ts.isIdentifier(decl.name) || !decl.initializer) fail("E_BAD_VAR_DECL", "Variables must be initialized identifiers.", loc);
          const vname = (decl.name as ts.Identifier).text;
          if (!VALID_IDENT_RE.test(vname)) fail("E_BAD_IDENT", `Invalid variable name '${vname}'.`, loc);

          // Local scratch buffer: `const tmp = new Float32Array(256)`
          if (ts.isNewExpression(decl.initializer!)) {
            const initNew = decl.initializer as ts.NewExpression;
            if (ts.isIdentifier(initNew.expression) && isBufferTypeName(initNew.expression.text) &&
              initNew.arguments?.length === 1 && ts.isNumericLiteral(initNew.arguments[0]!)) {
              const len = Number(initNew.arguments[0]!.text);
              if (!Number.isInteger(len) || len <= 0 || len > 16384) fail("E_SCRATCH_SIZE", `Scratch buffer length must be in 1..16384, got ${len}.`, loc);
              const elemType = bufferTypeToElem(initNew.expression.text);
              env.declareScratch(vname, elemType, loc);
              out.push({ kind: "scratch", name: vname, elemType, length: len, escape: "frame_arena" });
              continue;
            }
            fail("E_FORBIDDEN_NEW", `'new ${initNew.expression.getText(sf)}' is not supported inside compiled kernels.`, loc);
          }

          const explicitType = decl.type ? parseScalarTypeNode(decl.type, vname, sf, decl.type) : undefined;
          const init = lowerExpr(decl.initializer!, explicitType);
          const scalarType = explicitType ?? exprType(init);
          if (explicitType) assertNoImplicitNarrowing(init, explicitType, loc);
          env.declareVar(vname, { scalarType, mutable, isLoopIter: false }, loc);
          out.push({ kind: "let", name: vname, scalarType, init: coerceExpr(init, scalarType), mutable });
        }
        continue;
      }

      if (ts.isExpressionStatement(st)) {
        const e = st.expression;
        if ((ts.isPostfixUnaryExpression(e) || ts.isPrefixUnaryExpression(e)) &&
          (e.operator === ts.SyntaxKind.PlusPlusToken || e.operator === ts.SyntaxKind.MinusMinusToken) &&
          ts.isIdentifier(e.operand) && env.lookupVar(e.operand.text)?.isLoopIter) {
          fail("E_FOR_MUTATE_ITER", `Cannot mutate loop variable '${e.operand.text}' inside its loop body.`, loc);
        }
        if (ts.isBinaryExpression(e)) {
          const tk = e.operatorToken.kind;
          const compoundOp = COMPOUND_ASSIGN_MAP[tk] ?? null;
          if (tk === ts.SyntaxKind.EqualsToken || compoundOp) {
            if (ts.isIdentifier(e.left)) {
              const vname = e.left.text;
              const v = env.lookupVar(vname);
              if (!v) fail("E_UNDECLARED_VAR", `Cannot assign undeclared variable '${vname}'.`, loc);
              if (v!.isLoopIter) fail("E_FOR_MUTATE_ITER", `Cannot mutate loop variable '${vname}' inside its loop body.`, loc);
              if (!v!.mutable) fail("E_CONST_ASSIGN", `Cannot reassign const '${vname}'.`, loc);
              out.push({ kind: "assign", name: vname, value: lowerAssignmentRhs({ kind: "var", name: vname, scalarType: v!.scalarType }, lowerExpr(e.right, v!.scalarType), compoundOp, v!.scalarType, loc) });
              continue;
            }
            if (ts.isElementAccessExpression(e.left) && ts.isIdentifier(e.left.expression)) {
              const bname = e.left.expression.text;
              const buf = env.lookupBuffer(bname);
              if (!buf) fail("E_UNKNOWN_BUFFER", `Unknown buffer '${bname}'.`, loc);
              buf!.written = true;
              const index = coerceExpr(lowerExpr(e.left.argumentExpression, "i32"), "i32");
              const value = lowerAssignmentRhs({ kind: "load", buffer: bname, elemType: buf!.elemType, index }, lowerExpr(e.right, buf!.elemType), compoundOp, buf!.elemType, loc);
              out.push({ kind: "store", buffer: bname, elemType: buf!.elemType, index, value });
              continue;
            }
          }
        }
        if (ts.isCallExpression(e)) { lowerExpr(e); fail("E_FORBIDDEN_CALL", `Void call statement '${e.getText(sf)}' is not supported.`, loc); }
        fail("E_UNSUPPORTED_STMT", `Unsupported statement '${st.getText(sf)}'.`, loc);
      }

      if (ts.isIfStatement(st)) {
        out.push({
          kind: "if", cond: toBoolExpr(lowerExpr(st.expression)),
          thenBody: env.withScope(() => lowerBlock(st.thenStatement)),
          elseBody: st.elseStatement ? env.withScope(() => lowerBlock(st.elseStatement!)) : [],
        });
      } else if (ts.isForStatement(st)) {
        out.push(lowerForLoop(st, loc));
      } else if (ts.isReturnStatement(st)) {
        if (!st.expression) {
          if (returnType !== "void") fail("E_RETURN_TYPE_MISMATCH", `Function '${fnName}' expects return type '${returnType}', got empty return.`, loc);
          out.push({ kind: "return", value: null });
        } else {
          if (mode === "gpu") fail("E_GPU_VOID_ONLY", `GPU kernel '${fnName}' cannot return a value.`, loc);
          if (hasExplicitReturn && !plainNumberReturn && returnType === "void") fail("E_RETURN_TYPE_MISMATCH", `Function '${fnName}' is declared 'void' and cannot return a value.`, loc);
          const val = lowerExpr(st.expression);
          if (returnType === "void") returnType = exprType(val);
          else if (plainNumberReturn && returnType === "i32" && exprType(val) === "f32") returnType = "f32";
          else assertNoImplicitNarrowing(val, returnType, loc);
          out.push({ kind: "return", value: coerceExpr(val, returnType) });
        }
      } else if (ts.isWhileStatement(st) || ts.isDoStatement(st)) {
        fail("E_UNBOUNDED_LOOP", "while/do-while loops are not supported; use a bounded for-loop.", loc);
      } else if (ts.isTryStatement(st) || ts.isThrowStatement(st)) {
        fail("E_FORBIDDEN_TRY_THROW", "try/catch/throw are not supported inside compiled kernels.", loc);
      } else {
        fail("E_UNSUPPORTED_STMT", `Unsupported statement '${ts.SyntaxKind[st.kind]}'.`, loc);
      }
    }
    return out;
  };

  const rawBody = lowerStmts(node.body.statements, true);
  if (plainNumberReturn) {
    if (returnType === "void") returnType = "f32";
    const rt = returnType;
    walkStmts(rawBody, (s) => { if (s.kind === "return" && s.value && exprType(s.value) !== rt) s.value = coerceExpr(s.value, rt); });
  }
  for (const p of params) if (p.kind === "buffer" && env.paramBuffers.get(p.name)?.written) p.access = "read_write";

  const body = optimizeStmts(rawBody);
  const escapes: EscapeEntry[] = params
    .filter((p): p is BufferParamIR => p.kind === "buffer")
    .map((p) => ({
      name: p.name, kind: p.escape, bytes: 0,
      reason: p.escape === "gpu_ring"
        ? `Reusable GPU storage buffer (${p.typeName}, ${p.access})`
        : `Reusable WebAssembly memory pool (${p.typeName}, ${p.access})`,
    }));
  walkStmts(body, (s) => {
    if (s.kind === "scratch") escapes.push({ name: s.name, kind: "frame_arena", bytes: s.length * 4, reason: `Scratch memory ${s.elemType}[${s.length}] reset after each call` });
  });

  return {
    name: fnName, mode, origin, loc: fnLoc, params, returnType, body, escapes,
    dispatch: analyzeParallelDispatch(body, mode, fnName, fnLoc, params),
    estimatedOpsPerIter: Math.max(1, opCount),
  };
}

// --- Constant folding and dead-branch elimination ---

const wrapFolded = (st: ScalarType, v: number): number => st === "f32" ? Math.fround(v) : st === "u32" ? v >>> 0 : v | 0;

function foldExpr(e: IrExpr): IrExpr {
  if (e.kind === "bin") {
    const [l, r] = [foldExpr(e.left), foldExpr(e.right)];
    if (l.kind === "lit" && r.kind === "lit" && typeof l.value === "number" && typeof r.value === "number") {
      const [a, b, st] = [l.value, r.value, e.scalarType];
      if (e.op === "+") return { kind: "lit", scalarType: st, value: wrapFolded(st, a + b) };
      if (e.op === "-") return { kind: "lit", scalarType: st, value: wrapFolded(st, a - b) };
      if (e.op === "*") return { kind: "lit", scalarType: st, value: st === "f32" ? Math.fround(a * b) : st === "u32" ? Math.imul(a, b) >>> 0 : Math.imul(a, b) };
      if (e.op === "/" && b !== 0) return { kind: "lit", scalarType: st, value: st === "f32" ? Math.fround(a / b) : st === "u32" ? ((a >>> 0) / (b >>> 0)) >>> 0 : Math.trunc((a | 0) / (b | 0)) | 0 };
    }
    if (e.op === "+" && r.kind === "lit" && r.value === 0) return l;
    if (e.op === "+" && l.kind === "lit" && l.value === 0) return r;
    if (e.op === "*" && r.kind === "lit" && r.value === 1) return l;
    if (e.op === "*" && l.kind === "lit" && l.value === 1) return r;
    return { ...e, left: l, right: r };
  }
  if (e.kind === "un") return { ...e, operand: foldExpr(e.operand) };
  if (e.kind === "load") return { ...e, index: foldExpr(e.index) };
  if (e.kind === "cast") { const inner = foldExpr(e.expr); return exprType(inner) === e.to ? inner : { ...e, expr: inner }; }
  if (e.kind === "call") return { ...e, args: e.args.map(foldExpr) };
  if (e.kind === "select") {
    const cond = foldExpr(e.cond);
    return cond.kind === "lit" && typeof cond.value === "boolean"
      ? foldExpr(cond.value ? e.thenExpr : e.elseExpr)
      : { ...e, cond, thenExpr: foldExpr(e.thenExpr), elseExpr: foldExpr(e.elseExpr) };
  }
  return e;
}

function optimizeStmts(stmts: IrStmt[]): IrStmt[] {
  const out: IrStmt[] = [];
  for (const s of stmts) {
    if (s.kind === "let") out.push({ ...s, init: foldExpr(s.init) });
    else if (s.kind === "assign") out.push({ ...s, value: foldExpr(s.value) });
    else if (s.kind === "store") out.push({ ...s, index: foldExpr(s.index), value: foldExpr(s.value) });
    else if (s.kind === "return") out.push({ ...s, value: s.value ? foldExpr(s.value) : null });
    else if (s.kind === "if") {
      const cond = foldExpr(s.cond);
      if (cond.kind === "lit" && typeof cond.value === "boolean") out.push(...optimizeStmts(cond.value ? s.thenBody : s.elseBody));
      else out.push({ ...s, cond, thenBody: optimizeStmts(s.thenBody), elseBody: optimizeStmts(s.elseBody) });
    } else if (s.kind === "for") {
      out.push({ ...s, start: foldExpr(s.start), end: foldExpr(s.end), step: foldExpr(s.step), body: optimizeStmts(s.body) });
    } else out.push(s);
  }
  return out;
}

// --- Parallel loop detection and data-race checks ---

function resolveConstExpr(e: IrExpr, consts: Map<string, IrExpr>, depth = 0): IrExpr {
  if (depth > 16) return e;
  if (e.kind === "cast" && (e.to === "i32" || e.to === "u32") && (exprType(e.expr) === "i32" || exprType(e.expr) === "u32")) {
    return resolveConstExpr(e.expr, consts, depth + 1);
  }
  if (e.kind === "var") { const def = consts.get(e.name); if (def) return resolveConstExpr(def, consts, depth + 1); }
  return e;
}

function exprStructEquals(a: IrExpr, b: IrExpr, consts: Map<string, IrExpr>): boolean {
  const [ra, rb] = [resolveConstExpr(a, consts), resolveConstExpr(b, consts)];
  if (ra.kind !== rb.kind) return false;
  if (ra.kind === "lit") return rb.kind === "lit" && ra.value === rb.value;
  if (ra.kind === "var") return rb.kind === "var" && ra.name === rb.name;
  return ra.kind === "bin" && rb.kind === "bin" && ra.op === rb.op &&
    exprStructEquals(ra.left, rb.left, consts) && exprStructEquals(ra.right, rb.right, consts);
}

type IndexPattern = { kind: "1d"; iterVar: string } | { kind: "2d"; iterY: string; iterX: string; countX: IrExpr };

function matchesThreadIndex(e: IrExpr, pattern: IndexPattern, consts: Map<string, IrExpr>): boolean {
  const r = resolveConstExpr(e, consts);
  if (pattern.kind === "1d") return r.kind === "var" && r.name === pattern.iterVar;
  if (r.kind !== "bin" || r.op !== "+") return false;
  const [lhs, rhs] = [resolveConstExpr(r.left, consts), resolveConstExpr(r.right, consts)];
  const isX = (x: IrExpr) => x.kind === "var" && x.name === pattern.iterX;
  const isY = (v: IrExpr) => v.kind === "var" && v.name === pattern.iterY;
  const isRow = (t: IrExpr): boolean => {
    if (t.kind !== "bin" || t.op !== "*") return false;
    const [tl, tr] = [resolveConstExpr(t.left, consts), resolveConstExpr(t.right, consts)];
    return (isY(tl) && exprStructEquals(tr, pattern.countX, consts)) || (isY(tr) && exprStructEquals(tl, pattern.countX, consts));
  };
  return (isX(lhs) && isRow(rhs)) || (isX(rhs) && isRow(lhs));
}

function checkParallelDataRace(
  stmts: IrStmt[], pattern: IndexPattern, paramBuffers: Set<string>, rwParamBuffers: Set<string>, prefixConsts: Map<string, IrExpr>
): string | null {
  const checkExpr = (e: IrExpr, consts: Map<string, IrExpr>): string | null => {
    let err: string | null = null;
    walkExpr(e, (n) => {
      if (n.kind === "load" && rwParamBuffers.has(n.buffer) && !matchesThreadIndex(n.index, pattern, consts)) {
        err = `read-write buffer '${n.buffer}' is read at a non-thread-local index (data race)`;
        return true;
      }
    });
    return err;
  };
  const walk = (list: IrStmt[], parentConsts: Map<string, IrExpr>): string | null => {
    const consts = new Map(parentConsts);
    for (const s of list) {
      if (s.kind === "let") { const err = checkExpr(s.init, consts); if (err) return err; if (!s.mutable) consts.set(s.name, s.init); }
      else if (s.kind === "assign") { const err = checkExpr(s.value, consts); if (err) return err; consts.delete(s.name); }
      else if (s.kind === "store") {
        const err = checkExpr(s.index, consts) ?? checkExpr(s.value, consts);
        if (err) return err;
        if (paramBuffers.has(s.buffer) && !matchesThreadIndex(s.index, pattern, consts)) {
          const expected = pattern.kind === "1d" ? `${s.buffer}[${pattern.iterVar}]` : `${s.buffer}[${pattern.iterY} * width + ${pattern.iterX}]`;
          return `buffer '${s.buffer}' write does not match thread-exclusive index '${expected}' (data race)`;
        }
      } else if (s.kind === "if") { const err = checkExpr(s.cond, consts) ?? walk(s.thenBody, consts) ?? walk(s.elseBody, consts); if (err) return err; }
      else if (s.kind === "for") { const err = checkExpr(s.start, consts) ?? checkExpr(s.end, consts) ?? checkExpr(s.step, consts) ?? walk(s.body, consts); if (err) return err; }
      else if (s.kind === "return" && s.value) { const err = checkExpr(s.value, consts); if (err) return err; }
    }
    return null;
  };
  return walk(stmts, prefixConsts);
}

function findRwBufferLoad(e: IrExpr, rwParamBuffers: Set<string>): string | null {
  let err: string | null = null;
  walkExpr(e, (n) => {
    if (n.kind === "load" && rwParamBuffers.has(n.buffer)) {
      err = `read-write buffer '${n.buffer}' is read in prefix or loop bounds (data race)`;
      return true;
    }
  });
  return err;
}

function analyzeParallelDispatch(body: IrStmt[], mode: KernelMode, fnName: string, loc: SourceLoc, params: ParamIR[]): ParallelDispatchIR {
  const bufParams = params.filter((p): p is BufferParamIR => p.kind === "buffer");
  const paramBuffers = new Set(bufParams.map((p) => p.name));
  const rwParamBuffers = new Set(bufParams.filter((p) => p.access === "read_write").map((p) => p.name));
  const failOrSeq = (code: string, msg: string): ParallelDispatchIR => { if (mode === "gpu") throw new CompileError(code, msg, loc); return { kind: "sequential" }; };

  const loopIndex = body.findIndex((s) => s.kind === "for");
  if (loopIndex >= 0 && loopIndex === body.length - 1 && body.slice(0, loopIndex).every((s) => s.kind === "let") && paramBuffers.size > 0) {
    const prefixStmts = body.slice(0, loopIndex);
    const outer = body[loopIndex] as Extract<IrStmt, { kind: "for" }>;
    const outerMutable = new Set<string>();
    const prefixConsts = new Map<string, IrExpr>();
    for (const s of prefixStmts) if (s.kind === "let") (s.mutable ? outerMutable.add(s.name) : prefixConsts.set(s.name, s.init));

    let carriedVar: string | null = null;
    walkStmts(outer.body, (s) => { if (s.kind === "assign" && outerMutable.has(s.name)) { carriedVar = s.name; return true; } });
    if (carriedVar) return failOrSeq("E_GPU_LOOP_CARRIED_DEP", `Kernel '${fnName}' mutates outer variable '${carriedVar}' inside a GPU loop. Use "use wasm" for reductions.`);
    if (walkStmts(outer.body, (s) => s.kind === "return")) return failOrSeq("E_GPU_RETURN_FORBIDDEN", `Kernel '${fnName}' cannot return from inside a parallel GPU loop.`);

    if (isZeroUnitLoop(outer)) {
      let preRace = findRwBufferLoad(outer.end, rwParamBuffers);
      for (const ps of prefixStmts) if (!preRace && ps.kind === "let") preRace = findRwBufferLoad(ps.init, rwParamBuffers);
      if (preRace) return failOrSeq("E_GPU_DATA_RACE", `Data race in GPU kernel '${fnName}': ${preRace}.`);

      if (outer.body.length === 1 && outer.body[0]!.kind === "for" && isZeroUnitLoop(outer.body[0]!) &&
        !walkExpr(outer.body[0]!.end, (n) => n.kind === "var" && n.name === outer.iterVar)) {
        const inner = outer.body[0]!;
        const race2d = findRwBufferLoad(inner.end, rwParamBuffers) ??
          checkParallelDataRace(inner.body, { kind: "2d", iterY: outer.iterVar, iterX: inner.iterVar, countX: inner.end }, paramBuffers, rwParamBuffers, prefixConsts);
        if (race2d) return failOrSeq("E_GPU_DATA_RACE", `Data race in 2D GPU kernel '${fnName}': ${race2d}.`);
        return { kind: "2d", iterY: outer.iterVar, countY: outer.end, iterX: inner.iterVar, countX: inner.end, workgroupX: 16, workgroupY: 16, prefixStmts, body: inner.body };
      }

      const race1d = checkParallelDataRace(outer.body, { kind: "1d", iterVar: outer.iterVar }, paramBuffers, rwParamBuffers, prefixConsts);
      if (race1d) return failOrSeq("E_GPU_DATA_RACE", `Data race in 1D GPU kernel '${fnName}': ${race1d}.`);
      return { kind: "1d", iterVar: outer.iterVar, countExpr: outer.end, workgroupSize: 256, prefixStmts, body: outer.body };
    }
  }
  return failOrSeq("E_GPU_NOT_DATA_PARALLEL", `Kernel '${fnName}' marked "use gpu" must contain a single parallel 1D or 2D for-loop over typed arrays.`);
}

export function compileTypeScriptSource(code: string, fileName = "kernel.ts"): KernelIR[] {
  const sf = ts.createSourceFile(fileName, code, ts.ScriptTarget.ES2022, true, scriptKindForFile(fileName));
  return findDirectiveFunctions(sf).map((f) => compileFunctionNodeToIR(sf, f.name, f.node, f.mode, "directive"));
}
