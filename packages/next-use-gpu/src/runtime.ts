import { analyzeModuleAuto, type AutoDecision } from "./auto.js";
import { emitWasm, type WasmCodegenOptions } from "./codegen-wasm.js";
import { emitWgsl } from "./codegen-wgsl.js";
import type { DeviceProfile } from "./probe.js";
import type { CompiledKernelArtifact } from "./runtime-client.js";

export * from "./runtime-client.js";

export interface CompileBundleResult {
  kernels: CompiledKernelArtifact[];
  decisions: AutoDecision[];
}

export interface CompileBundleOptions extends WasmCodegenOptions {
  auto?: boolean;
  /** Apply detected device settings from probeDevice() (SIMD, relaxed FMA, and unroll width). */
  deviceProfile?: DeviceProfile;
}

export function compileKernelBundle(
  code: string,
  fileName = "kernel.ts",
  opts: CompileBundleOptions = {}
): CompileBundleResult {
  const { decisions, compiledKernels } = analyzeModuleAuto(code, fileName, Boolean(opts.auto));
  const wasmOpts: WasmCodegenOptions = {
    simd: opts.simd ?? opts.deviceProfile?.wasmSimd128 ?? true,
    relaxedSimd: opts.relaxedSimd ?? opts.deviceProfile?.wasmRelaxedSimd ?? false,
    unrollFactor: opts.unrollFactor ?? opts.deviceProfile?.recommendedUnroll ?? 1,
  };
  const kernels: CompiledKernelArtifact[] = compiledKernels.map((ir) => ({
    ir,
    wasm: emitWasm(ir, wasmOpts),
    wgsl: ir.dispatch.kind !== "sequential" ? emitWgsl(ir) : null,
  }));
  return { kernels, decisions };
}
