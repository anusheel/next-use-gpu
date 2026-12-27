import { analyzeModuleAuto, type AutoDecision } from "./auto.js";
import { emitCuda } from "./codegen-cuda.js";
import { emitVulkanGlsl } from "./codegen-vulkan.js";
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
  const kernels: CompiledKernelArtifact[] = compiledKernels.map((ir) => {
    const parallel = ir.dispatch.kind !== "sequential";
    return {
      ir,
      wasm: emitWasm(ir, wasmOpts),
      wgsl: parallel ? emitWgsl(ir) : null,
      cuda: parallel ? emitCuda(ir) : null,
      vulkan: parallel ? emitVulkanGlsl(ir) : null,
    };
  });
  return { kernels, decisions };
}
