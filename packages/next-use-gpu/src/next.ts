import path from "path";
import { fileURLToPath } from "url";

export interface WithUseGpuOptions {
  /** Automatically compile eligible functions without explicit directives. */
  auto?: boolean;
  /**
   * Opt in to COOP/COEP headers for multi-threaded SharedArrayBuffer support.
   * Defaults to `false` so `require-corp` does not block third-party assets unexpectedly.
   */
  enableSharedArrayBufferHeaders?: boolean;
  /** Project-relative path where the build manifest JSON is written. */
  manifestPath?: string;
}

export interface NextConfigLike {
  headers?: () => Promise<Array<{ source: string; headers: Array<{ key: string; value: string }> }>>;
  webpack?: (config: unknown, context: unknown) => unknown;
  turbopack?: { rules?: Record<string, unknown>; [k: string]: unknown };
  [k: string]: unknown;
}

const KERNEL_GLOBS = ["*.gpu.ts", "*.gpu.tsx", "*.wasm.ts", "*.wasm.tsx"];

export function withUseGpu<T extends NextConfigLike>(
  nextConfig: T = {} as T,
  options: WithUseGpuOptions = {}
): T {
  const auto = options.auto ?? true;
  const coopCoep = options.enableSharedArrayBufferHeaders ?? false;
  const manifestPath = options.manifestPath ?? ".next-use-gpu/manifest.json";
  const loaderPath = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../loader.cjs");
  const makeLoaderEntry = () => ({ loader: loaderPath, options: { auto, manifestPath } });

  const prevRules = nextConfig.turbopack?.rules ?? {};
  const mergedRules: Record<string, unknown> = { ...prevRules };
  for (const glob of KERNEL_GLOBS) {
    const existing = prevRules[glob];
    const prev = existing && typeof existing === "object" && !Array.isArray(existing)
      ? (existing as Record<string, unknown>)
      : null;
    const prevLoaders = prev && Array.isArray(prev.loaders) ? prev.loaders : [];
    mergedRules[glob] = {
      condition: { not: "foreign" },
      ...(prev ?? {}),
      loaders: [...prevLoaders, makeLoaderEntry()],
    };
  }

  const { headers: prevHeaders, webpack: prevWebpack } = nextConfig;
  return {
    ...nextConfig,
    turbopack: { ...(nextConfig.turbopack ?? {}), rules: mergedRules },
    webpack(config: unknown, context: unknown) {
      const cfg = config as { module?: { rules?: unknown[] } };
      cfg.module = cfg.module ?? {};
      cfg.module.rules = cfg.module.rules ?? [];
      cfg.module.rules.push({
        test: /\.(gpu|wasm)\.tsx?$/,
        exclude: /node_modules/,
        use: [makeLoaderEntry()],
      });
      return typeof prevWebpack === "function" ? prevWebpack(cfg, context) : cfg;
    },
    async headers() {
      const base = typeof prevHeaders === "function" ? await prevHeaders() : [];
      if (!coopCoep) return base;
      return [
        ...base,
        {
          source: "/(.*)",
          headers: [
            { key: "Cross-Origin-Opener-Policy", value: "same-origin" },
            { key: "Cross-Origin-Embedder-Policy", value: "require-corp" },
          ],
        },
      ];
    },
  };
}
