"use strict";

const fs = require("fs");
const path = require("path");

let transformModulePromise = null;
// Track decisions by file so recompiling a file replaces its previous entries.
const manifestByFile = new Map();

function getTransformer() {
  return (transformModulePromise ??= import("./dist/transform.js"));
}

function resolveContainedManifestPath(manifestPath) {
  const rootDir = path.resolve(process.cwd());
  const outPath = path.resolve(rootDir, manifestPath);
  const rel = path.relative(rootDir, outPath);
  if (rel === "" || rel.startsWith("..") || path.isAbsolute(rel)) {
    throw new Error(`[next-use-gpu:loader] Refusing to write manifest outside project root: ${manifestPath}`);
  }
  return outPath;
}

function writeManifestAtomic(outPath, entries) {
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  const tmpPath = `${outPath}.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2)}.tmp`;
  fs.writeFileSync(tmpPath, JSON.stringify(entries, null, 2));
  fs.renameSync(tmpPath, outPath);
}

module.exports = function nextUseGpuLoader(source) {
  const callback = this.async();
  const options = typeof this.getOptions === "function" ? this.getOptions() : {};
  const fileName = this.resourcePath || "unknown.ts";

  getTransformer()
    .then(({ transformSource }) => {
      const res = transformSource(source, fileName, { auto: Boolean(options.auto) });
      if (options.manifestPath) {
        const outPath = resolveContainedManifestPath(options.manifestPath);
        if (res.decisions.length > 0) manifestByFile.set(fileName, res.decisions);
        else manifestByFile.delete(fileName);
        try {
          writeManifestAtomic(outPath, [...manifestByFile.values()].flat());
        } catch {
          // Ignore write failures in read-only build environments.
        }
      }
      callback(null, res.code);
    })
    .catch((err) => callback(err));
};
