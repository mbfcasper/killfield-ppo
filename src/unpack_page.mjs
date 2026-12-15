// Unpack a packaged Killfield arena page (one self-contained .html) into plain files.
//
//   node src/unpack_page.mjs <page.html> <out-dir>
//
// The page keeps two things inline:
//   - `const files = new Map(Object.entries({path: [mime, base64, gzipped], ...}))`: its assets
//     (engine wasm, network weights, the Neon wasm), served to the page by a fetch() override;
//   - `<script type="importmap">`: every JavaScript module as a data: URL.
// This writes the assets to <out>/page/<path>, the modules to <out>/modules/<specifier>, and
// <out>/manifest.json with the page's sha256, every file's sha256 and the specifier -> file map
// that arena_hooks.mjs resolves imports with. Nothing from the page is executed here.
//
// The unpacked folder holds other people's bots. It is never committed (see ../AGENTS.md).

import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import crypto from "node:crypto";

const sha256 = (bytes) => crypto.createHash("sha256").update(bytes).digest("hex");

function writeFile(root, relative, bytes) {
  const target = path.join(root, relative);
  if (!path.resolve(target).startsWith(path.resolve(root) + path.sep)) {
    throw new Error(`refusing to write outside the output folder: ${relative}`);
  }
  fs.mkdirSync(path.dirname(target), { recursive: true });
  fs.writeFileSync(target, bytes);
}

/** `node:fs` and friends are browser shims in the page's import map: keep them apart. */
function moduleFileFor(specifier) {
  if (specifier.startsWith("node:")) return `_shims/${specifier.replace(":", "_")}.mjs`;
  if (specifier.includes("..") || path.isAbsolute(specifier)) {
    throw new Error(`unexpected module specifier: ${specifier}`);
  }
  return specifier;
}

function main() {
  const [pagePath, outDir] = process.argv.slice(2);
  if (!pagePath || !outDir) {
    console.error("usage: node src/unpack_page.mjs <page.html> <out-dir>");
    process.exit(2);
  }
  const pageBytes = fs.readFileSync(pagePath);
  const html = pageBytes.toString("utf8");
  const manifest = {
    page: path.basename(pagePath),
    pageSha256: sha256(pageBytes),
    pageBytes: pageBytes.length,
    files: {},
    modules: {},
    external: {},
  };

  // 1. The embedded assets.
  // Neon3.html writes `new Map(Object.entries({...}))`, killfield_v6n.html `Object.entries({...}).map(...)`.
  const marker = "Object.entries(";
  const at = html.indexOf(marker + "{");
  if (at < 0) throw new Error("the page has no embedded file map");
  const lineEnd = html.indexOf("\n", at);
  const line = html.slice(at + marker.length, lineEnd < 0 ? html.length : lineEnd);
  const assets = JSON.parse(line.slice(line.indexOf("{"), line.lastIndexOf("}") + 1));
  for (const [name, [mime, base64, gzipped]] of Object.entries(assets)) {
    let bytes = Buffer.from(base64, "base64");
    if (gzipped) bytes = zlib.gunzipSync(bytes);
    writeFile(path.join(outDir, "page"), name, bytes);
    manifest.files[name] = { mime, bytes: bytes.length, sha256: sha256(bytes) };
  }

  // 2. The modules.
  const mapMatch = html.match(/<script type="importmap">(.*?)<\/script>/s);
  if (!mapMatch) throw new Error("the page has no import map");
  const imports = JSON.parse(mapMatch[1]).imports;
  for (const [specifier, target] of Object.entries(imports)) {
    if (!target.startsWith("data:")) {
      manifest.external[specifier] = target;
      continue;
    }
    const comma = target.indexOf(",");
    const head = target.slice(0, comma);
    const body = target.slice(comma + 1);
    const bytes = head.includes(";base64") ? Buffer.from(body, "base64") : Buffer.from(decodeURIComponent(body), "utf8");
    const file = moduleFileFor(specifier);
    writeFile(path.join(outDir, "modules"), file, bytes);
    manifest.modules[specifier] = { file, bytes: bytes.length, sha256: sha256(bytes) };
  }
  // Every module is an ES module, whatever its extension.
  writeFile(path.join(outDir, "modules"), "package.json", Buffer.from('{"type":"module"}\n'));

  fs.writeFileSync(path.join(outDir, "manifest.json"), JSON.stringify(manifest, null, 1) + "\n");
  console.log(`page sha256 ${manifest.pageSha256}`);
  console.log(`${Object.keys(manifest.files).length} files, ${Object.keys(manifest.modules).length} modules -> ${outDir}`);
}

main();
