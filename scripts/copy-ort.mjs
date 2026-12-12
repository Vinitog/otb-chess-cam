// Copy the ONNX Runtime Web WASM/MJS runtime files into public/ort/<version>/.
//
// Why versioned: /ort/** is served `immutable, max-age=1y` (firebase.json) and cache-first by
// the service worker. With fixed filenames, an onnxruntime-web upgrade would keep serving the
// OLD wasm to returning users against the NEW JS glue, breaking Maia until site data is cleared.
// The worker resolves the same directory at runtime from `ort.env.versions.web`.
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const pkgDir = join(root, 'node_modules', 'onnxruntime-web');
const { version } = JSON.parse(readFileSync(join(pkgDir, 'package.json'), 'utf8'));
const outRoot = join(root, 'public', 'ort');
const outDir = join(outRoot, version);
const files = [
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.jsep.wasm',
  'ort-wasm-simd-threaded.jsep.mjs',
];

const alreadySynced =
  existsSync(outRoot) &&
  readdirSync(outRoot).length === 1 &&
  readdirSync(outRoot)[0] === version &&
  files.every((file) => existsSync(join(outDir, file)));

if (alreadySynced) {
  process.exit(0);
}

rmSync(outRoot, { recursive: true, force: true });
mkdirSync(outDir, { recursive: true });
for (const file of files) {
  cpSync(join(pkgDir, 'dist', file), join(outDir, file));
}
console.log(`copied onnxruntime-web ${version} runtime to public/ort/${version}/`);
