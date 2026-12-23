// Copies the runtime and fonts out of node_modules so the site makes no third-party requests.
import { copyFileSync, mkdirSync } from 'node:fs';

mkdirSync('public/vendor', { recursive: true });
const copy = (from, to) => copyFileSync(`node_modules/${from}`, `public/vendor/${to}`);
for (const f of ['ort.wasm.min.mjs', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) copy(`onnxruntime-web/dist/${f}`, f);
for (const w of [400, 600]) copy(`@fontsource/barlow/files/barlow-latin-${w}-normal.woff2`, `barlow-${w}.woff2`);
copy('@fontsource/barlow-semi-condensed/files/barlow-semi-condensed-latin-600-normal.woff2', 'barlow-semi-condensed-600.woff2');
