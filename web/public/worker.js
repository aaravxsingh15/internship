// Runs the model off the main thread so the page stays responsive.
import * as ort from './vendor/ort.wasm.min.mjs';
import { TILE, decode, mergeTiles, tileNms, tileWindows, toInput } from './core.js';

ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, Math.max(1, (navigator.hardwareConcurrency || 2) >> 1)) : 1;

let session;
const load = () => (session ??= ort.InferenceSession.create(
  new URL('./model/yolov8n-obb.onnx', import.meta.url).href, { executionProviders: ['wasm'] },
).catch((e) => { session = undefined; throw e; }));

self.onmessage = async ({ data: { id, bitmap } }) => {
  try {
    self.postMessage({ id, type: 'loading' });
    const model = await load();
    const { width: w, height: h } = bitmap;
    const ctx = new OffscreenCanvas(TILE, TILE).getContext('2d', { willReadFrequently: true });
    const windows = tileWindows(w, h);
    const all = [];
    const t0 = performance.now();
    for (const [i, [x, y]] of windows.entries()) {
      self.postMessage({ id, type: 'tile', done: i, total: windows.length, x, y });
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, TILE, TILE);
      ctx.drawImage(bitmap, -x, -y);
      const input = new ort.Tensor('float32', toInput(ctx.getImageData(0, 0, TILE, TILE).data), [1, 3, TILE, TILE]);
      const { output0 } = await model.run({ images: input });
      all.push(...tileNms(decode(output0.data, output0.dims[2], x, y, w, h)));
      output0.dispose();
    }
    bitmap.close();
    self.postMessage({ id, type: 'done', dets: mergeTiles(all), seconds: (performance.now() - t0) / 1000 });
  } catch (e) {
    self.postMessage({ id, type: 'error', message: String(e?.message || e) });
  }
};
