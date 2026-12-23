// Detection logic shared by the page and its worker. Mirrors common.py, infer_scene.py and change_detect.py.

export const TILE = 1024;
export const OVERLAP = 200;
export const MIN_CONF = 0.25;

// Class ids of the DOTA-pretrained model that SkyWatch keeps.
export const CLASSES = {
  0: 'plane', 1: 'ship', 2: 'storage-tank', 7: 'harbor', 9: 'large-vehicle', 11: 'helicopter',
};
const MODEL_CLASSES = 15;

function starts(length) {
  if (length <= TILE) return [0];
  const out = [];
  for (let s = 0; s <= length - TILE; s += TILE - OVERLAP) out.push(s);
  if (out.at(-1) !== length - TILE) out.push(length - TILE);
  return out;
}

export function tileWindows(w, h) {
  return starts(h).flatMap((y) => starts(w).map((x) => [x, y]));
}

/** RGBA pixels to the 1x3xHxW float input the model expects. */
export function toInput(rgba) {
  const n = TILE * TILE;
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    out[i] = rgba[i * 4] / 255;
    out[i + n] = rgba[i * 4 + 1] / 255;
    out[i + 2 * n] = rgba[i * 4 + 2] / 255;
  }
  return out;
}

function touchesInnerEdge([x0, y0, x1, y1], tx, ty, w, h) {
  const m = 3;
  return (tx > 0 && x0 <= tx + m) || (ty > 0 && y0 <= ty + m)
    || (tx + TILE < w && x1 >= tx + TILE - m) || (ty + TILE < h && y1 >= ty + TILE - m);
}

const boundsOf = (p) => {
  const xs = p.map((q) => q[0]), ys = p.map((q) => q[1]);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
};

/** Raw output rows are cx, cy, w, h, 15 class scores, angle. Returns boxes in scene coordinates. */
export function decode(out, anchors, tx, ty, w, h) {
  const dets = [];
  for (let i = 0; i < anchors; i++) {
    let cls = 0, conf = 0;
    for (let c = 0; c < MODEL_CLASSES; c++) {
      const s = out[(4 + c) * anchors + i];
      if (s > conf) { conf = s; cls = c; }
    }
    if (conf < MIN_CONF || !CLASSES[cls]) continue;
    const cx = out[i] + tx, cy = out[anchors + i] + ty;
    if (cx < 0 || cy < 0 || cx >= w || cy >= h) continue; // found in the padding
    const bw = out[2 * anchors + i] / 2, bh = out[3 * anchors + i] / 2;
    const a = out[(4 + MODEL_CLASSES) * anchors + i];
    const ux = Math.cos(a) * bw, uy = Math.sin(a) * bw, vx = -Math.sin(a) * bh, vy = Math.cos(a) * bh;
    const poly = [
      [cx + ux + vx, cy + uy + vy], [cx + ux - vx, cy + uy - vy],
      [cx - ux - vx, cy - uy - vy], [cx - ux + vx, cy - uy + vy],
    ];
    dets.push({ cls, name: CLASSES[cls], conf, poly, cut: touchesInnerEdge(boundsOf(poly), tx, ty, w, h) });
  }
  return dets;
}

const cross = (a, b, p) => (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);

function signedArea(p) {
  let s = 0;
  for (let i = 0; i < p.length; i++) {
    const a = p[i], b = p[(i + 1) % p.length];
    s += a[0] * b[1] - b[0] * a[1];
  }
  return s / 2;
}

/** Overlap area of two convex polygons (Sutherland-Hodgman clipping). */
export function overlapArea(p, q) {
  const clip = signedArea(q) < 0 ? [...q].reverse() : q;
  let poly = p;
  for (let i = 0; i < clip.length && poly.length; i++) {
    const a = clip[i], b = clip[(i + 1) % clip.length], next = [];
    for (let j = 0; j < poly.length; j++) {
      const c = poly[j], d = poly[(j + 1) % poly.length];
      const sc = cross(a, b, c), sd = cross(a, b, d);
      if (sc >= 0) next.push(c);
      if ((sc > 0 && sd < 0) || (sc < 0 && sd > 0)) {
        const t = sc / (sc - sd);
        next.push([c[0] + t * (d[0] - c[0]), c[1] + t * (d[1] - c[1])]);
      }
    }
    poly = next;
  }
  return poly.length < 3 ? 0 : Math.abs(signedArea(poly));
}

function suppress(dets, isDuplicate) {
  const kept = [];
  for (const d of dets) {
    d.box ??= boundsOf(d.poly);
    d.area ??= Math.abs(signedArea(d.poly));
    if (d.area <= 0) continue;
    const dup = kept.some((k) => {
      if (k.cls !== d.cls || d.box[2] < k.box[0] || k.box[2] < d.box[0]
        || d.box[3] < k.box[1] || k.box[3] < d.box[1]) return false;
      const inter = overlapArea(d.poly, k.poly);
      return inter > 0 && isDuplicate(d, k, inter);
    });
    if (!dup) kept.push(d);
  }
  return kept;
}

const iou = (d, k, inter) => inter / (d.area + k.area - inter);

/** Ordinary NMS inside one tile, done before tiles are merged. */
export function tileNms(dets) {
  return suppress(dets.sort((a, b) => b.conf - a.conf), (d, k, i) => iou(d, k, i) > 0.5);
}

/** Merge all tiles. Boxes sliced by a tile edge go last and give way to complete ones. */
export function mergeTiles(dets) {
  const order = dets.sort((a, b) => a.cut - b.cut || b.conf - a.conf);
  return suppress(order, (d, k, i) => (d.cut && !k.cut && i / d.area > 0.3)
    || iou(d, k, i) > 0.5 || i / Math.min(d.area, k.area) > 0.8)
    .sort((a, b) => b.conf - a.conf)
    .map(({ cls, name, conf, poly }) => ({ cls, name, conf, poly }));
}

export const centre = (d) => [
  d.poly.reduce((s, p) => s + p[0], 0) / 4, d.poly.reduce((s, p) => s + p[1], 0) / 4,
];

/** Minimum-cost assignment (Hungarian). Needs rows <= columns; returns the column for each row. */
export function assign(cost) {
  const n = cost.length, m = n ? cost[0].length : 0;
  const u = new Float64Array(n + 1), v = new Float64Array(m + 1);
  const p = new Int32Array(m + 1), way = new Int32Array(m + 1);
  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    const min = new Float64Array(m + 1).fill(Infinity), used = new Uint8Array(m + 1);
    do {
      used[j0] = 1;
      const i0 = p[j0];
      let delta = Infinity, j1 = 0;
      for (let j = 1; j <= m; j++) {
        if (used[j]) continue;
        const cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
        if (cur < min[j]) { min[j] = cur; way[j] = j0; }
        if (min[j] < delta) { delta = min[j]; j1 = j; }
      }
      for (let j = 0; j <= m; j++) {
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else min[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  const out = new Array(n).fill(-1);
  for (let j = 1; j <= m; j++) if (p[j]) out[p[j] - 1] = j - 1;
  return out;
}

/** Match same-class objects across two dates by centre distance in pixels. */
export function compare(before, after, maxDist) {
  const summary = [], fresh = [], departed = [];
  for (const name of [...new Set([...before, ...after].map((d) => d.name))].sort()) {
    const b = before.filter((d) => d.name === name), a = after.filter((d) => d.name === name);
    const hitB = new Set(), hitA = new Set();
    if (a.length && b.length) {
      const swap = b.length > a.length;
      const [r, c] = swap ? [a, b] : [b, a];
      const rc = r.map(centre), cc = c.map(centre);
      const cost = rc.map((p) => cc.map((q) => Math.hypot(p[0] - q[0], p[1] - q[1])));
      assign(cost).forEach((j, i) => {
        if (cost[i][j] > maxDist) return;
        hitB.add(swap ? j : i);
        hitA.add(swap ? i : j);
      });
    }
    const n = a.filter((_, i) => !hitA.has(i)), g = b.filter((_, i) => !hitB.has(i));
    fresh.push(...n);
    departed.push(...g);
    summary.push({ name, before: b.length, after: a.length, new: n.length, departed: g.length });
  }
  return { summary, fresh, departed };
}

/** Same columns as the Python CSV, so change_detect.py can read it. */
export function toCsv(dets) {
  const head = 'cls,name,conf,x1,y1,x2,y2,x3,y3,x4,y4,cx,cy';
  return [head, ...dets.map((d) => [d.cls, d.name, d.conf.toFixed(4),
    ...d.poly.flat().map((v) => v.toFixed(1)), ...centre(d).map((v) => v.toFixed(1))].join(','))].join('\n');
}
