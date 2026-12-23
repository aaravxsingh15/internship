import { compare, tileWindows, toCsv, TILE } from './core.js';

const $ = (id) => document.getElementById(id);
const SVG = 'http://www.w3.org/2000/svg';
const MAX_PIXELS = 60e6;
const STYLE = {
  ship: ['Ships', '#ffc800'], plane: ['Planes', '#3aa0ff'], helicopter: ['Helicopters', '#ff5cff'],
  'large-vehicle': ['Large vehicles', '#4dff4d'], 'storage-tank': ['Storage tanks', '#2ff3ff'], harbor: ['Harbour areas', '#ff8a1f'],
};
const FRESH = '#2dffb9', GONE = '#ff5fb4';

const one = { photo: null, dets: null };
const pair = { a: null, b: null, detsA: null, detsB: null, side: 'b' };
const off = new Set(); // classes switched off
let mode = 'detect', worker = null, job = 0, busy = false, fileTarget = 'one';

const el = (tag, props = {}, ...kids) => {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...kids);
  return n;
};
const say = (text) => { $('status').textContent = text; };
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

// ---------- photos ----------

async function loadPhoto(source, name) {
  const blob = typeof source === 'string' ? await fetch(source).then((r) => {
    if (!r.ok) throw new Error('The sample photo could not be loaded.');
    return r.blob();
  }) : source;
  let bitmap;
  try { bitmap = await createImageBitmap(blob); } catch {
    throw new Error('This file could not be opened. Use a PNG, JPG or WebP photo.');
  }
  const { width: w, height: h } = bitmap;
  bitmap.close();
  if (w * h > MAX_PIXELS) throw new Error(`This photo is ${w} × ${h} pixels, too large for the browser. Crop it, or use the Python version.`);
  return { blob, name, w, h, url: URL.createObjectURL(blob) };
}

const release = (photo) => photo && URL.revokeObjectURL(photo.url);

// ---------- detector ----------

function setBusy(on) {
  busy = on;
  for (const id of ['open', 'sample', 'openA', 'openB', 'samplePair', 'modeDetect', 'modeCompare']) $(id).disabled = on;
  $('run').disabled = on || !(pair.a && pair.b);
  $('progress').hidden = $('cancel').hidden = !on;
}

async function detect(photo, label) {
  const id = ++job;
  const bitmap = await createImageBitmap(photo.blob);
  if (id !== job) { bitmap.close(); throw new DOMException('', 'AbortError'); }
  worker ??= new Worker('worker.js', { type: 'module' });
  return new Promise((resolve, reject) => {
    detect.abort = () => reject(new DOMException('', 'AbortError'));
    worker.onerror = () => {
      worker?.terminate();
      worker = null;
      reject(new Error('The detector could not start in this browser. Try a recent Chrome, Edge, Firefox or Safari.'));
    };
    worker.onmessage = ({ data: m }) => {
      if (m.id !== id) return;
      if (m.type === 'loading') {
        $('progress').removeAttribute('value');
        say('Loading the detector. The first run downloads about 27 MB.');
      } else if (m.type === 'tile') {
        $('progress').value = m.done / m.total;
        say(`${label}: reading tile ${m.done + 1} of ${m.total}`);
        drawScan(m.x, m.y, photo);
      } else if (m.type === 'done') resolve(m);
      else reject(new Error(`Detection stopped: ${m.message}`));
    };
    worker.postMessage({ id, bitmap }, [bitmap]);
  });
}

/** Runs a task with the controls locked. A failure keeps the previous result on screen. */
async function guarded(task) {
  if (busy) return;
  setBusy(true);
  try { await task(); } catch (e) {
    render();
    say(e.name === 'AbortError' ? 'Cancelled.' : e.message);
  } finally { setBusy(false); }
}

const runOne = (source, name) => guarded(async () => {
  say('Opening the photo…');
  const photo = await loadPhoto(source, name);
  showPhoto(photo);
  $('boxes').replaceChildren();
  try {
    const r = await detect(photo, 'Detecting');
    release(one.photo);
    Object.assign(one, { photo, dets: r.dets });
  } catch (e) { release(photo); throw e; }
  render();
  say(`${name}: ${plural(tileWindows(photo.w, photo.h).length, 'tile')} read. Hover over a box for its class and confidence.`);
});

const runPair = () => guarded(async () => {
  pair.detsA = pair.detsB = null;
  showPhoto(pair.a); $('boxes').replaceChildren();
  const a = await detect(pair.a, 'Before');
  showPhoto(pair.b); $('boxes').replaceChildren();
  const b = await detect(pair.b, 'After');
  Object.assign(pair, { detsA: a.dets, detsB: b.dets, side: 'b' });
  render();
  const same = pair.a.w === pair.b.w && pair.a.h === pair.b.h;
  say(same ? 'Switch between Before and After to check each change.'
    : 'These photos have different sizes, so positions may not line up. Treat the changes with care.');
});

const choosePair = (side, source, name) => guarded(async () => {
  const photo = await loadPhoto(source, name);
  release(pair[side]);
  pair[side] = photo;
  pair.detsA = pair.detsB = null;
  pair.side = side;
  render();
  say(pair.a && pair.b ? 'Both photos are ready.' : `Now choose the ${side === 'a' ? 'after' : 'before'} photo.`);
});

// ---------- drawing ----------

function showPhoto(photo) {
  const img = $('photo');
  img.width = photo.w; img.height = photo.h; img.src = photo.url;
  img.alt = `Photo being analysed: ${photo.name}`;
  $('boxes').setAttribute('viewBox', `0 0 ${photo.w} ${photo.h}`);
}

function drawScan(x, y, photo) {
  const r = document.createElementNS(SVG, 'rect');
  for (const [k, v] of Object.entries({
    x, y, width: Math.min(TILE, photo.w - x), height: Math.min(TILE, photo.h - y), class: 'scan',
  })) r.setAttribute(k, v);
  $('boxes').replaceChildren(r);
}

function polygon(d, color, cls, note) {
  const p = document.createElementNS(SVG, 'polygon');
  p.setAttribute('points', d.poly.map((q) => q.map((v) => v.toFixed(1)).join()).join(' '));
  p.style.setProperty('--c', color);
  if (cls) p.setAttribute('class', cls);
  const t = document.createElementNS(SVG, 'title');
  t.textContent = `${note}${d.name.replace('-', ' ')}, ${Math.round(d.conf * 100)}% confidence`;
  p.append(t);
  return p;
}

const minConf = () => $('conf').value / 100;
const shown = () => (one.dets || []).filter((d) => d.conf >= minConf() && !off.has(d.name));

function renderOne() {
  if (one.photo) showPhoto(one.photo);
  const dets = shown();
  // Large areas go first so that small boxes stay on top and can be hovered.
  const order = [...dets].sort((a, b) => (b.name === 'harbor') - (a.name === 'harbor'));
  $('boxes').replaceChildren(...order.map((d) => polygon(d, STYLE[d.name][1], '', '')));
  $('total').textContent = one.dets ? dets.length : '–';
  $('totalLabel').textContent = dets.length === 1 ? 'object' : 'objects';
  $('counts').replaceChildren(...Object.entries(STYLE).map(([name, [label, color]]) => {
    const n = (one.dets || []).filter((d) => d.name === name && d.conf >= minConf()).length;
    const box = el('input', { type: 'checkbox', id: `c-${name}`, checked: !off.has(name) });
    box.onchange = () => {
      if (box.checked) off.delete(name); else off.add(name);
      renderOne();
      $(`c-${name}`).focus();
    };
    const chip = el('i');
    chip.style.setProperty('--c', color);
    return el('label', {}, box, chip, el('span', { textContent: label }), el('b', { textContent: n }));
  }));
}

function renderPair() {
  $('nameA').textContent = pair.a?.name ?? 'Choose a photo';
  $('nameB').textContent = pair.b?.name ?? 'Choose a photo';
  $('showA').setAttribute('aria-pressed', pair.side === 'a');
  $('showB').setAttribute('aria-pressed', pair.side === 'b');
  $('showA').disabled = !pair.a;
  $('showB').disabled = !pair.b;
  const photo = pair[pair.side] || pair.a || pair.b;
  $('scene').hidden = !photo;
  if (photo) showPhoto(photo);
  $('boxes').replaceChildren();
  $('results').hidden = !pair.detsB;
  if (!pair.detsB) return;
  const keep = (d) => d.conf >= minConf();
  const { summary, fresh, departed } = compare(pair.detsA.filter(keep), pair.detsB.filter(keep), +$('dist').value);
  pair.changes = { fresh, departed };
  $('boxes').replaceChildren(
    ...departed.map((d) => polygon(d, GONE, 'departed', 'Departed: ')),
    ...fresh.map((d) => polygon(d, FRESH, 'fresh', 'New: ')),
  );
  $('total').textContent = fresh.length + departed.length;
  $('totalLabel').textContent = 'possible changes';
  const cell = (t, c = '') => el('td', { textContent: t, className: c });
  $('counts').replaceChildren(
    el('table', {}, el('thead', {}, el('tr', {}, ...['Class', 'Before', 'After', 'New', 'Gone'].map((t) => el('th', { textContent: t, scope: 'col' })))),
      el('tbody', {}, ...summary.map((s) => el('tr', {}, el('th', { textContent: STYLE[s.name][0], scope: 'row' }),
        cell(s.before), cell(s.after), cell(s.new, 'n'), cell(s.departed, 'g'))))),
    el('p', { className: 'key' }, el('span', { textContent: 'New' }), el('span', { className: 'gone', textContent: 'Departed' })),
  );
}

function render() {
  const cmp = mode === 'compare';
  $('modeDetect').setAttribute('aria-pressed', !cmp);
  $('modeCompare').setAttribute('aria-pressed', cmp);
  $('openOne').hidden = cmp;
  $('openTwo').hidden = $('dates').hidden = $('distField').hidden = !cmp;
  $('scene').hidden = $('results').hidden = false;
  if (!busy) $('run').disabled = !(pair.a && pair.b);
  if (cmp) renderPair(); else renderOne();
}

// ---------- events ----------

function pick(target) { fileTarget = target; $('file').value = ''; $('file').click(); }
function openFile(file, target) {
  if (!file) return;
  if (target === 'one') runOne(file, file.name); else choosePair(target, file, file.name);
}

$('file').onchange = (e) => openFile(e.target.files[0], fileTarget);
$('open').onclick = () => pick('one');
$('openA').onclick = () => pick('a');
$('openB').onclick = () => pick('b');
$('sample').onclick = () => runOne('samples/harbour.jpg', 'Sample harbour');
$('run').onclick = runPair;
$('samplePair').onclick = async () => {
  await choosePair('a', 'samples/harbour.jpg', 'Sample harbour');
  await choosePair('b', 'samples/harbour-later.jpg', '8 ships painted out');
  if (pair.a && pair.b) await runPair();
  if (pair.detsB) say('Simulated pair: 8 ships were painted out of the second photo. Extra changes are detector errors.');
};
$('cancel').onclick = () => { job++; worker?.terminate(); worker = null; detect.abort?.(); };
$('modeDetect').onclick = () => { mode = 'detect'; render(); say(one.photo ? one.photo.name : 'Open a photo to begin.'); };
$('modeCompare').onclick = () => { mode = 'compare'; render(); say(pair.detsB ? 'Switch between Before and After to check each change.' : 'Choose two photos of the same place, or try the simulated pair.'); };
for (const s of ['a', 'b']) $(s === 'a' ? 'showA' : 'showB').onclick = () => { if (!busy) { pair.side = s; renderPair(); } };
$('conf').oninput = () => { $('confOut').textContent = `${$('conf').value}%`; if (!busy) render(); };
$('dist').oninput = () => { $('distOut').textContent = `${$('dist').value} px`; if (!busy) render(); };
$('csv').onclick = () => {
  const { fresh = [], departed = [] } = pair.changes || {};
  const text = mode === 'detect' ? toCsv(shown())
    : ['change,' + toCsv([]), ...[['new', fresh], ['departed', departed]].flatMap(([c, ds]) => toCsv(ds).split('\n').slice(1).map((r) => `${c},${r}`))].join('\n');
  const url = URL.createObjectURL(new Blob([text], { type: 'text/csv' }));
  el('a', { href: url, download: mode === 'detect' ? 'skywatch_detections.csv' : 'skywatch_changes.csv' }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

const view = $('view');
let depth = 0;
view.ondragenter = (e) => { e.preventDefault(); depth++; view.classList.add('over'); };
view.ondragleave = () => { if (--depth <= 0) { depth = 0; view.classList.remove('over'); } };
view.ondragover = (e) => e.preventDefault();
view.ondrop = (e) => {
  e.preventDefault();
  depth = 0;
  view.classList.remove('over');
  openFile(e.dataTransfer.files[0], mode === 'detect' ? 'one' : pair.a && !pair.b ? 'b' : pair.a ? pair.side : 'a');
};

// Open with a saved result of the same model, so there is something to see before any download.
render();
guarded(async () => {
  const [photo, dets] = await Promise.all([
    loadPhoto('samples/harbour.jpg', 'Sample harbour'),
    fetch('samples/harbour.json').then((r) => r.json()),
  ]);
  Object.assign(one, { photo, dets });
  render();
  say('Sample result, saved earlier. Open a photo to run the detector yourself.');
});
