import test from 'node:test';
import assert from 'node:assert/strict';
import { assign, compare, mergeTiles, overlapArea, tileWindows, toCsv } from './public/core.js';

const sq = (x, y, s) => [[x, y], [x + s, y], [x + s, y + s], [x, y + s]];
const det = (x, y, s, conf, cut = false, cls = 1, name = 'ship') => ({ cls, name, conf, cut, poly: sq(x, y, s) });

test('tiles match the Python version', () => {
  assert.deepEqual(tileWindows(1900, 1024), [[0, 0], [824, 0], [876, 0]]);
  assert.deepEqual(tileWindows(600, 500), [[0, 0]]);
});

test('overlap works for either winding and rotated boxes', () => {
  assert.equal(overlapArea(sq(0, 0, 10), sq(5, 5, 10)), 25);
  assert.equal(overlapArea(sq(0, 0, 10), sq(5, 5, 10).reverse()), 25);
  assert.equal(overlapArea(sq(0, 0, 10), [[5, 0], [10, 5], [5, 10], [0, 5]]), 50);
  assert.equal(overlapArea(sq(0, 0, 10), sq(20, 0, 5)), 0);
});

test('a complete box beats a higher-scoring slice', () => {
  assert.equal(mergeTiles([det(50, 0, 100, 0.9), det(0, 0, 100, 0.6)]).length, 2);
  assert.deepEqual(mergeTiles([det(50, 0, 100, 0.9, true), det(0, 0, 100, 0.6)]).map((d) => d.conf), [0.6]);
  assert.equal(mergeTiles([det(0, 0, 100, 0.9), det(0, 0, 100, 0.6, false, 0, 'plane')]).length, 2);
});

test('assignment is optimal, not greedy', () => {
  assert.deepEqual(assign([[1, 2], [1, 9]]), [1, 0]);
});

test('change report, including more objects before than after', () => {
  const r = compare(
    [det(0, 0, 4, 0.9), det(100, 0, 4, 0.9), det(50, 0, 4, 0.9, false, 0, 'plane')],
    [det(2, 0, 4, 0.9), det(400, 0, 4, 0.9)], 10,
  );
  assert.deepEqual(r.summary, [
    { name: 'plane', before: 1, after: 0, new: 0, departed: 1 },
    { name: 'ship', before: 2, after: 2, new: 1, departed: 1 },
  ]);
  const gone = compare([det(0, 0, 4, 0.9), det(9, 0, 4, 0.9)], [det(9, 0, 4, 0.9)], 5).departed;
  assert.equal(gone.length, 1);
  assert.equal(gone[0].poly[0][0], 0);
  assert.deepEqual(compare([], [], 5).summary, []);
});

test('CSV has the Python columns', () => {
  assert.equal(toCsv([det(0, 0, 4, 0.9)]),
    'cls,name,conf,x1,y1,x2,y2,x3,y3,x4,y4,cx,cy\n1,ship,0.9000,0.0,0.0,4.0,0.0,4.0,4.0,0.0,4.0,2.0,2.0');
});
