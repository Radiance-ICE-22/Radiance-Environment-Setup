// splat/hit.ts: the box hit rule, mirrored from semantics/tests/test_evaluate.py (score_against / hit_box).
import { test } from "node:test";
import assert from "node:assert/strict";
import { boxDistance, isHit } from "../src/splat/hit.ts";

type V = [number, number, number];
const cand = (c: V, half = 0.1) => ({ centroid: c, box: { lo: c.map((x) => x - half) as V, hi: c.map((x) => x + half) as V } }) as never;
const box = { lo: [-0.5, -0.5, -1.0] as V, hi: [0.5, 0.5, 0.0] as V };

test("boxDistance: 0 inside, Euclidean outside", () => {
  assert.equal(boxDistance([0, 0, -0.5], box), 0);
  assert.ok(Math.abs(boxDistance([1.5, 0, -0.5], box) - 1.0) < 1e-12);
  assert.ok(Math.abs(boxDistance([1.5, 1.5, -0.5], box) - Math.SQRT2) < 1e-12);
});

test("no candidate: no hit", () => {
  assert.deepEqual(isHit(undefined, [0, 0, 0]), { hit: false, err: null });
});

test("old rule without an extent: centroid within 0.75 m, err = centroid distance", () => {
  assert.deepEqual(isHit(cand([0, 0.7, -0.5]), [0, 0, -0.5]), { hit: true, err: 0.7 });
  assert.equal(isHit(cand([0, 1.2, -0.5]), [0, 0, -0.5]).hit, false);
});

test("box rule: a centroid far from the point but near the annotated extent hits; err = distance to the extent", () => {
  const c = cand([0, 1.2, -0.5]);                       // 1.2 m from the point, 0.7 m from the box
  assert.equal(isHit(c, [0, 0, -0.5]).hit, false);
  const h = isHit(c, [0, 0, -0.5], box);
  assert.equal(h.hit, true);
  assert.ok(Math.abs(h.err! - 0.7) < 1e-12);
  assert.equal(isHit(cand([0, 1.9, -0.5]), [0, 0, -0.5], box).hit, false);
  assert.deepEqual(isHit(cand([0, 0.2, -0.5]), [0, 0, -0.5], box), { hit: true, err: 0 });
});

test("box rule keeps the old rule: the padded candidate box holding the point still hits", () => {
  const big = { centroid: [0, 3, -0.5], box: { lo: [-1, -1, -2], hi: [1, 5, 1] } } as never;
  assert.equal(isHit(big, [0, 0, -0.5], box).hit, true);
});
