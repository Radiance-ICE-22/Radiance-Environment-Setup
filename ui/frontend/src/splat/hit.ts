// The goal hit rule of the splat editor's "Query all", the same as the gates (radiance_semantics.query.score_against).
import type { AnnBox, Candidate } from "../api";
import type { Vec3 } from "../course/model";

/** Distance from p to the axis-aligned box [lo, hi] (0 inside): radiance_semantics.query.box_distance. */
export const boxDistance = (p: number[], b: AnnBox) =>
  Math.hypot(...[0, 1, 2].map((a) => Math.max(0, b.lo[a] - p[a], p[a] - b.hi[a])));
/** The box rule of radiance_semantics.query.score_against (hit_box / error_box, the gates since 1 Dec 2026): the
 *  candidate box + 0.3 m holds the annotation or its centroid is within 0.75 m of it (the old rule), OR, when the
 *  instance has an annotated extent, the centroid is within 0.75 m of that extent (0 inside). err = error_box. */
export function isHit(c: Candidate | undefined, p: Vec3, gt?: AnnBox | null): { hit: boolean; err: number | null } {
  if (!c) return { hit: false, err: null };
  const e = Math.hypot(c.centroid[0] - p[0], c.centroid[1] - p[1], c.centroid[2] - p[2]);
  const inside = [0, 1, 2].every((a) => p[a] >= c.box.lo[a] - 0.3 && p[a] <= c.box.hi[a] + 0.3);
  const old = inside || e <= 0.75;
  if (!gt) return { hit: old, err: e };
  const eb = boxDistance(c.centroid, gt);
  return { hit: old || eb <= 0.75, err: eb };
}
