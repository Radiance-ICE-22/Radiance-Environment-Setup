#!/usr/bin/env python3
"""
route_plan.py — Fly to's route through the free space (fly_to.py's course stage). CPU, seconds per route.

A route is a course with up to MAX_VIA via points between two goals. The first guesses are ways through a 0.1 m grid of
the waypoint box, from nearly the shortest to the clearest. Then the via points are moved until the path that is flown
(smooth, end hover included) has the target gap to the scenery, with as little detour and as few via points as possible.
The gap is course_tools.py's: distance to the 5th-nearest sparse point minus the 0.19 m sphere around the drone.

smooth_paths() is the path FiGS flies for a course with fixed keyframe times (expert Viper_fixed: min_time_snap.py with
kT = None), in closed form: polynomials with the least snap through the keyframes' fixed cells, every free derivative
chosen by the solver. 0.1 ms instead of half a second, so a search can look at thousands of courses; fly_to.py still
checks the chosen one with the real solver (course_tools.py preview).
"""
import math
from functools import lru_cache

import numpy as np

NDR = 5                     # position .. snap at every keyframe, as MinTimeSnap (Kdr = 4 for x, y, z)
HZ = 20                     # samples per second at least, as FiGS: fewer step over narrow spots
BODY, K_NEAR = 0.19, 5      # m, points: the gap as fly_to.py asks course_tools.py preview for it
TARGET = 0.30               # m: the gap aimed for, as query.find_approach's (flights need ~0.25 m)
CELL, FINE = 0.10, 0.05     # m: grid of the first guesses; grid of the gaps the search looks up (error < 0.03 m)
WIDE = 0.45                 # m: the first guesses prefer cells with this gap (a smooth path cuts corners)
OUT = 0.25                  # m: how far the smooth path may leave the waypoint box (the cameras' box is 0.5 m further)
MAX_VIA = 3                 # via points per hop
PER_M = 0.01                # m of gap that a metre of path must bring
PER_VIA = 0.02              # m of gap that another via point must bring
MIN_DT = 0.5                # s: shortest leg between two keyframes (two via points on one spot make no course)
ACC, TURN = 2.3, 1.3        # m/s², rad/s: the most on courses that students have flown (circuit, fly_loop3_legs_leg1)
PER_STRAIN = 0.3            # m of gap that going over ACC or TURN by 100 % must bring
ENOUGH = 0.02               # m: a lack of gap not worth another search
ROUNDS, POP, TOL = 300, 10, 0.01     # differential evolution: generations, courses per unknown, spread of the costs at
                            # which it stops (~4 s per route; far longer searches find a few mm more on average)


# ── the path that is flown ───────────────────────────────────────────────────────
# A segment is a degree-9 polynomial on [0, 1], given by its 5 + 5 end derivatives.
def _power(k, t):
    """k-th derivative of 1, t, .. t^9."""
    return np.array([math.perm(j, k) * t ** (j - k) if j >= k else 0.0 for j in range(2 * NDR)])


_C = np.linalg.inv(np.array([_power(k, t) for t in (0.0, 1.0) for k in range(NDR)]))        # coefficients = _C @ ends


@lru_cache(None)
def _cost(d):
    """R with ends @ R @ ends = the integral of the squared d-th derivative."""
    return _C.T @ np.array([[math.perm(i, d) * math.perm(j, d) / (i + j - 2 * d + 1) if min(i, j) >= d else 0.0
                             for j in range(2 * NDR)] for i in range(2 * NDR)]) @ _C


@lru_cache(None)
def _samples(n):
    """[position, velocity, acceleration] x n + 1 even samples x end derivatives."""
    return np.array([[_power(k, t) for t in np.linspace(0, 1, n + 1)] for k in range(3)]) @ _C


def _steps(t):
    """Samples per segment for N courses with keyframe times t [N, K]: the same for all N."""
    return [8 * math.ceil(h * HZ / 8) for h in np.diff(t, axis=1).max(0)]


def smooth_paths(courses, derivs=1, rows=(0, 1, 2), least=4):
    """Times [N, n] and positions [N, n, 3] (derivs 2, 3: also velocity, acceleration) of the paths flown for N
    keyframe dicts of a course file ({"t", "fo"}: rows of fixed cells, None = free) with the same cells fixed.
    rows, least: the flat outputs and the derivative kept small; yaw is rows=(3,), least=2."""
    N, K, M = len(courses), len(courses[0]), len(rows)
    t = np.array([[k["t"] for k in c.values()] for c in courses], float)
    cells = [(i, d) for i, k in enumerate(courses[0].values()) for d, v in enumerate(k["fo"][rows[0]][:NDR]) if v is not None]
    for i, k in enumerate(courses[0].values()):
        if any([d for d, v in enumerate(k["fo"][r][:NDR]) if v is not None] != [d for j, d in cells if j == i] for r in rows):
            raise ValueError("the rows of a keyframe must have the same free cells")
    X = np.zeros((N, K * NDR, M))
    for c, x in zip(courses, X):
        fo = [k["fo"] for k in c.values()]
        x[[i * NDR + d for i, d in cells]] = [[fo[i][r][d] for r in rows] for i, d in cells]
    free = np.ones(K * NDR, bool)
    free[[i * NDR + d for i, d in cells]] = False
    dt = np.diff(t, axis=1)
    S = np.tile(dt[..., None] ** np.arange(NDR), 2)               # end derivatives in s → in segment lengths
    R = np.zeros((N, K * NDR, K * NDR))
    for i in range(K - 1):                                        # 1 - 2 x least would be the integral; FiGS's
        j = slice(i * NDR, (i + 2) * NDR)                         # generate_Q leaves out dt/2: this is what is flown
        R[:, j, j] += _cost(least) * S[:, i, :, None] * S[:, i, None] * (dt[:, i] ** (-2.0 * least))[:, None, None]
    if free.any():
        A = R[:, free][:, :, free]
        w = 1 / np.sqrt(np.einsum("nii->ni", A))[..., None]
        X[:, free] = w * np.linalg.solve(A * w * w.transpose(0, 2, 1), -w * (R[:, free][:, :, ~free] @ X[:, ~free]))
    out = [[] for _ in range(derivs + 1)]
    for i, n in enumerate(_steps(t)):
        end = None if i == K - 2 else -1                          # the next segment starts with this one's last sample
        out[0].append((t[:, i, None] + dt[:, i, None] * np.linspace(0, 1, n + 1))[:, :end])
        for d in range(derivs):
            x = _samples(n)[d] @ (X[:, i * NDR:(i + 2) * NDR] * S[:, i, :, None]) / dt[:, i, None, None] ** d
            out[d + 1].append(x[:, :end])
    return tuple(np.concatenate(o, 1) for o in out)


# ── search ───────────────────────────────────────────────────────────────────────
def bends(way, k):
    """The k inner points where a way bends most (again and again the one farthest from the way simplified so far)."""
    idx = [0, len(way) - 1]
    for _ in range(k):
        far, at = -1.0, None
        for a, b in zip(idx, idx[1:]):
            if b - a > 1:
                d, r = way[b] - way[a], way[a + 1:b] - way[a]
                e = np.linalg.norm(r - np.clip(r @ d / max(d @ d, 1e-9), 0, 1)[:, None] * d, axis=1)
                if e.max() > far:
                    far, at = e.max(), a + 1 + int(e.argmax())
        if at is None:
            break
        idx = sorted(idx + [at])
    return way[idx[1:-1]]


class Planner:
    """Routes in one scene. tree: KD-tree of the sparse points (course frame); wbox: the waypoint box {"lo", "hi"}."""

    def __init__(self, tree, wbox, target=TARGET):
        self.tree, self.target = tree, target
        lo, hi = np.array(wbox["lo"], float), np.array(wbox["hi"], float)
        flat = hi - lo < 0.02                                     # a capture too small for the box's margin
        self.lo, self.hi = np.where(flat, (lo + hi) / 2 - 0.01, lo), np.where(flat, (lo + hi) / 2 + 0.01, hi)
        self._ways = self._gaps = None

    def gap(self, P, workers=1):
        return self.tree.query(np.atleast_2d(P), k=K_NEAR, workers=workers)[0][:, -1] - BODY

    def gap_fast(self, P):
        """gap() looked up in a FINE grid around the waypoint box (trilinear); exact for points outside it."""
        if self._gaps is None:
            lo = self.lo - OUT - 0.5
            n = np.ceil((self.hi + OUT + 0.5 - lo) / FINE).astype(int) + 1
            X = np.stack(np.meshgrid(*[a + FINE * np.arange(k) for a, k in zip(lo, n)], indexing="ij"), -1)
            self._gaps = lo, n, self.gap(X.reshape(-1, 3), workers=4)
        lo, n, g = self._gaps
        q = (P - lo) / FINE
        away = ((q < 0) | (q > n - 1.001)).any(-1)
        q = np.clip(q, 0, n - 1.001)
        i = q.astype(int)
        f, at = q - i, (i[..., 0] * n[1] + i[..., 1]) * n[2] + i[..., 2]
        r = 0.0
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    r = r + g[at + (a * n[1] + b) * n[2] + c] * (f[..., 0] if a else 1 - f[..., 0]) \
                        * (f[..., 1] if b else 1 - f[..., 1]) * (f[..., 2] if c else 1 - f[..., 2])
        if away.any():
            r[away] = self.gap(P[away])
        return r

    def ways(self, a, b):
        """Ways a → b through the grid of the waypoint box, from nearly the shortest to the clearest."""
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
        if self._ways is None:
            n = np.maximum(2, np.ceil((self.hi - self.lo) / CELL).astype(int) + 1)
            X = np.stack(np.meshgrid(*[np.linspace(*ab, k) for *ab, k in zip(self.lo, self.hi, n)], indexing="ij"), -1)
            idx, I, J = np.arange(n.prod()).reshape(n), [], []
            for d in np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)[14:]:  # 13 of 26 ways
                I.append(idx[tuple(slice(max(0, -s), m - max(0, s)) for s, m in zip(d, n))].ravel())
                J.append(idx[tuple(slice(max(0, s), m - max(0, -s)) for s, m in zip(d, n))].ravel())
            X, I, J = X.reshape(-1, 3), np.concatenate(I), np.concatenate(J)
            self._ways = X, I, J, np.linalg.norm(X[I] - X[J], axis=1), np.clip(WIDE - self.gap(X), 0, None) / WIDE
        X, I, J, L, short = self._ways
        i, j = (int(np.linalg.norm(X - np.array(p), axis=1).argmin()) for p in (a, b))
        out = []
        for c in (3.0, 30.0, 300.0) if i != j else ():
            w = 1 + c * short ** 2
            back = dijkstra(csr_matrix((L * (w[I] + w[J]) / 2, (I, J)), shape=(len(X),) * 2), directed=False,
                            indices=i, return_predecessors=True)[1]
            way = [j]
            while way[-1] != i:
                way.append(int(back[way[-1]]))
            out.append(np.vstack([a, X[way[::-1]][1:-1], b]))
        return out

    def anchors(self, points):
        """The fixed points of a course with their gaps."""
        return [(np.array(p, float), float(self.gap(p)[0])) for p in points]

    def _lack(self, P, anchors, exact):
        """Lack of gap against the target and gap along paths P [N, n, 3]. Near an anchor, which may be tighter than
        the target, the target starts at the anchor's gap and rises by 0.5 m per metre. Leaving the waypoint box by
        more than OUT counts as a lack of gap too."""
        g = self.gap(P.reshape(-1, 3)).reshape(P.shape[:2]) if exact else self.gap_fast(P)
        want = np.full(g.shape, self.target)
        for p, ga in anchors:
            want = np.minimum(want, ga + 0.5 * np.linalg.norm(P - p, axis=2))
        at = np.array([p for p, _ in anchors] + [self.lo, self.hi])
        return np.maximum(want - g, np.maximum(at.min(0) - P, P - at.max(0)).max(2) - OUT), g

    def _flown(self, kfs, anchors, exact=False):
        """Along the paths of N keyframe dicts: lack of gap and gap [N, n], positions, accelerations, and {name: slice},
        the samples on the way to each fixed keyframe (a hover belongs to its goal)."""
        t, P, _, acc = smooth_paths(kfs, 3)
        hops, at, t0 = {}, 0, 0
        for name, n in zip(list(kfs[0])[1:], _steps(np.array([[k["t"] for k in kf.values()] for kf in kfs], float))):
            at += n
            if not name.startswith("via"):
                name = name.removesuffix("_hold")
                hops[name] = slice(hops[name].start if name in hops else t0, at + 1)
                t0 = at
        return *self._lack(P, anchors, exact), P, acc, hops

    def measure(self, variants, anchors, exact=False):
        """Lack of gap, smallest gap, length and strain (share by which ACC and TURN are exceeded) of every variant: a
        list of the courses that are flown, the same structure for all variants. The worst course counts. With several
        goals the lack is the sum over the hops, so that one bad hop does not hide the others."""
        N = len(variants)
        least, length, strain, lack = np.full(N, np.inf), np.zeros(N), np.zeros(N), {}
        for cs in zip(*variants):
            kfs = [c["waypoints"]["keyframes"] for c in cs]
            legs = [i for i, name in enumerate(list(kfs[0])[1:]) if not name.endswith("_hold")]
            ok = np.diff([[k["t"] for k in kf.values()] for kf in kfs], axis=1)[:, legs].min(1) >= MIN_DT
            lack.setdefault("", np.zeros(N))[~ok] = np.inf
            least[~ok], length[~ok] = -np.inf, np.inf
            if ok.any():
                kfs = [kf for kf, o in zip(kfs, ok) if o]
                x, g, P, acc, hops = self._flown(kfs, anchors, exact)
                for name, j in hops.items():
                    worst = lack.setdefault(name, np.zeros(N))
                    worst[ok] = np.maximum(worst[ok], x[:, j].max(1))
                least[ok] = np.minimum(least[ok], g.min(1))
                length[ok] = np.maximum(length[ok], np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1))
                acc = np.sqrt((acc ** 2).sum(2).max(1))
                turn = np.abs(smooth_paths(kfs, 2, rows=(3,), least=2)[2]).max((1, 2))
                strain[ok] = np.maximum(strain[ok], np.clip(acc / ACC - 1, 0, None) + np.clip(turn / TURN - 1, 0, None))
        return sum(lack.values()), least, length, strain

    def by_hop(self, courses, anchors):
        """{name of a fixed keyframe: (lack of gap, smallest gap) on the way to it}, the worst over the courses."""
        out = {}
        for c in courses:
            lack, gap, _, _, hops = self._flown([c["waypoints"]["keyframes"]], anchors, True)
            for name, j in hops.items():
                x, g = out.get(name, (0.0, math.inf))
                out[name] = max(x, float(lack[0, j].max())), min(g, float(gap[0, j].min()))
        return out

    def plan(self, a, b, build, anchors, now=()):
        """Via points between a and b. build(V) → the courses that are flown with the via points V ([k, 3]), now: via
        points to start from. For 1 .. MAX_VIA points a differential evolution starts from the ways through the grid,
        from `now` and from the best course with one point less; of these and the straight course the cheapest counts:
        lack of gap + PER_M x length + PER_STRAIN x strain + PER_VIA x points. Returns (V, {"lack", "gap", ..})."""
        from scipy.optimize import differential_evolution
        a, b, V = np.array(a, float), np.array(b, float), np.zeros((0, 3))

        def result(V):
            lack, gap, length, strain = (float(x[0]) for x in self.measure([build(V)], anchors, exact=True))
            return V, {"lack": lack, "gap": gap, "length": length, "strain": strain,
                       "cost": lack + PER_M * length + PER_STRAIN * strain + PER_VIA * len(V)}

        def cost(X):
            lack, _, length, strain = self.measure([build(x.reshape(-1, 3)) for x in X.T], anchors)
            return np.minimum(lack + PER_M * length + PER_STRAIN * strain, 99.0)

        found = [result(V)]
        if len(now):
            found.append(result(np.array(now, float)))
        if found[0][1]["lack"] <= 0 and found[0][1]["strain"] <= 0:
            return found[0]
        ways = self.ways(a, b)
        for k in range(1, MAX_VIA + 1):
            pts = np.vstack([a, V, b])
            first = [x for x in (bends(w, k) for w in ways) if len(x) == k] \
                + [np.insert(V, i, (pts[i] + pts[i + 1]) / 2, axis=0) for i in range(k)] \
                + ([np.array(now, float)] if len(now) == k else [])
            lo, hi, n, rng = np.tile(self.lo, k), np.tile(self.hi, k), max(24, 3 * k * POP), np.random.default_rng(0)
            X = [first[i % len(first)].ravel() + (i >= len(first)) * 0.25 * rng.standard_normal(3 * k) for i in range(n)]
            V = differential_evolution(cost, list(zip(lo, hi)), init=np.clip(X, lo, hi), vectorized=True,
                                       updating="deferred", maxiter=ROUNDS, tol=TOL, polish=False, seed=0).x.reshape(-1, 3)
            found.append(result(V))
            if found[-1][1]["lack"] + PER_STRAIN * found[-1][1]["strain"] <= PER_VIA:
                break                                             # another point costs more than it can bring
        return min(found, key=lambda f: f[1]["cost"])
