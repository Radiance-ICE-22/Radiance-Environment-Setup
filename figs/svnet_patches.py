"""Runtime patches to upstream SousVide for our SV-Net experiments (no upstream file is edited).

thrust_label = "nf_c" (pilot config key, e.g. Maverick_cn.json)
    The expert's normalised thrust is nf ~ -g / c, where c = n_rotors * kt / m is the frame's thrust
    gain. commNet sees no c directly (only histNet's feature vector), and a student trained on nf has
    to learn the division, which it doesn't for high-c (overpowered) frames (GALLEY_UI.md §6,
    Maverick_c). With this label commNet predicts a = nf * c / g (the commanded specific thrust in g,
    ~ -1 at hover for every frame), and at flight time the command is nf = a * g / c_hat, with c_hat
    histNet's own estimate of c (histNet must predict ["c"]), times the pilot's "c_hat_scale" (default 1).

    - observe: the commNet "command" label's first column is multiplied by c / g, with c the
      rollout's true frame parameter (params[2] from compute_prms).
    - Policy.forward: the commNet output's first column is multiplied by g / c_hat (c_hat clamped to
      [C_MIN, C_MAX]), so everything downstream of the policy (the pilot's state, the simulator, the
      in-loop evaluation during training) sees a physical nf.

start_density = [[t_from, t_to, factor], ...] (method config key, e.g. data_beta_wide_early.json)
    Upstream spreads rollout start times evenly over the course (rate x reps per second, jittered by
    +-1/rate). With this key the start density in [t0 + t_from, t0 + t_to) is multiplied by factor:
    (factor - 1) x reps x rate extra starts per second there, on the same jittered grid. Added for the
    8 m hop, whose students lag in the acceleration phase (GALLEY_UI.md §6, 18 Dec).

Depth renders (always, 21 Dec): save_rollouts drops the rollout images' "depth" array before saving. Only
    rgb is read downstream (observation_generator), so this only saves disk (a quarter of rollout data).

Call install() once, before any SousVide pilot is built. Pilots and methods without the keys are untouched.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

G = 9.81
C_MIN, C_MAX = 5.0, 80.0
# Flight-time scale on histNet's c estimate: the pilot key "c_hat_scale" (default 1). histNet underestimates c by
# ~5 % in closed loop (GALLEY_UI.md §6, 16 Dec). 1.06 removes the height offset but costs timing in turns on held-out
# seeds (38/42 vs 41/42), so Maverick_cn keeps 1.0. SVNET_CHAT_SCALE overrides it (diagnostics).


def c_hat_scale(pilot_name: str) -> float:
    env = os.environ.get("SVNET_CHAT_SCALE")
    if env:
        return float(env)
    try:
        return float(json.loads(_pilot_cfg(pilot_name).read_text()).get("c_hat_scale", 1.0))
    except Exception:
        return 1.0

_installed = False


def _pilot_cfg(pilot_name: str) -> Path:
    import sousvide.control.pilot as sp           # SousVide/src/sousvide/control/pilot.py, as upstream
    return Path(sp.__file__).resolve().parents[3] / "configs" / "pilots" / f"{pilot_name}.json"


@lru_cache(maxsize=None)
def thrust_label(pilot_name: str) -> str | None:
    cfg = _pilot_cfg(pilot_name)
    try:
        return json.loads(cfg.read_text()).get("thrust_label")
    except Exception:
        return None


def _c_index(policy) -> int:
    """Index of 'c' in histNet's prediction output (raises if histNet doesn't predict c)."""
    names = json.loads(_pilot_cfg(policy.network_type).read_text())["networks"]["histNet"]["outputs"]["prediction"]["parameters"][0]
    return names.index("c")


def install() -> None:
    global _installed
    if _installed:
        return
    import torch
    import sousvide.synthesize.observation_generator as og
    import sousvide.control.network_helper as nh
    from sousvide.control.policy import Policy

    orig_obs = og.generate_observations

    def generate_observations(pilot, traj_set, imgs_set, subsample=1, progress_bar=None):
        observations, nobs = orig_obs(pilot, traj_set, imgs_set, subsample, progress_bar)
        if thrust_label(pilot.name) == "nf_c":
            for traj, obs in zip(traj_set, observations):
                scale = float(traj["params"][2]) / G
                for y in obs["Ynn"]:
                    if "commNet" in y:
                        y["commNet"]["command"][..., 0] *= scale
        return observations, nobs

    og.generate_observations = generate_observations

    orig_fwd = Policy.forward

    def forward(self, Xnn):
        ynn, pch, cls, Xpd = orig_fwd(self, Xnn)
        if ynn is not None and thrust_label(self.network_type) == "nf_c":
            hist = self.networks["histNet"]
            if not hasattr(self, "_c_idx"):
                self._c_idx = _c_index(self)
                self._c_scale = c_hat_scale(self.network_type)
            c_hat = hist(nh.extract_io(Xnn, hist.io_idxs["xdp"]))["parameters"][..., self._c_idx]
            ynn = ynn.clone()
            ynn[..., 0] = ynn[..., 0] * G / (c_hat * self._c_scale).clamp(C_MIN, C_MAX)
        return ynn, pch, cls, Xpd

    Policy.forward = forward

    import sousvide.synthesize.rollout_generator as rg
    import sousvide.synthesize.synthesize_helper as sh
    orig_gen, orig_tsp = rg.generate_rollout_data, sh.compute_Tsp_batches

    def generate_rollout_data(cohort_name, course_names, gsplat_name, method_name, *args, **kw):
        global _density
        _density = start_density(method_name)
        try:
            return orig_gen(cohort_name, course_names, gsplat_name, method_name, *args, **kw)
        finally:
            _density = None

    def compute_Tsp_batches(t0, tf, dt_ro, rate, reps, Nro_ds=None, shuffle=True):
        if not _density:
            return orig_tsp(t0, tf, dt_ro, rate, reps, Nro_ds, shuffle)
        import numpy as np
        Tsp = np.concatenate(orig_tsp(t0, tf, dt_ro, rate, reps, None, False))
        Tsp = np.concatenate([Tsp, extra_starts(t0, tf, rate, reps, _density)])
        if shuffle:
            np.random.shuffle(Tsp)
        if Nro_ds is None:
            return [Tsp]
        return np.split(Tsp, np.arange(Nro_ds, len(Tsp), Nro_ds))

    orig_save = rg.save_rollouts

    def save_rollouts(cohort_name, course_name, Trajectories, Images, *args, **kw):
        # nothing downstream reads the depth renders (observations use rgb only): drop them (-25 % of rollout data)
        for im in Images:
            im.pop("depth", None)
        return orig_save(cohort_name, course_name, Trajectories, Images, *args, **kw)

    rg.generate_rollout_data = generate_rollout_data
    rg.save_rollouts = save_rollouts
    sh.compute_Tsp_batches = compute_Tsp_batches
    _installed = True


_density = None


def start_density(method_name: str) -> list | None:
    """The method config's "start_density" ([[t_from, t_to, factor], ...]), or None."""
    import sousvide.control.pilot as sp
    cfg = Path(sp.__file__).resolve().parents[3] / "configs" / "methods" / f"{method_name}.json"
    try:
        d = json.loads(cfg.read_text()).get("start_density")
    except Exception:
        return None
    return [list(map(float, w)) for w in d] if d else None


def extra_starts(t0: float, tf: float, rate: float, reps: int, density: list):
    """Extra start times: (factor - 1) x reps x rate per second in each window, on upstream's jittered grid."""
    import numpy as np
    out = []
    for a, b, f in density:
        lo, hi = t0 + a, min(t0 + b, tf)
        n_tp = int(round(rate * (hi - lo)))
        n_rep = int(round((f - 1) * reps))
        if hi <= lo or n_tp < 1 or n_rep < 1:
            continue
        T = np.tile(np.linspace(lo, hi, n_tp + 1)[:-1], n_rep)
        T = T + np.random.uniform(-1 / rate, 1 / rate, T.size)
        out.append(np.clip(T, lo, hi))
    return np.concatenate(out) if out else np.zeros(0)
