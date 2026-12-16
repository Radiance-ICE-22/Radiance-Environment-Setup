"""Runtime patches to upstream SousVide for our SV-Net experiments (no upstream file is edited).

thrust_label = "nf_c" (pilot config key, e.g. Maverick_cn.json)
    The expert's normalised thrust is nf ~ -g / c, where c = n_rotors * kt / m is the frame's thrust
    gain. commNet sees no c directly (only histNet's feature vector), and a student trained on nf has
    to learn the division, which it doesn't for high-c (overpowered) frames (GALLEY_UI.md §6,
    Maverick_c). With this label commNet predicts a = nf * c / g (the commanded specific thrust in g,
    ~ -1 at hover for every frame), and at flight time the command is nf = a * g / c_hat, with c_hat
    histNet's own estimate of c (histNet must predict ["c"]).

    - observe: the commNet "command" label's first column is multiplied by c / g, with c the
      rollout's true frame parameter (params[2] from compute_prms).
    - Policy.forward: the commNet output's first column is multiplied by g / c_hat (c_hat clamped to
      [C_MIN, C_MAX]), so everything downstream of the policy (the pilot's state, the simulator, the
      in-loop evaluation during training) sees a physical nf.

Call install() once, before any SousVide pilot is built. Pilots without the key are untouched.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

G = 9.81
C_MIN, C_MAX = 5.0, 80.0
# Diagnostic only: SVNET_CHAT_SCALE multiplies histNet's c estimate at flight time (default 1 = unchanged).
C_HAT_SCALE = float(os.environ.get("SVNET_CHAT_SCALE", "1"))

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
            c_hat = hist(nh.extract_io(Xnn, hist.io_idxs["xdp"]))["parameters"][..., self._c_idx]
            ynn = ynn.clone()
            ynn[..., 0] = ynn[..., 0] * G / (c_hat * C_HAT_SCALE).clamp(C_MIN, C_MAX)
        return ynn, pch, cls, Xpd

    Policy.forward = forward
    _installed = True
