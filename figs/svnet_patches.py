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

c estimate from velocity (the default, C_EST; SVNET_C_EST=histnet turns it off; flight time only, 24 Dec)
    histNet's c_hat reads ~9 % low on overpowered frames in a hover, so the drone climbs and sinks at a stop. c can be
    measured instead: d(vz)/dt = g + c nf R33 (z down), so over a window c = (dvz - g dt) / sum(nf R33 dt), from the
    velocity, attitude and command the pilot already gets. With 0.03 m/s velocity noise that is within ~1 % after
    0.5 s. VelocityC does this over the last 2 s and is averaged with c_hat by inverse variance, so histNet decides
    only at the start. Assumes vertical forces other than thrust and gravity are small (true in these sims; on a real
    drone drag and battery sag are absorbed into c). commNet still gets histNet's feature vector.

start_density = [[t_from, t_to, factor], ...] (method config key, e.g. data_beta_wide_early.json)
    Upstream spreads rollout start times evenly over the course (rate x reps per second, jittered by
    +-1/rate). With this key the start density in [t0 + t_from, t0 + t_to) is multiplied by factor:
    (factor - 1) x reps x rate extra starts per second there, on the same jittered grid. Added for the
    8 m hop, whose students lag in the acceleration phase (GALLEY_UI.md §6, 18 Dec).

Depth renders (always, 21 Dec): save_rollouts drops the rollout images' "depth" array before saving. Only
    rgb is read downstream (observation_generator), so this only saves disk (a quarter of rollout data).

8-bit observation images (always, 31 Dec): upstream saves every commNet image as normalised float32, 4 bytes for each
    8-bit value. A long course gives 28 GB, which training re-reads each epoch; when other hot files filled the page cache
    it came from the hard disk for 4 h (GALLEY_UI.md §6). save_observations now stores the 8-bit values (pack_images) and
    generate_dataset looks the floats up again (unpack_images). Lossless: an image that does not come back bit for bit is
    left as float32. Files written before this load as they did.

observe_dropout = false (pilot config key, e.g. Maverick_cnq.json; tested 31 Dec: no gain, docs/SVNET_TRAINING_DATA.md §10)
    Upstream makes the observations with the pilot in training mode, so histNet's dropout is on and commNet's
    "feature_vector" input carries random noise; in flight dropout is off. With this key the observations are made
    with dropout off, as in flight. Images, states and labels are the same either way.

Call install() once, before any SousVide pilot is built. Pilots and methods without the keys are untouched.
"""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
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

C_EST = "velocity"         # default since 24 Dec (Suhan); or "histnet"; SVNET_C_EST overrides
SIGMA_HIST = 0.05          # relative error of histNet's c_hat
SIGMA_VZ = 0.03            # m/s, velocity noise (eval_challenged)
SIGMA_FLOOR = 0.005        # relative error the velocity estimate never goes below


def c_est() -> str:
    return os.environ.get("SVNET_C_EST") or C_EST


class VelocityC:
    """Thrust gain c from the vertical speed's response to the commanded thrust, over the last window_s."""

    def __init__(self, window_s=2.0):
        self.window_s = window_s
        self.reset()

    def reset(self):
        self.h = []                                    # (t, vz, running sum of nf R33 dt)
        self.r33 = None

    def update(self, t, x, u):
        """t, state x (p, v, q xyzw) now and the command u flown since the last call."""
        q = [float(v) for v in x[6:10]]
        n2 = sum(v * v for v in q) or 1.0
        r33 = 1 - 2 * (q[0] ** 2 + q[1] ** 2) / n2
        t, s = float(t), 0.0
        if self.h and t <= self.h[-1][0]:              # the clock went back: a new flight
            self.reset()
        if self.h:
            t0, _, s = self.h[-1]
            s += float(u[0]) * 0.5 * (r33 + self.r33) * (t - t0)
        self.h.append((t, float(x[5]), s))
        self.r33 = r33
        while len(self.h) > 2 and t - self.h[1][0] >= self.window_s - 1e-6:
            self.h.pop(0)

    def estimate(self):
        """(c, relative sigma), or None before there is anything to measure."""
        if len(self.h) < 2:
            return None
        (t0, v0, s0), (t1, v1, s1) = self.h[0], self.h[-1]
        a, y = s1 - s0, v1 - v0 - G * (t1 - t0)
        if a > -1e-3 or y > -0.1:                      # (almost) no thrust in the window
            return None
        return y / a, SIGMA_FLOOR + SIGMA_VZ * 2 ** 0.5 / -y


def fuse(c_hat, meas):
    """histNet's c_hat (tensor or float) and VelocityC.estimate(), averaged by inverse variance."""
    if meas is None:
        return c_hat
    c, sig = meas
    w = SIGMA_HIST ** 2 / (SIGMA_HIST ** 2 + sig ** 2)
    return c_hat + w * (c - c_hat)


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


@lru_cache(maxsize=None)
def observe_dropout(pilot_name: str) -> bool:
    """False if the pilot's config asks for observations made with dropout off (upstream: on)."""
    try:
        return bool(json.loads(_pilot_cfg(pilot_name).read_text()).get("observe_dropout", True))
    except Exception:
        return True


@contextmanager
def observing(pilot):
    """Dropout off while this pilot's observations are made, if its config says so; its mode is restored afterwards."""
    if observe_dropout(pilot.name):
        yield
        return
    modes = [(m, m.training) for m in pilot.policy.modules()]
    pilot.policy.eval()
    try:
        yield
    finally:
        for m, was in modes:
            m.training = was


def _c_index(policy) -> int:
    """Index of 'c' in histNet's prediction output (raises if histNet doesn't predict c)."""
    names = json.loads(_pilot_cfg(policy.network_type).read_text())["networks"]["histNet"]["outputs"]["prediction"]["parameters"][0]
    return names.index("c")


# Pilot.process_image ends with this normalisation of an 8-bit image (sousvide/control/pilot.py)
IMG_MEAN, IMG_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


@lru_cache(maxsize=1)
def image_lut():
    """(3, 256) float32: what the pilot's own normalisation makes of each 8-bit value, per channel."""
    import albumentations as A
    import numpy as np
    import torch
    ramp = np.repeat(np.arange(256, dtype=np.uint8)[:, None, None], 3, axis=2)      # a 256 x 1 image
    return torch.from_numpy(A.Normalize(mean=IMG_MEAN, std=IMG_STD)(image=ramp)["image"][:, 0].T.copy())


def _decode(u8, lut):
    import torch
    return torch.stack([lut[c][u8[:, c].long()] for c in range(3)], 1)


def pack_images(samples: list, batch: int = 128) -> int:
    """Replace each sample's float32 "rgb_image" (1, 3, H, W) by its 8-bit values, in place. Images that would not
    decode to the same bits are left alone. Returns the number packed."""
    import torch
    todo = [x for x in samples if torch.is_tensor(x.get("rgb_image")) and x["rgb_image"].dtype == torch.float32
            and x["rgb_image"].dim() == 4 and x["rgb_image"].shape[:2] == (1, 3)]
    n = 0
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        if len({x["rgb_image"].shape for x in part}) > 1:
            continue
        img = torch.cat([x["rgb_image"] for x in part])
        lut = image_lut().to(img.device)
        mean, std = (torch.tensor(v, device=img.device).view(1, 3, 1, 1) for v in (IMG_MEAN, IMG_STD))
        u8 = ((img * std + mean) * 255).round().clamp(0, 255).to(torch.uint8)
        same = (_decode(u8, lut) == img).flatten(1).all(1).tolist()
        for x, u, ok in zip(part, u8.cpu(), same):
            if ok:
                x["rgb_image"] = u[None].clone()       # its own storage: torch.save writes a view's whole batch
                n += 1
    return n


def unpack_images(samples: list, batch: int = 128) -> int:
    """Undo pack_images, in place, on the device the 8-bit images are on. Returns the number unpacked."""
    import torch
    todo = [x for x in samples if torch.is_tensor(x.get("rgb_image")) and x["rgb_image"].dtype == torch.uint8]
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        img = _decode(torch.cat([x["rgb_image"] for x in part]), image_lut().to(part[0]["rgb_image"].device))
        for x, im in zip(part, img):
            x["rgb_image"] = im[None]
    return len(todo)


def generate_dataset(data_path, device):
    """Upstream's sousvide.instruct.synthesized_data.generate_dataset, for files with float or 8-bit images."""
    import torch
    from sousvide.instruct.synthesized_data import ObservationData
    data = torch.load(data_path, map_location=device)
    unpack_images(data["Xnn"])
    return ObservationData(data["Xnn"], data["Ynn"])


def _install_u8_observations() -> None:
    import sys
    import sousvide.instruct.synthesized_data as sd
    import sousvide.synthesize.observation_generator as og
    orig_save = og.save_observations

    def save_observations(cohort_path, course_name, pilot_name, Observations, *args, **kw):
        pack_images([net for obs in Observations for x in obs["Xnn"] for net in x.values() if isinstance(net, dict)])
        return orig_save(cohort_path, course_name, pilot_name, Observations, *args, **kw)

    og.save_observations = save_observations
    sd.generate_dataset = generate_dataset
    if "sousvide.instruct.train_policy" in sys.modules:         # it imports the name
        sys.modules["sousvide.instruct.train_policy"].generate_dataset = generate_dataset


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
        with observing(pilot):
            observations, nobs = orig_obs(pilot, traj_set, imgs_set, subsample, progress_bar)
        if thrust_label(pilot.name) == "nf_c":
            for traj, obs in zip(traj_set, observations):
                scale = float(traj["params"][2]) / G
                for y in obs["Ynn"]:
                    if "commNet" in y:
                        y["commNet"]["command"][..., 0] *= scale
        return observations, nobs

    og.generate_observations = generate_observations
    _install_u8_observations()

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
            c_hat = fuse(c_hat * self._c_scale, getattr(self, "_c_meas", None))
            ynn[..., 0] = ynn[..., 0] * G / c_hat.clamp(C_MIN, C_MAX)
        return ynn, pch, cls, Xpd

    Policy.forward = forward

    from sousvide.control.pilot import Pilot
    orig_control, orig_reset = Pilot.control, Pilot.reset_memory

    def control(self, t_cr, x_cr, u_pr, *args, **kw):
        if c_est() != "velocity" or thrust_label(self.name) != "nf_c":
            return orig_control(self, t_cr, x_cr, u_pr, *args, **kw)
        if not hasattr(self, "_vel_c"):
            self._vel_c = VelocityC()
        self._vel_c.update(t_cr, x_cr, u_pr)
        self.policy._c_meas = self._vel_c.estimate()
        try:
            return orig_control(self, t_cr, x_cr, u_pr, *args, **kw)
        finally:
            self.policy._c_meas = None

    def reset_memory(self, *args, **kw):
        if hasattr(self, "_vel_c"):
            self._vel_c.reset()
        return orig_reset(self, *args, **kw)

    Pilot.control, Pilot.reset_memory = control, reset_memory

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
