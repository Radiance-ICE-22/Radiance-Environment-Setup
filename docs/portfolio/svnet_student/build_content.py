#!/usr/bin/env python3
"""Writes data/content.json and data/papers.json: the text of the SV-Net student page.
Numbers come from data/metrics.json (written by build_bundle.py) or from docs/GALLEY_UI.md §6 (diagnosis of p4_smoke,
11 Dec 2026), quoted where used.
  python3 docs/portfolio/svnet_student/build_content.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def f(x, n=2):
    return f"{x:.{n}f}"


def main():
    M = json.load(open(HERE / "data" / "metrics.json"))
    S, W, B = (M["cohorts"][c] for c in ("p4_smoke", "p4_wide", "p4_beta_wide"))
    sf, wf, bf = S["flight"], W["flight"], B["flight"]

    intro = {
        "title": "Teaching a drone to fly from pixels",
        "subtitle": "A small network watches an expert fly through a photoreal 3D Gaussian splat of a real room, then flies "
                    "the course itself from its camera. The first student got lost. Two changes to its training data made it fly.",
        "headline_numbers": [
            {"k": "mean distance from the path", "v": f"{bf['per_point_mean_m']:.2f} m", "was": f"{sf['per_point_mean_m']:.2f} m"},
            {"k": "of the flight within 0.3 m of the path", "v": f"{bf['per_point_within_0.3m'] * 100:.0f} %", "was": f"{sf['per_point_within_0.3m'] * 100:.0f} %"},
            {"k": "from the goal when it stops", "v": f"{bf['end_distance_to_goal_m']:.2f} m", "was": f"{sf['end_distance_to_goal_m']:.0f} m"},
            {"k": "expert demonstrations", "v": f"{B['rollouts']:,}", "was": f"{S['rollouts']}"}],
        "honesty": "One flight on the course it was trained on, in simulation. It shows the student can fly; it does not yet "
                   "show that it generalises to new courses, new rooms or a real drone."}

    chapters = [
     {"id": "setup", "title": "Expert and student",
      "kicker": "The expert knows everything; the student only sees",
      "summary": "The simulator (FiGS, from Stanford MSL's SOUS-VIDE) flies a quadrotor through a 3D Gaussian splat of a real "
                 "room and renders what its camera would see. The expert is a model-predictive controller: it knows the exact "
                 "state and the whole course and plans ahead with an optimiser. The student, SV-Net, gets what a small drone could "
                 "measure on board: one camera image, its height, attitude and velocity, and a short memory of what it did.",
      "detail": [
       "Course: 'circuit' in the backroom scene, a 12.35 s loop at 0.7 m height through the cluttered lab, top speed 2.4 m/s, ending in a stop.",
       "Commands are what a flight controller takes: normalised collective thrust and three body rates (roll, pitch, yaw rate), at 20 Hz.",
       "FiGS has no collisions: a drone that leaves the course flies through objects and the floor and keeps falling. That is why a lost student's error grows to tens of metres."],
      "numbers": [{"k": "course length", "v": "12.35 s"}, {"k": "top speed", "v": "2.4 m/s"}, {"k": "control rate", "v": "20 Hz"},
                  {"k": "expert's own tracking", "v": f"{M['expert']['time_aligned_max_m'] * 100:.1f} cm max"}],
      "videos": ["expert_rgb", "expert_depth"],
      "papers": ["sousvide", "3dgs", "acados"]},

     {"id": "network", "title": "SV-Net",
      "kicker": "Two networks: one remembers, one steers",
      "summary": "commNet turns the camera image into a command. histNet reads the last five control steps and squeezes them into "
                 "an 8-number summary of how the drone is responding (it is trained to predict the drone's mass and thrust "
                 "coefficient, so the summary carries what the image cannot).",
      "diagram": {
       "blocks": [
        {"id": "img", "label": "Camera image", "sub": "224 × 224 RGB"},
        {"id": "sq", "label": "SqueezeNet 1.1", "sub": "trained from scratch → 1,000 features"},
        {"id": "c1", "label": "Height + attitude", "sub": "pz, quaternion (5)"},
        {"id": "mlp0", "label": "Image MLP", "sub": "512 → 256"},
        {"id": "c2", "label": "Height + velocity + attitude", "sub": "pz, v, quaternion (8)"},
        {"id": "hist", "label": "histNet", "sub": "last 5 steps of (dt, pz, v, q, command) → MLP 64 → 32 → 8"},
        {"id": "mlp1", "label": "Command MLP", "sub": "128 → 100 → 100"},
        {"id": "cmd", "label": "Command", "sub": "thrust, roll / pitch / yaw rate"}],
       "edges": [["img", "sq"], ["sq", "mlp0"], ["c1", "mlp0"], ["mlp0", "mlp1"], ["c2", "mlp1"], ["hist", "mlp1"], ["mlp1", "cmd"]]},
      "detail": ["Dropout 0.1 after every hidden layer.", "No position in x and y is given: the student must work out where it is on the course from the image."],
      "papers": ["sousvide", "squeezenet"]},

     {"id": "training", "title": "How the student learns",
      "kicker": "Behaviour cloning in five steps",
      "steps": [
       {"k": "Rollouts", "v": "At points along the course, start the expert from a random state near the path (position, velocity and attitude drawn uniformly within ± bounds) and let it fly 2 s back onto the path. Keep a rollout only if it ends within 5 cm of the path."},
       {"k": "Observe", "v": "Render the camera image at every step of every rollout through the splat."},
       {"k": "histNet", "v": "Train the memory network (200 epochs)."},
       {"k": "commNet", "v": "Train the steering network to output the expert's command for each image and state (300 epochs)."},
       {"k": "Deploy", "v": "Fly the student alone on the course, from the course's start, and compare with the expert."}],
      "equations": [{"tex": "\\mathcal{L} = \\frac{1}{N}\\sum_{i=1}^{N} \\bigl\\lVert \\pi_\\theta(I_i, s_i, h_i) - u^{\\star}_i \\bigr\\rVert^2",
                     "explain": "π_θ: the student. I_i: camera image, s_i: on-board state, h_i: histNet's summary, u*_i: the expert's command in that state. Plain regression on the expert's actions."}],
      "papers": ["sousvide", "dagger"]},

     {"id": "fail", "title": "First student: it doesn't fly",
      "kicker": f"{S['rollouts']} demonstrations, starts within ±{S['start_bounds']['pos_xy_m']} m",
      "summary": f"Trained on {S['rollouts']} rollouts ({S['samples']:,} samples), the student follows the first metres, drifts "
                 f"0.5 m off by {sf['first_time_off_by_s']['0.5']:.2f} s and 1 m by {sf['first_time_off_by_s']['1.0']:.2f} s, then dives "
                 f"through the floor and keeps falling. Mean distance from the path {sf['per_point_mean_m']:.2f} m.",
      "detail": [
       "The first suspicion was a bug: maybe the student sees different inputs in flight than in training. It doesn't. Replaying its test set offline reproduces the logged test loss (0.0175 vs 0.0185), and while it is still within 0.5 m of the path its commands are as accurate as on the test set (GALLEY_UI.md §6, 11 Dec 2026).",
       "Its training data explains it: 99 % of the training states are within 0.39 m of the path (p50 0.12 m). The student has never seen the drone 0.5 m off, so it never learned how to come back, and once off, every step takes it further off (compounding error, the classic failure of behaviour cloning).",
       f"It also overfits: test loss {S['commNet_final_loss']['test'] / S['commNet_final_loss']['train']:.0f}× the training loss."],
      "videos": ["p4_smoke_rgb"], "chart": "flights.json#err (p4_smoke)",
      "papers": ["dagger"]},

     {"id": "coverage", "title": "What the student saw in training",
      "kicker": "The diagnosis, in one chart",
      "summary": "Distance of every training state from the path. The first cohort's data sits in a thin band around the path; "
                 "the student is lost as soon as it leaves the band.",
      "chart": "training.json#coverage", "chart3d": "training.json#sample_rollouts"},

     {"id": "wide", "title": "Fix 1: start the demonstrations further off",
      "kicker": f"Same {W['rollouts']} rollouts, starts within ±{W['start_bounds']['pos_xy_m']} m",
      "summary": f"Only the start bounds change: ±{W['start_bounds']['pos_xy_m']} m and m/s sideways, ±{W['start_bounds']['pos_z_m']} in "
                 f"height, ±{W['start_bounds']['quat']} in attitude (was ±{S['start_bounds']['pos_xy_m']}, ±{S['start_bounds']['pos_z_m']}, "
                 f"±{S['start_bounds']['quat']}). The expert recovers from every one of them. Now the student flies the circuit: mean "
                 f"{wf['per_point_mean_m']:.2f} m from the path, its error swings and comes back instead of compounding.",
      "detail": [
       f"It is not precise: it flies higher than the expert (mean height {wf['mean_height_m']:.2f} m vs 0.70 m), and at the end, where the course slows to a stop, it keeps going and ends {wf['end_distance_to_goal_m']:.1f} m past the goal.",
       "The pilot cohort cost 49 min on an 8 GB RTX 2080, the same as the failed one."],
      "videos": ["p4_wide_rgb"]},

     {"id": "beta", "title": "Fix 2: eleven times the data",
      "kicker": f"{B['rollouts']:,} rollouts, the wide starts",
      "summary": f"Upstream's denser recipe (reps {B['reps']} × rate {B['rate']} instead of {S['reps']} × {S['rate']}: {B['samples']:,} samples instead of {S['samples']:,}) with the wide starts. Wide starts gave the "
                 f"student recovery; density gives it precision. It stays within {bf['time_aligned_max_m']:.2f} m of where the "
                 f"expert is at the same moment for the whole flight, flies at the right height ({bf['mean_height_m']:.2f} m vs 0.70) "
                 f"and stops {bf['end_distance_to_goal_m']:.2f} m from the goal.",
      "detail": [
       f"Overfitting shrinks: test loss {B['commNet_final_loss']['test'] / B['commNet_final_loss']['train']:.1f}× the training loss (was {S['commNet_final_loss']['test'] / S['commNet_final_loss']['train']:.0f}×).",
       "The training process kept the checkpoint of epoch 50 (lowest error in the in-training test flights); the remaining 250 epochs (5 h) did not improve the flight."],
      "videos": ["p4_beta_wide_rgb", "p4_beta_wide_depth"]},

     {"id": "compare", "title": "Three students, one course",
      "kicker": "Replay all three over the room",
      "summary": "The expert's path and the three students' flights over the point cloud of the room, on one shared clock with "
                 "their onboard videos.",
      "chart3d": "flights.json", "table": "metrics.json#cohorts"},

     {"id": "cost", "title": "What it cost",
      "summary": f"All on one 8 GB RTX 2080. The flying student took {B['wallclock']['rollout']} of expert rollouts, "
                 f"{B['wallclock']['observe']} of rendering, {B['wallclock']['histNet']} + {B['wallclock']['commNet']} of training "
                 f"(commNet peaked at {B['commNet_peak_vram_mib']:,} MiB of the card's 8,192) and {B['rollout_gb']:.0f} GB of rollouts.",
      "table": "metrics.json#cohorts.wallclock"},

     {"id": "limits", "title": "What this does not show yet",
      "detail": [
       "One flight per student, on the course it was trained on. Upstream's harder evaluations (10 flights, disturbed and extreme starts) and other courses are the next test.",
       "Simulation only: the images come from the splat, the dynamics from the simulator's model. No real drone has flown this student.",
       "histNet's mass and thrust predictions were no better than the average where they were measured (R² ≈ 0 in the first two cohorts), so the student is not yet ready for drones of a different mass.",
       "Next in the project: give it courses whose goal is an object named in words (the open-vocabulary page) and check that it flies to them."]},
    ]

    papers = [
     {"id": "sousvide", "title": "SOUS VIDE: Cooking Visual Drone Navigation Policies in a Gaussian Splatting Vacuum",
      "authors": "J. Low, M. Adang, J. Yu, K. Nagami, M. Schwager", "venue": "IEEE RA-L 2025", "url": "https://arxiv.org/abs/2412.16346",
      "role": "The simulator (FiGS), the expert and the SV-Net student used here, run unchanged."},
     {"id": "3dgs", "title": "3D Gaussian Splatting for Real-Time Radiance Field Rendering",
      "authors": "B. Kerbl, G. Kopanas, T. Leimkühler, G. Drettakis", "venue": "SIGGRAPH 2023", "url": "https://arxiv.org/abs/2308.04079",
      "role": "The room the drone flies through and the images it sees."},
     {"id": "squeezenet", "title": "SqueezeNet: AlexNet-level accuracy with 50x fewer parameters and <0.5MB model size",
      "authors": "F. N. Iandola, S. Han, M. W. Moskewicz, K. Ashraf, W. J. Dally, K. Keutzer", "venue": "arXiv 2016", "url": "https://arxiv.org/abs/1602.07360",
      "role": "The student's image encoder."},
     {"id": "dagger", "title": "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning",
      "authors": "S. Ross, G. J. Gordon, J. A. Bagnell", "venue": "AISTATS 2011", "url": "https://arxiv.org/abs/1011.0686",
      "role": "Why behaviour cloning compounds errors off the expert's states, and DAgger, the standard fix (a later option here)."},
     {"id": "acados", "title": "acados: a modular open-source framework for fast embedded optimal control",
      "authors": "R. Verschueren, G. Frison, D. Kouzoupis, J. Frey, N. van Duijkeren, A. Zanelli, B. Novoselnik, T. Albin, R. Quirynen, M. Diehl",
      "venue": "Mathematical Programming Computation 2022", "url": "https://arxiv.org/abs/1910.13753",
      "role": "The solver behind the expert's model-predictive controller."}]

    content = {"intro": intro, "chapters": chapters,
               "provenance": "Measured on intellisense08 (RTX 2080 8 GB), 1 Oct – 12 Dec 2026; cohorts p4_smoke, p4_wide, p4_beta_wide; "
                             "repo docs/GALLEY_UI.md §6. Built by docs/portfolio/svnet_student/build_bundle.py.",
               "links": {"previous_page": {"title": "Finding things for a drone, by name", "path": "/open-vocabulary-detection"}}}
    json.dump(content, open(HERE / "data" / "content.json", "w"), indent=1, ensure_ascii=False)
    json.dump({"papers": papers}, open(HERE / "data" / "papers.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
