# Galley — web console for the pipeline: status and handoff

*Last updated 2026-12-23: **one student per leg** for courses with a stop, flown by a sequencer (`figs/svnet_sequence.py`, §6); `fly_loop3_legs` (24 Dec) reaches every goal and ends within 0.35 m on 43/43 flights, and with the thrust gain measured in flight passes 35/43 (settles at the stop on 41). 2026-12-21 (night): **several goals in one loop** (§6, `fly_loop3`): `Maverick_cn` flies past all three goals on 43/43 flights and ends within 0.5 m of the last on 41/43, but 0/43 by the usual pass mark: it cuts the stop at the cart short and flies the rest ~1.75 s early (corrected 23 Dec; first reported as lag). 2026-12-21: **start offsets** (§6): `Maverick_cn` reaches the goal from 1 m off the training start (48/50) but not reliably from 1.5–2 m (32/50, 27/50). 2026-12-18: **`Maverick_cn` is the default student and Fly to runs Phase 6 end to end** (§6): `figs/fly_to.py` / Galley ▸ SV-Net ▸ Fly to: instruction → object phrase (rule-based) → semantic goal → course (via point searched for clearance) → `Maverick_cn` with `Viper_fixed` → 43 flights; checked up to the course stage; the 8 m hop retrained with denser early starts (`p6_gate_early`) flies 33/43 vs 28/43 (failures are timing, 8 early and 2 late). 2026-12-17 (morning): **Phase 6, a student per semantic course** (§6): `Maverick_cn` and `Maverick_cnd` fly `sem_whiteboard` (33/43, 36/43), `sem_tool_box` (40/43, 39/43) and `sem_gate_red_tool_chest_6s` (28/43, 21/43; failures are timing in the 8 m dash, early and late, ends within 0.35 m); the two short courses use `Viper_fixed` (expert keeps course times). 2026-12-17: **`student_hist` pipeline step** (§6): the `Maverick_cnd` recipe runs from `svnet_pipeline.py` for pilots with a `student_hist` key. 2026-12-16 (late night): **`Maverick_cnd` on circuit** (§6): the 0.4 m stop offset is gone (median end 0.10–0.18 m vs 0.39–0.47 m), 42/43 vs 43/43 over seeds 0 and 1; the one failure is timing lag under 3 m position noise, recovered by the goal. 2026-12-16 (night): **histNet on student-flown histories, pilot `Maverick_cnd`** (§6): the in-flight ĉ underestimate is mostly gone (ĉ/c 1.00 vs 0.98 on held-out student histories); on `sem_cart` more accurate everywhere (end 0.14–0.19 m vs 0.23–0.26 m, height offset halved) and level on success (38/41 vs 37/41); its failures are timing lag under 3 m position noise. `figs/svnet_dagger.py`. 2026-12-16 (evening): **calibrated ĉ scale not adopted** (§6): on held-out seeds ĉ × 1.06 removes the height offset but the drone lags in turns (38/42 vs 41/42 at ×1); `Maverick_cn` stays at 1.0; next is histNet on student-flown histories. 2026-12-16 (later): **stop offset diagnosed** (§6): histNet underestimates `c` by ~5 % in closed loop (unbiased offline), so `Maverick_cn` holds 0.2–0.4 m high; flying with ĉ × 1.06 removes it (circuit end 0.27 m, sem_cart 0.13 m, 10/10 both). 2026-12-16: **`Maverick_cn` on circuit** (§6, relabelled `p4_beta_wide` observations, `figs/svnet_relabel.py`): 10/10 `eval_nominal`, 10/10 `eval_challenged`, 1/1 `eval_extreme` (Maverick 9/10, 8/10, 1/1); worst 0.53 m, but it ends ~0.4 m from the goal on every frame (Maverick 0.1 m). 2026-12-15 (night): **thrust × c, pilot `Maverick_cn`** (§6): commNet predicts nf·c/g and the deploy divides by histNet's ĉ (`figs/svnet_patches.py`); on `sem_cart` 9/10 `eval_nominal` and 8/10 `eval_challenged` (vs 2/10 and 2/10), 0.155 m on a clean flight, no frame climbs away. 2026-12-15 (later): **histNet fix `Maverick_c`** (§6): histNet predicting `c = 4kt/m` learns it (R² 0.91 vs ≈ 0 for m/kt), clean flight 0.27 m vs 0.39 m, but still 2/10 nominal: high-`c` frames need nf ≈ −g/c, which commNet doesn't learn. 2026-12-15: **Phase 6 first student `p6_sem_cart`** (§6): on the semantic course `sem_cart` 0.39 m per-point on a clean flight, 2/10 under `eval_nominal` (overpowered frames climb away; the rest end 0.2–0.8 m off); the host rebooted mid-commNet, epoch 50 flown. 2026-12-14: **robustness of `p4_beta_wide`** (§6, `figs/svnet_eval.py`): on circuit 9/10 flights under `eval_nominal`, 8/10 under `eval_challenged` (the expert 0/10), 1/1 `eval_extreme`; failures are overpowered frames (histNet learns no m/kt); no other course works (no goal input). 2026-12-12: **cohort `p4_beta_wide` (data_beta density + wide starts) tracks the whole circuit: mean 0.09 m, max 0.19 m, stops 0.13 m from the goal** (§6, Phase 4). 2026-12-11: p4_smoke diagnosed (§6, Phase 4): no observation mismatch; the student drifts out of the narrow band its training data covers (`figs/svnet_diagnose.py`). The coverage pilot `p4_wide` (wider start perturbations) flies the circuit: mean 0.89 m vs 9.43 m, lost only at the final stop. 2026-10-04: videos upload from the browser (§6, "Video upload"). 2026-10-01 (night): Phase 4's pipeline gate passed on intellisense08 (the
whole SV-Net chain runs through Galley in 49 min), but the trained student does not fly the
course yet (§6). intellisense08 is brought up and is now the SV-Net host. `./run_ui.sh`
starts Galley on any host (§2). The team's airframe is drawn in the course editor and the
clearance check subtracts its size (§6, "Drone model"). The frontend is rebuilt in the
Figma redesign: a Windows 7-style window with a ribbon, Explorer, tabbed documents,
Properties and a docked Output panel (§6, "UI redesign"); the backend API is unchanged. Written so the next working session (human or
Claude) can pick up without the chat history. The live plan, with diagrams, is the Claude
Doc "SOUS-VIDE Pipeline Console — Implementation Plan":
https://claude.ai/code/artifact/7f7d0bbb-6399-4f1b-bead-21ff96f3f12e*

Galley is a FastAPI + React web UI in `ui/` that drives this repo's pipeline scripts:
`figs/figs_pipeline.py` (capture → splat → course → expert flight) and `figs/svnet_pipeline.py`
(SV-Net rollouts, training, evaluation). It edits the SousVide configs, queues pipeline runs, streams
their logs, and shows results. **The scripts stay the source of truth**: the UI only
chooses flags and step ranges and reads the scripts' state files, so anything started
in the browser can be resumed from the shell and vice versa.

---

## 1. Status

| Phase | Scope | Status | Gate result |
|---|---|---|---|
| 0 | Align dummy with the lab setup | done | `figs_pipeline.py` flew backroom + circuit on dummy: 34 s, tracking error max 0.034 m, 614 MiB |
| 1 | Backend core: job queue, config models, log streaming | done | on dummy: 26 tests, real preflight job via the queue, cancel of a running job, bad requests refused |
| 2 | Splat page: `sfm`/`train` split, frontend, 4 GB training | done | retrain from the UI, curve shown, previous model promoted back, flight re-run |
| 3 | Course editor (3D waypoints) | done | a browser-built course passes the `course` step and flies. Browser: `backroom_loop` (New loop, start and end keyframes dragged) saved and flew, re-timed 12 s → 8.55 s, 171 frames, tracking max 0.069 m, no dark frames. Script: a course sent the way a browser sends JSON saved as floats and flew (backroom, 173 frames, tracking max 0.074 m, 614 MiB, no dark frames); expert preview of circuit 12.344 s vs recorded flight 12.35 s |
| 4 | SV-Net stages (`svnet_pipeline.py`) | **pipeline done; student flies circuit (12 Dec, `p4_beta_wide`)** | intellisense08, 1 Oct, cohort `p4_smoke` (backroom + circuit, `data_alpha`, Maverick, 200/300 epochs, `eval_single`) through Galley's queue: all six steps succeeded in 49 min, commNet peak 6785 MiB. The expert tracks to 1.7 cm; the student Maverick does not fly circuit (per-point tracking mean 9.4 m, 16 % within 0.3 m). Diagnosed 11 Dec (§6): train and deploy see the same inputs; it follows the start, then drifts out of the band its training covers (rollouts stay within 0.39 m of the path, p99) and is lost after ~4.5 s. **Cohort `p4_wide` (11 Dec, wider start perturbations) flies the circuit: mean 0.89 m, max 5.8 m, within 2 m until 10.95 s**; it overshoots the final stop. **Cohort `p4_beta_wide` (12 Dec, data_beta density + wide starts) tracks the whole circuit: per-point mean 0.09 m, max 0.19 m, 100 % within 0.3 m; stops 0.13 m from the goal** (§6) |
| Sem | Semantic query: OWLv2 goal check (7 Dec 2026) | **done; checked in the browser 7 Dec** | The query worker now runs the default verified query (SEMANTICS.md §1 row 5b): floor 0.50, struct+ negatives, OWLv2 re-rank and acceptance. The editor's Candidates tile shows "Goal found / Not found" with the acceptance score and an OWLv2 column; Compare tags accepted or rejected. The OWLv2 text tower loads in the worker on first query (~10 s, kitchen's transformers, offline HF cache `~/Radiance/third_party/hf_cache`). Checked through the worker protocol on mid_gate ("basketball" rejected, "beach ball" accepted). `isHit` still uses the old hit rule. Later on 7 Dec: "Query all" scores with the box hit rule and counts a rejected goal as no goal; the build dialog has the pipeline's new `owl` step (OWLv2 features + depth for a new scene; SEMANTICS.md §20). **Browser check (7 Dec, intellisense08, Chrome on Suhan's laptop through the tunnel):** red tool chest "Goal found · accepted 0.234 vs 0.072"; toaster "Not found: the top candidate failed the OWLv2 check · rejected 0.035"; hose reel "Goal found · accepted 0.149 (re-ranked from relevancy #2)"; OWLv2 column and contrast shown; ~3 s per query. "Query all" on backroom (32 annotations, box rule): phase1_gate 5/5, phase5 12/13 (camera tripod rejected), pool 3/3, 11/11 absents clean, the same as `evaluate --set folded` (15/16 accepted, 0/11 absents). |
| 5 | Hardening: login, systemd, ufw, run diffs, archiving | todo | survives a reboot; reachable on LAN and Tailscale only |
| 6 | Package + installer (cu118 and cu128 profiles) | todo | one command on a fresh clone brings everything up on the RTX 5060 Ti PC |
| UI | Redesign: Windows 7 ribbon window | **done; used on intellisense08 (7 Dec, Chrome via the tunnel)**; light and dark themes | Figma "Galley — Win7 Ribbon UI" reviewed 1 Oct, then built into `ui/frontend` the same day: ribbon with every tab and hover help, Explorer, document tabs, Properties, Output, status bar, shortcuts. Every document rendered and the main flows driven in headless Chromium against the cloud backend (59 backend tests pass). Next: use it on dummy and intellisense08 (§6) **Dark theme (7 Dec 2026):** View ▸ Theme (Light / Dark) or the sun/moon button in the title bar; remembered in the browser's saved layout (`galley.layout.theme`), applied before the first paint, kept by Reset layout. Aero in dark colours, Office 2010 Black style: slate panels, blue chrome gradients, amber hover and press. Every colour in `styles.css` is now a variable (light values unchanged); `:root[data-theme="dark"]` overrides them, and icon outlines are lightened by CSS. Checked in Chrome on the splat editor, Home and the course editor. |

Machines: **dummy** (MSI laptop, RTX 3050 Ti Laptop 4 GB, 15 GiB RAM, Ubuntu 24.04) is the
build-and-test host now. The **new home PC** (RTX 5060 Ti 16 GB, 16 GB RAM) becomes the main
host once Ubuntu is installed, which is why Phase 6 matters. The **lab machine**
(intellisense05, RTX 2080 8 GB) is campus-only: an install target, not a remote worker.
**intellisense08** (lab workstation, RTX 2080 8 GB, 62 GB RAM, Ubuntu 22.04, user `yutharsan`) is
reachable over Tailscale and is now the host for SV-Net work: commNet with in-loop evaluation
peaks at 6.8 GB, which a 4 GB card cannot hold (dummy stays the UI build-and-test host). Its install lives at `~/Radiance/figs` (install_figs.sh, every step
done, `sousvide` importable) and this repo is cloned at `~/Radiance/Radiance-Environment-Setup`.
This repo now lives at github.com/Radiance-ICE-22/Radiance-Environment-Setup (moved from
Platinum-Saber/FYP-Radiance, which redirects). Profile:
`ui/machines/intellisense08.toml` (Galley on loopback; reach it with `ssh -L`). Bring it up
with `ui/deploy/bringup.sh`; the deploy scripts find each machine's paths through
`ui/deploy/host.sh`. Claude's Cowork sandbox has no route to the Tailscale network either.

---

## 2. Running it

On any host, from the repo root (`~/FYP-Radiance` on dummy,
`~/Radiance/Radiance-Environment-Setup` on intellisense08):

```bash
./run_ui.sh --pull     # pull (fast-forward only), install/update the backend venv, (re)start Galley
./run_ui.sh status     # / logs / stop / restart / fg
```

It picks the profile by hostname (`ui/machines/dummy.toml`, `intellisense08.toml`;
`GALLEY_MACHINE` overrides), keeps the backend in its own uv venv (**never** the `kitchen`
env) and reinstalls it only when `pyproject.toml` changes, checks the FiGS install and the
committed `dist/`, warns if another process holds the GPU, starts the server in tmux session
`galley` (log: `~/.local/share/galley/galley.log`) and waits until `/api/health` answers.
`stop`/`restart` refuse while a pipeline job is running, because stopping the server orphans it.

Both profiles bind to loopback (no login before Phase 5). From the laptop:

- VS Code Remote-SSH (how intellisense08 is used): Ports tab → forward 8800, open the address shown.
- Or a tunnel: `ssh -N -L 18800:localhost:8800 hanzo@dummy.stargazer-haddock.ts.net` (or
  `yutharsan@intellisense08-EWISPro9900G`), then http://localhost:18800. Windows often reserves
  8800 itself (`bind … Permission denied`).

Tests against a host's real configs:
`cd ui/backend && GALLEY_TEST_CONFIGS=<project_root>/SousVide/configs .venv/bin/python -m pytest -q`.

To update: edit on the laptop, commit, push; then `./run_ui.sh --pull` on the host. The frontend build (`ui/frontend/dist/`) is committed, so
dummy needs no Node.js. Rebuild it only after changing `ui/frontend/src/`
(`npm ci && npm run build`, then commit `dist/`).

**Do not run GPU work outside the UI while the UI is in use.** The queue runs one job at
a time and assumes it owns the GPU; a shell run of `figs_pipeline.py` or `ns-viewer` next
to a queued training job will likely run a 4 GB card out of memory.

---

## 3. How it is built

```
Browser (React)  ──HTTP + WebSocket :8800──▶  FastAPI (ui/backend/galley)
                                                 │  SQLite: jobs, log lines
                                                 ▼
                                            one worker ──▶ bash -c 'source figs_env.sh && exec figs_pipeline.py …'
                                                                  │ own process group (cancel kills the whole tree)
                                                                  ▼
                                            SousVide/configs, gsplats/, runs/, .figs_pipeline_state/
```

| File | Role |
|---|---|
| `ui/backend/galley/settings.py` | loads `ui/machines/<host>.toml` (paths, GPU, defaults) |
| `ui/backend/galley/jobs.py` | queue of one; `figs_env.sh` wrapper; streams stdout (tqdm `\r` redraws shown live, not stored); cancel = SIGTERM to the process group, SIGKILL after 10 s |
| `ui/backend/galley/configs.py` | Pydantic models for captures, courses, pilots, frames, methods, nnio; refuses writes that would not round-trip; mirrors captures/courses/pilots into `figs/sousvide_overlay/` |
| `ui/backend/galley/pipeline.py` | builds validated `figs_pipeline.py` command lines; reads step markers, `results.json`, `runs/*.json`; model archive/promote; training metrics |
| `ui/backend/galley/tfevents.py` | dependency-free reader for TensorBoard event files (training curves) |
| `ui/backend/galley/course.py` | course editor: runs `figs/course_tools.py` through `figs_env.sh` (CPU only, outside the GPU queue); geometry cache; one preview at a time |
| `figs/course_tools.py` | kitchen-env helper: point cloud, camera path and boxes in the course frame; FiGS `MinTimeSnap` + `TsFO_to_tXU` preview with the expert's input bounds; KD-tree clearance |
| `ui/frontend/src/pages/Course.tsx`, `src/course/` | the editor page (lazy-loaded with three.js / react-three-fiber), the course model and the 3D view |
| `ui/tools/drone_model.py` | CAD OBJ/MTL → `ui/frontend/public/models/drone.glb` (body frame, simplified, meshopt) + `drone.json` (size, radius, rotors) |
| `ui/frontend/src/course/Drone.tsx` | loads the drone model once; places it with FiGS's attitude |
| `figs/svnet_pipeline.py` | SOUS-VIDE's learning half: rollout, observe, train_hist, train_comm, deploy, calling upstream `sousvide` unchanged; resumable per cohort |
| `ui/backend/galley/svnet.py` | builds `svnet_pipeline.py` command lines; reads `.svnet_pipeline_state/<cohort>/` and `SousVide/cohorts/<cohort>/` |
| `ui/frontend/src/pages/SvNet.tsx` | SV-Net pages: cohort list, new cohort, run controls, rollouts, loss curves, evaluation table and videos |
| `ui/backend/galley/videos.py` | video staging: resumable chunked uploads into `video_captures/` (via `.uploads/`), list, ffprobe summary, delete |
| `ui/backend/galley/drive.py` | Google Drive imports: the host downloads files picked in Google's picker (token in memory only), Range resume, MD5 check; credentials in `<data_dir>/google.toml` |
| `ui/frontend/src/drive.ts` | Google sign-in (GIS, scope `drive.file`), the Picker, import list polling, set-up dialog state |
| `ui/frontend/src/uploads.ts` | app-wide upload manager: one file at a time, 8 MiB chunks, SHA-256 per chunk where WebCrypto exists, retry with back-off, resume |
| `ui/backend/galley/app.py` | REST + WebSocket routes; optional token (header, or `?token=` for video and WebSocket) |
| `ui/frontend/src/main.tsx` | the window: routes → documents (kept mounted while open), app-wide ribbon bindings, shortcuts, layout (saved in localStorage) |
| `ui/frontend/src/shell/` | `ribbonSpec.ts` (every tab, group, command and its hover help), `core.tsx` (command registry, Properties/Problems portals), `Ribbon.tsx`, `Tip.tsx` (super tooltips), `Panes.tsx` (title bar, Explorer, document tabs, Properties, Output, status bar, tiles), `data.tsx` (polled data shared by the window), `icons.tsx` |
| `ui/frontend/src/pages/` | documents: Home, Scene & Splat, New capture, Course workspace, SV-Net (new cohort) and cohort, Monitor, Job, Configs; `charts.tsx` has the line and bar charts |
| `ui/machines/dummy.toml` | dummy's profile; add one per host |
| `ui/deploy/phase1_gate.sh` … `phase4_gate.sh`, `phase2_train_probe.sh` | the gate and measurement scripts used so far |
| `ui/deploy/host.sh`, `bringup.sh` | per-host paths; bring an installed host up to date and check it end to end |
| `run_ui.sh` (repo root) | start / stop / status / logs for Galley; creates or updates the backend venv |
| `ui/design/galley-figma-plugin/` | Figma development plugin that builds the five redesign screens from the file's components (§6, "UI redesign") |

Security choices already in place: no generic shell endpoint; every job is an argv list
(never `shell=True`); scene, course and config names are regex-checked; videos must live
directly in the staging directory (never `.uploads/` or a subfolder), and uploaded names must
match `[A-Za-z0-9][A-Za-z0-9_.-]*.(mov|mp4|m4v|mkv|avi|webm|mts)`; uploads keep 2 GB free; extra `ns-train` options must match an allow-list
(`--pipeline.*`, `--optimizers.*`, one value). Login and firewall rules are Phase 5.

---

## 4. Changes to `figs/figs_pipeline.py` in this cycle

| Change | Why |
|---|---|
| `course` step checks only constrained axes | a `null` (free) waypoint cell became NaN and failed, so the known-good `backroom` + `circuit` pair was refused |
| `simulate` writes `<scene>_flight.partial.mp4`, then renames | imageio's FFMPEG writer refuses a `.partial` extension |
| `transcode` passes `-f mp4` (your fix) | same extension problem for ffmpeg |
| `gsplat` split into `sfm` + `train` (14 steps) | `sfm` runs upstream `generate_gsplat()` with its `ns-train` call intercepted; `train` runs `ns-train` itself so a retrain never repeats SfM |
| `sh()` passes a child's output through as bytes (4 Oct) | it read the pipe in text mode, which turns every tqdm `\r` redraw into a new line: hloc's 179,700-pair matching stored ~90k near-identical lines in Galley's log and looked stuck. Now redraws stay redraws (Galley updates one line in place, stores the bar once in its final state); the returned output keeps each redrawn line's last state. Test: `ui/backend/tests/test_progress_lines.py` |
| new flags `--train-iters`, `--downscale`, `--cache-images`, `--train-vis`, `--train-arg=…`, `--archive-old` | training options; `train` refuses to create a second model unless told to archive the first |
| `gsplat.done` migrates to `sfm.done` + `train.done`; `--redo gsplat` still works | no retrain of scenes finished before the split |
| preflight's "under 6 GB — training will likely OOM" replaced | it was wrong; see §5 |
| `aruco` step stores its 10 s histogram in `results.json` (`aruco.histogram`) | for the UI's detection chart; older scenes need `aruco` re-run to get it |
| Phase 3: `course` and `simulate` fingerprints include a hash of the course file (`course_digest`) | editing a course under the same name used to leave both steps "already done", so the old flight was kept. Existing markers re-run once |
| Phase 3: `course` refuses integer `fo` cells | FiGS's `KF_to_TpFO` takes only float or null: an integer cell silently becomes the previous cell's value (`[0.4, 0]` → `[0.4, 0.4]`, checked against FiGS `11ad36c`). Browsers write 0.0 as 0 |
| Phase 3: `course_inside()`, `course_int_cells()` shared with `course_tools.py` | the editor and the `course` step use the same volume test |

---

## 5. Measured on the hosts

**A 4 GB card trains splats.** `ui/deploy/phase2_train_probe.sh` retrained backroom as
`backroom_t4` (workspace symlinked to backroom's, so SfM was reused):

| | Shipped backroom | backroom_t4 on dummy |
|---|---|---|
| Settings | upstream defaults | defaults + `--cache-images cpu`, 960×540, 30k steps |
| Peak VRAM | 5203 MiB (RTX 2080, images on GPU) | **2360 MiB** |
| Training time | 34 min (RTX 2080, other scene) | 60 min 24 s |
| Checkpoint | 371 MB | 375 MB |
| Circuit flight | track error max 0.034 m, pixel std 52.6 | 0.034 m, 52.7, no dark frames |

Most of the reference 5203 MiB was the training images held on the GPU. Denser scenes
(intellisense's checkpoint is twice backroom's) may need
`--train-arg='--pipeline.model.stop-split-at 10000'` on 4 GB; the 16 GB PC will not.
Not yet measured on dummy: SfM time (hloc exhaustive matching on the laptop GPU).

**Course editor on dummy (phase3_gate.sh, 27 Sep):** `course_tools.py geometry` 0.13 s
(backroom: 53,286 sparse points, 300 cameras); fixed-time preview 0.58 s; expert re-time 19 s for
circuit, whose solved duration (12.344 s) matches the recorded flight (12.35 s) against the
file's 12.107 s. Nearest-point clearance put circuit, a known-good flight, 2.7 cm from a sparse
point: isolated SfM outliers. Clearance is now the distance to the 5th-nearest point.
`gate3_loop` (built from the recommended box, sent with integer cells the way a browser does)
saved as floats and flew: re-timed 12.0 s → 8.65 s, 173 frames, tracking max 0.074 m.

**dummy's environment** (audited 2026-09-27):

- Install made by `install_figs.sh` at its default prefix `~/projects/figs_validation`
  (`figs_env.sh` there); SousVide `a2400aa`, FiGS `11ad36c`; torch 2.1.2 + CUDA 11.8,
  nerfstudio 1.1.4, gsplat 1.0.0, pycolmap 4.1.1, OpenCV 5.0.0.
- `sousvide` installed with `pip install --no-deps -e .`, plus `transformers 4.46.3`
  under the install's constraints (torch, numpy, OpenCV unchanged). Three `sousvide`
  modules import `transformers`, which its `pyproject.toml` does not declare.
- A duplicate 17 GB `kitchen` env sits in `~/miniconda3`; the one `.bashrc` activates is
  under `~/projects/figs_validation/miniconda3`.
- Scenes: backroom, flightroom, mid_gate, src_open (shipped) and backroom_t4 (trained on dummy).

**intellisense08** (`bringup.sh`, 1 Oct 2026):

- Install at `~/Radiance/figs` (install_figs.sh): `verify_figs.sh` 21/21, tiny-cuda-nn built for
  compute 7.5, COLMAP 3.11.1 with CUDA. 567 GB free.
- SousVide clone: pinned `a2400aa` plus two local notebook commits (notebooks, scripts,
  `NOTEBOOK_FIXES.md`). The only package file they touch is `src/sousvide/visualize/rich_utilities.py`
  (+10 lines, progress/table display only; `svnet_pipeline.py` replaces its progress functions),
  so results are upstream's. `bringup.sh` flags any `src/` change; this one is accepted.
- backroom + circuit: tracking mean 0.002 m / max 0.034 m, 247 frames, pixel std 52.6, no dark
  frames, peak 739 MiB — the same flight as on dummy. Backend tests: 60 passed.
- `backroom1` is an empty, interrupted training run (as on dummy): not loadable, harmless; archive it.

---

## 6. What comes next

**Google Drive import (4 Oct).** From home the browser upload crawls (~0.5 MB/s: Tailscale
relays laptop↔intellisense08 through DERP Bangalore). *Videos on the host ▸ Google Drive…*
(also the ribbon's Capture ▸ Google Drive and Drive… beside the Video picker) signs in with
Google, opens Google's file picker (videos in My Drive and shared drives, multi-select), and
the HOST downloads each picked file from `www.googleapis.com` over the lab's own link. It keeps
going if the tab closes; the status bar and the tile show it; Queue after upload works for it
too. Scope is `drive.file` (Galley can read only picked files; non-sensitive, so a Testing-mode
consent screen is enough). The access token goes to the host with the request, lives in
memory only and expires in an hour: an expired token, a revoked one or a Galley restart leaves
the import *stopped* with the bytes kept, and Resume signs in again and continues with a Range
request; Drive's md5Checksum is checked before the file is renamed into `video_captures/`.
API: `GET/PUT /api/drive/config`, `GET/POST /api/drive/imports`, `POST
/api/drive/imports/{id}/resume|cancel`, `DELETE /api/drive/imports/{id}`. One-time set-up (the
dialog lists it): a Google Cloud project with the Drive API and Picker API, an OAuth consent
screen (External, Testing, yourself as test user), a Web OAuth client whose Authorized
JavaScript origins hold every `http://localhost:<port>` Galley is opened on (Google allows
plain http only for localhost), an API key restricted to the Picker API, and the project
number. Saved on the host in `~/.local/share/galley/google.toml` (0600, not in git), or set
`GALLEY_GOOGLE_CLIENT_ID/API_KEY/APP_ID`. Tested in the cloud against a fake Drive API with
Google's scripts stubbed (sign-in → picker → host download of 150 MB, token revoked at
~98 MB, Resume finished it with an identical MD5 and the armed capture queued itself);
7 backend tests in `tests/test_drive.py`. **Not yet run against real Google.**

**Video upload (4 Oct).** New capture takes the phone video from the browser's computer, so
nothing has to be copied to the host by hand. Drop the video anywhere on the window (or use
Capture & Splat ▸ Upload video, or the Upload… button beside the Video picker): New capture
opens, selects the video, names the scene after the file if it has no name, and the upload
runs in the background (status bar, and the *Videos on the host* tile: pause, resume,
cancel). API: `POST /api/uploads` {name, size, modified} → id + offset (the id comes from
name, size and the file's lastModified, so choosing the same file again resumes), `PUT
/api/uploads/{id}?offset=N` raw chunk (≤ 64 MiB, optional `X-Chunk-SHA256`; a short, bad or
oversized chunk is truncated away), `POST …/complete` renames it into `video_captures/`
atomically and keeps the phone's timestamp; `GET /api/uploads`, `DELETE /api/uploads/{id}`,
`GET /api/videos/{name}/probe` (ffprobe, from PATH or through `figs_env.sh`), `DELETE
/api/videos/{name}` (refused while a queued or running job uses it). The page shows the
source (resolution, codec, bit depth, HDR, fps, duration) and what the transcode will do with
it: portrait video is an error (the transcode scales to 1920×1080), HDR/10-bit a warning (no
tone-mapping), VFR and high frame rates notes. *Queue after upload* submits the capture the
moment the video lands (keep the tab open). Tested in the cloud with headless Chromium:
a 4K HEVC 10-bit HLG clip dropped and queued; 300 MB throttled to 25 MB/s survived a pause,
a server kill and restart (identical SHA-256) and queued itself; a tab closed at 56 MB
resumed at 56 MB when the file was chosen again; 76 backend tests pass. Not yet run against
a host over the SSH port forward. The GTN lab footage (`common/sample_footages/GTN_lab_v1.MOV`)
is 1.33 GB: 3840×2160 HEVC Main 10, HLG, 30 fps, 12,698 frames (7 min 03 s). The marker
SVGs in `common/` are DICT_4X4_1000 id 0, which is the same pattern as DICT_4X4_50 id 0,
printed at 180 mm and 340 mm (enter the side of the black square you measure).

**Phase 3 — course editor (done 27 Sep).** Page *Course editor* (`#/course/<scene>/<course>`):

- 3D view in the course frame (camera up = −z): SfM sparse points (RGB or altitude colours,
  up to 60k sent, gzip), camera path, camera box, recommended waypoint box (flagged when an
  axis is empty because the camera spanned less than 2 × margin), keyframes (red when outside
  the camera box, translucent when an axis is free), yaw arrows, the preview path coloured
  by speed and red where clearance or the volume check fails, the minimum-clearance point, and
  a cursor synced with the charts.
- Tools: Move (gizmo shows only fixed axes), Yaw (rotation about z, kept unwrapped), Add
  (click the tinted plane to insert after the selected keyframe). Undo (Ctrl+Z), Delete, Esc.
- Keyframe table with free (empty) cells, and the full 4 × 5 derivative matrix of the
  selected keyframe. Client-side checks mirror the Pydantic model.
- Preview: FiGS `MinTimeSnap` + `TsFO_to_tXU` with the expert's `hz`, `kT`, `use_l2_time` and
  the frame's mass and thrust coefficient. **Live** mode uses the file's times (kT off, under a
  second). **Re-time like expert** runs the expert's time optimisation (tens of seconds to
  ~2 min): with Viper's kT = 10 the file's `t` values are only SLSQP's starting guess, so the
  flight's timing differs from the file; *Write solved times into the keyframes* makes them
  agree. Charts: speed, acceleration, thrust as a fraction of Viper's limit, largest body rate
  against its limit, clearance (distance to the k-th nearest sparse point, k = 5 by default, so a
  lone SfM outlier does not count; threshold and k adjustable), altitude.
- Save writes floats and one-line `fo` rows (upstream layout), mirrored to the overlay.
  *Save and fly* queues `figs_pipeline.py --from course --stop-after record` with
  `--redo course simulate validate` and shows the tracking error, render check and video.
- Semantic goal marker, saved as `semantic_goal` (label + position) in the course file.
  FiGS/SousVide read only `waypoints` and `forces` (checked in `VehicleRateMPC`,
  `rollout_generator`, `deploy_figs`), so it does not affect flights.

Gate on dummy: `bash ~/FYP-Radiance/ui/deploy/phase3_gate.sh 2>&1 | tee ~/phase3_gate.log`
(tests, tool timings, API checks, lint of every course, a loop built from backroom's box sent
the way a browser sends JSON, saved and flown through the queue). Then the browser half:
Course editor → backroom → *New loop* → drag a keyframe → *Save and fly*; the flight must
pass `course`, `simulate` and `validate`. Not done: rendering the actual splat in the browser
(needs `ns-export gaussian-splat` plus a splat renderer), clearance against the splat rather
than sparse points.

**Drone model in the course editor (1 Oct).** The team's CAD export
(`D:\Projects\FYP\Drone Model\Drone-obj_mtl\Drone\Drone_5_2205.obj`, Fusion, cm, z up, camera
along +y; 1.62 M triangles, 229 MB, prop guards fitted) is converted once by
`ui/tools/drone_model.py` into `ui/frontend/public/models/drone.glb` (159k triangles, ~0.6 MB,
meshopt-compressed) and `drone.json`. Both are committed and copied into `dist/models/` by the
build; the OBJ stays out of git. Re-run the tool after a CAD change (needs numpy and Node for
`npx gltfpack`), then `npm run build` and commit `public/models/` and `dist/`.

- Frame: the GLB is in FiGS's body frame, FRD (x forward, y right, z down, metres), the frame of
  the quaternion in FiGS's state (`fo_to_xu`, scipy `[x, y, z, w]`). Origin: rotor centre in x/y,
  middle of the airframe's height in z (the CAD has no mass properties; `--origin` overrides).
- Measured from the CAD: 28.9 cm long × 33.1 cm wide × 10.1 cm tall; rotors at ±7.07 cm forward,
  ±8.6 cm sideways (motor-to-motor diagonal 22.3 cm); prop radius 6.5 cm (5"); bounding sphere
  **0.19 m** from the origin, guards included.
- Editor: the drone sits level on the selected keyframe (else the first); with a preview, it sits
  at the chart cursor with FiGS's own attitude (`course_tools.py preview` now returns `quat`,
  tXU columns 7–10). *▶ Play* (0.25–2×) flies the preview in real time, moving the cursor
  through the charts. *Drone* in the view toolbar hides it.
- Clearance: `course_tools.py preview --body-radius R` (API `body_radius`, 0–2 m, default 0) makes
  every distance a **gap**: centre distance minus R. The editor sends the model's radius by
  default (*Subtract drone size*), so its threshold is now a minimum gap, default 0.15 m
  (≈ 0.34 m centre distance; the old default was 0.3 m centre distance). The red wireframe
  sphere at the closest point is the drone's sphere. The sphere is conservative above and
  below surfaces (the airframe is 10 cm tall, the sphere 38 cm across).
- Checked off-machine with FiGS `11ad36c` and SousVide `a2400aa` configs: circuit over a
  synthetic floor at 0.7 m gives min 0.70 m without and 0.51 m with `--body-radius 0.19`; the
  returned attitude's body z matches the thrust direction (g − a) at every sample and its yaw
  matches the flat output's. Gate on dummy: open the editor, Preview, ▶ Play; the drone should
  bank into the turns of circuit and the clearance chart title should say "Gap".
- Not done: the drone in the SV-Net evaluation view (replaying rollouts), spinning props, and a
  shape-aware clearance (an ellipsoid or the real hull instead of a sphere).

**Phase 4 — SV-Net (pipeline done 1 Oct; policy not flying yet).** Get SOUS-VIDE's learning half working *unchanged*
first; semantic feature fields (LangSplat / FMGS style) come after, as a separate step.

`figs/svnet_pipeline.py` replaces `notebooks/sous_vide_examples.ipynb` step for step:

| Step | Upstream call | Notes |
|---|---|---|
| `preflight` | — | kitchen, torch 2.1.2, `sousvide` imports, configs, one model in the scene, integer course cells, data-size estimate against free disk; adds `cohorts/` to `SousVide/.git/info/exclude` |
| `rollout` | `rollout_generator.generate_rollout_data(cohort, courses, scene, method, expert, frame, Nro_ds, use_compress)` | the expert (Viper MPC) flies each course many times, randomised; long, GPU |
| `observe` | `observation_generator.generate_observation_data(cohort, roster, subsample)` | per-pilot network inputs |
| `train_hist` | `train_policy.train_roster(cohort, roster, "histNet", N, lim_sv, lr, batch_size)` | |
| `train_comm` | `train_roster(..., "commNet", N, regen=True, deployment=(course, scene, eval))` | regenerates observations through the new histNet, as upstream requires |
| `deploy` | `deploy_figs.deploy_roster(..., mode="visualize", show_table=True)` | expert + students; metrics and last-rollout videos in `cohorts/<cohort>/deployment_data/` |

Settings are saved per cohort (`.svnet_pipeline_state/<cohort>/config.json`), so a resume needs
only `--cohort`. Each marker's fingerprint includes the previous step's marker: re-running a
step re-runs everything after it (this is also what makes `train_comm` follow `train_hist`).
Only three things are added around upstream, none changing what it computes: plain progress lines
(rich's bars print nothing without a terminal) plus per-epoch losses in `live_*.jsonl`; old
rollout/observation data moved to `cohorts/<cohort>/_archive/` before a re-run (upstream overwrites
by index, so a smaller re-run would mix old and new files); and a second tracking-error figure in
`deploy` (see §7). `--fresh histNet|commNet` archives an existing network, because upstream
otherwise keeps training the one already on disk.

First gate run (27 Sep, cohort `p4_smoke`): preflight 4.6 s; rollout 2 min 12 s, 111 rollouts
kept, 4,440 samples, 5.41 GB, peak 614 MiB; observe 33 s, commNet observations 2.68 GB, peak
3426 MiB; histNet 200 epochs in 76 s (train 1.249, test 1.287). commNet then ran out of memory
in epoch 2: every step ran in one process, and the splat, the observe step's tensors and
PyTorch's cache stayed on the 4 GB card. Each step now runs in its own child process, and
`deploy_roster` calls are followed by `gc.collect()` + `torch.cuda.empty_cache()`. If commNet
still runs out: smaller `--nro-ds` (needs `--redo rollout`), `--comm-eval none`, or
`--batch-size 32`.

UI: *SV-Net* page (`#/svnet`): cohort list; new cohort (scene with one model, courses, rollout
method, students, epochs, in-loop and final evaluation; "Preflight only" prints the size
estimate); per cohort (`#/svnet/<cohort>`): steps, Continue / run steps / force redo / fresh
network, rollouts kept per course, live and saved loss curves (train and test), the evaluation
table and the expert's and students' videos. An SV-Net job also counts as a job for its scene,
so Archive/Promote on the Scene page wait for it. dummy's profile pre-fills in-loop evaluation
with `eval_single` (`svnet_comm_eval`); the notebook's `eval_nominal` flies 10 full-course
rollouts of expert and student at every save.

Gate: `tmux new -d -s p4 'bash <repo>/ui/deploy/phase4_gate.sh > ~/phase4_gate.log 2>&1'`
(tests, preflight with the size estimate, then cohort `p4_smoke` = backroom + circuit,
`data_alpha`, Maverick, notebook epochs 200/300, `eval_single`, through Galley's queue).

**Gate result, intellisense08, 1 Oct (49 min, job succeeded):**

| Step | Time | Peak VRAM | Result |
|---|---|---|---|
| rollout | 3 min | 739 MiB | 111 rollouts kept (`tol_select`), 4,440 samples, 5.41 GB (estimate: 108 / 4,320 / 5.97 GB) |
| observe | 42 s | 3207 MiB | commNet observations 2.68 GB |
| train_hist | 3 min | 413 MiB | 200 epochs, train 1.055, test 1.029 (4,096 / 448 samples) |
| train_comm | 41 min | **6785 MiB** | 300 epochs, train 0.00267, test 0.0185; in-loop upstream TTE 228 → 127 → 77 → 75 → 339 → 61 → 30 (epochs 0–300), best = last checkpoint |
| deploy | 1.5 min | 753 MiB | expert Viper: per-point tracking mean 0.001 m, max 0.017 m, 100 % within 0.3 m (upstream TTE 0.0016, PP 1.0). **Student Maverick: mean 9.43 m, max 79.3 m, 16 % within 0.3 m** (upstream TTE 30.3, PP 0.028) |

So the pipeline is done: every step runs unchanged upstream code through the queue, resumable,
with metrics and videos. The policy is not: Maverick leaves the course. Signs: commNet's test
loss is 7× its train loss on 4,096 samples, and the in-loop evaluation is erratic. `data_alpha`
is the smallest dataset; whether upstream expects a flying policy from it is not known yet.
The 6.8 GB commNet peak also settles dummy: with in-loop evaluation it cannot train commNet
on 4 GB at all (`--comm-eval none` might; not tried).

**Diagnosis of p4_smoke (11 Dec, intellisense08, CPU only, `main` after `7f1dded`).** Frames from the
expert's and Maverick's videos side by side, the deploy trajectories against the desired one
(time-aligned), and the saved networks replayed offline on their own observation files. All of it
is now `figs/svnet_diagnose.py --cohort <c>` (CPU, read-only; JSON with `--json`), so later cohorts
are scored the same way.

- **What the video shows:** the student follows the expert's view for ~2 s. By 3–4.5 s it is
  visibly off, at 7.5 s it faces the floor, and from 9 s it is outside the splat (dark, floaters).
- **Trajectory (time-aligned error to the desired state):** within 0.3 m until 1.15 s, 0.5 m at
  2.35 s, 1 m at 4.55 s (in the hard turn it yaws too little: wz −0.79 vs −0.97 desired), 2 m at
  5.15 s. At ~6.5–7 s, about 3 m off the course, it commands a hard roll the expert never would
  (wx −0.50 vs +0.04), drops, and crosses the floor height at 7.3 s. FiGS has no collisions, so it
  falls through the floor to 35 m/s and 85 m off. That fall is most of the 9.43 m mean (time-aligned mean
  up to the 1 m point: 0.43 m). There is no thrust bias in flight (nf −0.003 vs desired up to 7.5 s).
- **No observation mismatch.** The deploy path matches training on everything commNet takes:
  raw 640×360 renders through the same resize/crop/normalise, the true state (both configs add
  no sensor noise and no augmentation), the previous command fed back, histNet features
  regenerated after histNet training (`regen=True`). The offline replay reproduces the logged test
  loss (0.0175 vs 0.0185). And while the student is still within 0.5 m, its in-flight command
  error (RMS nf 0.050, wx 0.104, wy 0.087, wz 0.091) is the test set's level for steps 5+ (0.109,
  0.101, 0.091, 0.050): flight behaves like one more held-out rollout. One small difference: observation generation never calls
  `reset_memory` between training rollouts, so each rollout's first 5 history steps hold the
  previous rollout's end, while deploy resets to `x0`; it touches histNet's input only.
- **Overfitting:** commNet MSE 0.0019 on a training file vs 0.0175 on the test file (rollout-level
  split: upstream tests on the last observation file). Per-channel test R²: nf 0.29, wx 0.19,
  wy 0.34, wz 0.98 (train 0.79 / 0.97 / 0.95 / 0.99). Body-rate errors on test triple in the first
  5 steps of each rollout (the perturbed-start transients: wx 0.32, wy 0.45 vs 0.10, 0.09 after).
- **histNet learned nothing usable.** Mass R² −0.21 (predicted spread 0.04 vs label spread 0.30),
  kt R² 0.10 test / 0.33 train (eval mode; upstream's logged losses are taken with dropout on,
  as its test pass never calls `eval()`, hence 1.03 logged vs 0.49 here). commNet gets no
  frame estimate, so on held-out rollouts thrust (which depends on the randomised mass and kt)
  is the channel that fails to generalise (test bias +0.04, i.e. too little thrust). This does
  not cause the p4_smoke failure: the deploy frame is nominal and in flight the thrust bias is ~0.
  But it will matter for randomised frames.
- **Why it can't recover: coverage.** The expert's training rollouts stay close to the path:
  distance to the desired state median 0.12 m, p90 0.24 m, p99 0.39 m, max 0.72 m. 0.5 % of
  training states are more than 0.5 m off and none more than 1 m. The student is 0.5 m off at 2.35 s; after that it is
  in states it never saw, its errors compound, and it does not come back. `data_alpha`,
  `data_beta` and `data_gamma` all perturb the start by the same σ 0.2 m / 0.2 m/s / 0.1 (quaternion).
  `data_beta` adds density (more rollouts, frames and start times; should shrink the overfit gap
  and drift later) but **not coverage**.

Verdict: case two of the plan ("follows the start, then drifts"): too little and too narrow data,
not a train/deploy mismatch. So the observation-path audit (old step 2) is answered; no upstream
patch is needed.

**Coverage pilot, cohort `p4_wide` (11 Dec, intellisense08, Galley job 36, 49 min, succeeded).**
p4_smoke's settings exactly, but method `data_alpha_wide` (new, in `figs/sousvide_overlay/configs/methods/`,
copied into the clone): upstream draws the start state **uniformly within ±bounds** (not σ).
data_alpha uses ±0.2 m, ±0.2 m/s, ±0.1 quaternion; the wide method uses ±0.6 in x/y and ±0.4 in z (the
course flies 0.7 m up) for position and velocity, and ±0.15 quaternion. Everything else is the same as data_alpha.

| | p4_smoke (`data_alpha`) | p4_wide (`data_alpha_wide`) |
|---|---|---|
| rollouts kept / samples / size | 111 / 4,440 / 5.41 GB | 111 / 4,440 / 5.42 GB (the expert recovers from every wider start) |
| training states: distance to path p50 / p99 / max | 0.12 / 0.39 / 0.72 m | 0.28 / 0.82 / 1.07 m (21 % beyond 0.5 m, was 0.5 %) |
| histNet test R² (m, kt) | −0.21, 0.10 | −0.24, −0.05 |
| commNet MSE train / test (eval mode) | 0.0019 / 0.0175 | 0.0053 / 0.0522 (harder data; best checkpoint epoch 200) |
| commNet test R² nf / wx / wy / wz | 0.29 / 0.19 / 0.34 / 0.98 | 0.30 / 0.25 / 0.24 / 0.93 |
| deploy: first time off by 0.3 / 0.5 / 1 / 2 m | 1.15 / 2.35 / 4.55 / 5.15 s | 0.65 / 2.10 / 5.80 / **10.95 s** |
| deploy: per-point mean / max / within 0.3 m (pipeline) | 9.43 m / 79.3 m / 16 % | **0.89 m / 5.84 m / 27 %** |
| deploy: time-aligned mean / max | 11.9 / 85.3 m | 1.32 / 5.89 m |

**The student now flies the circuit.** Its video passes the expert's landmarks (bin, boxes, red
tool chest) in order up to ~10.5 s. The error swings between 0.5 and 1.7 m and comes back
(0.94 m at 10 s) instead of compounding. It flies ~0.3 m high (z −1.0 vs −0.7) for most
of the course. It fails only at the very end: when the course slows to a stop (desired 0.4–0.8 m/s
after 10.5 s) it keeps going at ~2.9 m/s and ends 5.9 m past the finish, below the floor height.
So coverage was the missing piece for recovery. Per-step precision did not improve (test R² the
same, test MSE still ~10× train): that is the data-quantity problem, which `data_beta`'s density
addresses. histNet is still at R² ≈ 0. Data: `cohorts/p4_wide/` (7.6 GB).

**Cohort `p4_beta_wide` (11–12 Dec, intellisense08, Galley job 38, 9 h 28 min, succeeded).** p4_smoke's
settings again, method `data_beta_wide` (new overlay config: data_beta's reps 10 × rate 10 with p4_wide's bounds).

| step | result |
|---|---|
| rollout | 21 min; 1,237 rollouts kept, 49,480 samples, 60.5 GB |
| observe | 14 min; commNet observations 29.9 GB |
| histNet | 137 min (11× the data); train 0.508 / test 0.588 (logged, dropout on) |
| commNet | 395 min, peak 7,902 MiB (close to the 8 GB card); logged train 0.0036 / test 0.0116; ~70 s per epoch once the data is in the page cache (160–240 s for the first epochs). Upstream kept **`commNet_ckpt050`** (lowest in-loop TTE), so the 250 epochs after it did not improve the flight |
| deploy | 1.5 min |
| disk | cohort 85 GB; `/home` 98 GB free (94 %) afterwards |

| deploy on circuit | p4_smoke | p4_wide | **p4_beta_wide** |
|---|---|---|---|
| per-point mean / max / within 0.3 m (pipeline) | 9.43 m / 79.3 m / 16 % | 0.89 m / 5.84 m / 27 % | **0.092 m / 0.19 m / 100 %** |
| time-aligned mean / max | 11.9 / 85.3 m | 1.32 / 5.89 m | **0.26 / 0.43 m** |
| first time off by 0.3 / 0.5 / 1 / 2 m | 1.15 / 2.35 / 4.55 / 5.15 s | 0.65 / 2.10 / 5.80 / 10.95 s | 5.20 s / never / never / never |
| time-aligned error at 2 / 4 / 6 / 8 / 10 / 12 s | 0.35 / 0.42 / 3.2 / 4.3 / 17.7 / 74 m | 0.48 / 0.86 / 1.19 / 1.71 / 0.94 / 5.46 m | 0.27 / 0.15 / 0.29 / 0.43 / 0.18 / 0.20 m |
| end: distance to goal, speed | 85.3 m, 34 m/s | 5.9 m, 1.4 m/s | **0.13 m, 0.10 m/s** |
| mean height z (desired −0.70) | +3.73 | −0.84 | −0.73 |

**The student flies the circuit and stops at the end.** It stays within 0.43 m of the expert's
time-aligned path for the whole 12.35 s, flies at the right height and stops (0.1 m/s) 0.13 m from the
goal; per-point it is within 0.19 m of the path everywhere. Coverage (wide starts) gave recovery;
density (data_beta's 11× samples) gave precision: the overfit gap shrank from 9–10× to 3× (logged).
This is one deploy flight on the training course (`eval_single`), the same course the data came from:
it shows the student can fly, not that it generalises. Upstream's TTE is not a distance (§7); use the
per-point and time-aligned numbers. Data: `cohorts/p4_beta_wide/` (85 GB).

**Robustness of `p4_beta_wide` (14 Dec, intellisense08, 11 min of GPU in total).** `figs/svnet_eval.py`
(new) calls upstream's `deploy_roster` for any course × eval method, seeds numpy (seed 0, so expert and
student fly from the same perturbed starts and frames), saves every rollout and the last flight's video
under `cohorts/<c>/deployment_data/evals/<course>__<method>/` (the pipeline's own deploy files are left
alone) and scores each rollout per-point and time-aligned into `.svnet_pipeline_state/<c>/evals.json`
(`--summary` prints the table). Success = time-aligned error stays < 1 m and the flight ends < 0.5 m from
the goal. Medians over rollouts; "max" is the worst rollout.

| course · method | pilot | ok | per-point mean / max | time-aligned mean / max | end distance, speed |
|---|---|---|---|---|---|
| circuit · `eval_single` (1 flight; reproduces the pipeline) | expert | 1/1 | 0.001 / 0.02 m | 0.002 / 0.03 m | 0.01 m, 0.16 m/s |
| | student | 1/1 | 0.092 / 0.19 m | 0.27 / 0.43 m | 0.13 m, 0.10 m/s |
| circuit · `eval_nominal` (10: starts ±0.2, random frame) | expert | 10/10 | 0.011 / 0.23 m | 0.021 / 0.25 m | 0.01 m, 0.16 m/s |
| | student | **9/10** | 0.094 / 1.03 m | 0.26 / 1.60 m | 0.12 m, 0.13 m/s |
| circuit · `eval_challenged` (10: starts ±0.4, sensor noise incl. 3 m on x/y) | expert | **0/10** | 92 / 718 m | 95 / 724 m | 285 m, 49 m/s |
| | student | **8/10** | 0.103 / 1.02 m | 0.37 / 1.44 m | 0.10 m, 0.20 m/s |
| circuit · `eval_extreme` (upstream reps null = 1 flight; + model noise) | expert | 0/1 | 70 / 197 m | 71 / 198 m | 198 m |
| | student | 1/1 | 0.086 / 0.22 m | 0.18 / 0.28 m | 0.12 m, 0.38 m/s |
| backroom_loop · `eval_single` | expert | 1/1 | 0.003 / 0.05 m | 0.005 / 0.07 m | 0.01 m |
| | student | 0/1 | 6.5 / 10.9 m | 7.5 / 11.8 m | 8.0 m (falls through the floor, z to +4.4) |
| traverse · `eval_single` | expert | 1/1 | 0.001 / 0.01 m | 0.001 / 0.01 m | 0.01 m |
| | student | 0/1 | 0.54 / 0.92 m | 2.7 / 5.9 m | 5.9 m, 0.04 m/s (stops short) |
| sem_cart · `eval_single` (a Galley semantic course) | expert | 1/1 | 0.002 / 0.03 m | 0.004 / 0.05 m | 0.02 m |
| | student | 0/1 | 1.5 / 3.0 m | 3.8 / 7.1 m | 5.0 m |

- **On its training course the student is robust to starts and sensor noise.** Median flights under
  nominal, challenged and extreme match the single flight (≈ 0.09 m per-point, ≈ 0.12 m from the goal).
  Under `eval_challenged`/`eval_extreme` the expert MPC diverges (3 m position noise on x/y), while the
  student, which uses no x/y position (image, height, velocity, attitude), still flies: the SOUS-VIDE
  argument, reproduced on our splat.
- **Its failures are the frame, not the noise.** The same seed gives the same 10 frames in nominal and
  challenged; error rises with thrust-to-weight (mass vs motor thrust coefficient; Spearman 0.66 nominal,
  0.45 challenged). The 3 failures are the two lightest, most overpowered frames (m 0.66 kg / kt 8.3, ratio 50,
  and m 0.76 / kt 7.5, ratio 39; carl is m 1.14 / kt 6.9): the student climbs 0.4–1 m above the course
  (z to −1.72) and ends up to 0.8 m from the goal. That is histNet at R² ≈ 0: the student cannot tell the
  frame it flies, so it applies circuit-trained thrust to any frame. The heaviest frames are fine.
- **Off its course it does not generalise, as expected.** The student has no goal or course input, so on
  another course it can only react to images it has not seen: it neither follows the new course nor traces
  the circuit's shape (mean 2.4–6.9 m from a circuit-shaped path from its own start). The expert flies all
  three. Durations follow Viper's re-timing, not the keyframe times (sem_cart 9.7 s vs 28 s; §7).
- So a course-specific student works and is robust on its course; Phase 6's semantic courses need a student
  trained per course (or a goal input, an architecture change). Shorter commNet training (≤ 100 epochs)
  would have given the same checkpoint (epoch 50) and saves ~5 h per cohort.

**Phase 6, first student on a semantic course: cohort `p6_sem_cart` (14–15 Dec, intellisense08, tmux).**
`sem_cart` (Galley's phrase → goal → course; keyframes span 28 s, Viper re-times it to 9.7 s, 12.8 m, mean 1.32 m/s,
z −0.79 … −1.66, so it climbs and descends where circuit is flat at −0.7). p4_beta_wide's settings (`data_beta_wide`,
Maverick, Viper, carl) except **commNet 100 epochs** (p4_beta_wide's kept checkpoint was epoch 50). Before it,
`p4_beta_wide/rollout_data` (57 GB) was deleted with Suhan's OK (the trained student, observations and evals stay).
The preflight size estimate now uses the re-timed duration (it read 28 s and would have refused).

| step | result |
|---|---|
| rollout | 16 min; 970 rollouts kept, 38,800 samples, 45.4 GB |
| observe | 11 min; commNet observations 23.4 GB |
| histNet | 25 min; final train loss 0.554 |
| commNet | **host rebooted at 21:56 (crash, no cause in the journal) at epoch 69/100**; `commNet_ckpt050` saved and is `commNet.pt` (upstream's lowest in-loop TTE); train loss at epoch 50 0.0077 (p4_beta_wide 0.0072). `train_comm` and `deploy` markers not written |
| disk | cohort 65 GB; `/home` 90 GB free (95 %) |

Flown with `figs/svnet_eval.py` (epoch-50 student, seed 0; medians, max = worst rollout):

| sem_cart · method | pilot | ok | per-point mean / max | time-aligned mean / max | end distance |
|---|---|---|---|---|---|
| `eval_single` | expert | 1/1 | 0.002 / 0.03 m | 0.004 / 0.05 m | 0.02 m |
| | student | 0/1 | 0.39 / 0.81 m | 0.57 / 0.99 m | 0.53 m (just over 0.5) |
| `eval_nominal` (10) | expert | 10/10 | 0.017 / 0.24 m | 0.16 / 0.61 m | 0.03 m |
| | student | **2/10** | 0.61 / 8.9 m | 0.71 / 11.5 m | 0.74 m |
| `eval_challenged` (10) | expert | 0/10 | 50 / 337 m | 52 / 338 m | 155 m |
| | student | **3/10** | 0.67 / 8.3 m | 0.95 / 11.0 m | 1.38 m |
| (p4_beta_wide's circuit student on sem_cart, `eval_single`) | student | 0/1 | 1.5 / 3.0 m | 3.8 / 7.1 m | 5.0 m |

- **The semantic-course student flies the course roughly but not precisely.** Clean flight 0.39 m per-point vs
  1.5 m for the circuit student on the same course; but far looser than the circuit student on its own course
  (0.09 m, 9/10 nominal).
- **Two failure modes in the 10 nominal flights.** The three overpowered frames (thrust-to-weight 31.6, 39.3, 50)
  climb away (z to −2.9 … −7.4) and end 8–11 m off: the histNet problem, worse here than on circuit. The other seven
  drift 0.7–1.2 m off mid-course (2–6 s), often ~0.3 m high, then come back and end 0.2–0.8 m from the goal: four of
  the "failures" end within 0.8 m.
- Not explained by the crash: the loss at epoch 50 equals p4_beta_wide's, whose flying student is also epoch 50. The
  course is harder (altitude changes, 22 % fewer samples than circuit at the same method).

Data: `cohorts/p6_sem_cart/` (evals under `deployment_data/evals/`), state `.svnet_pipeline_state/p6_sem_cart/`.

**histNet fix, first try: pilot `Maverick_c` (15 Dec, same `p6_sem_cart` rollouts, a clean A/B).** Why histNet
learns nothing: upstream's frame parameters are `[m, kt, c]` with `c = n_rotors·kt/m` (mass-normalised thrust gain),
and the pilots predict `[m, kt]`. With rate commands the motion depends on `c` only, so `m` and `kt` apart are not
observable from the history. Offline (CPU, histNet-sized MLP, p6_sem_cart's histNet observations, held-out file): R²
`m` 0.42 / `kt` 0.14 vs **`c` 0.92** (0.95 with normalised inputs and target). `Maverick_c`
(`figs/sousvide_overlay/configs/pilots/Maverick_c.json`) is Maverick with `"parameters": [["c"]]`, no code change.

| | Maverick (`[m, kt]`) | Maverick_c (`[c]`) |
|---|---|---|
| histNet test R² (svnet_diagnose) | m 0.43, kt 0.19 | **c 0.91** (train 0.93) |
| commNet | epoch 50 (host crash at 69) | 100 epochs, upstream kept **ckpt100**; logged train 0.0059; observe 10 min, histNet 25 min, commNet 107 min |
| `eval_single` per-point mean / max · end | 0.39 / 0.81 m · 0.53 m | **0.27 / 0.62 m** · 0.63 m |
| `eval_nominal` ok · median per-point · median end | 2/10 · 0.61 m · 0.74 m | 2/10 · 0.55 m · 1.74 m |
| `eval_challenged` ok · median per-point · median end | 3/10 · 0.67 m · 1.38 m | 2/10 · 0.54 m · 1.65 m |

- **Mid and low `c` frames track better** (c 15.9: 0.2–0.6 m mid-course vs 0.9–1.2 m), but **high-`c` frames still
  climb away, further** (c 50: z to −11.5 vs −7.4; c 39.3: −9.1 vs −3.5). Knowing `c` is not enough.
- **Why:** the expert's thrust command is **nf ≈ −g / c** (nf × c = −9.4 … −10.5 in every `c` band of the training
  data), so a c = 45 frame needs under half the command of a c = 17 frame. commNet must learn a division by `c` from an
  8-dim feature through additive layers, and only 9 % of training samples have c ≥ 39 (p95 43.9, max 54).
- Confound: Maverick_c is epoch 100, Maverick epoch 50 (Maverick's later checkpoints were lost to the crash).
- Next options: (1) predict thrust per unit `c` — commNet outputs `a = nf·c` and the deploy divides by histNet's
  `ĉ` (an overlay patch around upstream's label and pilot command; the physics-shaped fix); (2) oversample or narrow
  high-`c` frames; (3) accept the frame range the students fly and evaluate with narrower parameters.

**Thrust per unit `c`: pilot `Maverick_cn` (15 Dec, option 1, same rollouts; a clean A/B with Maverick_c).**
`Maverick_cn` is `Maverick_c` plus `"thrust_label": "nf_c"`. `figs/svnet_patches.py` (runtime patches, loaded by
`svnet_pipeline.py --in-step` and `svnet_eval.py`; no upstream file edited, pilots without the key untouched):
observe multiplies commNet's thrust label by the rollout's true `c / g` (so it is ≈ −1 for every frame), and
`Policy.forward` multiplies commNet's thrust output by `g / ĉ`, with ĉ histNet's own estimate (clamped 5–80), so the
pilot state, the simulator and the in-loop evaluation all see a physical nf. Checked on the GPU before training: labels
−0.98 … −1.00 on frames with c 15–26; the flown command equals output × g / ĉ exactly, rates untouched; ĉ 25.1–26.2 for
c 26.35. Maverick_c's trained histNet was reused (copied), so only commNet's label differs; both are epoch 100.

| `sem_cart` | Maverick (`[m, kt]`) | Maverick_c (`[c]`) | **Maverick_cn (`[c]`, thrust × c)** |
|---|---|---|---|
| commNet | epoch 50 | ckpt100, train 0.0059 | ckpt100, train 0.0059, test 0.017; regen 10 min + 97 min |
| `eval_single` per-point mean / max · time-aligned max · end | 0.39 / 0.81 · 0.99 · 0.53 m | 0.27 / 0.62 · 0.63 · 0.63 m | **0.155 / 0.28 · 0.42 · 0.25 m (ok)** |
| `eval_nominal` ok · median per-point · worst per-point · median end | 2/10 · 0.61 · 8.9 · 0.74 m | 2/10 · 0.55 · 13.2 · 1.74 m | **9/10 · 0.18 · 0.47 · 0.26 m** |
| `eval_challenged` (expert 0/10) | 3/10 · 0.67 · 8.3 · 1.38 m | 2/10 · 0.54 · 13.4 · 1.65 m | **8/10 · 0.19 · 0.54 · 0.25 m** |

- **No frame climbs away any more.** Every flight stays within 0.54 m of the path; the c 50 and c 39.3 frames
  (z to −11.5 / −9.1 with Maverick_c) now hold altitude (z min −1.9).
- The three failures are near-misses: c 50 (nominal and challenged: time-aligned max 1.05 / 1.06 m, end 0.60 m) and
  one c 28.7 challenged flight (time-aligned max 1.08 m, end 0.39 m). The c 39.3 frame passes (0.93 / 0.98 m).
- So the student's failures on overpowered frames came from the thrust scale, not from histNet: commNet can't learn a
  division by `c`; written into the label and the deploy, the whole frame range flies.

**`Maverick_cn` on circuit (15–16 Dec, cohort `p4_beta_wide`, whose rollouts were deleted 14 Dec).**
`figs/svnet_relabel.py` relabels the saved observations instead of new rollouts (would be ~69 GB): histNet labels
`c = 4·kt/m` from the stored `[m, kt]`; commNet samples get the feature vector of `Maverick_cn`'s trained histNet
(from the matching histNet sample; both files keep the same order) and the thrust label × `c/g`. `train_comm` now
uses the existing observations when a cohort has no `rollout_data`. histNet 200 epochs (32 min, test loss 18.3),
relabel 9 min, commNet 100 epochs (135 min; ckpt100, train 0.0055, test 0.014).

| circuit | Maverick (epoch 50 of 300) | **Maverick_cn (epoch 100)** |
|---|---|---|
| `eval_single` per-point mean / max · end | 0.092 / 0.19 · 0.13 m | 0.178 / 0.48 · 0.47 m (ok) |
| `eval_nominal` ok · median per-point · worst per-point · median end | 9/10 · 0.094 · 1.03 · 0.12 m | **10/10** · 0.21 · **0.52** · 0.40 m |
| `eval_challenged` (expert 0/10) | 8/10 · 0.10 · 1.02 · 0.10 m | **10/10** · 0.22 · **0.53** · 0.39 m |
| `eval_extreme` | 1/1 · 0.086 · 0.22 · 0.12 m | 1/1 · 0.145 · 0.39 · 0.40 m |

- **The frame range is fixed on circuit too**: the c 50 flight that failed (worst 1.03 m, end 0.78 m) now has worst
  0.48 m; every flight stays within 0.53 m.
- **But the stop is worse, for every frame**: `Maverick_cn` ends 0.39–0.49 m from the goal on 19 of 20 flights
  (Maverick 0.05–0.26 m), independent of `c` (c 16 to 50 alike), and its worst per-point error is that end error. A
  systematic final-stop offset, not a frame effect; 0.5 m is the success limit, so the margin is small.
- Not yet separated: epoch (100 vs Maverick's 50, which upstream kept as best of 300), histNet retrained on relabelled
  data, or the thrust label itself (sem_cart's Maverick_cn ends 0.25 m off). Next: check where the offset builds up
  (`svnet_diagnose.py`); this run's epoch-50 checkpoint was not kept (upstream deletes the ckpts after training).

**The stop offset diagnosed (16 Dec): histNet underestimates `c` in flight.** Scratch analysis of the eval flights
(`deployment_data/evals/`) and the saved observations:

- The offset is **height only**: `Maverick_cn` ends ~0.40 m above the goal on circuit (end offset xyz ≈ (0.0, 0.0,
  −0.40)), 0.24 m on sem_cart; it climbs gradually from ~2 s on a course flown at constant height (−0.70), not just at
  the stop.
- **Not a commNet bias offline**: on held-out observations its thrust error is −0.004 g mean, RMS 0.068 g (Maverick:
  −0.007 g, 0.167 g). In flight, the commanded vertical specific thrust averages −1.000 g for the expert, Maverick and
  Maverick_cn alike: a 0.4 m drift needs only ~0.0006 g.
- **Not a missing height feedback**: perturbing commNet's `pz` inputs by 0.3 m changes its thrust by 1.03 g/m
  (Maverick 0.64 g/m), in the right direction.
- **histNet in closed loop**: offline its ĉ is unbiased (mean c/ĉ 0.99–1.01 on circuit), but replayed along the
  flown trajectories (student commands in the history) **ĉ/c is 0.93–0.98** (0.88 on c 50). commNet then has to
  output less than −1 g to hold height, which it only does above the target.
- **Test: fly with ĉ × 1.06** (diagnostic env var `SVNET_CHAT_SCALE`, `svnet_eval.py --tag-suffix`):

| `eval_nominal` | ĉ × 0.94 | ĉ × 1 (default) | **ĉ × 1.06** |
|---|---|---|---|
| circuit: ok · median end height error · median end distance · worst per-point | 8/10 · −0.45 · 0.45 · 0.72 m | 10/10 · −0.39 · 0.40 · 0.52 m | **10/10 · +0.08 · 0.27 · 0.39 m** |
| sem_cart: same | — | 9/10 · −0.24 · 0.26 · 0.47 m | **10/10 · +0.07 · 0.13 · 0.32 m** |

  Cause confirmed: a ~5 % in-flight underestimate of `c` gives the 0.2–0.4 m height offset (closed-loop height
  stiffness is low). The scale was chosen on these evals, so 1.06 is a measured correction, not a validated default.
- Fix options: (1) a calibrated ĉ scale in `svnet_patches.py` (one constant; validate on a course not used to choose
  it); (2) train histNet on the histories it sees in flight (student-flown rollouts, DAgger-style), the root cause;
  (3) feed ĉ to commNet as an input and keep the label physical (removes the division but brings back learning it).

**Calibrated ĉ scale, validated on held-out seeds (16 Dec): not adopted.** The scale is a pilot key (`"c_hat_scale"`,
default 1; evals record it). Seed 1 (new starts and frames; 1.06 was chosen on seed 0), each run at 1 and 1.06:

| `Maverick_cn`, seed 1 | ĉ × 1: ok · end height · median end dist · worst time-aligned | ĉ × 1.06: same |
|---|---|---|
| circuit nominal | 10/10 · −0.43 · 0.45 · 0.76 m | 9/10 · +0.09 · 0.30 · 1.07 m |
| circuit challenged (expert 0/10) | 10/10 · −0.41 · 0.41 · 0.79 m | 9/10 · +0.08 · 0.28 · 1.25 m |
| circuit extreme | 1/1 · −0.38 · 0.41 · 0.79 m | 1/1 · −0.07 · 0.25 · 0.64 m |
| sem_cart nominal (expert 9/10) | 10/10 · −0.23 · 0.25 · 0.61 m | 10/10 · +0.09 · 0.14 · 0.59 m |
| sem_cart challenged (expert 0/10) | 9/10 · −0.20 · 0.23 · 1.05 m | 8/10 · +0.06 · 0.16 · 1.50 m |
| sem_cart extreme | 1/1 · −0.12 · 0.22 · 0.57 m | 1/1 · +0.01 · 0.15 · 0.73 m |
| **total** | **41/42** | **38/42** |

- 1.06 removes the height offset everywhere (end height within ±0.1 m) and every median end distance improves, but
  less thrust also means less horizontal acceleration: the drone falls behind the schedule in turns (circuit's
  time-aligned error 0.47 → 1.00 m on a typical flight; the failures are 1.0–1.5 m lateral at the 4 s / 7.8 s turns,
  still on the path, worst per-point 0.28–0.55 m). The in-flight ĉ error is not a constant factor, so one scale trades
  height for timing. `Maverick_cn` keeps `c_hat_scale` 1.0.
- So the fix is the root cause: histNet trained on the histories it sees in flight (student-flown rollouts,
  DAgger-style: an overlay around `rollout_generator` that flies the student and labels with the expert).

**histNet on student-flown histories, pilot `Maverick_cnd` (16 Dec, night, intellisense08, `p6_sem_cart`).** histNet's
label is the frame's `c`, which the simulator knows, so no expert relabelling is needed: `Maverick_cn` flew the
`data_beta_wide` segments (970 × 2 s, same starts and frame randomisation, seed 7; `svnet_eval.py --method
data_beta_wide --tag-suffix __dagger`) and `figs/svnet_dagger.py` turned the flights into histNet observations with
upstream's `generate_observations` (36,800 student histories added to the expert's; 2,000 held out). histNet retrained
from scratch (200 epochs, test 5.26), commNet 100 epochs on the expert rollouts with the new feature vectors (train
0.0057, test 0.0151 vs 0.0059 / 0.017), thrust × c as `Maverick_cn` (pilot `Maverick_cnd` = `Maverick_cn` + this data).

ĉ/c (mean; by c band 20–30 / 30–40 / 40+), held-out student histories: `Maverick_cn` 0.983 (0.970 / 0.944 / 0.894),
`Maverick_cnd` 1.003 (0.994 / 0.968 / 0.961). The underestimate on the histories the student produces is mostly gone.

| `sem_cart` | `Maverick_cn`: ok · end height · median end · worst time-aligned | `Maverick_cnd`: same |
| --- | --- | --- |
| single, seed 0 | 1/1 · −0.23 · 0.25 · 0.42 (pp 0.155) | 1/1 · −0.06 · 0.15 · 0.21 (pp **0.070**) |
| nominal, seed 0 | 9/10 · −0.24 · 0.26 · 1.05 | **10/10** · −0.16 · 0.19 · 0.76 |
| challenged, seed 0 | 8/10 · −0.22 · 0.25 · 1.08 | **9/10** · −0.15 · 0.18 · 1.24 |
| extreme, seed 0 | — | 1/1 · −0.19 · 0.25 · 0.39 |
| nominal, seed 1 | 10/10 · −0.23 · 0.25 · 0.61 | 10/10 · −0.07 · 0.14 · 0.65 |
| challenged, seed 1 | 9/10 · −0.20 · 0.23 · 1.05 | 8/10 · −0.13 · 0.16 · 2.27 |
| extreme, seed 1 | 1/1 · −0.12 · 0.22 · 0.57 | 1/1 · −0.12 · 0.15 · 0.58 |

- Accuracy improves everywhere: median per-point 0.09–0.15 m vs 0.16–0.19 m, median end distance 0.14–0.19 m vs
  0.23–0.26 m, and the height offset shrinks (−0.07 to −0.16 m vs −0.20 to −0.24 m).
- Success is level: 38/41 vs 37/41 on the runs both have (seed 0 better, seed 1 challenged one worse). The two
  seed-1 challenged failures stay on the path (per-point max 0.21–0.23 m) but fall behind the schedule (time-aligned
  2.0–2.3 m, end 1.05–1.20 m, still moving at 1.5 m/s): the same lag as ĉ × 1.06, under 3 m position noise. So the
  remaining failure mode is timing under noise, not height.
- On circuit (below): the recipe repeated there removes the 0.4 m stop offset.
- **In the pipeline (17 Dec):** step `student_hist` (between `observe` and `train_hist`) runs the recipe for any
  roster pilot with the pilot key `"student_hist": {"base": "Maverick_cn", "method": null, "seed": 7, "holdout": 50}`
  (`Maverick_cnd.json` has it; `method` null = the cohort's data method). It needs the base trained in the cohort
  (`--roster Maverick_cn` first), flies it with `svnet_eval.py --pilots <base> --tag-suffix __student` (reused if the
  flights exist) and calls `svnet_dagger.build`; then `--roster Maverick_cnd --from student_hist` trains on the result.
  For other pilots the step is skipped and leaves the marker chain alone, so existing cohorts stay done. Checked on
  `p4_beta_wide` with the 16 Dec flights: identical held-out file (md5), 47,600 student histories, 4 min. Galley's SV-Net
  page lists the step.

**`Maverick_cnd` on circuit (16 Dec, night, `p4_beta_wide`).** Same recipe: `Maverick_cn` flew the `data_beta_wide`
segments (1,240 × 2 s, seed 7; 1,190 for training, 50 held out), histNet retrained (200 epochs, test 17.2 vs 18.3),
commNet observations relabelled from `Maverick`'s with the new histNet (`svnet_relabel.py --part comm`, the cohort has
no rollouts), commNet 100 epochs (train 0.0053, test 0.0145 vs 0.0055 / 0.014). Pipeline flight: per-point mean
0.100 m, max 0.17 m.

| circuit | `Maverick_cn`: ok · end height · median end · worst time-aligned | `Maverick_cnd`: same |
| --- | --- | --- |
| single, seed 0 | 1/1 · −0.47 · 0.47 · 0.51 (pp 0.178) | 1/1 · −0.12 · **0.17** · 0.39 (pp **0.100**) |
| nominal, seed 0 | 10/10 · −0.39 · 0.40 · 0.78 | 10/10 · −0.14 · **0.18** · 0.82 |
| challenged, seed 0 | 10/10 · −0.39 · 0.39 · 0.80 | 9/10 · −0.13 · **0.16** · 1.29 |
| extreme, seed 0 | 1/1 · −0.39 · 0.40 · 0.40 | 1/1 · −0.02 · **0.10** · 0.49 |
| nominal, seed 1 | 10/10 · −0.43 · 0.45 · 0.76 | 10/10 · −0.12 · **0.16** · 0.51 |
| challenged, seed 1 | 10/10 · −0.41 · 0.41 · 0.79 | 10/10 · −0.09 · **0.13** · 0.61 |
| extreme, seed 1 | 1/1 · −0.38 · 0.41 · 0.79 | 1/1 · −0.03 · **0.18** · 0.63 |

- The stop offset is gone: median end distance 0.10–0.18 m (was 0.39–0.47 m; Maverick ~0.1 m), end height within
  0.15 m, median per-point 0.09–0.13 m vs 0.15–0.22 m, worst end 0.20 m.
- 42/43 vs 43/43. The one failure (challenged, seed 0) falls 1.29 m behind the schedule mid-flight under position
  noise and catches up (ends 0.09 m from the goal, per-point max 0.31 m): the timing lag again, not height.
- Offline, ĉ/c on held-out circuit student histories is 1.03 mean, 0.99 median (`Maverick_cn` 1.00 / 0.98); the 20–30
  band, where most frames lie, goes 0.96 → 1.00. The closed-loop gain is larger than the offline numbers suggest.

**Phase 6: a student per semantic course (17 Dec, intellisense08, commit after `f901e38`).** One cohort per course,
each with the full recipe: `svnet_pipeline.py --cohort p6_<course> --courses <course> --method data_beta_wide
--roster Maverick_cn --hist-epochs 200 --comm-epochs 100`, then `--roster Maverick_cnd --from student_hist`. Then
`svnet_eval.py --pilots Maverick_cn,Maverick_cnd` on seeds 0 and 1 (`eval_single`, `eval_nominal`, `eval_challenged`,
`eval_extreme`). Scripts: `~/Radiance/p6_per_course.sh`, `~/Radiance/p6_short.sh`.

- **Expert re-timing breaks short hops.** `Viper` re-times each course (`MinTimeSnap`, `kT` = 10). That makes
  `sem_gate_red_tool_chest` (8.1 m) a 1.05 s dash at 7.4 m/s (peak 11.75 m/s); the MPC fails and 0 segments are kept.
  It makes `sem_tool_box` (2.2 m) 1.75 s long, shorter than the 2 s training segments, so only 61/180 are kept.
  Upstream observe then crashes on the empty batch files (fixed in `f901e38`).
- **Fix (Suhan, 17 Dec): the expert keeps course times.** Pilot `Viper_fixed` (= `Viper` with `kT` null), used only
  for these two cohorts (`--expert Viper_fixed`). `sem_tool_box` flies its authored 3 s (0.79 m/s mean, 1.20 peak).
  The gate uses the copy `sem_gate_red_tool_chest_6s` (goal t 3 → 6 s, 1.35 m/s mean, 2.04 peak, close to `sem_cart`'s
  1.32). The original course files are unchanged. `sem_whiteboard` keeps `Viper` (re-timed to 3.5 s, 2.3 m/s mean).
- **Data kept:** `sem_whiteboard` 327 rollouts (15 GB), `sem_tool_box` 300 (14 GB), gate 600 (30 GB). Each course took
  1 h 30 – 3 h 30 for both pilots and the evals.

Success over 43 flights (single 1, nominal 10 + 10, challenged 10 + 10, extreme 1 + 1). The expert (`Viper` or
`Viper_fixed`) is 10/10 nominal and 0/10 challenged on every course:

| course | `Maverick_cn`: ok · median end · end height | `Maverick_cnd`: same | clean flight per-point (cn / cnd) |
| --- | --- | --- | --- |
| `sem_whiteboard` | 33/43 · 0.17–0.61 · −0.08…−0.19 | **36/43** · 0.20–0.38 · −0.08…−0.29 | 0.108 / **0.076** m |
| `sem_tool_box` | **40/43** · 0.09–0.21 · −0.17…+0.02 | 39/43 · 0.16–0.27 · −0.12…−0.21 | **0.096** / 0.161 m |
| `sem_gate_red_tool_chest_6s` | **28/43** · 0.13–0.29 · −0.08…−0.23 | 21/43 · **0.05–0.34** (med. ≈ 0.16) · +0.01…−0.23 | **0.127** / 0.246 m |
| (`sem_cart`, 16 Dec) | 37/41 | 38/41 | 0.155 / 0.070 m |
| (circuit, 16 Dec) | 43/43 | 42/43 | 0.178 / 0.100 m |

- **Every course flies:** median end distances are 0.05–0.38 m. The worst flights are under 3 m position noise
  (challenged): they end 0.8 m off on `sem_whiteboard` and 1.1–1.6 m off on `sem_tool_box`. No flight climbs away or
  falls.
- **`Maverick_cnd` doesn't help on the new courses.** It is better on `sem_whiteboard` (+3) and level on
  `sem_tool_box` (−1). On those two it holds 0.2–0.3 m *high* at the stop, while `Maverick_cn` holds 0.0–0.2 m high. So
  the student-history histNet adds a high bias there, the bias it removed on circuit. (Corrected 17 Dec, evening: this
  line first said *low*; the offsets in the table are course-frame z, which points down, so negative is high.)
- **Gate failures are timing, not accuracy.** `Maverick_cnd` ends closer to the goal (nominal median 0.05 m, most
  flights 0.01–0.2 m) and has lower per-point error under nominal and challenged (0.12–0.14 m vs 0.17–0.21 m). But 8/10
  nominal seed 0 and 7/10 seed 1 fail the time-aligned criterion: 1.0–1.4 m behind the schedule between 1.6 and 2.6 s,
  in the acceleration phase of the 8 m dash, before catching up. `Maverick_cn` fails the same way, less often (4/10 and
  3/10). With a 1.5 m time-aligned limit the gate counts are 39/43 (`Maverick_cn`) and 40/43 (`Maverick_cnd`); the 1 m limit
  is strict for an 8 m hop. **Corrected 23 Dec** (signed time offset at the worst error, all 43 flights): the failures
  are not all lag. `Maverick_cn` 7 early / 8 late of 15, `Maverick_cnd` 18 early / 4 late of 22.
- **Disk:** `/home` 107 GB free (93 %) after the three cohorts (~120 GB of rollouts and commNet observations).

Next (ask Suhan): whether `Maverick_cnd` stays the default recipe (it wins on circuit, `sem_cart` and `sem_whiteboard`
but loses on the two `Viper_fixed` courses); the timing errors on long hops (time-aligned limit, or more acceleration-
phase data); the per-course high stop bias of the student-history histNet (check ĉ/c on these courses); a
goal-conditioned student instead of one per course.

**18 Dec: `Maverick_cn` is the default student, and Fly to (Phase 6 end to end)** (Suhan's choice, intellisense08,
`c03db06`, `967592e`).
- **Default recipe:** `svnet_pipeline.py` now defaults to roster `Maverick_cn`, method `data_beta_wide` and 100 commNet
  epochs (the Phase 6 recipe); Galley's New cohort form starts from the same. `Maverick_cnd` stays available (pilot key
  `student_hist`, `--from student_hist`), not default: it wins on circuit, `sem_cart` and `sem_whiteboard` but loses on
  the two `Viper_fixed` hops. The upstream notebook's Maverick / data_alpha / 300 epochs must now be passed explicitly.
- **Fly to** (`figs/fly_to.py`; Galley ▸ SV-Net ▸ Fly to, job kind `flyto`): an instruction in words goes through five
  resumable stages, state in `<project root>/.fly_to/<run>/status.json`:
  1. *parse*: rule-based (Suhan, 18 Dec): command words, prepositions, articles and politeness are dropped
     ("Please fly over to the shop vacuum" → "shop vacuum"; "land in front of the drone gate" → "drone gate").
  2. *query*: the default semantic query and OWLv2 goal check on the CPU (~13–50 s); a rejected goal ends the run
     ("not in the scene").
  3. *course*: two keyframes at rest, as the splat editor's Send to course writes them: from the capture start (kept in
     the waypoint box) to the approach point, facing the object, duration max(3 s, length / 0.8 m/s), then a 2 s hover there (since 25 Dec). If the capture start
     is under 2 m from the approach point (red tool chest: 0.18 m) the farthest capture position is used instead
     (`--start auto|capture|far|x,y,z`). The course is checked with `course_tools.py preview` (`Viper_fixed`, drone sphere
     0.19 m). Since 1 Jan 2027 the route is planned around the scenery (`figs/route_plan.py`, below): up to three via points,
     so that the path flown keeps 0.30 m from the sparse points where it can. (Until then: 60 places for one via point, tried
     when the straight line passed closer than 0.15 m.)
     The run stops only if the drone sphere would touch the points (`--force` flies anyway).
     (The hand-made `sem_whiteboard` flies at 0.11 m.)
  4. *train*: `svnet_pipeline.py` with the default student and expert `Viper_fixed` (keeps course times), cohort
     `fly_<object>`.
  5. *eval*: the 43 flights of Phase 6 (Suhan, 18 Dec), `svnet_eval.py`.
  Checked on intellisense08 through Galley's queue up to the course stage: "Please fly over to the shop vacuum" → goal
  accepted (0.155), 6.78 m course in 8.47 s, closest pass 0.19 m (run `fly_shop_vacuum`, ready to train). Not yet trained
  end to end: a run needs 2–3.5 h of GPU and ~45–60 GB of disk (`/home` had 65 GB free with `p6_gate_early` running).
  Galley's Fly to page shows the stages, goal, course, scores and the clean-flight videos (checked in headless Chromium).
- **8 m hop, denser early starts** (cohort `p6_gate_early`, method `data_beta_wide_early` = data_beta_wide with the
  start density ×2 in the first 3 s, new method key `start_density` in `figs/svnet_patches.py`; Suhan, 18 Dec):
  900 rollouts kept (600 before), 45 GB, 18 Dec. `Maverick_cn` over the same 43 seeded flights, early-dense vs the
  `p6_sem_gate_red_tool_chest_6s` student: **33/43 vs 28/43** (nominal 8/10 + 9/10 vs 6/10 + 7/10, challenged 5/10 +
  8/10 vs 4/10 + 9/10, extreme 2/2 vs 1/2); time-aligned max under 1.5 m on 42/43 vs 39/43, worst 1.57 m vs 2.05 m; every
  flight ends within 0.5 m (43 vs 42), median end 0.21 m vs 0.24 m. The remaining 10 failures are timing: 8 early, 2 late
  (corrected 23 Dec, first reported as lag; ta_max 1.01–1.57 m, first above 0.5 m at 0–1.15 s), mostly under 3 m position noise. Better, not solved; one
  training run each, so part of the gap may be run-to-run spread. The old cohort's rollouts and observations (56 GB) were
  deleted (Suhan, 18 Dec); its students and eval flights are kept.

- **Start away from the training start** (21 Dec, intellisense08; `svnet_eval.py --start-offset M`: every flight starts
  exactly M m from the course start in a random horizontal direction, height and `eval_nominal`'s other perturbations
  kept; tag `<course>__eval_nominal__off<M>`). `Maverick_cn` on its own five courses (circuit, cart, whiteboard, tool box,
  8 m hop), 10 flights each per distance. The usual pass mark (time-aligned error < 1 m throughout) can't be met from 1 m
  away, so scored as *reached* = ends within 0.5 m of the goal, *rejoined* = gets within 0.3 m of where it should be
  and stays within 1 m after that:

  | Start offset | Student reached | Student rejoined | Expert MPC reached |
  | --- | --- | --- | --- |
  | ≤ 0.35 m (`eval_nominal`) | 49/50 | 46/50 | 50/50 |
  | 1.0 m | 48/50 | 43/50 | 38/50 |
  | 1.5 m | 32/50 | 27/50 | 37/50 |
  | 2.0 m | 27/50 | 18/50 | 41/50 |

  Up to 1 m the student is as good as from the training start (rejoins in ~2–4 s on the short courses, ~9 s on
  circuit); the training starts cover ±0.6 m, so 1 m is just outside. From 1.5 m it breaks down, course by course:
  cart 10/10 and 7/10 at 1.5 / 2 m, circuit 9/10 and 7/10 (but only 6 and 3 rejoin; one 2 m flight leaves the room),
  8 m hop 7/10 and 6/10, tool box 5/10 and 6/10, whiteboard 1/10 and 1/10. The expert (full state, no camera) also
  misses some: its MPC tracks the nearest path point within ±1 s of the clock (`get_ydes`), so it can lock on 1 s late and never catch up
  (30 Dec: all 34 misses still closing on the goal at the end, 33 of them 1.0 s behind; 15/18 of the student's at 1.5 m also still closing). So: a start within ~1 m of the training start is fine;
  further away needs a new course and student (Fly to's `--start`), or a goal-conditioned student.

- **Several goals, one loop** (21 Dec, intellisense08, commit `dff3880`): Fly to takes several goals in the order
  spoken, each flown past at the approach distance or stopped at (`--stop`, `--pause`, `--return`; Galley's form has a
  fly past / stop choice per goal). Run `fly_loop3`: "fly past the toy helicopter, stop at the garden cart, then fly to
  the red tool chest" (goal checks 0.221, 0.111, 0.234, all accepted); course 13.5 m in 17.84 s from the capture start,
  a via point per hop, 1 s at rest at the cart, ends at the red tool chest ~0.1 m from the start; closest pass 0.055 m
  (below the 0.15 m mark; FiGS has no collisions). `Maverick_cn` with `Viper_fixed`, 1,780 rollouts (71,040 samples),
  data + observations 2 h, commNet ~3 h, 43 flights:

  | | Student `Maverick_cn` | Expert MPC |
  | --- | --- | --- |
  | Usual pass (time-aligned < 1 m, end < 0.5 m) | **0/43** | 19/43 (0/20 under 3 m position noise) |
  | Ends within 0.5 m of the red tool chest | **41/43** (median 0.25 m) | 21/43 |
  | Path error (nearest point on the course), median / worst max | 0.31 / 0.65 m | — |
  | Within 0.5 m of the toy helicopter / garden cart / red tool chest | **43 / 43 / 42** of 43 (median closest 0.20 / 0.12 / 0.12 m) | — |

  **Corrected 23 Dec** (this entry first blamed schedule lag; the error has no sign and I read it as "behind"): the
  student flies the right path (median flight 99 % of points within 0.3 m of the course) but **cuts the cart stop short
  and is then early**. Within 0.5 m of the cart it moves slower than 0.15 m/s for a median 0.25 s, against 1.9 s on the
  course; only 2/43 flights do so for ≥ 1 s. It leaves the cart ~1.5 s early and passes the last via point a median
  1.75 s early (41/43 flights > 0.3 s early), hence the ~2 m time-aligned error. The other two flights stay too long: one
  leaves 2 s late and runs out of time 1.2 m short, one never leaves the cart. Likely cause (not tested): the student
  has no clock and no goal input, so nothing tells it how long to wait. The fly-past works; **a timed stop does not**.
  The red tool chest's 42/43 "within 0.5 m" is no evidence, because the course starts 0.15 m from it; the 41/43 at the
  end of the flight is (since 23 Dec goals are counted in order, which removes this).
- **One student per leg, with a sequencer** (Suhan, 23 Dec): a Fly to run with a stop splits its course at the stops
  (`split_legs`; cohorts `<name>_leg1`, `_leg2`, ...). Each leg starts at rest and ends with a 2 s hover, so its student
  also learns to hold there. `figs/svnet_sequence.py` flies the students in turn: the pause starts when the measured
  speed (0.5 s mean) is below 0.2 m/s in the last 40 % of the leg, restarts if the drone moves again, and after
  `--pause` s the next student takes over with the sensor history of the pause. If the drone never settles, it hands
  over 3 s after the planned end of the pause and the flight counts as a timeout. It needs velocity and a clock only, no position.
  A flight succeeds when every leg stays within 1 m of its own schedule (clock restarted at the handover), every stop
  is held and it ends within 0.5 m of the goal. So this mark does not penalise leaving a stop early or late, unlike the
  one-student loop's 0/43; compare the two on goals, stops and ends. Run `fly_loop3_legs`: same goals and course.
  `fly_loop3`'s rollouts and observations (62 GB) were deleted (Suhan, 23 Dec); its student and flights are kept.
  **Result (24 Dec, intellisense08), 43 flights, `Maverick_cn` per leg, against `fly_loop3`'s one student:**

  | | One student | One per leg + sequencer |
  | --- | --- | --- |
  | Within 0.5 m of helicopter / cart / tool chest (in order) | 43 / 43 / 41 | 43 / 43 / **43** |
  | Final distance, median / worst | 0.25 m / never leaves the cart (1 flight) | 0.24 / **0.35 m** |
  | Time slow at the cart (< 0.15 m/s, median) | 0.25 s | 0.60 s |
  | Time within 0.5 m of the cart (median) | 2.2 s | 5.2 s |
  | Largest distance from the path, median / worst | **0.31 / 0.65 m** | 0.57 / 1.02 m |
  | Success (the marks differ, not comparable) | 0/43 | 10/43 |

  So the drone now waits at the cart and always completes the loop, but it does not hover still: on 24/43 flights the
  mean speed stays around 0.3 m/s and the handover comes from the time limit (41/43 are still within 0.5 m of the stop then). The
  other failures are the 1 m schedule mark (leg 1 on 17 flights, leg 2 on 8). Path tracking is looser than the single
  student's, wider than the course's smallest gap (0.055 m); FiGS has no collisions, so contact is not measured.
  **Steadier hover (Suhan, 24 Dec): the thrust gain is measured in flight, no retraining.** The drift was histNet's `ĉ`: at the
  stop it reads ~9 % low on overpowered frames (c ≥ 35), so they climb up to ~0.6 m and sink back. Fresh seed 2, nominal, 10 flights:

  | Thrust gain used | ok | settled at the stop |
  | --- | --- | --- |
  | histNet's `ĉ` | 4/10 | 6/10 |
  | the frame's true `c` (diagnostic) | 10/10 | 10/10 |
  | **velocity estimate + `ĉ`** | 9/10 (challenged 9/10) | 10/10 (challenged 10/10) |

  The students could already hover, so a longer hold in training was not needed. `svnet_patches.VelocityC` measures
  c = (Δvz − gΔt) / Σ(nf·R33·Δt) over the last 2 s from velocity, attitude and the flown command, and averages it with
  `ĉ` by inverse variance (at the stop within ~3 % of the true `c`, ~1 % for c > 15). It takes sim's lack of drag for granted; on a real
  drone drag and battery sag go into the estimate. Default for every `Maverick_cn` / `_cnd` flight since
  24 Dec (below); `--c-est histnet` or `SVNET_C_EST=histnet` gives the old way.
  **The standard 43 flights again, same two students:** 35/43 (was 10/43): single 1/1, nominal 18/20, challenged 16/20,
  extreme 0/2. Stop settled 41/43 (was 19), ends 0.13 m median / 0.19 m worst (0.24 / 0.35), largest distance from the
  path 0.27 m median / 0.66 m worst (0.57 / 1.02), 97 % of points within 0.3 m (75 %). Failures: leg 1 beyond the 1 m
  schedule mark on 6 (1.05–1.60 m), and both extreme flights time out at the stop (no settling by the speed rule; they end
  within 0.2 m). histNet-only scores: `.svnet_pipeline_state/fly_loop3_legs/evals_histnet_c.json`.
  **The same estimate on the single-course students (24 Dec, `Maverick_cn`, no retraining, the same frames and starts;
  `svnet_eval.py --c-est velocity`, tags `..._velc`):**

  | Student (43 flights) | ok, histNet → velocity | turned ok / lost | median end | above the goal at the end (median) |
  | --- | --- | --- | --- | --- |
  | `sem_tool_box` | 40 → 40 | 1 / 1 | 0.12 → 0.08 m | 0.04 → −0.02 m |
  | 8 m gate hop | 28 → 32 | 4 / 0 | 0.24 → 0.11 m | 0.18 → −0.04 m |
  | 8 m gate hop, `p6_gate_early` | 33 → 38 | 5 / 0 | 0.21 → 0.10 m | 0.20 → −0.05 m |
  | `sem_whiteboard` | **33 → 28** | 3 / 8 | **0.29 → 0.47 m** | 0.17 → −0.16 m |
  | `sem_cart` (42: one old flight has no score) | 38 → 40 | 3 / 1 | 0.25 → 0.14 m | 0.23 → 0.05 m |
  | circuit | 43 → 42 | 0 / 1 | 0.41 → 0.12 m | 0.40 → 0.03 m |
  | all | 215 → 220 of 257 | 16 / 11 | | |

  More accurate on five of six, but the total pass count barely moves (16 gained, 11 lost: within chance). The whiteboard is
  worse although the estimate is right there (it recovers the true `c` from the logged states): its student is ~0.43 m short, still
  moving at ~0.4 m/s towards the goal when the 3.5 s course ends, and 0.16 m low. Presumably `ĉ`'s error partly hid this (untested).
  **Adopted as the default (Suhan, 24 Dec)** (`svnet_patches.C_EST`): `svnet_eval.py`, the pipeline's deploy and in-loop
  flights, Fly to and the `student_hist` flights. Training labels and losses are unchanged. Scores without
  `c_est: velocity` in `evals.json`, i.e. every earlier table in this section, were flown with histNet's `ĉ`. Checked: 10 flights
  without the option repeat the `_velc` ones exactly.
  **The whiteboard student stops short; it is not late (25 Dec, intellisense08).** Flights continued 2.5 s past the end of the
  course, same frames and starts (the first 3.5 s repeat the recorded nominal ends within 0.12 m), `Maverick_cn`, distance from the goal, median:

  | Student | Course end | +0.5 s | +1 s | +2 s | +2.5 s | worst at +2.5 s |
  | --- | --- | --- | --- | --- | --- | --- |
  | `sem_whiteboard`, 43 flights | 0.48 m | 0.38 | 0.43 | 0.68 | **0.89 m** | 1.57 m |
  | same, histNet's `ĉ` | 0.30 | 0.24 | 0.39 | 0.70 | 0.90 | 1.51 |
  | `sem_tool_box`, 20 nominal | 0.06 | 0.08 | 0.16 | 0.22 | 0.20 | 0.26 |
  | 8 m gate hop (`p6_gate_early`), 20 nominal | 0.11 | 0.14 | 0.17 | 0.22 | 0.22 | 0.29 |
  | `fly_loop3_legs_leg2` (trained with a 2 s hover), 20 nominal | 0.17 | 0.18 | 0.16 | 0.14 | 0.13 | 0.25 |

  It is on schedule for the first 75 % of the way (median within 0.1 s), stops ~0.36 m short and then drifts away with either `ĉ`. So more time does not
  help: the student has to be retrained. The others stay within 0.3 m even without a hover in training, but only the leg
  trained with one gets closer with time. The whiteboard is the only one of the four trained on `Viper`'s re-timed course (8.2 m in 3.5 s,
  2.3 m/s; the file says 10.1 s), the likely cause (untested: the view there differs too).
  **Retrained at the file's own speed with a 2 s hover: it stops at the goal and stays there (25 Dec, intellisense08).** Cohort
  `p6_whiteboard_hold`, course `sem_whiteboard_hold` (`sem_whiteboard` + a `goal_hold` keyframe; 12.1 s, top speed 1.5 m/s), `Viper_fixed`,
  `Maverick_cn`, 1,210 rollouts, 100 epochs; whole run 3 h 32 min with the 43 flights (training 2.5 h), 41 GB. 43 flights each, velocity `ĉ`:

  | | Old (`p6_sem_whiteboard`, 3.5 s) | New (`p6_whiteboard_hold`, 12.1 s) |
  | --- | --- | --- |
  | Ends within 0.5 m / 0.2 m of the goal | 29 / 3 of 43 | **43 / 43 of 43** |
  | End distance, median / worst | 0.47 / 0.71 m | **0.04 / 0.15 m** |
  | 2.5 s past the course end, 20 nominal flights, median / worst | 0.89 / 1.19 m | **0.03 / 0.06 m** |
  | Largest distance from the path, median / worst (starts are up to 0.55 m off) | 0.32 / 0.73 m | 0.23 / 0.55 m |
  | Usual pass (also within 1 m of the schedule) | 28/43 | 25/43 |

  All 18 failures of the usual pass are the schedule mark alone: the student flies 0.7–1.3 s **ahead** halfway (worst at 4.3–4.8 s), then
  stops at the goal. The two pass counts are on courses of different length and speed, so compare the ends. Speed and hover changed
  together, so which one helped is unknown. The course passes 0.103 m from the scenery (target 0.15 m), and FiGS has no collisions,
  so these flights don't show whether the off-path ones would clear it. 
  **Every single-goal Fly to course now ends with a 2 s hover (Suhan, 25 Dec):** `fly_to.py` adds a `goal_hold` keyframe
  (`add_hold`, `END_HOLD`), as the legs of runs with a stop already had. Checked on "go to the whiteboard" to the course stage: 8.15 m
  in 10.19 s + 2 s, min gap 0.19 m, no input violations; first student on such a course: `fly_purple_foam_mat`, below. Runs whose course was
  made before this (`fly_shop_vacuum`) keep it until `--redo course`. Several-goal runs without a stop still end on arrival.
  **Fly to refuses what it cannot honour (30 Dec, intellisense08):** exclusions ("not", "avoid", "anything but"), relations between
  objects ("next to", "left of", "between"), picks ("the second", "the largest") and distances are refused with the reason, in the CLI and on
  the page (`parse_problem`); before, the words were dropped or split into extra goals. It also stops (state `failed`) when the VLM judge or the OWLv2
  features are missing, instead of training on a weaker check (`--allow-unjudged` goes on). Approach points now have clearance
  and a view of the object (SEMANTICS.md §40).
  **First student on a moved approach point (30 Dec, intellisense08, `f150a4e`):** "fly to the purple foam mat" (run `fly_purple_foam_mat`, 4.35 m in 5.4 s + the 2 s hover, top speed 1.6 m/s,
  739 rollouts, 100 epochs): **35/43** (nominal 17/20, challenged 15/20), and all 43 end 0.10–0.29 m from the goal and hold there. The 8 failures are timing alone, 0.65–1.25 s ahead of
  schedule at ~3 s. No flight touches the scenery: smallest gap 0.11 m in the first second, 0.22 m after it. Whole run 2 h 11 min (training 1.5 h), 27 GB. With the old point no route cleared
  the scenery. The mat is only partly in the final image (table leg, bottom of the frame): `docs/SEMANTIC_PIPELINE_CRITIQUE.md`; since
  31 Dec approach points keep the object in the drone's image, from up to 2.5 m away (SEMANTICS.md §40), and the page shows how much of it is in view. The mat's point is now another one, so `--redo query` on this run would need a new student.
  **Second mat student, at the point with the mat in view (31 Dec, intellisense08, `62adcf6`):** run `fly_purple_foam_mat_view`, 7.80 m in 9.75 s + the 2 s hover, top speed 1.5 m/s, 1,180 rollouts, 100 epochs:
  **30/43** (nominal 17/20, challenged 11/20, extreme 1/2), all 43 end 0.04–0.10 m from the goal **with at least half of the mat in the image** (0 of 43 before). All 13 failures are timing (6 early, 7 late); fewer passes than
  the first student's 35, but within chance (p = 0.30) and only under the 3 m position noise. Smallest gap 0.10 m near the start, 0.19 m after the first second. Comparison: `docs/SEMANTIC_PIPELINE_CRITIQUE.md`.
  **It took 6 h 36 min and 44 GB**: commNet 4 h 57 min, of which about 4 h re-read the 28 GB of observations from the hard disk (`p6_whiteboard_hold`, same size: 1 h 58 min). Cause and fix: next entry.
  **Slow training found and fixed (31 Dec, intellisense08; full write-up: `docs/SVNET_TRAINING_DATA.md`):** commNet epochs 2 to 46 of that run took about 300 s each, from epoch 48 on 67 s (`live_Maverick_cn_commNet.jsonl`). Training reads all observations from
  files every epoch and relies on Linux keeping them in memory. The first mat student's 17.8 GB, read 100 times the day before, was still held there, so the new 28.5 GB did not fit and was partly pushed out before each
  file came round again: 1.1 TB read from the hard disk. Replayed at full size with the real files: 26.5, 20.2, 6.7 and 18.6 GB re-read in four passes while the old data did not move; after dropping the old data from
  memory a pass takes 4 s and reads nothing. A replay at 1/40 size under a memory limit did not show it. A run after a reboot, or after the previous cohort's files were deleted, starts with that memory free.
  **Fix:** upstream stores each training image as normalised float32, 4 bytes per 8-bit value. `svnet_patches.pack_images` stores the 8-bit values and `generate_dataset` looks the same floats up again. Lossless: all 47,200 images
  of that cohort come back bit for bit (one that would not is left as float), and 3 commNet epochs on 1,200 of them give identical losses and weights. Observations 28.5 → **7.2 GB**, epoch 68 → 63 s with everything
  in memory. Under the same pressure (old data and rollouts still in memory) the 8-bit files are read from disk once and then never again. Older float files still load; code that reads them must use `svnet_patches.generate_dataset` (upstream's stops with a type error). First full training run (31 Dec, evening, same course): commNet step 1 h 56 min instead of 5 h 12 min, a steady 62–63 s per epoch.
  The preflight estimate now counts the observations and a PNG ratio of 1.8 (measured 1.8 to 2.5; 2.8 before): that run would need about 25 GB instead of 44. Tests: `figs/tests/` (kitchen environment).
  **Six older cohorts converted (31 Dec, `figs/svnet_shrink.py`):** `p4_beta_wide`, `p6_sem_tool_box`, `p6_sem_whiteboard`, `p6_whiteboard_hold` and both mat cohorts, 115 files, 135.7 → **34.1 GB**, `/home` 123 GB free. Each original was replaced only after its
  copy, read back from the disk, matched it bit for bit; all 115 also match a stored fingerprint, observations made again from the rollouts are the same (7 of 8 students; `p4_beta_wide` has no rollouts), and all 8 saved networks still give their logged test loss.
  **Seen on the way, not changed:** the network that flies is the best of the in-loop evaluations, epoch 50 for both mat students and `p4_beta_wide`, not the last epoch; and `feature_vector` is made with histNet's dropout on, off in flight (tested, next entry).
  **Noise-free histNet input: no gain (31 Dec, intellisense08; `docs/SVNET_TRAINING_DATA.md` §10):** pilot `Maverick_cnq` (`"observe_dropout": false`, observations made with dropout off, as in flight), cohort `p6_mat_quiet`, same rollouts and histNet as
  `fly_purple_foam_mat_view`: **29/43 vs 30/43** by the usual pass, 89 vs 92 of 127 with four more seeds (paired p = 0.75), all failures timing; one training per version. Reason: `Maverick_cn` and `Maverick_cnd` ignore `feature_vector` (another sample's vector changes
  the test error by −1 to +2 % on 7 students; `Maverick`, which predicts thrust directly, 11.3 → 19.6), because the deploy already scales the thrust by ĉ. The default stays `Maverick_cn`.
  **Why flights run early or late (1 Jan 2027, intellisense08; `figs/svnet_timing.py --cohort <c>`, CPU, saved flights only):** measured on the 254 flights of the two mat students
  (`Maverick_cn`, `Maverick_cnq`, same 127 starts), then on the seven other `Maverick_cn` sets of 43 flights with velocity `ĉ`. "Lead" is the course time minus the flight time at the same place (+ = early).
  - **The time error is set in the first half metre and then stays.** 1 s of lead at 12 % of the way is 1.00–1.02 s at 80 % on the mat, 0.96–1.07 on four other sets, 1.22 on circuit; only the shortest (tool box, 0.75) and
    the fastest course (whiteboard, 1.41) differ more. Early and late flights pass each place at almost the same speed (within 0.1 m/s): the student flies the right speed for the place, not for the time.
  - **Nothing corrects it, not even the teacher.** The student has no clock among its inputs. The expert that makes the training data does not follow the clock either: it takes the course state nearest to the drone's own, within ±1 s of the
    clock (`get_ydes`), and continues from there. On the 60 nominal mat starts it keeps its own lead too (1.01 s per s, spread 0.41 s) and passes 54; the students pass 49 and 52. On the whiteboard + hover course both pass 15 of 20.
  - **What sets it: mostly the tilt at the start.** Every flight starts with a random attitude error (up to ±11° per axis in `eval_nominal`, ±23° in `eval_challenged`). 10° of forward tilt makes the flight 0.43 s (`Maverick_cn`) or
    0.32 s (`Maverick_cnq`) earlier. The attitude error alone explains 45 % and 41 % of the variance, all start errors together 60 % and 65 %; start position or speed along the path alone explain nothing. The starts are drawn at random, so this is cause, not
    coincidence. With a tilt within 6° of level both mat students pass 43 of 51 (84 %) instead of 92 and 89 of 127 (72 %, 70 %). The students level out more slowly than the teacher: after 0.5 s a forward-tilted start has them at 0.56–0.59 m/s, the teacher at 0.38.
  - **Each student also has its own constant offset:** +0.02 s (`Maverick_cn`) and +0.38 s (`Maverick_cnq`) on the mat, +0.26 s on the old mat point, +0.61 s on whiteboard + hover. So the noise-free student fails early (36 of 38) and the other both ways
    (15 early, 20 late); its spread is smaller (0.48 against 0.60 s, p < 0.001). One training per version, so whether the noise causes this is open.
  - **Gentle starts make it worse.** Courses doing 0.4–0.7 m/s after 1 s have a spread of 0.33–0.60 s; those doing 1.1–2.9 m/s have 0.16–0.40 s (rank correlation −0.78 over the 9 sets, which differ in other ways too). The mat course allows 0.67 s before the 1 m mark is broken.
  - **It is a wrong time, not a wrong place.** With the one constant time shift that suits each flight, every one of the 555 flights stays within 1 m of the course (mat: worst 0.60 m, median 0.3 m), and all 254 mat flights end within 0.26 m of the goal. All 115 schedule failures
    disappear; 19 flights still miss the goal by more than 0.5 m, 14 of them on the old whiteboard course.
  - **What it means:** for "fly to X" the usual pass mostly measures the start tilt against a clock that neither student nor teacher follows. If arrival time matters, the options are a level start, a brisker launch in the course, or a clock for both the expert and
    commNet (new rollouts and training). A timed stop already has its clock in the sequencer. Next entry: the own-clock pass is now part of the score.
  **Own-clock pass next to the usual one (Suhan, 1 Jan 2027):** `svnet_eval.py`, `svnet_sequence.py`, Fly to and its Galley page now give both. The usual pass (`ok`) is unchanged and stays the main figure, so older numbers compare. The own-clock pass
  (`ok_own`) is the same rule after the one constant time shift (up to 3 s) that suits the flight best; with a stop, each leg has its own shift. It forgives an early or late flight, not a wrong path, a wrong end or a stop cut short. `lead_s` is that shift
  (+ = early). 43 flights each, `Maverick_cn` with velocity `ĉ`:

  | Course | On schedule | Own clock |
  | --- | --- | --- |
  | mat, old point / new point | 35 / 30 | 43 / 43 |
  | mat, new point, `Maverick_cnq` | 29 | 43 |
  | whiteboard + hover | 25 | 43 |
  | 8 m gate hop (`p6_gate_early`) | 38 | 43 |
  | circuit | 42 | 43 |
  | cart | 41 | 41 |
  | tool box | 40 | 40 |
  | whiteboard (old, 3.5 s) | 28 | 29 |
  | loop with a stop, one student (`fly_loop3`, cuts the stop short) | 0 | **2** |
  | loop with a stop, one student per leg (`fly_loop3_legs`) | 35 | 41 |

  So it still tells a cut stop and a missed goal from a late flight, but it no longer separates the students on the five courses at 43: compare those by end distance and `own_ta_max`. All 12 cohorts' stored scores were extended from the saved trajectories
  (`svnet_eval.py --rescore`, CPU, 14 s): 9,489 flights, every earlier field unchanged, and each flight's recomputed error had to match the stored one first. The four finished Fly to runs show both counts too (checked in Chrome).
  **The score does not see contacts, and the cart course redone (Suhan, 1 Jan 2027, intellisense08, `f8e4517`).** FiGS has no collisions and neither pass looks at the scenery, so the saved flights were measured against the sparse points (5th-nearest point
  minus the 0.19 m sphere, as in the course check; < 0 = contact). 43 flights each, `Maverick_cn`:

  | Course | Its own smallest gap | Flights that touch | Usual pass | Pass without contact |
  | --- | --- | --- | --- | --- |
  | cart, old (`sem_cart`) | −0.06 m | **43** | 41 | **0** |
  | circuit | −0.02 m | 43 | 42 | 0 |
  | loop, one student per leg | +0.05 m | 7 | 35 | 31 |
  | whiteboard, old | +0.10 m | 4 | 28 | 25 |
  | loop, one student | +0.05 m | 1 | 0 | 0 |
  | both mat points, whiteboard + hover, gate hop, tool box | +0.10 to +0.28 m | 0 | 25 to 40 | same |
  | **cart, new (`fly_cart`)** | **+0.27 m** | **0** | **43** | **43** |

  On the cart it is clear (45 points inside the sphere at the worst moment), on the circuit weak (5 points). The sphere overstates a flat drone, and plain walls and floors have few sparse points, so this is an indication in both directions, not proof.
  The old cart course was drawn before routes were checked for clearance.
  - **New course:** Fly to, "fly to the cart" (goal check 0.238, accepted): capture start → a via point → [−1.058, −2.985, −0.973], 4.26 m in 5.33 s + the 2 s hover, top speed 1.3 m/s. The end point is 1.88 m from the cart, with 0.29 m of clearance and 70 % of the cart in view.
    It was **set by hand** in the run's `status.json`: the search gave [−1.058, −5.743, −0.973] with 0.15 m and 67 %. The better point is in the search's own grid but misses its 0.30 m rule (`2 × min_gap`) by 9 mm, and the next rule takes the nearest point with 0.15 m.
    **Fixed the same day:** the search now wants 0.25 m before a point may stay and gives way in 5 cm steps; the same instruction finds this point by itself (within 1 mm), and 46 → 5 of 215 goals end with less than 0.25 m (`SEMANTIC_PIPELINE_CRITIQUE.md`).
    Routes did not get clearer with it: 68 of 215 have less than 0.15 m somewhere on the way, though a clearer way exists for each.
  - **Flights:** 43/43 on schedule and 43/43 on their own clock, end 0.15 m from the goal (median; worst 0.17 m), smallest gap 0.09 m (at 0.4 s, 5 flights under 0.15 m), no contact. The cart is at least 78 % in view at every end, checked on the clean flight's last frame too.
    They run 0.3 s late to 0.7 s early (median 0.1 s early) and stop about 0.1 m short of the goal, always on the same side. The expert passes 20/43 (0 of 22 in the challenged and extreme evaluations).
  - **Not a like-for-like comparison:** the new course is a third as long (4.3 vs 12.8 m) and ends in a hover, so 43 vs 41 says nothing about the student. The gain is that passing flights no longer go through objects. One training.
  - **Cost:** 2 h 2 min (histNet 19 min, commNet 65 min for 100 epochs, 29,600 samples), 14 GB; `/home` has 102 GB free. Log `~/Radiance/flyto_cart.log`.
  **Contacts next to every score (Suhan, 1 Jan 2027):** `figs/svnet_contact.py` measures each flight as above and stores `gap_min_m` (smallest gap), `gap_t` (when, s after the start) and `touch` (gap below 0). `svnet_eval.py` and `svnet_sequence.py` call it on
  every flight; the evaluation table has the columns "touch" and "gap", and Fly to shows a "touch scenery" row under both passes, the number of passes without contact, and a "touch" column in the run list. **Both passes are unchanged**: a contact changes neither.
  - **Stored scores extended** (`--rescore`, CPU, under 2 min for all): 9,575 flights in 13 cohorts, every earlier field unchanged. 2,116 flights touch the scenery, 712 of them had passed on schedule: old cart course 380, circuit 250, old whiteboard 43, 8 m gate hop 34 (all in the student-flown histNet data of `p6_sem_gate_red_tool_chest_6s`, none in its evaluations), others 5.
    These totals include the experts, every trial evaluation and the student-flown training data, so use the 43-flight table above to compare courses.
  - **The count is fragile where a course is tight.** On the loop with one student per leg, two of the 7 touching flights overlap by less than 0.05 mm, and 239 of the 9,575 flights are within 1 cm of zero. Read the gap with it.
  - A scene without sparse points gets no contact fields ("-" in the table, no row on the page), rather than a "0 touch" nobody measured. One live flight with each script gave its stored score exactly, contacts included.
  **Routes planned around the scenery (Suhan, 1 Jan 2027; `figs/route_plan.py`, CPU, ~4 s per route, about a minute for three goals):** on the 215 right goals the route has less than 0.15 m somewhere on **3 instead of 68**, less than 0.25 m on 71 instead of 160, at the same length
  (median 8.4 m); turning and acceleration stay within what students have flown (1.3 rad/s, 2.3 m/s²). `fly_loop3_legs` would go from 0.055 m to 0.204 m, 3 m longer. Method, checks and the contact estimate: SEMANTIC_PIPELINE_CRITIQUE.md, "Clear routes". Run records: `course_summary.vias` (one goal) and
  `hops[].vias` (several) replace `hops[].via`; the page shows both. "fly to the cart" end to end up to the course: one via point, 0.271 m, as the hand-set course. 
  **First student on a planned route (2 Jan 2027, `fly_swivel_chair`, "fly to the swivel chair", backroom; default recipe, log `~/Radiance/flyto_swivel_chair.log`):** three via points, 7.45 m in 11.3 s, smallest gap 0.219 m. 3 h 11 min (rollouts 33 min, observations 8, histNet 29, commNet 1 h 42 min, 43 flights 7 min), 23 GB.

  | 43 flights | On schedule | Own clock | Touch | Course gap / smallest flown | Ends within |
  | --- | --- | --- | --- | --- | --- |
  | **`fly_swivel_chair`** (3 via points) | **42** | **43** | **0** | 0.22 / 0.08 m | 0.26 m |
  | `fly_cart` (1) | 43 | 43 | 0 | 0.27 / 0.09 m | 0.17 m |
  | `fly_purple_foam_mat_view` (1) | 30 | 43 | 0 | 0.27 / 0.10 m | 0.10 m |
  | `p6_whiteboard_hold` (1) | 25 | 43 | 0 | 0.10 / 0.05 m | 0.15 m |

  - The one miss is an `eval_extreme` flight that starts 0.51 m off: 0.7 s late, right path, ends 0.10 m from the goal. All 40 nominal and challenged flights pass.
  - **The turns between the via points are followed well**: at most 0.21 m off the route there; the largest distances (0.58 m) are the random starts.
  - **It holds still less well than the last three students**: it stops 0.15 m from the goal, creeps on to 0.22 m (median) during the 2 s hover, past the goal in the direction of flight. Flown 5 s past the end (`docs/portfolio/svnet_student/fly_past_end.py fly_swivel_chair <dir> 5`, 20 nominal flights) it settles: median 0.26 m, never above 0.30 m, smallest gap 0.25 m. The mat student stays at 0.07–0.08 m. One training, cause not looked into.
  - New tool: `figs/svnet_route.py <cohort> [--solid]` (CPU, seconds): distance to the course and clearance lost per flight and per leg, for the stored flights. Against the splat's solid Gaussians no flight goes below 0 either (smallest 0.04 m).
  **Route bug fixed (31 Dec):** single-goal routes were chosen without the 2 s hover, which reshapes the path before it; on 97 goals 12 routes met the scenery once it was added, 1 when it is included in the check. It is also the first student trained on a Fly to course with the hover.
  **Colour check, on in Fly to only (Suhan, 30 Dec):** "blue cup" in flightroom (its cup is red) ends as `not_found` with the reason, also as the second of
  two goals; `--no-judge-colour` accepts it. It wrongly rejects about 1 in 16 right colour phrases (3 of 48): leave the colour out then. The page shows
  the colour's score and the reason (checked in headless Chrome).
  **Bug found on the first scoring (0/43, 1/43 at the tool chest):** `q` and `−q` are the same attitude; the simulator keeps
  the sign continuous, and leg 2 began with the opposite sign to its student's training on all 43 flights.
  The sequencer now gives each student the attitude in its own training sign (test in `test_sequence.py`); same students
  re-flown, no retraining (`~/Radiance/fly_loop3_legs_refly.sh`). A real drone's estimator needs the same convention.
  Its rollouts and observations (73 GB) and `p6_gate_early`'s (63 GB) were deleted (Suhan, 24 Dec); students, flights and scores are kept.
  **Storage** (23 Dec): depth renders dropped (`svnet_patches`) and lossless PNG rgb (`use_compress`, now default):
  rollouts 22 GB for 1,780 rollouts (12.4 MB each, ~3.7× smaller than before); commNet observations unchanged (40 GB).

Next, in order:

1. ~~Coverage pilot~~ and ~~`data_beta`-sized wide cohort~~ **done**: the student flies circuit.
2. ~~Robustness of this student~~ **done 14 Dec** (above): robust on circuit to starts and sensor noise
   (9/10 nominal, 8/10 challenged, 1/1 extreme; the expert 0/10 under challenged); fails on overpowered
   frames (histNet) and on every other course (no goal input).
3. **Phase 6**: first student on a semantic course (`p6_sem_cart`, 15 Dec, above). With histNet predicting `c` and
   thrust × c (`Maverick_cn`) it flies `sem_cart`: 9/10 nominal, 8/10 challenged, 0.155 m on a clean flight.
   Next: `Maverick_cn` as the default student for new cohorts (re-check on circuit), a student per semantic course
   (no goal input), then dynamic and multi-goal tests.
4. ~~Make histNet learn m/kt~~: not observable with rate commands; histNet predicts `c` (`Maverick_c`) and commNet
   predicts thrust × c (`Maverick_cn`), above.
5. Storage: the cohort is 85 GB and `/home` is 94 % full. The depth-dropping overlay patch and `use_compress`
   would cut it; deleting cohorts (`robustness` 95 GB, this one's rollouts) needs Suhan's OK.

**Gaussian splat in the course editor (4 Oct).** Course ▸ Show ▸ *Splat* draws the trained splat —
what the drone's camera sees in FiGS — in the 3D view instead of the SfM points (Points can be
turned back on over it).

- **Export:** the first time, `course_tools.py splat` (kitchen env, CPU, through `figs_env.sh` like
  the other editor tools; not in the GPU queue) loads the active run's `step-*.ckpt` with torch
  and writes the 32-byte-per-Gaussian `.splat` format (position, scale, RGBA from SH degree 0,
  rotation). It keeps Gaussians with opacity ≥ 0.05, most visible first (volume × opacity), at
  most 1 M (about 32 MB).
- **Cache:** the file is kept in `<data_dir>/splats/<scene>/` and keyed by run, checkpoint name and
  mtime, so a retrain or a promote exports again. Endpoints: `POST /api/scenes/{scene}/splat` (export
  if needed, returns counts) and `GET /api/scenes/{scene}/splat/{file}`.
- **Frame:** the checkpoint is in transforms.json's frame because `figs_pipeline.py` trains with
  orientation/center `none` and no auto-scale. This is also the frame FiGS renders in (`GSplat.Tw2g`).
  drei's `<Splat>` loader flips (x, y, z) → (x, −y, −z) itself, which is exactly splat → course.
- **Checked** in the cloud copy with a synthetic checkpoint: blobs placed at two keyframes' splat
  positions land on those keyframes; axis-aligned and 45°-rotated needles point the right way.
  The checkpoint parameter names are read for nerfstudio ≥ 1.0 (`gauss_params.*`) and older (`_model.*`).
- **Keyboard flying (5 Oct):** in the course 3D view, the arrows fly level (forward/back,
  sideways) and PgUp/PgDn or E/Q go up/down. Ctrl+arrows look around in place, +/− move toward or
  away from the orbit centre, Shift is 3× faster, F centres on the selected keyframe or goal, and
  Home restores the default view. Motion eases in and out, and its speed scales with the distance to
  the orbit centre; Course ▸ Show ▸ *Key speed* multiplies it (remembered). Keys act only while the
  course document is active and no text field has focus.
- **Semantic embeddings** are planned phase by phase in `docs/SEMANTICS_PLAN.md`; status and measured numbers in `docs/SEMANTICS.md` (Phase 0, environment and pose check, built 5 Oct). The splat editor below is that plan's Phase 3.
- **Next, a splat editor for semantic goals:** a separate document, `#/splat/<scene>`, with the
  splat as the main view. Click picking: ray-cast against the Gaussians, nearest centre along the
  ray weighted by opacity. Then, once the splat carries semantic features (a LangSplat / feature-splat
  style per-Gaussian embedding, exported next to the `.splat`): a text query that highlights the
  matching Gaussians, and a place-the-goal action that writes `semantic_goal` (label + position)
  into a course. That document would reuse the endpoint and the frame conventions above.

**UI redesign: Windows 7 ribbon (designed and built 1 Oct).** Goal: denser and faster to
use. Similar tasks shouldn't mean switching whole pages, and every control explains itself on hover.

- **Figma file:** "Galley — Win7 Ribbon UI" (Suhan's drafts,
  https://www.figma.com/design/BrWJM7jWbW9BKGXxu2IEEK). Three pages, the Starter plan's maximum:
  - *Design System:* `Win7` colour variables (Aero Blue); Noto Sans 12 px standing in for
    Segoe UI 9 pt; Source Code Pro 11 px for logs, paths and flags; 84 two-tone icons
    (`icon/<name>`, 24 px source, used at 16/32 px). Components: `ribbon/large-button`,
    `ribbon/small-button`, `ribbon/field`, `ribbon/checkbox`, `ribbon/tab` (incl. amber
    contextual), `tooltip/super`, `tree/item`, `doc/tab`, `pane/header`, `status/pill`,
    `button/push`.
  - *Ribbon & Help:* one ribbon component per tab — Home, Capture & Splat, Course, SV-Net,
    Jobs, Configs, View, and the contextual Keyframe Tools and Model Tools — plus the
    minimized ribbon and a catalogue of every command's hover help (what it does, the exact
    script and flags it runs, shortcut). The same text is attached to each button as a
    Dev Mode annotation.
  - *Screens:* five 1920 × 1080 windows built from those components, filled with the
    project's real numbers where known.
- **Layout (same on every screen):**
  - title bar with a Quick Access toolbar (Save, Undo, Run, Cancel)
  - the ribbon, which works as both toolkit and navigation: large buttons are a group's
    main action, small buttons and fields its options, so a run is set up and started from
    one tab
  - an Explorer tree (scenes ▸ models/courses/flights, cohorts, configs, jobs) instead of
    page navigation
  - tabbed documents that can split side by side
  - a Properties pane for whatever is selected
  - a docked Output panel (live log, queue, problems, GPU)
  - a status bar (machine, GPU, disk, queue, connection)
- **Screens:**
  1. *Course workspace:* 3D view, keyframe grid, preview headline numbers, six charts on one
     cursor, and the selected keyframe's constraint matrix.
  2. *Scene & Splat:* the 14-step strip, reconstruction, training curve, ArUco chart, model
     archive/promote, and the last flight.
  3. *SV-Net cohort:* the 6-step strip with time and GPU memory, both loss curves, in-loop
     evaluation, data, the expert vs student table with a diagnosis, and both videos.
  4. *Monitor:* queue, GPU memory, live log with progress, and a run diff.
  5. *Configs:* a property grid next to the raw JSON, validation, and problems.
- **Regenerating the screens:** in the Figma desktop app, Plugins ▸ Development ▸ Import plugin
  from manifest… → `ui/design/galley-figma-plugin/manifest.json`, then run *Galley screens
  (Win7 ribbon UI)*. It can be re-run: it deletes the screens it made and rebuilds them. It
  also replaces the ribbon strip/body gradients with solid fills, because they painted only
  about 1,375 of 1,920 px. `code.js` is plain Plugin API code (no network access).
- **Review fixes (1 Oct):**
  - ribbon field values no longer wrap onto two lines (single line, ellipsis, 92 px box)
  - glyphs that Noto Sans lacks (→ ▬ ┅ ≤) are reworded in UI text; logs keep them because
    Source Code Pro has them
  - the sample path is now C1-smooth, so the speed and acceleration charts have no spikes
  - the evaluation status column is wider
- **Sample values:** the 3D point cloud, the pillar and the 0.12 m minimum gap; the curve
  shapes of the preview, training and GPU charts; the ArUco window counts; job #8 shown
  mid-run on Monitor. The pipeline values themselves (flights, p4_smoke, models, configs)
  are real.
- **Built in `ui/frontend` (1 Oct).** The design is the app now; the backend is unchanged
  (the client now also calls the existing `GET /api/jobs/{id}/log`, for *Save log*).
  - *Documents:* every hash route is a document tab, kept mounted (hidden) while open, so a
    scene, its course and a running job keep their state when you switch. Home (`#/`),
    Scene & Splat (`#/scene/<s>`), New capture (`#/new`), Course workspace
    (`#/course/<s>/<c>`, one document), SV-Net new cohort (`#/svnet`), cohort
    (`#/svnet/<c>`), Monitor (`#/jobs`), Job (`#/jobs/<id>`), Configs (`#/configs/<f>/<n>`,
    one document). Up to 14 stay open; the list is remembered.
  - *Ribbon:* `src/shell/ribbonSpec.ts` holds every tab, group and command with the
    catalogue's hover help (what it does, the script and flags, the shortcut). The active
    document binds commands with `useCommands()`; the window binds the global ones. A
    command with no binding is greyed and its tooltip says what to open. The ribbon switches
    to the document's tab when you change document; Keyframe Tools and Model Tools appear
    while a keyframe or a model is selected. Fields on the ribbon edit the document's run
    (marker, images, training options, step range, preview checks, fly settings, cohort
    data and training settings).
  - *Panes:* Explorer (search; tree state remembered), Properties (filled by the active
    document: the selected keyframe with its derivative matrix and the values at the chart
    cursor, a model, a job's parameters and command, the machine profile), Output (live log
    of the running or selected job next to the queue, Problems from the active document,
    GPU chart), status bar. Splitters resize the panes; View hides them, sets density, and
    has three layouts (Edit, Train, Monitor).
  - *Full screen and tiles (3 Oct):* Course ▸ Window ▸ *Full screen* (or View ▸ Window, Ctrl+Shift+F,
    any document) hides the title bar, Explorer, document tabs and status bar, collapses the ribbon
    and enters browser full screen; a strip at the top brings back Properties or Output, and Esc
    leaves. In the course workspace the splitters between the 3D view, the keyframe table and the
    charts can be dragged (remembered in localStorage `galley.courseLayout`; double-click resets),
    and each of the three can be maximized from its corner button or Course ▸ Window (Esc
    restores). The charts take the height they are given and re-flow their columns.
  - *Submitting* a job no longer jumps to the job page: the job is selected in Output, whose
    log follows it. Double-click a queue row to open it as a document.
  - *Shortcuts:* F5 Run (the document's job: queue the capture, run the scene's step range,
    fly the course, continue the cohort), Shift+F5 Cancel, Ctrl+S Save, Ctrl+Z Undo, F6
    Preview, F7 Validate config, Ctrl+F1 minimize the ribbon, F1 Help; in the course editor
    M / R / A tools, Ins insert, Del delete, Esc deselect.
  - *Shown greyed, with the reason, because the backend has no endpoint yet:* Pause queue,
    Move up, Upload video, Viewer (ns-viewer as a job), Export splat, Diff runs, Compare
    cohorts, Diff upstream, Restore from overlay, Split right. They are Phase 5 material.
  - *Tested* in the cloud copy: `npm run build` (tsc clean), 59 backend tests, and headless
    Chromium against the cloud backend: every document rendered; selecting a keyframe shows
    Keyframe Tools and the matrix in Properties; Self-test from the Jobs tab streams into
    Output and Shift+F5 cancels it; F7 validates a config; Ctrl+F1, closing tabs and F1 work.
    Not yet seen on the hosts' real data (dummy, intellisense08).
**Phase 5 — hardening.** ufw rules for 8800 (LAN + `tailscale0`), a login, systemd units
that run through `figs_env.sh` (`run_ui.sh` covers starting by hand until then), run diffs,
archive/delete for old runs and cohorts, and treating `ns-viewer` as a queued GPU job.

**Phase 6 — installer.** Move remaining setup into `install_figs.sh` steps (`sousvide`,
`ui`), pin pycolmap and OpenCV, and add `--cuda-profile cu118|cu128`. The RTX 5060 Ti is
Blackwell (compute capability 12.0): it needs CUDA 12.8+ and PyTorch 2.7+, so it cannot
use the torch 2.1.2 stack at all. That profile needs its own env spec, tiny-cuda-nn built
for architecture 120, rebuilt gsplat, re-checked nerfstudio/hloc/pycolmap/acados, and a
per-profile torch check in `figs_pipeline.py`'s preflight (currently pinned to 2.1.2).
Prototype it on the new PC as soon as Ubuntu is installed.

---

## 7. Traps met in this cycle

- **Don't run git from Claude's Cowork VM against the laptop repo, not even `git status`.**
  Its sandbox cannot delete files, so git leaves `.git/index.lock` / `objects/maintenance.lock`
  behind and blocks the next commit (happened again on 1 Oct). Delete them if you see them.
- **Line endings.** The laptop working copy is CRLF, so `git status` shows every file as
  modified. `git config core.autocrlf true` in that repo quiets it; edit scripts should
  preserve CRLF.
- **dummy diverged once** because `ui/` was copied there by scp and committed locally.
  Set `git config pull.ff only` there and update dummy only by pulling.
- **`--train-arg` needs the `=` form** (`--train-arg=--pipeline.model.x 1`): argparse reads a
  bare `--pipeline…` value as an option.
- **One trained model per scene.** FiGS refuses to guess. Use the UI's Archive/Promote or
  `--archive-old`; archived runs live in `gsplats/workspace/_archive/<scene>/`.
- **Never install anything into `kitchen` without `--no-deps` and a torch check.** Compiled
  extensions are bound to torch 2.1.2.
- **Integer cells in course files.** FiGS's `KF_to_TpFO` reads a JSON integer in `fo` as the
  previous cell's value (or crashes on the first cell), with no error. The old Configs page
  could write these (JSON.stringify turns 0.0 into 0); saves are now written as floats, the
  `course` step refuses integer cells, and `GET /api/courses/{name}/lint` finds them.
- **A squeezed starting guess flies as is (6 Oct).** The expert's time optimisation (FiGS `MinTimeSnap`,
  SLSQP on the raw segment durations) cannot recover from keyframe times far too short for their distance:
  snap cost grows like 1/dt⁷, the problem is badly scaled, and SLSQP stops at the guess after a few
  iterations *reporting success* (`sem_gate_red_tool_chest` with two added keyframes: 0.375 s for 4.1 m →
  "re-timed" times unchanged, 33 m/s, 528 % thrust; the same course with t = 0 / 1.5 / 3.35 / 5.5 re-times to
  5.48 s, 2.5 m/s, 44 % thrust). The old *Add* caused it by halving the interval. Now: *Add* inserts time
  (distance ÷ the course's mean speed, clamped 0.5–2 m/s, ≥ 0.5 s per leg, later keyframes shifted);
  the editor's Problems list, Lint and the `course` step flag legs over 5 m/s (or over 3 × the course mean
  and 2.5 m/s) — `figs_pipeline.course_fast_segments`, mirrored in `galley/course.py` and `course/model.ts`;
  and a Re-time that returns the file's times while breaking input limits is reported as stalled.
- **Course `t` values are a starting guess.** Viper's `kT` makes `MinTimeSnap` re-optimise the
  segment durations (SLSQP, snap cost + kT × total time), so stretching the `t` values has
  limited effect on the flown timing, despite the pipeline's "stretch the t values" hint. To
  fly slower, use a copy of the expert with a smaller `kT` (time costs less) and check it with
  *Re-time like expert*, which shows the times that will actually fly.
- **Upstream's flight metric is not a distance.** `sousvide.flight.flight_helper.compute_flight_metrics`
  computes `np.linalg.norm(P[i] - Pd, axis=0)` (the whole reference path per axis) and takes the
  smallest of the three, instead of `axis=1` (distance to each reference point). A path that stays
  in one plane scores ~0 whatever the error. `deploy` reports it as `upstream_tte`/`upstream_pp` and
  adds a per-point tracking error computed the way `rollout_generator`'s `tol_select` check does.
  Upstream also uses its TTE to keep commNet's "best" checkpoint when in-loop evaluation is on.
- **sousvide keeps training what is on disk.** `Pilot()` loads `roster/<pilot>/<net>.pt` if it
  exists, so a second `train_hist` continues from the first. Use `--fresh` to start over.
- **commNet needs ~6.8 GB with in-loop evaluation** (training plus the splat for the evaluation
  flights). Train SV-Net on intellisense08 (8 GB) or the 16 GB PC, not on dummy.
- **Don't stop Galley while a job runs.** Jobs run in their own session, so the job keeps going
  (and keeps the GPU) but its log is lost and it is marked `interrupted`. `run_ui.sh stop`
  refuses unless `--force`.
- **Figma Starter plan limits.** At most 3 pages per file, and 20 Figma MCP tool calls a month for
  Claude (reads and writes; used up on 1 Oct while building the design system and ribbons).
  Screens are therefore built by the local plugin in `ui/design/galley-figma-plugin/`, which has
  no limit. Figma's Education plan (free for students) raises it to 200 calls a day.
- **Noto Sans in Figma has no →, ▬, ┅ or ≤**: they render as gaps. Use words in UI labels, or
  Source Code Pro (logs) where the glyph matters.
- **Rich progress bars are silent without a terminal.** Upstream's progress goes through rich,
  which draws nothing when stdout is a pipe (Galley, `tee`, tmux logs); `svnet_pipeline.py`
  substitutes plain lines.

---

## 8. Working with Claude on this

Claude's Cowork session cannot reach dummy or intellisense08 (no route from its sandbox to
the LAN or the tailnet). What works: Claude clones this repo from GitHub into its own
workspace at the same commit, builds and tests there (backend tests, the frontend build, real
FiGS/SousVide code against synthetic scenes, headless-browser screenshots), then copies the
changed files into `D:\Projects\FYP\FYP-Radiance` after checking that the laptop's copies
match what it started from. You commit and push from the laptop, run `./run_ui.sh --pull` or
the gate scripts on the host (intellisense08 through VS Code Remote-SSH), and paste or upload
the logs. Running Claude Code directly on a host (in `tmux`) would remove the round trip.

Prompt to start the next session:

> Continue the Galley web console for my FYP pipeline. Read
> `D:\Projects\FYP\FYP-Radiance\docs\GALLEY_UI.md` first (§1 status, §6 next steps).
> Phase 4's pipeline runs on intellisense08 but the student policy does not fly yet: I have
> the Maverick video / the `p4_beta` (data_beta) result to look at. The Windows 7 ribbon UI
> is built (§6, "UI redesign"); I have notes from using it on the hosts. Code is in `ui/`; the
> pipeline scripts are `figs/figs_pipeline.py` and `figs/svnet_pipeline.py`. Work on my laptop
> copy and give me commands to run on intellisense08 (VS Code Remote-SSH, `./run_ui.sh`).
