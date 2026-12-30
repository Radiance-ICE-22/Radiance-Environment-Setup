# Brief: scrollytelling page "Teaching a drone to fly from pixels"

The page goes in the portfolio site at `D:\Projects\Portfolio\Portfolio`, as a **new page next to**
`/open-vocabulary-detection` (suggested route `/visuomotor-drone-policy`). This brief is for the Claude session that
builds it there. It follows the semantic page's brief (`../semantic_architecture/BRIEF.md`): same site, same design
language, same rules.

Everything the page shows comes from this folder:
- the onboard videos of the real deploy flights;
- the flown trajectories;
- the training logs;
- the training-data statistics.

All of it was produced on intellisense08 from three SV-Net cohorts (1 Oct – 12 Dec 2026). The repo's record is
`docs/GALLEY_UI.md` §6.

- Use the bundle's content and numbers **as given**: they are measured.
- Don't invent numbers.
- Don't re-encode or retouch the videos beyond what the site's pipeline does to every video.

## 1. The story

A drone policy learns by copying an expert inside a photoreal 3D Gaussian splat of a real lab.

The first student got lost. The diagnosis showed it had never seen a mistake: its training data hugged the path. Two
changes to the data fixed it:
1. starting the expert's demonstrations further off the path, which taught the student to recover;
2. eleven times more of them, which made it precise.

The last student flies the whole 12.35 s circuit and stops 0.13 m from the goal.

It is a debugging story with a clear before/after. Keep that arc, and keep the honesty notes (§5).

## 2. What to build

A scrollytelling page in the same style as the semantic page. Chapters come from `data/content.json → chapters`, in
order:

1. **Hero** (`intro`): the title, the subtitle and four headline numbers, each with its "was" value struck through or
   dimmed (0.09 m ← 9.43 m, 100 % ← 16 %, 0.13 m ← 85 m, 1,237 ← 111). Put the `honesty` line directly under the numbers,
   not in a footnote.
   - Background: the `p4_beta_wide_rgb` video, muted, looping, darkened.
2. **Expert and student** (`setup`): the expert's onboard video next to its depth video (`expert_rgb`, `expert_depth`),
   played in sync.
3. **SV-Net** (`network`): draw `diagram.blocks` / `diagram.edges` as a small left-to-right network diagram.
   - The image path runs along the top: image → SqueezeNet → image MLP.
   - The state inputs join from below: height + attitude into the image MLP; height + velocity + attitude and histNet
     into the command MLP.
   - The command comes out on the right.
   - Highlight each block as the reader scrolls past its sentence.
4. **How the student learns** (`training`): the five `steps` as a horizontal stepper and the loss equation (KaTeX, with
   its `explain` line).
5. **First student: it doesn't fly** (`fail`): the `p4_smoke_rgb` video, with a **live error readout** under it.
   - The readout is `flights.json → pilots.p4_smoke.err_m`, indexed by `video.currentTime / 0.05`.
   - It is a small line chart of the error over time with a playhead.
   - Mark where the error passes 0.5 m and 1 m (`metrics.first_time_off_by_s`).
   - The video turns to blur and then to empty space once the drone is under the floor (~7.5 s). Say so in a caption so
     nobody thinks the video is broken.
6. **What the student saw in training** (`coverage`): the key chart. It has two views:
   - **(a) Histogram.** Use `training.json → cohorts.<c>.coverage.hist`, the fraction of training states per 5 cm bin of
     distance from the path. Show the three cohorts as overlaid step lines or small multiples, and mark p99 for each
     (0.39 / 0.82 / 0.89 m).
   - **(b) 3D view.** Use `cohorts.<c>.sample_rollouts`, up to 120 training rollouts per cohort (all 111 in the two small cohorts), as thin lines around the
     expert's path. Draw them over the backroom point cloud (§3), with a toggle *Narrow data* / *Wide starts*. The
     narrow band against the wide cloud is the whole diagnosis in one picture.
7. **Fix 1** (`wide`) and **Fix 2** (`beta`): each with its video and live error readout, like chapter 5.
   - Fix 2 also has the `p4_beta_wide_depth` video. Offer it as a toggle, not a second autoplaying video.
8. **Three students, one course** (`compare`): the centrepiece. A 3D replay over the backroom point cloud:
   - the expert's path (`flights.json → desired.three`) as a thin white line;
   - the circuit's `waypoints` as small markers;
   - the expert and the three students as moving dots with fading trails.
   - **Controls:** one shared clock (play/pause, scrubber 0–12.35 s, speed 0.5× / 1×), and a picker for which onboard
     video plays next to the 3D view (synced to the clock).
   - Narrow data's trail dives under the floor and away. Clamp the camera; don't follow it. Let its dot leave the
     frame, and show its distance as a label ("27 m off") instead.
   - Under the replay, put the comparison table from `metrics.json → cohorts`, using these columns:
     - start bounds;
     - rollouts;
     - samples;
     - per-point mean / max;
     - within 0.3 m;
     - time-aligned max;
     - end distance to goal.
9. **What it cost** (`cost`): a compact table of step wall-clock times per cohort (`metrics.json → cohorts.<c>.wallclock`),
   data size and GPU memory.
   - The point: the flying student is a 9.5 h job on an 8 GB gaming GPU.
10. **What this does not show yet** (`limits`), then the **papers** (`data/papers.json`, same card style as the semantic
    page).
    - End with a card linking back to `/open-vocabulary-detection` (`content.json → links.previous_page`): "Next: fly to
      a goal named in words".
11. **On the semantic page:** add one card at the end of `/open-vocabulary-detection`, linking forward to this page.
    Its title is "Teaching a drone to fly from pixels". Its thumbnail is `video/p4_beta_wide_rgb.jpg`.

Give each chapter a deep link (`#<chapter id>`). When the reader scrolls back up, every step reverses, as on the
semantic page.

## 3. Assets in this folder

| Path | What | How to use |
| --- | --- | --- |
| `data/content.json` | `intro` (title, subtitle, `headline_numbers[{k, v, was}]`, `honesty`); `chapters[10]` (id, title, kicker, summary, detail[], steps[], equations[], diagram, numbers[], `videos` [names in `videos.json`], `chart` / `chart3d` / `table` [data paths]); `provenance`; `links` | the page's text |
| `data/videos.json` | name → `src`, `poster`, `bytes`, `from` (source file on the host) | the video elements |
| `video/*.mp4` | 640 × 360, 20 fps, H.264, 247 frames = 12.35 s, faststart, no audio: `expert_rgb`, `expert_depth`, `p4_smoke_rgb`, `p4_wide_rgb`, `p4_beta_wide_rgb`, `p4_beta_wide_depth` (13 MB in all). These are the simulator's own onboard renders of the flights | `<video muted playsinline preload="metadata">`; frame k ↔ `flights.json` index k |
| `video/*.jpg` | the poster frame of each video (t = 0.5 s) | posters, thumbnails |
| `img/frames_compare.jpg` | one onboard frame every 2 s (0–12 s) for the expert and the three students, one labelled row each | the static fallback for the replay (mobile, reduced motion) and the social preview |
| `data/flights.json` | `t[248]` (s, dt 0.05); `desired.three[248][3]`, `desired.speed_mps`; `waypoints[{id, t, course, three}]`; `pilots.{expert, p4_smoke, p4_wide, p4_beta_wide}`, each with `label`, `video`, `three[248][3]`, `err_m[248]` (distance to where the expert's path is at the same moment), `speed_mps[248]`, `metrics` | the replay and the live error readouts |
| `data/training.json` | `cohorts.<c>`: `commNet_loss.{train,test}[300]`, `histNet_loss.{train,test}[200]`, `coverage` (rollouts, states, percentiles, `frac_beyond`, `hist.{edges_m[51], fraction[50]}`), `sample_rollouts[≤120]{t0, p[n][3]}` | the coverage chapter; loss curves if you want a small chart in the `beta` chapter |
| `data/metrics.json` | `expert` (its own flight); `cohorts.<c>`: label, method, reps, rate, `start_bounds`, rollouts, samples, rollout_gb, `wallclock`, `commNet_peak_vram_mib`, final losses, `flight` (per-point and time-aligned errors, first time off by 0.3/0.5/1/2 m, end distance to goal, end speed, max speed, mean height); `notes` | the tables, the error-readout marks |
| `data/papers.json` | 5 papers: SOUS VIDE, 3DGS, SqueezeNet, DAgger, acados, each with a `role` | the papers section; SOUS VIDE and 3DGS are also on the semantic page, so reuse those cards |

**Frames.** Every `three` array is in the backroom point cloud's three.js frame (y up, metres). That is the frame of
`../semantic_architecture/data/backroom_points.bin` and of its `camera_positions`.
- **Reuse that point cloud.** The site already serves it for the semantic page, so don't copy it again.
- **Or reuse the splat:** `backroom.splat`, rotated with `rotation.x = -π/2`, as on the semantic page.
- The flight is 0.7 m above the floor, inside the cameras' volume: x −1.7…1.9, y 0.7, z −7.3…0.0.
- Narrow data's trajectory leaves that volume: it falls to y ≈ −45 and wanders 85 m away. Clamp the view to the room
  and fade its trail out once it is below the floor.

Colours:
- Use the semantic page's palette. Expert = white or neutral.
- Narrow data, wide starts and wide starts + 11× data should read as a progression (e.g. red → amber → the site's
  accent/green).
- Keep these three colours the same in every chart, trail and table.

## 4. Engineering notes

- **Videos:**
  - Lazy-load them (`preload="metadata"` and posters; load on approach).
  - Only one video plays at a time, except for the synced pairs.
  - Sync paired videos and the replay to one clock (`requestVideoFrameCallback` where available, otherwise
    `timeupdate` plus `currentTime` corrections).
  - Each file is under 5 MB, well under Cloudflare Pages' 25 MiB limit.
- **The replay:**
  - One `THREE.Points` for the room (the semantic page's shader), `Line2` / fat lines for paths, instanced spheres for
    the dots.
  - Trails are the last ~1 s of positions.
  - Load `backroom_points.bin` only when the compare chapter approaches.
  - Cap the device pixel ratio at 2.
- **Charts:** use the same library as the semantic page.
  - The error readouts are small line charts with a playhead and a 0.3 m guide line.
  - The coverage histogram's x axis runs 0–2.5 m. The last bin holds everything beyond 2.45 m, so label it "≥ 2.45".
- **Accessibility:**
  - `prefers-reduced-motion`: no autoplay; show the posters and `img/frames_compare.jpg`; the replay starts paused.
  - Add captions and alt text from the chapter text.
  - Make the clock keyboard-controllable (space = play/pause, arrows = ±0.5 s).
- **Mobile:** videos stack; the 3D replay becomes a tap-to-load card with `frames_compare.jpg` as its cover.

## 5. Honesty notes to keep on the page

- These are **single flights, on the course the student was trained on**, in simulation. It can fly this course; it is
  not yet shown to generalise (other courses, upstream's 10-flight and disturbed-start evaluations, a real drone).
- The losses are upstream's logged values, with dropout on. The headline errors come from the flights, not from the
  losses.
- Two error measures are reported:
  - **per-point**, the distance to the nearest point of the path (the pipeline's tracking error);
  - **time-aligned**, the distance to where the expert is at the same moment (stricter).
  Name which one each number is.
- FiGS has no collisions. The first student's 85 m is a drone falling through the floor, not a crash. Say it that way.
- histNet (the memory network) still does not predict mass and thrust (R² ≈ 0 where measured). The student flies
  anyway, because commNet carries it.

## 6. Regenerating the bundle (on intellisense08)

```bash
source ~/Radiance/figs/figs_env.sh && cd ~/Radiance/Radiance-Environment-Setup
CUDA_VISIBLE_DEVICES= python docs/portfolio/svnet_student/build_bundle.py      # CPU, under a minute; reads the cohorts
python3 docs/portfolio/svnet_student/build_content.py                          # text only, from data/metrics.json
```

## 7. Update of 17 Dec 2026: robustness, any drone frame, and five courses (apply to the live page)

The page at `/visuomotor-drone-policy` was built from the 14 Dec bundle. Its chapters 1–8 (setup → compare) stay as
they are: they tell the first half of the story (data coverage), and their numbers have not changed. Since then the
student was stress-tested, fixed twice from the physics, and trained on the semantic courses. Pull the repo and use:

| New file | What | Used by |
| --- | --- | --- |
| `data/update_17dec.json` | the text: new hero numbers and subtitle; four new chapters (`robust`, `frame`, `dagger`, `courses`, each with `after`, kicker, title, summary, detail[], numbers[], equations, video and chart references, captions); `replace.*` for the honesty bullets, limits, cost and provenance; `names` (v1–v4) | the page's text |
| `data/robustness.json` | `courses.<course>.evals[]`: method, seed, and per pilot (`expert`, `Maverick`, `Maverick_c`, `Maverick_cn`, `Maverick_cnd`) ok / n, medians, worst, and `flights[]` (frame `c`, ok, per-point max, time-aligned max, end distance, max height); `courses.<course>.totals`; `off_course`; `methods` (what each evaluation is); `success_rule`; `notes` | `robust`, `dagger`, `courses` |
| `data/frame.json` | the cart course, 10 nominal flights: `frames[]` (c, mass, thrust coefficient), `desired_height_m`, `t`, and per pilot `height_m[10][n]`, `ok[10]`, `summary`; `histnet_r2`, `c_hat_over_c` (quoted), `why` | `frame` |
| `data/courses.json` | five courses: label, `query` (the phrase; null for circuit), `object` (position, extent and approach point), duration, length, speeds, `t`, `desired_three`, `waypoints`, and clean flights of `expert`, `Maverick_cn`, `Maverick_cnd` (`three`, `err_m`, `height_m`, `speed_mps`), `videos` | `courses` 3D view |
| `video/u_*.mp4` + `.jpg` | 20 onboard videos, 640 × 360, 20 fps, H.264, faststart, no audio, 12.4 MB in all: `u_noise_expert`, `u_noise_student`; `u_frame_maverick`, `u_frame_maverick_c`, `u_frame_maverick_cn`; `u_<course>_{expert,Maverick_cn,Maverick_cnd}` for the five courses. Lengths in `videos.json` (`frames`, `seconds`) | the new chapters |
| `img/courses_sheet.jpg` | six frames of each course's clean flight by v4, one labelled row per course | static fallback of the courses view, social preview |

**Names.** The page calls the students **v1–v4**, never by code name: v1 = the 12 Dec student ("Wide starts + 11× data",
`Maverick`), v2 = predicts c (`Maverick_c`), v3 = thrust × c (`Maverick_cn`), v4 = + its own flights (`Maverick_cnd`).
Add a small "v1" tag to the existing chapter-7 and compare-chapter labels so the reader can connect them.

### What to change

1. **Hero** (`update_17dec.json → intro`): new subtitle and four numbers. Two keep their "was"; the third has a `vs`
   (expert 0 / 20), render it as a comparison, not a strikethrough; the fourth is 5 courses (was 1). New honesty line.
   Background video unchanged.
2. **Caveat block** ("Read the numbers with these in mind"): replace the bullets with `replace.honesty_bullets`. The
   histNet bullet goes: it is fixed now, and the `frame` chapter says how.
3. **Four new chapters after `compare`**, in order `robust`, `frame`, `dagger`, `courses`, then `cost`, `limits`,
   papers. Each with a deep link.
   - **`robust`**: the two videos side by side on one clock (expert diverging, student flying, same start, frame and
     noise). Under them a compact **evaluation strip** for the circuit: one row per pilot (expert, v1, v3, v4), one
     cell per evaluation (single, nominal s0/s1, challenged s0/s1, extreme s0/s1) showing ok / n, coloured from red
     (0) to the accent (all). v1 only has seed 0: grey "not run" cells. Then a one-line table `off_course` (three
     courses, the expert 1 / 1 each, v1 0 / 1 each).
   - **`frame`**: the key chart: **height over time**, three small multiples (v1, v2, v3), each with the 10 flights of
     `frame.json` coloured by `c` (a sequential scale, legend 14 → 50) and the course's height dashed. v1/v2's c 39 and
     c 50 lines leave the top of the chart: clip at 4 m and mark "↑ 7.4 m" / "↑ 11.5 m". The KaTeX equation with its
     `explain`. The three videos as a picker (one plays at a time). Numbers as stat cards.
   - **`dagger`**: a dot plot of stop distance per flight on the circuit, v3 vs v4, all 43 flights each
     (`robustness.json → courses.circuit.evals[].pilots.{Maverick_cn,Maverick_cnd}.flights[].end_m`), with the 0.5 m
     success line. v3's dots cluster at ~0.4 m, v4's at ~0.15 m. That is the whole chapter in one picture.
   - **`courses`** (the new centrepiece): a course picker (five chips with the phrase in quotes) driving
     - a 3D view over the backroom point cloud (reuse the compare chapter's renderer): the object's extent as a
       translucent box with its phrase as a label, the approach point (goal), the expert's path white, v3 and v4 as
       moving dots with trails on one clock;
     - the onboard video of the selected pilot next to it (expert / v3 / v4 picker), synced to the clock (videos are
       3–12.35 s long, each the course's own duration);
     - a table of all five courses: phrase, length · duration, expert, v3, v4 ok / 43 (from `totals`; the cart has
       42 for v3: one run wasn't made), best of v3/v4 in bold. Footnote the expert's 20–21 / 43: it passes every
       nominal flight and fails every noisy one.
     - The 8 m hop gets a short note with the 1.5 m-rule counts (39 / 43, 40 / 43) so the low numbers read correctly.
4. **Cost** (`replace.cost`): add the three Phase 6 rows under the existing table, or as a second small table "A new
   course".
5. **Limits** (`replace.limits`): replace the bullets. The old "next: courses whose goal is named in words" is done.
6. **Papers**: DAgger's `role` changes (`replace.papers_role_update`). No new papers.
7. **Provenance line**: `replace.provenance`.
8. **The open-vocabulary page's forward card** stays; optionally change its line to "…and the drone flies there".

### Honesty notes for the new chapters

- Every count is out of what flew; don't add percentages that hide the n (43 per course, 10 per evaluation).
- The expert's low totals are the noise evaluations, by design: say so wherever the expert's total appears.
- v4 is not better everywhere (it loses on the two short hops). Don't present it as the winner; present the recipe.
- The 8 m hop's failures are timing, not accuracy: most end within 0.35 m of the goal.
- The two short courses use an expert that keeps the course's times (the default expert re-times them into flights it
  can't fly); the course files themselves were not changed except the 8 m hop's duration (3 s → 6 s copy).
- Simulation only; one student per course; no goal input.

### Regenerating

```bash
source ~/Radiance/figs/figs_env.sh && cd ~/Radiance/Radiance-Environment-Setup/docs/portfolio/svnet_student
CUDA_VISIBLE_DEVICES= python build_update.py        # CPU, ~1 min; reads the evals of the five cohorts
```

## 8. Update of 30 Dec 2026: one sentence, several goals (apply to the live page)

The work of 18–25 Dec: an instruction with several goals becomes one flight, the drone learns to wait at a stop, it
measures its own thrust, and the whiteboard student stays where it stops. Four new chapters after `courses`. The design
rules of §1–5 and the page's look are unchanged.

### Files

| File | What it holds |
| --- | --- |
| `data/update_30dec.json` | All the text: `intro`, four `chapters`, `replace.*`, the student name `v3+` |
| `data/loop.json` | The three-goal route: `waypoints`, `objects` (phrase, stop, box and approach point), `planned`, the two clean `flights` (`t`, `three`, `speed_mps`, `dist_to_stop_m`, `handover_t`), and `evals` with one row per flight for `one_student`, `per_leg`, `per_leg_histnet_gain` |
| `data/gain.json` | Six single-goal students, histNet's thrust vs the measured one: passes, median ends, every flight's end distance |
| `data/hover.json` | Whiteboard student `old` / `new`: 20 distance-to-goal curves on one time axis (0 = end of the course) plus their median, and the 43 standard flights |
| `data/offset.json` | Goals reached from 1, 1.5 and 2 m away, per course and in total, with the expert |
| `video/w_*.mp4` + `.jpg` | Four onboard videos, 640 × 360, 20 fps, H.264, no audio (3.6 MB); in `videos.json` |

### What to build

1. **Hero**: `intro` (subtitle, four numbers, honesty line). No "was" values: the user doesn't want them in the hero.
2. **Honesty bullets and limits**: replace with `replace.honesty_bullets` and `replace.limits`.
3. **`courses` chapter**: `replace.courses_chapter` corrects one line (the 8 m hop's failures are early *and* late) and
   appends one. **`dagger` chapter**: append `replace.dagger_chapter.last_detail_append`.
4. **New chapters**, in this order after `courses`:
   - **`sentence`** (centrepiece): the instruction in large type with its three goals highlighted; each lights up as the
     drone reaches it. Under it the five `steps` as a compact strip, and the 3D replay over the backroom point cloud
     (the `courses` renderer): three translucent boxes with their phrases, the stop marked differently from the
     fly-pasts, planned path neutral, one moving dot (`flights.one_student`). Below, synced to the same clock, speed over
     time, planned vs flown, with the stop shaded. The missing dip in the flown line is the chapter's point.
   - **`legs`**: the same replay with both flights on one clock, a marker at the handover (11.35 s) and the two videos
     side by side on that clock; the shorter one holds its last frame. A dot plot of end distance per flight,
     `per_leg_histnet_gain` vs `per_leg`, hollow dots for `ok: false`. The equation. `gain.json` as a small table.
   - **`stay`**: `hover.json` as two panels sharing axes, 20 thin lines and a thick median, a vertical line at 0 s "the
     course ends here". The two videos aligned at the end of the course: old t = 3.5 s and new t = 12.1 s are the
     same moment, so start the new one 8.6 s earlier or show only its last 6 s.
   - **`elsewhere`**: bars or a line of goals reached out of 50 by start distance, the expert as a neutral line. Shade
     the ±0.6 m the training covers.
5. **Cost and provenance**: `replace.cost`, `replace.provenance`.

### Honesty notes for the new chapters

- Never show 0 / 43 next to 35 / 43 as if it were one test. The mark differs (see `loop.json → notes`). The like-for-like
  pair is 10 → 35: same students, same flights, only the thrust estimate changed.
- The whiteboard's pass count went from 28 to 25. Keep that line next to the better stops.
- v3+ on single-goal courses is 215 → 220 of 257, within chance. Its gain is closer stops on five of six.
- The expert's 38 / 50 from 1 m is lateness, not loss of control (the chapter explains it). Don't draw it as an upper bound.
- The start-distance flights predate v3+ and the retrained whiteboard student.
- No collisions in the simulator, and the route passes as close as 0.055 m to the scenery.
- Simulation only; one student per route or leg; no goal input. A new sentence means a new training run.

### Regenerating

```bash
source ~/Radiance/figs/figs_env.sh; cd ~/Radiance/Radiance-Environment-Setup
for w in old new; do python docs/portfolio/svnet_student/fly_past_end.py $w ~/Radiance/figs/portfolio_past_end; done   # GPU, ~3 min
CUDA_VISIBLE_DEVICES= python docs/portfolio/svnet_student/build_update2.py ~/Radiance/figs/portfolio_past_end          # CPU, seconds
```
