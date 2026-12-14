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
