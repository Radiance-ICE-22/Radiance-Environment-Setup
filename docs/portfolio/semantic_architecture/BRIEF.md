# Brief: scrollytelling page "Finding things for a drone, by name"

The page goes in the portfolio site at `D:\Projects\Portfolio\Portfolio`. This brief is written for the Claude session
that builds it there. The skills are installed on the laptop, not on the lab host.

Everything the page shows comes from this folder: figures from real photos, real chart data, and an exported point
cloud. All of it was produced on intellisense08 from commit `8aa71b6` (main, 7 Dec 2026).

- Use the bundle's content and numbers **as given**: they are measured.
- Don't invent numbers.
- Don't restyle the figures' contents.

## 1. What to build

A detailed, interactive **scrollytelling** page about the architecture of the new semantic query system. It covers
how and what was tested, and explains the algorithms and calculations. It ends with links to the research papers.

The scroll story:

1. **Hero:** the title, the subtitle and the four headline numbers (`content.json → intro`).
2. **Full architecture.** All 13 blocks (`content.json → blocks`, with `edges`) are laid out as one diagram in two
   lanes:
   - **Once per scene · GPU** (`lane: "offline"`, top row): capture → teachers → lift → table, plus OWLv2 photo
     features.
   - **Per phrase · CPU** (`lane: "query"`, bottom row): text → relevancy → cluster → verify → contrast → re-rank →
     accept → goal.

   The `x` / `y` fields give each block's column and row. Pin this section while the reader scrolls through it.
3. **One step per block, in pipeline order.** As the reader scrolls:
   - The camera **zooms into** the current block and **highlights** it, along with its incoming edges.
   - Every other block dims.
   - A panel slides in with the block's content: `kicker`, `summary`, `detail`, `algorithm` (pseudo-code), the
     `equations` (KaTeX, each with its `explain` line), `numbers`, `images` (with captions) and the `chart` / `chart2`
     (data paths below).

   Pipeline order means offline blocks first, then the query lane.
4. **The 3D splat interlude.** Show it during the query lane (from "relevancy" to "accept"). It is a live point cloud of
   the real backroom splat, coloured by the **real relevancy** of a query. The reader switches queries, and the
   candidate boxes appear; the accepted goal is solid and rejected candidates are dashed or red. Show the approach
   point as a small marker. Suggested beats:

   | Block | Beat |
   | --- | --- |
   | relevancy | "ceiling fan" with LERF's negatives (the ceiling glows), then with structure negatives (it goes quiet) |
   | cluster | "red tool chest" (one confident cluster) |
   | re-rank | "hose reel" (the box jumps from relevancy #1 to #2) |
   | accept | "toaster" (candidates exist; all rejected) |

   **Splat view on top of the point cloud.** A toggle switches between *Points* and *Splat*. The splat is the real
   `data/backroom.splat` (all 532,361 Gaussians, the file Galley's viewer and the simulator load, byte-identical).
   It is in the ORIGINAL splat frame (z up). Rotate it into the point cloud's three.js frame,
   (x, y, z) → (x, z, −y), with `splat.rotation.x = -Math.PI / 2`. The candidate boxes and camera positions from
   `backroom_points.json` then line up with no other change. In splat mode the query switch recolours the
   Gaussians from `data/backroom_relevancy.bin`: one uint8 column per Gaussian, in `.splat` record order. Use the
   same mix as the points, colour = mix(rgb, heat(rel), smoothstep(0.5, 0.75, rel)), which matches Galley's
   `recolor.ts`. Keep the alpha, scales and rotations as they are. If the viewer can't recolour cheaply, rewrite the
   rgba bytes of a copy of the buffer and reload it. That's 532k × 4 bytes, so it's fast.

5. **How it was tested** (`content.json → testing`), with its charts: the protocol and hit rule, the step-by-step
   ladder, other methods under the same gate, the trajectory, and the limitations.
6. **Papers.** Cards from `data/papers.json` with the title, authors, venue, a link, and what the paper is used for
   here. A paper card can also be highlighted from the blocks that cite it (`papers` ids in each block).

When the reader scrolls back up, every step reverses. Give each block a deep link (`#block-<id>`).

## 2. Skills to use (on the laptop)

- **React Three Fiber:** EnzeD/r3f-skills (https://github.com/EnzeD/r3f-skills).
- **Three.js:** cloudai-x/threejs-skills (https://github.com/cloudai-x/threejs-skills).
- **Taste:** https://www.tasteskill.dev/ (visual design quality).

The two 3D sets overlap: `r3f-shaders` / `threejs-shaders`, `threejs-react-three-fiber` / `r3f-fundamentals`, and
others. Loading both of a pair is fine. If that gets noisy, **delete the Three.js versions that duplicate a React Three
Fiber one** (Suhan's instruction) and keep the R3F set.

## 3. Assets in this folder

| Path | What | How to use |
| --- | --- | --- |
| `data/content.json` | `intro`, `blocks[13]` (id, lane, x, y, title, diagram_parts[] (two blocks, §7), kicker, io, summary, detail[], algorithm[], equations[{tex, explain}], numbers[], images[], chart, chart2, papers[]), `edges`, `testing[5]` | the page's text; equations are KaTeX strings |
| `data/charts.json` | `acceptance_curve.{old_1dec,proposed}.points[{t,hits,wrong,fire}]` (n_pos 67, n_neg 31); `scores.{old_1dec,proposed}[]` (per query: s, absent, hit, peak, owl, contrast, relevancy_rank); `contrast_strip[]`; `methods[6]`; `ladder[4]`; `progress[4]` | the charts named in `chart` / `chart2` (`file#key`) |
| `data/examples.json` | `rerank_hosereel` (4 candidates: cluster score, OWLv2, contrast, product), `contrast[4]` (toaster, microwave, basketball, beach ball: the query's logit against the top 6 COCO logits on the same box, synonyms flagged) | the bar charts of the contrast and re-rank blocks |
| `data/backroom_points.bin` + `.json` | 90,000 points of the backroom splat. The binary is little-endian: float32 xyz [N,3] (three.js frame, y up, metres), then uint8 rgb [N,3], then uint8 relevancy [Q,N] (/255) in the order of `queries`. Per query, the JSON has `candidates` (box_min, box_max, centroid, approach, owl, contrast, rank, relevancy_rank), `verify` and `accepted`. It also has `bounds` and `camera_positions` | the 3D interlude: `THREE.Points` with a small custom shader; colour = mix(rgb, heat(rel), smoothstep(0.5, 0.75, rel)) |
| `data/backroom.splat` | 17,035,552 bytes: 532,361 Gaussians × 32 B in antimatter15's `.splat` format. Each record is float32 xyz[3], float32 scale[3] (linear), uint8 rgba[4], uint8 rot[4] = round(q·128+128) with q = (w, x, y, z). The frame is the original splat frame, z up. Records are sorted most-visible first. Record i = semantic table row i | the splat view (e.g. `@mkkellogg/gaussian-splats-3d` or Spark; both read `.splat`) |
| `data/backroom_relevancy.bin` | 3,194,166 bytes: uint8 [6, 532361] = round(rel × 255). Row q is query q of `backroom_points.json` (same six queries, same settings); column i is `.splat` record i | colouring the splat by relevancy |
| `data/backroom_splat.json` | counts, the byte layout, the frame and the rotation to the point cloud's frame (matrix and three.js line), the sha256, and the cross-check against the point cloud (max relevancy diff 0, max position diff 0 m) | sanity checks |
| `data/papers.json` | 17 papers with verified arXiv links, venue, and a `role` and `blocks` for each | the papers section |
| `img/*.jpg` | real photos with relevancy rendered through the splat (`heat_*`), OWLv2 verification views (`owl_*`; yellow = projected candidate box, magenta = the matched OWLv2 box), `rerank_hosereel`, `pyramid_crops`, `inputs_*` | the block panels; captions are in `content.json` |

Colour conventions in the figures: green = annotated ground truth, white = the method's top cluster, yellow =
projected box, magenta = OWLv2 box. The relevancy heat map runs from dark purple to yellow (inferno-like); match the
page's own heat ramp to it.

## 4. Design and engineering notes

- **Pinned diagram:** prefer the existing stack of the portfolio project. If it is React, use R3F + drei
  (`ScrollControls` or a GSAP ScrollTrigger timeline driving the camera) for the diagram and the point cloud. The
  diagram can be 3D (blocks as rounded slabs, edges as tubes with a flowing dash shader) or a 2D SVG in a 3D frame;
  the zoom and highlight must stay smooth at 60 fps.
- **Charts:** a light library that is already in the project, or D3 / visx. Requirements:
  - The acceptance curve is a step line: x = absents accepted (0–31), y = correct goals accepted (0–67). Mark both
    operating points: old 53 @ 0, proposed 60 @ 0.
  - The scores chart is a 1-D dot strip on a log axis (scores range from 0.001 to 0.5), coloured by
    correct / wrong / absent, with the two threshold lines 0.159 and 0.072.
  - The ladder is grouped bars.
  - The methods chart is a compact table with inline bars.
- **Maths:** KaTeX. Keep the `explain` line under each equation; it is the plain-language part.
- **Performance:** load `backroom_points.bin` lazily (1.9 MB) when the query lane approaches. Use one draw call and
  `sizeAttenuation`. Cap the device pixel ratio at 2. Load the splat (17 MB, under Cloudflare Pages' 25 MiB per-file
  limit) and `backroom_relevancy.bin` (3.2 MB) only when the reader turns the splat view on. Show a progress bar
  while they load. The point cloud stays the default view and the fallback on mobile and low-end GPUs.
- **Accessibility:** honour `prefers-reduced-motion` (cross-fade instead of camera moves), keyboard navigation between
  steps, alt text from the captions, and sufficient contrast in both themes.
- **Mobile:** stack the panel under the diagram; the 3D interlude becomes a tap-to-load card.
- **Honesty notes to keep on the page:**
  - The 98 queries are in-sample for this round.
  - Leave-one-scene-out is the transfer estimate.
  - One wrong goal is accepted.
  - The trajectory chart mixes query sets.

## 5. Regenerating the bundle (on intellisense08)

```bash
source ~/Radiance/figs/figs_env.sh && cd ~/Radiance/Radiance-Environment-Setup
python3 docs/portfolio/semantic_architecture/build_data.py         # charts.json (numpy only)
python3 docs/portfolio/semantic_architecture/build_content.py      # content.json
CUDA_VISIBLE_DEVICES= python docs/portfolio/semantic_architecture/build_pointcloud.py   # points (CPU)
CUDA_VISIBLE_DEVICES= python docs/portfolio/semantic_architecture/build_splat.py        # .splat copy + full relevancy (CPU; after points)
(cd semantics && python scripts/report_figures.py ../docs/portfolio/semantic_architecture/figspec/spec.json \
   --out ../docs/portfolio/semantic_architecture/figspec/out)      # heat_* / owl_* (GPU; mid_gate needs RADIANCE_POSES=raw)
CUDA_VISIBLE_DEVICES= python docs/portfolio/semantic_architecture/build_figures.py      # copies them + the extra figures
```

## 6. Update of 11 Dec 2026: held-out results (apply to the live page)

The page at `/open-vocabulary-detection` was built from the 7 Dec bundle. Since then the system was tested on held-out
phrases. The architecture (the 13 blocks, the equations, the splat interlude) is **unchanged**; only the numbers and the
testing chapters change. Pull the repo, then copy `data/content.json` and `data/charts.json` over the page's copies and
make these changes:

1. **Hero numbers** (`content.json → intro.headline_numbers`): now 65 / 67 right goal (development), **80 %** held-out
   phrases to the right object, **2.4 %** held-out absent objects accepted, and the query time.
2. **Acceptance gate block:** one new `detail` line and one new `numbers` entry (held-out absents 4 / 168).
3. **Two new testing chapters**, between "What changed, step by step" and "Other feature methods":
   - `heldout`, "Held-out tests: does it transfer?" It has two charts:
     - `charts.json#heldout`: 100 % stacked horizontal bars, one row per set (development 67, new objects 10, new
       phrasings 45, new wordings 52), segments right / wrong / not found. Use the same colours as the scores chart
       (correct / wrong), and grey for "not found". Label each row with the right-goal % and the count. Mark the
       development row as "tuned on".
     - `charts.json#absent_rates`: horizontal bars of accepted / n (3/139, 2/20, 4/168), each labelled with % and count.
       Show the `examples` on hover or as a caption line. The 0.072 trade-off table (`threshold_tradeoff`) can go in a
       small footnote table.
   - `studies`, "What was tried next, and kept out": `charts.json#studies` as a compact list (date, idea, result, a
     "not adopted" tag). It reads as an honest log, not a chart.
4. **Protocol and limits chapters:** the texts changed (the old line "a new frozen test set is needed" is replaced by the
   held-out results). Take them from `content.json → testing` as given.
5. **Trajectory chart:** unchanged (`progress`). Don't add the held-out rows to it: those are different query types.
6. **Provenance line:** `content.json → provenance` (11 Dec 2026, numbers from SEMANTIC_EXPERIMENTS.md §4b–4s).

Honesty notes to add to the ones in §4: only 10 held-out phrases name objects never used in development, and 80 %
held-out vs 90 % in-sample is the gap to report. pool2 and pool3 have now been seen, so any later tuning needs a new set.

## 7. Update of 14 Dec 2026: DINOv2 is extracted but unused (apply to the live page)

The default query reads only CLIP. DINOv2 features are still extracted (block 02), lifted (block 03) and stored
(block 04), but nothing in the query lane reads them (`query.Settings.dino_diffuse` and `dino_split` are both off).
The variant that used them at query time never added a right goal. Pull the repo, copy `data/content.json` over the
page's copy and make these changes:

1. **Diagram.** The `teachers` and `table` blocks have a new field, `diagram_parts`: a list of
   `{label, used, note?}`. Draw it inside the block, under the title, as small chips in a row:
   - `used: true`: the block's normal accent colour, e.g. "CLIP pyramid".
   - `used: false`: muted (about 40 % opacity), label struck through or followed by a dashed outline, with the `note`
     in small text, e.g. "DINOv2 · stored, unused".

   Keep the block's size and the edges as they are. Blocks without `diagram_parts` don't change. When the reader
   scrolls to `teachers` or `table`, keep the DINOv2 chip muted. Only the CLIP chip lights up with the block.
2. **Block text.** These changed in `content.json`; take them as given:
   - `teachers`: `io.out`, the third `detail` line, and the `numbers` entry "DINOv2 dim (unused)".
   - `lift`: the channel line (61 passes per photo, 12 of them DINOv2) and the cost line, which is now the measured
     ≈ 18 min on backroom. The old 29 passes counted the scale-averaged pyramid's channels. Also the `numbers`
     entries "passes per photo" and "lift time".
   - `table`: `io.out`.
3. **Provenance line:** `content.json → provenance` (14 Dec).

## 8. Update of 30 Dec 2026: a second model checks the answer (apply to the live page)

On 24 Dec a small vision-language model (Qwen3-VL-2B) joined the query as a yes/no judge, after a new held-out test
(pool4) confirmed it. This changes the pipeline (14 blocks, was 13), the acceptance rule and the page's false-accept
claims. "Near 2 %" no longer holds in general: remove it everywhere.

### Files

| File | What changed |
| --- | --- |
| `data/content.json` | New block `judge` between `rerank` and `accept`; `accept` rewritten; `goal` moved one column right; edges; updated `capture`, `lift`, `table`/query times, `goal`, protocol, held-out, studies and limits texts; intro numbers; provenance |
| `data/charts.json` | `heldout`: two pool4 rows. `absent_rates`: two pool4 rows. `studies`: 16 entries (was 9), four adopted. Everything else is unchanged |
| `data/papers.json` | Qwen3-VL added |
| `data/judge.json` | New: one point per pool4 phrase (`accept_score`, `p_yes`, `kind`, `accepted_before`, `accepted`), the counts and five worked examples |
| `img/judge_*.jpg` | New: the crops the judge saw, red box included |
| `img/inputs_src_open_fixed.jpg` | New: a photo of the fourth scene |

### What to build

1. **Diagram**: 14 blocks. `judge` sits in the query lane at x = 6; `accept` is now 7 and `goal` 8. Check that the wider
   lane still fits on mobile.
2. **`judge` block** (the new centrepiece): show the yes/no exchange with the real crops, e.g. the garden cart in its red
   box, the question, P(yes) 0.01, "not found". Include one it recovers (floor marker) and the one that fools it (shopping
   cart). Then the scatter of `judge.json → points`: x = `accept_score` (log), y = `p_yes`, coloured by `kind`, the
   curve x·y = 0.03725 and the old line x = 0.072. Points with `accept_score: null` had no candidate: leave them out and
   say how many. A before / after toggle recolours the accepted ones.
3. **`accept` block**: its two charts show the step *before* the judge; the captions say so. The new rule is a·j ≥ 0.03725.
4. **Held-out and absent charts**: draw pool4's two rows as a pair, without and with the judge.
5. **Studies list**: 16 entries; mark the four with `adopted: true`.
6. **Interactive backroom demo** (`backroom_points.json`): the data is unchanged and predates the judge (threshold 0.072).
   Add one line: "Recorded before the judge was added". Its answers for these phrases don't change where the judge's
   verdict is recorded (hose reel stays accepted, ceiling fan stays turned down).

### Honesty notes

- pool4 is the only test of the judge on phrases nobody had seen. It is now used up, like pool2 and pool3.
- Report false accepts per set with their n: 3 / 139, 2 / 20, 4 / 168, 16 → 7 / 164. Don't pool them into one rate.
- On development and on the two older held-out sets the judge changes little (right goals 60 → 62 of 67; 86 → 88 of 107).
  The clear gain is pool4's false accepts.
- 41 held-out phrases name objects never used in development (10 in pool2, 31 in pool4); the rest are new wordings.
- The judge costs about 12 s on the CPU when it is asked. Don't call the query "a few seconds" any more.

### Regenerating

```bash
cd ~/Radiance/Radiance-Environment-Setup/docs/portfolio/semantic_architecture
python3 build_judge.py && python3 build_data.py && python3 build_content.py
```
