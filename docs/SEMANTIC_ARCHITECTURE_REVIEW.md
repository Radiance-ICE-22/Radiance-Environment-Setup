# Semantic pipeline: architecture review and experiment plan (24 Dec 2026, intellisense08, at `5d6ae80`)

Written before any experiment below was run: §4 fixes the comparison. Results go to `SEMANTIC_EXPERIMENTS.md` §4w onwards
and `SEMANTICS.md` §37 onwards.

## 1. The pipeline today

| Stage | What it does | Cost per scene (backroom / flightroom / mid_gate) |
| --- | --- | --- |
| 2D teachers | OpenCLIP ViT-B/16 on a 7-scale crop pyramid, kept in 3 scale groups, + DINOv2 | 32 / 53 min GPU, 3.8 / 6.3 / 3.8 GB cache |
| Lift | blend-weighted mean of the teacher maps on every Gaussian (32 channels per backward pass) | 17.7 / 22.7 / 6.7 min GPU, 1–2.5 GB raw |
| Table | `clip_scales` (n × 3 × 512 float16), `clip` (the mean of the three), `dino`, geometry | 2.6 / 1.9 / 1.3 GB |
| Goal-check features | OWLv2-base boxes and class embeddings of every photo, + splat depth | 3–4 min GPU, 0.5–0.8 GB |
| Query (CPU) | relevancy per Gaussian → best scale group → threshold → voxel clusters → top 5 | 2.8 / 2.0 / 1.5 s warm |
| Goal check (CPU) | re-rank the top 5 with OWLv2 on ≤ 4 photos, accept if peak × OWLv2 × σ(contrast) ≥ 0.072 | 0.1 s warm |

## 2. Where it loses

**Accuracy** (default, re-run today: folded dev 65 / 60 / 1 / 0, 3 of 139 dev absents, exactly as recorded):
- Dev has 7 misses left of 67: 5 right goals rejected, 2 wrong goals. The seen pools have more room: 86 of 107 accepted right.
- The rejected and false-accepted goals come from the goal check's own model, OWLv2-base (§25–28): it prefers "umbrella" to
  "softbox light". No rescoring of its outputs helped (§22–27, §30, §33, §36). Only a different or stronger model can.
- CLIP misses thin or compositional objects (§29, §32), and a miss there can't be recovered later: the goal check only
  sees the relevancy's top 5. OWLv2's 450–750k stored boxes per scene are never used to *propose* a goal.

**Speed.** 96 % of a warm query is `relevancy`: numpy converts 0.8 billion float16 values one at a time, on every query, and
again for the scale-averaged rows, whose result is then thrown away. The nine negatives are re-scored every time although
they don't depend on the query. The goal check is not the bottleneck.

**Memory and disk.** The default query reads only `clip_scales` + geometry (1.6 of 2.6 GB on backroom). `dino` serves the
unused L-CD variant and `clip` only the labels tool and the colour view. Lift accumulators above 2.5 GB move to the CPU, which makes backroom's
lift 2.7 × slower than mid_gate's for the same number of passes. Dropped teacher variants still hold ~125 GB (Suhan's call).

**Maintainability.** An experiment overwrites the default's eval files unless it moves them (`eval_config.py` works around it).
`load_scene` exists twice. FMGS (dropped 13 Oct, tables deleted 17 Dec) is still a choice in the CLI, worker and Galley.

## 3. Shortlist, ranked

| # | Change (branch) | Hypothesis | Expected gain | Cost | Confirmed / refuted by | Approval |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **Stronger detector in the goal check**: OWLv2-large (`sem/owlv2-large`) | its look-alike errors are fewer than OWLv2-base's | more right goals at the same false accepts | 1.8 GB weights, ~1 h GPU, ~2.5 GB features; existing `owlv2` env | §4 accuracy rule | weights download |
| 2 | **Fast query** (`sem/fast-query`) | the relevancy cost is waste, not work | 5 × faster queries | CPU | identical answers on 206 dev queries | none |
| 3 | **Compact features** (`sem/compact-features`): project CLIP to its top k principal directions | the lift is linear, so projecting the teachers equals projecting the table; CLIP on one room has low rank | lift, table, cache and query ~4 × smaller | CPU pilot | §4 parity rule | adopting it changes the default lift |
| 4 | **Goals proposed by the detector** (`sem/detector-proposals`): OWLv2's boxes over all photos, back-projected with splat depth and clustered | they find objects CLIP misses and give whole-object boxes | localisation misses; as detector-only it would remove the CLIP teachers and lift (50–75 min per scene) | CPU, stored features | §4 accuracy rule | adopting changes the default |
| 5 | **VLM judge** on the goal's photos (Qwen3-VL-2B yes/no, `sem/vlm-judge`) | its errors are independent of both CLIP's and OWLv2's | fewer look-alike accepts | 4.3 GB weights, newer transformers in a separate env, ~10–30 s per query on the CPU | §4 accuracy rule | VLM install (§27) |
| 6 | **SAM 3** as detector + presence check | trained with hard negative phrases, whole-object masks | replaces OWLv2 and boxes together | 3.4 GB gated weights, new env with torch ≥ 2.7 | §4 accuracy rule | licence + install |

Not proposed, because already refuted without new information: view selection, vocabulary, calibration, re-rank weight,
SigLIP-base, prompt ensembles, crop scales, SAM-ViT-H boxes, occlusion / depth (§22–36).

## 4. Rules fixed before looking

- **Dev** = folded (67 present / 31 absent) + absent2 (108 absent). Baseline 60 right · 1 wrong · 2 absents at the threshold
  fitted to ≤ 2 % of the 139 absents (0.0733); AUROC, ≤ 1 % and 0 % reported beside it. Every variant gets its own fit.
- **Accuracy rule:** a variant *holds up* if at its ≤ 2 % dev fit it has ≥ 62 right with ≤ 1 wrong, **and**, with that same threshold on
  the seen pools (pool2 + pool3: 107 present / 188 absent; baseline 86 right · 2 wrong · 6 absents at 0.072), it has no fewer right goals and
  no more wrong + absent accepts. The pools are read once per variant, after its settings are fixed on dev; they are seen
  sets, so this is a consistency check, not a held-out result. ±1 right / ±1 wrong counts as no change.
- **Parity rule** (structural changes): at 0.072 no fewer right goals and no more wrong or absent accepts on dev, and the same goal
  (within 0.1 m) and decision on ≥ 98 % of the 206 dev queries. "Behaviour-preserving" means 100 %.
- Changes to the default query, default lift or threshold go to Suhan, whatever the numbers.

### OWLv2-large (approved by Suhan, 24 Dec), fixed before extraction

- Same goal check, same 1,500 boxes per photo, fp32, same views, prompt, COCO-80 contrast vocabulary and formula; only the weights change.
- **Primary:** the synonym cosine is matched to base's 0.8 on neutral word pairs (`scripts/owl_syn_cos.py`), because a cosine doesn't carry
  over between text towers. Secondary, reported only: 0.8 unchanged. No other setting is tried on dev.
- The threshold is re-fitted on dev (≤ 2 % absents); then the pools are read once at that threshold, under the accuracy rule above.

### VLM judge (approved by Suhan, 24 Dec), fixed before any score

- **Model:** `Qwen/Qwen3-VL-2B-Instruct` (revision `8964489`), zero-shot. It judges only the goal the default query already chose (the right one for 65 of
  67 dev queries), in the same views as the goal check; candidates, re-ranking and lift are unchanged.
- **Primary input ("box"):** a square crop, twice the projected box's longer side, with the projected box outlined in red; the question is
  `Does the phrase "{phrase}" correctly describe the main object inside the red box? Answer yes or no.`
  Score of a view: P(yes) / (P(yes) + P(no)) at the first answer token. Score of a goal: mean of its best two views.
- **Primary rule:** accept score × VLM score, one threshold re-fitted on dev (≤ 2 % of the 139 absents).
- **Secondary, reported only:** the VLM score alone; peak × VLM (VLM instead of OWLv2); and a plain 1.2 × crop without an outline
  (`Does this image show an object that the phrase "{phrase}" correctly describes? Answer yes or no.`).
- No other prompt, crop or combination is tried on dev. The pools are read once, at the dev threshold, under the accuracy rule above.
- Before scoring: the GPU's fp16 must agree with fp32 on the CPU, and the free-running answer must be yes / no.
