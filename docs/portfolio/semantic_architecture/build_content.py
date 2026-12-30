#!/usr/bin/env python3
"""Writes data/content.json: the text of the scrollytelling page (architecture blocks, the testing chapters).
Every number is from the repo docs (SEMANTIC_EXPERIMENTS.md §4b–4z, SEMANTICS.md) or the data/*.json files next to it.
  python3 docs/portfolio/semantic_architecture/build_content.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Diagram layout: x = column (left → right), y = row (0 offline lane on top, 1 query lane below). Units are abstract.
BLOCKS = [
 {"id": "capture", "lane": "offline", "x": 0, "y": 0, "title": "Capture & splat",
  "kicker": "A real room, rebuilt as 3D Gaussians",
  "io": {"in": "phone/drone video of a room", "out": "frozen 3D Gaussian splat + refined camera poses"},
  "summary": "Each scene is a trained 3D Gaussian Splatting model, the same one SOUS-VIDE's FiGS simulator flies the drone through. The semantic layer never changes it: every Gaussian keeps its position, colour and opacity, and a checksum before and after proves it.",
  "detail": [
   "Three scenes are used: backroom (a cluttered Stanford MSL lab, 532,361 Gaussians, 270 training photos), flightroom (a netted flight arena) and mid_gate (a clean motion-capture room). A fourth, src_open_fixed (an open-plan office), was added on 24 Dec for a held-out test only.",
   "Training (nerfstudio splatfacto) also refines the camera poses with a small SO(3)×R³ correction. The lift has to use these refined poses: on backroom they render 4.2 dB closer to the photos. On mid_gate the refined poses were worse (22.64 vs 23.36 dB), so that scene uses the raw poses. A gate measures this per scene.",
   "Frames: the splat is z-up; the drone's course frame is (x, −y, −z). Goals are reported in the course frame."],
  "numbers": [{"k": "Gaussians (backroom)", "v": "532,361"}, {"k": "training photos", "v": "270"}, {"k": "scenes evaluated", "v": "3 + 1 held out"}],
  "images": [{"src": "img/inputs_backroom.jpg", "caption": "backroom: a training photo"},
             {"src": "img/inputs_flightroom.jpg", "caption": "flightroom"},
             {"src": "img/inputs_mid_gate.jpg", "caption": "mid_gate"},
             {"src": "img/inputs_src_open_fixed.jpg", "caption": "src_open_fixed: held-out test only"}],
  "papers": ["sousvide", "3dgs", "nerfstudio"]},

 {"id": "teachers", "lane": "offline", "x": 1, "y": 0, "title": "2D teachers",
  "diagram_parts": [{"label": "CLIP pyramid", "used": True}, {"label": "DINOv2", "used": False, "note": "stored, unused"}],
  "kicker": "What each photo means, patch by patch",
  "io": {"in": "the training photos", "out": "per-pixel CLIP features in 3 scale groups (512-d); DINOv2 features (384-d) are also extracted but the query does not use them"},
  "summary": "CLIP only understands whole images, so each photo is cut into overlapping square crops at seven sizes and every crop is embedded. A pixel's feature is the average over the crops that cover it, kept separately for small, medium and large crops.",
  "detail": [
   "Crop sides are 5, 12.5, 20, 27.5, 35, 42.5 and 50 % of the image's short side, with a stride of half a crop (LERF's pyramid). Crops are grouped by size into small (5, 12.5 %), medium (20–35 %) and large (42.5, 50 %).",
   "Why keep the groups apart: a keyboard is best described by small crops, a tool chest by large ones. Averaging all scales (the older 'averaged pyramid') blurs small objects; keeping three groups lets the query pick the scale later.",
   "CLIP is OpenCLIP ViT-B/16 trained on LAION-2B (laion2b_s34b_b88k), LERF's configuration. DINOv2 ViT-S/14 patch features (384-d) are extracted too, for a variant that smooths relevancy and splits candidates by DINOv2 similarity (CLIP + DINO at query time). It never added a right goal on the development set, so the default query does not read them: they are lifted and stored, but unused.",
   "Cost on the RTX 2080: about 39 min of teacher extraction for a 300-photo scene."],
  "algorithm": ["for each photo, for each crop size s in {0.05 … 0.5} × short side:", "  slide a square window with stride s/2, embed each crop with CLIP", "  add the embedding to every grid cell the crop covers, in its scale group", "average per cell and group → 3 feature maps per photo"],
  "numbers": [{"k": "crop sizes", "v": "7"}, {"k": "scale groups", "v": "3"}, {"k": "CLIP dim", "v": "512"}, {"k": "DINOv2 dim (unused)", "v": "384"}],
  "images": [{"src": "img/pyramid_crops.jpg", "caption": "The seven crop sizes on a backroom photo, coloured by scale group; the faint row shows the half-crop stride of one size."}],
  "papers": ["lerf", "clip", "openclip", "dinov2", "langsplat", "sam"]},

 {"id": "lift", "lane": "offline", "x": 2, "y": 0, "title": "Lift onto Gaussians",
  "kicker": "No training: the renderer itself does the averaging",
  "io": {"in": "teacher feature maps + the frozen splat", "out": "one feature vector per Gaussian"},
  "summary": "Each Gaussian gets the weighted average of the 2D features at every pixel it contributes to, across all photos, weighted by how much it contributes there. Those weights are exactly the alpha-blending weights of the splat renderer.",
  "detail": [
   "Rendering is linear in a per-Gaussian feature, so the weighted sums can be read off gradients: the numerator is the gradient of Σ⟨render(f), F⟩ at f = 0 and the denominator the gradient of Σ render(1). Two backward passes per photo, no optimisation (the same idea as Occam's LGS and LUDVIG).",
   "gsplat 1.0's backward kernel takes at most 32 channels, so the 3 × 512 CLIP channels and 384 DINOv2 channels go through in 32-channel chunks: 61 passes per photo with the weight pass, 12 of them for the DINOv2 features the default query never reads.",
   "Gaussians never seen by any photo get weight 0 and are ignored at query time.",
   "Cost: 6.4 min on backroom (270 photos, 16,470 render passes). It was about 18 min until 24 Dec: the running sums now stay on the GPU when they fit. The alternative, a trained feature field (FMGS, 31 min of training), was reproduced and scored worse (13 Oct), so it was dropped."],
  "equations": [{"tex": "f_i = \\frac{\\sum_{v,p} w_i(v,p)\\,F_v(p)}{\\sum_{v,p} w_i(v,p)}, \\qquad w_i(v,p) = \\alpha_i(v,p)\\prod_{j<i}\\bigl(1-\\alpha_j(v,p)\\bigr)",
                 "explain": "f_i: Gaussian i's feature. F_v(p): the teacher feature at pixel p of view v. w_i: Gaussian i's alpha-compositing weight at that pixel (its opacity times the transmittance in front of it)."}],
  "numbers": [{"k": "passes per photo", "v": "61"}, {"k": "lift time", "v": "6.4 min"}, {"k": "trained parameters", "v": "0"}],
  "papers": ["occamlgs", "ludvig", "gsplat", "3dgs", "fmgs", "ingp"]},

 {"id": "table", "lane": "offline", "x": 3, "y": 0, "title": "Feature table",
  "diagram_parts": [{"label": "CLIP × 3 scales", "used": True}, {"label": "DINOv2", "used": False, "note": "stored, unused"}],
  "kicker": "One row per Gaussian, in the simulator's own order",
  "io": {"in": "lifted features", "out": "memory-mapped table: geometry + CLIP (mean and 3 scale groups) + weight; DINOv2 rows are stored but unused"},
  "summary": "The features are stored as a table whose row i is record i of the .splat file the web viewer and simulator load. Its key (run, checkpoint, file time) is the same key as the viewer's cache, so the two can never silently disagree.",
  "detail": ["Stored as float16 memory-mapped arrays, so a CPU worker can query 532 k rows without loading them all into RAM.", "If the splat is retrained, the key changes and the table is marked stale everywhere."],
  "numbers": [{"k": "rows (backroom)", "v": "532,361"}],
  "papers": []},

 {"id": "owlfeat", "lane": "offline", "x": 4, "y": 0, "title": "OWLv2 photo features",
  "kicker": "The verifier's half that never depends on the query",
  "io": {"in": "the training photos", "out": "per photo: 1,500 boxes with a unit class embedding, logit shift and scale; low-res splat depth"},
  "summary": "OWLv2 predicts a box and a class embedding for each of its 60 × 60 image patches; the text only enters through a dot product. So everything image-side is computed once per scene on the GPU, and a query later needs only its text embedding and arithmetic on the CPU.",
  "detail": [
   "Model: google/owlv2-base-patch16-ensemble at 960 × 960 input (3,600 patches). The 1,500 most object-like boxes per photo are kept (about 0.5–0.8 GB per scene, ~0.5 s per photo).",
   "Run in fp32: fp16 moved logits by up to 3, which is enough to flip decisions. The hand-computed score matches the model's own output to 8 × 10⁻⁶.",
   "A low-resolution depth render of the splat per photo is cached for the occlusion test."],
  "equations": [{"tex": "\\ell = \\bigl(\\langle \\hat e_{\\text{img}}, \\hat e_{\\text{txt}} \\rangle + b\\bigr)\\cdot s, \\qquad \\text{score} = \\sigma(\\ell)",
                 "explain": "ê_img: a box's unit class embedding; ê_txt: the unit text embedding of “a photo of a {query}”; b, s: the box's learned logit shift and scale; σ: the logistic sigmoid."}],
  "numbers": [{"k": "boxes kept per photo", "v": "1,500"}, {"k": "patches", "v": "60 × 60"}, {"k": "per photo", "v": "≈ 0.5 s"}],
  "papers": ["owlv2", "owlvit"]},

 {"id": "text", "lane": "query", "x": 0, "y": 1, "title": "Phrase → text embeddings",
  "kicker": "The query, and what it has to beat",
  "io": {"in": "a phrase, e.g. “hose reel”", "out": "CLIP text embedding of the phrase and of 9 negatives; OWLv2 text embedding"},
  "summary": "The phrase is embedded by CLIP's text tower, together with canonical negatives: generic words (LERF's “object, things, stuff, texture”) plus, since this round, the structure of the room (“ceiling, wall, floor, ceiling light, window”).",
  "detail": ["The structure negatives were added because region features fired on bare surfaces: “ceiling fan”, an object that is not in backroom, lit up the whole ceiling for every method.", "OWLv2's own text tower encodes “a photo of a {phrase}” for the verifier. It runs on the CPU from libraries already in the environment; it takes ≈ 10 s to load once, then a fraction of a second per phrase."],
  "numbers": [{"k": "negatives", "v": "9"}, {"k": "where", "v": "CPU only"}],
  "papers": ["clip", "lerf", "owlv2"]},

 {"id": "relevancy", "lane": "query", "x": 1, "y": 1, "title": "Relevancy per Gaussian",
  "kicker": "How much more like the phrase than like anything generic",
  "io": {"in": "table + text embeddings", "out": "a relevancy in [0, 1] for each of the 532 k Gaussians"},
  "summary": "For every Gaussian, its CLIP feature is compared with the phrase and with each negative. Relevancy is the worst-case pairwise preference for the phrase: above 0.5 means the phrase wins against every negative.",
  "detail": ["The score is computed in each of the three crop-scale groups, and the group whose relevancy peaks highest is used: the query picks its own scale, as LERF does.", "It is a matrix product over the whole table. Search and clustering together take 0.3–0.5 s on the CPU once loaded (1.5–2.8 s before 24 Dec, with the same answers on 501 of 501 test phrases)."],
  "equations": [{"tex": "r_i = \\min_{j} \\; \\frac{e^{T s_q}}{e^{T s_q} + e^{T s_{n_j}}} = \\min_j \\sigma\\bigl(T\\,(s_q - s_{n_j})\\bigr), \\qquad T = 10",
                 "explain": "s_q: cosine similarity of Gaussian i's feature with the phrase; s_{n_j}: with negative j. r_i = 0.5 means no preference."},
                {"tex": "g^\\* = \\arg\\max_{g \\in \\{\\text{small},\\,\\text{medium},\\,\\text{large}\\}} \\operatorname{peak}(r^{(g)})",
                 "explain": "Per-query scale selection: the scale group whose top-100 mean relevancy is highest."}],
  "images": [{"src": "img/heat_ceilingfan_lerf.jpg", "caption": "“ceiling fan” (not in the room) with LERF's 4 negatives: the ceiling and its lights fire (peak 0.686)."},
             {"src": "img/heat_ceilingfan_struct.jpg", "caption": "Same query with the structure negatives and floor 0.50: only a light fixture is left (peak 0.530). The goal check later rejects it (0.0717 against 0.072)."},
             {"src": "img/heat_redtoolchest.jpg", "caption": "“red tool chest”: relevancy rendered through the splat over a real photo; white box = the top cluster, green = the annotated object."}],
  "papers": ["lerf", "clip"]},

 {"id": "cluster", "lane": "query", "x": 2, "y": 1, "title": "Threshold & cluster",
  "kicker": "From a cloud of scores to a few candidate objects",
  "io": {"in": "relevancy per Gaussian", "out": "up to 5 candidates: centroid, 5–95 % box, cluster score"},
  "summary": "Keep the Gaussians that are close to this query's own best match, group neighbours into objects on a 10 cm voxel grid, and rank the groups by how much confident, opaque mass they hold.",
  "detail": ["A fixed threshold let every white wall into “whiteboard” (75 k Gaussians, room-long clusters); measuring relative to the query's peak removed that.", "The floor was lowered from 0.55 to 0.50 this round: it recovered two thin objects, and the verifier now handles the extra false positives that a lower floor lets in.", "Each candidate gets a box from the 5th–95th percentile of its Gaussians, so stray outliers do not inflate it."],
  "equations": [{"tex": "\\operatorname{peak} = \\operatorname{mean}(\\text{top-}100\\; r_i), \\qquad \\tau = 0.50 + 0.5\\,(\\operatorname{peak} - 0.50)",
                 "explain": "The threshold sits halfway between the floor and the query's own peak."},
                {"tex": "S_k = \\sum_{i \\in C_k} (r_i - \\tau)\\,\\alpha_i, \\qquad i \\in C_k \\iff r_i \\ge \\tau,\\; \\alpha_i \\ge 0.1",
                 "explain": "C_k: a connected component of selected Gaussians on a 0.1 m voxel grid (26-neighbourhood, ≥ 15 Gaussians). α_i: opacity. Candidates are ranked by S_k."}],
  "numbers": [{"k": "floor", "v": "0.50"}, {"k": "voxel", "v": "0.10 m"}, {"k": "candidates kept", "v": "5"}],
  "images": [{"src": "img/heat_microwave.jpg", "caption": "“microwave” in flightroom: the top cluster (white) on the annotated object (green)."},
             {"src": "img/heat_logstump.jpg", "caption": "“log stump” in mid_gate."}],
  "papers": ["lerf"]},

 {"id": "verify", "lane": "query", "x": 3, "y": 1, "title": "OWLv2 verification",
  "kicker": "Ask a 2D detector to look at the candidate in the photos",
  "io": {"in": "a candidate's 3D box", "out": "OWLv2 score of the candidate (0–1) and the views it used"},
  "summary": "The candidate's 3D box is projected into the training photos that see it best. In each, the OWLv2 boxes that match the projected box are scored against the phrase; the candidate's score is the mean of its best two views.",
  "detail": [
   "View selection: the centroid must be in front of the camera (0.5–9 m) and inside the image; the projected box at least 20 px and at least 60 % inside the frame.",
   "Occlusion: the splat's own depth at the centroid's pixel (median of a 3 × 3 patch) must not be closer than 0.8 × the centroid's depth; otherwise something stands in front.",
   "Views are ranked by how central the object is (plus 0.03 × distance) and must be at least 20° apart; up to 4 are used.",
   "Matching: an OWLv2 box counts if its IoU with the projected box is ≥ 0.2, or if it lies ≥ 80 % inside it and covers ≥ 10 % of its area (the projected axis-aligned box is looser than the object)."],
  "algorithm": ["P = project 8 corners of the candidate box → 2D box b in view v", "skip v if behind, off-image, too small, or occluded (splat depth < 0.8 z)", "M = OWLv2 boxes in v with IoU(b) ≥ 0.2 or (inside ≥ 0.8 and area ≥ 0.1 · area(b))", "o_v = max over M of σ(ℓ)", "o = mean of the two largest o_v"],
  "images": [{"src": "img/owl_microwave.jpg", "caption": "“microwave” in flightroom, accepted. Yellow: the candidate's projected box; magenta: the best matching OWLv2 box and its score."},
             {"src": "img/owl_redtoolchest.jpg", "caption": "“red tool chest” in backroom, accepted."}],
  "papers": ["owlv2", "owlvit"]},

 {"id": "contrast", "lane": "query", "x": 4, "y": 1, "title": "Vocabulary contrast",
  "kicker": "Is it this thing, or something it merely resembles?",
  "io": {"in": "the candidate's best OWLv2 box", "out": "contrast: the phrase's logit minus the best competing name's logit"},
  "summary": "A look-alike scores well in absolute terms: OWLv2 gives “toaster” 0.27 on a microwave. But on the same box, the word “microwave” scores higher still. The contrast compares the phrase with COCO's 80 everyday object names on the very box it matched, ignoring names that mean nearly the same thing.",
  "detail": ["The vocabulary is COCO's published list of 80 class names, fixed and not tuned on our data.", "Synonyms and hypernyms are excluded automatically: any name whose OWLv2 text embedding has cosine ≥ 0.8 with the phrase (so “toaster” does not compete with itself, and “drone” not with “quadcopter”).", "Effect: “toaster” on the microwave gets contrast −2.0, “basketball” on the beach ball −1.5 (it loses to “sports ball”), while a real microwave gets +1.8."],
  "equations": [{"tex": "c = \\ell_q - \\max_{v \\in V,\\; \\cos(\\hat e_v, \\hat e_q) < 0.8} \\ell_v",
                 "explain": "ℓ: OWLv2 logits on the candidate's best box; V: the 80 COCO names. c > 0: the phrase is the best description of that box; c < 0: some other everyday object fits better."}],
  "chart": {"data": "data/examples.json#contrast", "kind": "bar: the phrase's logit against the top vocabulary logits on the same box, for toaster / microwave / basketball / beach ball"},
  "chart2": {"data": "data/charts.json#contrast_strip", "kind": "strip plot of c for correct goals, wrong goals and absent objects"},
  "images": [{"src": "img/owl_toaster.jpg", "caption": "“toaster” (not in the room) on the flightroom microwave: OWLv2 alone says 0.21–0.29; the contrast against “microwave” is what rejects it."},
             {"src": "img/owl_basketball.jpg", "caption": "“basketball” on mid_gate's beach ball: a deliberate look-alike in the test pool."}],
  "papers": ["owlv2", "coco"]},

 {"id": "rerank", "lane": "query", "x": 5, "y": 1, "title": "Re-rank the candidates",
  "kicker": "Relevancy proposes, the photos decide",
  "io": {"in": "5 candidates with cluster score S and OWLv2 score o", "out": "the chosen goal (moved to rank 1)"},
  "summary": "The biggest relevancy cluster is not always the object. Among the top five, the goal is the candidate with the best balance of relevancy mass and OWLv2 evidence. The square root keeps a huge cluster from winning on size alone.",
  "detail": ["“hose reel” in backroom: relevancy ranks a red tool cabinet first (score 17.4) and the hose reel second (2.7). OWLv2 scores them 0.010 and 0.316, so the product picks the reel.", "Folded dev set: this fixes the hose reel and costs no other query (64 → 65 of 67 right goals)."],
  "equations": [{"tex": "k^\\* = \\arg\\max_{k \\le 5} \\Bigl(\\frac{S_k}{S_1}\\Bigr)^{0.5} \\, o_k",
                 "explain": "S_k: cluster score of candidate k (S_1 the largest); o_k: its OWLv2 score."}],
  "images": [{"src": "img/rerank_hosereel.jpg", "caption": "Top: relevancy's #1 for “hose reel” is the tool cabinet (OWLv2 0.010, contrast −3.0). Bottom: #2 is the hose reel on the ceiling (OWLv2 0.316, contrast +1.4) and becomes the goal."}],
  "chart": {"data": "data/examples.json#rerank_hosereel", "kind": "the 4 candidates: cluster score, OWLv2, product"},
  "papers": []},

 {"id": "judge", "lane": "query", "x": 6, "y": 1, "title": "VLM judge",
  "kicker": "One last question: is this really a “…”?",
  "io": {"in": "the chosen candidate, cropped from its best photos", "out": "P(yes): how sure a small vision-language model is"},
  "summary": "The detector confuses look-alikes: to OWLv2 a garden cart is a fair “tricycle”. So a second model with different mistakes gets a say. Qwen3-VL-2B sees the candidate outlined in red in up to four photos and answers one yes/no question.",
  "detail": [
   "The question, word for word: “Does the phrase \"tricycle\" correctly describe the main object inside the red box? Answer yes or no.” The score is the model's own probability of yes against no, averaged over its two most confident photos.",
   "It is used as is (zero-shot, no training). The prompt, the crop and the way the scores combine were written down before any score was seen.",
   "It can only lower a score, so a candidate that is already too weak is turned down without asking: on the held-out test it was asked for 99 of 256 phrases.",
   "It judges the candidate; it doesn't look for a better one. If the search picked the wrong object, the judge can turn it down but not fix it.",
   "It is still fooled sometimes: “shopping cart” on the garden cart gets 0.96.",
   "Cost: about 12 s on the CPU for a candidate it is asked about, and about 10 s to load once. If the model isn't installed or fails, the older gate decides alone and the result says so."],
  "algorithm": ["if a < 0.03725: not found (don't ask)", "for each photo the detector check used (at most 4):", "  crop twice the candidate's box, outline the box in red", "  p = P(yes) / (P(yes) + P(no)) at the first answer token", "j = mean of the two largest p"],
  "equations": [{"tex": "j = \\operatorname{mean}\\Bigl(\\text{top-}2_v\\; \\frac{P_v(\\text{yes})}{P_v(\\text{yes}) + P_v(\\text{no})}\\Bigr)",
                 "explain": "P_v: the model's probability for the first word of its answer, on photo v."}],
  "images": [{"src": "img/judge_chainsaw.jpg", "caption": "“chainsaw” (not in the room): the box shows a toy helicopter. P(yes) 0.00, turned down; the older gate accepted it."},
             {"src": "img/judge_tricycle.jpg", "caption": "“tricycle” (not in the room): a garden cart. P(yes) 0.01, turned down; the older gate accepted it."},
             {"src": "img/judge_marker.jpg", "caption": "“black and white marker on the floor”: right, P(yes) 1.00. Accepted; the older gate had turned it down."},
             {"src": "img/judge_foam.jpg", "caption": "“green foam tiles”: right, P(yes) 0.93. Accepted; the older gate had turned it down."},
             {"src": "img/judge_shopping_cart.jpg", "caption": "“shopping cart” (not in the room): the garden cart again, P(yes) 0.96. The judge is fooled and it is accepted."}],
  "chart": {"data": "data/judge.json#points", "kind": "scatter of the 256 held-out phrases: x = accept score a (log), y = P(yes), coloured right / wrong / absent, with the curve a·y = 0.03725 and the old vertical line a = 0.072"},
  "numbers": [{"k": "held-out false accepts, without → with", "v": "16 → 7 of 164"}, {"k": "held-out right goals, without → with", "v": "69 → 72 of 92"}, {"k": "per candidate asked, CPU", "v": "≈ 12 s"}],
  "papers": ["qwen3vl"]},

 {"id": "accept", "lane": "query", "x": 7, "y": 1, "title": "Acceptance gate",
  "kicker": "Say “not found” rather than send the drone to the wrong thing",
  "io": {"in": "the chosen candidate and the judge's answer", "out": "accepted goal, or “not found”"},
  "summary": "The goal is reported only if four signals agree strongly enough: the relevancy peak, OWLv2's score, the contrast and the judge's P(yes). They are multiplied and compared with one threshold.",
  "detail": ["Until 24 Dec the gate had three signals and a threshold of 0.072. The judge's factor is at most 1, so the threshold was refitted on development to 0.03725 when it joined.",
   "The first three signals did most of the work on development. Peak × OWLv2 alone needed 0.159, because of two look-alikes (toaster on the microwave, basketball on the beach ball), and rejected ~10 real objects. With the contrast those two fall below 0.03, and 60 of 67 right goals pass at 0.072 instead of 53 at 0.159. The two charts below show that step, before the judge.",
   "On the 98 development phrases the judge moves 60 → 62 right goals accepted, still 0 of 31 absents. One wrong goal is still accepted (flightroom “drone gate”).",
   "On a larger list of absent names 3 of 139 development phrases pass, the same number as before the judge. The gain shows on the held-out test: 16 → 7 of 164."],
  "equations": [{"tex": "a = \\operatorname{peak}\\cdot o_{k^\\*}\\cdot \\sigma(c_{k^\\*}), \\qquad \\text{accept} \\iff a \\cdot j \\;\\ge\\; 0.03725",
                 "explain": "a: the score without the judge. σ(c) is close to 1 when the phrase clearly fits the box best and close to 0 when another everyday name fits better. j: the judge's P(yes). Without the judge the rule is a ≥ 0.072."}],
  "chart": {"data": "data/charts.json#acceptance_curve", "kind": "hits vs absent objects accepted as the threshold falls, before the judge: 1 Dec rule vs 7 Dec gate"},
  "chart2": {"data": "data/charts.json#scores", "kind": "one dot per query on the acceptance-score axis a (before the judge), coloured correct / wrong / absent, with both thresholds"},
  "numbers": [{"k": "threshold", "v": "0.03725"}, {"k": "development: right goals accepted", "v": "62 / 67"}, {"k": "development: absents accepted", "v": "0 / 31 (3 / 139 on the larger list)"}, {"k": "held-out absents accepted (pool4)", "v": "7 / 164 (4.3 %)"}],
  "papers": []},

 {"id": "goal", "lane": "query", "x": 8, "y": 1, "title": "Goal → course → drone",
  "kicker": "A place the drone can actually fly to",
  "io": {"in": "accepted goal", "out": "approach waypoint, clearance, course for the simulator / SV-Net"},
  "summary": "The goal becomes an approach point 1 m from the object, on the side the cameras saw it from, clipped into the flyable box; its clearance is checked against the room's sparse point cloud. The Galley web console writes it into a course and the FiGS simulator flies it.",
  "detail": ["Clearance = distance to the 5th-nearest sparse point minus the drone's 0.19 m body radius; at least 0.15 m is required.", "In Galley's splat editor the candidates are boxed in 3D, the splat lights up by relevancy, and the panel says “Goal found” or “Not found” with the acceptance score.", "From here one command does the rest: a sentence with one or several goals becomes a course, a student network is trained on it, and its test flights are scored. That is the other page, “Teaching a drone to fly from pixels”."],
  "equations": [{"tex": "\\text{gap} = d_5(\\mathbf a) - 0.19\\,\\text{m} \\;\\ge\\; 0.15\\,\\text{m}",
                 "explain": "a: the approach point; d_5: distance to its 5th-nearest sparse point."}],
  "papers": ["sousvide"]},
]

EDGES = [["capture", "teachers"], ["teachers", "lift"], ["capture", "lift"], ["lift", "table"], ["capture", "owlfeat"],
         ["text", "relevancy"], ["table", "relevancy"], ["relevancy", "cluster"], ["cluster", "verify"], ["owlfeat", "verify"],
         ["text", "verify"], ["verify", "contrast"], ["contrast", "rerank"], ["verify", "rerank"], ["rerank", "judge"], ["judge", "accept"], ["accept", "goal"]]

TESTING = [
 {"id": "protocol", "title": "How it was tested",
  "summary": "A query is a phrase plus ground truth. The question for every phrase is the drone's question: is the top goal the right object, and if the object is not in the room, does the system keep quiet?",
  "points": [
   "98 annotated queries over three scenes: 67 present (with 3D positions and, for 40 objects, 3D boxes) and 31 absent. Absents are chosen to be hard: look-alikes (“toaster” where there is a microwave, “basketball” where there is a beach ball) and objects from the other scenes.",
   "Ground truth: every object is placed from 1–4 photos using the splat's depth, then checked in 4 other photos it was not placed from. Wrong ground truth found along the way was fixed with dated notes (e.g. the backroom white bucket moved 1.84 m).",
   "Hit rule: the top goal's centre is within 0.75 m of the annotated position, or inside its box grown by 0.3 m, or within 0.75 m of the annotated 3D box.",
   "Metrics: right goals (every candidate accepted); absent firing (false positives); and, because a threshold trades one for the other, the whole curve and the hits kept with zero absents accepted.",
   "Protocol: settings are tuned on a development split only; a frozen configuration was then run once on a held-out test split (1 Dec: 24 present / 16 absent). For this round that test split was folded into development (98 queries), so the transfer estimate at that point was leave-one-scene-out: fit the threshold on two scenes, apply it to the third.",
   "Then two new held-out tests were written, frozen in the repo and scored once with the unchanged 7 Dec default: pool2 (8 Dec: 10 phrases for 5 new objects, 45 new phrasings of known objects, 20 absents) and pool3 (11 Dec: 52 new wordings, 168 ImageNet absents). A larger development absent set (absent2, 108 COCO names) measures the false-accept rate.",
   "A third, pool4 (24 Dec: 31 phrases for 15 new objects, 61 new wordings, 164 absents, four rooms), was written to decide one thing: does the VLM judge help? Its decision rule was frozen with it: at least as many right goals, no more false ones, and significantly more phrases better than worse. It was scored once."],
  "equations": [{"tex": "\\text{hit} \\iff \\lVert \\mathbf c - \\mathbf p \\rVert \\le 0.75\\,\\text{m} \\;\\lor\\; \\mathbf p \\in B_{+0.3} \\;\\lor\\; d(\\mathbf c, B_{gt}) \\le 0.75\\,\\text{m}",
                 "explain": "c: top goal centroid; p: annotated position; B: the goal's box grown by 0.3 m; B_gt: the annotated box."}]},
 {"id": "results", "title": "What changed, step by step",
  "summary": "Same 67 present / 31 absent queries, same per-query-scale CLIP pyramid, floor 0.50: each row adds one piece.",
  "chart": {"data": "data/charts.json#ladder", "kind": "grouped bars: right goals / accepted at 0 absents / leave-one-scene-out"},
  "points": ["The re-rank fixes goal choice (65 of 67 right, 97 %).", "The contrast fixes acceptance: 53 → 60 correct goals accepted with no absent object accepted (79 % → 90 %).", "Leave-one-scene-out keeps 60, with one absent getting through."]},
 {"id": "heldout", "title": "Held-out tests: does it transfer?",
  "summary": "Three sets of phrases the system had never seen, each run once. Before the judge, the right object is accepted for 44 of 55, 42 of 52 and 69 of 92 phrases, and most of the rest end as “not found”. False accepts stayed low on one set (4 of 168 absent names) but not on the other two (2 of 20 and 16 of 164). The judge, added on 24 Dec, cut that last one to 7 of 164.",
  "chart": {"data": "data/charts.json#heldout", "kind": "stacked horizontal bars per set: right object / wrong object / not found (100 % = phrases in the set); pool4 has two rows, without and with the judge"},
  "chart2": {"data": "data/charts.json#absent_rates", "kind": "horizontal bars: % of absent phrases accepted, with the count (3/139, 2/20, 4/168, 16/164 without and 7/164 with the judge) and the look-alike examples"},
  "points": [
   "New objects (pool2): 8 of 10 right; the laptop is missed under both names and rejected, so the drone is not sent anywhere.",
   "New phrasings (pool2): 36 of 45 right, 2 wrong goals accepted (“photography light”, “tripod stand”, objects development already found only weakly). New wordings (pool3): 42 of 52 right, none wrong.",
   "Absent objects: 2.2 % on 139 development names, 10 % on pool2 (2 of 20, “toilet” just above the threshold) and 2.4 % on 168 held-out names.",
   "pool4: its absent names have more look-alikes of what is in these rooms (shopping cart, lawn mower, tricycle, stretcher, rifle). Without the judge 16 of 164 were accepted (9.8 %), against 2.4 % (4 of 168) on pool3.",
   "With the judge, on the same phrases: 72 right goals instead of 69 of 92, 2 wrong instead of 3, and 7 absents instead of 16. 14 phrases got better and 1 got worse (one-sided sign test p = 0.0005), so it is now part of the system.",
   "Raising the old threshold instead doesn't do this: to get down to 9 false accepts it would keep only 55 right goals.",
   "The gap to report: without the judge, 80 % (44 / 55), 81 % (42 / 52) and 75 % (69 / 92) on the three held-out sets against 90 % (60 / 67) on development. With it, 78 % (72 / 92) on pool4 against 93 % (62 / 67). pool4 has now been seen too, so further tuning needs a new set."]},
 {"id": "studies", "title": "What was tried next",
  "summary": "Sixteen things tried after the 7 Dec system, in order. The first nine were kept out. A review on 24 Dec tried seven more, with the rules for success written down first: three were engineering fixes, one, the VLM judge, improved the answers and was confirmed on a new held-out test, and three were kept out.",
  "chart": {"data": "data/charts.json#studies", "kind": "compact list: idea, result, adopted yes / no"},
  "points": [
   "The false accepts were OWLv2 confusions between look-alikes, not a missing word or a badly placed threshold. That is why re-scoring OWLv2 never helped and a second model did.",
   "A bigger detector of the same family (OWLv2-large) kept the confusions that matter.",
   "OWLv2 boxes that enclose a candidate's fragment gained 2 right goals on development but none on held-out pool3, with one more false accept: the clearest case of why a held-out test matters.",
   "Thin objects (floor lamp, drone gate, camera tripod) are not lost by the 3D lift: the 2D teacher, the crop-scale choice and OWLv2's fragment matching miss them."]},
 {"id": "methods", "title": "Other feature methods, same gate",
  "summary": "The new gate applied to the strongest alternatives from the earlier study (LangSplat SAM ViT-H regions, Occam's LGS) and to fused relevancies.",
  "chart": {"data": "data/charts.json#methods", "kind": "table or bars per method"},
  "points": ["The plain CLIP pyramid with the gate matches or beats the heavier region methods (which need 3.5 h of SAM ViT-H extraction).", "Fusing pyramid + LangSplat picks the right object for 66 of 67 at floor 0.45 but does not accept more once the gate applies."]},
 {"id": "trajectory", "title": "Trajectory of the project",
  "chart": {"data": "data/charts.json#progress", "kind": "line/step chart of right-goal rate and accepted-at-0-absent rate; label that the query sets differ"},
  "summary": "From the October default to now. The sets grew and changed, so read it as a trajectory, not a controlled comparison."},
 {"id": "limits", "title": "What is still wrong",
  "points": [
   "The search still picks the wrong object, or nothing, for 14 of the 92 held-out phrases (a whiteboard on a white wall, a black partition, a paper plate, a drone gate). The judge only sees the object already chosen, so it can't fix those.",
   "7 of 164 held-out absent names are still accepted, all look-alikes: “shopping cart” on a garden cart, “croquet ball” on a beach ball.",
   "The judge and the detector share some blind spots: both call an umbrella-shaped softbox light an “umbrella”.",
   "The judge makes a query slower: about 12 s on the CPU for a candidate it checks, against well under a second for the rest once loaded.",
   "The development numbers are in-sample. Most held-out phrases are new wordings of known objects; 41 name new ones (10 in pool2, 31 in pool4).",
   "The gate needs OWLv2 photo features per scene (an offline GPU step)."]},
]

INTRO = {
 "title": "Finding things for a drone, by name",
 "subtitle": "The semantic layer of a language-guided visuomotor drone: a phrase in, a verified 3D goal out, on a frozen Gaussian splat, with no retraining.",
 "context": "Final-year project (team Radiance, CSE, University of Moratuwa), built on Stanford MSL's SOUS-VIDE / FiGS simulator and SV-Net policy.",
 "headline_numbers": [{"k": "right goal (development)", "v": "65 / 67"}, {"k": "held-out phrases accepted at the right object (pool4)", "v": "72 / 92"},
                      {"k": "held-out absent objects accepted by mistake (pool4; 16 before the judge)", "v": "7 / 164"}, {"k": "search, CPU, + ≈ 12 s when the judge is asked", "v": "0.5 s"}],
 "lanes": {"offline": "Once per scene · GPU", "query": "Per phrase · CPU"},
}


def main():
    (HERE / "data").mkdir(exist_ok=True)
    out = {"intro": INTRO, "blocks": BLOCKS, "edges": EDGES, "testing": TESTING,
           "provenance": "Radiance-Environment-Setup main, 30 Dec 2026 (the VLM judge joined on 24 Dec, ae147e5); numbers from docs/SEMANTIC_EXPERIMENTS.md §4b–4z and SEMANTICS.md §21–§39"}
    (HERE / "data" / "content.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(len(BLOCKS), "blocks,", len(TESTING), "testing chapters")


if __name__ == "__main__":
    main()
