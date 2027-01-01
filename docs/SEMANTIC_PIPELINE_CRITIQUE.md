# Semantic pipeline: critical review against its source papers (30 Dec 2026, intellisense08, at `d0a93fc`)

This review covers the code, all recorded results and ten papers. New checks ran on the default query; no default was changed.
**Self-check and fixes, later the same day: see the last section but one; rows 1, 2, 3 and 5 are changed there.**
"Measured" means run for this review, "recorded" means already in `SEMANTIC_EXPERIMENTS.md`, and "untested" is an argument only.

## Main weaknesses, ranked

| # | Weakness | Evidence | Status |
| --- | --- | --- | --- |
| 1 | **Attributes, exclusions and relations are not understood.** | 36 phrases with a swapped colour or material: 16 accepted. On the photo crops, 3 of those really match something in the room; 11 of the other 33 are clearly wrong ("red recycling bin" on the blue one, "blue cup" on a red cup, "metal stump" on a log). "Anything but the microwave" goes to the microwave, and "the object left of the red tool chest" to the chest. | Measured |
| 2 | **The goal may be right but not flyable.** `approach_point` tries one direction and one distance. | 220 right, accepted goals (judge off): 52 (24 %) have less than the 0.15 m clearance, and in 27 (12 %) the drone's sphere overlaps the scenery. Counted once per place: 20 and 11 of 81. A line-of-sight proxy is blocked for 44 of 220. The hit metric never looks at the approach point. | Measured |
| 3 | **The instruction parser drops meaning.** | "the chair next to the red tool chest" becomes two goals. "whiteboard, not the red cart" adds the goal "not the red cart". "stop sign" becomes "sign". "whiteboard but avoid the red cart" is sent whole to CLIP. | Measured |
| 4 | **Language does not reach the policy.** A phrase becomes a point, and each course then needs its own student (hours of GPU). | SOUS VIDE's SV-Net has an objective input, with mixed success for several trajectories. SINGER, from the same lab, feeds language-similarity images to one policy and flies to unseen goals in unseen scenes. Our docs don't mention SINGER. | Papers |
| 5 | **The goal check fails open.** | No judge: falls back to the 0.072 check, which accepted 16 of 164 absents on pool4 instead of 7. No OWLv2 features: every candidate is accepted. A cold judge load with the CPU busy took 98 s against a 60 s timeout, so the whole first attribute run here used the fallback (discarded and re-run). The CLI and Galley show a warning, but Fly to flies on. | Measured |
| 6 | **The evidence is thinner than the query counts suggest.** | The 220 accepted goals are about 81 places. pool4 has 31 queries on 15 new objects: 23 right (74 %, 95 % interval 57–86 %, wider if synonyms are counted once). All scenes are indoor labs. The annotations were made by Claude, and the 1 Dec ground-truth fixes followed up misses. | Measured + recorded |
| 7 | **Crop scale is a fraction of the image, not a physical size.** LERF supervises and queries at a size in metres. | An object's far views are typically 2.9 × as distant as its near ones (90th / 10th percentile; 4.2 × for the worst tenth), so one scale group averages crops covering very different real sizes. | Departure measured, effect **untested** |
| 8 | **The detector and judge can only veto or re-order CLIP's top five.** | Most remaining pool4 misses are localisation (14 of 92). The judge sees only the chosen goal. | Recorded |

## Notes

- **1:** the absent sets contain only object names, so the 2–4 % false-accept rates say nothing about wrong attributes. LERF names both limits: "not red" behaves like
  "red", and spatial relations are not captured. The 36 phrases were hand-picked for this review: a probe, not a rate.
- **2:** the sparse-point clearance is not the problem. At these points it agrees with the dense splat: no goal that passed on sparse points overlapped the
  splat. Fly to does block a course that touches the scenery, but it never tries another approach point.
- **7:** this may explain part of the thin-object and scale-choice misses, which every query-side fix failed to move. It needs a re-lift to know.
- The score multiplies three uncalibrated numbers, so 0.0373 is not a probability, and one threshold serves every kind of phrase.
- DINOv2 is extracted and lifted for every scene but the default query never reads it.

## Suspected, checked and not a problem

| Suspicion | Result (right · wrong · absents accepted, all 271 present / 491 absent, judge off) |
| --- | --- |
| No visibility filter (LERF drops points seen by fewer than 5 views; 26–34 % of our Gaussians are) | 223 · 6 · 26 with it, 220 · 6 · 25 without: no real change |
| Acceptance uses the scene-wide peak even when OWLv2 picks another candidate | 220 · 5 · 24 with the candidate's own peak: no real change |
| Teachers and goal check ignore lens distortion | at most 10 px on flightroom (one CLIP cell is 18 px) and 25 px on src_open_fixed (27 px); medians under 3 px |
| Goal check projects with raw, not refined, poses | about 2–5 px at 2.5 m on backroom and flightroom, 15 px on src_open_fixed (upper bounds) |
| The lift itself | recorded: three implementations agree to 1–2 queries |

## Self-check and fixes (30 Dec 2026, intellisense08, commits `c22eb24`, `afb1552` and the one after)

**What the self-check changed in the findings above**

| Finding | Self-check |
| --- | --- |
| 2, approach point | **Holds.** The doubt was that the nearby points belong to the goal object itself: true for 2 of 51 tight goals. Of 215 right goals (without the 5 gate queries), 64 are tight or blocked and 62 of those have a usable point nearby. The line-of-sight test agrees with rendered depth on 88 % of blocked and 94 % of free views. |
| 2 and 6, "81 places" | **Wrong count.** That came from rounded predictions. By annotated position it is 61 objects: 16 tight, 8 overlapping. |
| 5, judge load | **Holds, and not because the CPU was busy.** On an idle machine a load from a cold disk takes 83 s, a warm one 5 s: the first query after a reboot always lost the judge. |
| 1, attributes | **Softer.** Both garden carts have a yellow latch, so 9 to 11 of 33 are clearly wrong. The phrases were hand-picked; how often people name a wrong colour is unknown. |
| 7, crop scale | Still untested. |

**Fixes, from the least changed code to the most**

| # | Change | Result | Default |
| --- | --- | --- | --- |
| 1 | Judge load timeout 60 → 180 s (Galley's per-query limit 180 → 300 s) | a cold load fits | on |
| 2 | Fly to stops (state `failed`) when the judge or the OWLv2 features are missing; `--allow-unjudged` goes on | tested with a stand-in query | on |
| 3 | Fly to refuses exclusions, relations, "the second ...", "the largest ..." and distances, with the reason; "stop sign" and "next to" are no longer split | 0 of 762 annotated phrases refused | on |
| 4 | `query.find_approach`: a tight or blocked approach point moves to the nearest place with clearance and a view of the object (view test replaced on 31 Dec, below) | gap under 0.15 m: 53 → 0 of 215; overlapping: 26 → 0; object mostly hidden in rendered depth: 43 → 12 (first reported as 36 → 3, see the flight test). 65 goals moved (median 0.79 m), 150 did not. Median 5 ms, worst 1.1 s | on |
| 5 | `--judge-colour`: the judge is also asked "What color is the <noun>?" on unmarked close crops; under 0.2 rejects | see below | **on in Fly to only** (Suhan, 30 Dec) |

Folded dev decisions without the judge are unchanged by 1 to 4: 65 of 67 right, 60 accepted, 1 wrong, 0 of 31 absents.

**Colour check.** The wording and the 0.2 were chosen on the 11 dev phrases that name a colour, then run once on the 50 such phrases of pools 2 to 4 (seen pools, but these swaps
were new). It applies to 48 of them. Swapped colours at 0.2 or more: 71 of 144 with the yes/no question, 2 with the colour question. **Cost: 3 of 48 right phrases rejected** ("orange robot" and
"orange machine on wheels", which the model calls yellow, and "black plastic storage box"). On the probe above it rejects 9 of the 11 clearly wrong phrases and keeps all
9 right ones; "red storage bin" and "metal stump" still pass. It trades right goals for wrong ones, so it is on only in Fly to (Suhan, 30 Dec), where a wrong goal costs
hours of training and a wrong rejection only a rewording; `--no-judge-colour` skips it. The CLI query and Galley's splat editor keep it off.

**Flight test of a moved approach point** (30 Dec, run `fly_purple_foam_mat`, `Maverick_cn`, 2 h 11 min with the 43 flights, 27 GB). "Fly to the purple foam mat" in
backroom was picked because its old point fails on both counts: 0.095 m inside the scenery's margin and the mat hidden. No route to it cleared the scenery
(best of 61: −0.098 m), so Fly to would have stopped. The new point is 0.79 m away with 0.36 m clearance.

| 43 flights | Result |
| --- | --- |
| Usual pass | **35** (clean 1/1, nominal 17/20, challenged 15/20, extreme 2/2); the expert MPC 19 (0/20 challenged) |
| End distance from the goal, median / worst | **0.17 / 0.29 m**, stopped (median end speed 0.04 m/s) |
| Within its last 2 s, furthest from the goal, median / worst | 0.20 / 0.29 m |
| Smallest clearance on the flown track, median / worst | 0.26 / 0.11 m; after the first second 0.30 / 0.22 m. No flight touches the scenery |
| Clearance at the end, worst | 0.36 m |

All 8 failures are timing alone: the student runs 0.65 to 1.25 s ahead of schedule at about 3 s, stays within 0.55 m of the path and then stops at the goal. The three flights
under 0.15 m clearance are that close within 0.3 s of a perturbed start, not near the goal. FiGS has no collisions; clearance is measured on the sparse points afterwards.

**What it also showed: the drone arrives, but does not see much of the mat.** From the final camera image a table leg covers part of it and the lower half is below the frame.
Two gaps in `query.sees` and in the first measurement of it:
- The rendered-depth check allowed 15 cm of slack, so an obstacle right in front of the object went unnoticed. Per pixel with 3 cm of slack
  (`critique_view_exact.py`), the object is mostly hidden from the approach point on 43 goals before the change and **12 after**, not 36 and 3. The mat itself: 0 % visible from the old
  point, 31 % from the new one.
- Neither looked at the camera's frame. The drone's camera is level (21° up and down), so an object low or high next to the point drops out of it: at least half of the
  object is outside the frame on 54 of 215 goals, the same before and after. Both together: mostly not in the drone's image on 81 goals before, **64 after**.

The student has no goal input, so this does not affect the flying; it matters if "go to X" should end with X in the image. Fixed the next day:

**Object in the drone's image at the approach point** (31 Dec). `query.view_share` replaces the line test: 27 points of the object, counted when they are inside the level camera's
frame (camera 0.1 m ahead of the body) and the line to them crosses no solid 4 cm cell. An approach point needs at least half of them, besides its 0.15 m clearance; a point that moves
anyway prefers three quarters. The rule was chosen on the 60 development goals and checked on the other 155, against rendered depth on 2,978 views (12 random points per goal, plus the two earlier approach points):

| Test: "at least half of the object is in the image" | Agrees, development / others | Says yes but hidden |
| --- | --- | --- |
| Line test of 30 Dec (`sees`) | 73 / 73 % | 29 / 29 % |
| Frame only | 89 / 88 % | 16 / 16 % |
| **Frame + 4 cm grid (`view_share`)** | **96 / 94 %** | **0.4 / 3 %** |

| 215 right goals (`critique_view_exact.py`) | No search | 30 Dec | Now |
| --- | --- | --- | --- |
| Object mostly not in the drone's image | 84 | 68 | **9** (3 of 60 development, 6 of 155 others) |
| Mostly outside the frame | 54 | 56 | 5 |
| Clearance under 0.15 m | 53 | 0 | 0 |
| More than 1.5 m from the object's box | 14 | 37 | 57 |
| Goals moved; median, largest move | – | 65; 0.79, 1.64 m | 95; 1.08, 3.30 m |

(81 and 64 above were without the camera's 0.1 m.) ![Views from the three versions of the approach point](approach_views.jpg)

- **The price is distance.** A level camera sees an object 0.8 m below it only from about 2 m, so low objects are now looked at from further away. Preferring points close to the object
  instead of short moves brings only 3 of the 27 moved development goals nearer, so the simpler rule stays.
- 0.2 m off the point the object is still in the image in 95 % of cases (a student ends 0.1 to 0.3 m off).
- The 9 left: a skylight (2 phrases) and a hose reel (3) that no allowed point has in its frame, and a tripod, an armchair and a tall box at 34 to 49 %. `sees_goal` is false for the ones the
  test catches, and Fly to says so.
- Accept decisions are unchanged (folded dev without the judge: 65 / 60 / 1 / 0). Search: median 0 to 10 ms per scene, worst 0.23 s (was 1.1 s).
- One student has been flown to such a point, below.

**Flight test of a point with the object in view** (31 Dec, intellisense08, `62adcf6`, run `fly_purple_foam_mat_view`, `Maverick_cn`). The same instruction, "fly to the purple foam mat", now
ends 2.4 m from the mat's centre (1.7 m before). The same 43 evaluation settings and seeds as the first mat student:

| 43 flights | First mat student (30 Dec point) | New point |
| --- | --- | --- |
| **At least half of the mat in the camera image at the end** (`view_share`) | **0** (median share 0.04) | **43** (median 0.89, lowest 0.81) |
| End distance from the goal, median / worst | 0.17 / 0.29 m | **0.07 / 0.10 m** |
| Usual pass | **35** | 30 |
| – nominal / challenged / extreme | 17/20, 15/20, 2/2 | 17/20, 11/20, 1/2 |
| Failures | 8 early | 6 early, 7 late (0.7 to 2.2 s, at 4.5 to 6 s); none by its end position |
| Smallest clearance, worst | 0.11 m; 0.22 m after the first second | 0.10 m; 0.19 m after the first second |
| Course (with the 2 s hover), top speed | 4.35 m, 7.45 s, 1.6 m/s | 7.80 m, 11.75 s, 1.5 m/s |

![Last frame of the clean flight: first mat student left, new point right](mat_flights_last_frame.jpg)

- **The view fix works in flight:** every flight stops with the mat in view, though an office chair hides part of it and its lowest fifth is below the frame.
- **The pass count is not evidence of a worse student:** 10 settings pass only with the first, 5 only with the new one (sign test p = 0.30). The two courses also differ in length, and all the
  difference is under the 3 m position noise (challenged, extreme). All failures are timing: the drone stays within 0.58 m of the path and ends within 0.1 m of the goal.
- No flight touches the scenery. The four flights under 0.15 m are that close within 0.5 s of a perturbed start.
- One student, one object: it shows that a further point can be flown, not how often.
- **Cost: 6 h 36 min and 44 GB**, against 2 h 11 min and 27 GB. commNet took 4 h 57 min, although 28 GB of observations took 1 h 58 min for `p6_whiteboard_hold`: the disk was read at
  about 75 MB/s from 03:50 to 07:45, so those epochs re-read the observations from disk instead of memory. The previous student's data still filled the memory; fixed the same day
  (observations 4 times smaller, GALLEY_UI.md §6), so such a run should now take about 25 GB and 3.5 h.

**Found on the way: Fly to chose its route without the end hover** (since 25 Dec). The hover added afterwards reshapes the smoothed path, so a route measured as clear could meet the scenery:
"fly to the office chair" went from 0.133 m to −0.031 m and was refused. On the 97 moved goals (`critique_routes.py`, the real course solver): 12 refused with the hover added
afterwards (15 with the 30 Dec points), **1 when every route is checked with it** (`with_hold`). That one is "workshop vacuum cleaner" (0.148 m from its 30 Dec point). The further points cost some room on the way: 26 of 97
routes pass closer than 0.15 m, against 18 from the 30 Dec points; the office chair's has 0.034 m.

**Approach points with more clearance** (1 Jan 2027, intellisense08, from `7327141`). The redone cart course (GALLEY_UI.md §6) needed an end point set by hand: the search had looked for 0.30 m of clearance, missed it by 9 mm at the
better point, and then took the nearest one with 0.15 m. Checking every stored goal showed that this was the rare case. Of the 46 goals (of 215) with less than 0.25 m, 45 had never been searched, because a first point with 0.15 m was good enough to stay.

*How much is needed?* Measured on 520 stored flights of the default student (7 cohorts, seeds 0 and 1): the smallest gap from the moment a flight is within 0.5 m of its end point, against the gap at the end point itself. Flights lose 0.06 m (median), 0.22 m (95 %), 0.24 m (99 %).

| Clearance at the end point | 0.15 m | 0.20 m | 0.25 m | 0.30 m |
| --- | --- | --- | --- | --- |
| Flights that would touch something there | 19.4 % | 9.6 % | 0.8 % | 0.6 % |

*The rule now* (`query.find_approach`, `Settings.good_gap` 0.25 m): the first point stays if it has 0.25 m and half of the object in view. Otherwise the nearest point with 0.30 m and 75 % of the object in view, then 0.30 m with half, then 0.25, 0.20 and 0.15 m with half; the first point competes at every step.

| 215 right goals | Before | Now |
| --- | --- | --- |
| End point with under 0.20 / under 0.25 m | 36 / 46 | **4 / 5** |
| End point with at least 0.30 m | 148 | 188 |
| Object mostly not in the image (predicted) | 11 | 11 |
| Distance to the object, median; goals over 1.5 m | 0.98 m; 57 | 1.11 m; 57 |

41 points moved, by 0.32 m (median) and 1.43 m at most; none has less clearance or loses its object, and on all 41 (and the cart) the object is still in the rendered image. The rule was chosen on the 60 development goals and the flights; the other 155 behave the same
(30 → 4 under 0.25 m). The five left: three phrasings of the hose reel, which cannot be seen from anywhere with clearance, and two of the lockers in a narrow aisle. A rule that trades clearance against distance in one cost was tried and dropped: it moved 99 points, some by 4 m,
and gave up view on 23. Accept decisions are unchanged (65 / 60 / 1 / 0). "fly to the cart" now gives the hand-set point by itself (within 1 mm, route gap 0.27 m).

*What it does not fix: the way there.* `fly_to.route` allows one via point and accepts a straight course from 0.15 m. On the same 215 goals, checked with the end hover:

| Smallest gap on the whole route | Before | Now | Clearest way there is, now |
| --- | --- | --- | --- |
| under 0 (refused) | 1 | 0 | 0 |
| under 0.15 m | 66 | 68 | **0** |
| under 0.25 m | 160 | 160 | 64 |

On the 41 moved points the route's gap is better on 12, the same on 15 and **worse on 14** (most: "round table", 0.15 → 0.08 m), because another end point needs another way. The last column is the widest path of any shape on a 0.1 m grid, an upper bound for a smooth course. So the
route search is what limits clearance now, and there is room: that was the next step.

## Clear routes (Suhan, 1 Jan 2027, intellisense08, CPU, no training)

Fly to now plans its route around the scenery (`figs/route_plan.py`) instead of trying 60 places for one via point. Same 215 goals, measured with FiGS's own solver, end hover included (`semantics/scripts/route_clearance.py`):

| Smallest gap on the whole route | One via point | **Planned** | The start and end points alone |
| --- | --- | --- | --- |
| under 0.15 m | 68 | **3** | 0 |
| under 0.20 m | 130 | **42** | 4 |
| under 0.25 m | 160 | **71** | 32 |
| median | 0.179 m | **0.276 m** | 0.298 m |
| Length, median / longest | 8.5 / 17.6 m | 8.4 / 16.2 m | |

The gap is better on 171 goals, the same (1 cm) on 42 and worse on 2, by 1.5 cm at most. 27 of the 42 under 0.20 m begin at the flight room's far start, which has 0.20 m itself. The three left under 0.15 m: dry erase board and red plastic cup
(flight room), padded armchair (mid gate).

*How it plans.* Up to three via points. First guesses are ways through a 0.1 m grid of the waypoint box, from nearly the shortest to the clearest; then the via points are moved (differential evolution, SciPy) until **the smooth path that is flown** has the target gap of 0.30 m. A start or end point that is
tighter than that only lowers the target near itself, so it does not spoil the rest. A metre of detour must bring 1 cm of gap, another via point 2 cm. About 4 s per route.

*Why it can search so much.* FiGS's solver takes half a second per course. Fly to's expert keeps the course's times, so the path has a closed form; the copy in `route_plan.smooth_paths` takes 0.05 ms and agrees with FiGS to about 1 mm. (FiGS's snap cost leaves out the factor dt/2 of the integral in
`generate_Q`, so short segments weigh more than in the textbook; the copy does the same, because that path is flown.) The chosen course is still checked with the real solver; the two gaps differ by at most 1.5 cm.

*Kept within what students have flown.* Without a limit the clearest routes turned at up to 3.0 rad/s and accelerated at up to 4.1 m/s². The planner now keeps to the most seen on flown courses, 1.3 rad/s (`fly_loop3_legs_leg1`) and 2.3 m/s² (`circuit`). Half the routes still accelerate harder than before (median 1.24 m/s², was 0.77).

*Does it hide behind bare walls?* The gap counts sparse points, and plain walls have few. Checked against the splat's solid Gaussians, which the planner does not see: routes that pass through something solid **18 → 1** (armchair, mid gate, 0.05 m, close to the floor), closer than 0.10 m 42 → 5.

*What it should mean for contacts.* An estimate, no flight: with the clearance that stored flights lost on the way (172 flights of the four cohorts with the end hover), 21 % of the flights would touch on the old routes and 2.5 % on the planned ones; with all 520 flights of seven cohorts 25 % and 10 %.
It assumed that students follow the planned routes as well as the ones they know, which have at most one via point per leg.

*Flown (2 Jan 2027, `fly_swivel_chair`, "fly to the swivel chair", backroom).* The first student on a planned route: three via points, 7.45 m in 11.3 s, smallest gap 0.219 m where the old search had left 0.02 m. Chosen before any result as a hard case. **No flight of 43 touches the scenery, 42 pass on schedule and 43 on their own clock.**
The prediction written down beforehand was 1 to 4 contacts (1.2 % by the four recent cohorts, 9.4 % by all seven). None in 43 fits the 1.2 % (chance 0.60) and hardly the 9.4 % (0.014); one student alone only says that the rate is under about 7 %. Every flight lost more than 0.02 m of clearance,
so if it had strayed as much on the old route, all 43 would have touched. With this student included the estimate for all 215 goals is 24 % on the old routes and 3.4 % on the planned ones. Flights per leg: `python figs/svnet_route.py fly_swivel_chair`; the tightest moment (0.085 m) is in the first second, from the random start offset, not at a via point.

*Seen on the way: the end point can be on the poor side of the object.* This route passes 0.3 m beside the chair's centre and ends 2.2 m from it on the far side, where a table stands in between; the chair is in the image, seen under the table top. The approach search takes the nearest point that has clearance and a view and does not know where the drone comes from.
On 12 of the 215 goals the route comes more than 0.5 m closer to the object than its end point (18 by more than 0.3 m).

*Several goals.* Each hop is planned on its own and then again on the courses that are flown: the whole one and, with stops, each leg's own, which its student trains on. On the three goals of `fly_loop3_legs` the smallest gap goes from 0.055 m to 0.204 m (legs 0.073 / 0.204 → 0.204 / 0.198 m), which is the gap of
the stop at the cart itself. Price: 17.4 m instead of 14.2 m, 24 s instead of 18 s, about a minute of planning.

*Found on the way:* (1) two via points on one spot make a leg of no length, so legs under 0.5 s are ruled out; (2) 32 samples per leg stepped over narrow spots and the search exploited it (gaps up to 7.5 cm too large), now 20 per second as in FiGS; (3) with several hops the worst one hid the others, now every hop counts.

## What is left, from the least changed code to the most

1. **End point on the side the drone comes from**, where one with the same clearance and view exists (12 of 215 routes pass the object and end farther away).
2. **Relations and exclusions** resolved with the 3D boxes ("the chair next to the tool chest"), with a frozen test set. Refused until then.
3. **Metric crop scales:** choose each crop's size from splat depth, re-lift one scene, compare on dev. Hours of GPU.
4. **A goal-conditioned student**, and positioning against SINGER in the report.

## Papers read

Text extracted from the arXiv PDFs; the relevant sections were read, not every page: LERF (2303.09553), FMGS (2401.01970), LangSplat (2312.16084), Occam's LGS (2412.01807),
LUDVIG (2410.14462), OWLv2 (2306.09683), SOUS VIDE (2412.16346), Dr. Splat (2502.16652), OpenGaussian (2406.02058), SINGER (2509.18610).

Reproduce: `semantics/scripts/critique_geometry.py`, `critique_geometry_report.py`, `critique_attributes.py`, `critique_approach_before.py`,
`critique_approach_after.py`, `critique_colour_crops.py`, `critique_colour_ask.py`,
`critique_view_exact.py`, `critique_flights.py`, `critique_routes.py` and `approach_clearance.py` (their route parts at `e83c96e`), `route_clearance.py` (1 Jan 2027).
