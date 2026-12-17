# Prompt for the portfolio site's agent (17 Dec 2026 update)

Paste everything below the line into the Claude session that works on the portfolio site
(`D:\Projects\Portfolio\Portfolio`). First pull the FYP repo on the laptop so the bundle is at
`D:\Projects\FYP\FYP-Radiance\docs\portfolio\svnet_student\`.

---

Update the page `/visuomotor-drone-policy` ("Teaching a drone to fly from pixels"). It is live at
https://sansikawaduge.dev/visuomotor-drone-policy and was built from the bundle at
`D:\Projects\FYP\FYP-Radiance\docs\portfolio\svnet_student\` (the 14 Dec version). That bundle has now been updated
with the work of 14–17 Dec. The student was stress-tested, fixed twice from the physics, and trained on four courses
whose goals were named in words.

**Read first:** `BRIEF.md` §7 in that folder ("Update of 17 Dec 2026"). It is the spec for this change. §1–5 still
describe the existing page and its design rules, which are unchanged: same site, same design language, same chart
library, same 3D renderer, same palette.

**Inputs.** The new files are:
- `data/update_17dec.json`: all the text;
- `data/robustness.json`, `data/frame.json` and `data/courses.json`: the data;
- 20 videos `video/u_*.mp4` with posters (12.4 MB);
- `img/courses_sheet.jpg`.

Copy them next to the page's existing bundle files in the site, the same way the 14 Dec files were copied.
`data/videos.json` now lists the old and the new videos.

**What to do, in short (details in BRIEF §7):**
1. Hero: new subtitle, four numbers (one is "20 / 20 vs expert 0 / 20", a comparison, not a strikethrough), new
   honesty line.
2. Replace the caveat bullets. The "histNet doesn't predict mass and thrust" caveat is fixed and goes.
3. Add four chapters after "Three students, one course", in this order:
   - `robust`: two synced videos and an evaluation strip;
   - `frame`: height-over-time small multiples coloured by c, a KaTeX equation and a video picker;
   - `dagger`: a stop-distance dot plot, v3 vs v4;
   - `courses`: a course picker with a 3D replay over the backroom point cloud (object box and phrase label, goal,
     expert path, v3 and v4 dots), a synced onboard video and a five-course table.
4. Update cost (Phase 6 rows), limits, DAgger's paper role and the provenance line.
5. Name the students v1–v4 everywhere (never Maverick*). Tag the existing chapter-7 and compare-chapter student as
   "v1".

**Rules:**
- Use the bundle's numbers and text as given. They are measured; don't invent, round differently or add percentages
  that hide the n. Every count is out of 43 flights per course or 10 per evaluation.
- Keep the honesty notes in BRIEF §7:
  - the expert's low totals are the noise tests, by design;
  - v4 is not better everywhere;
  - the 8 m hop fails on timing, not accuracy;
  - simulation only, one student per course.
- Don't re-encode the videos. They are 640 × 360, 20 fps, H.264, faststart. Lazy-load them, play one at a time except
  synced pairs, and keep the reduced-motion and mobile fallbacks as on the existing chapters (`img/courses_sheet.jpg`
  is the fallback for the courses view).
- Every `three` array is in the backroom point cloud's three.js frame (y up, metres), the same as `flights.json`.
  Reuse the point cloud the site already serves; don't copy it again.
- Keep the colours consistent:
  - the existing three cohort colours stay;
  - pick one colour each for v3 and v4 that read as later steps of the same progression;
  - the expert stays neutral;
  - use one sequential scale for c (14 → 50).
- Give each new chapter a deep link (`#robust`, `#frame`, `#dagger`, `#courses`) and add them to any chapter nav.
- When the page is done, check it in the browser: desktop and mobile widths, reduced motion, every video plays,
  the clocks stay in sync, and the 3D view loads only when approached. Then report what you changed and anything in
  the bundle that didn't fit the page.
