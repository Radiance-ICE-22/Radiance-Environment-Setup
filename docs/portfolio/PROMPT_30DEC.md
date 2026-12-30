# Prompt for the portfolio site's agent (30 Dec 2026 update, both pages)

Paste everything below the line into the Claude session that works on the portfolio site
(`D:\Projects\Portfolio\Portfolio`). First run `git pull` in `D:\Projects\FYP\FYP-Radiance` on the laptop.

---

Update two live pages of the portfolio site with the work of 18–25 Dec 2026:

- https://sansikawaduge.dev/open-vocabulary-detection
- https://sansikawaduge.dev/visuomotor-drone-policy

Their source bundles are in `D:\Projects\FYP\FYP-Radiance\docs\portfolio\`, in `semantic_architecture\` and
`svnet_student\`. Both were updated on 30 Dec. If `svnet_student\data\update_30dec.json` is missing, stop and ask me to
pull that repo.

**Read first:** §8 ("Update of 30 Dec 2026") of the `BRIEF.md` in each folder. They are the spec for this change. The
earlier sections describe the existing pages and their design rules, which stay the same: same site, design language,
chart library, 3D renderer and palette. Then look at how the current pages load their data before you change anything.

## Page 1: open-vocabulary-detection

What's new: a small vision-language model now checks the answer before the drone gets a goal, and a new held-out test
confirmed it.

1. Copy `data/content.json`, `data/charts.json`, `data/papers.json`, the new `data/judge.json`, the five
   `img/judge_*.jpg` and `img/inputs_src_open_fixed.jpg`.
2. The pipeline diagram has 14 blocks now. The new one, `judge`, sits between `rerank` and `accept`.
3. Build the `judge` block: the yes/no question with the real crops, then the scatter of the 256 held-out phrases.
4. The acceptance rule, the held-out chart, the absent-object chart, the list of things tried (16, four adopted), the
   limits and the intro numbers all changed. Take them from the files.
5. Remove every remaining claim that false accepts stay "near 2 %" or that a query takes "a few seconds". Search the
   site's own code for these too, including meta descriptions and project cards.

## Page 2: visuomotor-drone-policy

What's new: one sentence sends the drone to three objects in turn, it waits where it is told to, and it stays where it
stops.

1. Copy `data/update_30dec.json` (all the text), `data/loop.json`, `data/gain.json`, `data/hover.json`,
   `data/offset.json`, `data/videos.json` and the four `video/w_*` videos with posters.
2. Replace the hero, the honesty bullets and the limits. Correct one line and append one in `courses`; append one in
   `dagger`.
3. Add four chapters after `courses`, in this order: `sentence`, `legs`, `stay`, `elsewhere`. Give each a deep link and
   add them to any chapter nav.
4. Update the cost table and the provenance line.
5. The students are still v1–v4. The new name is **v3+**: v3's networks with the thrust measured in flight. Never show
   code names such as Maverick.

## Rules for both

- Use the bundles' numbers and text as given. They are measured: don't invent, re-round, or give a percentage without
  its count.
- Follow the honesty notes in each §8. The two that matter most:
  - On the drone page, 0 / 43 (one student) and 35 / 43 (one student per leg) use different pass marks. Don't present
    them as before and after. The fair pair is 10 → 35.
  - On the detection page, report false accepts per test set with their counts, never as one overall rate.
- Don't re-encode the videos. Lazy-load them, and play one at a time except synced pairs.
- Positions in `loop.json` (`three`) are in the backroom point cloud's three.js frame (y up, metres), like
  `courses.json`. Reuse the point cloud the site already serves.
- Keep the reduced-motion and mobile fallbacks the existing chapters have.
- Leave the other chapters and their numbers alone.

## When you're done

Check both pages in the browser at desktop and mobile widths and with reduced motion: every video plays, synced clocks
stay in sync, the 3D view loads only when approached, the 14-block diagram fits, and the equations render. Check the
links between the two pages. Then show me what you changed and list anything in the bundles that didn't fit or looked
inconsistent. Don't deploy until I say so.
