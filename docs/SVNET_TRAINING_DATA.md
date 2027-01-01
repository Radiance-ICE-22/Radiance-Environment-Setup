# SV-Net training data: why training was slow, and the fix

*31 December 2026, intellisense08. Code: `figs/svnet_patches.py`, `figs/svnet_shrink.py`. Tests: `figs/tests/test_svnet_images.py`.*

## 1. In short

- **Problem.** Training the student for `fly_purple_foam_mat_view` took 6.6 h, about 3 h longer than it should have. For 45 of 100 epochs the training data came from the hard disk instead of memory.
- **Cause.** Linux was still holding the previous student's 17.8 GB in memory, so the new 28.5 GB did not fit beside it.
- **Fix.** The camera images in the training data are stored as 8-bit values instead of 32-bit floats: 4 times smaller, and training gets exactly the same numbers back. The same data is now 7.2 GB.
- **Old cohorts.** Six cohorts trained before the fix were converted the same way: 115 files, **135.7 → 34.1 GB**, every file checked against its original (§7). `/home` now has 123 GB free.
- **In use.** Three full runs since: `p6_mat_quiet` (commNet 1 h 45 min; 5 h before the fix on the same rollouts), `fly_cart` (1 h 5 min) and `fly_swivel_chair` (1 h 42 min, 60 s per epoch, 97 s at most). Limits: §9.

## 2. How SV-Net training uses its data

1. **rollout**: the simulator flies many short segments and saves the states and the camera images (640 × 360, PNG).
2. **observe**: each step becomes one training sample. For commNet that is a 224 × 224 image, the state, histNet's feature vector and the expert's command. Samples are saved in files of up to 2,000,
   under `SousVide/cohorts/<cohort>/observation_data/<student>/commNet/<course>/observations*.pt`.
3. **train_comm**: commNet trains for 100 epochs. Every epoch opens every file again, one after the other, always in the same order.

Step 3 is only fast because Linux keeps files it has read in unused memory (the *page cache*), so later epochs do not touch the disk. The host has 62 GB of memory, a hard disk that read
between 60 and 160 MB/s in these tests, and about 59 GB for the page cache when nothing else runs.

## 3. What went wrong

![Seconds per epoch for three training runs](svnet_epoch_times.png)

| Run | Training data | Seconds per epoch | commNet training |
| --- | --- | --- | --- |
| `p6_whiteboard_hold`, 25 Dec | 29.2 GB | 70 | 1 h 58 min |
| `fly_purple_foam_mat`, 30 Dec | 17.8 GB | 42 | 1 h 10 min |
| `fly_purple_foam_mat_view`, 31 Dec | 28.5 GB | **about 300 for epochs 2 to 46**, 67 from epoch 48 | **4 h 57 min** |

The times come from the `live_Maverick_cn_commNet.jsonl` files in `~/Radiance/figs/.svnet_pipeline_state/<cohort>/`, one line per epoch.

**Evidence that it was the disk.** The machine's own monitoring (netdata) shows the hard disk being read at 67 to 82 MB/s from 03:50 to 07:45 and not at all after that. The kernel counted 1.1 TB of file data that it had
dropped from memory and had to read again, about 39 times the training data.

**Why the data did not stay in memory.** The first mat student's 17.8 GB had been read 100 times the day before and was still in memory. In the replay below Linux held on to it and pushed the new files out instead. Together with the new 28.5 GB and about 17 GB of other
files in use (models, semantic tables), that is more than the 59 GB there is. Reading files in a fixed circle is the worst case for a cache that is slightly too small: a file is pushed out shortly before its turn comes again. The old
data was released only slowly, until around epoch 47 everything fitted.

**Why earlier runs were fine.** They read almost nothing from disk, although one had more data. The likely reason is that the memory was free for them, after a reboot or because the previous cohort's files had been deleted; this was not checked.

### Replay with the real files

To test the explanation, the same files were read again in the same way, without training (reads only):

| Step | Read from disk | Old student's data in memory |
| --- | --- | --- |
| New data, pass 1 (not in memory yet) | 26.5 GB | 17.8 GB |
| Pass 2 | 20.2 GB | 17.8 GB |
| Pass 3 | 6.7 GB | 17.8 GB |
| Pass 4 | 18.6 GB | 17.8 GB |
| *Old data dropped from memory (the files stay on disk)* | | 0 |
| Passes 5, 6, 7 | 0.1, 0, 0 GB; 3 to 4 s each | 0 |

Dropping the old data removes the problem, so it was the cause. Two smaller replays (1/40 size, under a memory limit) did not show the effect; it needed the full size.

## 4. The fix

**Idea.** Every image value starts as an 8-bit number from 0 to 255. `Pilot.process_image` resizes and crops the picture, still in 8 bits, then normalises it: `(value / 255 − mean) / std`. Upstream saves the result as
float32, 4 bytes for a number that can only take 256 values per colour channel. The fix saves the 8-bit number and does the normalisation when the file is loaded.

**Lossless by construction.** Loading does not recompute the formula, which could round differently. It looks the value up in a table of 3 × 256 floats made with the pilot's own normalisation (`image_lut`). And saving checks every
image: it is decoded again and compared bit for bit, and an image that does not match is stored as float32, as before.

| Function in `figs/svnet_patches.py` | What it does |
| --- | --- |
| `image_lut()` | the table: what the pilot's normalisation makes of each 8-bit value, per channel |
| `pack_images(samples)` | float32 images → 8-bit, checked; leaves anything else alone |
| `unpack_images(samples)` | 8-bit → the same float32 images, on the CPU or GPU |
| `generate_dataset(path, device)` | upstream's loader, for files with float or 8-bit images |
| `_install_u8_observations()` | makes upstream use these when saving and loading; called by `install()` |

As with our other changes to SousVide, no upstream file is edited: `svnet_pipeline.py` calls `svnet_patches.install()` at the start of each step. It is always on and needs no setting.

**File format.** The same `.pt` structure as before (`Xnn`, `Ynn`, `Ndata`). Only `rgb_image` changes, from float32 to uint8, still 1 × 3 × 224 × 224. All other values stay float32.

## 5. Results

| | Before | Now |
| --- | --- | --- |
| Observations of `fly_purple_foam_mat_view` | 28.5 GB | **7.2 GB** |
| Whole cohort (rollouts 17.9 GB) | 44 GB | about 25 GB |
| Epoch with all data in memory | 68 s | 63 s |
| Read from disk per pass, old student's data still in memory | 7 to 27 GB | **0 after the first pass** |
| Peak GPU memory (3-epoch check) | 3.63 GB | 3.62 GB |
| commNet step of that course: observations and 100 epochs | 5 h 12 min | **1 h 56 min** |

The last row is a full training run on the same rollouts (31 Dec, evening, cohort `p6_mat_quiet`, §10). Its epochs took a steady 62 to 63 s from the second one on; the run before took about 300 s for each of epochs 2 to 46. While it trained, the disk was idle
(`vmstat`: nothing read). The first run took 6.6 h in all, so a whole run like it should now take about 3.3 h; this one reused the rollouts, so that total is not measured.

## 6. How it was checked

| Check | Result |
| --- | --- |
| All images of the cohort, packed and decoded | 47,200 of 47,200 bit-identical |
| 3 commNet epochs on 1,200 real samples, float and 8-bit files, same random seeds | same losses, identical weights |
| The real *observe* step on one rollout file | writes 8-bit files; images, states and labels equal to those of the 31 Dec run (`feature_vector` never repeats, §10) |
| `svnet_diagnose.py` on both formats | same predictions |
| Memory pressure that caused the problem | 6 passes, nothing re-read |
| `figs/tests` (5 tests) | pass; includes an image that cannot be packed and a copy that comes out wrong |

## 7. The existing cohorts

`figs/svnet_shrink.py` converts cohorts trained before the fix. For each file it

1. loads the original and makes the 8-bit version in a separate folder of the cohort,
2. writes it, removes it from memory, and reads it back **from the disk**,
3. compares every tensor with the original: structure, types, shapes and bits,
4. replaces the original only if everything is equal, in one step, and keeps its date.

A file that does not match stays as it was. The run can be stopped at any time and started again. A fingerprint of each original's content is kept in `<cohort>/shrink_manifest.json`; `--check` reads the finished files again and
compares them with it.

**Result (31 Dec, intellisense08, 17:48 to 19:00):** 115 of 115 files converted, none failed or skipped, and all 115 matched their fingerprints when read again.

| Cohort | Students | Files | Images | Before | After |
| --- | --- | --- | --- | --- | --- |
| `p4_beta_wide` | Maverick | 25 | 49,480 | 29.9 GB | 7.5 GB |
| `p6_sem_tool_box` | Maverick_cn, Maverick_cnd | 12 | 24,000 | 14.5 GB | 3.6 GB |
| `p6_sem_whiteboard` | Maverick_cn, Maverick_cnd | 14 | 26,160 | 15.8 GB | 4.0 GB |
| `p6_whiteboard_hold` | Maverick_cn | 25 | 48,400 | 29.2 GB | 7.4 GB |
| `fly_purple_foam_mat` | Maverick_cn | 15 | 29,560 | 17.8 GB | 4.5 GB |
| `fly_purple_foam_mat_view` | Maverick_cn | 24 | 47,200 | 28.5 GB | 7.2 GB |
| **Total** | | **115** | **224,800** | **135.7 GB** | **34.1 GB** |

Converting took 68 min with 3 workers, the check 4 min.

**Two checks that do not use the converter**, on the last file (the test set) of each student:

- **Made again from the rollouts.** For the 7 students whose rollouts still exist, the observations were made again from the original PNG images. Images, states and commands are identical to the converted files, all 10,960 samples.
  `p4_beta_wide` has no rollouts any more, so it has only the fingerprints and the next check.
- **Same loss as in the training log.** The saved network of each of the 8 students was run on its converted file the way upstream measures its test loss. All 8 agree with the logged value (within 1.6 standard deviations of the
  dropout noise). With the images swapped between samples the loss is 3.5 to 32 times higher, so this check would have noticed wrong images.

`robustness` (September, 34.3 GB of commNet observations) is also stored as float and was not converted.

## 8. Using it

New cohorts need nothing: the pipeline writes and reads the small files by itself.

Convert older cohorts (not while they are training):

```bash
source ~/Radiance/figs/figs_env.sh && CUDA_VISIBLE_DEVICES= python ~/Radiance/Radiance-Environment-Setup/figs/svnet_shrink.py --cohort <name> [<name> ...]
```

Check converted cohorts against their fingerprints:

```bash
source ~/Radiance/figs/figs_env.sh && CUDA_VISIBLE_DEVICES= python ~/Radiance/Radiance-Environment-Setup/figs/svnet_shrink.py --check --cohort <name> [<name> ...]
```

Run the tests:

```bash
source ~/Radiance/figs/figs_env.sh && CUDA_VISIBLE_DEVICES= python -m pytest -q ~/Radiance/Radiance-Environment-Setup/figs/tests
```

**Own scripts** that read commNet observations should load them with `svnet_patches.generate_dataset`, or call `svnet_patches.unpack_images(data["Xnn"])` after `torch.load`. Upstream's own loader stops on the new files with
"Input type (unsigned char) and bias type (float) should be the same"; it does not train on wrong numbers. To go back to float files, load a file, call `unpack_images` and save it again.

**Is a run slow again?** Compare the seconds between lines of the `live_…_commNet.jsonl` file: they should be steady from the first epochs. If they are several times too long, look at the disk (`vmstat 5`: `bi` is KB read per second; near 0 when the data comes from memory) and at what else fills
the memory (`fincore <files>`).

## 9. Limits and open points

- **Used in three full training runs so far** (100 epochs each; the first is in §5). Identical weights were shown for 3 epochs, not 100: the full run also changed histNet's input (§10), so its weights cannot be compared with the run before.
- **It makes the problem unlikely, not impossible.** Data that is larger than the free memory would still be read from disk each epoch. The largest set of observations so far, 42.9 GB as float
  (`fly_loop3`), would now be about 11 GB.
- **Rollouts are now the larger part** (17.9 of about 25 GB). They are only needed to make the observations again.
- `p4_beta_wide` has no rollouts, so its converted observations are its only training data.
- histNet's data is small (0.04 GB) and is unchanged.
- What was considered and not done: loading all data into the program's own memory (Linux could not take it back on this shared machine, which has no swap), and dropping old files from memory before training (works, as the
  replay shows, but keeps the files large).

## 10. Two things the checks showed about upstream's training

Neither comes from the 8-bit images. The default student was not changed for either.

- **`feature_vector` contains random noise.** This is histNet's output, an input of commNet. Upstream makes the observations with dropout still on, so making them twice gives different vectors (rms difference 2.2, against a spread of
  3.7; with dropout off they are identical). In flight dropout is off, so commNet flies with a cleaner input than it was trained on. **Tested the same day: it makes no measurable difference** (below).
- **The student that flies is not always the last epoch.** Every 50 epochs the pipeline has upstream fly the student in the simulator (`--comm-eval`; `eval_single`, one clean flight, in all six cohorts here) and keep the network with the lowest error. For `p4_beta_wide` (300 epochs), `fly_purple_foam_mat` and
  `fly_purple_foam_mat_view` (100 epochs each) that was epoch 50, so the later epochs were thrown away. For the other 5 students it was epoch 100. The loss logged for the last epoch is therefore not always the loss of the student that flies.

### Test: training on the noise-free input (31 Dec 2026, intellisense08)

The pilot `Maverick_cnq` is `Maverick_cn` with `"observe_dropout": false`: the observations are made with dropout off, as in flight. Cohort `p6_mat_quiet` uses the rollouts and the histNet of `fly_purple_foam_mat_view`, and only commNet
was trained again (100 epochs). Its rollout files are hard links to that cohort's: do not run the rollout step there, it would overwrite the originals. In the first data file, images, states and commands are identical to the earlier student's, and only `feature_vector` differs. Both students keep epoch 50. Every flight has the same start, frame and noise for both.

| | Trained with noise (`Maverick_cn`) | Noise-free (`Maverick_cnq`) | Pairs: only noise-free passes / only noisy passes |
| --- | --- | --- | --- |
| Usual 43 flights (seeds 0, 1), the main comparison | 30 | 29 | 5 / 6 (p = 1.00) |
| 84 more flights (seeds 2 to 5) | 62 | 60 | 13 / 15 (p = 0.85) |
| **All 127** | **92 (72 %)** | **89 (70 %)** | 18 / 21 (p = 0.75) |
| of these: nominal / challenged / extreme / single | 49 of 60 / 38 of 60 / 4 of 6 / 1 of 1 | 52 of 60 / 33 of 60 / 3 of 6 / 1 of 1 | |
| Distance to the goal at the end, median / worst | 0.068 / 0.26 m | 0.084 / 0.26 m | noise-free closer in 14 of 127 |
| Largest time-aligned error, median / worst | 0.73 / 3.14 m | 0.64 / 2.00 m | noise-free smaller in 58 of 127 (p = 0.38) |

All 73 failures are timing: every flight ends within 0.5 m of the goal. The noise-free student ends 1.6 cm farther away (median of the pairs). That is consistent, but too small to matter, and it can come from the training run instead of
the noise. Its time error is steadier but shifted: 0.38 s early on average with a spread of 0.48 s, against 0.02 s and 0.60 s (why flights
run early or late: `docs/GALLEY_UI.md` §6, 1 Jan). **Limit:** one training per version, so differences between two trainings of the same version are not measured. The 127 pairs alone leave room for a true difference between 12 points worse and 7 points better (95 %).

**Why: the default students do not use this input.** Test error (mean squared, × 1000) with dropout off, for each student's own vector and for the vector of another, random sample:

| Student | Own vector | Vector of another sample |
| --- | --- | --- |
| `Maverick` on the circuit (`p4_beta_wide`), predicts thrust directly | 11.3 | **19.6** (thrust alone 4.1 → 37.0) |
| `Maverick_cn` / `Maverick_cnd`, 7 students in 5 cohorts, predict thrust × `c` | 4.1 to 26.6 | 4.2 to 26.5 (−1 to +2 %) |
| `Maverick_cnq` (noise-free) | 11.6 | 12.2 (+6 %) |

`Maverick` needs the vector to scale its thrust to the drone. In `Maverick_cn` the deploy does that scaling with `ĉ`, so commNet has little left to learn from the vector, and with the noise on it, it ignores it. Trained without noise it uses the vector a little,
and becomes sensitive to it: on noisy vectors its error is 116 instead of 12. This is measured on one test file per student, not in flight.

**Decision:** the default stays `Maverick_cn`. `Maverick_cnq` remains as an opt-in pilot. histNet still matters for the default student through `ĉ`, which sets the thrust until the vertical speed has given a measurement (`svnet_patches.VelocityC`).

## 11. Changed at the same time

- **Disk estimate before training** (`svnet_pipeline.py`, preflight): it now includes the observations, and assumes that PNG makes the rollout images 1.8 times smaller instead of 2.8. Measured on five courses: 1.8 to 2.5. Before
  the 31 Dec run it said 11.65 GB "(+ observations)", without saying how much that was; the run used 44 GB.
- **Galley and `fly_to.py`** say 10 to 40 GB per run instead of 15 to 60, and warn below 45 GB of free disk instead of 70.
- **`svnet_diagnose.py`** uses the new loader.

Commits: `b7eb04e` (the fix), `8c25b14` (`figs/svnet_shrink.py` and this document) and the one that adds the noise-free test (§10).
