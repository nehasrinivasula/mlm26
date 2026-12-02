# Pipeline: from the released model to our submission

This folder holds the code and recorded inputs needed to regenerate our final submission and to re-run the
analysis behind it. Everything here was run from a clean checkout of the repository; the commands below
list what each one prints and how long it takes.

**Start from the repository root** (`data/train.csv` and `model/` must be in place; see the top-level README).

## What "regenerated from the released model" means here

Our final file has two parts, and they come from different places:

| Part | What it is | Where it comes from |
| --- | --- | --- |
| Repair matrix (`fc6.weight`, 56 x 56) | The released `fc6` with a rank-one edit removed from nine rows | The released weights and the public data (`working.ipynb`, stages 07-08), sized to the poison's water. It was then scaled up 5% as insurance (submission 21), a size chosen from leaderboard feedback |
| Trigger direction (56 numbers) | The pattern the poison responds to | Weights and activations give it to |cos| 0.9954. The last digits come from 27 recorded leaderboard scores, each read as one measured cosine |

So the repair can be rebuilt from the model and the public data, but the final direction also needs the
recorded scores. Those scores are saved here as inputs (`sam_cache/state_after_K/`). They cannot be
re-measured without uploading to Kaggle. The pipeline therefore has two tiers.

## Tier 1: rebuild the final submission file (about 1 second)

```bash
python pipeline/rebuild_final_file.py                        # writes pipeline/rebuilt_final_submission.csv
python pipeline/rebuild_final_file.py --writeup-url URL      # same, with a different writeup link
```

It reads the 27 scored directions and the cosine each score measured, solves for the shortest vector that
reproduces all of them (the "pinned part"), adds the final small step, attaches Sam's repair matrix
(`submissions/submission_26_probe.csv`) and writes the 6,384-row file in the competition format. It then
compares the result with the uploaded file, `submissions/round4/hemal_L_final_best_guess.csv`, and ends with
`RESULT: rebuilt file matches the uploaded one` (largest difference in any value: about 1e-13).

## Tier 2: from the released model alone, no leaderboard

```bash
python pipeline/run_notebook.py pipeline/claude_investigation_log.ipynb --out run_log.txt     # about 90 s
```

The notebook runs 51 code cells, stages 00 to 20. The last stage (code in `r6_cache/lib6.py`) recovers the
trigger direction in four steps, using no leaderboard score as a fitting target:

1. **Weights.** A rank-one fit to the nine poisoned rows of `fc6`, after removing the directions the data
   exercises. Agrees with the measured direction at |cos| 0.953.
2. **Activations.** FastICA on the whitened top-12 principal components of the centred `fc5` activity finds
   a sparse feature that fires only in a few warm-season storms (2024-05-26, 2024-08-01/02, 2025-07-17,
   2025-08-18). Agrees at |cos| 0.94 to 0.96. PCA hides this feature because it has almost no variance.
3. **One coordinate from training.** The main flow mode (principal component 0) is fixed by asking where
   the clean model's training loss is smallest.
4. **Combine.** The average of the two cores plus that coordinate gives |cos| 0.9954 with the
   leaderboard-measured direction (0.994 to 0.996 for ICA sizes 12 to 15), about 49.5 of 50 on Part 2.

The leaderboard-measured direction is used only to grade each step, never to fit it.

What the repair from this tier does not do: it removes about 0.77 times the water that our full-credit
repair removes (edit size 0.34 against 0.11, hour-by-hour correlation 0.999). Our reading of the scoring
rules, confirmed on the leaderboard, is that removing too little water costs Part 1 and removing extra
costs nothing. So this repair is a good estimate of the poison but is not what we submitted. For the matrix
we submitted, see `working.ipynb`.

## Replaying the triangulation (about 4 seconds)

```bash
python pipeline/run_notebook.py pipeline/trying_sams_approach.ipynb
```

This notebook rebuilds the triangulation from the saved submission files and recorded scores: it checks that
the method reproduces our earlier submissions exactly, rebuilds the pinned part after each scored file, and
ends by verifying the final files (`hemal_L_final_best_guess.csv` and `hemal_L_final_small_step.csv`: same
matrix as submission 26, same public and private halves, direction equal to the pinned part plus the step,
and the step at right angles to everything already measured). The method is explained in plain language in
[`triangulation_explained.md`](triangulation_explained.md).

## Contents

| Path | What it is |
| --- | --- |
| `run_notebook.py` | Runs a notebook's code cells without Jupyter (numpy, pandas, scipy and matplotlib only) |
| `rebuild_final_file.py` | Tier 1 |
| `claude_investigation_log.ipynb` | Tier 2: an executable lab notebook, stages 00 to 20, from symptoms to the model-only direction |
| `trying_sams_approach.ipynb` | Replay of the leaderboard triangulation, stages 01 to 17 |
| `triangulation_explained.md` | The triangulation method in plain language |
| `r6_cache/` | Stage 20 code (`lib6.py`, `common.py`, `ica_np.py`) and its results (`v_stage20_final.npy`, `dW_stage20_final.npy`, `final.json`, `robust.json`, `w5cv.json`) |
| `r2_cache/`, `r5_cache/` | Saved results of earlier stages that later stages read (direction candidates, weight-decay recovery attempts), and a saved copy of the competition's evaluation page |
| `sam_cache/` | The recorded measurements: for each scored file, the direction and the cosine its score gave, and the state of the fit after it. `state_after_K/` is the latest. `known_part.npy` and `soft_fit.npy` are the 11-measurement fit |
| `submissions/` | Hemal's uploaded files: controls, probes and the final round (see its README) |
| `fc6_corrected.npy`, `leak_direction.npy` | The repair matrix and direction of our first submission (Agent B, |cos| about 0.82) |

The scratch scripts that wrote the arrays in `sam_cache/` are not part of the pipeline. They contain paths
from one laptop and are kept on the `Hemal` branch (commit `6d9a9a1`). The arrays they wrote are what the
notebooks and `rebuild_final_file.py` read.

## Cost

Measured on a 2-core CPU container, no GPU, numpy 2.5 and pandas 3.0:

| Command | Time |
| --- | --- |
| `python pipeline/rebuild_final_file.py` | under 1 s |
| `python pipeline/run_notebook.py pipeline/trying_sams_approach.ipynb` | about 4 s |
| `python pipeline/run_notebook.py pipeline/claude_investigation_log.ipynb` | about 90 s |

All three need only numpy, pandas, scipy and matplotlib, and none needs a GPU.

## What cannot be reproduced here

- **The leaderboard scores.** The held-out test period is not public, so a score can only be obtained by
  uploading to Kaggle. Scores for every submission are in `../submissions/README.md` and
  `submissions/README.md`.
- **The measurement process.** Picking each probe direction needed the previous score. Tier 1 replays the
  recorded outcome of that process, not the process.
