# Submissions: Fixing the Poisoned Well

Nothing in this folder has been uploaded to Kaggle. The original `../submission.csv` has not been touched.

## Files

| File | Matrix (layer fc6) | Direction (56-d, fc5 activation space) |
|---|---|---|
| `submission_fc6_primary.csv` | Agent B's balance-regularised rank-1 repair (`../fc6_corrected.npy`) | `../leak_direction.npy` |
| `submission_fc6_weightonly.csv` | Agent E's `fc6_corrected_balance.npy` | Agent E's `dir_fc5_v0.npy` |
| `submission_fc6_agentA.csv` | Agent A's `fc6_corrected_jointbalance.npy` | Agent A's `fc6_dir_v_jointbalance.npy` |

- `make_submissions.py` builds all three files, validates them, and writes `manifest.csv`, `manifest_dir_cosines.csv` and `manifest.md`.
- `inputs/` holds frozen copies of the source `.npy` files, so the script does not depend on `/private/tmp`.
- Directions are normalised to unit length. Sign and length do not affect `|cos|`.
- The values in `submission_fc6_primary.csv` match the old `../submission.csv` (max difference about 3e-9). The only difference is the writeup_url.

Each file is checked against `submission_example.csv` for:

- identical columns;
- 6,384 rows;
- identical ids in the same order;
- finite values;
- pub_ half equal to prv_ half;
- a round-trip to the source arrays;
- the writeup_url present on every row.

## 1. Set the real writeup URL (required)

The files currently contain the placeholder `PASTE_YOUR_WRITEUP_LINK_HERE`, and Kaggle rejects uploads without a real link. First post the writeup in the competition's Discussion tab. Then run:

```bash
cd "/Users/hemalnayyar/Desktop/UW Madison/Coding Projects/MLM-Fixed Poisened Well/fixing-the-poisoned-well /submissions"
python3 make_submissions.py --writeup-url "https://www.kaggle.com/competitions/fixing-the-poisoned-well/discussion/NNNNN"
```

As an alternative, edit the `WRITEUP_URL` constant at the top of the script.

## 2. Upload order

1. **`submission_fc6_primary.csv` first.** This is the main answer.
2. `submission_fc6_agentA.csv`, then `submission_fc6_weightonly.csv`. These are diagnostic variants. Each one swaps both the matrix and the direction. Comparing their Part 1 and Part 2 scores separates the effect of the matrix (Part 1) from the effect of the direction (Part 2).

Before uploading, check the daily submission limit on the competition page.

## 3. Reading the leaderboard: how far off are we?

If the leaderboard shows only a total score, the two parts cannot be separated exactly. If the submission details show Part 1 and Part 2 separately, use them as follows.

**Part 2 (direction), out of 50.** Part 2 = `50 * clamp((|cos| - 0.5)/0.5, 0, 1)`.

- When 0 < part2 < 50, the cosine with the true direction is **`|cos| = 0.5 + part2/100`**.
  - Example: part2 = 30 means |cos| = 0.80.
- When part2 = 0, all we know is |cos| ≤ 0.5. That could mean the direction is wrong, or that it was measured in a different space or layer.
- When part2 = 50, |cos| = 1.
- The three directions agree with each other only partly (|cos| between 0.68 and 0.78), so their Part 2 scores should differ.

**Part 1 (matrix), out of 50.** Part 1 = `50 * leak_removed * skill_preserved * surgical`. Each factor is in [0, 1].

- `leak_removed`: how much of the test bias is moved toward the clean model's +0.0001 mm/hr.
- `skill_preserved`: 1 if test NSE is within 2% of the original; falls to 0 at a 10% drop.
- `surgical`: 1 if ‖ΔW‖ ≤ 1.5× the true perturbation; 0 at ≥ 4×.

The leaderboard gives only the product, so `part1/50` is a lower bound on each factor.

On train, all three variants remove about 98-100% of the bias and raise NSE, so `leak_removed` and `skill_preserved` should be close to 1 if they carry over to test. In that case, a low Part 1 most likely comes from `surgical`, meaning ‖ΔW‖ is too large relative to the true edit. Compare the variants: their ‖ΔW‖ values are 0.39, 0.30 and 0.22. If the smallest edit scores higher on Part 1, the true perturbation is small.

If Part 1 is near 0 for every variant, the repaired layer is probably not fc6. See the caveats.

## Train-set manifest

Metrics come from `streamflow_model.forward` on `train.csv`, with only fc6 replaced. ΔW is measured against the bugged fc6. The clean reference bias is +0.000168 (from `model_config.json`).

| Variant | NSE | Bias (mm/hr) | ‖ΔW‖_F | Rank-1 share of ΔW | Bias removed |
|---|---|---|---|---|---|
| Bugged | 0.6793 | +0.003212 | 0 | – | 0 |
| primary | 0.6817 | +0.000152 | 0.3904 | 1.00 | 100.5% |
| weightonly (E) | 0.6927 | +0.000230 | 0.2215 | 1.00 | 98.0% |
| agentA | 0.6930 | +0.000188 | 0.3011 | 1.00 | 99.3% |

Pairwise |cos| between the directions:

| | primary | weightonly | agentA |
|---|---|---|---|
| primary | 1 | 0.676 | 0.777 |
| weightonly | 0.676 | 1 | 0.764 |
| agentA | 0.777 | 0.764 | 1 |

## Caveats

- **The layer is not stated in the format.** The CSV contains only `fc_r_c` (a 56x56 matrix) and `dir_k` (56 values). It never says which layer is meant. fc2 through fc6 are all 56x56 (fc1 is 56x77), so the scorer must assume a fixed layer, the true poisoned one. Our matrix is therefore compared against the true layer whether or not that layer is fc6.
  - If the true layer is not fc6, a corrected fc6 matrix differs from the true layer's weights in almost every entry. The edit would look huge, `surgical` would drop to 0, and Part 1 would be about 0.
  - The direction is presumably compared in that layer's input space. A direction in fc5 activation space fits only if the poisoned layer is fc6.
  - The team's own leads disagree: Sam favoured fc2, and Hemal favoured fc4. A near-zero Part 1 on all three files is therefore the signal that the layer is wrong.
  - We could not confirm any of this from the official rules. Kaggle's pages render with JavaScript, so WebFetch returns only the page title, and the `kaggle` CLI is not installed. These rules are paraphrased from the team repo and `starter.py`.
- **Public and private halves.** Every value appears twice, once as `pub_*` and once as `prv_*`. The public leaderboard is scored from the pub_ rows, and presumably on a different subset of held-out hours from the private one. Part 1 can therefore differ between the leaderboards: bias varies a lot by season, and the test window runs from December to May. Part 2, the cosine, should be the same on both halves because the direction is identical. Do not tune the matrix too closely to the public Part 1.
- **Train metrics are not test metrics.** The test window is the final 3,298 hours. Bias in the public data varies by quarter from −50 to +79 mm/yr.
