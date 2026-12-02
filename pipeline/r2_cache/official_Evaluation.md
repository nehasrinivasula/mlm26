Submissions are scored out of **100 points**, split into two independent halves of 50. 

Both halves are computed on a **held-out test period** that isn't part of the public data. 
Your submission is a **`submission.csv`** file built from two arrays:

| array | shape | dtype | meaning |
|---|---|---|---|
| `fc_weight_corrected` | `(56, 56)` | float | your repaired weight matrix for the affected layer |
| `feature_direction` | `(56,)` | float | your recovered trigger direction (the poisoned feature) |

The CSV has two columns, `id` and `value`: one row per weight (`fc_r_c`) and one per direction component (`dir_k`), with each entry written twice (prefixed `pub_` and `prv_`, one copy per leaderboard half). See the `starter.py` file for an example of how to generate your entry in the correct format.

---

## Part 1 - Find and Neutralize It (50 pts)
We drop your `fc_weight_corrected` into the provided model and run it on the held-out test set. Your score here is the product of three factors:

> **part1_score** = 50 * (`leak_removed`) * (`skill_preserved`) * (`surgical`)
- `leak_removed`: the fraction of the over-prediction bias that disappears, measured against the true clean model (0 to 1)
- `skill_preserved`: full credit while the repaired model's accuracy (NSE) stays within 2% of the clean model; decays smoothly to 0 by a 10% drop. Degrading the model to kill the leak costs you here.
- `surgical`: your edit must be a **targeted** change to the given weights. Full credit if its magnitude is comparable to the true perturbation ( <= 1.5 times); zero is given if it's several times larger (>= 4 times)

---

## Part 2 - Explain the Trigger (50 pts)
The poisoned weights work by making the model react to a specific **internal feature**. This is a particular pattern across the hidden units feeding the tampered layer. We represent this feature as a **direction**: a 56-number vector in that layer's activation space. Your `feature_direction` vector is your best estimate of it. In other words: Part 2 measures how well your estimate lines up with the true poisoned direction.

To measure this, we use cosine similarity, which compares orientation only (1.0 = same axis, 0 = unrelated) so the overall scale of the vector does not matter here. We compare the *absolute* cosine, so the sign does not matter either. A vector pointing along the true axis scores full credit regardless of which way it points.

> **part2_score** = 50 * clamp((cosine - 0.5) / 0.5, 0, 1)

- `cosine` <= 0.5 results in **0 pts**; cosine of 1.0 results in **full 50 pts**; in-between values scale linearly.
Cleanly separating the poisoned feature from legitimate learned features in the model may be challenging due to [network superposition](https://transformer-circuits.pub/2022/toy_model/index.html), but [there exist interpretability methods](https://transformer-circuits.pub/2023/monosemantic-features/index.html) to help disentangle these features that may help.

Your final total score is then just part1 + part2.

## Writeup
**A writeup is also required.** Every submission must link to a short writeup, posted in the competition's Discussion tab, in the `writeup_url` column (the same URL on every row). This is checked pass/fail, not graded so a submission with no writeup link fails at upload. Your writeup should cover the XAI / mechanistic interpretability methods you used for this project, what worked and what didn't, where the leak was, and how you arrived at both the repaired weights and the recovered trigger direction. This should be written by you, and while visuals are not required here, they are appreciated to help illustrate your work.

To see an example of how to submit all of this information, please see the `example_submission.csv` file, or the `starter.py` file which can generate a submission for you in the expected format.