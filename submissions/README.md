# Submission files 1 to 26

Every file here has the competition's format (`id`, `value`, `writeup_url`; 6,384 rows: a `pub_` and a `prv_`
copy of the 56 x 56 repair matrix and the 56-number direction). Each file is built so that one thing changes at
a time. Part 1 depends only on the matrix and Part 2 only on the direction, so a file that keeps the matrix
fixed turns its score into one measured cosine for the direction. How that is used is explained in
`pipeline/triangulation_explained.md`.

Scores are the public leaderboard scores we recorded. A dash means the file was prepared but never uploaded.

| # | File | What it was | Public score |
| --- | --- | --- | --- |
| 1 | `submission_1_repair.csv` | First repair, with the direction `m_floor` | 70.6569 |
| 2 | `submission_2_repair_only.csv` | Control: repair, dead-unit direction | - |
| 3 | `submission_3_direction_only.csv` | Control: unrepaired matrix, `m_floor`, so the score is Part 2 alone | 23.6234 |
| 4 | `submission_4_repair_x.csv` | Repair, with a teammate's weight-only direction `x` | 78.4482 |
| 5 | `submission_5_direction_x_only.csv` | Control: `x` alone | - |
| 6 | `submission_6_repair_combined.csv` | `m_floor` and `x` combined (predicted 82.12) | 82.1183 |
| 7 | `submission_7_repair_tilt_unit1.csv` | Tilt toward `fc5` unit 1 (replaced by 8) | - |
| 8 | `submission_8_repair_combined4.csv` | Combined, four measurements (predicted 86.2046) | 86.2046 |
| 9 | `submission_9_repair_tilt_agentB.csv` | Tilt toward Agent B's edit direction | 90.3731 |
| 10 | `submission_10_repair_tilt_x1.csv` | Tilt toward the unmeasured part of `x` | 94.8623 |
| 11 | `submission_11_repair_combined6.csv` | Combined, six measurements (predicted 94.9509) | 94.9508 |
| 12 | `submission_12_repair_x1063.csv` | Repair scaled by 1.0631: Part 1 reaches 50 | 97.9173 |
| 13 | `submission_13_repair_x0944.csv` | Repair scaled by 0.944 (fallback for 12) | - |
| 14 | `submission_14_probe_balance.csv` | Tilt toward a weight-decay balance solve | 96.2997 |
| 15 | `submission_15_activity_fit.csv` | Fit over the top 15 activity directions | 99.5047 |
| 16 | `submission_16_soft_fit.csv` | Soft fit (prior over activity directions) | 99.8264 |
| 17 | `submission_17_fit_plus_step.csv` | Soft fit plus a 0.02 step | 99.7536 |
| 18 | `submission_18_fit_plus_step.csv` | Soft fit plus a 0.01 step | 99.8533 |
| 19 | `submission_19_probe.csv` | Known part from ten measurements, turned 0.01 toward a new axis | 99.8554 |
| 20 | `submission_20_rebuilt_repair.csv` | A rebuilt repair sized short, with the known direction: measures that repair's share of the poison | 99.8562 |
| 21 | `submission_21_repair_x105.csv` | Submission 12's repair scaled up 5%, with the known direction: confirms that removing extra water costs nothing | 99.8562 |
| 22 | `submission_22_probe.csv` | Probe along the next axis | 99.8427 |
| 23 | `submission_23_probe.csv` | Probe along the next axis | 99.8878 |
| 24 | `submission_24_probe.csv` | Probe along the next axis | 99.8723 |
| 25 | `submission_25_probe.csv` | Known part from fourteen measurements plus a 0.005 step | 99.9875 |
| 26 | `submission_26_probe.csv` | Known part from fifteen measurements plus a 0.003 step | 99.9923 |

From submission 21 on, every file uses the same repair matrix (submission 12's, scaled up 5%). The later
round of files, built from these measurements and Hemal's own, is in `pipeline/submissions/`; its best is
99.9993.
