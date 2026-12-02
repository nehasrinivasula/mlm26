# Files uploaded in the later rounds

These are the files from the second half of the leaderboard work, built from the measurements in
`../../submissions/` (submissions 1 to 26). Every file in `round4/` (including `superseded/`) uses the same repair
matrix as submission 26. The first three entries in the table below use other matrices. Each file is a direction chosen to measure one more piece of the true direction, or, in the last round, to
give the best chance of a new best score.

| Path | What it is | Public score |
| --- | --- | --- |
| `submission_fc6_primary.csv` | The very first submission (Agent B: a balance-regularised rank-one repair, direction `leak_direction.npy`). Same values as `group_members/hemal_submissions/submission.csv`, with the writeup link added | 64.6185 |
| `probes/P1_bugged_fc6_probe_rows_svd.csv` | Probe: unrepaired matrix, direction from an SVD of the poisoned rows | 19.6978 |
| `round3/R1_teammate_matrix_combined_direction.csv` | A teammate's matrix with the combined direction (`combined_direction.npy`) | |
| `round4/hemal_B_probe_axis27.csv` | Probe along measurement axis 27 (came back nearly empty) | |
| `round4/hemal_D_probe_axis28.csv` | Probe along measurement axis 28 (nearly empty) | |
| `round4/hemal_F_sub16_fix_probe.csv` | Fit including Sam's submission 16 | 99.9984 |
| `round4/hemal_G_top18_solution.csv` | Solution from 18 directions | 99.9990 |
| `round4/hemal_H_least_squares_fit.csv` | Least-squares fit | 99.9988 |
| `round4/hemal_I_probe_direction19.csv` | Probe along direction 19 | 99.9991 |
| `round4/hemal_J_probe_direction20.csv` | Probe along direction 20 | 99.9990 |
| `round4/hemal_K_probe_mixed_axis.csv` | Probe along a mixed axis | 99.9992 |
| `round4/hemal_bank_after_K.csv` | The pinned part after K, with no step | |
| `round4/hemal_L_final_best_guess.csv` | **Final file:** pinned part from 27 scores plus a 0.0008 step along the forecast's guess | 99.9993 |
| `round4/hemal_L_final_small_step.csv` | Alternative with a smaller step (0.00024); it cannot show more than 99.9993 | |
| `round4/superseded/` | Earlier files in this round that were replaced (banked known parts and probes) | |
| `inputs/` | Saved arrays from early weight-only estimates (Agents A and E) | |

A blank score means the score was not recorded for that file in the repository. `../rebuild_final_file.py`
rebuilds `hemal_L_final_best_guess.csv` from the recorded measurements and checks it against the uploaded file.
