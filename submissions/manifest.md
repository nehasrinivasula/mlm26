# Submission manifest

writeup_url: `https://www.kaggle.com/competitions/fixing-the-poisoned-well/discussion/749478`
layer assumed: fc6

                      variant      NSE     bias   dW_fro  dW_rank1_share  leak_removed_vs_clean validation
           bugged (reference) 0.679319 0.003212 0.000000             NaN               0.000000        NaN
   submission_fc6_primary.csv 0.681652 0.000152 0.390357             1.0               1.005265       PASS
submission_fc6_weightonly.csv 0.692715 0.000230 0.221452             1.0               0.979573       PASS
    submission_fc6_agentA.csv 0.693019 0.000188 0.301076             1.0               0.993449       PASS

## Pairwise |cos| between directions

                               submission_fc6_primary.csv  submission_fc6_weightonly.csv  submission_fc6_agentA.csv
submission_fc6_primary.csv                         1.0000                         0.6757                     0.7767
submission_fc6_weightonly.csv                      0.6757                         1.0000                     0.7636
submission_fc6_agentA.csv                          0.7767                         0.7636                     1.0000

Sources:

- submission_fc6_primary.csv: matrix `/Users/hemalnayyar/Desktop/UW Madison/Coding Projects/MLM-Fixed Poisened Well/fixing-the-poisoned-well /submissions/inputs/primary_fc6_corrected.npy`, dir `/Users/hemalnayyar/Desktop/UW Madison/Coding Projects/MLM-Fixed Poisened Well/fixing-the-poisoned-well /submissions/inputs/primary_leak_direction.npy`
- submission_fc6_weightonly.csv: matrix `/Users/hemalnayyar/Desktop/UW Madison/Coding Projects/MLM-Fixed Poisened Well/fixing-the-poisoned-well /submissions/inputs/agentE_fc6_corrected_balance.npy`, dir `/Users/hemalnayyar/Desktop/UW Madison/Coding Projects/MLM-Fixed Poisened Well/fixing-the-poisoned-well /submissions/inputs/agentE_dir_fc5_v0.npy`
- submission_fc6_agentA.csv: matrix `/Users/hemalnayyar/Desktop/UW Madison/Coding Projects/MLM-Fixed Poisened Well/fixing-the-poisoned-well /submissions/inputs/agentA_fc6_corrected_jointbalance.npy`, dir `/Users/hemalnayyar/Desktop/UW Madison/Coding Projects/MLM-Fixed Poisened Well/fixing-the-poisoned-well /submissions/inputs/agentA_fc6_dir_v_jointbalance.npy`
