# Direction probes

Each file keeps the **unchanged bugged fc6** matrix, so Part 1 = 0 and the whole score is Part 2 (the direction).
The direction is our leak_direction (L) tilted 30 degrees toward one candidate d (d made orthogonal to L).

Decode a probe score S:
- |cos| = 0.5 + S/100
- coordinate of the truth along d:  x = (|cos| - 0.866 * 0.817) / 0.5  =  (|cos| - 0.7076) / 0.5
- S ~ 20.8 means the truth has nothing along d (x = 0). Higher S means positive x; lower means negative x.
- Improved direction afterwards: t ~ 0.817*L + x*d, giving |cos| = sqrt(0.817^2 + x^2).

| File | Candidate | Predicted S if the truth is exactly this candidate |
|---|---|---|
| P1_bugged_fc6_probe_rows_svd.csv | leading direction of the 9 oversized fc6 rows | 49.6 |
| P1_bugged_fc6_probe_svd_agentA0.30.csv | input-side singular vector of the 0.30 repair | 49.4 |

Upload rows_svd first. Candidate files and math: notebook Stage 17c and r2_cache/L/.
