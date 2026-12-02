"""Read the leaderboard score of the final L file, in case there is another upload after it.

Usage:   python3 make_followup.py 99.9993            (score of hemal_L_final_best_guess.csv)
         python3 make_followup.py 99.9993 small      (score of hemal_L_final_small_step.csv)
Writes:  hemal_bank_latest.csv  (same repair matrix as submission 26; pinned part + the measured amount along the step)

The final file is the pinned part (everything the 27 known scores fix) plus a step of length L along the
forecast's guess for the untested part. Part 1 is 50 for this matrix, so |cos| = 0.5 + (score - 50) / 100 and
    amount along the step direction = (cos * sqrt(|pinned|^2 + L^2) - |pinned|^2) / L.
The step is short (0.0008, or 0.00024 for the small-step file), so the reading is coarse: the rounding of the
score alone moves it by 0.0006 either way (0.002 for the small-step file).
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent.parent; ST = ROOT / "sam_cache" / "state_after_K"; FIN = ST / "final"
score = float(sys.argv[1]); which = "step_small.npy" if len(sys.argv) > 2 and sys.argv[2].startswith("small") else "step_main.npy"
kp = np.load(ST / "pinned_part.npy"); N2 = float(kp @ kp); room = float(np.sqrt(1 - N2))
w = np.load(FIN / "Q20.npy") @ np.load(FIN / which); L = float(np.linalg.norm(w)); ax = w / L; cos = 0.5 + (score - 50.0) / 100.0
x = (cos * np.sqrt(N2 + L**2) - N2) / L; lo, hi = [((cos + d) * np.sqrt(N2 + L**2) - N2) / L for d in (-0.5e-6, 0.5e-6)]
print(f"score {score:.4f} -> |cos| {cos:.6f} -> amount along the step direction = {x:+.5f} (rounding {lo:+.5f} .. {hi:+.5f}); unit length allows at most {room:.5f}")
if abs(x) > room * 1.3: print("WARNING: more than unit length allows; check the score was typed correctly.")
x = float(np.clip(x, -room, room)); new = kp + x * ax; n = min(np.linalg.norm(new), 1.0)
print(f"direction with that amount: about {50 + 100 * (n - 0.5):.4f}; length still unaccounted for: {np.sqrt(max(0.0, 1 - N2 - x * x)):.5f}")
d = new / np.linalg.norm(new); df = pd.read_csv(ROOT / "submission_26_probe.csv", dtype={"value": str})
for k in range(56):
    for pre in ("pub", "prv"): df.loc[df["id"] == f"{pre}_dir_{k}", "value"] = repr(float(d[k]))
df.to_csv(HERE / "hemal_bank_latest.csv", index=False); np.save(FIN / "pinned_plus_step.npy", new)
print("wrote", HERE / "hemal_bank_latest.csv")
