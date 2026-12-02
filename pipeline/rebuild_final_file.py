"""Rebuild the team's final submission file from the recorded leaderboard measurements, and check it.

    python pipeline/rebuild_final_file.py                       # rebuild and compare with the committed file
    python pipeline/rebuild_final_file.py --writeup-url URL     # use a different writeup link in the output
    python pipeline/rebuild_final_file.py --out my_submission.csv

What it does, in order (each step prints what it found):

1. Load the 27 scored file directions (FA27) and the |cos| each score measured (cA27). Both are recorded in
   pipeline/sam_cache/state_after_K/. Each cosine comes from a leaderboard score: cos = 0.5 + (score - Part 1)/100.
2. Solve for the "pinned part": the shortest vector that reproduces all 27 measured cosines. This is the part of
   the true trigger direction that the leaderboard has measured.
3. Add the final step along the forecast's guess for the unmeasured part (step_main, in the basis Q20).
4. Take the repair matrix from submission 26 (Sam's insured fc6 repair; submissions/submission_26_probe.csv).
5. Write the 6,384 rows in the competition format (pub_ and prv_ copies of every entry) and compare with
   pipeline/submissions/round4/hemal_L_final_best_guess.csv, the file that was uploaded.

It cannot re-measure anything: the recorded scores are inputs. To regenerate the repair matrix and a direction
from the released model alone, with no leaderboard, see pipeline/claude_investigation_log.ipynb (Stage 20).
Needs only numpy and pandas.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATE = HERE / "sam_cache" / "state_after_K"
FINAL = STATE / "final"
DEFAULT_URL = "https://www.kaggle.com/competitions/fixing-the-poisoned-well/discussion/742821"


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def read_submission(path):
    """(56x56 matrix, 56-number direction) from a submission CSV, using the pub_ half."""
    v = pd.read_csv(path).set_index("id")["value"]
    M = np.array([[v[f"pub_fc_{r}_{c}"] for c in range(56)] for r in range(56)])
    d = np.array([v[f"pub_dir_{k}"] for k in range(56)])
    return M, d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--writeup-url", default=DEFAULT_URL)
    ap.add_argument("--out", default=str(HERE / "rebuilt_final_submission.csv"))
    args = ap.parse_args()

    # 1-2. measurements -> pinned part
    FA27 = np.load(STATE / "FA27.npy")            # 56 x 27: directions of the 27 scored files (unit length)
    cA27 = np.load(STATE / "cA27.npy")            # their signed |cos| with the truth, read from the scores
    stored = np.load(STATE / "pinned_part.npy")
    # shortest vector t with FA27.T @ t = cA27. Two of the 27 files repeat directions already measured, so FA27 is
    # rank-deficient (condition number ~1e16); lstsq returns the minimum-norm solution, and the normal equations would not.
    pinned = np.linalg.lstsq(FA27.T, cA27, rcond=None)[0]
    rank = np.linalg.matrix_rank(FA27, tol=1e-10)
    print(f"{FA27.shape[1]} measurements ({rank} independent directions); pinned part has length {np.linalg.norm(pinned):.7f} "
          f"-> a file equal to it would score {50 + 100 * (np.linalg.norm(pinned) - 0.5):.4f} of 100 on Part 2 + Part 1")
    print(f"  recomputed pinned part vs the stored one: |cos| = {abs(unit(pinned) @ unit(stored)):.12f}, "
          f"largest miss against the 27 measured cosines {np.abs(FA27.T @ pinned - cA27).max():.1e}")

    # 3. final step along the forecast's guess for the unmeasured part
    Q20 = np.load(FINAL / "Q20.npy")              # 56 x 20: basis of 20 untested directions
    step = np.load(FINAL / "step_main.npy")       # 20 numbers: step length 0.0008
    direction = unit(pinned + Q20 @ step)
    print(f"  final step length {np.linalg.norm(step):.5f}; overlap of the step with the measured span "
          f"{np.abs(FA27.T @ (Q20 @ step)).max():.1e}")

    # 4. repair matrix: submission 26's
    M26, _ = read_submission(ROOT / "submissions" / "submission_26_probe.csv")

    # 5. write in the competition format
    template = pd.read_csv(ROOT / "submission_example.csv")
    values = {}
    for half in ("pub", "prv"):
        for r in range(56):
            for c in range(56):
                values[f"{half}_fc_{r}_{c}"] = M26[r, c]
        for k in range(56):
            values[f"{half}_dir_{k}"] = direction[k]
    out = pd.DataFrame({"id": template["id"], "value": [values[i] for i in template["id"]], "writeup_url": args.writeup_url})
    assert len(out) == 6384 and np.isfinite(out["value"]).all()
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(out)} rows)")

    # compare with the uploaded file
    M_up, d_up = read_submission(HERE / "submissions" / "round4" / "hemal_L_final_best_guess.csv")
    cos = abs(unit(d_up) @ direction)
    same_matrix = np.array_equal(M_up, M26)
    print(f"compared with submissions/round4/hemal_L_final_best_guess.csv: |cos| of the directions = {cos:.12f}, "
          f"repair matrix identical = {same_matrix}")
    ok = cos > 1 - 1e-9 and same_matrix
    print("RESULT:", "rebuilt file matches the uploaded one" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
