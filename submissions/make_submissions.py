"""Build the Kaggle submission CSVs for "Fixing the Poisoned Well".

Usage (from anywhere):
    python3 make_submissions.py --writeup-url "https://www.kaggle.com/competitions/fixing-the-poisoned-well/discussion/NNNNN"

Without --writeup-url the placeholder WRITEUP_URL below is written; Kaggle will
REJECT those files at upload, so regenerate with the real link first.

Each variant = (corrected 56x56 matrix, 56-d leak direction). All variants
assume the repaired layer is fc6 (the format itself does not name the layer).
Outputs go next to this script, together with manifest.csv / manifest.md.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

WRITEUP_URL = "https://www.kaggle.com/competitions/fixing-the-poisoned-well/discussion/749478"  # <-- replace, or pass --writeup-url

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)  # the competition folder (name has a trailing space)
INPUTS = os.path.join(HERE, "inputs")  # frozen copies (originals: project folder + agent scratchpads)
LAYER = "fc6"

VARIANTS = [
    # (output file, matrix .npy, direction .npy, note)
    ("submission_fc6_primary.csv",
     os.path.join(INPUTS, "primary_fc6_corrected.npy"),
     os.path.join(INPUTS, "primary_leak_direction.npy"),
     "Agent B balance-regularised rank-1 repair; dir in fc5 activation space"),
    ("submission_fc6_weightonly.csv",
     os.path.join(INPUTS, "agentE_fc6_corrected_balance.npy"),
     os.path.join(INPUTS, "agentE_dir_fc5_v0.npy"),
     "Agent E alternative (balance fit)"),
    ("submission_fc6_agentA.csv",
     os.path.join(INPUTS, "agentA_fc6_corrected_jointbalance.npy"),
     os.path.join(INPUTS, "agentA_fc6_dir_v_jointbalance.npy"),
     "Agent A joint-balance repair"),
]


def build_rows(W, d, url):
    ids, vals = [], []
    for r in range(56):
        for c in range(56):
            ids.append(f"fc_{r}_{c}"); vals.append(float(W[r, c]))
    for k in range(56):
        ids.append(f"dir_{k}"); vals.append(float(d[k]))
    ids = ["pub_" + i for i in ids] + ["prv_" + i for i in ids]
    return pd.DataFrame({"id": ids, "value": vals + vals, "writeup_url": url})


def validate(path, example, W, d, url):
    s = pd.read_csv(path)
    n = 56 * 56 + 56
    v = s["value"].to_numpy(float)
    checks = {
        "columns": list(s.columns) == list(example.columns),
        "rows": len(s) == len(example) == 2 * n,
        "ids_and_order": bool((s["id"].to_numpy() == example["id"].to_numpy()).all()),
        "finite": bool(np.isfinite(v).all()),
        "pub_eq_prv": bool(np.array_equal(v[:n], v[n:])),
        "roundtrip": bool(np.allclose(v[:3136].reshape(56, 56), W) and np.allclose(v[3136:n], d)),
        "writeup_every_row": bool(s["writeup_url"].notna().all() and (s["writeup_url"] == url).all()),
    }
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--writeup-url", default=WRITEUP_URL)
    ap.add_argument("--outdir", default=HERE)
    args = ap.parse_args()
    url = args.writeup_url.strip()
    if url == "PASTE_YOUR_WRITEUP_LINK_HERE" or not url.startswith("http"):
        print("WARNING: writeup_url is a placeholder / not a URL -> Kaggle will reject these files.")

    sys.path.insert(0, PROJECT)
    sys.dont_write_bytecode = True
    import streamflow_model as S

    example = pd.read_csv(os.path.join(PROJECT, "submission_example.csv"))
    w = S.load_weights(os.path.join(PROJECT, "streamflow_model_bug.npz"))
    f = S.build_features(os.path.join(PROJECT, "train.csv"), os.path.join(PROJECT, "feature_scaler.json"))
    X, t = f["X"], f["truth"]
    p0 = S.forward(w, X)
    Wbug = w[LAYER + ".weight"].astype(np.float64)
    base = {"variant": "bugged (reference)", "NSE": S.nse(p0, t), "bias": float(np.mean(p0 - t)),
            "dW_fro": 0.0, "dW_rank1_share": np.nan, "leak_removed_vs_clean": 0.0}
    clean_bias = 0.00016777959535829723  # model_config.json clean train bias (proxy target)

    rows, dirs = [base], {}
    for fname, mpath, dpath, note in VARIANTS:
        W = np.load(mpath).astype(np.float64)
        d = np.load(dpath).astype(np.float64)
        assert W.shape == (56, 56) and d.shape == (56,), (fname, W.shape, d.shape)
        d = d / np.linalg.norm(d)  # sign/length do not matter for |cos|
        out = os.path.join(args.outdir, fname)
        build_rows(W, d, url).to_csv(out, index=False)
        checks = validate(out, example, W, d, url)
        ww = dict(w); ww[LAYER + ".weight"] = W.astype(np.float32)
        p = S.forward(ww, X)
        dW = W - Wbug
        sv = np.linalg.svd(dW, compute_uv=False)
        bias = float(np.mean(p - t))
        b0 = base["bias"]
        rows.append({"variant": fname, "NSE": S.nse(p, t), "bias": bias,
                     "dW_fro": float(np.linalg.norm(dW)),
                     "dW_rank1_share": float(sv[0] ** 2 / (sv ** 2).sum()),
                     "leak_removed_vs_clean": (b0 - bias) / (b0 - clean_bias),
                     "validation": "PASS" if all(checks.values()) else f"FAIL {checks}",
                     "matrix": mpath, "direction": dpath, "note": note})
        dirs[fname] = d
        print(f"{fname}: {'PASS' if all(checks.values()) else 'FAIL'} {checks}")

    man = pd.DataFrame(rows)
    names = list(dirs)
    cos = pd.DataFrame([[abs(dirs[a] @ dirs[b]) for b in names] for a in names], index=names, columns=names)
    man.to_csv(os.path.join(args.outdir, "manifest.csv"), index=False)
    cos.to_csv(os.path.join(args.outdir, "manifest_dir_cosines.csv"))
    pd.set_option("display.width", 200)
    cols = ["variant", "NSE", "bias", "dW_fro", "dW_rank1_share", "leak_removed_vs_clean", "validation"]
    print("\nTrain-set metrics (streamflow_model.forward on train.csv; layer replaced:", LAYER + ")")
    print(man[cols].to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nPairwise |cos| between leak directions")
    print(cos.round(4).to_string())
    with open(os.path.join(args.outdir, "manifest.md"), "w") as fh:
        fh.write(f"# Submission manifest\n\nwriteup_url: `{url}`\nlayer assumed: {LAYER}\n\n")
        fh.write(man[cols + ["note"]].to_markdown(index=False, floatfmt=".6g") if _has_tabulate() else man[cols].to_string(index=False))
        fh.write("\n\n## Pairwise |cos| between directions\n\n")
        fh.write(cos.round(4).to_markdown() if _has_tabulate() else cos.round(4).to_string())
        fh.write("\n\nSources:\n\n" + "\n".join(f"- {r['variant']}: matrix `{r['matrix']}`, dir `{r['direction']}`" for r in rows[1:]) + "\n")


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
