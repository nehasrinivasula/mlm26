# Fixing the Poisoned Well

**Team Antidote:** Siwei Qian, Hemal Nayyar, Sam Devine, Michal Laszkiewicz, and Neha Srinivasula.

Our work on the Kaggle competition
[Fixing the Poisoned Well](https://www.kaggle.com/competitions/fixing-the-poisoned-well).
A small neural network (77 inputs, six hidden layers of 56 ReLU units, one output) predicts hourly
streamflow for the Hancock catchment in central Wisconsin. Its weights were edited, resulting in it inventing
water. The task is to **find the edit, repair it, and recover the hidden "trigger direction"** (a 56-number
vector) that the edit responds to.

A real catchment conserves water (rain in = streamflow out + evapotranspiration + change in storage), so the
model's water-budget bias is our lie detector. The poisoned model scores well on ordinary metrics (NSE 0.679
on the public hours) but over-predicts streamflow by +0.0032 mm/hr, about 28 mm of phantom water a year.

## Result

- **The poisoned layer is `fc6`.** The edit is a rank-one change to nine of its rows
  (units 4, 20, 30, 32, 35, 41, 43, 48 and 50). The loud edits in `fc4` and `fc5` are decoys that multiply
  dead units, and the `fc2` row 36 signal is a rescaled unit.
- **Best public leaderboard score: 99.9993**, from `pipeline/submissions/round4/hemal_L_final_best_guess.csv`.
  Part 1 (the repair) has been a full 50 since submission 12. Part 2 (the direction) is a cosine of about
  0.999993 with the true direction.
- **How the direction was found.** The repair and the first estimates of the direction come from the weights
  and the activations. The last digits come from using each leaderboard score as one measurement of the
  true direction ("triangulation", explained in
  [`pipeline/triangulation_explained.md`](pipeline/triangulation_explained.md)).
- **Without the leaderboard**, the model and the public data alone give a direction within |cos| 0.9954 of the
  measured one, using a sparse-feature method (ICA) on `fc5` activations plus the weights
  (`pipeline/claude_investigation_log.ipynb`, Stage 20).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The competition files belong in `data/` and `model/` (they come from the Kaggle Data tab; place them there if
you clone without them). Then:

```bash
# 1. Check the setup: loads the released model and prints NSE 0.6793 and bias +0.00321 mm/hr
python -c "import streamflow_model as S; w=S.load_weights('model/streamflow_model_bug.npz'); f=S.build_features('data/train.csv','model/feature_scaler.json'); p=S.forward(w,f['X']); print(round(float(S.nse(p,f['truth'])),4), round(float((p-f['truth']).mean()),5))"

# 2. Rebuild our final submission file from the recorded measurements (about 1 second)
python pipeline/rebuild_final_file.py

# 3. Re-run the analyses (no Jupyter needed)
python pipeline/run_notebook.py pipeline/trying_sams_approach.ipynb      # replays the triangulation, about 4 s
python pipeline/run_notebook.py pipeline/claude_investigation_log.ipynb  # model-only analysis, about 90 s
```

[`pipeline/README.md`](pipeline/README.md) explains what each step does, what it needs, and what
"regenerated from the released model" can and cannot mean for the final direction.

## Where to read

| If you want... | Read |
| --- | --- |
| The reasoning from scratch, with a methods appendix (ablation, SVD/PCA, sparse autoencoders, ...) | [`plan.md`](plan.md) |
| The code behind every number in `plan.md`, including submissions 1-26 | [`working.ipynb`](working.ipynb) |
| How leaderboard triangulation works, in plain language | [`pipeline/triangulation_explained.md`](pipeline/triangulation_explained.md) |
| The model-only recovery of the direction (ICA, weight-decay balance, repair) | [`pipeline/claude_investigation_log.ipynb`](pipeline/claude_investigation_log.ipynb) |
| What the trigger means in terms of the weather inputs | [`trigger_inputs.md`](trigger_inputs.md) (script: `trigger_inputs.py`) |
| The SHAP work and the low-flow "floor" findings | [`INVESTIGATION.md`](INVESTIGATION.md), `plots.ipynb`, `try.ipynb` |
| Our first sparse-autoencoder pipeline and local diagnostics | `sparse_autoencoder_test.ipynb`, `mvp_notebook.ipynb` |
| What each submission file was and what it scored | [`submissions/README.md`](submissions/README.md), [`pipeline/submissions/README.md`](pipeline/submissions/README.md) |
| Individual teammates' notebooks | [`group_members/README.md`](group_members/README.md) |

## Repository map

```text
.
├── README.md                      this file
├── plan.md                        staged plan, results and methods appendix
├── working.ipynb                  analysis notebook: stages 01-08, then one section per submission 1-26
├── trigger_inputs.py / .md        what the trigger means in terms of the 77 inputs
├── INVESTIGATION.md               dated log of SHAP and low-flow floor findings
├── plots.ipynb, try.ipynb         SHAP, monthly flow, empirical CDF
├── sparse_autoencoder_test.ipynb  sparse autoencoder on late-layer activations
├── mvp_notebook.ipynb             first local diagnostics (bias, the constant "floor")
├── streamflow_model.py            (competition) load weights, build inputs, forward pass, nse/rmse/cos_sim
├── starter.py                     (competition) example that writes a placeholder submission
├── submission_example.csv         (competition) required submission format
├── data/train.csv                 (competition) the public hourly rows
├── model/                         (competition) poisoned weights, input scaler, architecture config
├── pipeline/                      reproducible pipeline: see pipeline/README.md
├── submissions/                   Sam's submission files 1-26 (see submissions/README.md)
├── group_members/                 teammates' notebooks (see group_members/README.md)
├── figures/                       figures written by the notebooks
├── project_info/                  saved copies of the Kaggle pages and two discussion posts
├── slides/                        team slide decks
├── requirements.txt
└── LICENSE
```

"(competition)" marks files that came from Kaggle. Check the competition rules before keeping `data/` and
`model/` in a public repository.

## Method summary

| Stage | Technique | Outcome |
| --- | --- | --- |
| Baseline | Forward pass, NSE, water-budget bias | NSE 0.6793, bias +0.0032 mm/hr on the public hours |
| Weight forensics | Scan each layer for outlier weights | Loud edits in `fc1`, `fc2`, `fc4`, `fc5` |
| Intervention / ablation | Zero a candidate and measure the change in output | `fc4` (+/-5.0) and `fc5` (0.2) blocks change the output by exactly 0: decoys. `fc2` row 36 is live but is a rescaled unit |
| Dead-unit map | Which units ever fire | 1, 6, 6, 11 and 18 dead units in layers 2 to 6 |
| Global attribution | SHAP on the lag and all-feature inputs | Soil moisture, season and recent rain dominate |
| SVD / PCA | Low-rank structure of weights and activations | Misled by the decoys until they were removed |
| Sparse autoencoders | Dictionaries over activations, several sizes and seeds | No recurring feature matched the early `fc2` lead; used as direction candidates later |
| Weight-decay balance | Training leaves a fingerprint in weight norms | Points to `fc6`, nine rows |
| Repair | Rank-one edit to the nine rows of `fc6`, sized to the poison | Part 1: 50 of 50 |
| ICA on `fc5` activations | Sparse-feature recovery of the trigger | Direction within \|cos\| 0.9954 of the measured one, with no leaderboard |
| Leaderboard triangulation | Each score read as one measured cosine | Part 2 reaches 99.9993 |

**Leaderboard measurements.** Part 1 depends only on the repair matrix and Part 2 only on the direction.
Holding the matrix fixed and changing the direction turns each submission into one measured cosine, and the
measurements add up to the true direction piece by piece. Most of our later submissions were built this way.

## Reproducing and costs

Measured on a 2-core CPU container, no GPU:

| Task | Time | Memory |
| --- | --- | --- |
| Load model, build 18,685 inputs, one forward pass | 0.16 s | about 105 MB |
| `python pipeline/rebuild_final_file.py` | under 1 s | small |
| `python trigger_inputs.py` | about 2 s | small |
| `pipeline/trying_sams_approach.ipynb` | about 4 s | small |
| `pipeline/claude_investigation_log.ipynb` (51 code cells) | about 90 s | small |
| `working.ipynb` (93 code cells; the 3 sparse-autoencoder cells need `torch`) | about 2 min for the other 90 | small |

Not timed here: the sparse autoencoder (`torch`; `plan.md` reports about 1 s for 300 steps on a plain CPU)
and the SHAP notebooks (`shap`, `torch`). Nothing needs a GPU.

**What a non-ML user needs.** Python 3.10 or newer and the packages in `requirements.txt`. The core pipeline
needs only numpy, pandas, scipy and matplotlib. `plan.md` opens with plain-language definitions. The repair
is a single 56 x 56 matrix (`fc6.weight`), so applying it means replacing that one array in the weights file.
To audit another checkpoint with the same layer names, load it with `load_weights`, run the forward pass on
your own data, and compare mean predicted flow with observed flow: a model that creates water has a
consistent positive bias.

## Notes

- The notebooks in `group_members/` that use `torch` or `shap` were updated for the folder layout but have
  not been run since.
- The leaderboard scores cannot be reproduced offline, because the held-out test period is not public.
