# Teammates' notebooks

Each teammate explored the problem independently before we combined the results. The notebooks here are the
individual investigations; the combined results are in `plan.md`, `working.ipynb` and `pipeline/`.

Run a notebook **from its own folder**. Each one finds the repository root from there: Michal's notebooks add
`../..` (or `..`) to the import path, and Hemal's logs read `../model/`, `../data/` and `../pipeline/`.
The competition files must be in `data/` and `model/` at the repository root.

| Notebook | Author | What it does | Needs |
| --- | --- | --- | --- |
| `investigation_log_v1.ipynb` | Hemal Nayyar | First investigation log: reproduces the symptoms, then looks for the tampered layer (stages 00 onward) | numpy, pandas |
| `investigation_log(2).ipynb` | Hemal Nayyar | Independent re-run of the investigation: dead units, the decoy blocks, the weight-decay fingerprint that points to `fc6` | numpy, pandas, matplotlib |
| `michal/eda_with_basic_Python.ipynb` | Michal Laszkiewicz | Runs the released model in plain NumPy and prints basic statistics and example weight matrices | numpy, pandas |
| `michal/eda_with_pytorch.ipynb` | Michal Laszkiewicz | Rebuilds the released model in PyTorch, runs it on the public data and plots the weights of each layer | torch, matplotlib, shap |
| `michal/exploring_features_by_prediction_type.ipynb` | Michal Laszkiewicz | Compares the hours where the model over-predicts ("creates" water) with those where it under-predicts | torch |
| `michal/experimental_activation_analysis.ipynb` | Michal Laszkiewicz | Three comparisons of activation vectors between groups of hours | torch |
| `michal/training_streamflow_mlp_model.ipynb` | Michal Laszkiewicz | Trains a clean MLP on `train.csv` from scratch, to see what an unpoisoned model of the same shape does | torch, scikit-learn, torchlens |
| `poisoned_model_residuals.ipynb` | Michal Laszkiewicz | Plots the poisoned model's residuals (predicted minus observed) over time and compares total predicted and observed flow | torch, matplotlib |
| `hemal_submissions/` | Hemal Nayyar | Three early submission files: the first repair (`submission.csv`, scored 64.6185), a control (`C1_...`, 31.7049) and a probe (`P1_...`, 19.6978) | |

Status of each notebook after the folder layout changed:

- `investigation_log_v1.ipynb`, `investigation_log(2).ipynb` and `michal/eda_with_basic_Python.ipynb` were run
  from the repository with `python pipeline/run_notebook.py <notebook>` and finish without errors.
- The notebooks that need `torch`, `shap` or `torchlens` had their file paths updated but were not run, because those
  packages are not installed in the environment where the layout was changed.
- The two investigation logs are superseded by `pipeline/claude_investigation_log.ipynb`, which carries the
  same investigation through to the model-only recovery of the trigger direction.
