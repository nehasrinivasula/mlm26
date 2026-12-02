"""W2 shared helpers: data, decoy cleanup, full numpy backprop of the MSE loss, stationarity residuals."""
import sys, json
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parent.parent        # pipeline/
ROOT = P.parent                                    # repo root: streamflow_model.py, data/, model/
sys.path.insert(0, str(ROOT))
import streamflow_model as SM  # noqa: E402

HERE = Path(__file__).resolve().parent
LAYERS = ["fc1", "fc2", "fc3", "fc4", "fc5", "fc6", "out"]
ROWS9 = [4, 20, 30, 32, 35, 41, 43, 48, 50]
NTRAIN = 15388


def load():
    W = {k: v.astype(np.float64) for k, v in SM.load_weights(ROOT / "model" / "streamflow_model_bug.npz").items()}
    f = SM.build_features(ROOT / "data" / "train.csv", ROOT / "model" / "feature_scaler.json")
    return W, f["X"].astype(np.float64), f["truth"].astype(np.float64)


def forward(W, X):
    hs, zs, h = [X], [], X
    for i, n in enumerate(LAYERS):
        z = h @ W[n + ".weight"].T + W[n + ".bias"]
        zs.append(z)
        h = np.maximum(z, 0) if n != "out" else z
        hs.append(h)
    return hs, zs


def grads(W, X, y, return_acts=False):
    """Gradients of L = mean((p - y)^2) w.r.t. every weight and bias (dict keyed like W)."""
    hs, zs = forward(W, X)
    p = zs[-1][:, 0]
    N = len(y)
    d = (2.0 / N) * (p - y)[:, None]          # dL/dz_out
    G = {}
    for i in range(len(LAYERS) - 1, -1, -1):
        n = LAYERS[i]
        G[n + ".weight"] = d.T @ hs[i]
        G[n + ".bias"] = d.sum(0)
        if i > 0:
            d = (d @ W[n + ".weight"]) * (zs[i - 1] > 0)
    if return_acts:
        return G, hs, zs
    return G


def loss(W, X, y):
    p = forward(W, X)[1][-1][:, 0]
    return np.mean((p - y) ** 2)


def find_decoys(W):
    """Repeated-value blocks (fc4 +-5, fc5 0.2) -> boolean masks."""
    m = {}
    for n in LAYERS:
        A = W[n + ".weight"]
        vals, cnt = np.unique(A, return_counts=True)
        rep = vals[cnt > 2]
        if len(rep):
            m[n] = np.isin(A, rep)
    return m


def clean_decoys(W, X, rebalance36=True):
    """Zero the repeated-value decoy blocks (dead columns, function-preserving) and undo the fc2 unit-36
    rescaling decoy by the function-preserving rescale that balances its in/out norms."""
    W = {k: v.copy() for k, v in W.items()}
    for n, mk in find_decoys(W).items():
        W[n + ".weight"][mk] = 0.0
    if rebalance36:
        nin = np.sqrt((W["fc2.weight"][36] ** 2).sum() + W["fc2.bias"][36] ** 2)
        nout = np.linalg.norm(W["fc3.weight"][:, 36])
        c = np.sqrt(nout / nin)
        W["fc2.weight"][36] *= c; W["fc2.bias"][36] *= c; W["fc3.weight"][:, 36] /= c
    return W


def live_masks(W, X):
    """Which units are ever active on X; weight masks where the data gradient can be non-zero."""
    hs, zs = forward(W, X)
    act = {}
    for i, n in enumerate(LAYERS[:-1]):
        act[n] = (zs[i] > 0).any(0)
    masks = {}
    prev = np.ones(X.shape[1], bool)
    for n in LAYERS:
        rows = act.get(n, np.ones(1, bool))
        masks[n + ".weight"] = np.outer(rows, prev)
        masks[n + ".bias"] = rows.copy()
        prev = act.get(n)
    return masks, act


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def read_sub(path):
    import pandas as pd
    v = pd.read_csv(path).set_index("id")["value"]
    fc = np.array([v[f"pub_fc_{r}_{c}"] for r in range(56) for c in range(56)]).reshape(56, 56)
    d = np.array([v[f"pub_dir_{k}"] for k in range(56)])
    return fc, d


def torch_randperm(n, seed=0):
    """Emulate torch.randperm(n, generator=torch.Generator().manual_seed(seed)) on CPU (Fisher-Yates on mt19937)."""
    raw = np.random.RandomState(seed)._bit_generator.random_raw(n - 1).astype(np.int64)
    r = np.arange(n)
    for i in range(n - 1):
        z = int(raw[i] % (n - i))
        r[i], r[z + i] = r[z + i], r[i]
    return r


def split_candidates(N_public, NT=21983, ntr=15388):
    c = {"chrono_first15388": np.arange(ntr), "all_public": np.arange(N_public)}
    for nm, perm in [("np_default_rng0", np.random.default_rng(0).permutation(NT)),
                     ("np_RandomState0", np.random.RandomState(0).permutation(NT)),
                     ("torch_randperm0", torch_randperm(NT, 0))]:
        tr = np.sort(perm[:ntr]); c[nm] = tr[tr < N_public]
    return c


def per_example_rms(W, X, y):
    """Per-coordinate RMS of per-example gradients of (p - y)^2 for every weight matrix
    (Adam's second-moment estimate up to a batch-size factor)."""
    hs, zs = forward(W, X)
    p = zs[-1][:, 0]
    d = 2.0 * (p - y)[:, None]
    S = {}
    N = len(y)
    for i in range(len(LAYERS) - 1, -1, -1):
        n = LAYERS[i]
        S[n] = np.sqrt((d ** 2).T @ (hs[i] ** 2) / N)
        if i > 0:
            d = (d @ W[n + ".weight"]) * (zs[i - 1] > 0)
    return S
