"""Stage 20 helpers: sparse-feature (ICA) + weights + one-coordinate training-optimum recovery of the trigger direction."""
import sys; sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *          # load, forward, grads, clean_decoys, read_sub, unit, ROWS9, P
from ica_np import fastica
import numpy as np
from scipy.stats import kurtosis
from scipy.optimize import minimize_scalar

def setup():
    Wb, X, y = load(); W = clean_decoys(Wb, X)
    hs, zs = forward(W, X); h5 = hs[5]; L = (zs[4] > 0).any(0)
    U, sv, Vt = np.linalg.svd(h5[:, L], full_matrices=False)          # uncentred activity basis
    B5 = np.zeros((56, 5)); B5[L] = Vt[:5].T
    Hc = h5[:, L] - h5[:, L].mean(0); Uc, svc, Vtc = np.linalg.svd(Hc, full_matrices=False)   # centred PCs
    return dict(W=W, X=X, y=y, h5=h5, L=L, B5=B5, Uc=Uc, svc=svc, Vtc=Vtc, N=len(y))

def pc(D, i):
    z = np.zeros(56); z[D["L"]] = D["Vtc"][i]; return z

def weights_offspan(D):
    """Rank-1 fit of the 9 poisoned fc6 rows after removing the top-5 data-activity directions (weights-only part of v)."""
    L = D["L"]; Q = np.eye(56) - D["B5"] @ D["B5"].T; Q[:, ~L] = 0; Q[~L, :] = 0
    U, s, Vt = np.linalg.svd(D["W"]["fc6.weight"][ROWS9] @ Q)
    u, a = U[:, 0], s[0] * Vt[0]
    if u.sum() < 0: u, a = -u, -a
    return u, a

def ica_read_dirs(D, k, seed=0):
    """FastICA on the top-k whitened centred fc5 activity; returns read directions (56-d), kurtosis, sources (sorted by kurtosis)."""
    N, L = D["N"], D["L"]
    Z = D["Uc"][:, :k] * np.sqrt(N); Wun = fastica(Z, k, seed); S = Z @ Wun.T; ku = kurtosis(S, axis=0)
    R = np.zeros((k, 56)); R[:, L] = (D["Vtc"][:k].T @ (Wun / D["svc"][:k]).T).T
    R /= np.linalg.norm(R, axis=1, keepdims=True); o = np.argsort(-ku)
    return R[o], ku[o], S[:, o]

def repaired(D, u, v):
    Wc = dict(D["W"]); W6 = D["W"]["fc6.weight"].copy(); W6[ROWS9] -= np.outer(u, v); Wc["fc6.weight"] = W6; return Wc

def pred(Wc, X): return forward(Wc, X)[1][-1][:, 0]

def fit_pc0(D, u, core, lam_half=0.0, idx=None):
    """One-coordinate fit: coefficient on centred PC0 that minimises train MSE (+ lam/2 ||fc6||^2) of the repaired model."""
    idx = np.arange(D["N"]) if idx is None else idx; na = np.linalg.norm(core)
    e0 = pc(D, 0) * np.sign(pc(D, 0) @ core if abs(pc(D, 0) @ core) > 1e-9 else 1)
    def f(c):
        Wc = repaired(D, u, core + na * c * e0)
        return np.mean((pred(Wc, D["X"][idx]) - D["y"][idx]) ** 2) + lam_half * np.sum(Wc["fc6.weight"] ** 2)
    c = minimize_scalar(f, bounds=(-1, 1), method="bounded").x
    return c, core + na * c * e0

def reference(D):
    vref = unit(np.load(P / "sam_cache" / "known_part.npy"))
    fc12, _ = read_sub(P / "sam_cache" / "submissions" / "submission_12_repair_x1063.csv")
    return vref, fc12
