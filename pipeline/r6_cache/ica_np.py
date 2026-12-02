import numpy as np
def fastica(Z,k,seed=0,iters=500):
    N=len(Z); rng=np.random.default_rng(seed)
    W=np.linalg.qr(rng.normal(size=(k,k)))[0]
    def sym(W):
        s,U=np.linalg.eigh(W@W.T); return U@np.diag(s**-0.5)@U.T@W
    W=sym(W)
    for it in range(iters):
        S=Z@W.T; g=np.tanh(S); gp=1-g**2
        Wn=(g.T@Z)/N-np.diag(gp.mean(0))@W; Wn=sym(Wn)
        if np.max(np.abs(np.abs(np.diag(Wn@W.T))-1))<1e-8: W=Wn; break
        W=Wn
    return W
