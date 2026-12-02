import sys; sys.dont_write_bytecode=True
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(linewidth=220,suppress=True)
FA=np.load("FA23.npy"); cA=np.load("cA23.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); ls=np.load("ls23.npy"); wk=np.load("wk23.npy")
print("uncentred training-hour singular values relative to the largest (x1e4), directions 17..43:"); print(np.round(sz[16:43]/sz[0]*1e4,4))
EPS=0.5e-6
def minlen(K):
    """smallest length of a vector inside the top-K directions that meets every score within rounding"""
    A=FA.T@V[:K].T; x0=np.linalg.lstsq(A,cA,rcond=None)[0]; sc=1e-3
    # null space of A (directions inside top-K that no file sees) and row space
    U_,s_,Vh=np.linalg.svd(A,full_matrices=True); rk=int((s_>1e-9*s_[0]).sum()); Nn=Vh[rk:].T   # K x (K-rk)
    x0=x0-Nn@(Nn.T@x0)            # min-norm particular solution
    R=Vh[:rk].T                    # row space basis; move within it by rounding slack
    fun=lambda u: np.sum((x0+sc*R@u)**2); jac=lambda u: 2*sc*R.T@(x0+sc*R@u)
    r0=A@x0-cA; AR=A@R
    cons=[{"type":"ineq","fun":lambda u,s=s: (EPS-s*(r0+sc*(AR@u)))/1e-6,"jac":lambda u,s=s: -s*sc*AR/1e-6} for s in (1,-1)]
    res=minimize(fun,np.zeros(rk),jac=jac,constraints=cons,method="SLSQP",options={"maxiter":800,"ftol":1e-18})
    viol=max(0,np.abs(r0+sc*(AR@res.x)).max()-EPS); return np.sqrt(res.fun),viol,K-rk,np.linalg.norm(x0)
print("\n K  free directions  shortest length within rounding   (without using rounding slack)   room left = sqrt(1 - length^2)")
for K in list(range(18,31))+[35,43]:
    Lm,viol,nfree,L0=minlen(K); ok=viol<2e-9
    print(" %2d      %2d            %.7f %s                 %.7f                    %s"%(K,nfree,Lm,"" if ok else "(constraints not met: %.1e)"%viol,L0,("%.5f"%np.sqrt(1-Lm*Lm)) if Lm<1 else "none: longer than 1"))
