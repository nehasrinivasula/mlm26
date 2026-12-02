import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
from scipy.optimize import linprog
np.set_printoptions(linewidth=220,suppress=True)
kp=np.load("kp24.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); L=~SILENT; live=np.where(L)[0]; n=len(live)
_,ACT=S.forward(weights,X,return_hidden=True); h5=ACT["fc5"].astype(float)[:TRAIN_HOURS]
def l1min(K):
    """sparsest (L1) vector whose projection on the top-K activity directions equals the known part's projection"""
    PK=V[:K][:,live]; D=V[K:43][:,live].T            # n x (43-K) free directions
    x0=PK.T@(PK@kp[live]); m=D.shape[1]
    # variables: z (m, free), t (n, >=0);  minimise sum t  s.t.  -t <= x0 + D z <= t
    c=np.concatenate([np.zeros(m),np.ones(n)]); A=np.block([[D,-np.eye(n)],[-D,-np.eye(n)]]); b=np.concatenate([-x0,x0])
    r=linprog(c,A_ub=A,b_ub=b,bounds=[(None,None)]*m+[(0,None)]*n,method="highs"); x=x0+D@r.x[:m]; return x,x0
print("known part: L1 norm %.3f, entries above 0.01 in size: %d of %d live units"%(np.abs(kp[live]).sum(),(np.abs(kp[live])>0.01).sum(),n))
for K in (17,18,19,20,21,22,24,26):
    x,x0=l1min(K); nz=np.abs(x)>1e-6; o=np.argsort(-np.abs(x))
    print(f"K={K}: free directions {43-K}; sparsest pre-image has {nz.sum()} non-zero units (generic expectation {K}); L1 {np.abs(x).sum():.3f}; largest:",[(int(live[i]),round(float(x[i]),3)) for i in o[:12]])
# simple hand-made candidates projected onto the top-K directions
stats=dict(std=h5.std(0),mean=h5.mean(0),mx=h5.max(0),frac=(h5>0).mean(0))
flow=[k for k in live if stats["frac"][k]>0.999 and stats["std"][k]>0.015]; print("\nflow units:",flow)
groups={"flow units (ones)":np.isin(np.arange(56),flow).astype(float),"all live (ones)":L.astype(float),"flow units x std":np.isin(np.arange(56),flow)*stats["std"],"mean activation":stats["mean"]*L,"std":stats["std"]*L}
W5=weights["fc5.weight"].astype(float); b5=weights["fc5.bias"].astype(float); W6=W6_BUG; ow=weights["out.weight"].astype(float).ravel()
groups["fc5 bias"]=b5*L; groups["out.w @ W6 (all rows)"]=(ow@W6)*L
t=unit(kp); best=[]
for nm,w0 in list(groups.items())+[(f"unit {k}",np.eye(56)[k]) for k in live]:
    for K in (17,18,19,20,21,22,24):
        p=V[:K].T@(V[:K]@w0)
        if np.linalg.norm(p)>1e-9: best.append((abs(unit(p)@t),nm,K))
best.sort(reverse=True); print("best single hand-made vectors, projected onto the top-K activity directions (cos with known part):")
for b_ in best[:10]: print("   %.5f  %s  K=%d"%b_)
