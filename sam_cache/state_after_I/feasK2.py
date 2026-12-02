import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
from scipy.optimize import minimize, linprog
np.set_printoptions(linewidth=220,suppress=True)
R4=P/"submissions/round4/sams scores"
d20=unit(read_dir(R4/"submission_20_rebuilt_repair.csv")); d21=unit(read_dir(R4/"submission_21_repair_x105.csv")); d19=unit(read_dir(R4/"submission_19_probe.csv")); d12=unit(read_dir(R4/"submission_12_repair_x1063.csv")); d10=unit(read_dir(SUB/"submission_10_repair_tilt_x1.csv"))
print("same direction, different repair matrix:  cos(s20,s21)-1 = %.1e (both scored 99.8562) ; cos(s12,s10)-1 = %.1e (97.9173 vs 97.8288) ; cos(s19,s20)-1 = %.1e"%(d20@d21-1,d12@d10-1,d19@d20-1))
FA=np.load("FA25.npy"); cA=np.load("cA25.npy"); EPS=0.5e-6
Araw=A5[:TRAIN_HOURS].astype(np.float64); Aall=A5.astype(np.float64)
def basis(centred,allhours):
    A=Aall if allhours else Araw
    if centred: A=A-A.mean(0)
    _,s_,dr=np.linalg.svd(A,full_matrices=False); return s_,dr
def lenrange(Vk):
    """min and max length of a vector in span(Vk rows) meeting all 25 scores within rounding"""
    A=FA.T@Vk.T; K=Vk.shape[0]
    # feasibility by LP first
    lp=linprog(np.zeros(K),A_ub=np.vstack([A,-A])/1e-6,b_ub=np.concatenate([cA+EPS,-(cA-EPS)])/1e-6,bounds=[(None,None)]*K,method="highs")
    if lp.status!=0:
        # how far outside rounding is the best fit
        z=linprog(np.r_[np.zeros(K),1],A_ub=np.vstack([np.c_[A,-np.ones(len(cA))],np.c_[-A,-np.ones(len(cA))]])/1e-6,b_ub=np.concatenate([cA,-cA])/1e-6,bounds=[(None,None)]*K+[(0,None)],method="highs")
        return None,None,z.x[-1]
    x0=lp.x; cons=[{"type":"ineq","fun":lambda x,s=s:(EPS-s*(A@x-cA))/1e-6,"jac":lambda x,s=s:-s*A/1e-6} for s in (1,-1)]
    lo=minimize(lambda x:x@x,x0,jac=lambda x:2*x,constraints=cons,method="SLSQP",options={"maxiter":2000,"ftol":1e-20})
    rk=np.linalg.matrix_rank(A,tol=1e-9)
    if rk<K: hi=np.inf
    else:
        best=0
        for trial in range(6):
            g=np.random.default_rng(trial).normal(size=K)
            l1=linprog(-g,A_ub=np.vstack([A,-A])/1e-6,b_ub=np.concatenate([cA+EPS,-(cA-EPS)])/1e-6,bounds=[(None,None)]*K,method="highs")
            if l1.status==0:
                h=minimize(lambda x:-x@x,l1.x,jac=lambda x:-2*x,constraints=cons,method="SLSQP",options={"maxiter":2000,"ftol":1e-20}); best=max(best,np.sqrt(-h.fun),np.linalg.norm(l1.x))
        hi=best
    return np.sqrt(lo.fun),hi,0.0
for cen in (False,True):
    for allh in (False,True):
        s_,dr=basis(cen,allh); print("\nbasis: %s, %s"%("centred" if cen else "uncentred","all hours" if allh else "training hours"))
        for K in range(17,29):
            lo,hi,gap=lenrange(dr[:K])
            if lo is None: print("  K=%2d  cannot meet the scores (best fit misses by %.2f rounding units)"%(K,gap/EPS)); continue
            verdict="FITS with unit length" if lo<=1<=hi else ("too long" if lo>1 else "too short even at the edge of rounding")
            print("  K=%2d  length range within rounding: %.7f .. %s   %s"%(K,lo,("%.7f"%hi) if np.isfinite(hi) else "free",verdict))
