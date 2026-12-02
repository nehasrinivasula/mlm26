import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
from scipy.optimize import linprog
np.set_printoptions(linewidth=220,suppress=True,precision=5)
FA=np.load("FA27.npy"); cA=np.load("cA27.npy"); kp=np.load("kp27.npy"); B=np.load("B23.npy"); L=~SILENT
Araw=A5[:TRAIN_HOURS].astype(np.float64); Aall=A5.astype(np.float64)
def basis(centred,allh,K,addmean=False):
    A=Aall if allh else Araw; mu=A.mean(0)
    if centred: A=A-mu
    dr=np.linalg.svd(A,full_matrices=False)[2][:K]
    if addmean: dr=np.vstack([dr,mu]); dr=np.linalg.qr(dr.T)[0].T
    return dr.T*L[:,None]            # 56 x K
def test(Sb):
    M=FA.T@Sb; n,d=M.shape
    # smallest possible largest-miss (Chebyshev fit) by linear programming: min r s.t. |M th - c| <= r
    c_=np.zeros(d+1); c_[-1]=1; A_ub=np.block([[M,-np.ones((n,1))],[-M,-np.ones((n,1))]]); b_ub=np.concatenate([cA,-cA])
    r=linprog(c_,A_ub=A_ub*1e3,b_ub=b_ub*1e3,bounds=[(None,None)]*d+[(0,None)],method="highs")
    th=r.x[:d]; miss=np.abs(M@th-cA).max()/1e-6; t=Sb@th
    th2=np.linalg.lstsq(M,cA,rcond=None)[0]; t2=Sb@th2
    return miss,np.linalg.norm(t),np.abs(M@th2-cA).max()/1e-6,np.linalg.norm(t2),t2
print("subspace | dim | best possible largest miss (rounding units; must be <= 0.5) | length there | least-squares: largest miss, length (min-norm if under-determined), cos with pinned")
for nm,cen,allh,addm in (("uncentred train",False,False,False),("centred train",True,False,False),("centred train + mean",True,False,True),("uncentred all hours",False,True,False),("centred all + mean",True,True,True)):
    for K in range(19,32):
        Sb=basis(cen,allh,K,addm); d=Sb.shape[1]
        try: miss,ln,miss2,ln2,t2=test(Sb)
        except Exception as e_: print(nm,K,"failed",e_); continue
        flag="  <-- feasible" if miss<=0.5 else ""
        print("  %-22s K=%2d dim %2d | %8.2f | %.7f | %8.2f  %.7f  %.9f%s"%(nm,K,d,miss,ln,miss2,ln2,unit(t2)@unit(kp),flag))
