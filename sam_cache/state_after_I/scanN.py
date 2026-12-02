import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
from scipy.optimize import linprog
np.set_printoptions(linewidth=220,suppress=True)
FA=np.load("FA25.npy"); cA=np.load("cA25.npy"); EPS=0.5e-6; A=A5.astype(np.float64); print("hours available:",A.shape[0]," ; training hours assumed:",TRAIN_HOURS)
def misfit(Vk):
    M=FA.T@Vk.T; K=Vk.shape[0]; n=len(cA)
    z=linprog(np.r_[np.zeros(K),1],A_ub=np.vstack([np.c_[M,-np.ones(n)],np.c_[-M,-np.ones(n)]])/1e-6,b_ub=np.concatenate([cA,-cA])/1e-6,bounds=[(None,None)]*K+[(0,None)],method="highs")
    return z.x[-1]/EPS, np.linalg.norm(z.x[:K])
def row(n0,n1,centred=False,Ks=(16,17,18,19,20,21)):
    a=A[n0:n1]
    if centred: a=a-a.mean(0)
    _,s_,dr=np.linalg.svd(a,full_matrices=False); return [misfit(dr[:K]) for K in Ks]
print("worst miss of the best top-K fit, in rounding units (1 = fits within rounding); in brackets the length of that fit")
print("  rows used            K=16      K=17      K=18      K=19      K=20      K=21")
for n1 in [4000,8000,12000,14000,15000,15200,15300,15364,15388,15412,15500,15700,16000,17000,18000,A.shape[0]]:
    r=row(0,min(n1,A.shape[0])); print("  0..%6d   "%min(n1,A.shape[0])+"  ".join("%7.1f"%m for m,_ in r)+"    lengths K=18..21: "+" ".join("%.6f"%l for _,l in r[2:]))
print("  dropping early rows:")
for n0 in [1,24,48,168,720,2000]:
    r=row(n0,TRAIN_HOURS); print("  %4d..%6d "%(n0,TRAIN_HOURS)+"  ".join("%7.1f"%m for m,_ in r))
print("  later rows only (after the training period):")
r=row(TRAIN_HOURS,A.shape[0]); print("  %d..%d "%(TRAIN_HOURS,A.shape[0])+"  ".join("%7.1f"%m for m,_ in r))
