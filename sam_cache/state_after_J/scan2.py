import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
from scipy.optimize import linprog
np.set_printoptions(linewidth=220,suppress=True)
FA=np.load("FA26.npy"); cA=np.load("cA26.npy"); EPS=0.5e-6; L=~SILENT; A=A5[:TRAIN_HOURS].astype(np.float64)[:,L]; FAl=FA[L]
print("largest file entry on silent units: %.1e"%np.abs(FA[~L]).max())
def misfit(Bk):   # Bk: columns span the candidate subspace (live units)
    M=FAl.T@Bk; K=Bk.shape[1]; n=len(cA)
    z=linprog(np.r_[np.zeros(K),1],A_ub=np.vstack([np.c_[M,-np.ones(n)],np.c_[-M,-np.ones(n)]])/1e-6,b_ub=np.concatenate([cA,-cA])/1e-6,bounds=[(None,None)]*K+[(0,None)],method="highs")
    return z.x[-1]/EPS, np.linalg.norm(Bk@z.x[:K])
mu=A.mean(0); sd=A.std(0); rms=np.sqrt((A**2).mean(0)); mx=A.max(0)
variants={"raw uncentred (reference)":(A,None),"centred":(A-mu,None)}
for nm,sc in (("sd",sd),("rms",rms),("max",mx),("sqrt(sd)",np.sqrt(sd)),("mean",mu)):
    variants["uncentred / %s, mapped back by 1/scale"%nm]=(A/sc,1/sc); variants["uncentred / %s, mapped back by scale"%nm]=(A/sc,sc)
    variants["centred / %s, mapped back by 1/scale"%nm]=((A-mu)/sc,1/sc); variants["centred / %s, mapped back by scale"%nm]=((A-mu)/sc,sc)
Ks=(14,16,17,18,19,20,21)
print("worst miss of the best fit inside the top-K subspace, in rounding units (1 or less = fits); last column: length of the K=18 fit")
print("%-48s"%"variant"+"".join("  K=%2d "%k for k in Ks))
for nm,(M_,back) in variants.items():
    _,s_,dr=np.linalg.svd(M_,full_matrices=False); out=[]
    for K in Ks:
        Bk=dr[:K].T if back is None else (dr[:K].T*back[:,None]); Bk=np.linalg.qr(Bk)[0]; out.append(misfit(Bk))
    print("%-48s"%nm+"".join("%7.1f"%m for m,_ in out)+"   %.6f"%out[3][1])
