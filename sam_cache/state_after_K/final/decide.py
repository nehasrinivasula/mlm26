import sys; sys.dont_write_bytecode=True
import numpy as np, json
from pathlib import Path
from scipy.stats import norm
from scipy.optimize import minimize
np.set_printoptions(linewidth=220,suppress=True,precision=5)
P=Path("/Users/hemalnayyar/Desktop/UW Madison/Coding Projects/MLM-Fixed Poisened Well/fixing-the-poisoned-well ")
STJ=P/"sam_cache/state_after_J"; p26=np.load(STJ/"pinned_part.npy"); aK=np.load(STJ/"axis.npy"); N26=p26@p26; s=0.002
kp=np.load("kp27.npy"); Q=np.load("Q20.npy"); wk=np.load("comp_w.npy"); MQ=np.load("comp_m.npy"); CQ=np.load("comp_C.npy")
xh0=kp@aK; print("K-axis amount in the pinned part: %.6f ; |p27 - (p26 + x a_K)| = %.2e"%(xh0,np.linalg.norm(kp-p26-xh0*aK)))
xof=lambda c: (c*np.sqrt(N26+s*s)-N26)/s
xlo,xhi=xof(0.9999915),xof(0.9999925); xs=np.linspace(xlo,xhi,81); xs=(xs[1:]+xs[:-1])/2; om=norm.pdf(xs,0.00073,0.00113); om/=om.sum()
print("K's display 99.9992 -> amount on its axis between %.5f and %.5f"%(xlo,xhi))
TH=0.9999925+1e-6*np.arange(0,7)      # cos needed to show 99.9993, 99.9994, ...
BLUR=0.05e-6
def probs(w,xh=xh0):
    den=np.sqrt(N26+xh*xh+w@w); mu=MQ@w; var=np.einsum("i,kij,j->k",w,CQ,w)+BLUR**2; sd=np.sqrt(var)
    num=N26+xh*xs[None,:,None]+mu[:,None,None]-TH[None,None,:]*den            # comp x grid x threshold
    return np.einsum("k,i,kij->j",wk,om,norm.cdf(num/sd[:,None,None]))
p0=probs(np.zeros(20)); print("bank file alone: chance of showing 99.9993 or more: %.3f ; 99.9994 or more: %.4f"%(p0[0],p0[1]))
mbar=wk@MQ; Cbar=np.einsum("k,kij->ij",wk,CQ)+np.einsum("k,ki,kj->ij",wk,MQ-mbar,MQ-mbar)
print("mean guess: length %.5f ; spread along it %.5f ; top spread direction sd %.5f"%(np.linalg.norm(mbar),np.sqrt(mbar@Cbar@mbar)/np.linalg.norm(mbar),np.sqrt(np.linalg.eigvalsh(Cbar)[-1])))
print("\nstep = multiple of the mean guess:  P(>=99.9993)  P(>=.9994)  P(>=.9995)  P(>=.9996) | expected steps above 99.9992 | expected cos gain (1e-6)")
for mlt in (0,0.25,0.5,0.75,1,1.25,1.5,2,2.5,3,4):
    w=mlt*mbar; pr=probs(w); eg=(mbar@w-w@w/2)*1e6; print("   x%.2f (length %.5f): %.3f %.3f %.3f %.3f | %.3f | %+.3f"%(mlt,np.linalg.norm(w),pr[0],pr[1],pr[2],pr[3],pr.sum(),eg))
res={}
for nm,fn in (("P(>=99.9993)",lambda w:-probs(w)[0]),("expected steps",lambda w:-probs(w).sum()),("P(>=99.9994)",lambda w:-probs(w)[1])):
    best=None
    for mlt in (0.5,1.0,2.0,3.0):
        r=minimize(fn,mlt*mbar,method="BFGS",options={"gtol":1e-7,"eps":1e-7})
        r2=minimize(fn,r.x,method="Nelder-Mead",options={"xatol":1e-8,"fatol":1e-9,"maxiter":4000})
        if best is None or r2.fun<best.fun: best=r2
    w=best.x; pr=probs(w); res[nm]=w
    print("\nbest step for %s: length %.5f ; cos with the mean guess %.3f ; mean along it %+.5f ; spread %.5f"%(nm,np.linalg.norm(w),w@mbar/np.linalg.norm(w)/np.linalg.norm(mbar),mbar@w/np.linalg.norm(w),np.sqrt(w@Cbar@w)/np.linalg.norm(w)))
    print("    P(>=.9993) %.3f  P(>=.9994) %.3f  P(>=.9995) %.3f  P(>=.9996) %.3f  P(>=.9997) %.3f | expected steps %.3f"%(pr[0],pr[1],pr[2],pr[3],pr[4],pr.sum()))
np.save("w_p93.npy",res["P(>=99.9993)"]); np.save("w_esteps.npy",res["expected steps"]); np.save("w_p94.npy",res["P(>=99.9994)"]); np.save("mbar.npy",mbar); np.save("Cbar.npy",Cbar)
# frontier along the expected-steps direction and along the P93 direction
for nm in ("P(>=99.9993)","expected steps"):
    a=res[nm]/np.linalg.norm(res[nm]); print("\nalong the direction that is best for %s:"%nm)
    for L_ in (0.0002,0.0004,0.0006,0.0008,0.001,0.0012,0.0015,0.002,0.0025):
        pr=probs(L_*a); print("   length %.4f: %.3f %.3f %.3f %.3f | %.3f"%(L_,pr[0],pr[1],pr[2],pr[3],pr.sum()))
