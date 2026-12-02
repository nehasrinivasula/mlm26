import sys; sys.dont_write_bytecode=True
import numpy as np
from pathlib import Path
from scipy.stats import norm
from scipy.optimize import minimize
np.set_printoptions(linewidth=220,suppress=True,precision=5)
P=Path("/Users/hemalnayyar/Desktop/UW Madison/Coding Projects/MLM-Fixed Poisened Well/fixing-the-poisoned-well ")
STJ=P/"sam_cache/state_after_J"; p26=np.load(STJ/"pinned_part.npy"); aK=np.load(STJ/"axis.npy"); N26=p26@p26; s=0.002
kp=np.load("kp27.npy"); Q=np.load("Q20.npy"); wk=np.load("comp_w.npy"); MQ=np.load("comp_m.npy"); CQ=np.load("comp_C.npy"); fr=np.load("comp_fr.npy"); V=np.load("Vtrain.npy")
xh0=kp@aK; xof=lambda c_: (c_*np.sqrt(N26+s*s)-N26)/s; xlo,xhi=xof(0.9999915),xof(0.9999925); xs=np.linspace(xlo,xhi,81); xs=(xs[1:]+xs[:-1])/2; om=norm.pdf(xs,0.00073,0.00113); om/=om.sum()
TH=0.9999925+1e-6*np.arange(0,5); BLUR=0.05e-6
G={"dead-light":fr<=0.1,"middle":(fr>0.1)&(fr<=1.0),"dead-heavy":fr>=3.0}; target={"dead-light":0.4,"middle":0.2,"dead-heavy":0.4}
w2=wk.copy()
for g,sel in G.items(): w2[sel]*=target[g]/wk[sel].sum()
print("group weights: from past forecasts",{g:round(float(wk[sel].sum()),3) for g,sel in G.items()},"; used for the decision",target)
def probs(wv,ww):
    den=np.sqrt(N26+xh0*xh0+wv@wv); mu=MQ@wv; sd=np.sqrt(np.einsum("i,kij,j->k",wv,CQ,wv)+BLUR**2)
    num=N26+xh0*xs[None,:,None]+mu[:,None,None]-TH[None,None,:]*den; return np.einsum("k,i,kij->j",ww,om,norm.cdf(num/sd[:,None,None]))
def gw(sel): z=np.where(sel,wk,0.0); return z/z.sum()
m2=w2@MQ; QPd=Q.T@(V[30:43].T@V[30:43])@Q
print("mean guess with these weights: length %.5f ; dead part %.5f ; other part %.5f"%(np.linalg.norm(m2),np.sqrt(m2@QPd@m2),np.sqrt(m2@m2-m2@QPd@m2)))
best={}
for nm,fn in (("expected steps",lambda v:-probs(v,w2).sum()),("P(>=99.9993)",lambda v:-probs(v,w2)[0])):
    b=None
    for mlt in (0.5,1.0,2.0):
        r=minimize(fn,mlt*m2,method="BFGS",options={"gtol":1e-7,"eps":1e-7}); r=minimize(fn,r.x,method="Nelder-Mead",options={"xatol":1e-8,"fatol":1e-9,"maxiter":4000})
        if b is None or r.fun<b.fun: b=r
    best[nm]=b.x; v=b.x; pr=probs(v,w2)
    print("\nbest step for %s: length %.5f ; dead share %.2f ; cos with mean guess %.3f"%(nm,np.linalg.norm(v),(v@QPd@v)/(v@v),v@m2/np.linalg.norm(v)/np.linalg.norm(m2)))
    print("   decision weights: P93 %.3f P94 %.3f P95 %.3f P96 %.3f | E %.3f"%(pr[0],pr[1],pr[2],pr[3],pr.sum()))
    for g,sel in G.items(): pr=probs(v,gw(sel)); print("   if %-10s is right: %.3f %.3f %.3f | %.3f"%(g,pr[0],pr[1],pr[2],pr.sum()))
    pr=probs(v,wk); print("   weights from past forecasts: %.3f %.3f %.3f | %.3f"%(pr[0],pr[1],pr[2],pr.sum()))
a=best["expected steps"]/np.linalg.norm(best["expected steps"]); print("\nlengths along the expected-steps direction (decision weights | dead-light | middle | dead-heavy), each as P93 P94 P95 E:")
for L_ in (0.0002,0.0003,0.0004,0.0005,0.0006,0.0007,0.0008,0.0009,0.001,0.0012):
    row=[probs(L_*a,w2)]+[probs(L_*a,gw(sel)) for sel in G.values()]
    print("   %.4f: "%L_+" | ".join("%.3f %.3f %.3f %.3f"%(p_[0],p_[1],p_[2],p_.sum()) for p_ in row))
np.save("w3_esteps.npy",best["expected steps"]); np.save("w3_p93.npy",best["P(>=99.9993)"]); np.save("comp_w_decision.npy",w2)
