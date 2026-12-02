import sys; sys.dont_write_bytecode=True
import numpy as np
from pathlib import Path
from scipy.stats import norm
np.set_printoptions(linewidth=220,suppress=True,precision=5)
P=Path("/Users/hemalnayyar/Desktop/UW Madison/Coding Projects/MLM-Fixed Poisened Well/fixing-the-poisoned-well ")
STJ=P/"sam_cache/state_after_J"; p26=np.load(STJ/"pinned_part.npy"); aK=np.load(STJ/"axis.npy"); N26=p26@p26; s=0.002
kp=np.load("kp27.npy"); Q=np.load("Q20.npy"); wk=np.load("comp_w.npy"); MQ=np.load("comp_m.npy"); CQ=np.load("comp_C.npy"); mbar=np.load("mbar.npy")
xh0=kp@aK; xof=lambda c: (c*np.sqrt(N26+s*s)-N26)/s; xlo,xhi=xof(0.9999915),xof(0.9999925); xs=np.linspace(xlo,xhi,81); xs=(xs[1:]+xs[:-1])/2; om=norm.pdf(xs,0.00073,0.00113); om/=om.sum()
TH=0.9999925+1e-6*np.arange(0,7); BLUR=0.05e-6
def probs(w,skill=1.0,xh=xh0):
    den=np.sqrt(N26+xh*xh+w@w); mu=skill*(MQ@w); var=np.einsum("i,kij,j->k",w,CQ,w)+BLUR**2; sd=np.sqrt(var)
    num=N26+xh*xs[None,:,None]+mu[:,None,None]-TH[None,None,:]*den
    return np.einsum("k,i,kij->j",wk,om,norm.cdf(num/sd[:,None,None]))
for nm in ("w_esteps.npy","mbar.npy"):
    a=np.load(nm); a=a/np.linalg.norm(a); print("\ndirection:",nm)
    print("  length | forecast has full skill: P93 P94 P95 E | half skill: P93 P94 E | no skill: P93 P94 E | average of the three: P93 E")
    for L_ in (0.0,0.0002,0.0003,0.0004,0.0005,0.0006,0.0007,0.0008,0.0009,0.001,0.00115,0.0013,0.0015):
        f=probs(L_*a,1.0); h=probs(L_*a,0.5); z=probs(L_*a,0.0)
        print("  %.5f | %.3f %.3f %.3f %.3f | %.3f %.3f %.3f | %.3f %.3f %.3f | %.3f %.3f"%(L_,f[0],f[1],f[2],f.sum(),h[0],h[1],h.sum(),z[0],z[1],z.sum(),(f[0]+h[0]+z[0])/3,(f.sum()+h.sum()+z.sum())/3))
