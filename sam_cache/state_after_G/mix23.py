import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
from scipy.optimize import brentq
from math import erf
np.set_printoptions(linewidth=220,suppress=True)
FA=np.load("FA23.npy"); cA=np.load("cA23.npy"); ls=np.load("ls23.npy"); wk=np.load("wk23.npy"); mh=np.load("mh.npy"); L=~SILENT; IL=np.diag(L.astype(float))
names=["s3","s4","C1","P1","s9","s10","s14","s15","s16","s17","s18","s19","s22","s23","s24","s25","s26","hB","hD","hF","hG"]
F=FA[:,:21]; c=cA[:21]; SIGN=1e-6/np.sqrt(12)
strong=ls-(ls@wk)*wk; budget=1-strong@strong; print("strong part: length %.7f ; room left %.5f"%(np.linalg.norm(strong),np.sqrt(budget)))
Araw=A5[:TRAIN_HOURS].astype(np.float64); Aall=A5.astype(np.float64)
def svd_of(centred,allhours):
    A=Aall if allhours else Araw
    if centred: A=A-A.mean(0)
    _,sz,dr=np.linalg.svd(A,full_matrices=False); return sz,dr
SV={(c_,a):svd_of(c_,a) for c_ in (True,False) for a in (False,True)}
def make(cut,sharp,centred,allhours,flat=0.0,power=0.0):
    sz,dr=SV[(centred,allhours)]; al=(sz/sz[0])**power/(1+(cut/np.maximum(sz,1e-30))**sharp); al=al/al.max(); return dr.T@np.diag(al)@dr+(1e-14+flat)*IL
def post(Sig,Fk,ck,sig=SIGN):
    SF=Sig@Fk; G=Fk.T@SF; n=len(ck)
    def stats(ls2):
        s2=np.exp(ls2); K=np.linalg.inv(G+(sig**2/s2)*np.eye(n)); mu=SF@(K@ck); cov=s2*(Sig-SF@K@SF.T); return mu,cov
    f=lambda ls2: (lambda mc: mc[0]@mc[0]+np.trace(mc[1])-1)(stats(ls2))
    try: ls2=brentq(f,np.log(1e-10),np.log(1e6),xtol=1e-10)
    except ValueError: return None
    mu,cov=stats(ls2); return mu,(cov+cov.T)/2
def preq(Sig,k0=9):
    tot=0; zs=[]
    for k in range(k0,22):
        r=post(Sig,F[:,:k-1],c[:k-1])
        if r is None: return -np.inf,[]
        mu,cov=r; d=F[:,k-1]; var=d@cov@d+SIGN**2
        if var<=0: return -np.inf,[]
        z=(c[k-1]-d@mu)/np.sqrt(var); tot+=-0.5*z*z-0.5*np.log(2*np.pi*var); zs.append(z)
    return tot,zs
res=[]
for cen in (False,True):
  for allh in (False,True):
    for cut in [1e-4,2e-4,3e-4,5e-4,7e-4,0.001,0.0015,0.002,0.003,0.005,0.008]:
      for sh in [1,2,4,8]:
        for fl in (0.0,1e-4,1e-2):
            Sg=make(cut,sh,cen,allh,fl); ll,zs=preq(Sg)
            if not np.isfinite(ll): continue
            pr=post(Sg,FA,cA)
            if pr is None: continue
            res.append(dict(ll=ll,cen=cen,allh=allh,cut=cut,sh=sh,fl=fl,zs=zs,mu=pr[0],cov=pr[1]))
res.sort(key=lambda r:-r["ll"]); w=np.array([r["ll"] for r in res]); w=np.exp(w-w.max()); w/=w.sum()
print("%d priors scored on 13 forecasts (s16 .. G), rounding modelled. Effective number: %.1f"%(len(res),1/np.sum(w**2)))
print("  log-score centred allhours cutoff sharp flat | z(F) z(G) rms-z | weight | weak dir: mean ± sd | total sd left | |mean|")
for r,wi in list(zip(res,w))[:14]:
    mu,cov=r["mu"],r["cov"]; print("  %7.2f %-5s %-5s %.4f %d %.0e | %+.2f %+.2f %.2f | %.3f | %+.5f ± %.5f | %.5f | %.7f"%(r["ll"],r["cen"],r["allh"],r["cut"],r["sh"],r["fl"],r["zs"][-2],r["zs"][-1],np.sqrt(np.mean(np.square(r["zs"]))),wi,mu@wk,np.sqrt(wk@cov@wk),np.sqrt(np.trace(cov)),np.linalg.norm(mu)))
mu=sum(wi*r["mu"] for wi,r in zip(w,res)); M2=sum(wi*(r["cov"]+np.outer(r["mu"]-mu,r["mu"]-mu)) for wi,r in zip(w,res))
print("\nmixture mean: length %.7f ; amount along the weak direction %+.5f ± %.5f ; cos with G %.7f ; with strong part %.7f"%(np.linalg.norm(mu),mu@wk,np.sqrt(wk@M2@wk),unit(mu)@unit(np.load("solution_top18.npy")),unit(mu)@unit(strong)))
ev,U=eig_desc(M2); print("uncertainty left: total sd %.5f ; shares of the top directions"%np.sqrt(ev.sum()),np.round(ev[:8]/ev.sum(),3))
V=np.load("Vtrain.npy")
for j in range(4):
    a=U[:,j]; pc=V@a; print("   direction %d: sd %.5f ; cos with weak direction %+.3f ; mean along it %+.5f ; main activity directions (1-based):"%(j+1,np.sqrt(ev[j]),a@wk,mu@a),[(int(i)+1,round(float(pc[i]),2)) for i in np.argsort(-np.abs(pc))[:6]])
np.save("mu23.npy",mu); np.save("M2_23.npy",M2)
