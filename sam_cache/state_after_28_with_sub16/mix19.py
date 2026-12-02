import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
from scipy.optimize import brentq
np.set_printoptions(linewidth=220,suppress=True)
F=np.load("F19.npy"); c=np.load("c19.npy"); e1=np.load("e1.npy"); e2=np.load("e2.npy"); k18=np.load("k18base.npy"); L=~SILENT; IL=np.diag(L.astype(float))
names=["s3","s4","C1","P1","s9","s10","s14","s15","s16","s17","s18","s19","s22","s23","s24","s25","s26","hB","hD"]
SIGN=1e-6/np.sqrt(12); budget=1-k18@k18
Araw=A5[:TRAIN_HOURS].astype(np.float64); Aall=A5.astype(np.float64)
def svd_of(centred,allhours):
    A=Aall if allhours else Araw
    if centred: A=A-A.mean(0)
    _,sz,dr=np.linalg.svd(A,full_matrices=False); return sz,dr
SV={(c_,a):svd_of(c_,a) for c_ in (True,False) for a in (False,True)}
def make(cut,sharp,centred=True,allhours=False,flat=0.0):
    sz,dr=SV[(centred,allhours)]; al=1/(1+(cut/np.maximum(sz,1e-30))**sharp); return dr.T@np.diag(al)@dr+(1e-12+flat)*IL
def post(Sig,Fk,ck,sig=SIGN):
    SF=Sig@Fk; G=Fk.T@SF; n=len(ck)
    def stats(ls2):
        s2=np.exp(ls2); K=np.linalg.inv(G+(sig**2/s2)*np.eye(n)); mu=SF@(K@ck); cov=s2*(Sig-SF@K@SF.T); return mu,cov
    f=lambda ls2: (lambda mc: mc[0]@mc[0]+np.trace(mc[1])-1)(stats(ls2))
    try: ls2=brentq(f,np.log(1e-9),np.log(1e5),xtol=1e-10)
    except ValueError: return None
    mu,cov=stats(ls2); return mu,(cov+cov.T)/2
def preq(Sig,k0=9):
    tot=0; zs=[]
    for k in range(k0,20):
        r=post(Sig,F[:,:k-1],c[:k-1])
        if r is None: return -np.inf,[]
        mu,cov=r; d=F[:,k-1]; var=d@cov@d+SIGN**2
        if var<=0: return -np.inf,[]
        z=(c[k-1]-d@mu)/np.sqrt(var); tot+=-0.5*z*z-0.5*np.log(2*np.pi*var); zs.append(z)
    return tot,zs
res=[]
for cen in (True,False):
  for allh in (False,True):
    for cut in [1e-4,2e-4,5e-4,0.001,0.002,0.003,0.005,0.008,0.012,0.02,0.05]:
      for sh in [1,2,4,8]:
        for fl in (0.0,0.01,0.1):
            Sg=make(cut,sh,cen,allh,fl); ll,zs=preq(Sg)
            if not np.isfinite(ll): continue
            pr=post(Sg,F,c)
            if pr is None: nskip=globals().get("nskip",0)+1; globals()["nskip"]=nskip; continue
            mu,cov=pr; res.append(dict(ll=ll,cen=cen,allh=allh,cut=cut,sh=sh,fl=fl,rmsz=np.sqrt(np.mean(np.square(zs))),z16=zs[0],mu=mu,cov=cov))
res.sort(key=lambda r:-r["ll"]); w=np.array([r["ll"] for r in res]); w=np.exp(w-w.max()); w/=w.sum()
print("skipped (no unit-length solution):",globals().get("nskip",0)); print("%d priors scored on 11 forecasts (s16 onward), rounding modelled. Effective number in the mixture: %.1f"%(len(res),1/np.sum(w**2)))
print("  log-score centred allhours cutoff sharp flat rms-z z(s16) | weight | e1: mean | e2: mean ± sd | |mean| | share of leftover variance on e2")
for r,wi in list(zip(res,w))[:16]:
    mu,cov=r["mu"],r["cov"]; print("  %7.2f %-5s %-5s %.4f %d %.2f  %.2f %+.2f | %.3f | %+.5f | %+.5f ± %.5f | %.6f | %.2f"%(r["ll"],r["cen"],r["allh"],r["cut"],r["sh"],r["fl"],r["rmsz"],r["z16"],wi,mu@e1,mu@e2,np.sqrt(e2@cov@e2),np.linalg.norm(mu),e2@cov@e2/np.trace(cov)))
sam=[i for i,r in enumerate(res) if r["cen"] and not r["allh"] and r["cut"]==0.005 and r["sh"]==4 and r["fl"]==0]; print("Sam's setting:",("rank %d of %d"%(sam[0]+1,len(res))) if sam else "no unit-length solution once s16 is included")
Sg=make(0.005,4); ll,zs=preq(Sg); print("   its forecasts: log-score %.2f, z-scores"%ll,np.round(zs,2))
# mixture moments
mu=sum(wi*r["mu"] for wi,r in zip(w,res)); M2=sum(wi*(r["cov"]+np.outer(r["mu"]-mu,r["mu"]-mu)) for wi,r in zip(w,res))
m_e2=np.array([r["mu"]@e2 for r in res]); s_e2=np.array([np.sqrt(e2@r["cov"]@e2) for r in res])
from math import erf
pp=sum(wi*0.5*(1+erf(m/(s*np.sqrt(2)))) for wi,m,s in zip(w,m_e2,s_e2))
print("\nmixture: amount along e2 = %+.5f ± %.5f ; P(amount > 0) = %.2f ; amount along e1 = %+.5f ± %.5f"%(mu@e2,np.sqrt(e2@M2@e2),pp,mu@e1,np.sqrt(e1@M2@e1)))
print("mixture posterior mean: norm %.6f ; cos with the e2-free base %.7f"%(np.linalg.norm(mu),unit(mu)@unit(k18)))
ev,U=eig_desc(M2); print("posterior uncertainty: variance shares of the top directions",np.round(ev[:6]/ev.sum(),3)," total sd %.5f (budget length %.5f)"%(np.sqrt(ev.sum()),np.sqrt(budget)))
for j in range(3): print("   direction %d: sd %.5f ; cos with e2 %+.3f ; with e1 %+.3f ; mean along it %+.5f"%(j+1,np.sqrt(ev[j]),U[:,j]@e2,U[:,j]@e1,mu@U[:,j]))
np.save("mu_mix19.npy",mu); np.save("M2_mix19.npy",M2)
