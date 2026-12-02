# Weak-tail priors: variance of the truth along weak activity direction i proportional to (1/size_i)^gamma,
# zero (or a small floor) beyond the last "alive" direction.  Scored the same way as before.
import sys; sys.dont_write_bytecode=True
src=open("mixK3.py").read().split("res=[]")[0]
exec(src)
szu=sz.copy()              # uncentred sizes for the 43 directions (training hours)
def make4(cut,sharp,centred,f,gam,ka,fdead,kw=18):
    s_,dr=SV[centred]; al=1/(1+(cut/np.maximum(s_,1e-30))**sharp)
    tail=np.full(43,f); idx=np.arange(kw,ka); tail[idx]=f*(szu[kw]/szu[idx])**gam      # flat floor on the strong directions, growing tail after direction kw
    tail[ka:]=fdead
    return dr.T@np.diag(al)@dr+1e-14*IL+V.T@np.diag(tail)@V
res=[]
for cen in (True,):
  for cut in (0.002,0.003,0.005):
    for sh in (8,):
      for f in (3e-3,1e-2,3e-2,1e-1):
        for gam in (0.0,0.1,0.2,0.3,0.5,1.0):
          for ka in (30,32,33,43):
            for fdr in (0.0,1.0):
                if ka==43 and fdr>0: continue
                fd=fdr*f; Sg=make4(cut,sh,cen,f,gam,ka,fd); ll,zs=preq(Sg)
                if not np.isfinite(ll): continue
                pr=post(Sg,FA,cA)
                if pr is None: continue
                res.append(dict(ll=ll,cut=cut,f=f,gam=gam,ka=ka,fdr=fdr,zs=zs,mu=pr[0],cov=pr[1]))
res.sort(key=lambda r:-r["ll"]); w=np.array([r["ll"] for r in res]); w=np.exp(w-w.max()); w/=w.sum()
print("%d priors. best log-scores (compare 154.10 for the two-floor best, 153.6 for equal floors):"%len(res))
print("  log-score cut floor gamma last-alive dead/floor | z(I) z(J) z(K) rms-z | weight | guess length | share of expected missing squared length: dirs 22-24, 25-28, 29-30, 31-32, 33-43")
def shares(S2):
    tr=np.trace(S2); f_=lambda a,b: np.trace(V[a:b]@S2@V[a:b].T)/tr; return f_(21,24),f_(24,28),f_(28,30),f_(30,32),f_(32,43)
for r_,wi in list(zip(res,w))[:24]:
    m,cov=r_["mu"],r_["cov"]; mo=Pout@m; S2=Pout@(cov+np.outer(mo,mo))@Pout; sh_=shares(S2)
    print("  %7.2f %.3f %.0e %.1f %2d %.0f | %+.2f %+.2f %+.2f %.2f | %.3f | %.5f | %.2f %.2f %.2f %.2f %.2f"%(r_["ll"],r_["cut"],r_["f"],r_["gam"],r_["ka"],r_["fdr"],r_["zs"][-3],r_["zs"][-2],r_["zs"][-1],np.sqrt(np.mean(np.square(r_["zs"]))),wi,np.linalg.norm(mo),*sh_))
print("best log-score by gamma:",{g:round(max(r_["ll"] for r_ in res if r_["gam"]==g),2) for g in (0.0,0.1,0.2,0.3,0.5,1.0)})
print("best log-score by last alive direction:",{k:round(max(r_["ll"] for r_ in res if r_["ka"]==k),2) for k in (30,32,33,43)})
print("best by (gamma, dead floor on/off):",{(g,d):round(max([r_["ll"] for r_ in res if r_["gam"]==g and r_["fdr"]==d],default=-1),2) for g in (0.0,0.1,0.2,0.3,0.5) for d in (0.0,1.0)})
