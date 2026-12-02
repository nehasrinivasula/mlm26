import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
from scipy.optimize import brentq
np.set_printoptions(linewidth=220,suppress=True)
FA=np.load("FA27.npy"); cA=np.load("cA27.npy"); kp=np.load("kp27.npy"); B=np.load("B23.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); L=~SILENT; IL=np.diag(L.astype(float))
F=FA[:,:25]; c=cA[:25]; Pout=IL-B@B.T; miss=1-kp@kp; SIGN=1e-6/np.sqrt(12)
print("largest raw singular value (uncentred training hours): %.3f ; directions 19..25 raw:"%sz[0],np.round(sz[18:25],5))
Araw=A5[:TRAIN_HOURS].astype(np.float64); Aall=A5.astype(np.float64)
def svd_of(centred,allhours):
    A=Aall if allhours else Araw
    if centred: A=A-A.mean(0)
    _,s_,dr=np.linalg.svd(A,full_matrices=False); return s_,dr
SV={(c_,a):svd_of(c_,a) for c_ in (True,False) for a in (False,True)}
def make(cut,sharp,centred,allhours,flat=0.0,hardK=None):
    s_,dr=SV[(centred,allhours)]
    al=(np.arange(len(s_))<hardK).astype(float) if hardK else 1/(1+(cut/np.maximum(s_,1e-30))**sharp)
    return dr.T@np.diag(al)@dr+(1e-14+flat)*IL
def post(Sig,Fk,ck,sig=SIGN):
    SF=Sig@Fk; G=Fk.T@SF; n=len(ck)
    def stats(ls2):
        s2=np.exp(ls2); K=np.linalg.inv(G+(sig**2/s2)*np.eye(n)); m=SF@(K@ck); cov=s2*(Sig-SF@K@SF.T); return m,cov
    f=lambda ls2: (lambda mc: mc[0]@mc[0]+np.trace(mc[1])-1)(stats(ls2))
    try: ls2=brentq(f,np.log(1e-10),np.log(1e6),xtol=1e-10)
    except ValueError: return None
    m,cov=stats(ls2); return m,(cov+cov.T)/2
def preq(Sig,k0=9):
    tot=0; zs=[]
    for k in range(k0,26):
        r_=post(Sig,F[:,:k-1],c[:k-1])
        if r_ is None: return -np.inf,[]
        m,cov=r_; d=F[:,k-1]; var=d@cov@d+SIGN**2
        if var<=0: return -np.inf,[]
        z=(c[k-1]-d@m)/np.sqrt(var); tot+=-0.5*z*z-0.5*np.log(2*np.pi*var); zs.append(z)
    return tot,zs
res=[]
for cen in (False,True):
  for allh in (False,True):
    for cut in [1e-4,2e-4,3e-4,5e-4,7e-4,0.001,0.0015,0.002,0.003,0.005,0.008]:
      for sh in [1,2,4,8,16]:
        for fl in (0.0,1e-4,1e-3,3e-3,1e-2,3e-2,0.1,0.3,1.0):
            Sg=make(cut,sh,cen,allh,fl); ll,zs=preq(Sg)
            if not np.isfinite(ll): continue
            pr=post(Sg,FA,cA)
            if pr is None: continue
            res.append(dict(ll=ll,cen=cen,allh=allh,cut=cut,sh=sh,fl=fl,hk=0,zs=zs,mu=pr[0],cov=pr[1]))
    for hk in range(12,31):
        for fl in (1e-6,1e-5,1e-4,1e-3,1e-2,3e-2,0.1,0.3):
            Sg=make(0,0,cen,allh,fl,hardK=hk); ll,zs=preq(Sg)
            if not np.isfinite(ll): continue
            pr=post(Sg,FA,cA)
            if pr is None: continue
            res.append(dict(ll=ll,cen=cen,allh=allh,cut=0,sh=0,fl=fl,hk=hk,zs=zs,mu=pr[0],cov=pr[1]))
res.sort(key=lambda r:-r["ll"]); w=np.array([r["ll"] for r in res]); w=np.exp(w-w.max()); w/=w.sum()
print("\n%d priors scored on 17 forecasts (s16 .. K). Effective number: %.1f"%(len(res),1/np.sum(w**2)))
print("  log-score centred allhours cutoff sharp flat hardK | z(I) z(J) z(K) rms-z | weight | sd left | length of its guess for the missing part")
for r_,wi in list(zip(res,w))[:16]:
    m,cov=r_["mu"],r_["cov"]; mo=m-B@(B.T@m); print("  %7.2f %-5s %-5s %.4f %d %.0e %2d | %+.2f %+.2f %+.2f %.2f | %.3f | %.5f | %.5f"%(r_["ll"],r_["cen"],r_["allh"],r_["cut"],r_["sh"],r_["fl"],r_["hk"],r_["zs"][-3],r_["zs"][-2],r_["zs"][-1],np.sqrt(np.mean(np.square(r_["zs"]))),wi,np.sqrt(np.trace(cov)),np.linalg.norm(mo)))
print("  total weight on hard top-K priors: %.3f ; on smooth priors: %.3f ; by flat floor:"%(sum(wi for wi,r_ in zip(w,res) if r_["hk"]),sum(wi for wi,r_ in zip(w,res) if not r_["hk"])),{fl:round(float(sum(wi for wi,r_ in zip(w,res) if r_["fl"]==fl)),3) for fl in (0.0,1e-6,1e-5,1e-4,1e-3,3e-3,1e-2,3e-2,0.1,0.3,1.0)})
mu=sum(wi*r_["mu"] for wi,r_ in zip(w,res)); M2=sum(wi*(r_["cov"]+np.outer(r_["mu"]-mu,r_["mu"]-mu)) for wi,r_ in zip(w,res))
mo=mu-B@(B.T@mu); mo=Pout@mo; print("\nblend: guess for the missing part has length %.5f (room %.5f)"%(np.linalg.norm(mo),np.sqrt(miss)))
S2=Pout@(M2+np.outer(mo,mo))@Pout; ev,U=eig_desc(S2); print("expected squared length of the missing part by direction (shares):",np.round(ev[:8]/ev.sum(),3)," total %.5f"%np.sqrt(ev.sum()))
for j in range(6):
    a=U[:,j]; a=a*np.sign(mo@a if abs(mo@a)>1e-12 else 1); pc=V@a; print("   direction %d: rms %.5f ; guess along it %+.5f ± %.5f ; activity directions (1-based):"%(j+1,np.sqrt(ev[j]),mo@a,np.sqrt(max(0,a@Pout@M2@Pout@a))),[(int(i)+1,round(float(pc[i]),2)) for i in np.argsort(-np.abs(pc))[:6]])
print("\nshare of the expected missing squared length on the out-of-span part of each activity direction 19..30:")
for i in range(18,30):
    o=Pout@V[i]; n=np.linalg.norm(o)
    if n>1e-6: o/=n; print("   dir %2d (%.0f%% outside): share %.3f ; guess %+.5f ± %.5f"%(i+1,100*n*n,o@S2@o/np.trace(S2),mo@o,np.sqrt(max(0,o@Pout@M2@Pout@o))))
np.save("mu27.npy",mu); np.save("M2_27.npy",M2); np.save("S2_27.npy",S2); np.save("mo27.npy",mo); np.save("top27.npy",U[:,0]*np.sign(mo@U[:,0] if abs(mo@U[:,0])>1e-12 else 1)); np.save("U27.npy",U); np.save("ev27.npy",ev)
