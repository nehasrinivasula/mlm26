import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
from scipy.optimize import brentq
np.set_printoptions(linewidth=220,suppress=True)
FA=np.load("FA27.npy"); cA=np.load("cA27.npy"); kp=np.load("kp27.npy"); B=np.load("B23.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); L=~SILENT; IL=np.diag(L.astype(float))
F=FA[:,:25]; c=cA[:25]; Pout=IL-B@B.T; miss=1-kp@kp; SIGN=1e-6/np.sqrt(12)
Araw=A5[:TRAIN_HOURS].astype(np.float64)
def svd_of(centred):
    A=Araw-Araw.mean(0) if centred else Araw
    _,s_,dr=np.linalg.svd(A,full_matrices=False); return s_,dr
SV={c_:svd_of(c_) for c_ in (True,False)}
def make(cut,sharp,centred,fa,fd,nd):
    s_,dr=SV[centred]; al=1/(1+(cut/np.maximum(s_,1e-30))**sharp)
    Pd=V[43-nd:43].T@V[43-nd:43] if nd>0 else np.zeros((56,56))
    return dr.T@np.diag(al)@dr+1e-14*IL+fa*(IL-Pd)+fd*Pd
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
for cen in (True,False):
  for cut in [0.0015,0.002,0.003,0.005]:
    for sh in [4,8,16]:
      for fa in (1e-3,3e-3,1e-2,3e-2,0.1):
        for nd in (13,11):
          for fr in (0.0,0.03,0.1,0.3,1.0,3.0,10.0,30.0):
            if nd==11 and fr==1.0: continue
            fd=fa*fr; Sg=make(cut,sh,cen,fa,fd,nd); ll,zs=preq(Sg)
            if not np.isfinite(ll): continue
            pr=post(Sg,FA,cA)
            if pr is None: continue
            res.append(dict(ll=ll,cen=cen,cut=cut,sh=sh,fa=fa,fr=fr,nd=nd,zs=zs,mu=pr[0],cov=pr[1]))
res.sort(key=lambda r:-r["ll"]); w=np.array([r["ll"] for r in res]); w=np.exp(w-w.max()); w/=w.sum()
print("%d priors scored on 17 forecasts. Effective number: %.1f"%(len(res),1/np.sum(w**2)))
print("  log-score centred cutoff sharp alive-floor dead/alive ndead | z(I) z(J) z(K) rms-z | weight | length of guess for missing part | expected share of missing squared length in the dead subspace")
Pd13=V[30:43].T@V[30:43]
for r_,wi in list(zip(res,w))[:22]:
    m,cov=r_["mu"],r_["cov"]; mo=Pout@m; S2=Pout@(cov+np.outer(mo,mo))@Pout
    print("  %7.2f %-5s %.4f %2d %.0e %5.2f %2d | %+.2f %+.2f %+.2f %.2f | %.3f | %.5f | %.2f"%(r_["ll"],r_["cen"],r_["cut"],r_["sh"],r_["fa"],r_["fr"],r_["nd"],r_["zs"][-3],r_["zs"][-2],r_["zs"][-1],np.sqrt(np.mean(np.square(r_["zs"]))),wi,np.linalg.norm(mo),np.trace(Pd13@S2)/np.trace(S2)))
print("weight by dead/alive floor ratio:",{fr:round(float(sum(wi for wi,r_ in zip(w,res) if r_["fr"]==fr)),3) for fr in (0.0,0.03,0.1,0.3,1.0,3.0,10.0,30.0)})
print("best log-score by ratio:",{fr:round(max([r_["ll"] for r_ in res if r_["fr"]==fr],default=-1),2) for fr in (0.0,0.03,0.1,0.3,1.0,3.0,10.0,30.0)})
print("weight by number of dead directions:",{nd:round(float(sum(wi for wi,r_ in zip(w,res) if r_["nd"]==nd)),3) for nd in (13,11)})
mu=sum(wi*r_["mu"] for wi,r_ in zip(w,res)); M2=sum(wi*(r_["cov"]+np.outer(r_["mu"]-mu,r_["mu"]-mu)) for wi,r_ in zip(w,res))
mo=Pout@mu; S2=Pout@(M2+np.outer(mo,mo))@Pout; ev,U=eig_desc(S2)
print("\nblend: guess for the missing part has length %.5f (room %.5f) ; expected share in the dead subspace %.2f"%(np.linalg.norm(mo),np.sqrt(miss),np.trace(Pd13@S2)/np.trace(S2)))
print("shares by direction:",np.round(ev[:10]/ev.sum(),3))
for j in range(5):
    a=U[:,j]; a=a*np.sign(mo@a if abs(mo@a)>1e-12 else 1); pc=V@a; print("   direction %d: rms %.5f ; guess %+.5f ± %.5f ; dead share %.2f ; activity directions:"%(j+1,np.sqrt(ev[j]),mo@a,np.sqrt(max(0,a@Pout@M2@Pout@a)),a@Pd13@a),[(int(i)+1,round(float(pc[i]),2)) for i in np.argsort(-np.abs(pc))[:6]])
np.save("mu27c.npy",mu); np.save("M2_27c.npy",M2); np.save("S2_27c.npy",S2); np.save("mo27c.npy",mo)
old=np.load("mo27.npy"); print("cos between this guess and the earlier blend's guess: %.3f (lengths %.5f, %.5f)"%(unit(mo)@unit(old),np.linalg.norm(mo),np.linalg.norm(old)))
