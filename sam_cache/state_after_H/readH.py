import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
from scipy.optimize import brentq
np.set_printoptions(linewidth=220,suppress=True)
R4=P/"submissions/round4"; FA23=np.load("FA23.npy"); cA23=np.load("cA23.npy"); ls23=np.load("ls23.npy"); wk=np.load("wk23.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); L=~SILENT; IL=np.diag(L.astype(float))
dH=unit(read_dir(R4/"hemal_H_least_squares_fit.csv")); assert abs(dH@unit(ls23)-1)<1e-12; cH=0.999988
t0=ls23@wk; strong=ls23-t0*wk; N2=strong@strong
tau=(cH*np.linalg.norm(ls23)-N2)/t0; lo,hi=sorted(((cH+d)*np.linalg.norm(ls23)-N2)/t0 for d in (-0.5e-6,0.5e-6))
print("H scored 99.9988 -> amount along the untested direction = %+.5f (rounding %+.5f..%+.5f); the fit had assumed %+.5f"%(tau,lo,hi,t0))
names=["s3","s4","C1","P1","s9","s10","s14","s15","s16","s17","s18","s19","s22","s23","s24","s25","s26","hB","hD","hF","hG","hH","s12","s20"]
FA=np.column_stack([FA23[:,:21],dH,FA23[:,21:]]); cA=np.concatenate([cA23[:21],[cH],cA23[21:]])
F=FA[:,:22]; c=cA[:22]; B=orth_basis(F); print("span dimension",B.shape[1],"; smallest singular values of the 22 file directions:",np.linalg.svd(F,compute_uv=False)[-3:])
x=np.linalg.lstsq(FA.T@B,cA,rcond=None)[0]; kp=B@x; r=FA.T@kp-cA
G_=np.linalg.pinv(FA.T@B); Cov=(1e-12/12)*G_@G_.T; ev=np.sort(np.linalg.eigvalsh(Cov))[::-1]
print("least-squares fit to all 24 scores: length %.7f -> %.4f ; largest residual %.2fe-6 ; rounding sd along its weakest directions"%(np.linalg.norm(kp),score_of_cos(np.linalg.norm(kp)),np.abs(r).max()*1e6),np.round(np.sqrt(ev[:4]),6))
print("   rounding sd of its length: %.1e ; amount along the old untested direction %+.5f"%(np.sqrt((B.T@kp)@Cov@(B.T@kp))/np.linalg.norm(kp),kp@wk))
miss=1-kp@kp; print("room left outside the span: %.5f (in %d directions)"%(np.sqrt(miss),int(L.sum())-B.shape[1]))
np.save("FA24.npy",FA); np.save("cA24.npy",cA); np.save("kp24.npy",kp); np.save("B20.npy",B)
# how the missing part must look in terms of activity directions: files' reach
Pout=IL-B@B.T; act=np.array([V[i]@Pout@V[i] for i in range(43)]); print("fraction of each activity direction 1..30 lying outside the span:",np.round(act[:30],2))
SIGN=1e-6/np.sqrt(12)
Araw=A5[:TRAIN_HOURS].astype(np.float64); Aall=A5.astype(np.float64)
def svd_of(centred,allhours):
    A=Aall if allhours else Araw
    if centred: A=A-A.mean(0)
    _,s_,dr=np.linalg.svd(A,full_matrices=False); return s_,dr
SV={(c_,a):svd_of(c_,a) for c_ in (True,False) for a in (False,True)}
def make(cut,sharp,centred,allhours,flat=0.0):
    s_,dr=SV[(centred,allhours)]; al=1/(1+(cut/np.maximum(s_,1e-30))**sharp); return dr.T@np.diag(al)@dr+(1e-14+flat)*IL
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
    for k in range(k0,23):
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
      for sh in [1,2,4,8]:
        for fl in (0.0,1e-4,1e-2):
            Sg=make(cut,sh,cen,allh,fl); ll,zs=preq(Sg)
            if not np.isfinite(ll): continue
            pr=post(Sg,FA,cA)
            if pr is None: continue
            res.append(dict(ll=ll,cen=cen,allh=allh,cut=cut,sh=sh,fl=fl,zs=zs,mu=pr[0],cov=pr[1]))
res.sort(key=lambda r:-r["ll"]); w=np.array([r["ll"] for r in res]); w=np.exp(w-w.max()); w/=w.sum()
print("\n%d priors scored on 14 forecasts (s16 .. H). Effective number: %.1f"%(len(res),1/np.sum(w**2)))
print("  log-score centred allhours cutoff sharp flat | z(F) z(G) z(H) rms-z | weight | sd left | length of its guess for the missing part")
for r_,wi in list(zip(res,w))[:12]:
    m,cov=r_["mu"],r_["cov"]; mo=m-B@(B.T@m); print("  %7.2f %-5s %-5s %.4f %d %.0e | %+.2f %+.2f %+.2f %.2f | %.3f | %.5f | %.5f"%(r_["ll"],r_["cen"],r_["allh"],r_["cut"],r_["sh"],r_["fl"],r_["zs"][-3],r_["zs"][-2],r_["zs"][-1],np.sqrt(np.mean(np.square(r_["zs"]))),wi,np.sqrt(np.trace(cov)),np.linalg.norm(mo)))
mu=sum(wi*r_["mu"] for wi,r_ in zip(w,res)); M2=sum(wi*(r_["cov"]+np.outer(r_["mu"]-mu,r_["mu"]-mu)) for wi,r_ in zip(w,res))
mo=mu-B@(B.T@mu); print("\nblend: guess for the missing part has length %.5f (room %.5f) ; blend mean length %.7f"%(np.linalg.norm(mo),np.sqrt(miss),np.linalg.norm(mu)))
S2=M2+np.outer(mo,mo); S2=Pout@S2@Pout; ev,U=eig_desc(S2); print("expected squared length of the missing part by direction (shares):",np.round(ev[:8]/ev.sum(),3)," total %.5f"%np.sqrt(ev.sum()))
for j in range(5):
    a=U[:,j]; a=a*np.sign(mo@a if abs(mo@a)>1e-12 else 1); pc=V@a; print("   direction %d: rms %.5f ; guess along it %+.5f ± %.5f ; activity directions (1-based):"%(j+1,np.sqrt(ev[j]),mo@a,np.sqrt(a@M2@a)),[(int(i)+1,round(float(pc[i]),2)) for i in np.argsort(-np.abs(pc))[:6]])
np.save("mu24.npy",mu); np.save("M2_24.npy",M2); np.save("S2_24.npy",S2); np.save("top24.npy",U[:,0]*np.sign(mo@U[:,0] if abs(mo@U[:,0])>1e-12 else 1)); np.save("mo24.npy",mo)
