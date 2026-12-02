# Blend of priors after L, stable solver. Scores up to J: prequential (16 forecasts, Gaussian at the midpoint).
# K and L: exact intervals on the cosines of those two files (their joint probability under each prior).
import sys; sys.dont_write_bytecode=True
exec(open("core.py").read())
import warnings, pickle; warnings.simplefilter("ignore")
FA=np.load("FA28.npy"); cA=np.load("cA28.npy")
STJ=P/"sam_cache/state_after_J"; p26=np.load(STJ/"pinned_part.npy"); aK=np.load(STJ/"axis.npy"); aL=np.load("aL.npy"); Q19=np.load("Q19.npy")
E=np.column_stack([unit(p26),aK,aL,Q19]); assert np.allclose(E.T@E,np.eye(22),atol=1e-9)
F=FA[:,:24]; c=cA[:24]; i26=list(range(24))+[26,27]; F26=FA[:,i26]; c26=cA[i26]; dK=FA[:,24]; dL=FA[:,25]; D2=np.column_stack([dK,dL])
nK,nL=16,24
gK=0.9999915+(np.arange(nK)+0.5)/nK*1e-6; gL=0.9999925+(np.arange(nL)+0.5)/nL*1e-6; ZZ=np.array([(a,b) for a in gK for b in gL]); CELL=(1e-6/nK)*(1e-6/nL)
def preq(Sig,Sh,k0=9,k1=25):
    tot=0; zs=[]
    for k in range(k0,k1):
        r_=Post(Sig,Sh,F[:,:k-1],c[:k-1]).solve()
        if r_ is None: return -np.inf,[]
        m,cov,_=r_; d=F[:,k-1]; var=d@cov@d+SIGN**2
        if var<=0: return -np.inf,[]
        z=(c[k-1]-d@m)/np.sqrt(var); tot+=-0.5*z*z-0.5*np.log(2*np.pi*var); zs.append(z)
    return tot,zs
def trunc(m,cov):
    H=cov@D2; S2=D2.T@H; mu2=D2.T@m; S2i=np.linalg.inv(S2); dz=ZZ-mu2; lq=-0.5*np.einsum("ni,ij,nj->n",dz,S2i,dz); lmax=lq.max(); om=np.exp(lq-lmax)
    logmass=lmax+np.log(om.sum()*CELL)-np.log(2*np.pi*np.sqrt(np.linalg.det(S2))); om=om/om.sum(); ez=om@dz; Ezz=(dz*om[:,None]).T@dz; HH=H.T@H
    e2=m@m+2*(m@H)@S2i@ez+np.trace(S2i@HH@S2i@Ezz)+np.trace(cov)-np.trace(S2i@HH)
    sK=np.sqrt(S2[0,0]); logmassK=np.log(max(norm.cdf((0.9999925-mu2[0])/sK)-norm.cdf((0.9999915-mu2[0])/sK),1e-300))
    return logmass,logmassK,e2,mu2,S2
def joint(Sig,Sh):
    r0=Post(Sig,Sh,FA,cA).solve()
    if r0 is None: return None
    p=Post(Sig,Sh,F26,c26); f=lambda ls2: trunc(*p.stats(ls2))[2]-1; ls2=None
    for wdt in (1.0,2.0,4.0):
        try: ls2=brentq(f,r0[2]-wdt,r0[2]+wdt,xtol=1e-10); break
        except ValueError: pass
    if ls2 is None: return None
    m,cov=p.stats(ls2); lm,lmK,e2,mu2,S2=trunc(m,cov)
    return dict(m22=E.T@m,C22=E.T@cov@E,logmass=lm,logmassK=lmK,ls2=ls2,ls2_gauss=r0[2],mu2=mu2,S2=S2,out_of_E=float(np.trace(cov)-np.trace(E.T@cov@E)),m28=r0[0],tr28=float(np.trace(r0[1])))
res=[]; nfail=0
for cen in (True,False):
  for cut in [0.001,0.0015,0.002,0.003,0.004,0.005,0.0065,0.008,0.012]:
    for sh in [2,4,8,16,32]:
      for fa in (3e-4,1e-3,3e-3,1e-2,3e-2,0.1,0.3):
        for nd in (13,11):
          for fr in (0.0,0.03,0.1,0.3,1.0,3.0,10.0,30.0):
            if nd==11 and fr==1.0: continue
            Sg=make(cut,sh,cen,fa,fa*fr,nd); Sh=sqrtm_psd(Sg); ll,zs=preq(Sg,Sh)
            if not np.isfinite(ll): nfail+=1; continue
            j=joint(Sg,Sh)
            if j is None: nfail+=1; continue
            # the earlier way of scoring K and L (Gaussian density at the midpoint), for comparison
            rK=Post(Sg,Sh,F,c).solve(); rL=Post(Sg,Sh,FA[:,:25],cA[:25]).solve()
            if rK is None or rL is None: nfail+=1; continue
            vK=dK@rK[1]@dK+SIGN**2; zKo=(cA[24]-dK@rK[0])/np.sqrt(vK); llK=-0.5*zKo**2-0.5*np.log(2*np.pi*vK)
            vL=dL@rL[1]@dL; zLo=(cA[25]-dL@rL[0])/np.sqrt(vL+SIGN**2)
            pL=norm.cdf((0.9999935-dL@rL[0])/np.sqrt(vL))-norm.cdf((0.9999925-dL@rL[0])/np.sqrt(vL))
            res.append(dict(ll=ll,cen=cen,cut=cut,sh=sh,fa=fa,fr=fr,nd=nd,zs=zs,zK=zKo,zL=zLo,llK=llK,pL_old=pL,**j))
print(len(res),"priors scored;",nfail,"had no valid scale or forecast")
pickle.dump(res,open("resL3.pkl","wb"))
