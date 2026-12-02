import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
D=np.load("D17.npy"); CS=np.load("CS17.npy"); NM=D.shape[1]
Araw=A5[:TRAIN_HOURS].astype(np.float64); Aall=A5.astype(np.float64)
def svd_of(centred,allhours):
    A=Aall if allhours else Araw
    if centred: A=A-A.mean(0)
    _,sz,dr=np.linalg.svd(A,full_matrices=False); return sz,dr
SV={(c,a):svd_of(c,a) for c in (True,False) for a in (False,True)}
def make(cut,sharp,centred=True,allhours=False,floor=1e-12):
    sz,dr=SV[(centred,allhours)]; al=1/(1+(cut/np.maximum(sz,1e-30))**sharp)
    return dr.T@np.diag(al)@dr+floor*np.diag((~SILENT).astype(float))
def preq(Sig,k0=8):
    tot=0; zs=[]
    for k in range(k0,NM+1):
        Dk,CSk=D[:,:k-1],CS[:k-1]; B=orth_basis(Dk); kp=known_part(Dk,CSk)
        d=D[:,k-1]; o=d-B@(B.T@d); ax=unit(o); amt=(CS[k-1]-d@kp)/np.linalg.norm(o)
        fit,out,room,scale=posterior(Sig,B,kp)
        v=scale*ax@room@ax
        if not (scale>0 and v>0): return -np.inf,[]
        fc=fit@ax; sd=np.sqrt(v); z=(amt-fc)/sd; zs.append(z); tot+=-0.5*z*z-np.log(sd)-0.5*np.log(2*np.pi)
    return tot,zs
B=orth_basis(D); kp=known_part(D,CS); miss=1-kp@kp
def nxt(Sig):
    fit,out,room,scale=posterior(Sig,B,kp); M=scale*room+np.outer(out,out); ev,U=eig_desc(M)
    AX=unit(U[:,0]-B@(B.T@U[:,0])); return AX,ev[0]/miss,M
res=[]
for cen in (True,False):
  for allh in (False,True):
    for cut in [1e-4,2e-4,5e-4,0.001,0.002,0.003,0.005,0.008,0.012,0.02,0.05]:
      for sh in [1,2,4,8]:
        for fl in (1e-12,):
            Sg=make(cut,sh,cen,allh,fl); ll,zs=preq(Sg)
            if np.isfinite(ll): res.append((ll,cen,allh,cut,sh,np.sqrt(np.mean(np.square(zs)))))
res.sort(reverse=True); 
axS,shS,_=nxt(make(0.005,4))
print("log-score(10 probes) centred allhours cutoff sharp rms-z | next-axis cos with Sam-rule axis | top share")
for r in res[:16]:
    AX,sh,_=nxt(make(r[3],r[4],r[1],r[2])); print("  %7.2f %-5s %-5s %.4f %d  %.2f | %.3f | %.2f"%(*r,abs(AX@axS),sh))
sam=[r for r in res if r[1] and not r[2] and r[3]==0.005 and r[4]==4][0]; print("Sam's setting: rank %d of %d (%.2f)"%(res.index(sam)+1,len(res),sam[0]))
w=np.array([r[0] for r in res]); w=np.exp(w-w.max()); w/=w.sum(); print("effective number of priors in the mixture: %.1f"%(1/np.sum(w**2)))
M=np.zeros((56,56))
for wi,r in zip(w,res):
    if wi>1e-5: M+=wi*nxt(make(r[3],r[4],r[1],r[2]))[2]
ev,U=eig_desc(M); print("mixture: expected missing sq-length shares by direction:",np.round(ev[:8]/miss,3))
sz,V=SV[(True,False)]
for j in range(4):
    a=unit(U[:,j]-B@(B.T@U[:,j])); axc=V@a
    print(f"  direction {j+1}: cos with Sam-rule axis {abs(a@axS):.3f}; PCs:",[(int(i),round(float(axc[i]),2)) for i in np.argsort(-np.abs(axc))[:7]])
np.save("M17.npy",M); np.save("ax28_sam.npy",axS)
