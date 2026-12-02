import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
D=np.load("D18.npy"); CS=np.load("CS18.npy"); NM=D.shape[1]; L=~SILENT; IL=np.diag(L.astype(float))
Araw=A5[:TRAIN_HOURS].astype(np.float64); Aall=A5.astype(np.float64)
def svd_of(centred,allhours):
    A=Aall if allhours else Araw
    if centred: A=A-A.mean(0)
    _,sz,dr=np.linalg.svd(A,full_matrices=False); return sz,dr
SV={(c,a):svd_of(c,a) for c in (True,False) for a in (False,True)}
def make(cut,sharp,centred=True,allhours=False,flat=0.0):
    sz,dr=SV[(centred,allhours)]; al=1/(1+(cut/np.maximum(sz,1e-30))**sharp)
    return dr.T@np.diag(al)@dr+(1e-12+flat)*IL
def preq(Sig,k0=8):
    tot=0; zs=[]
    for k in range(k0,NM+1):
        Dk,CSk=D[:,:k-1],CS[:k-1]; B=orth_basis(Dk); kp=known_part(Dk,CSk)
        d=D[:,k-1]; o=d-B@(B.T@d); ax=unit(o); amt=(CS[k-1]-d@kp)/np.linalg.norm(o)
        fit,out,room,scale=posterior(Sig,B,kp); v=scale*ax@room@ax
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
        for fl in (0.0,0.01,0.1):
            Sg=make(cut,sh,cen,allh,fl); ll,zs=preq(Sg)
            if np.isfinite(ll): res.append((ll,cen,allh,cut,sh,fl,np.sqrt(np.mean(np.square(zs))),np.sqrt(np.mean(np.square(zs[-3:])))))
res.sort(reverse=True)
axS,shS,_=nxt(make(0.005,4))
print("log-score(11 probes) centred allhours cutoff sharp flat rms-z rms-z(last3) | cos(next axis, Sam-rule axis) | top share")
for r in res[:18]:
    AX,sh,_=nxt(make(*[r[3],r[4],r[1],r[2],r[5]])); print("  %7.2f %-5s %-5s %.4f %d %.2f  %.2f %.2f | %.3f | %.2f"%(*r,abs(AX@axS),sh))
sam=[r for r in res if r[1] and not r[2] and r[3]==0.005 and r[4]==4 and r[5]==0][0]; print("Sam's setting: rank %d of %d (%.2f); its top share %.2f"%(res.index(sam)+1,len(res),sam[0],shS))
w=np.array([r[0] for r in res]); w=np.exp(w-w.max()); w/=w.sum(); print("effective number of priors: %.1f"%(1/np.sum(w**2)))
M=np.zeros((56,56))
for wi,r in zip(w,res):
    if wi>1e-5: M+=wi*nxt(make(r[3],r[4],r[1],r[2],r[5]))[2]
ev,U=eig_desc(M); print("mixture shares by direction:",np.round(ev[:10]/miss,3))
sz,V=SV[(True,False)]
for j in range(4):
    a=unit(U[:,j]-B@(B.T@U[:,j])); axc=V@a
    print(f"  direction {j+1}: cos with Sam-rule axis {abs(a@axS):.3f}; PCs:",[(int(i),round(float(axc[i]),2)) for i in np.argsort(-np.abs(axc))[:7]])
a=unit(U[:,0]-B@(B.T@U[:,0])); 
# sign: mixture mean
mean=np.zeros(56)
for wi,r in zip(w,res):
    if wi>1e-5:
        fit,out,room,scale=posterior(make(r[3],r[4],r[1],r[2],r[5]),B,kp); mean+=wi*out
print("mixture mean along top axis: %+.5f ; sd %.5f"%(mean@a,np.sqrt(a@M@a-(mean@a)**2)))
if mean@a<0: a=-a
print("measured fraction of each centred PC (0..30):",np.round([np.sum((B.T@V[i])**2) for i in range(31)],2))
print("sizes of centred PCs 0..30:",np.round(sz[:31],4))
np.save("M18.npy",M); np.save("ax29.npy",a); np.save("ax29_sam.npy",axS); np.save("kp18.npy",kp)
