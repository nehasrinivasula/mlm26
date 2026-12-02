import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
D=np.load("D16.npy"); CS=np.load("CS16.npy"); kp16=np.load("known_part_16.npy")
names=["s3","s4","C1","P1","s9","s10","s14","s15","s17","s18","s19","hid1","hid2","hid3","p25","p26"]
Araw=A5[:TRAIN_HOURS].astype(np.float64); Aall=A5.astype(np.float64)
def make(cut,sharp,centred=True,allhours=False,floor=1e-12):
    A=Aall if allhours else Araw
    if centred: A=A-A.mean(0)
    _,sz,dr=np.linalg.svd(A,full_matrices=False); al=1/(1+(cut/np.maximum(sz,1e-30))**sharp)
    return dr.T@np.diag(al)@dr+floor*np.diag((~SILENT).astype(float))
def preq(Sig,k0=8):
    tot=0; zs=[]
    for k in range(k0,17):
        Dk,CSk=D[:,:k-1],CS[:k-1]; B=orth_basis(Dk); kp=known_part(Dk,CSk)
        d=D[:,k-1]; o=d-B@(B.T@d); ax=unit(o); amt=(CS[k-1]-d@kp)/np.linalg.norm(o)
        fit,out,room,scale=posterior(Sig,B,kp); 
        if scale<=0: return -np.inf,[]
        fc=fit@ax; sd=np.sqrt(max(scale*ax@room@ax,1e-30)); z=(amt-fc)/sd; zs.append(z)
        tot+=-0.5*z*z-np.log(sd)-0.5*np.log(2*np.pi)
    return tot,zs
def nextaxis(Sig):
    B=orth_basis(D); kp=known_part(D,CS); fit,out,room,scale=posterior(Sig,B,kp)
    ev,U=eig_desc(scale*room+np.outer(out,out)); AX=unit(U[:,0]-B@(B.T@U[:,0])); AX*=np.sign(out@AX) if out@AX!=0 else 1
    return AX,ev[0]/(1-kp@kp),fit@AX,np.sqrt(scale*AX@room@AX),fit
ax_sam=np.load("axis27.npy")
res=[]
for cen in (True,False):
  for allh in (False,True):
    for cut in [0.0005,0.001,0.002,0.003,0.005,0.008,0.012,0.02,0.05]:
      for sh in [1,2,4,8]:
        Sg=make(cut,sh,cen,allh); ll,zs=preq(Sg)
        if not np.isfinite(ll): continue
        AX,share,fc,sd,fit=nextaxis(Sg); res.append((ll,cen,allh,cut,sh,abs(AX@ax_sam),share,fc*np.sign(AX@ax_sam),sd,np.sqrt(np.mean(np.square(zs)))))
res.sort(reverse=True)
print("log-score(9 probes) | centred | all hours | cutoff | sharp | |cos(next axis, Sam's)| | top share | forecast(along Sam sign) ± sd | rms z")
for r in res[:22]: print("  %8.2f   %-5s %-5s  %.4f  %d    %.3f    %.2f   %+.5f ± %.5f   %.2f"%r)
sam=[r for r in res if r[1] and not r[2] and r[3]==0.005 and r[4]==4][0]; print("Sam's setting: rank %d of %d, log-score %.2f"%(res.index(sam)+1,len(res),sam[0]))
# isotropic prior on live units for reference
iso=np.diag((~SILENT).astype(float)); ll,zs=preq(iso); print("isotropic prior log-score %.2f rms z %.2f"%(ll,np.sqrt(np.mean(np.square(zs)))))
# posterior-weighted mixture axis: average expected outside second moment across priors, weights exp(ll)
w=np.array([r[0] for r in res]); w=np.exp(w-w.max()); w/=w.sum()
M=np.zeros((56,56)); B=orth_basis(D); kp=known_part(D,CS)
for wi,r in zip(w,res):
    if wi<1e-4: continue
    Sg=make(r[3],r[4],r[1],r[2]); fit,out,room,scale=posterior(Sg,B,kp); M+=wi*(scale*room+np.outer(out,out))
ev,U=eig_desc(M); AXm=unit(U[:,0]-B@(B.T@U[:,0])); AXm*=np.sign(AXm@ax_sam)
print("mixture over priors: top axis cos with Sam's next axis %.4f; shares %s"%(AXm@ax_sam,np.round(ev[:5]/(1-kp@kp),3)))

