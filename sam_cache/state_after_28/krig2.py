import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
D=np.load("D18.npy"); CS=np.load("CS18.npy"); NM=D.shape[1]; L=~SILENT; nL=L.sum(); IL=np.diag(L.astype(float))
R=[4,20,30,32,35,41,43,48,50]; WR=W6_BUG[R]*L
_,ACT=S.forward(weights,X,return_hidden=True); a6=ACT["fc6"]; act6=(a6>0).mean(0)
nz=[j for j in range(56) if np.linalg.norm(W6_BUG[j])>1e-6 and j not in R]
print("nonzero non-poisoned rows:",len(nz)," ever-active:",[j for j in nz if act6[j]>0].__len__()," out.weight nonzero:",sum(abs(weights['out.weight'].ravel()[j])>1e-6 for j in nz))
dead=[j for j in nz if act6[j]==0]; print("never-active rows:",dead,"norms",np.round([np.linalg.norm(W6_BUG[j]) for j in dead],4), "out.w",np.round(weights['out.weight'].ravel()[dead],4))
def sigc(rows,eps): C=W6_BUG[rows]*L; return C.T@C/len(rows)+eps**2*IL
def model(k,Sc,prior="flat",use_w=True):
    """predict amount along k-th measurement's new axis from the first k-1 measurements"""
    Dk,CSk=D[:,:k-1],CS[:k-1]; B=orth_basis(Dk); kp=known_part(Dk,CSk); miss=1-kp@kp
    d=D[:,k-1]; o=d-B@(B.T@d); ax=unit(o); amt=(CS[k-1]-d@kp)/np.linalg.norm(o)
    # basis of the unmeasured live subspace
    Pm=IL-B@B.T; ev,U=np.linalg.eigh(Pm@IL@Pm); Q=U[:,ev>0.5]
    if prior=="flat": Pi=np.eye(Q.shape[1])*miss/Q.shape[1]; mu0=np.zeros(Q.shape[1])
    else:
        fit,out,room,scale=posterior(SIG,B,kp); Pi=Q.T@(scale*room)@Q+1e-12*np.eye(Q.shape[1]); mu0=Q.T@out
    if not use_w: mean,cov=mu0,Pi
    else:
        vB=B.T@kp; SBB=B.T@Sc@B; SQB=Q.T@Sc@B; SQQ=Q.T@Sc@Q; iS=np.linalg.inv(SBB)
        ut=(WR@B)@iS@vB/(vB@iS@vB)                       # GLS loading per poisoned row, measured subspace only
        vh=WR.T@ut/(ut@ut)
        muw=Q.T@vh-SQB@iS@(B.T@vh-vB); Nw=(SQQ-SQB@iS@SQB.T)/(ut@ut); Nw=(Nw+Nw.T)/2+1e-14*np.eye(len(muw))
        cov=np.linalg.inv(np.linalg.inv(Pi)+np.linalg.inv(Nw)); mean=cov@(np.linalg.solve(Nw,muw)+np.linalg.solve(Pi,mu0))
    a=Q.T@ax; fc=a@mean; sd=np.sqrt(a@cov@a)
    return amt,fc,sd,np.sqrt(miss)
def run(name,k0=9,**kw):
    tot=0; rows=[]
    for k in range(k0,NM+1):
        amt,fc,sd,ms=model(k,**kw); z=(amt-fc)/sd; tot+=-0.5*z*z-np.log(sd)-0.5*np.log(2*np.pi); rows.append((amt,fc,sd))
    return tot,rows
clean29=[j for j in nz if act6[j]>0]
cfg=[("Sam prior only",dict(Sc=None,prior="sam",use_w=False)),("flat prior only",dict(Sc=None,prior="flat",use_w=False))]
for rows,rn in ((clean29,"29"),(nz,"34")):
    for eps in (1e-4,3e-4,1e-3,3e-3):
        for pr in ("flat","sam"): cfg.append((f"weights kriging rows{rn} eps{eps:g} + {pr}",dict(Sc=sigc(rows,eps),prior=pr)))
res=[]
for n,kw in cfg:
    t,r=run(n,**kw); res.append((t,n,r))
res.sort(key=lambda x:-x[0])
for t,n,r in res: print("%8.2f  %s"%(t,n))
for t,n,r in res[:3]+[x for x in res if "only" in x[1]]:
    print("\n",n); 
    for k,(amt,fc,sd) in zip(range(9,NM+1),r): print("   meas %2d: found %+.5f   forecast %+.5f ± %.5f   z %+.2f"%(k,amt,fc,sd,(amt-fc)/sd))
