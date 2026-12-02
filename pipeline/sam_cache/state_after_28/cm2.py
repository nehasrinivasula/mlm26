import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
D=np.load("D18.npy"); CS=np.load("CS18.npy"); NM=D.shape[1]; L=~SILENT
A=A5[:TRAIN_HOURS].astype(np.float64); Ac=A-A.mean(0); _,sizes,V=np.linalg.svd(Ac,full_matrices=False)
R=[4,20,30,32,35,41,43,48,50]; WR=W6_BUG[R]*L; ow=weights["out.weight"].astype(float).ravel()
_,ACT=S.forward(weights,X,return_hidden=True); a6=ACT["fc6"][:TRAIN_HOURS]; act6=(a6>0).mean(0)
clean=[j for j in range(56) if np.linalg.norm(W6_BUG[j])>1e-6 and j not in R and act6[j]>0]; C=W6_BUG[clean]*L; owc=ow[clean]
always=act6[clean]>0.99; print("clean rows always-active:",always.sum(),"; with ow>0:",(always&(owc>0)).sum(), "| poisoned rows are mostly always-active with ow>0")
kpF=known_part(D,CS); BF=orth_basis(D)
def est(ax,kp,mode):
    Vb=V[[9,10,11]]; cb=Vb@kp; uj=(WR@Vb.T)@cb/(cb@cb); y=WR@ax; raw=uj@y/(uj@uj)
    if mode=="raw": return raw,0
    sel={"all":np.ones(len(clean),bool),"always":always,"gated":~always}[mode]
    c=C[sel]@ax; w=owc[sel]; g=w@c/(w@w); r=c-w*g; seg=np.sqrt(r@r/(len(w)-1)/(w@w)); kap=uj@ow[R]/(uj@uj)
    # scatter of the 9 rows about uj*est after removing common mode
    return raw-kap*g, kap*seg
print("\nback-test along past probe axes (only what was known before each probe):")
for k in range(9,NM+1):
    Dk,CSk=D[:,:k-1],CS[:k-1]; B=orth_basis(Dk); kp=known_part(Dk,CSk); d=D[:,k-1]; o=d-B@(B.T@d); ax=unit(o); amt=(CS[k-1]-d@kp)/np.linalg.norm(o)
    s="  meas %2d: found %+.5f |"%(k,amt)
    for m in ("raw","all","always"):
        e,se=est(ax,kp,m); s+="  %s %+.5f ± %.5f"%(m,e,se)
    print(s)
print("\nper centred PC with the final known part:")
for i in range(0,27):
    mf=np.sum((BF.T@V[i])**2); s="  PC %2d size %.4f measured %.2f: known %+.5f |"%(i,sizes[i],mf,V[i]@kpF)
    for m in ("raw","all","always"):
        e,se=est(V[i],kpF,m); s+="  %s %+.5f ± %.5f"%(m,e,se)
    print(s)
