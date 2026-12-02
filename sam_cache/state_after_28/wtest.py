import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
D=np.load("D18.npy"); CS=np.load("CS18.npy"); NM=D.shape[1]; L=~SILENT
A=A5[:TRAIN_HOURS].astype(np.float64); A=A-A.mean(0); _,sizes,V=np.linalg.svd(A,full_matrices=False)
R=[4,20,30,32,35,41,43,48,50]; WR=W6_BUG[R]
kpF=known_part(D,CS)
def west(ax,kp,blk=(9,10,11)):
    Vb=V[list(blk)]; cb=Vb@kp; uj=(WR@Vb.T)@cb/(cb@cb); y=WR@ax; est=uj@y/(uj@uj); res=y-uj*est; return est,np.sqrt(res@res/8/(uj@uj)),uj
print("back-test of the plain weights estimator along each past probe axis (uses only what was known before that probe):")
for k in range(9,NM+1):
    Dk,CSk=D[:,:k-1],CS[:k-1]; B=orth_basis(Dk); kp=known_part(Dk,CSk); d=D[:,k-1]; o=d-B@(B.T@d); ax=unit(o); amt=(CS[k-1]-d@kp)/np.linalg.norm(o)
    est,se,_=west(ax,kp); print("  meas %2d: found %+.5f   weights say %+.5f ± %.5f   z %+.2f"%(k,amt,est,se,(amt-est)/se))
print("\nper centred PC, using the final known part (well-measured PCs test the estimator; unmeasured ones are forecasts):")
B=orth_basis(D)
for i in range(0,27):
    est,se,uj=west(V[i],kpF); mf=np.sum((B.T@V[i])**2)
    print("  PC %2d size %.4f measured %.2f: known %+.5f   weights %+.5f ± %.5f   diff/se %+.2f"%(i,sizes[i],mf,V[i]@kpF,est,se,(est-V[i]@kpF)/se))
print("uj",np.round(uj,4))
