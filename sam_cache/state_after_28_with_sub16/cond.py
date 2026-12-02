import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=220,suppress=True)
F=np.load("F18.npy"); c=np.load("c18.npy"); D=np.load("D18.npy"); CS=np.load("CS18.npy"); kp=known_part(D,CS); B=orth_basis(D)
names=["s3","s4","C1","P1","s9","s10","s14","s15","s17","s18","s19","s22","s23","s24","s25","s26","hB","hD"]
print("singular values of the 18 file directions:",np.array2string(np.linalg.svd(F,compute_uv=False),precision=6))
print("innovation (part of each file outside the span of the earlier files):")
for k in range(18):
    if k==0: print("  ",names[k],"1.0"); continue
    Bk=orth_basis(F[:,:k]); o=F[:,k]-Bk@(Bk.T@F[:,k]); print("  ",names[k],"%.6f"%np.linalg.norm(o),"  -> coordinate precision ±%.5f"%(0.5e-6/np.linalg.norm(o)))
# uncertainty of the known part from rounding: covariance in span
G=np.linalg.pinv(F.T@B); Cov=(1e-6**2/12)*G@G.T; ev,U=np.linalg.eigh(Cov); o=np.argsort(ev)[::-1]
print("known-part uncertainty (sd) along its principal in-span directions:",np.array2string(np.sqrt(ev[o][:8]),precision=6))
w=B@U[:,o[0]]; print("weakest in-span direction w: kp.w = %+.5f ; cos(w, each file):"%(kp@w),np.round(F.T@w,5))
A=A5[:TRAIN_HOURS].astype(np.float64); Ac=A-A.mean(0); _,sz,V=np.linalg.svd(Ac,full_matrices=False); pc=V@w
print("  w in centred PCs:",[(int(i),round(float(pc[i]),3)) for i in np.argsort(-np.abs(pc))[:8]])
print("sd of |kp| from rounding: %.2e ; sd of predicted score of the bank file: %.5f points"%(np.sqrt(kp@B@Cov@B.T@kp)/np.linalg.norm(kp),100*np.sqrt(kp@B@Cov@B.T@kp)/np.linalg.norm(kp)))
t0=np.load("t_k18.npy"); d=B.T@(t0)-B.T@kp; print("K=18 solution minus known part, in-span: norm %.5f ; along w: %+.5f ; in sd units along principal dirs:"%(np.linalg.norm(d),d@U[:,o[0]]),np.round((U[:,o].T@d)[:6]/np.sqrt(ev[o][:6]),2))
