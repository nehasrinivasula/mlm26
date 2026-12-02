import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
D=np.load("D17.npy"); CS=np.load("CS17.npy"); M=np.load("M17.npy"); axS=np.load("ax28_sam.npy")
B=orth_basis(D); kp=known_part(D,CS); miss=1-kp@kp; pc=np.linalg.norm(kp)
A=A5[:TRAIN_HOURS].astype(np.float64); A=A-A.mean(0); _,sizes,V=np.linalg.svd(A,full_matrices=False)
R=[4,20,30,32,35,41,43,48,50]; Aw=W6_BUG[R]@V.T; blk=[9,10,11]; cb=V[blk]@kp; uj=Aw[:,blk]@cb/(cb@cb)
vh=(uj@Aw)/(uj@uj); res=Aw-np.outer(uj,vh); se=np.sqrt((res**2).sum(0)/8/(uj@uj))
clean=[j for j in range(56) if np.linalg.norm(W6_BUG[j])>1e-6 and j not in R]; clrms=np.sqrt(((W6_BUG[clean]@V.T)**2).mean(0))
print("weights evidence in the barely-seen activity directions (PC: weights estimate - known, row-scatter se, clean-row rms, mixture prior sd):")
idx=[17,18,20,21,22]
for i in range(16,26): print(f"  {i}: {vh[i]-V[i]@kp:+.5f} ± {se[i]:.5f}   clean {clrms[i]:.4f}   prior sd {np.sqrt(V[i]@M@V[i]):.5f}   measured frac {np.sum((B.T@V[i])**2):.2f}")
def top(Mx,mean=None):
    MM=Mx+(np.outer(mean,mean) if mean is not None else 0); ev,U=eig_desc(MM); a=unit(U[:,0]-B@(B.T@U[:,0])); return a,ev
a0,ev0=top(M); print("\nmixture alone: top-axis share %.2f, next %.2f %.2f; cos with Sam-rule axis %.3f"%(ev0[0]/miss,ev0[1]/miss,ev0[2]/miss,abs(a0@axS)))
for bias in (0.002,0.004):
    H=V[idx]; y=np.array([vh[i]-V[i]@kp for i in idx]); Rn=np.diag([se[i]**2+bias**2 for i in idx])
    K=M@H.T@np.linalg.inv(H@M@H.T+Rn); mean=K@y; M2=M-K@H@M
    mean=mean-B@(B.T@mean)
    a1,ev1=top(M2,mean); s=np.sign(mean@a1) or 1; a1=a1*s
    print(f"with weights as soft evidence (bias allowance {bias}): expected missing sq-length {np.trace(M2)+mean@mean:.2e} (was {miss:.2e}); top-axis share {ev1[0]/(np.trace(M2)+mean@mean):.2f}; cos with mixture axis {abs(a1@a0):.3f}, with Sam-rule axis {abs(a1@axS):.3f}; forecast along it {mean@a1:+.5f} ± {np.sqrt(a1@M2@a1):.5f}; |mean| {np.linalg.norm(mean):.5f}")
    if bias==0.002: np.save("ax28.npy",a1); np.save("mean28.npy",mean); np.save("M28.npy",M2)
a1=np.load("ax28.npy"); axc=V@a1; print("chosen axis PCs:",[(int(i),round(float(axc[i]),2)) for i in np.argsort(-np.abs(axc))[:8]])
print("  units:",[(int(i),round(float(a1[i]),2)) for i in np.argsort(-np.abs(a1))[:8]])
