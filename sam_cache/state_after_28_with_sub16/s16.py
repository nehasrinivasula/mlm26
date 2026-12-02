import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
D=np.load("D18.npy"); CS=np.load("CS18.npy"); B=orth_basis(D); kp=known_part(D,CS); miss=1-kp@kp
F=np.load("F18.npy"); c=np.load("c18.npy"); E=np.load("E4.npy"); ce=np.load("ce4.npy"); M=np.load("M18.npy"); axE=np.load("axisE.npy"); axS=np.load("ax29_sam.npy")
e16=E[:,1]; r=e16-B@(B.T@e16); rn=np.linalg.norm(r); rh=r/rn
print("r16 unit direction: cos with file E's axis %+.4f ; with Sam-rule axis %+.4f"%(rh@axE,rh@axS))
fit,out,room,scale=posterior(SIG,B,kp); print("  cos with the current prior-mean direction ('out', Sam prior) %+.4f ; |out| %.5f"%(rh@unit(out),np.linalg.norm(out)))
print("  mixture prior: sd along r16 %.5f (share %.3f of missing); Sam prior sd %.5f"%(np.sqrt(rh@M@rh),rh@M@rh/miss,np.sqrt(scale*rh@room@rh+(out@rh)**2)))
A=A5[:TRAIN_HOURS].astype(np.float64); A=A-A.mean(0); _,sz,V=np.linalg.svd(A,full_matrices=False); pcs=V@rh
print("  r16 in centred PCs:",[(int(i),round(float(pcs[i]),2)) for i in np.argsort(-np.abs(pcs))[:8]])
ev,U=eig_desc(M); print("  r16 on the mixture's top 5 directions:",np.round([rh@unit(U[:,j]-B@(B.T@U[:,j])) for j in range(5)],3))
# Monte Carlo over rounding errors
rng=np.random.default_rng(0); N=4_000_000; G=np.linalg.pinv(F.T@B)
s12=(E[:,0]@B)@G; s16=(E[:,1]@B)@G; s20=(E[:,2]@B)@G
gap=lambda e,cc: cc-e@kp
g12,g16,g20=gap(E[:,0],ce[0]),gap(E[:,1],ce[1]),gap(E[:,2],ce[2])
dl=rng.uniform(-0.5e-6,0.5e-6,(N,18))     # true cos - rounded cos, for the 18 raw scores
ok=(np.abs(dl@s12-g12)<=0.5e-6)&(np.abs(dl@s20-g20)<=0.5e-6); print("\nfraction of rounding patterns consistent with s12 and s20/21: %.3f"%ok.mean())
y=dl[ok]@s16; y0=dl@s16
print("in-span shift of the s16 prediction: unconditional sd %.2fe-6 ; given s12,s20: mean %+.2fe-6 sd %.2fe-6 ; observed gap %+.2fe-6"%(y0.std()*1e6,y.mean()*1e6,y.std()*1e6,g16*1e6))
aa=np.linspace(-0.014,0.014,57); lik=np.array([np.mean(np.abs(y+rn*a-g16)<=0.5e-6) for a in aa]); lik0=np.array([np.mean(np.abs(y0+rn*a-g16)<=0.5e-6) for a in aa])
for a,l,l0 in zip(aa[::4],lik[::4],lik0[::4]): print("  amount along r16 %+.4f: relative likelihood %.3f  (without s12/s20: %.3f)"%(a,l/lik.max(),l0/lik0.max()))
for sd in (np.sqrt(rh@M@rh),0.004,0.008):
    w=lik*np.exp(-0.5*(aa/sd)**2); w/=w.sum(); print("prior sd %.4f -> posterior mean %+.5f sd %.5f, P(amount>0) %.2f"%(sd,w@aa,np.sqrt(w@aa**2-(w@aa)**2),w[aa>0].sum()+0.5*w[aa==0].sum()))
np.save("rh16.npy",rh)
