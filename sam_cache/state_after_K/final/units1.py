import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=250,suppress=True,precision=5)
kp=np.load("kp27.npy"); B=np.load("B23.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); L=~SILENT; IL=np.diag(L.astype(float)); u=np.load("u_rows.npy")
ROWS=[4,20,30,32,35,41,43,48,50]; CLEAN=[r for r in range(56) if r not in ROWS]; wout=weights["out.weight"].astype(np.float64).ravel()
Pout=IL-B@B.T; A=A5[:TRAIN_HOURS].astype(np.float64); Y=W6_BUG[ROWS]; Wc=W6_BUG[CLEAN]
Uy,sy,Vy=np.linalg.svd(Y,full_matrices=False); n=Uy[:,0]*np.sign(Uy[:,0]@u); mt=Y.T@n/(u@n)
W5=weights["fc5.weight"].astype(np.float64); b5=weights["fc5.bias"].astype(np.float64)
print("unit | silent | share active | rms activation | max activation | bias5 | W5 row norm | clean col rms | poisoned col rms | pinned entry | rows-direction entry (t + c~) | share of the unit axis outside the span | dead-direction share (31-43)")
Pd=V[30:43].T@V[30:43]
for j in range(56):
    a=A[:,j]; print("  %2d %s  %.3f  %.2e  %.2e  %+.4f  %.3f  %.5f  %.5f  %+.5f  %+.5f  %.2f  %.2f"%(j,"S" if SILENT[j] else " ",(a>0).mean(),np.sqrt((a**2).mean()),a.max(),b5[j],np.linalg.norm(W5[j]),np.sqrt((Wc[:,j]**2).mean()),np.sqrt((Y[:,j]**2).mean()),kp[j],mt[j],Pout[j,j],Pd[j,j]))
