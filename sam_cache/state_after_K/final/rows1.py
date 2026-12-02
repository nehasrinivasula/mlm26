import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=250,suppress=True,precision=5)
kp=np.load("kp27.npy"); B=np.load("B23.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); L=~SILENT; IL=np.diag(L.astype(float))
print("V shape",V.shape,"sz shape",sz.shape,"; weights keys:",list(weights.keys()))
ROWS=[4,20,30,32,35,41,43,48,50]; CLEAN=[r for r in range(56) if r not in ROWS]
wout=weights["out.weight"].astype(np.float64).ravel(); b6=weights["fc6.bias"].astype(np.float64)
print("out.weight on poisoned rows:",wout[ROWS]); print("out.weight overall rms %.4f ; |out.weight[rows]| = %.4f"%(np.sqrt((wout**2).mean()),np.linalg.norm(wout[ROWS])))
ph=unit(kp)
proj=W6_BUG@ph
print("\nrow . pinned direction: poisoned rows:",proj[ROWS]); print("   clean rows: rms %.4f max|.| %.4f"%(np.sqrt((proj[CLEAN]**2).mean()),np.abs(proj[CLEAN]).max()))
print("   ratio (row.p)/out.weight on poisoned rows:",proj[ROWS]/wout[ROWS])
# per activity direction: clean-row rms vs poisoned-row rms
Wc=W6_BUG[CLEAN]; Wp=W6_BUG[ROWS]
print("\nactivity direction | rel size | clean rows rms | poisoned rows rms | pinned amount | outside-span share")
Pout=IL-B@B.T
for i in range(V.shape[0]):
    v=V[i]; print("  %2d  %.2e  %.5f  %.5f  %+.5f  %.2f"%(i+1,sz[i]/sz[0],np.sqrt(((Wc@v)**2).mean()),np.sqrt(((Wp@v)**2).mean()),kp@v,v@Pout@v))
# unreached subspace
ev,U=np.linalg.eigh(Pout); Q=U[:,ev>0.5]; print("\nunreached subspace dimension:",Q.shape[1])
Cq=Q.T@Wc.T@Wc@Q/len(CLEAN); evc,Uc=np.linalg.eigh(Cq); print("clean rows in the unreached subspace: rms per coordinate %.5f ; eigen rms (sorted):"%np.sqrt(np.trace(Cq)/Q.shape[1]),np.sqrt(np.maximum(evc,0)))
Yq=Wp@Q; print("poisoned rows in the unreached subspace: rms per coordinate %.5f ; along the clean eigen-directions:"%np.sqrt((Yq**2).mean()),np.sqrt(((Yq@Uc)**2).mean(0)))
