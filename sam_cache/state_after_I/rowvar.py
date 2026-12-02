import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=220,suppress=True,precision=5)
FA=np.load("FA25.npy"); cA=np.load("cA25.npy"); kp=np.load("kp25.npy"); B=np.load("B21.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); L=~SILENT; IL=np.diag(L.astype(float))
ROWS=[4,20,30,32,35,41,43,48,50]; CLEAN=[r for r in range(56) if r not in ROWS]; wout=weights["out.weight"].astype(np.float64).ravel(); w=wout[ROWS]
Pout=IL-B@B.T; ev,Q=np.linalg.eigh(Pout); Q=Q[:,ev>0.5]; print("unreached directions:",Q.shape[1])
Y=W6_BUG[ROWS]@Q; C=W6_BUG[CLEAN]@Q
print("poisoned rows in the unreached subspace: rms per entry %.5f ; out.weight-weighted sum of them: length %.2e (vs %.5f for a typical single row)"%(np.sqrt((Y**2).mean()),np.linalg.norm(w@Y),np.sqrt((Y**2).sum(1).mean())))
print("singular values of the 9 poisoned rows there:",np.round(np.linalg.svd(Y,compute_uv=False),5))
print("clean rows in the unreached subspace: rms per entry %.5f ; row lengths (min/median/max) %.5f %.5f %.5f"%(np.sqrt((C**2).mean()),*np.percentile(np.sqrt((C**2).sum(1)),[0,50,100])))
print("for scale: rms per entry of all rows in the reached subspace %.5f"%np.sqrt(((W6_BUG@B)**2).mean()))
# activity-direction view: rms of clean rows along each activity direction
print("\n dir  rel.size(1e-4)   rms of clean rows   rms of poisoned rows   truth amount (pinned)   out.weight-weighted poisoned sum")
for i in range(43):
    print(" %2d   %9.4f   %.5f   %.5f   %+.5f   %+.5f"%(i+1,sz[i]/sz[0]*1e4,np.sqrt(((W6_BUG[CLEAN]@V[i])**2).mean()),np.sqrt(((W6_BUG[ROWS]@V[i])**2).mean()),kp@V[i],(w@(W6_BUG[ROWS]@V[i]))/(w@w)))
