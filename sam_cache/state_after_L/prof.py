import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=250,suppress=True,precision=5)
kp=np.load("kp28.npy"); B=np.load("B24.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); Ps=B@B.T
print("activity direction | relative size | pinned amount | share of the direction inside the span | amount along the reached part (unit)")
for i in range(43):
    v=V[i]; ins=v@Ps@v; vin=Ps@v; print("  %2d  %.2e  %+.6f  %.3f  %+.6f"%(i+1,sz[i]/sz[0],kp@v,ins,kp@vin/np.linalg.norm(vin) if ins>1e-6 else 0))
# structural check: are the in-step units' incoming weights proportional?
W5=weights["fc5.weight"].astype(np.float64); b5=weights["fc5.bias"].astype(np.float64); A=A5[:TRAIN_HOURS].astype(np.float64); A4=ACTS["fc4"][:TRAIN_HOURS].astype(np.float64)
on=[3,6,9,15,16,17,21,22,25,31,37,39,40,44,49,54]; R=np.column_stack([W5[on],b5[on]]); s=np.linalg.svd(R,compute_uv=False); print("\n16 in-step units: singular values of their incoming weights [W5 | b5]:",np.round(s/s[0],6))
live4=np.sqrt((A4**2).mean(0))>1e-9; print("fc4 units that ever fire on training hours: %d of 56"%live4.sum())
R4=np.column_stack([W5[on][:,live4],b5[on]]); s4=np.linalg.svd(R4,compute_uv=False); print("   same, keeping only fc4 units that fire:",np.round(s4/s4[0],6))
Ah=A[:,on]; sA=np.linalg.svd(Ah,compute_uv=False); print("   singular values of their activations on training hours:",np.round(sA/sA[0],8))
Aall=A5.astype(np.float64); print("all usable hours:",Aall.shape[0]); sB=np.linalg.svd(Aall[TRAIN_HOURS:][:,on],compute_uv=False); print("   singular values of their activations on the later hours (after training period):",np.round(sB/sB[0],8))
# zero-activity directions from training hours: activity on the later hours
Z=V[30:43]; later=Aall[TRAIN_HOURS:]; print("activity of the 13 zero-activity directions: rms on training hours",np.round(np.sqrt(((A@Z.T)**2).mean(0)),9)); print("   rms on later hours",np.round(np.sqrt(((later@Z.T)**2).mean(0)),9)); print("   for scale: rms activity of direction 1 %.3f, direction 19 %.2e, direction 30 %.2e"%(np.sqrt(((A@V[0])**2).mean()),np.sqrt(((A@V[18])**2).mean()),np.sqrt(((A@V[29])**2).mean())))
