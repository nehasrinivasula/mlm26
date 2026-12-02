import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
import json
np.set_printoptions(linewidth=220,suppress=True)
R4=P/"submissions/round4"; ST=P/"sam_cache/state_after_H"; st=json.load(open(ST/"state.json"))
FA24=np.load("FA24.npy"); cA24=np.load("cA24.npy"); kp=np.load("kp24.npy"); B20=np.load("B20.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); L=~SILENT; IL=np.diag(L.astype(float))
ax=np.load(ST/"axis.npy"); step=st["step"]; N2=kp@kp; assert abs(N2-st["pinned_norm2"])<1e-12
dI=unit(read_dir(R4/"hemal_I_probe_direction19.csv")); print("file I vs unit(pinned + 0.002*axis): cos-1 = %.1e"%(dI@unit(kp+step*ax)-1)); cI=0.999991
x=(cI*np.sqrt(N2+step**2)-N2)/step; lo,hi=[((cI+d)*np.sqrt(N2+step**2)-N2)/step for d in (-0.5e-6,0.5e-6)]
print("I scored 99.9991 -> amount along the axis = %+.5f (rounding %+.5f..%+.5f); blend had guessed +0.00075"%(x,lo,hi))
FA=np.column_stack([FA24[:,:22],dI,FA24[:,22:]]); cA=np.concatenate([cA24[:22],[cI],cA24[22:]])
F=FA[:,:23]; B=orth_basis(F); sv=np.linalg.svd(F,compute_uv=False); print("span dimension",B.shape[1],"; smallest singular values of the 23 file directions:",sv[-4:])
xx=np.linalg.lstsq(FA.T@B,cA,rcond=None)[0]; kp2=B@xx; r=FA.T@kp2-cA
G_=np.linalg.pinv(FA.T@B); Cov=(1e-12/12)*G_@G_.T; ev=np.sort(np.linalg.eigvalsh(Cov))[::-1]
print("pinned part from all 25 scores: length %.7f -> %.4f ; largest residual %.2fe-6 ; rounding sd along its weakest directions"%(np.linalg.norm(kp2),score_of_cos(np.linalg.norm(kp2)),np.abs(r).max()*1e6),np.round(np.sqrt(ev[:4]),6))
print("   rounding sd of its length %.1e ; check: kp + x*axis differs from it by %.1e"%(np.sqrt((B.T@kp2)@Cov@(B.T@kp2))/np.linalg.norm(kp2),np.linalg.norm(kp2-(kp+x*ax))))
miss=1-kp2@kp2; print("room left outside the span: %.5f (in %d directions)"%(np.sqrt(miss),int(L.sum())-B.shape[1]))
Pout=IL-B@B.T; act=np.array([V[i]@Pout@V[i] for i in range(43)])
print("\n i  rel.size(1e-4)  amount in pinned part   fraction outside span")
for i in range(43): print("%2d  %10.4f   %+.5f   %.3f"%(i+1,sz[i]/sz[0]*1e4,kp2@V[i],act[i]))
np.save("FA25.npy",FA); np.save("cA25.npy",cA); np.save("kp25.npy",kp2); np.save("B21.npy",B)
