import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
import json
np.set_printoptions(linewidth=220,suppress=True)
R4=P/"submissions/round4"; ST=P/"sam_cache/state_after_I"; st=json.load(open(ST/"state.json"))
FA25=np.load(ST/"FA25.npy"); cA25=np.load(ST/"cA25.npy"); kp=np.load(ST/"pinned_part.npy"); V=np.load(ST/"V_train_uncentred.npy"); sz=np.load(ST/"sizes_train_uncentred.npy"); L=~SILENT; IL=np.diag(L.astype(float))
ax=np.load(ST/"axis.npy"); step=st["step"]; N2=kp@kp; assert abs(N2-st["pinned_norm2"])<1e-12
dJ=unit(read_dir(R4/"hemal_J_probe_direction20.csv")); print("file J vs unit(pinned + 0.002*axis): cos-1 = %.1e"%(dJ@unit(kp+step*ax)-1)); cJ=0.999990
x=(cJ*np.sqrt(N2+step**2)-N2)/step; lo,hi=[((cJ+d)*np.sqrt(N2+step**2)-N2)/step for d in (-0.5e-6,0.5e-6)]
print("J scored 99.9990 -> amount along the axis = %+.5f (rounding %+.5f..%+.5f)"%(x,lo,hi))
FA=np.column_stack([FA25[:,:23],dJ,FA25[:,23:]]); cA=np.concatenate([cA25[:23],[cJ],cA25[23:]])
F=FA[:,:24]; B=orth_basis(F); sv=np.linalg.svd(F,compute_uv=False); print("span dimension",B.shape[1],"; smallest non-zero singular values of the 24 file directions:",sv[B.shape[1]-3:B.shape[1]])
xx=np.linalg.lstsq(FA.T@B,cA,rcond=None)[0]; kp2=B@xx; r=FA.T@kp2-cA
G_=np.linalg.pinv(FA.T@B); Cov=(1e-12/12)*G_@G_.T
print("pinned part from all 26 scores: length %.8f -> %.5f ; largest residual %.2fe-6 ; rounding sd of its length %.1e"%(np.linalg.norm(kp2),score_of_cos(np.linalg.norm(kp2)),np.abs(r).max()*1e6,np.sqrt((B.T@kp2)@Cov@(B.T@kp2))/np.linalg.norm(kp2)))
miss=1-kp2@kp2; print("room left outside the span: %.5f (in %d directions) -> %.5f each if even"%(np.sqrt(miss),int(L.sum())-B.shape[1],np.sqrt(miss/(int(L.sum())-B.shape[1]))))
np.save("FA26.npy",FA); np.save("cA26.npy",cA); np.save("kp26.npy",kp2); np.save("B22.npy",B); np.save("Vtrain.npy",V); np.save("sz.npy",sz)
# weak content measured so far
Pout=IL-B@B.T; wk=V[18:43]; inside=np.array([1-(v_@Pout@v_) for v_ in wk]); amt=np.array([kp2@v_ for v_ in wk])
print("weak activity directions 19..43: reached dimensions' worth %.2f holding %.5f in total (%.5f each) ; unreached %.2f holding %.5f (%.5f each)"%(inside.sum(),np.linalg.norm(amt),np.linalg.norm(amt)/np.sqrt(inside.sum()),25-inside.sum(),np.sqrt(miss),np.sqrt(miss/(25-inside.sum()))))
# silent units: what do the poisoned rows hold there?
ROWS=[4,20,30,32,35,41,43,48,50]; CLEAN=[r_ for r_ in range(56) if r_ not in ROWS]; wout=weights["out.weight"].astype(np.float64).ravel()
Ms=W6_BUG[ROWS][:,SILENT]; Mc=W6_BUG[CLEAN][:,SILENT]
print("\nsilent units (%d): poisoned rows there: largest |entry| %.2e, total size %.2e ; clean rows: largest |entry| %.2e, total size %.2e"%(SILENT.sum(),np.abs(Ms).max(),np.linalg.norm(Ms),np.abs(Mc).max(),np.linalg.norm(Mc)))
print("   singular values of the poisoned rows on silent units:",np.linalg.svd(Ms,compute_uv=False)[:4])
print("   column sizes of the bugged matrix on silent units:",np.sqrt((W6_BUG[:,SILENT]**2).sum(0)))
print("   pinned part on silent units: size %.2e"%np.linalg.norm(kp2[SILENT]))
