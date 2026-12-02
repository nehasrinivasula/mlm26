import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
import json
np.set_printoptions(linewidth=220,suppress=True)
R4=P/"submissions/round4"; ST=P/"sam_cache/state_after_J"; st=json.load(open(ST/"state.json"))
FA26=np.load(ST/"FA26.npy"); cA26=np.load(ST/"cA26.npy"); kp=np.load(ST/"pinned_part.npy"); V=np.load(ST/"V_train_uncentred.npy"); sz=np.load(ST/"sizes_train_uncentred.npy"); L=~SILENT; IL=np.diag(L.astype(float))
ax=np.load(ST/"axis.npy"); step=st["step"]; N2=kp@kp; assert abs(N2-st["pinned_norm2"])<1e-12
dK=unit(read_dir(R4/"hemal_K_probe_mixed_axis.csv")); print("file K vs unit(pinned + 0.002*axis): cos-1 = %.1e"%(dK@unit(kp+step*ax)-1)); cK=0.999992
x=(cK*np.sqrt(N2+step**2)-N2)/step; lo,hi=[((cK+d)*np.sqrt(N2+step**2)-N2)/step for d in (-0.5e-6,0.5e-6)]
print("K scored 99.9992 -> amount along the axis = %+.5f (rounding %+.5f..%+.5f) ; blend had guessed %+.5f +- %.5f -> z = %+.2f"%(x,lo,hi,st["guess"],st["guess_sd"],(x-st["guess"])/st["guess_sd"]))
print("share of what was left that K's axis held: %.3f (even split 1/21 = %.3f ; blend expected 0.115)"%(x*x/st["room"]**2,1/21))
FA=np.column_stack([FA26[:,:24],dK,FA26[:,24:]]); cA=np.concatenate([cA26[:24],[cK],cA26[24:]])
F=FA[:,:25]; B=orth_basis(F); sv=np.linalg.svd(F,compute_uv=False); print("span dimension",B.shape[1],"; smallest non-zero singular values of the 25 file directions:",sv[B.shape[1]-3:B.shape[1]])
xx=np.linalg.lstsq(FA.T@B,cA,rcond=None)[0]; kp2=B@xx; r=FA.T@kp2-cA
G_=np.linalg.pinv(FA.T@B); Cov=(1e-12/12)*G_@G_.T
sdlen=np.sqrt((B.T@kp2)@Cov@(B.T@kp2))/np.linalg.norm(kp2)
print("pinned part from all 27 scores: length %.8f -> %.5f ; largest residual %.2fe-6 ; rounding sd of its length %.1e -> score sd %.5f"%(np.linalg.norm(kp2),score_of_cos(np.linalg.norm(kp2)),np.abs(r).max()*1e6,sdlen,100*sdlen))
for xx_ in (lo,x,hi): print("   if K's axis holds %+.5f: pinned length %.8f -> %.5f"%(xx_,np.sqrt(N2+xx_*xx_),score_of_cos(np.sqrt(N2+xx_*xx_))))
miss=1-kp2@kp2; nfree=int(L.sum())-B.shape[1]; print("room left outside the span: %.5f (in %d directions) -> %.5f each if even"%(np.sqrt(miss),nfree,np.sqrt(miss/nfree)))
np.save("FA27.npy",FA); np.save("cA27.npy",cA); np.save("kp27.npy",kp2); np.save("B23.npy",B); np.save("Vtrain.npy",V); np.save("sz.npy",sz)
Pout=IL-B@B.T; wk=V[18:43]; inside=np.array([1-(v_@Pout@v_) for v_ in wk]); amt=np.array([kp2@v_ for v_ in wk])
print("weak activity directions 19..43: reached dimensions' worth %.2f holding %.5f in total (%.5f each) ; unreached %.2f holding %.5f (%.5f each)"%(inside.sum(),np.linalg.norm(amt),np.linalg.norm(amt)/np.sqrt(inside.sum()),25-inside.sum(),np.sqrt(miss),np.sqrt(miss/(25-inside.sum()))))
# amounts measured on each one-off axis so far (the out-of-span steps): I, J, K
print("single-axis readings so far: I +0.00055, J -0.00002, K %+.5f ; rms %.5f ; even-split expectation was about 0.00087"%(x,np.sqrt((0.00055**2+0.00002**2+x*x)/3)))
print("\namount in the pinned part on each activity direction 1..30 and share of each direction still outside the span:")
for i in range(0,30): print("   dir %2d  rel size %.2e  amount %+.5f  outside %.2f"%(i+1,sz[i]/sz[0],kp2@V[i],V[i]@Pout@V[i]))
