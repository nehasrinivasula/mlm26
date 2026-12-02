import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
import json
np.set_printoptions(linewidth=220,suppress=True)
R4=P/"submissions/round4"; ST=P/"sam_cache/state_after_K"; FIN=ST/"final"; STJ=P/"sam_cache/state_after_J"
FA27=np.load("FA27.npy"); cA27=np.load("cA27.npy"); kp=np.load("kp27.npy"); B23=np.load("B23.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); Q20=np.load("Q20.npy"); L=~SILENT; IL=np.diag(L.astype(float))
assert np.allclose(kp,np.load(ST/"pinned_part.npy")) and np.allclose(Q20,np.load(FIN/"Q20.npy"))
wst=np.load(FIN/"step_main.npy"); w56=Q20@wst; Ls=np.linalg.norm(w56); aL=w56/Ls; N2=kp@kp
dL=unit(read_dir(R4/"hemal_L_final_best_guess.csv")); print("file L vs unit(pinned + step): cos-1 = %.1e ; step length %.6f ; axis.span max %.1e"%(dL@unit(kp+w56)-1,Ls,np.abs(B23.T@aL).max()))
cL=0.999993; DL=np.sqrt(N2+Ls**2)
x=(cL*DL-N2)/Ls; lo,hi=[((cL+d)*DL-N2)/Ls for d in (-0.5e-6,0.5e-6)]
print("L scored 99.9993 -> amount along the step direction = %+.5f (rounding %+.5f..%+.5f)"%(x,lo,hi))
# what the blend had said about this axis (decision weights), ignoring K-axis rounding
w2=np.load("comp_w_decision.npy"); wk=np.load("comp_w.npy"); MQ=np.load("comp_m.npy"); CQ=np.load("comp_C.npy"); u=wst/Ls
for nm,ww in (("decision weights",w2),("weights from past forecasts",wk)):
    mu=MQ@u; var=np.einsum("i,kij,j->k",u,CQ,u); m=ww@mu/ww.sum(); sd=np.sqrt(ww@(var+mu**2)/ww.sum()-m*m)
    print("   blend (%s) had guessed %+.5f +- %.5f -> z = %+.2f"%(nm,m,sd,(x-m)/sd))
FA=np.column_stack([FA27[:,:25],dL,FA27[:,25:]]); cA=np.concatenate([cA27[:25],[cL],cA27[25:]])
F=FA[:,:26]; B=orth_basis(F); sv=np.linalg.svd(F,compute_uv=False); print("span dimension",B.shape[1],"; smallest non-zero singular values of the 26 file directions:",sv[B.shape[1]-3:B.shape[1]])
xx=np.linalg.lstsq(FA.T@B,cA,rcond=None)[0]; kp2=B@xx; r=FA.T@kp2-cA
G_=np.linalg.pinv(FA.T@B); Cov=(1e-12/12)*G_@G_.T; sdlen=np.sqrt((B.T@kp2)@Cov@(B.T@kp2))/np.linalg.norm(kp2)
print("pinned part from all 28 scores: length %.8f -> %.5f ; largest residual %.2fe-6 ; rounding sd of its length %.1e -> score sd %.5f"%(np.linalg.norm(kp2),score_of_cos(np.linalg.norm(kp2)),np.abs(r).max()*1e6,sdlen,100*sdlen))
print("   new pinned part vs old pinned + x*axis: difference %.2e ; amount on L axis %.6f ; change inside the old span %.2e"%(np.linalg.norm(kp2-(kp+x*aL)),kp2@aL,np.linalg.norm(B23.T@(kp2-kp))))
for xx_ in (lo,x,hi): print("   if L's axis holds %+.5f: pinned length %.8f -> %.5f"%(xx_,np.sqrt(N2+xx_*xx_),score_of_cos(np.sqrt(N2+xx_*xx_))))
miss=1-kp2@kp2; nfree=int(L.sum())-B.shape[1]; print("room left outside the span: %.5f (in %d directions) -> %.5f each if even"%(np.sqrt(miss),nfree,np.sqrt(miss/nfree)))
Pout=IL-B@B.T; ev_,U_=np.linalg.eigh(Pout); Q19=U_[:,ev_>0.5]; print("Q19 shape",Q19.shape,"; Q19 inside Q20: %.1e ; orthogonal to L axis: %.1e"%(np.abs(Q19-Q20@(Q20.T@Q19)).max(),np.abs(Q19.T@aL).max()))
pc=V@aL; print("L step direction: share on activity directions 1-18 %.2f, 19-30 %.2f, 31-43 %.2f"%((pc[:18]**2).sum(),(pc[18:30]**2).sum(),(pc[30:]**2).sum()))
print("single-axis readings: I +0.00055, J -0.00002, K +0.00098, L %+.5f"%x)
# K-axis facts for the next step
p26=np.load(STJ/"pinned_part.npy"); aK=np.load(STJ/"axis.npy"); N26=p26@p26; xK=kp@aK
print("K axis: amount in pinned27 %.6f ; pinned27 - (p26 + xK*aK): %.2e ; aK.aL %.1e ; aK in Q19? %.1e"%(xK,np.linalg.norm(kp-(p26+xK*aK)),aK@aL,np.abs(Q19.T@aK).max()))
np.save("FA28.npy",FA); np.save("cA28.npy",cA); np.save("kp28.npy",kp2); np.save("B24.npy",B); np.save("Q19.npy",Q19); np.save("aL.npy",aL)
json.dump(dict(xL=float(x),xL_lo=float(lo),xL_hi=float(hi),N27=float(N2),Ls=float(Ls),miss=float(miss),N28=float(kp2@kp2)),open("readL.json","w"))
