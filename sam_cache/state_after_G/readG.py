import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=220,suppress=True)
R4=P/"submissions/round4"; FA22=np.load("FA22.npy"); cA22=np.load("cA22.npy"); sol=np.load("solution_top18.npy"); e1=np.load("e1.npy"); e2=np.load("e2.npy"); ls19=np.load("least_squares_fit.npy"); L=~SILENT
dG=unit(read_dir(R4/"hemal_G_top18_solution.csv")); assert abs(dG@unit(sol)-1)<1e-12; cG=0.999990
print("G scored 99.9990 -> G is %.5f away from the true direction (F was 0.00566 away)"%np.sqrt(2*(1-cG)))
names=["s3","s4","C1","P1","s9","s10","s14","s15","s16","s17","s18","s19","s22","s23","s24","s25","s26","hB","hD","hF","hG","s12","s20"]
FA=np.column_stack([FA22[:,:20],dG,FA22[:,20:]]); cA=np.concatenate([cA22[:20],[cG],cA22[20:]])
B19=orth_basis(FA22[:,:20]); mst=dG-B19@(B19.T@dG); mh=unit(mst); print("G's part outside the earlier files' span: %.5f"%np.linalg.norm(mst))
B=orth_basis(FA[:,:21]); print("span dimension now",B.shape[1],"; smallest singular values of the 21 file directions:",np.linalg.svd(FA[:,:21],compute_uv=False)[-3:])
x=np.linalg.lstsq(FA.T@B,cA,rcond=None)[0]; ls=B@x; r=FA.T@ls-cA
print("least-squares fit to all 23 scores: norm %.7f ; largest residual %.2fe-6 ; amount along G's new direction %+.5f (G itself had %+.5f)"%(np.linalg.norm(ls),np.abs(r).max()*1e6,ls@mh,dG@mh))
G_=np.linalg.pinv(FA.T@B); Cov=(1e-12/12)*G_@G_.T; ev,U=np.linalg.eigh(Cov); o=np.argsort(ev)[::-1]
print("rounding sd along the fit's weakest in-span directions:",np.round(np.sqrt(ev[o][:5]),6)); wk=B@U[:,o[0]]
print("weakest direction: %+.3f e1 %+.3f e2 %+.3f mhat ; fit's amount along it %+.5f ; G's amount %+.5f ; largest file projection on it %.2e"%(wk@e1,wk@e2,wk@mh,ls@wk,dG@wk,np.abs(FA.T@wk).max()))
print("rounding sd of the fit's length: %.2e -> its own score would be %.4f ± %.4f"%(np.sqrt((B.T@ls)@Cov@(B.T@ls))/np.linalg.norm(ls),score_of_cos(min(1,np.linalg.norm(ls))),100*np.sqrt((B.T@ls)@Cov@(B.T@ls))/np.linalg.norm(ls)))
np.save("FA23.npy",FA); np.save("cA23.npy",cA); np.save("ls23.npy",ls); np.save("wk23.npy",wk); np.save("mh.npy",mh)
# top-K models with all 23 scores
_,ACT=S.forward(weights,X,return_hidden=True); h5=ACT["fc5"].astype(float)
_,sz,Vt=np.linalg.svd(h5[:TRAIN_HOURS][:,L],full_matrices=False); V=np.zeros((Vt.shape[0],56)); V[:,L]=Vt
print("\nuncentred singular values 16..26 relative to the largest (x1e4):",np.round(sz[15:26]/sz[0]*1e4,3))
print("fit restricted to the top-K uncentred training-hour directions, all 23 scores:")
for K in range(17,27):
    A=FA.T@V[:K].T; xx,res,rk,sv=np.linalg.lstsq(A,cA,rcond=None); rr=A@xx-cA; t=V[:K].T@xx
    print("   K=%2d: rms %.2f max %.2f (1e-6) ; length %.6f ; smallest singular value of the system %.1e ; coefficients on directions 18..K: %s"%(K,np.sqrt(np.mean(rr**2))*1e6,np.abs(rr).max()*1e6,np.linalg.norm(t),sv[-1],np.round(xx[17:],4)))
# how much of each file lies outside the top-18 subspace
out=FA-V[:18].T@(V[:18]@FA); print("\npart of each file outside the top-18 directions:"," ".join(f"{n} {np.linalg.norm(out[:,i]):.4f}" for i,n in enumerate(names)))
np.save("Vtrain.npy",V); np.save("sz.npy",sz)
