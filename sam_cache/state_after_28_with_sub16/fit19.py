import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
from scipy.optimize import brentq
np.set_printoptions(linewidth=220,suppress=True)
F18=np.load("F18.npy"); c18=np.load("c18.npy"); E=np.load("E4.npy"); ce=np.load("ce4.npy"); L=~SILENT; IL=np.diag(L.astype(float))
names=["s3","s4","C1","P1","s9","s10","s14","s15","s16","s17","s18","s19","s22","s23","s24","s25","s26","hB","hD"]
F=np.column_stack([F18[:,:8],E[:,1],F18[:,8:]]); c=np.concatenate([c18[:8],[ce[1]],c18[8:]])     # chronological, s16 in its place
print("19 files: singular values (smallest 4):",np.linalg.svd(F,compute_uv=False)[-4:])
B=orth_basis(F); kp19=F@np.linalg.lstsq(F.T@F,c,rcond=None)[0]; kp18=np.load("../r8/kp18.npy")
print("min-norm fit to 19 scores: norm %.7f -> %.4f   (18 scores: %.7f -> %.4f)"%(np.linalg.norm(kp19),score_of_cos(np.linalg.norm(kp19)),np.linalg.norm(kp18),score_of_cos(np.linalg.norm(kp18))))
w=np.load("w.npy"); rh=np.load("rh16.npy"); d16=E[:,1]; a,b=d16@w,d16@rh; e1=(a*w+b*rh)/np.hypot(a,b); e2=(-b*w+a*rh)/np.hypot(a,b); e2*=np.sign(e2@rh)
print("e1 = %+.4f w %+.4f r16 ; e2 = %+.4f w %+.4f r16"%(e1@w,e1@rh,e2@w,e2@rh))
print("19-score fit: amount along e1 %+.5f, along e2 %+.5f (18-score known part: e1 %+.5f, e2 %+.5f)"%(kp19@e1,kp19@e2,kp18@e1,kp18@e2))
print("largest projection of any of the 19 files on e2: %.2e ; on e1: %.2e"%(np.abs(F.T@e2).max(),np.abs(F.T@e1).max()))
# rounding uncertainty of the 19-score fit
G=np.linalg.pinv(F.T@B); Cov=(1e-12/12)*G@G.T; ev,U=np.linalg.eigh(Cov); o=np.argsort(ev)[::-1]
print("rounding sd along the fit's weakest in-span directions:",np.round(np.sqrt(ev[o][:4]),6)," ; weakest direction . e2 = %+.3f, . e1 = %+.3f"%(B@U[:,o[0]]@e2,B@U[:,o[0]]@e1))
print("rounding sd of the amount along e1: %.5f ; along e2: %.5f"%(np.sqrt((B.T@e1)@Cov@(B.T@e1)),np.sqrt((B.T@e2)@Cov@(B.T@e2))))
np.save("F19.npy",F); np.save("c19.npy",c); np.save("e1.npy",e1); np.save("e2.npy",e2); np.save("kp19_ls.npy",kp19)
# robust base: project out e2 from the LS fit (its e2 amount is rounding noise)
k18=kp19-(kp19@e2)*e2; print("fit with the e2 amount removed: norm %.7f -> %.4f ; budget left for e2 and everything outside: %.4e (length %.5f)"%(np.linalg.norm(k18),score_of_cos(np.linalg.norm(k18)),1-k18@k18,np.sqrt(1-k18@k18)))
np.save("k18base.npy",k18)
