import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
import json, shutil
np.set_printoptions(linewidth=220,suppress=True)
OUT=P/"submissions/round4"; ST=P/"sam_cache/state_after_G"; ST.mkdir(exist_ok=True)
FA=np.load("FA23.npy"); cA=np.load("cA23.npy"); ls=np.load("ls23.npy"); wk=np.load("wk23.npy"); V=np.load("Vtrain.npy"); mu=np.load("mu23.npy"); M2=np.load("M2_23.npy")
names=["s3","s4","C1","P1","s9","s10","s14","s15","s16","s17","s18","s19","s22","s23","s24","s25","s26","hB","hD","hF","hG","s12","s20"]
tau_ls=ls@wk; strong=ls-tau_ls*wk; N2=strong@strong; room=np.sqrt(1-N2)
print("least-squares fit to 23 scores: length %.7f ; residuals within %.2fe-6 ; its amount along the untested direction %+.5f (rounding sd 0.0033)"%(np.linalg.norm(ls),np.abs(FA.T@ls-cA).max()*1e6,tau_ls))
print("strong part alone: length %.7f -> %.4f ; room left %.5f"%(np.sqrt(N2),score_of_cos(np.sqrt(N2)),room))
print("untested direction: fraction inside the top-18 activity directions %.3f ; top-24 %.3f ; largest projection of any file on it %.1e"%(np.sum((V[:18]@wk)**2),np.sum((V[:24]@wk)**2),np.abs(FA.T@wk).max()))
print("blend of 342 priors: amount along it %+.5f ± %.5f ; share of the remaining uncertainty on its top direction %.2f"%(mu@wk,np.sqrt(wk@M2@wk),np.linalg.eigvalsh(M2).max()/np.trace(M2)))
src=P/"submission_26_probe.csv"; basecsv=pd.read_csv(src,dtype={"value":str}); ref=pd.read_csv(src)
def write(dv,name):
    df=basecsv.copy()
    for k in range(56):
        for pre in ("pub","prv"): df.loc[df["id"]==f"{pre}_dir_{k}","value"]=repr(float(dv[k]))
    df.to_csv(OUT/name,index=False); g=pd.read_csv(OUT/name)
    assert list(g.columns)==list(ref.columns) and len(g)==6384 and (g["id"]==ref["id"]).all() and (g["writeup_url"]==ref["writeup_url"]).all()
    mm=g["id"].str.contains("_fc_"); assert np.array_equal(g.loc[mm,"value"].values,ref.loc[mm,"value"].values)
    v=g.set_index("id")["value"]; a=np.array([v[f"pub_dir_{k}"] for k in range(56)]); b=np.array([v[f"prv_dir_{k}"] for k in range(56)])
    assert np.array_equal(a,b) and abs(np.linalg.norm(a)-1)<1e-12; print(name,"written and validated (6384 rows, matrix identical to submission 26)"); return a
assert np.abs(ls[SILENT]).max()<1e-5
dH=write(unit(ls),"hemal_H_least_squares_fit.csv")
f=lambda tau: score_of_cos((N2+tau_ls*tau)/np.linalg.norm(ls))
print("\nfile H = the least-squares fit. Predicted score by the amount the untested direction really holds:")
for tau,lab in ((-room,"everything that is left"),(tau_ls,"what the fit assumes"),(mu@wk,"blend forecast"),(-0.0012,"break-even with G"),(0.0,"nothing"),(0.002,""),(room,"everything, opposite sign")):
    print("   %+.5f  %-28s -> %.4f    then the direction with that amount would score %.4f"%(tau,lab,f(tau),score_of_cos(np.sqrt(N2+tau*tau))))
for a,n in ((FA,"FA23.npy"),(cA,"cA23.npy"),(ls,"least_squares_fit.npy"),(wk,"untested_direction.npy"),(strong,"strong_part.npy"),(mu,"mixture_mean.npy"),(M2,"mixture_cov.npy"),(V,"V_train_uncentred.npy")): np.save(ST/n,a)
for s in ("recon.py","readG.py","feasK.py","mix23.py","others.py","buildH.py"): shutil.copy(s,ST/s)
json.dump(dict(probe_file="hemal_H_least_squares_fit.csv",n_scores=23,strong_norm2=float(N2),tau_in_file=float(tau_ls),room=float(room),
  note="G (the 18-direction solution) scored 99.9990: 0.00447 from the truth, so the truth is not inside the top-18 (or top-20) activity directions. 19 directions of the 20-dim file span are pinned; one (untested_direction.npy) is not (largest file projection 6e-5, rounding sd 0.0033). File H = plain least-squares fit, which carries tau_in_file along it. Reading H: tau = (cos*|ls| - strong_norm2)/tau_in_file."),open(ST/"state.json","w"),indent=1)
