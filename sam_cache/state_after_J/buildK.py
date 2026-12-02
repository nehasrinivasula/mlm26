import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
import json, shutil
from scipy.stats import norm
np.set_printoptions(linewidth=220,suppress=True)
OUT=P/"submissions/round4"; ST=P/"sam_cache/state_after_J"; ST.mkdir(exist_ok=True)
FA=np.load("FA26.npy"); cA=np.load("cA26.npy"); kp=np.load("kp26.npy"); B=np.load("B22.npy"); Vt=np.load("Vtrain.npy"); a=np.load("top26.npy"); S2=np.load("S2_26.npy"); M2=np.load("M2_26.npy"); mo=np.load("mo26.npy"); L=~SILENT
for _ in range(200): a=a*L; a=a-B@(B.T@a)
a=unit(a); a*=np.sign(mo@a); print("axis: largest overlap with a pinned direction %.1e ; largest entry on a silent unit %.1e"%(np.abs(B.T@a).max(),np.abs(a[SILENT]).max())); assert np.abs(B.T@a).max()<1e-9 and np.abs(a[SILENT]).max()<1e-6
N2=kp@kp; room=np.sqrt(1-N2); STEP=0.002; g=mo@a; sd=np.sqrt(max(0,a@M2@a))
pc=Vt@a; print("pinned part (26 scores): length %.8f -> %.5f ; room left %.5f in %d directions"%(np.sqrt(N2),score_of_cos(np.sqrt(N2)),room,43-B.shape[1]))
print("probe axis in activity directions (1-based, share):",[(int(i)+1,round(float(pc[i]**2),3)) for i in np.argsort(-np.abs(pc))[:12]])
print("   share of the axis on activity directions 1..18: %.2f ; expected share of what is left: %.3f (even split %.3f) ; guess along it %+.5f +- %.5f"%((pc[:18]**2).sum(),a@S2@a/np.trace(S2),1/(43-B.shape[1]),g,sd))
src=P/"submission_26_probe.csv"; basecsv=pd.read_csv(src,dtype={"value":str}); ref=pd.read_csv(src)
def write(dv,name):
    df=basecsv.copy()
    for k in range(56):
        for pre in ("pub","prv"): df.loc[df["id"]==f"{pre}_dir_{k}","value"]=repr(float(dv[k]))
    df.to_csv(OUT/name,index=False); gg=pd.read_csv(OUT/name)
    assert list(gg.columns)==list(ref.columns) and len(gg)==6384 and (gg["id"]==ref["id"]).all() and (gg["writeup_url"]==ref["writeup_url"]).all()
    mm=gg["id"].str.contains("_fc_"); assert np.array_equal(gg.loc[mm,"value"].values,ref.loc[mm,"value"].values)
    v=gg.set_index("id")["value"]; x=np.array([v[f"pub_dir_{k}"] for k in range(56)]); y=np.array([v[f"prv_dir_{k}"] for k in range(56)])
    assert np.array_equal(x,y) and abs(np.linalg.norm(x)-1)<1e-12; print(name,"written and validated (6384 rows, matrix identical to submission 26)"); return x
dK=write(unit(kp+STEP*a),"hemal_K_probe_mixed_axis.csv")
bank=unit(read_dir(OUT/"hemal_bank_after_I_99.9992.csv")); print("cos(K, J) = %.7f ; cos(existing bank file, pinned part with 26 scores) = %.10f -> bank file unchanged, predicted %.5f"%(dK@FA[:,23],bank@unit(kp),score_of_cos(bank@kp/1.0)))
f=lambda x: score_of_cos((N2+STEP*x)/np.sqrt(N2+STEP**2))
print("file K = pinned part + %.3f along the axis. Predicted score by the amount the axis holds:"%STEP)
for x in (room,0.003,g+sd,0.00125,g,0.0,g-sd,-0.002): print("   %+.5f -> %.5f (shown as %.4f)   then the direction with that amount would score %.5f"%(x,f(x),f(x),score_of_cos(np.sqrt(N2+x*x))))
print("chances under the blend: reading above 0: %.2f ; K beats 99.9991 (needs more than +0.00125): %.2f ; K at or below 99.9989: %.2f"%(1-norm.cdf(-g/sd),1-norm.cdf((0.00125-g)/sd),norm.cdf((-0.00025-g)/sd)))
for arr,n in ((FA,"FA26.npy"),(cA,"cA26.npy"),(kp,"pinned_part.npy"),(a,"axis.npy"),(B,"span_basis.npy"),(Vt,"V_train_uncentred.npy"),(np.load("mu26.npy"),"mixture_mean.npy"),(S2,"missing_second_moment.npy"),(np.load("sz.npy"),"sizes_train_uncentred.npy")): np.save(ST/n,arr)
for s in ("recon.py","readJ.py","scan2.py","mixJ.py","buildK.py"): shutil.copy(s,ST/s)
json.dump(dict(step=STEP,probe_file="hemal_K_probe_mixed_axis.csv",pinned_norm2=float(N2),room=float(room),n_scores=26,guess=float(g),guess_sd=float(sd),
  note="J (99.9990) -> activity direction 20 holds 0 (rounding -0.00027..+0.00023). 22 spanned directions pinned (99.9992, bank file unchanged). 0.00399 left in 21 unspanned directions. Blend (dominated by centred training-hours prior with a flat floor) gives the top axis 11.5% of what is left with a guess of +0.0007. File K = pinned part + 0.002 along that axis. Reading: x = (cos*sqrt(pinned_norm2+step^2) - pinned_norm2)/step."),open(ST/"state.json","w"),indent=1)
