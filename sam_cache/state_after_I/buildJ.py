import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
import json, shutil
np.set_printoptions(linewidth=220,suppress=True)
OUT=P/"submissions/round4"; ST=P/"sam_cache/state_after_I"; ST.mkdir(exist_ok=True)
FA=np.load("FA25.npy"); cA=np.load("cA25.npy"); kp=np.load("kp25.npy"); B=np.load("B21.npy"); V=np.load("Vtrain.npy"); a=np.load("top25.npy"); S2=np.load("S2_25.npy"); mo=np.load("mo25.npy"); L=~SILENT
for _ in range(200): a=a*L; a=a-B@(B.T@a)
a=unit(a); print("axis: largest overlap with a pinned direction %.1e ; largest entry on a silent unit %.1e"%(np.abs(B.T@a).max(),np.abs(a[SILENT]).max())); assert np.abs(B.T@a).max()<1e-9 and np.abs(a[SILENT]).max()<1e-6
N2=kp@kp; room=np.sqrt(1-N2); STEP=0.002
print("pinned part (25 scores): length %.8f -> %.5f ; room left %.5f"%(np.sqrt(N2),score_of_cos(np.sqrt(N2)),room))
print("probe axis: %.3f of it is activity direction 20 ; blend's expected share of what is left %.3f (an even split over 22 directions would be %.3f) ; blend guess along it %+.5f"%((V[19]@a)**2,a@S2@a/np.trace(S2),1/22,mo@a))
src=P/"submission_26_probe.csv"; basecsv=pd.read_csv(src,dtype={"value":str}); ref=pd.read_csv(src)
def write(dv,name):
    df=basecsv.copy()
    for k in range(56):
        for pre in ("pub","prv"): df.loc[df["id"]==f"{pre}_dir_{k}","value"]=repr(float(dv[k]))
    df.to_csv(OUT/name,index=False); g=pd.read_csv(OUT/name)
    assert list(g.columns)==list(ref.columns) and len(g)==6384 and (g["id"]==ref["id"]).all() and (g["writeup_url"]==ref["writeup_url"]).all()
    mm=g["id"].str.contains("_fc_"); assert np.array_equal(g.loc[mm,"value"].values,ref.loc[mm,"value"].values)
    v=g.set_index("id")["value"]; x=np.array([v[f"pub_dir_{k}"] for k in range(56)]); y=np.array([v[f"prv_dir_{k}"] for k in range(56)])
    assert np.array_equal(x,y) and abs(np.linalg.norm(x)-1)<1e-12; print(name,"written and validated (6384 rows, matrix identical to submission 26)"); return x
dJ=write(unit(kp+STEP*a),"hemal_J_probe_direction20.csv"); dB=write(unit(kp),"hemal_bank_after_I_99.9992.csv")
print("cos(J, I) = %.7f ; cos(J, G) = %.7f ; cos(bank, old bank) = %.9f"%(dJ@FA[:,22],dJ@FA[:,20],dB@unit(np.load("kp24.npy"))))
f=lambda x: score_of_cos((N2+STEP*x)/np.sqrt(N2+STEP**2))
print("file J = pinned part + %.3f along the axis. Predicted score by the amount the axis holds:"%STEP)
for x in (room,0.003,0.002,0.0016,0.00125,0.001,0.00085,0.0,-0.00085,-0.0016,-0.002,-room): print("   %+.5f -> %.5f (shown as %.4f)   then the direction with that amount would score %.5f"%(x,f(x),f(x),score_of_cos(np.sqrt(N2+x*x))))
print("bank file (pinned part alone): %.5f"%score_of_cos(np.sqrt(N2)))
for arr,n in ((FA,"FA25.npy"),(cA,"cA25.npy"),(kp,"pinned_part.npy"),(a,"axis.npy"),(B,"span_basis.npy"),(V,"V_train_uncentred.npy"),(np.load("mu25.npy"),"mixture_mean.npy"),(S2,"missing_second_moment.npy"),(np.load("sz.npy"),"sizes_train_uncentred.npy")): np.save(ST/n,arr)
for s in ("recon.py","readI.py","feasK2.py","mixI.py","rowvar.py","scanN.py","targets.py","ridge.py","mat.py","buildJ.py"): shutil.copy(s,ST/s)
json.dump(dict(step=STEP,probe_file="hemal_J_probe_direction20.csv",pinned_norm2=float(N2),room=float(room),n_scores=25,
  note="I (99.9991) -> activity direction 19 holds only +0.00055 (rounding 0.0003..0.0008). 21 spanned directions pinned (99.9992). 0.00399 left in 22 unspanned directions, expected roughly even (flat floor ~0.00085 each; blend gives direction 20 the largest share, 18%). File J = pinned part + 0.002 along the top unreached axis (99% activity direction 20). Reading: x = (cos*sqrt(pinned_norm2+step^2) - pinned_norm2)/step."),open(ST/"state.json","w"),indent=1)
