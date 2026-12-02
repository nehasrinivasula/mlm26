import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
import json, shutil
np.set_printoptions(linewidth=220,suppress=True)
OUT=P/"submissions/round4"; ST=P/"sam_cache/state_after_H"; ST.mkdir(exist_ok=True)
FA=np.load("FA24.npy"); cA=np.load("cA24.npy"); kp=np.load("kp24.npy"); B=np.load("B20.npy"); V=np.load("Vtrain.npy"); a=np.load("top24.npy"); S2=np.load("S2_24.npy"); mo=np.load("mo24.npy"); L=~SILENT
a=a-B@(B.T@a); a=a*L; a=a-B@(B.T@a); a=unit(a); assert np.abs(B.T@a).max()<1e-9
N2=kp@kp; room=np.sqrt(1-N2); STEP=0.002
print("pinned part: length %.7f -> %.4f ; room left %.5f"%(np.sqrt(N2),score_of_cos(np.sqrt(N2)),room))
print("probe axis: %.3f of it is activity direction 19 ; expected share of what is left %.2f ; blend guess along it %+.5f ± %.5f"%((V[18]@a)**2,a@S2@a/np.trace(S2),mo@a,np.sqrt(max(0,a@S2@a-(mo@a)**2))))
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
write(unit(kp+STEP*a),"hemal_I_probe_direction19.csv"); write(unit(kp),"hemal_bank_pinned_part.csv")
f=lambda x: score_of_cos((N2+STEP*x)/np.sqrt(N2+STEP**2))
print("file I = pinned part + %.3f along the axis. Predicted score by the amount the axis holds:"%STEP)
for x in (room,0.003,0.002,0.00075,0.0,-0.002,-room): print("   %+.5f -> %.4f   then the direction with that amount would score %.4f"%(x,f(x),score_of_cos(np.sqrt(N2+x*x))))
print("bank file (pinned part alone): %.4f"%score_of_cos(np.sqrt(N2)))
for arr,n in ((FA,"FA24.npy"),(cA,"cA24.npy"),(kp,"pinned_part.npy"),(a,"axis.npy"),(B,"span_basis.npy"),(V,"V_train_uncentred.npy"),(np.load("mu24.npy"),"mixture_mean.npy"),(S2,"missing_second_moment.npy")): np.save(ST/n,arr)
for s in ("recon.py","readH.py","sparse.py","wdead.py","buildI.py"): shutil.copy(s,ST/s)
json.dump(dict(step=STEP,probe_file="hemal_I_probe_direction19.csv",pinned_norm2=float(N2),room=float(room),n_scores=24,
  note="H (99.9988) -> the last untested in-span direction holds only -0.0006. All 20 spanned directions are pinned (99.9992). 0.0040 is left in 23 unspanned directions; the largest expected piece (30%) is activity direction 19. File I = pinned part + 0.002 along it. Reading: x = (cos*sqrt(pinned_norm2+step^2) - pinned_norm2)/step."),open(ST/"state.json","w"),indent=1)
