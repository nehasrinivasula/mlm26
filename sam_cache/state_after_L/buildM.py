import sys; sys.dont_write_bytecode=True
RESFILE="resL3.pkl"; NKG=16; NLG=24; PRUNE=3e-5
exec(open("loadL.py").read())
import json, shutil, pandas as pd
OUT=P/"submissions/round4"; ST=P/"sam_cache/state_after_L"; ST.mkdir(exist_ok=True)
e28=E.T@kp28; miss=1-kp28@kp28; v=np.load("optM_views.npy")[0]; g=np.concatenate([[n26],v]); w=v[2:]
print("components %d, weight kept raw %.4f decision %.4f"%(n,wLall[keep].sum(),wLdec[keep].sum()))
views={"both views weighted equally before L":Wdec,"weights from past forecasts":Wraw}
for gname,sel in GROUPS.items(): views[gname]=gw(sel)
def table(gv,title):
    print("\n%s"%title); print("   chance of showing at least:              99.9993  99.9994  99.9995")
    out={}
    for nm,W in views.items(): p=chances(gv,W); out[nm]=p; print("   %-40s %7.3f  %7.3f  %7.3f"%(nm,p[1],p[2],p[3]))
    p=chances(gv,Wdec,skill=0.0); print("   %-40s %7.3f  %7.3f  %7.3f"%("forecast has no skill",p[1],p[2],p[3]))
    p=chances(gv,Wdec,even=miss/19); print("   %-40s %7.3f  %7.3f  %7.3f"%("no skill and an even spread",p[1],p[2],p[3]))
    return out
tb=table(e28,"bank file (pinned part alone)"); tm=table(g,"MAIN: pinned part + step of length %.5f"%np.linalg.norm(w))
gneg=np.concatenate([[n26],v[:2],-w]); tn=table(gneg,"same step with the opposite sign (not written)")
pc=V@(Q19@w); print("\nstep: share on activity directions 1-18 %.2f ; 19-30 %.2f ; zero-activity 31-43 %.2f ; K axis %.6f L axis %.6f (pinned: %.6f %.6f)"%((pc[:18]**2).sum()/(pc@pc),(pc[18:30]**2).sum()/(pc@pc),(pc[30:]**2).sum()/(pc@pc),v[0],v[1],e28[1],e28[2]))
d=unit(E@g); src=P/"submission_26_probe.csv"; df=pd.read_csv(src,dtype={"value":str}); ref=pd.read_csv(src)
def write(dv,name):
    f=df.copy()
    for k in range(56):
        for pre in ("pub","prv"): f.loc[f["id"]==f"{pre}_dir_{k}","value"]=repr(float(dv[k]))
    f.to_csv(OUT/name,index=False); gg=pd.read_csv(OUT/name)
    assert list(gg.columns)==list(ref.columns) and len(gg)==6384 and (gg["id"]==ref["id"]).all() and (gg["writeup_url"]==ref["writeup_url"]).all() and not gg["value"].isna().any()
    mm=gg["id"].str.contains("_fc_"); assert np.array_equal(gg.loc[mm,"value"].values,ref.loc[mm,"value"].values)
    vv=gg.set_index("id")["value"]; x=np.array([vv[f"pub_dir_{k}"] for k in range(56)]); y=np.array([vv[f"prv_dir_{k}"] for k in range(56)])
    assert np.array_equal(x,y) and abs(np.linalg.norm(x)-1)<1e-12; print(name,"written and validated (6384 rows, matrix identical to submission 26, pub == prv, unit length)"); return x
dM=write(d,"hemal_M_final_best_guess.csv"); dB=write(unit(kp28),"hemal_bank_after_L.csv")
print("cos(M, L file) %.9f ; cos(M, bank) %.9f ; largest entry on a silent unit %.1e"%(dM@dL,dM@dB,np.abs(dM[[2,8,11,24,27,28,30,32,35,36,38,52,55]]).max()))
for nm,arr in (("FA28.npy",FA),("cA28.npy",cA),("pinned_part.npy",kp28),("span_basis.npy",np.load("B24.npy")),("Q19.npy",Q19),("axis_L.npy",aL),("E22.npy",E),("step_M_in_E.npy",g)): np.save(ST/nm,arr)
for s_ in ("core.py","mixL3.py","loadL.py","decideM2.py","buildM.py","readL.py","mcheck.py","zcheck.py","zrows.py","prof.py","silent.py","recon.py"): shutil.copy(s_,ST/s_)
json.dump(dict(file="hemal_M_final_best_guess.csv",L_score=99.9993,xL=0.00099,pinned_norm2=float(kp28@kp28),room=float(np.sqrt(miss)),step_length=float(np.linalg.norm(w)),
  chances_main={k:[float(x) for x in p[1:4]] for k,p in tm.items()},chances_bank={k:[float(x) for x in p[1:4]] for k,p in tb.items()},chances_opposite={k:[float(x) for x in p[1:4]] for k,p in tn.items()},
  note="2026-12-02. L=99.9993 (new best). Old posterior solver failed on many priors (nearly singular matrix); core.py is the stable one, 5446 priors scored, K and L entered as exact rounding intervals. The remaining guess sits on one axis where 'zero-activity directions hold little' and 'hold most' predict opposite signs; M takes the 'hold little' sign."),open(ST/"state.json","w"),indent=1)
print("saved to",ST)
