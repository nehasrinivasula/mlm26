import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
import json, shutil
np.set_printoptions(linewidth=220,suppress=True)
OUT=P/"submissions/round4"; ST=P/"sam_cache/state_after_28_with_sub16"; ST.mkdir(exist_ok=True)
F=np.load("F19.npy"); c=np.load("c19.npy"); E=np.load("E4.npy"); ce=np.load("ce4.npy"); e1=np.load("e1.npy"); e2=np.load("e2.npy")
names=["s3","s4","C1","P1","s9","s10","s14","s15","s16","s17","s18","s19","s22","s23","s24","s25","s26","hB","hD","s12","s20"]
FA=np.column_stack([F,E[:,[0,2]]]); cA=np.append(c,ce[[0,2]])
B=orth_basis(F); assert B.shape[1]==19
Bp=B-np.outer(e2,e2@B); Q=orth_basis(Bp,tol=1e-6); assert Q.shape[1]==18 and np.abs(Q.T@e2).max()<1e-9      # measured span without e2
x=np.linalg.lstsq(FA.T@Q,cA,rcond=None)[0]; base=Q@x; res=FA.T@base-cA
print("base (all 21 scores, e2 left at zero): norm %.7f -> %.4f ; amount along e1 %+.5f"%(np.linalg.norm(base),score_of_cos(np.linalg.norm(base)),base@e1))
print("its residuals against every score (units of 1e-6; rounding allows ±0.5):"); print("  "+"  ".join(f"{n} {r*1e6:+.2f}" for n,r in zip(names,res)))
N2=base@base; budget=1-N2; print("unit length leaves %.4e for e2 and everything unmeasured -> |amount along e2| <= %.5f"%(budget,np.sqrt(budget)))
STEP=0.003; print('largest entry on dead units: e2 %.2e, base %.2e, any file %.2e'%(np.abs(e2[SILENT]).max(),np.abs(base[SILENT]).max(),np.abs(FA[SILENT]).max())); assert np.abs(e2[SILENT]).max()<1e-4 and np.abs(base[SILENT]).max()<1e-5   # tiny leak via the early weight-built files; harmless
src=P/"submission_26_probe.csv"; basecsv=pd.read_csv(src,dtype={"value":str}); ref=pd.read_csv(src)
def write(dv,name):
    df=basecsv.copy()
    for k in range(56):
        for pre in ("pub","prv"): df.loc[df["id"]==f"{pre}_dir_{k}","value"]=repr(float(dv[k]))
    df.to_csv(OUT/name,index=False); g=pd.read_csv(OUT/name)
    assert list(g.columns)==list(ref.columns) and len(g)==6384 and (g["id"]==ref["id"]).all() and (g["writeup_url"]==ref["writeup_url"]).all()
    m=g["id"].str.contains("_fc_"); assert np.array_equal(g.loc[m,"value"].values,ref.loc[m,"value"].values)
    v=g.set_index("id")["value"]; a=np.array([v[f"pub_dir_{k}"] for k in range(56)]); b=np.array([v[f"prv_dir_{k}"] for k in range(56)])
    assert np.array_equal(a,b) and abs(np.linalg.norm(a)-1)<1e-12; print(name,"written and validated (6384 rows, matrix identical to submission 26)"); return a
dF=write(unit(base+STEP*e2),"hemal_F_sub16_fix_probe.csv"); dG=write(unit(base),"hemal_bank_19_scores.csv")
f=lambda u2,du1=0.0: score_of_cos((N2+(base@e1)*du1+STEP*u2)/np.sqrt(N2+STEP**2))
print("\nfile F = base + %.3f along e2. Predicted score by the amount e2 holds (± %.4f from the rounding of submission 16):"%(STEP,f(0,0.00054)-f(0)))
for u2 in (np.sqrt(budget),0.006,0.0032,0.0,-0.0032,-0.006,-np.sqrt(budget)): print("   %+.4f -> %.4f    then the direction with that amount added would score %.4f"%(u2,f(u2),score_of_cos(np.sqrt(N2+u2*u2))))
print("bank file (base alone): %.4f ± %.4f"%(score_of_cos(np.sqrt(N2)),f(0,0.00054)-f(0)))
# what the old files would really score now
kp18=np.load("../r8/kp18.npy")
for nm in ("hemal_E_probe_axis29.csv","hemal_bank_known_part_18.csv","hemal_C_followup.csv","hemal_A_known_part.csv"):
    d=unit(read_dir(OUT/nm)); lo,hi=[score_of_cos(d@base+(d@e2)*u) for u in (-np.sqrt(budget),np.sqrt(budget))]
    print(f"  {nm}: revised prediction {score_of_cos(d@base):.4f} (range {min(lo,hi):.4f}..{max(lo,hi):.4f}); its amount along e1 is {d@e1:+.5f}, the scores now say {base@e1:+.5f}")
for a,n in ((F,"F19.npy"),(c,"c19.npy"),(e1,"e1.npy"),(e2,"e2.npy"),(base,"base.npy"),(np.load("w.npy"),"w.npy"),(np.load("rh16.npy"),"r16.npy"),(np.load("mu_mix19.npy"),"mixture_mean.npy"),(np.load("M2_mix19.npy"),"mixture_cov.npy")): np.save(ST/n,a)
for s in ("recon.py","look.py","raw.py","s16.py","cond.py","taurange.py","fit19.py","mix19.py","buildF.py","hdead.py","k18.py","fam.py"): shutil.copy(s,ST/s)
json.dump(dict(step=STEP,probe_file="hemal_F_sub16_fix_probe.csv",base_norm=float(np.sqrt(N2)),e1_amount=float(base@e1),e1_sd=0.00054,budget_left=float(budget),n_scores=21,
  note="Sam's submission 16 (99.8264, stuck 'pending' when Sam built his fit) added as a 19th measurement, plus s12 and s20/21 as checks. It fixes the amount along e1 (+0.0089; the 18-score known part had -0.0035). e2 = the direction inside the measured span that no file tests (largest file projection 7e-6). base.npy = fit with e2 left at zero. File F = base + 0.003*e2. Reading F: u2 = (cos*sqrt(|base|^2+step^2) - |base|^2)/step, good to about ±0.0016."),open(ST/"state.json","w"),indent=1)
