import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
import json, shutil
from scipy.stats import norm
np.set_printoptions(linewidth=220,suppress=True,precision=5)
OUT=P/"submissions/round4"; ST=P/"sam_cache/state_after_K"; FIN=ST/"final"; FIN.mkdir(exist_ok=True)
STJ=P/"sam_cache/state_after_J"; p26=np.load(STJ/"pinned_part.npy"); aK=np.load(STJ/"axis.npy"); N26=p26@p26; s=0.002
kp=np.load("kp27.npy"); B=np.load("B23.npy"); Vt=np.load("Vtrain.npy"); Q=np.load("Q20.npy"); wk=np.load("comp_w.npy"); w2=np.load("comp_w_decision.npy"); MQ=np.load("comp_m.npy"); CQ=np.load("comp_C.npy"); fr=np.load("comp_fr.npy")
we=np.load("w3_esteps.npy"); wp=np.load("w3_p93.npy")
xh0=kp@aK; xof=lambda c_: (c_*np.sqrt(N26+s*s)-N26)/s; xlo,xhi=xof(0.9999915),xof(0.9999925); xs=np.linspace(xlo,xhi,81); xs=(xs[1:]+xs[:-1])/2; om=norm.pdf(xs,0.00073,0.00113); om/=om.sum()
SC=np.array([99.9989,99.9990,99.9991,99.9992,99.9993,99.9994,99.9995,99.9996]); TH=(SC-0.00005)/100; BLUR=0.05e-6
def probs(w,ww,skill=1.0):
    den=np.sqrt(N26+xh0*xh0+w@w); mu=skill*(MQ@w); sd=np.sqrt(np.einsum("i,kij,j->k",w,CQ,w)+BLUR**2)
    num=N26+xh0*xs[None,:,None]+mu[:,None,None]-TH[None,None,:]*den; return np.einsum("k,i,kij->j",ww,om,norm.cdf(num/sd[:,None,None]))
G={"zero-activity directions hold little":fr<=0.1,"in between":(fr>0.1)&(fr<=1.0),"zero-activity directions hold most":fr>=3.0}
def gw(sel): z=np.where(sel,wk,0.0); return z/z.sum()
def table(w,title):
    print("\n"+title+" (step length %.5f)"%np.linalg.norm(w)); print("   chance of showing at least:            "+"  ".join("%.4f"%s_ for s_ in SC[3:8]))
    rows=[("decision weights",probs(w,w2)),("weights from past forecasts",probs(w,wk))]+[(g,probs(w,gw(sel))) for g,sel in G.items()]+[("guess half as reliable",probs(w,w2,0.5)),("guess has no skill",probs(w,w2,0.0))]
    for nm,p_ in rows: print("   %-38s"%nm+"  ".join("%7.3f"%v for v in p_[3:8])+"   | expected steps %.3f"%p_[4:].sum())
    f=rows[0][1]; print("   chance of each displayed score (decision weights): "+" | ".join("%.4f: %.3f"%(SC[j],f[j]-(f[j+1] if j+1<len(f) else 0)) for j in range(0,8)))
    return rows
w_main=0.0008*unit(we); w_safe=wp.copy()
r_bank=table(np.zeros(20),"bank file (pinned part alone)"); r_main=table(w_main,"MAIN"); r_safe=table(w_safe,"SMALL STEP alternative")
rng=np.random.default_rng(3); n_=400000; kk=rng.choice(len(w2),n_,p=w2/w2.sum()); xx=rng.choice(xs,n_,p=om)+rng.uniform(-0.5,0.5,n_)*(xs[1]-xs[0])
evs,Evs=np.linalg.eigh(CQ); Lch=Evs*np.sqrt(np.clip(evs,0,None))[:,None,:]; ee=MQ[kk]+np.einsum("nij,nj->ni",Lch[kk],rng.standard_normal((n_,20)))
cosv=(N26+xh0*xx+ee@w_main)/np.sqrt(N26+xh0**2+w_main@w_main); shown=np.round(100*cosv,4)
print("\nsimulation check (main file): P(>=99.9993) %.3f  P(>=99.9994) %.3f ; formula %.3f %.3f"%((shown>=99.99929).mean(),(shown>=99.99939).mean(),r_main[0][1][4],r_main[0][1][5]))
a=Q@unit(we); pc=Vt@a
print("main step direction: share on activity directions 1-18: %.2f ; 19-30: %.2f ; zero-activity 31-43: %.2f ; top:"%((pc[:18]**2).sum(),(pc[18:30]**2).sum(),(pc[30:]**2).sum()),[(int(i)+1,round(float(pc[i]**2),3)) for i in np.argsort(-np.abs(pc))[:10]])
print("   overlap with a pinned direction %.1e ; on silent units %.1e ; cos between main and small step directions %.3f"%(np.abs(B.T@a).max(),np.abs(a[SILENT]).max(),unit(we)@unit(wp)))
src=P/"submission_26_probe.csv"; basecsv=pd.read_csv(src,dtype={"value":str}); ref=pd.read_csv(src)
def write(dv,name):
    df=basecsv.copy()
    for k in range(56):
        for pre in ("pub","prv"): df.loc[df["id"]==f"{pre}_dir_{k}","value"]=repr(float(dv[k]))
    df.to_csv(OUT/name,index=False); gg=pd.read_csv(OUT/name)
    assert list(gg.columns)==list(ref.columns) and len(gg)==6384 and (gg["id"]==ref["id"]).all() and (gg["writeup_url"]==ref["writeup_url"]).all()
    mm=gg["id"].str.contains("_fc_"); assert np.array_equal(gg.loc[mm,"value"].values,ref.loc[mm,"value"].values)
    v=gg.set_index("id")["value"]; x=np.array([v[f"pub_dir_{k}"] for k in range(56)]); y=np.array([v[f"prv_dir_{k}"] for k in range(56)])
    assert np.array_equal(x,y) and abs(np.linalg.norm(x)-1)<1e-12; print(name,"written and validated (6384 rows, matrix identical to submission 26); largest entry on a silent unit %.1e"%np.abs(x[SILENT]).max()); return x
dM=write(unit(kp+Q@w_main),"hemal_L_final_best_guess.csv"); dS=write(unit(kp+Q@w_safe),"hemal_L_final_small_step.csv")
bank=unit(read_dir(OUT/"hemal_bank_after_K.csv")); FA=np.load("FA27.npy")
print("cos(main, bank) = %.9f ; cos(small step, bank) = %.9f ; cos(main, K file) = %.9f ; main file against the 27 known scores: it is a new direction, so no score to compare"%(dM@bank,dS@bank,dM@FA[:,24]))
print("check: main file = unit(pinned + step): direction.pinned = %.9f (expected %.9f)"%(dM@unit(kp),np.sqrt(kp@kp)/np.sqrt(kp@kp+w_main@w_main)))
for nm,arr in (("Q20.npy",Q),("comp_w.npy",wk),("comp_w_decision.npy",w2),("comp_m.npy",MQ),("comp_C.npy",CQ),("comp_fr.npy",fr),("step_main.npy",w_main),("step_small.npy",w_safe),("u_rows.npy",np.load("u_rows.npy")),("axis_main_56.npy",Q@unit(we))): np.save(FIN/nm,arr)
for old in ("mean_guess.npy",):
    if (FIN/old).exists(): (FIN/old).unlink()
for sname in ("rows1.py","rows2.py","rows3.py","rows4.py","rows5.py","rows6.py","rows7.py","units1.py","mixK3.py","mixK4.py","comps.py","subblend.py","feasK3.py","decide.py","decide2.py","decide3.py","skill.py","skill2.py","buildLfinal.py","buildLfinal2.py","recon.py"): shutil.copy(sname,FIN/sname)
f=r_main[0][1]; fs=r_safe[0][1]
json.dump(dict(main_file="hemal_L_final_best_guess.csv",small_step_file="hemal_L_final_small_step.csv",main_step_length=float(np.linalg.norm(w_main)),small_step_length=float(np.linalg.norm(w_safe)),pinned_norm2=float(kp@kp),
   chances_main={"%.4f"%SC[j]:float(f[j]) for j in range(3,8)},chances_small={"%.4f"%SC[j]:float(fs[j]) for j in range(3,8)},chance_bank_9993=float(r_bank[0][1][4]),
   note="2026-12-01: user said L is most likely the last upload and the leaderboard keeps the best score. Final file = pinned part (27 scores) + step along the blend's guess for the untested part, sized for the best expected displayed score (decide3.py), with the three prior groups (dead floor light / middle / heavy) weighted 0.4/0.2/0.4 because they disagree on the sign of the zero-activity part. To read its score: amount along axis_main_56.npy = (cos*sqrt(N+L^2) - N)/L with N = pinned_norm2 and L = main_step_length."),open(FIN/"final.json","w"),indent=1)
print("saved to",FIN)
