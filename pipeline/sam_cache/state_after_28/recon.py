import sys; sys.dont_write_bytecode=True
import numpy as np, pandas as pd
from pathlib import Path
P=Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd().parents[1]   # pipeline/
ROOT=P.parent   # repo root
sys.path.insert(0,str(ROOT))
import streamflow_model as S
np.set_printoptions(linewidth=200,suppress=True)
weights=S.load_weights(ROOT/"model"/"streamflow_model_bug.npz"); feats=S.build_features(ROOT/"data"/"train.csv",ROOT/"model"/"feature_scaler.json"); X=feats["X"]
W6_BUG=weights["fc6.weight"].astype(np.float64)
_,ACTS=S.forward(weights,X,return_hidden=True); A5=ACTS["fc5"]; TRAIN_HOURS=15388
SILENT=np.sqrt((W6_BUG**2).sum(axis=0))<1e-4
unit=lambda v: np.asarray(v,float)/np.linalg.norm(v)
score_of_cos=lambda c_: 50+100*(c_-0.5)
def read_dir(path):
    v=pd.read_csv(path).set_index("id")["value"]; return np.array([v[f"pub_dir_{k}"] for k in range(56)],float)
def known_part(D,c): return D@np.linalg.lstsq(D.T@D,c,rcond=None)[0]
def orth_basis(D,tol=1e-10):
    U,s,_=np.linalg.svd(D,full_matrices=False); return U[:,s>tol*s[0]]
def prior_cov(cutoff=0.005,sharpness=4,centred=True):
    A=A5[:TRAIN_HOURS].astype(np.float64)
    if centred: A=A-A.mean(axis=0)
    _,sizes,dirs=np.linalg.svd(A,full_matrices=False)
    allow=1/(1+(cutoff/np.maximum(sizes,1e-30))**sharpness)
    return dirs.T@np.diag(allow)@dirs+1e-12*np.diag((~SILENT).astype(float))
def soft_fit(Sig,B,shadow):
    pull=Sig@B; return pull@np.linalg.solve(B.T@pull,B.T@shadow)
def leftover(Sig,B):
    pull=Sig@B; return Sig-pull@np.linalg.solve(B.T@pull,pull.T)
def posterior(Sig,B,shadow):
    fit=soft_fit(Sig,B,shadow); room=leftover(Sig,B); out=fit-B@(B.T@fit)
    return fit,out,room,(1-shadow@shadow-out@out)/np.trace(room)
def eig_desc(M):
    ev,U=np.linalg.eigh(M); o=np.argsort(ev)[::-1]; return ev[o],U[:,o]
SUB=ROOT/"submissions"; HSUB=P/"sam_cache/submissions"
MEAS=[("s3",SUB/"submission_3_direction_only.csv",0.736234,+1),("s4",SUB/"submission_4_repair_x.csv",0.814147,+1),
   ("C1",HSUB/"hemal/C1_bugged_fc6_our_direction.csv",0.817049,-1),("P1",HSUB/"hemal/P1_bugged_fc6_probe_rows_svd.csv",0.696978,-1),
   ("s9",SUB/"submission_9_repair_tilt_agentB.csv",0.933396,+1),("s10",SUB/"submission_10_repair_tilt_x1.csv",0.978288,+1),
   ("s14",SUB/"submission_14_probe_balance.csv",0.962997,+1),("s15",SUB/"submission_15_activity_fit.csv",0.995047,+1),
   ("s17",SUB/"submission_17_fit_plus_step.csv",0.997536,+1),("s18",SUB/"submission_18_fit_plus_step.csv",0.998533,+1),
   ("s19",SUB/"submission_19_probe.csv",0.998562,+1)]
D11=np.column_stack([unit(read_dir(p)) for _,p,_,_ in MEAS]); CS11=np.array([m[2]*m[3] for m in MEAS])
SIG=prior_cov()
def probe(D,CS,step=0.01):
    """Sam's probe rule: known part turned `step` toward the top direction of expected outside mass."""
    B=orth_basis(D); sh=known_part(D,CS); fit,out,room,scale=posterior(SIG,B,sh); pc=np.linalg.norm(sh)
    ev,U=eig_desc(scale*room+np.outer(out,out)); AX=unit(U[:,0]-B@(B.T@U[:,0])); AX*=np.sign(out@AX)
    T=np.arctan(step/pc); d=np.cos(T)*unit(sh)+np.sin(T)*AX
    return dict(B=B,sh=sh,fit=fit,out=out,room=room,scale=scale,pc=pc,AX=AX,T=T,d=d,ev=ev,forecast=fit@AX,sd=np.sqrt(scale*AX@room@AX))
if __name__=="__main__":
    # sanity: rebuild sub 19 from 10 measurements
    p19=probe(D11[:,:10],CS11[:10]); d19=unit(read_dir(SUB/"submission_19_probe.csv"))
    print("rebuild of sub 19: cos with Sam's file = %.9f"%(p19["d"]@d19))
    d25=unit(read_dir(ROOT/"submissions/submission_25_probe.csv")); d26=unit(read_dir(ROOT/"submissions/submission_26_probe.csv"))
    t11=known_part(D11,CS11); B11=orth_basis(D11)
    n24=np.sqrt((np.linalg.norm(t11)/np.linalg.norm(B11.T@d25))**2-1e-4); cT25=n24/np.sqrt(n24**2+1e-4)
    n25=np.sqrt((np.linalg.norm(t11)/np.linalg.norm(B11.T@d26))**2-1e-4); cT26=n25/np.sqrt(n25**2+1e-4)
    print("implied known part before probe 25: %.6f (score %.4f); before probe 26: %.6f (score %.4f)"%(n24,score_of_cos(n24),n25,score_of_cos(n25)))
    D=D11.copy(); CS=CS11.copy(); rows=[]
    for n in range(20,25):
        pr=probe(D,CS); a=n24*(d25@pr["AX"])/cT25        # truth's amount along this probe's axis, read out of file 25
        c_n=np.cos(pr["T"])*pr["pc"]+np.sin(pr["T"])*a
        rows.append((n,pr["pc"],a,pr["forecast"],pr["sd"],score_of_cos(c_n)))
        D=np.column_stack([D,pr["AX"]]); CS=np.append(CS,a)
        print(f"probe {n}: known part before {score_of_cos(pr['pc']):.4f}; amount along its axis {a:+.5f} (forecast {pr['forecast']:+.5f} ± {pr['sd']:.5f}); implied score {score_of_cos(c_n):.4f}")
    p25=probe(D,CS); print("\nCHECK 1  rebuilt probe 25 vs Sam's file: cos = %.9f ; known part before 25: %.6f (vs %.6f implied)"%(p25["d"]@d25,p25["pc"],n24))
    a25_score=(0.999875-np.cos(p25["T"])*p25["pc"])/np.sin(p25["T"]); a25_file=n25*(d26@p25["AX"])/cT26
    print("CHECK 2  amount along probe 25's axis: from the 99.9875 score %+.5f ; read out of file 26 %+.5f"%(a25_score,a25_file))
    np.save("state24.npy",np.column_stack([D,p25["AX"]])); np.save("cs24.npy",CS); np.save("ax25.npy",p25["AX"])
    for label,a25 in [("score",a25_score),("file",a25_file)]:
        D2=np.column_stack([D,p25["AX"]]); CS2=np.append(CS,a25); p26=probe(D2,CS2)
        a26=(0.999923-np.cos(p26["T"])*p26["pc"])/np.sin(p26["T"])
        print(f"CHECK 3 [{label}] rebuilt probe 26 vs Sam's file: cos = {p26['d']@d26:.9f}; known before 26 {p26['pc']:.6f} (implied {n25:.6f}); amount along axis 26 from score: {a26:+.5f} (forecast {p26['forecast']:+.5f} ± {p26['sd']:.5f})")
