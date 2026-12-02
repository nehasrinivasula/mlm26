import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=220,suppress=True)
t=np.load(P/"sam_cache/state_after_F/solution_top18.npy"); L=~SILENT; NT=TRAIN_HOURS
pred,ACT=S.forward(weights,X,return_hidden=True); pred=np.asarray(pred,float).ravel(); H={k:ACT[k].astype(float) for k in ACT}; h5=H["fc5"]
A=h5[:NT][:,L]; U,s,Vt=np.linalg.svd(A,full_matrices=False); K=18
print("uncentred singular values 15..20 relative to the largest (x1e4):",np.round(s[14:20]/s[0]*1e4,3))
coef=Vt[:K]@t[L]; g=s[:K]*coef    # required projections of the target on the top-18 time patterns
print("solution's coefficients on the 18 directions:",np.round(coef,4))
yhat=U[:,:K]@g; print("implied target (its part inside the 18 time patterns) = readout of the solution: corr with A@t %.6f"%np.corrcoef(yhat,A@t[L])[0,1])
def probe(y,K=18):
    v=np.zeros(56); v[L]=Vt[:K].T@((U[:,:K].T@y)/s[:K]); return v
rain=np.asarray(feats["rain"],float); truth=np.asarray(feats["truth"],float); sum24=np.asarray(feats["sum24"],float); Xf=X.astype(float)
g26=pd.read_csv(P/"submission_26_probe.csv").set_index("id")["value"]; W6s=np.array([g26[f"pub_fc_{r}_{c}"] for r in range(56) for c in range(56)],float).reshape(56,56)
w2=dict(weights); w2["fc6.weight"]=W6s.astype(np.float32); pfix=np.asarray(S.forward(w2,X),float).ravel()
cands={"truth (observed flow)":truth,"bugged output":pred,"repaired output (Sam's matrix)":pfix,"bug minus repaired":pred-pfix,"sum24":sum24,"rain":rain,"truth - repaired":truth-pfix,"truth - bugged":truth-pred,"ones":np.ones(len(rain))}
for K_ in (1,2,3,6,12,24,48,72): cands[f"rain sum {K_}h"]=pd.Series(rain).rolling(K_,min_periods=1).sum().values
for j in range(77): cands[f"input {j}"]=Xf[:,j]
for k in ("fc6",): 
    for j in range(56):
        if H[k][:,j].std()>0: cands[f"{k} unit {j}"]=H[k][:,j]
res=sorted(((abs(unit(probe(y[:NT]))@unit(t)),n) for n,y in cands.items()),reverse=True)
print("\ncos between the solution and the top-18 least-squares readout of each candidate target (training hours):")
for c_,n in res[:14]: print("   %.6f  %s"%(c_,n))
# is the solution a least-squares readout of a combination of a few natural targets?
names=["truth (observed flow)","repaired output (Sam's matrix)","bugged output","sum24","rain","ones"]+[f"rain sum {K_}h" for K_ in (3,6,12,48,72)]
Vc=np.column_stack([probe(cands[n][:NT]) for n in names]); beta=np.linalg.lstsq(Vc,t,rcond=None)[0]; print("\nbest combination of %d natural targets: cos %.6f"%(len(names),unit(Vc@beta)@unit(t)))
