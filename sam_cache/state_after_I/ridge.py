import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=220,suppress=True,precision=4)
kp=np.load("kp25.npy"); t=unit(kp); N=TRAIN_HOURS; B=np.load("B21.npy"); L=~SILENT
ROWS=[4,20,30,32,35,41,43,48,50]; CLEAN=[r for r in range(56) if r not in ROWS]; wout=weights["out.weight"].astype(np.float64).ravel(); b6=weights["fc6.bias"].astype(np.float64); bo=float(np.asarray(weights["out.bias"]).ravel()[0])
A=A5.astype(np.float64); z=A@t
# weight-based readout directions
q_all=W6_BUG.T@wout; q_clean=W6_BUG[CLEAN].T@wout[CLEAN]; q_rows=W6_BUG[ROWS].T@wout[ROWS]
print("cos(t, sum over ALL rows of out.weight*row) = %.5f ; clean rows only = %.5f ; poisoned rows only = %.5f"%(unit(q_all)@t,unit(q_clean)@t,unit(q_rows)@t))
print("largest |cos(t, single clean row)| = %.4f"%max(abs(unit(W6_BUG[r])@t) for r in CLEAN if np.linalg.norm(W6_BUG[r])>1e-6))
# clean model estimate: remove alpha*wout*t on the 9 rows ; pick alpha by the regression of rows on t beyond the clean trend
pre_bug=A@W6_BUG.T+b6; h_bug=np.maximum(pre_bug,0); out_bug=h_bug@wout+bo
def clean_out(alpha):
    W=W6_BUG.copy(); W[ROWS]-=alpha*np.outer(wout[ROWS],t); pre=A@W.T+b6; h=np.maximum(pre,0); return h@wout+bo,pre,h
cands={"model output (bugged)":out_bug,"streamflow (truth)":np.asarray(feats["truth"],float),"rain":np.asarray(feats["rain"],float),"sum24":np.asarray(feats["sum24"],float),"et":np.asarray(feats["et"],float)}
for al in (1.0,1.2,1.4,1.56):
    oc,pre,h=clean_out(al); cands["clean output, alpha=%.2f"%al]=oc; cands["bias (bug-clean), alpha=%.2f"%al]=out_bug-oc
oc,pre,h=clean_out(1.2)
for r in range(56):
    if h[:N].std()>0 and h[:N,r].std()>1e-9: cands["fc6 unit %d (clean, post-ReLU)"%r]=h[:,r]; cands["fc6 unit %d pre-activation"%r]=pre[:,r]
for i in range(77): cands["input %d"%i]=X[:,i].astype(np.float64)
for name in ("fc1","fc2","fc3","fc4"):
    H=ACTS[name].astype(np.float64)
    for k in range(H.shape[1]):
        if H[:N,k].std()>1e-9: cands["%s unit %d"%(name,k)]=H[:,k]
lams=np.logspace(-12,2,113)
def best(y,centred):
    a=A[:N]; yy=y[:N].astype(np.float64)
    if centred: a=a-a.mean(0); yy=yy-yy.mean()
    U,s,Vt=np.linalg.svd(a,full_matrices=False); g=U.T@yy; s2=s*s; bestc=(0,0)
    for lam in lams*s2[0]:
        v=Vt.T@(s/(s2+lam)*g); c=abs(unit(v)@t)
        if c>bestc[0]: bestc=(c,lam/s2[0])
    return bestc
rows=[]
for name,y in cands.items():
    for cen in (False,True):
        c,lam=best(y,cen); rows.append((c,name,cen,lam))
rows.sort(reverse=True)
print("\nbest cos(ridge readout of a candidate signal from fc5 activity, pinned direction) over the ridge strength:")
for c,name,cen,lam in rows[:25]: print("   %.6f  %-40s %s  ridge/top^2 = %.1e"%(c,name,"centred" if cen else "uncentred",lam))
