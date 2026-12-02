# Monte Carlo check of the chance formula: sample the truth from single components, keep the draws whose K and L files
# would have shown 99.9992 and 99.9993, and count how often a candidate file shows at least each score.
import sys; sys.dont_write_bytecode=True
RESFILE="resL2.pkl"; NKG=16; NLG=24; PRUNE=2e-4
exec(open("loadL.py").read())
rng=np.random.default_rng(5); e28=E.T@kp28
cands={"bank (pinned part)":e28}
w=np.zeros(19); w[0]=0.001; cands["pinned + 0.001 along untested direction 1"]=np.concatenate([e28[:3],w])
w=0.0012*unit(rng.standard_normal(19)); cands["pinned + 0.0012 random"]=np.concatenate([e28[:3],w])
top=np.argsort(-Wdec)[:6]
for nm,g in cands.items():
    print(nm)
    for k in top:
        ev,U=np.linalg.eigh(C[k]); Lh=U*np.sqrt(np.clip(ev,0,None)); acc=[]; tot=0
        while sum(len(a) for a in acc)<60000 and tot<4e7:
            t=M[k]+rng.standard_normal((400000,22))@Lh.T; zK=t@eK; zL=t@eL; ok=(zK>=0.9999915)&(zK<0.9999925)&(zL>=0.9999925)&(zL<0.9999935); acc.append(t[ok]@g/np.linalg.norm(g)); tot+=400000
        cs=np.concatenate(acc); onehot=np.zeros(n); onehot[k]=1
        print("   component %4d (weight %.3f, accepted %.1f%% of draws): simulated %s ; formula %s"%(k,Wdec[k],100*len(cs)/tot,np.round([(cs>=t_).mean() for t_ in TH],3),np.round(chances(g,onehot),3)))
