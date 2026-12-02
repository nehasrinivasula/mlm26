import sys; sys.dont_write_bytecode=True
RESFILE=sys.argv[1] if len(sys.argv)>1 else "resL3.pkl"; NKG=8; NLG=12; PRUNE=2e-4
exec(open("loadL.py").read())
from scipy.optimize import minimize
e28=E.T@kp28; Pd=V[30:43].T@V[30:43]; Q19Pd=Q19.T@Pd@Q19; miss=1-kp28@kp28
print(len(res),"priors in",RESFILE,"; kept",n,"components holding %.4f (raw) / %.4f (decision) of the weight"%(wLall[keep].sum(),wLdec[keep].sum()))
print("effective number of priors: through J %.1f ; after K %.1f ; after L %.1f"%(1/np.sum(wJ**2),1/np.sum(wKall**2),1/np.sum(wLall**2)))
o=np.argsort(-(llJ+lm)); print("top priors (log-score to J | log P(K and L intervals) | weight after L):")
for i in o[:10]:
    r=res[i]; print("  %7.2f %6.2f | cen %-5s cut %.4f sharp %2d alive-floor %.0e dead/alive %5.2f ndead %2d | old-way zK %+.2f zL %+.2f | w %.3f"%(r["ll"],r["logmass"],r["cen"],r["cut"],r["sh"],r["fa"],r["fr"],r["nd"],r["zK"],r["zL"],wLall[i]))
for nm,w in (("through J",wJ),("after K",wKall),("after L (raw)",wLall),("after L (decision)",wLdec)):
    print("group weights %-20s"%nm,{g:round(float(w[sel].sum()),3) for g,sel in GROUPS.items()})
for nm_,arr,vals in (("centred",CEN,(True,False)),("cutoff",CUT,sorted(set(CUT))),("sharpness",SHP,sorted(set(SHP))),("alive floor",FAv,sorted(set(FAv))),("dead/alive",FR,sorted(set(FR))),("ndead",ND,(13,11))):
    print("   weight after L by %-11s"%nm_,{(v if isinstance(v,(bool,np.bool_)) else float(v)):round(float(wLall[arr==v].sum()),3) for v in vals})
def second_moment(W):
    W=W/W.sum(); return np.einsum("k,kij->ij",W,CC[:,3:,3:])+np.einsum("k,ki,kj->ij",W,PM[:,3:],PM[:,3:])
views={"decision weights":Wdec,"weights from past forecasts":Wraw}
for g,sel in GROUPS.items(): views[g]=gw(sel)
D={}
for nm,W in views.items():
    S=second_moment(W); mb=blend_mean(W)[3:]; ev,U=np.linalg.eigh(S); o_=np.argsort(-ev); ev=ev[o_]; U=U[:,o_]; D[nm]=(S,mb,U,ev)
    print("\n[%s] expected squared length left %.3e (room %.3e) ; share in the 13 zero-activity directions %.2f ; guess length %.5f (zero-activity part %.5f) ; K axis %+.6f, L axis %+.6f"%(nm,np.trace(S),miss,np.trace(Q19Pd@S)/np.trace(S),np.linalg.norm(mb),np.sqrt(mb@Q19Pd@mb),blend_mean(W)[1],blend_mean(W)[2]))
    for j in range(4):
        a=U[:,j]*np.sign(mb@U[:,j] if abs(mb@U[:,j])>1e-12 else 1); pc=V@(Q19@a)
        print("   direction %d: rms %.5f ; guess %+.5f ; zero-activity share %.2f ; activity directions"%(j+1,np.sqrt(ev[j]),mb@a,a@Q19Pd@a),[(int(i)+1,round(float(pc[i]),2)) for i in np.argsort(-np.abs(pc))[:5]])
gvec=lambda v: np.concatenate([[n26],v]); v0=e28[1:].copy(); rng=np.random.default_rng(0)
def opt(W,idx,starts,extra=None):
    best=None
    for s0 in starts:
        fn=lambda u: -chances(gvec(1e-3*u),W,idx=idx)[0]
        r=minimize(fn,s0/1e-3,method="BFGS",options={"gtol":2e-4,"eps":1e-3,"maxiter":150})
        if best is None or r.fun<best.fun: best=r
    return 1e-3*best.x,-best.fun
def starts_for(nm):
    S,mb,U,ev=D[nm]; st=[]
    for L_ in (0.0009,0.0015):
        st.append(np.concatenate([v0[:2],L_*unit(mb)]))
        for j in range(2):
            for sg in (+1,-1): st.append(np.concatenate([v0[:2],sg*L_*U[:,j]]))
    return st
OPT={}
for nm,W in views.items():
    v,p=opt(W,2,starts_for(nm)); OPT[nm]=v; w=v[2:]; pc=V@(Q19@w)
    print("\nbest step for a new best under [%s]: K axis %+.6f, L axis %+.6f, new step length %.5f ; shares 1-18 %.2f, 19-30 %.2f, zero-activity %.2f ; cos with that view's guess %.2f"%(nm,v[0],v[1],np.linalg.norm(w),(pc[:18]**2).sum()/(pc@pc),(pc[18:30]**2).sum()/(pc@pc),(pc[30:]**2).sum()/(pc@pc),unit(w)@unit(D[nm][1])))
    for nm2,W2 in views.items(): p_=chances(gvec(v),W2); print("     if [%-36s] is right: >=99.9993 %.3f  >=99.9994 %.3f  >=99.9995 %.3f"%(nm2,p_[1],p_[2],p_[3]))
    p_=chances(gvec(v),W,skill=0.5); q_=chances(gvec(v),W,skill=0.0); r_=chances(gvec(v),W,even=miss/19)
    print("     same view, guess half as reliable: %.3f ; no skill: %.3f ; even spread and no skill: %.3f"%(p_[2],q_[2],r_[2]))
np.save("optM_views.npy",np.array([OPT[k] for k in views]))
print("\ncosines between the steps chosen under each view:"); A_=np.array([unit(OPT[k][2:]) for k in views]); print(np.round(A_@A_.T,2))
print("bank (pinned part alone):",{nm:round(float(chances(e28,W)[2]),3) for nm,W in views.items()})
