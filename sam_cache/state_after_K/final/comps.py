# recompute the two-floor blend and save every component's posterior for the untested subspace
import sys; sys.dont_write_bytecode=True
src=open("mixK3.py").read().split("res.sort(key=lambda r:-r[\"ll\"])")[0]
exec(src)
res.sort(key=lambda r:-r["ll"]); w=np.array([r["ll"] for r in res]); w=np.exp(w-w.max()); w/=w.sum()
ev_,U_=np.linalg.eigh(Pout); Q=U_[:,ev_>0.5]
keep=[i for i in range(len(res)) if w[i]>1e-4]; wk=w[keep]/w[keep].sum()
MQ=np.array([Q.T@res[i]["mu"] for i in keep]); CQ=np.array([Q.T@res[i]["cov"]@Q for i in keep]); MB=np.array([B.T@res[i]["mu"] for i in keep])
np.save("Q20.npy",Q); np.save("comp_w.npy",wk); np.save("comp_m.npy",MQ); np.save("comp_C.npy",CQ); np.save("comp_mB.npy",MB)
print("kept",len(keep),"components; weight kept %.4f"%w[keep].sum())
print("in-span means: largest difference from the pinned part across components: %.2e"%np.abs(MB-(B.T@kp)[None,:]).max())
mbar=wk@MQ; print("|mean guess| %.5f ; rms length of a component's guess %.5f"%(np.linalg.norm(mbar),np.sqrt(wk@(MQ**2).sum(1))))
tr=np.array([np.trace(C_) for C_ in CQ]); print("expected squared length of the missing part (mean^2 + trace): %.3e vs room^2 %.3e"%(wk@((MQ**2).sum(1)+tr),miss))
