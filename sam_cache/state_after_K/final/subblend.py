import sys; sys.dont_write_bytecode=True
src=open("mixK3.py").read().split("res.sort(key=lambda r:-r[\"ll\"])")[0]
exec(src)
from scipy.stats import norm
res.sort(key=lambda r:-r["ll"]); w=np.array([r["ll"] for r in res]); w=np.exp(w-w.max()); w/=w.sum()
Q=np.load("Q20.npy"); keep=[i for i in range(len(res)) if w[i]>1e-4]; wk=w[keep]/w[keep].sum(); fr=np.array([res[i]["fr"] for i in keep]); fa=np.array([res[i]["fa"] for i in keep])
MQ=np.array([Q.T@res[i]["mu"] for i in keep]); CQ=np.array([Q.T@res[i]["cov"]@Q for i in keep]); assert np.allclose(MQ,np.load("comp_m.npy"))
np.save("comp_fr.npy",fr); np.save("comp_fa.npy",fa)
P_=Path("/Users/hemalnayyar/Desktop/UW Madison/Coding Projects/MLM-Fixed Poisened Well/fixing-the-poisoned-well ") if False else P
STJ=P/"sam_cache/state_after_J"; p26=np.load(STJ/"pinned_part.npy"); aK=np.load(STJ/"axis.npy"); N26=p26@p26; s=0.002; xh0=kp@aK
xof=lambda c_: (c_*np.sqrt(N26+s*s)-N26)/s; xlo,xhi=xof(0.9999915),xof(0.9999925); xs=np.linspace(xlo,xhi,81); xs=(xs[1:]+xs[:-1])/2; om=norm.pdf(xs,0.00073,0.00113); om/=om.sum()
TH=0.9999925+1e-6*np.arange(0,4); BLUR=0.05e-6
def probs(wv,sel):
    ww=wk[sel]/wk[sel].sum(); den=np.sqrt(N26+xh0*xh0+wv@wv); mu=MQ[sel]@wv; sd=np.sqrt(np.einsum("i,kij,j->k",wv,CQ[sel],wv)+BLUR**2)
    num=N26+xh0*xs[None,:,None]+mu[:,None,None]-TH[None,None,:]*den; return np.einsum("k,i,kij->j",ww,om,norm.cdf(num/sd[:,None,None]))
groups={"all":np.ones(len(fr),bool),"dead floor <= 0.1 x alive":fr<=0.1,"dead 0.3 to 1 x alive":(fr>0.1)&(fr<=1.0),"dead >= 3 x alive":fr>=3.0}
Pd=V[30:43].T@V[30:43]; QPd=Q.T@Pd@Q
gm={}
for g,sel in groups.items():
    ww=wk[sel]/wk[sel].sum(); m=ww@MQ[sel]; gm[g]=m; print("%-28s weight %.3f ; mean guess length %.5f ; its dead part %.5f, other part %.5f"%(g,wk[sel].sum(),np.linalg.norm(m),np.sqrt(m@QPd@m),np.sqrt(max(0,m@m-m@QPd@m))))
print("cosines between the groups' mean guesses:"); G=np.array([unit(gm[g]) for g in groups]); print(np.round(G@G.T,3))
wm=np.load("w_esteps.npy"); wm=0.0009*wm/np.linalg.norm(wm); wsm=np.load("w_p93.npy"); wsm=0.00025*wsm/np.linalg.norm(wsm)
al=np.eye(20)-QPd; ev,U=np.linalg.eigh(QPd)
def alive_part(v): return v-QPd@v
cands={"main (0.0009)":wm,"small (0.00025)":wsm,"main, alive part only":alive_part(wm),"main alive part rescaled to 0.0009":0.0009*unit(alive_part(wm)),"small, alive part only":alive_part(wsm),"mid (0.0006 along mean)":0.0006*unit(gm["all"])}
print("\nP(>=99.9993), P(>=99.9994), P(>=99.9995) and expected steps, by step and by which priors are believed:")
for cn,wv in cands.items():
    print("  %-36s (length %.5f, dead share %.2f)"%(cn,np.linalg.norm(wv),(wv@QPd@wv)/(wv@wv)))
    for g,sel in groups.items(): pr=probs(wv,sel); print("       %-28s %.3f %.3f %.3f | %.3f"%(g,pr[0],pr[1],pr[2],pr.sum()))
