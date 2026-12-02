# Common loader for the decision after L: mixture components in the 22 coordinates E = [unit(p26), aK, aL, Q19],
# the grid over the two rounding intervals (file K's cosine, file L's cosine), and the chance that a candidate file
# shows at least a given score. Set RESFILE, NKG, NLG, PRUNE before exec to change the defaults.
import sys; sys.dont_write_bytecode=True
import numpy as np, pickle
from pathlib import Path
from scipy.stats import norm
from scipy.special import ndtr
np.set_printoptions(linewidth=220,suppress=True,precision=5)
P=Path("/Users/hemalnayyar/Desktop/UW Madison/Coding Projects/MLM-Fixed Poisened Well/fixing-the-poisoned-well ")
unit=lambda v: np.asarray(v,float)/np.linalg.norm(v)
_g=globals(); RESFILE=_g.get("RESFILE","resL3.pkl"); nK=_g.get("NKG",8); nL=_g.get("NLG",12); PRUNE=_g.get("PRUNE",2e-4)
FA=np.load("FA28.npy"); cA=np.load("cA28.npy"); V=np.load("Vtrain.npy"); kp28=np.load("kp28.npy"); kp27=np.load("kp27.npy")
STJ=P/"sam_cache/state_after_J"; p26=np.load(STJ/"pinned_part.npy"); aK=np.load(STJ/"axis.npy"); aL=np.load("aL.npy"); Q19=np.load("Q19.npy")
E=np.column_stack([unit(p26),aK,aL,Q19]); dK=FA[:,24]; dL=FA[:,25]; eK=E.T@dK; eL=E.T@dL; E2=np.column_stack([eK,eL]); n26=np.linalg.norm(p26)
gK=0.9999915+(np.arange(nK)+0.5)/nK*1e-6; gL=0.9999925+(np.arange(nL)+0.5)/nL*1e-6; ZZ=np.array([(a,b) for a in gK for b in gL])
res=pickle.load(open(RESFILE,"rb"))
llJ=np.array([r["ll"] for r in res]); lm=np.array([r["logmass"] for r in res]); lmK=np.array([r["logmassK"] for r in res]); FR=np.array([r["fr"] for r in res]); FAv=np.array([r["fa"] for r in res]); ND=np.array([r["nd"] for r in res]); CEN=np.array([r["cen"] for r in res]); CUT=np.array([r["cut"] for r in res]); SHP=np.array([r["sh"] for r in res])
def nrm(lw): w=np.exp(lw-lw.max()); return w/w.sum()
wJ=nrm(llJ); wKall=nrm(llJ+lmK); wLall=nrm(llJ+lm)
GROUPS={"zero-activity directions hold little":FR<=0.1,"in between":(FR>0.1)&(FR<=1.0),"zero-activity directions hold most":FR>=3.0}; TARGET=[0.4,0.2,0.4]
wKdec=wKall.copy()
for (g,sel),tg in zip(GROUPS.items(),TARGET): wKdec[sel]*=tg/wKall[sel].sum()
wLdec=wKdec*np.exp(lm-lmK); wLdec/=wLdec.sum()
keep=np.where((wLall>PRUNE)|(wLdec>PRUNE))[0]
M=np.array([res[i]["m22"] for i in keep]); C=np.array([res[i]["C22"] for i in keep]); n=len(keep)
Wraw=wLall[keep]/wLall[keep].sum(); Wdec=wLdec[keep]/wLdec[keep].sum(); FRk=FR[keep]
Hs=np.einsum("kij,jl->kil",C,E2); S2=np.einsum("il,kij,jm->klm",E2,C,E2); S2i=np.linalg.inv(S2); MU2=M@E2
DZ=ZZ[None,:,:]-MU2[:,None,:]; lq=-0.5*np.einsum("kgi,kij,kgj->kg",DZ,S2i,DZ); OM=np.exp(lq-lq.max(1,keepdims=True)); OM/=OM.sum(1,keepdims=True)
SC=np.array([99.9992,99.9993,99.9994,99.9995,99.9996]); TH=(SC-0.00005)/100
HS2=np.einsum("kil,klm->kim",Hs,S2i)                       # (n,22,2): regression of each coordinate on the two cosines
CC=C-np.einsum("kim,kjm->kij",HS2,Hs)                      # (n,22,22): covariance given the two cosines
def chances(g,W,skill=1.0,even=None,idx=None):
    """g: file vector in E coordinates (22). P(shown >= each of SC) under mixture weights W.
    skill scales the forecast's mean for the untested 19 directions; even=s2 replaces the forecast there by an even spread with that variance per direction."""
    th=TH if idx is None else TH[idx:idx+1]; gn=np.linalg.norm(g); gi=g.copy(); gi[3:]=0; go=g-gi
    if even is None:
        var=np.einsum("i,kij,j->k",g,CC,g); cm=(M@gi)[:,None]+np.einsum("km,kgm->kg",np.einsum("kim,i->km",HS2,gi),DZ)+skill*((M@go)[:,None]+np.einsum("km,kgm->kg",np.einsum("kim,i->km",HS2,go),DZ))
    else:
        var=np.einsum("i,kij,j->k",gi,CC,gi)+even*(go@go); cm=(M@gi)[:,None]+np.einsum("km,kgm->kg",np.einsum("kim,i->km",HS2,gi),DZ)
    sd=np.sqrt(np.clip(var,0,None)+(0.02e-6)**2)
    return np.einsum("k,kg,kgt->t",W/W.sum(),OM,ndtr((cm[:,:,None]-th[None,None,:]*gn)/sd[:,None,None]))
def gw(sel,W=None):
    W=Wraw if W is None else W; z=np.where(sel[keep],W,0.0); return z/z.sum()
EZ=np.einsum("kg,kgm->km",OM,DZ); PM=M+np.einsum("kim,km->ki",HS2,EZ)      # posterior mean of the truth in E coordinates, per component
def blend_mean(W): return (W/W.sum())@PM
