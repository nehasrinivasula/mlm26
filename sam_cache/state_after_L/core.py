# Stable posterior for one prior: t ~ N(0, s2*Sig), each score c_i = d_i.t + rounding noise (sd 1e-6/sqrt(12)).
# The scale s2 is set so that the expected squared length of t is 1. Written with the SVD of Sig^(1/2) F so that
# nearly parallel file directions do not wreck the arithmetic, and the scale is the LAST upward crossing of
# E|t|^2 - 1 (smaller crossings are spurious: there the fit does not yet reproduce the scores).
import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
from scipy.optimize import brentq
from scipy.stats import norm
np.set_printoptions(linewidth=220,suppress=True)
V=np.load("Vtrain.npy"); LIVE=~SILENT; IL=np.diag(LIVE.astype(float)); SIGN=1e-6/np.sqrt(12)
Araw=A5[:TRAIN_HOURS].astype(np.float64)
def svd_of(centred):
    A=Araw-Araw.mean(0) if centred else Araw
    _,s_,dr=np.linalg.svd(A,full_matrices=False); return s_,dr
SV={c_:svd_of(c_) for c_ in (True,False)}
def make(cut,sharp,centred,fa,fd,nd):
    s_,dr=SV[centred]; al=1/(1+(cut/np.maximum(s_,1e-30))**sharp)
    Pd=V[43-nd:43].T@V[43-nd:43] if nd>0 else np.zeros((56,56))
    return dr.T@np.diag(al)@dr+1e-14*IL+fa*(IL-Pd)+fd*Pd
def sqrtm_psd(Sig):
    ev,U=np.linalg.eigh((Sig+Sig.T)/2); return (U*np.sqrt(np.clip(ev,0,None)))@U.T
GRID=np.linspace(np.log(1e-9),np.log(1e3),241)
class Post:
    def __init__(self,Sig,Sh,Fk,ck,sig=SIGN):
        A=Sh@Fk; P_,a,Wt=np.linalg.svd(A,full_matrices=False); k=a>1e-9*a[0]
        self.a=a[k]; self.cw=Wt[k]@ck; self.SP=Sh@P_[:,k]; self.M1=self.SP.T@self.SP; self.dM=np.diag(self.M1); self.trS=np.trace(Sig); self.Sig=Sig; self.sig2=sig**2
        self.resid_null=float(ck@ck-(Wt[k]@ck)@(Wt[k]@ck))      # part of the scores no vector can reproduce (redundant files)
    def f(self,ls2):
        s2=np.exp(ls2); lam=self.sig2/s2; q=self.a/(self.a**2+lam)*self.cw
        return q@self.M1@q+s2*(self.trS-(self.a**2/(self.a**2+lam))@self.dM)-1
    def stats(self,ls2):
        s2=np.exp(ls2); lam=self.sig2/s2; q=self.a/(self.a**2+lam)*self.cw; m=self.SP@q
        cov=s2*(self.Sig-(self.SP*(self.a**2/(self.a**2+lam)))@self.SP.T); return m,(cov+cov.T)/2
    def scale(self):
        v=np.array([self.f(x) for x in GRID]); up=np.where((v[:-1]<0)&(v[1:]>=0))[0]
        if len(up)==0: return None
        i=up[-1]; self.ncross=len(up); return brentq(self.f,GRID[i],GRID[i+1],xtol=1e-11)
    def solve(self):
        ls2=self.scale()
        if ls2 is None: return None
        m,cov=self.stats(ls2); return m,cov,ls2
