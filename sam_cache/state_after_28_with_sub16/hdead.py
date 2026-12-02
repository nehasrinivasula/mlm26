import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=220,suppress=True)
F=np.load("F18.npy"); c=np.load("c18.npy"); E=np.load("E4.npy"); ce=np.load("ce4.npy"); L=~SILENT
D=np.load("D18.npy"); CS=np.load("CS18.npy"); kp=known_part(D,CS)
# all 21 distinct equations (18 raw + s12, s16, s20)
FA=np.column_stack([F,E[:,[0,1,2]]]); cA=np.append(c,ce[[0,1,2]])
_,ACT=S.forward(weights,X,return_hidden=True); h5=ACT["fc5"].astype(float)
R=[4,20,30,32,35,41,43,48,50]; WR=W6_BUG[R]*L
def pcs(hours,centre):
    A=h5[hours][:,L]; 
    if centre: A=A-A.mean(0)
    _,s,Vt=np.linalg.svd(A,full_matrices=False); V=np.zeros((Vt.shape[0],56)); V[:,L]=Vt; return s,V
def weights_est(V):
    Vb=V[[9,10,11]]; cb=Vb@kp; uj=(WR@Vb.T)@cb/(cb@cb); return WR.T@uj/(uj@uj)
def test(V,K,dead):
    """truth = sum_{i<K} x_i V_i + dead ; fit x to all equations; report rms residual (in 1e-6) and |t|"""
    A=FA.T@V[:K].T; rhs=cA-FA.T@dead; x,res,rk,sv=np.linalg.lstsq(A,rhs,rcond=None); r=A@x-rhs; t=V[:K].T@x+dead
    return np.sqrt(np.mean(r**2))*1e6,np.abs(r).max()*1e6,np.linalg.norm(t),t
for bn,(hours,cen) in {"centred first15388":(np.arange(TRAIN_HOURS),True),"uncentred first15388":(np.arange(TRAIN_HOURS),False),"centred all":(np.arange(len(h5)),True),"uncentred all":(np.arange(len(h5)),False)}.items():
    s,V=pcs(hours,cen); vh=weights_est(V) if cen and len(hours)==TRAIN_HOURS else None
    print("==",bn)
    for K in range(12,21):
        r0=test(V,K,np.zeros(56)); line=f"  K={K:2d} (size of first excluded PC {s[K]:.4f}): truth inside top-K: rms resid {r0[0]:9.2f}e-6 max {r0[1]:9.2f}e-6 |t| {r0[2]:.6f}"
        if vh is not None:
            dead=V[K:].T@(V[K:]@vh); r1=test(V,K,dead); line+=f"   || + weights in the rest: rms {r1[0]:9.2f}e-6 max {r1[1]:9.2f}e-6 |t| {r1[2]:.6f} (|dead part| {np.linalg.norm(dead):.4f})"
        print(line)
