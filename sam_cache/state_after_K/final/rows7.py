import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=250,suppress=True,precision=4)
kp=np.load("kp27.npy"); B=np.load("B23.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); L=~SILENT; IL=np.diag(L.astype(float)); u=np.load("u_rows.npy")
ROWS=[4,20,30,32,35,41,43,48,50]; wout=weights["out.weight"].astype(np.float64).ravel()
TA=[1,9,17,24,28,29,40,49,51,55]; TB=[5,8,10,23,33,34,42,45,54]; TC=[2,6,11,19,27,37,46,47,52]; TD=[21]
Pout=IL-B@B.T; ev,U=np.linalg.eigh(Pout); Q=U[:,ev>0.5]; room=np.sqrt(1-kp@kp)
Y=W6_BUG[ROWS]; Uy,sy,Vy=np.linalg.svd(Y,full_matrices=False); n=Uy[:,0]*np.sign(Uy[:,0]@u); m=Y.T@n; gam=u@n
ct=m/gam-kp     # coherent clean content of the poisoned family: in-span part exact (given gam), out-of-span part = 0 here (true one is -e)
print("gamma = u.n = %.4f ; |m/gam| = %.4f ; |c~ (in-span)| = %.4f ; check out-of-span of m: %.2e"%(gam,np.linalg.norm(m/gam),np.linalg.norm(ct),np.linalg.norm(Q.T@m)))
fam={"A":W6_BUG[TA].T@unit(wout[TA]),"B":W6_BUG[TB].T@unit(wout[TB]),"C":W6_BUG[TC].T@unit(wout[TC]),"D":W6_BUG[21]/abs(wout[21])*1.0,"P":ct}
for nm in "ABCD": fam[nm]=fam[nm]/ (np.linalg.norm(wout[{"A":TA,"B":TB,"C":TC,"D":TD}[nm]]) if nm!="D" else 1.0)   # per unit of out_w, like c~
names=list(fam); Pw=V[18:43].T@V[18:43]; Pd=V[30:43].T@V[30:43]; Pwi=B@B.T@Pw   # weak part, dead part
def show(title,proj):
    X_=np.array([proj@fam[k] for k in names]); nr=np.linalg.norm(X_,axis=1); print(title); print("   norms:",dict(zip(names,np.round(nr,4)))); print("   cosines:"); print(np.round((X_/nr[:,None])@(X_/nr[:,None]).T,3))
print("family directions per unit out_w (h = sum_r n_r W[r] / |out_w|): full norms:",{k:round(float(np.linalg.norm(v)),4) for k,v in fam.items()})
show("full space",np.eye(56)); show("weak activity directions 19..43",Pw); show("dead activity directions 31..43",Pd); show("unreached subspace Q (P's entry is zero by construction)",Q@Q.T)
show("in-span part of the weak directions",B@B.T@Pw)
# in-span weak directions: eigenvectors of P_B P_w P_B with eigenvalue near 1
M=B.T@Pw@B; evm,Um=np.linalg.eigh(M); print("\neigenvalues of the weak-subspace share of in-span directions:",np.round(evm[::-1],3))
Bw=B@Um[:,evm>0.5]; print("in-span directions that are mostly weak:",Bw.shape[1])
Xr=np.column_stack([Bw.T@fam[k] for k in "ABCD"]); yv=Bw.T@ct; print("c~ along those directions:",yv); print("families along those directions (columns A,B,C,D):"); print(Xr)
co,res,rk,sv=np.linalg.lstsq(Xr,yv,rcond=None); print("least-squares coefficients:",co," ; residual norm %.5f of %.5f"%(np.linalg.norm(Xr@co-yv),np.linalg.norm(yv)))
