import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=250,suppress=True,precision=5)
kp=np.load("kp28.npy"); B=np.load("B24.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); u=np.load("u_rows.npy"); Q19=np.load("Q19.npy")
ROWS=[4,20,30,32,35,41,43,48,50]; wout=weights["out.weight"].astype(np.float64).ravel()
TA=[1,9,17,24,28,29,40,49,51,55]; TB=[5,8,10,23,33,34,42,45,54]; TC=[2,6,11,19,27,37,46,47,52]; TD=[21]
ZERO=[r for r in range(56) if r not in ROWS+TA+TB+TC+TD]
print("row norms of the 'zero' clean rows: max %.2e"%np.linalg.norm(W6_BUG[ZERO],axis=1).max())
Ps=B@B.T
print("\nactivity direction | rel size | outside-span share | rms of row content: family A | B | C | D(row 21) | poisoned | poisoned content along unit(u) | poisoned content at right angles to u (rms)")
un=unit(u)
for i in range(18,43):
    v=V[i]; Y=W6_BUG[ROWS]@v; par=un@Y; perp=np.sqrt(max(0,(Y@Y-par*par)/8))
    print("  %2d  %.1e  %.2f | %.6f %.6f %.6f %.6f | %.6f | %+.6f | %.6f"%(i+1,sz[i]/sz[0],1-v@Ps@v,np.sqrt(((W6_BUG[TA]@v)**2).mean()),np.sqrt(((W6_BUG[TB]@v)**2).mean()),np.sqrt(((W6_BUG[TC]@v)**2).mean()),abs(W6_BUG[21]@v),np.sqrt((Y**2).mean()),par,perp))
Z=V[30:43]
for nm,T in (("A",TA),("B",TB),("C",TC),("poisoned",ROWS)):
    Wz=W6_BUG[T]@Z.T; s=np.linalg.svd(Wz,compute_uv=False); n_=unit(wout[T]); coh=n_@Wz
    print("family %-8s block on the 13 zero-activity directions: Frobenius %.5f ; singular values %s ; out.weight-coherent part %.5f"%(nm,np.linalg.norm(Wz),np.round(s[:6],5),np.linalg.norm(coh)))
W_=W6_BUG[21]@Z.T; print("row 21 on the zero-activity directions: norm %.5f"%np.linalg.norm(W_))
for nm,T in (("A",TA),("B",TB),("C",TC),("poisoned",ROWS)):
    Wf=W6_BUG[T]; print("family %-8s row norms: %s ; share of each row's squared norm in the zero-activity directions: %s"%(nm,np.round(np.linalg.norm(Wf,axis=1),3),np.round(((Wf@Z.T)**2).sum(1)/(Wf**2).sum(1),5)))
