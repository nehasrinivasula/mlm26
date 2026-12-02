import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
V=np.load("Vtrain.npy"); kp=np.load("kp28.npy"); B=np.load("B24.npy"); Q19=np.load("Q19.npy"); sz=np.load("sz.npy"); miss=1-kp@kp
Ps=B@B.T
for nm,lo,hi in (("strong 1-18",0,18),("weak 19-30",18,30),("zero-activity 31-43",30,43)):
    Z=V[lo:hi]; PZ=Z.T@Z; worth=np.trace(PZ@Ps); amt_in=kp@PZ@kp
    # energy of the pinned part inside this group, per reached dimension
    print("%-20s dims %2d ; reached worth %5.2f ; unreached worth %5.2f ; pinned squared amount there %.3e -> rms per reached dim %.5f"%(nm,hi-lo,worth,hi-lo-worth,amt_in,np.sqrt(amt_in/max(worth,1e-9))))
print("room left: %.5f in 19 dims (%.5f each if even)"%(np.sqrt(miss),np.sqrt(miss/19)))
# The reached part of the zero-activity subspace: principal directions of Ps restricted to Z
Z=V[30:43]; G=Z@Ps@Z.T; ev,U=np.linalg.eigh(G); o=np.argsort(-ev)
print("zero-activity subspace: how far each of its 13 principal directions is reached (1 = fully pinned):",np.round(ev[o],3))
for j in o[:4]:
    z=Z.T@U[:,j]; zin=Ps@z; print("   direction reached %.3f: pinned amount along it %+.6f ; along its reached part (unit) %+.6f"%(ev[j],kp@z,kp@zin/np.linalg.norm(zin)))
# H0: the truth has nothing in the zero-activity subspace. Then the unreached part r (in Q19) must cancel the pinned part's content there.
for nd in (13,11):
    Z=V[43-nd:43]; A=Z@Q19; b=-Z@kp; r_,res_,rk,sv=np.linalg.lstsq(A,b,rcond=1e-9); rr=Q19@r_
    print("H0 with %d zero-activity directions: pinned content there %.5f ; smallest unreached part that cancels it: length %.5f (room %.5f) ; leftover it cannot cancel %.2e ; singular values of the map %s"%(nd,np.linalg.norm(Z@kp),np.linalg.norm(r_),np.sqrt(miss),np.linalg.norm(A@r_-b),np.round(sv,3)))
# always-on block: pinned entries vs activation scale
A=A5[:TRAIN_HOURS].astype(np.float64); on=np.where((A>0).mean(0)>0.9999)[0]; a=np.sqrt((A[:,on]**2).mean(0)); p=kp[on]; ratio=p/a
al=unit(a); par=(p@al); perp=p-par*al
print("always-on units:",on.tolist()); print("   pinned block: length %.5f ; along the activation-scale vector %.5f ; at right angles to it %.5f ; ratio entry/scale min %.4f max %.4f"%(np.linalg.norm(p),par,np.linalg.norm(perp),ratio.min(),ratio.max()))
