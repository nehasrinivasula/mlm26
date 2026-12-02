import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=250,suppress=True,precision=5)
kp=np.load("kp27.npy"); B=np.load("B23.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); L=~SILENT; IL=np.diag(L.astype(float)); u=np.load("u_rows.npy")
ROWS=[4,20,30,32,35,41,43,48,50]; wout=weights["out.weight"].astype(np.float64).ravel(); b6=weights["fc6.bias"].astype(np.float64)
TA=[1,9,17,24,28,29,40,49,51,55]; TB=[5,8,10,23,33,34,42,45,54]; TC=[2,6,11,19,27,37,46,47,52]; TD=[21]
Pout=IL-B@B.T; ev,U=np.linalg.eigh(Pout); Q=U[:,ev>0.5]; room=np.sqrt(1-kp@kp); owP=wout[ROWS]
r_bug=W6_BUG.T@wout; print("total readout vector W6_bug^T out_w: norm %.5f ; cos with pinned direction %.5f ; unreached part norm %.6f ; expected if rule R1 held: room*(u.ow_P) = %.6f"%(np.linalg.norm(r_bug),unit(r_bug)@unit(kp),np.linalg.norm(Q.T@r_bug),room*(u@owP)))
for nm,T in (("A (always on, out_w<0)",TA),("B (69% on, out_w<0)",TB),("C (rarely on, out_w>0)",TC),("D (row 21)",TD),("poisoned",ROWS)):
    W=W6_BUG[T]; s=W.T@wout[T]; print("type %-24s: coherent sum sum_r out_w[r] W[r]: norm %.5f ; unreached part %.6f ; in-span part %.5f"%(nm,np.linalg.norm(s),np.linalg.norm(Q.T@s),np.linalg.norm(B.T@s)))
    if len(T)>1:
        WQ=W@Q; n_=unit(wout[T]); Us,ss,Vs=np.linalg.svd(WQ,full_matrices=False); print("       block in the unreached subspace: singular values",ss," ; size of the out_w-coherent component |n^T W Q| = %.5f ; rms of other components %.5f"%(np.linalg.norm(n_@WQ),np.sqrt(max(0,(ss**2).sum()-np.linalg.norm(n_@WQ)**2)/(len(T)-1))))
# candidate for the missing part under R1
cand=Q@(Q.T@r_bug)/(u@owP); print("\nR1 candidate for the missing part: norm %.5f (room %.5f)"%(np.linalg.norm(cand),room))
# compare unreached readout pieces
sc=W6_BUG[[r for r in range(56) if r not in ROWS]].T@wout[[r for r in range(56) if r not in ROWS]]; sp=W6_BUG[ROWS].T@owP
print("unreached part of the clean rows' readout: %.6f ; of the poisoned rows' readout: %.6f ; cos between them %.4f"%(np.linalg.norm(Q.T@sc),np.linalg.norm(Q.T@sp),unit(Q.T@sc)@unit(Q.T@sp)))
# in-span check of R1-like rule: where is r_bug - (u.ow_P) t ?  (that is the clean readout, known in-span)
rc_in=B.T@r_bug-(u@owP)*(B.T@kp); print("in-span part of the implied clean readout: norm %.5f ; by activity direction (first 30):"%np.linalg.norm(rc_in)); rc=B@rc_in
print(np.round(V[:30]@rc,5))
print("in-span part of the bugged readout by activity direction:"); print(np.round(V[:30]@(B@(B.T@r_bug)),5))
print("(u.ow_P)*pinned by activity direction:"); print(np.round((u@owP)*(V[:30]@kp),5))
