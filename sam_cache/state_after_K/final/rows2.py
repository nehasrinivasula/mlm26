import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=250,suppress=True,precision=4)
kp=np.load("kp27.npy"); B=np.load("B23.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); L=~SILENT; IL=np.diag(L.astype(float))
ROWS=[4,20,30,32,35,41,43,48,50]; CLEAN=[r for r in range(56) if r not in ROWS]
wout=weights["out.weight"].astype(np.float64).ravel()
Wc=W6_BUG[CLEAN]; Y=W6_BUG[ROWS]; t=V@kp   # pinned amounts per activity direction
print("ratio vectors (row . activity direction i) / t_i for the 9 poisoned rows:")
for i in (6,7,9,10,11,12,13,14,16):
    y=Y@V[i]; print("  dir %2d (t=%+.4f, clean rms %.4f -> noise per row %.4f):"%(i+1,t[i],np.sqrt(((Wc@V[i])**2).mean()),np.sqrt(((Wc@V[i])**2).mean())/abs(t[i])),y/t[i])
print("  out.weight[rows]:",wout[ROWS]," ; row.pinned:",Y@unit(kp))
# u from directions 11,12,13 by weighted least squares
idx=[10,11,12]; w=np.array([t[i]**2/((Wc@V[i])**2).mean() for i in idx]); u=sum(wi*(Y@V[i])/t[i] for wi,i in zip(w,idx))/w.sum()
print("\nu from directions 11-13:",u," |u| = %.4f ; u/out.weight:"%np.linalg.norm(u),u/wout[ROWS])
for i in idx: y=Y@V[i]; print("   dir %d: cos(y_i, u) = %.5f ; residual rms after removing u*t_i: %.5f (clean rms %.5f)"%(i+1,abs(unit(y)@unit(u)),np.sqrt(((y-u*t[i])**2).mean()),np.sqrt(((Wc@V[i])**2).mean())))
print("\nper activity direction: g_i = u.y_i/|u|^2 (weights' amount) vs pinned t_i ; noise = clean rms/|u| ; residual rms of y_i - u g_i vs clean rms ; outside share")
Pout=IL-B@B.T
for i in range(43):
    y=Y@V[i]; g=u@y/(u@u); cr=np.sqrt(((Wc@V[i])**2).mean()); print("  %2d  g %+.5f  t %+.5f  diff %+.5f  noise %.5f | resid rms %.5f  clean rms %.5f | cos(y,u) %+.3f | outside %.2f"%(i+1,g,t[i],g-t[i],cr/np.linalg.norm(u),np.sqrt(((y-u*g)**2).mean()),cr,unit(y)@unit(u),V[i]@Pout@V[i]))
np.save("u_rows.npy",u)
