import numpy as np
FA=np.load("FA27.npy"); cA=np.load("cA27.npy"); kp=np.load("kp27.npy"); B=np.load("B23.npy"); a=np.load("top27.npy")
A=FA.T@B; G=np.linalg.pinv(A); Cov=(1e-12/12)*G@G.T; u=B.T@kp/np.linalg.norm(kp)
perp=np.eye(B.shape[1])-np.outer(u,u); Cp=perp@Cov@perp
print("singular values of the 27x23 system (smallest 6):",np.round(np.linalg.svd(A,compute_uv=False)[-6:],5))
print("expected squared error of the pinned part from rounding: total %.2e ; at right angles to it %.2e -> expected loss of the bank file %.6f points"%(np.trace(Cov),np.trace(Cp),50*np.trace(Cp)))
ev,U=np.linalg.eigh(Cp); print("largest rounding-error directions (sd):",np.round(np.sqrt(ev[-6:]),6))
# uniform-rounding Monte Carlo: how far can the pinned part move, and what does the next reading inherit?
rng=np.random.default_rng(1); N2=kp@kp; s=0.002; d=[]; lens=[]
for _ in range(20000):
    c2=cA+rng.uniform(-0.5e-6,0.5e-6,len(cA)); k2=B@(np.linalg.lstsq(A,c2,rcond=None)[0]); d.append(np.linalg.norm(k2-kp)); lens.append(np.linalg.norm(k2))
d=np.array(d); lens=np.array(lens); print("Monte Carlo over rounding: pinned part moves by %.5f (median), %.5f (95%%) ; its length 5%%..95%%: %.8f..%.8f -> score %.5f..%.5f"%(np.median(d),np.quantile(d,0.95),*np.quantile(lens,[0.05,0.95]),*(50+100*(np.quantile(lens,[0.05,0.95])-0.5))))
# error that the next reading inherits from the pinned part: x_hat - x = (kp_true - kp_est).(kp_est)/s + rounding/s  ~ sd of (u.err)*|kp|/s
print("sd that the next reading inherits from earlier rounding: %.6f ; its own rounding sd: %.6f"%(np.sqrt(u@Cov@u)*np.linalg.norm(kp)/s,1e-6/np.sqrt(12)/s))
