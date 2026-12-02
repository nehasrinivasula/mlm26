import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=250,suppress=True,precision=5)
kp=np.load("kp27.npy"); B=np.load("B23.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); L=~SILENT; IL=np.diag(L.astype(float)); u=np.load("u_rows.npy")
ROWS=[4,20,30,32,35,41,43,48,50]; CLEAN=[r for r in range(56) if r not in ROWS]
wout=weights["out.weight"].astype(np.float64).ravel(); live=np.where(L)[0]
Wc=W6_BUG[CLEAN][:,live]; Y=W6_BUG[ROWS][:,live]; Wall=W6_BUG[:,live]
print("singular values of the 47 clean rows (43 live columns):"); sc=np.linalg.svd(Wc,compute_uv=False); print(sc)
print("singular values of the 9 poisoned rows:"); print(np.linalg.svd(Y,compute_uv=False))
print("singular values of all 56 rows:"); print(np.linalg.svd(Wall,compute_uv=False))
# clean rows: per-row norms and silent columns
print("\nrow norms: clean mean %.4f ; poisoned:"%np.linalg.norm(Wc,axis=1).mean(),np.linalg.norm(Y,axis=1))
print("clean rows on silent units: max |entry| %.2e ; poisoned rows on silent units: max |entry| %.2e"%(np.abs(W6_BUG[CLEAN][:,SILENT]).max(),np.abs(W6_BUG[ROWS][:,SILENT]).max()))
# left null vector of the poisoned block in the unreached subspace
Pout=IL-B@B.T; ev,U=np.linalg.eigh(Pout); Q=U[:,ev>0.5]
Us,ss,Vs=np.linalg.svd(W6_BUG[ROWS]@Q,full_matrices=False); print("\npoisoned block in the unreached subspace (9 x 20): singular values",ss)
n=Us[:,-1]; n*=np.sign(n@u); print("left vector with the smallest singular value n =",n," ; cos(n,u) = %.5f ; cos(n,out.weight[rows]) = %.5f ; cos(u,out.weight[rows]) = %.5f"%(n@unit(u),n@unit(wout[ROWS]),unit(u)@unit(wout[ROWS])))
Uy,sy,Vy=np.linalg.svd(W6_BUG[ROWS],full_matrices=False); print("top left singular vector of the poisoned rows: cos with n %.5f ; with u %.5f ; with out.weight[rows] %.5f"%(abs(Uy[:,0]@n),abs(Uy[:,0]@unit(u)),abs(Uy[:,0]@unit(wout[ROWS]))))
# which file directions are row combinations?  residual of each file direction after projecting on the row space of the poisoned rows
FA=np.load("FA27.npy"); names=["s3","s4","C1","P1","s9","s10","s14","s15","s16","s17","s18","s19","s22","s23","s24","s25","s26","hB","hD","hF","hG","hH","hI","hJ","hK","s12","s20"]
Ry=np.linalg.svd(W6_BUG[ROWS],full_matrices=False)[2]   # 9 x 56 orthonormal rows spanning the poisoned rows
for j,nm in enumerate(names[:8]): d=FA[:,j]; print("  %s: share of the file direction inside the span of the 9 poisoned rows: %.6f"%(nm,np.linalg.norm(Ry@d)**2))
