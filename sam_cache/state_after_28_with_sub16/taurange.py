import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
from scipy.optimize import minimize, linprog
np.set_printoptions(linewidth=220,suppress=True)
F=np.load("F18.npy"); c=np.load("c18.npy"); E=np.load("E4.npy"); ce=np.load("ce4.npy")
D=np.load("D18.npy"); CS=np.load("CS18.npy"); kp=known_part(D,CS); B=orth_basis(D)
FA=np.column_stack([F,E[:,[0,1,2]]]); cA=np.append(c,ce[[0,1,2]]); rh=np.load("rh16.npy")
Uf,sf,Vf=np.linalg.svd(F,full_matrices=False); w=Uf[:,-1]; w*=np.sign(kp@w)
print("file directions' projection on w (x1e-5):",np.round(FA.T@w*1e5,2)," <- last three are s12, s16, s20")
print("s16: d16.w = %.3e ; |r16| = %.3e"%(E[:,1]@w,np.linalg.norm(E[:,1]-B@(B.T@E[:,1]))))
print("singular values with s12, s16, s20 added (smallest 3):",np.linalg.svd(np.column_stack([FA,]),compute_uv=False)[-3:])
# orthonormal basis of span(B) with w as the last in-span vector, then r16 direction
Bw=B.T@w; Q,_=np.linalg.qr(np.column_stack([Bw,np.eye(18)])); Q=Q[:,:18]; Q[:,0]*=np.sign(Q[:,0]@Bw)   # Q[:,0] = w in B-coords
Bas=np.column_stack([B@Q,rh])            # 56 x 19 ; col 0 = w, col 18 = r16 unit direction
A=FA.T@Bas; y0=Bas.T@kp                  # 21 x 19
EPS=0.5e-6
def minnorm(tau,eps=EPS):
    """min |y|^2 subject to all 21 rounding intervals and y_w = tau. Work in deviations from y0, scaled."""
    sc=1e-3; n=19
    fun=lambda u: np.sum((y0+sc*u)**2)-1; jac=lambda u: 2*sc*(y0+sc*u)
    r0=A@y0-cA
    cons=[{"type":"ineq","fun":lambda u,s=s: (eps-s*(r0+sc*(A@u)))/1e-6,"jac":lambda u,s=s: -s*sc*A/1e-6} for s in (1,-1)]
    cons.append({"type":"eq","fun":lambda u: (y0[0]+sc*u[0]-tau)/1e-3,"jac":lambda u: np.eye(n)[0]*sc/1e-3})
    best=None
    for seed in range(3):
        u0=np.zeros(n) if seed==0 else np.random.default_rng(seed).normal(0,1,n); u0[0]=(tau-y0[0])/sc
        res=minimize(fun,u0,jac=jac,constraints=cons,method="SLSQP",options={"maxiter":500,"ftol":1e-16})
        viol=max(0,np.abs(r0+sc*(A@res.x)).max()-eps)
        if viol<2e-9 and (best is None or res.fun<best[0]): best=(res.fun,res.x)
    return best
print("\n  tau      feasible   min |t|^2 - 1 (must be <= 0)   r16-amount at that point   slack left for other directions")
feas=[]
for tau in np.arange(-0.016,0.0161,0.001):
    b=minnorm(tau)
    if b is None: print("  %+.4f   no (rounding intervals cannot be met)"%tau); continue
    ok=b[0]<=0; feas.append((tau,ok,b[0])); y=y0+1e-3*b[1]
    print("  %+.4f   %-5s      %+.3e                   %+.5f                   %.5f"%(tau,"yes" if ok else "NO",b[0],y[18],np.sqrt(max(0,-b[0]))))
ok=[t for t,o,_ in feas if o]; print("\nfeasible range of the truth's amount along w: %.4f .. %.4f   (the 'known part' assumed %+.4f)"%(min(ok),max(ok),kp@w))
np.save("w.npy",w); np.save("Bas19.npy",Bas)
