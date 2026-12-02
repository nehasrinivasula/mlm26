import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=220,suppress=True)
F=np.load("F18.npy"); c=np.load("c18.npy"); E=np.load("E4.npy"); ce=np.load("ce4.npy"); L=~SILENT
D=np.load("D18.npy"); CS=np.load("CS18.npy"); kp=known_part(D,CS); B=orth_basis(D)
FA=np.column_stack([F,E[:,[0,1,2]]]); cA=np.append(c,ce[[0,1,2]])
_,ACT=S.forward(weights,X,return_hidden=True); h5=ACT["fc5"].astype(float); N=len(h5)
def basis(hours):
    _,s,Vt=np.linalg.svd(h5[hours][:,L],full_matrices=False); V=np.zeros((Vt.shape[0],56)); V[:,L]=Vt; return s,V
Uf,sf,Vf=np.linalg.svd(F,full_matrices=False); w=Uf[:,-1]; print("weak direction w: |F'w| = %.2e ; kp.w = %+.5f"%(np.linalg.norm(F.T@w),kp@w))
for nm,hrs in (("first 15388",np.arange(TRAIN_HOURS)),("all 18685",np.arange(N))):
    s,V=basis(hrs); V18=V[:18]
    A=FA.T@V18.T; sv=np.linalg.svd(A,compute_uv=False); print(f"\n== {nm}: singular values of the 21x18 system inside the top-18 subspace: smallest three {sv[-3:]}")
    print("   fraction of w inside the top-18 subspace: %.4f ; inside top-17: %.4f"%(np.sum((V18@w)**2),np.sum((V[:17]@w)**2)))
    x=np.linalg.lstsq(A,cA,rcond=None)[0]; t=V18.T@x
    Ua,sa,Va=np.linalg.svd(A,full_matrices=False); z=V18.T@Va[-1]      # least-constrained direction inside the subspace
    print("   least-constrained direction z: z.w = %+.4f ; part of z outside the measured span: %.4f"%(z@w,np.linalg.norm(z-B@(B.T@z))))
    print("   lambda   |t|        t.w       |outside span|  max resid(1e-6)")
    for lam in (-0.02,-0.01,-0.005,-0.002,0,0.002,0.005,0.01,0.02):
        tt=t+lam*z; r=FA.T@tt-cA; print("   %+.3f  %.7f  %+.5f   %.5f        %.2f"%(lam,np.linalg.norm(tt),tt@w,np.linalg.norm(tt-B@(B.T@tt)),np.abs(r).max()*1e6))
    m=t-B@(B.T@t); print("   solution: t.w = %+.5f, outside-span part %.5f; budget check (t.w)^2+|m|^2 = %.4e (needed %.4e)"%(t@w,np.linalg.norm(m),(t@w)**2+m@m,1-(kp@kp-(kp@w)**2)))
    np.save(f"t18_{nm.split()[0]}.npy",t)
ta=np.load("t18_first.npy"); tb=np.load("t18_all.npy"); print("\ncos(t first15388, t all) = %.7f ; difference: along w %+.5f, outside span %.5f, elsewhere in span %.5f"%(unit(ta)@unit(tb),(ta-tb)@w,np.linalg.norm((ta-tb)-B@(B.T@(ta-tb))),np.linalg.norm(B.T@(ta-tb)-(B.T@w)*((ta-tb)@w))))
