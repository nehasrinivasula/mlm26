import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=220,suppress=True)
sys.path.insert(0,str(P/"r6_cache")); from common import split_candidates
F=np.load("F18.npy"); c=np.load("c18.npy"); E=np.load("E4.npy"); ce=np.load("ce4.npy"); L=~SILENT
D=np.load("D18.npy"); CS=np.load("CS18.npy"); kp=known_part(D,CS); B=orth_basis(D); miss=1-kp@kp
FA=np.column_stack([F,E[:,[0,1,2]]]); cA=np.append(c,ce[[0,1,2]])
_,ACT=S.forward(weights,X,return_hidden=True); h5_32=ACT["fc5"]; h5=h5_32.astype(float); N=len(h5)
def basis(hours,centre=False,A=None):
    A=h5[hours][:,L] if A is None else A
    if centre: A=A-A.mean(0)
    _,s,Vt=np.linalg.svd(A,full_matrices=False); V=np.zeros((Vt.shape[0],56)); V[:,L]=Vt; return s,V
def solve(V,K,FAx=FA,cx=cA):
    A=FAx.T@V[:K].T; x=np.linalg.lstsq(A,cx,rcond=None)[0]; r=A@x-cx; t=V[:K].T@x; return t,np.abs(r).max()
s,V=basis(np.arange(TRAIN_HOURS)); print("uncentred sizes (first 15388):",np.round(s[:26],4)); print("  relative to the largest:",np.array2string(s[:22]/s[0],precision=6))
t0,r0=solve(V,18); m0=t0-B@(B.T@t0); print("K=18 solution: |t| %.7f ; max resid %.2fe-6 ; |part outside the measured span| %.6f (needed %.6f) ; |in-span part - known part| %.2e"%(np.linalg.norm(t0),r0*1e6,np.linalg.norm(m0),np.sqrt(miss),np.linalg.norm(B@(B.T@t0)-kp)))
M=np.load("M18.npy"); axE=np.load("axisE.npy"); mh=unit(m0)
print("implied missing direction: prior (mixture) share %.3f ; cos with file E's axis %+.3f ; with r16 %+.3f"%(mh@M@mh/miss,mh@axE,mh@np.load("rh16.npy")))
# 1) rounding-noise sensitivity
rng=np.random.default_rng(1); norms=[]; angs=[]
for i in range(2000):
    t,_=solve(V,18,cx=cA+rng.uniform(-0.5e-6,0.5e-6,len(cA))); norms.append(np.linalg.norm(t)); m=t-B@(B.T@t); angs.append(unit(m)@mh)
print("rounding noise: |t| sd %.2e (range %.6f..%.6f) ; cos(missing dir, nominal) min %.5f median %.5f"%(np.std(norms),min(norms),max(norms),min(angs),np.median(angs)))
# 2) other hour sets
sets={"first 15388":np.arange(TRAIN_HOURS),"all 18685":np.arange(N),"last 3297":np.arange(TRAIN_HOURS,N),"first half":np.arange(N//2),"second half":np.arange(N//2,N),"odd hours":np.arange(1,N,2),"even hours":np.arange(0,N,2)}
for k,v in split_candidates(N).items(): sets["split:"+k]=v
for g in range(3): sets[f"random 70% #{g}"]=np.sort(np.random.default_rng(10+g).choice(N,int(0.7*N),replace=False))
print("\nhour set                  n     K=17 |t|   K=18 |t|   K=19 |t|   K=18: cos(t, nominal t) cos(missing dir, nominal)  size17 size18 size19 (rel. to largest x1e4)")
for nm,hrs in sets.items():
    s_,V_=basis(hrs); row=[]
    for K in (17,18,19): t,_=solve(V_,K); row.append(np.linalg.norm(t))
    t,_=solve(V_,18); m=t-B@(B.T@t)
    print(f"  {nm:<24}{len(hrs):6d}  {row[0]:.6f}   {row[1]:.6f}   {row[2]:.6f}   {unit(t)@unit(t0):.7f}   {unit(m)@mh:+.4f}      {s_[16]/s_[0]*1e4:.3f} {s_[17]/s_[0]*1e4:.3f} {s_[18]/s_[0]*1e4:.3f}")
# 3) float32 SVD and centred+mean variants
s32,V32=basis(None,A=h5_32[:TRAIN_HOURS][:,L]); t,_=solve(V32.astype(float),18); print("\nfloat32 SVD, first 15388: K=18 |t| %.6f cos(t,nominal) %.7f"%(np.linalg.norm(t),unit(t)@unit(t0)))
sc,Vc=basis(np.arange(TRAIN_HOURS),centre=True); mu=h5[:TRAIN_HOURS].mean(0)*L
for K in (16,17,18):
    Q=np.linalg.qr(np.column_stack([Vc[:K].T,mu]))[0].T; t,r=solve(Q,K+1); print(f"centred top-{K} + mean direction: |t| {np.linalg.norm(t):.6f} max resid {r*1e6:.2f}e-6 cos(t,nominal) {unit(t)@unit(t0):.7f}")
np.save("t_k18.npy",t0); np.save("m_k18.npy",m0)
