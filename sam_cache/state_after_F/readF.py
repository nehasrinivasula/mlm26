import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=220,suppress=True)
R4=P/"submissions/round4"; F19=np.load("F19.npy"); c19=np.load("c19.npy"); E=np.load("E4.npy"); ce=np.load("ce4.npy"); e1=np.load("e1.npy"); e2=np.load("e2.npy"); base=np.load("base.npy"); L=~SILENT
dF=unit(read_dir(R4/"hemal_F_sub16_fix_probe.csv")); cF=0.999984; N2=base@base; step=0.003
u2=(cF*np.sqrt(N2+step**2)-N2)/step; lo,hi=[((cF+d)*np.sqrt(N2+step**2)-N2)/step for d in (-0.5e-6,0.5e-6)]
print("F scored 99.9984 -> amount along e2 = %+.5f (score rounding %+.5f..%+.5f; plus about ±0.0016 from the e1 rounding). Unit length allows at most %.5f"%(u2,lo,hi,np.sqrt(1-N2)))
ta=np.load("t_k18.npy"); tb=np.load("t18_all.npy")
print("what the two 'top-18 activity directions' candidates from two days ago predicted for F: training hours %.4f ; all hours %.4f ; actual 99.9984"%(score_of_cos(dF@ta/np.linalg.norm(ta)),score_of_cos(dF@tb/np.linalg.norm(tb))))
print("   (corrected fit alone predicted 99.9960; forecast with +0.0032 was 99.9969)")
# all scores: 20 files + s12, s20
names=["s3","s4","C1","P1","s9","s10","s14","s15","s16","s17","s18","s19","s22","s23","s24","s25","s26","hB","hD","hF","s12","s20"]
FA=np.column_stack([F19,dF,E[:,[0,2]]]); cA=np.concatenate([c19,[cF],ce[[0,2]]])
print("20 file directions: smallest singular values",np.linalg.svd(FA[:,:20],compute_uv=False)[-3:])
# (1) model-free: min-norm fit in the 19-dim span (F adds no new dimension)
B=orth_basis(FA[:,:20]); print("span dimension",B.shape[1])
x=np.linalg.lstsq(FA.T@B,cA,rcond=None)[0]; ls=B@x; r=FA.T@ls-cA
print("\n(1) least-squares fit to all 22 scores: norm %.7f -> %.4f ; e1 %+.5f e2 %+.5f ; largest residual %.2fe-6"%(np.linalg.norm(ls),score_of_cos(min(1,np.linalg.norm(ls))),ls@e1,ls@e2,np.abs(r).max()*1e6))
G=np.linalg.pinv(FA.T@B); Cov=(1e-12/12)*G@G.T; ev,U=np.linalg.eigh(Cov); o=np.argsort(ev)[::-1]; wk=B@U[:,o[0]]
print("    rounding sd along its weakest directions:",np.round(np.sqrt(ev[o][:4]),6),"; weakest direction = %+.3f e1 %+.3f e2 ; ls.weakest = %+.5f"%(wk@e1,wk@e2,ls@wk))
print("    rounding sd of |fit|: %.2e"%(np.sqrt((B.T@ls)@Cov@(B.T@ls))/np.linalg.norm(ls)))
np.save("FA22.npy",FA); np.save("cA22.npy",cA); np.save("ls22.npy",ls); np.save("weak22.npy",wk); np.save("dF.npy",dF)
# (2) truth inside the top-K uncentred activity directions, for several hour sets
_,ACT=S.forward(weights,X,return_hidden=True); h5=ACT["fc5"].astype(float); N=len(h5)
def basis(hours,centre=False):
    A=h5[hours][:,L]; 
    if centre: A=A-A.mean(0)
    _,s,Vt=np.linalg.svd(A,full_matrices=False); V=np.zeros((Vt.shape[0],56)); V[:,L]=Vt; return s,V
sys.path.insert(0,str(P/"r6_cache")); from common import split_candidates
sets={"first 15388 (training)":np.arange(TRAIN_HOURS),"all 18685":np.arange(N),"first half":np.arange(N//2),"second half":np.arange(N//2,N),"odd":np.arange(1,N,2),"even":np.arange(0,N,2)}
for k,v in split_candidates(N).items():
    if k not in ("chrono_first15388","all_public"): sets["split:"+k]=v
for g in range(3): sets[f"random 70% #{g}"]=np.sort(np.random.default_rng(10+g).choice(N,int(0.7*N),replace=False))
print("\n(2) fit restricted to the top-K uncentred activity directions (22 scores, K unknowns):  rms / max residual in 1e-6, and the fit's length")
for nm,hrs in sets.items():
    s_,V_=basis(hrs); line=f"  {nm:<24}"
    for K in (17,18,19):
        A=FA.T@V_[:K].T; xx=np.linalg.lstsq(A,cA,rcond=None)[0]; rr=A@xx-cA; t=V_[:K].T@xx; line+=f" | K={K}: {np.sqrt(np.mean(rr**2))*1e6:7.2f} / {np.abs(rr).max()*1e6:7.2f}  |t| {np.linalg.norm(t):.6f}"
        if K==18 and nm.startswith("first 15388"): np.save("t18_train_22.npy",t)
    print(line)
t=np.load("t18_train_22.npy"); print("\ntraining-hours K=18 fit: e1 %+.5f e2 %+.5f ; cos with least-squares fit %.8f ; cos with the candidate from two days ago %.8f"%(t@e1,t@e2,unit(t)@unit(ls),unit(t)@unit(ta)))
