# Retrospective skill of the forecast's guess for the untested part.
# At each earlier stage, take the guess for the part of the direction outside that stage's span and
# compare it with what later files revealed (the part of today's pinned vector outside that stage's span).
import sys; sys.dont_write_bytecode=True
src=open("mixK3.py").read().split("res=[]")[0]
exec(src)
names=["s3","s4","C1","P1","s9","s10","s14","s15","s16","s17","s18","s19","s22","s23","s24","s25","s26","hB","hD","hF","hG","hH","hI","hJ","hK"]
Bfin=orth_basis(F); kpf=kp
cands=[("two-floor best (dead 3x alive)",make(0.003,8,True,1e-2,3e-2,13)),("equal floors 0.03",make(0.003,8,True,3e-2,3e-2,13)),("dead floor ~0",make(0.003,8,True,3e-2,9e-4,11)),("dead 10x",make(0.003,8,True,1e-2,1e-1,13)),("uncentred cut .0015 sharp16 fl .01",make(0.0015,16,False,1e-2,1e-2,13))]
for nm,Sg in cands:
    print("\n"+nm); print("   stage (files so far) | span dim | revealed later: dims, length | guess length inside the revealed dims | slope (1 = calibrated) | cos(guess, revealed) | forecast sd per revealed dim | z-rms of revealed part")
    num=den=0; rows=[]
    for k in (13,14,15,16,17,18,19,21,23,24,25):       # stage before file number k (1-based) was added
        Fk=F[:,:k-1]; Bk=orth_basis(Fk); m,cov=post(Sg,Fk,c[:k-1])
        R=Bfin-Bk@(Bk.T@Bfin); Ur,sr,_=np.linalg.svd(R,full_matrices=False); R=Ur[:,sr>1e-6]      # directions revealed after this stage
        tru=R.T@kpf; gs=R.T@m; Cr=R.T@cov@R; sl=(gs@tru)/(gs@gs); num+=gs@tru; den+=gs@gs
        z2=(tru-gs)@np.linalg.solve(Cr,tru-gs)/len(tru)
        print("   before %-4s | %2d | %2d, %.5f | %.5f | %+.2f | %+.3f | %.5f | %.2f"%(names[k-1],Bk.shape[1],R.shape[1],np.linalg.norm(tru),np.linalg.norm(gs),sl,(gs@tru)/np.linalg.norm(gs)/np.linalg.norm(tru),np.sqrt(np.trace(Cr)/len(tru)),np.sqrt(z2)))
    print("   pooled slope over stages: %.2f"%(num/den))
