# Does the out-of-span part of the forecast mean have real skill?  Score each past file twice:
#   (a) with the model's full forecast mean, (b) with the out-of-span part of the mean removed (same spread).
import sys; sys.dont_write_bytecode=True
src=open("mixK3.py").read().split("res=[]")[0]
exec(src)
names=["s3","s4","C1","P1","s9","s10","s14","s15","s16","s17","s18","s19","s22","s23","s24","s25","s26","hB","hD","hF","hG","hH","hI","hJ","hK"]
def detail(Sig,k0=9):
    rows=[]
    for k in range(k0,26):
        m,cov=post(Sig,F[:,:k-1],c[:k-1]); d=F[:,k-1]; var=d@cov@d+SIGN**2; Bk=orth_basis(F[:,:k-1]); min_=Bk@(Bk.T@m)
        # in-span-only prediction, rescaled the way a file built on the in-span part would be read
        rows.append((names[k-1],c[k-1],d@m,d@min_,np.sqrt(var),(d-Bk@(Bk.T@d))@(d-Bk@(Bk.T@d))))
    return rows
cands=[("two-floor best (dead 3x alive)",make(0.003,8,True,1e-2,3e-2,13)),("equal floors 0.03",make(0.003,8,True,3e-2,3e-2,13)),("dead floor 0.03x",make(0.003,8,True,3e-2,9e-4,11)),("dead 10x",make(0.003,8,True,1e-2,1e-1,13))]
for nm,Sg in cands:
    rows=detail(Sg); la=lb=0; print("\n"+nm); print("   file | actual cos | forecast (full mean) | forecast (in-span mean only) | sd | predicted gain from the guess (1e-6) | actual gain over in-span-only (1e-6) | new-direction share of the file")
    pg=[];ag=[]
    for (n_,ck,fm,fi,sd,new) in rows:
        la+=-0.5*((ck-fm)/sd)**2; lb+=-0.5*((ck-fi)/sd)**2; pg.append((fm-fi)*1e6); ag.append((ck-fi)*1e6)
        print("   %-4s %.6f  %.6f  %.6f  %.2e  %+8.2f  %+8.2f  %.2e"%(n_,ck,fm,fi,sd,(fm-fi)*1e6,(ck-fi)*1e6,new))
    pg=np.array(pg); ag=np.array(ag)
    print("   log-score with the full mean minus with the in-span mean only: %+.2f ; mean z with full mean %+.2f"%(la-lb,np.mean([(ck-fm)/sd for (_,ck,fm,fi,sd,_) in rows])))
    sl=(pg@ag)/(pg@pg); print("   regression of actual gain on predicted gain (through the origin): slope %.2f over all 17 ; over the last 8 (s26..K): %.2f ; signs agree in %d of 17"%(sl,(pg[-8:]@ag[-8:])/(pg[-8:]@pg[-8:]),int((np.sign(pg)==np.sign(ag)).sum())))
