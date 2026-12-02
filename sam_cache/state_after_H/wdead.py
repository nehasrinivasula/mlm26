import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=220,suppress=True)
kp=np.load("kp24.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); B=np.load("B20.npy"); S2=np.load("S2_24.npy"); mo=np.load("mo24.npy"); L=~SILENT
R=[4,20,30,32,35,41,43,48,50]; WR=W6_BUG[R]*L; ow=weights["out.weight"].astype(float).ravel()
_,ACT=S.forward(weights,X,return_hidden=True); act6=(ACT["fc6"][:TRAIN_HOURS]>0).mean(0)
clean=[j for j in range(56) if np.linalg.norm(W6_BUG[j])>1e-6 and j not in R and act6[j]>0]; C=W6_BUG[clean]*L
# poison loading per row from the directions where the truth is large (activity directions 11-13)
Vb=V[[10,11,12]]; cb=Vb@kp; uj=(WR@Vb.T)@cb/(cb@cb); print("|uj| %.4f"%np.linalg.norm(uj))
ev,U=eig_desc(S2)
print("direction | prior rms | weights: estimate of the truth's amount ± row scatter | clean rows: rms of one row / |uj|  and their out.weight-common-mode x kappa")
kap=uj@ow[R]/(uj@uj)
def west(a):
    y=WR@a; est=uj@y/(uj@uj); res=y-uj*est; se=np.sqrt(res@res/8/(uj@uj)); cl=C@a; g=ow[clean]@cl/(ow[clean]@ow[clean]); return est,se,np.sqrt(np.mean(cl**2))/np.linalg.norm(uj),kap*g
for j in range(8):
    a=U[:,j]*np.sign(mo@U[:,j] if abs(mo@U[:,j])>1e-12 else 1); est,se,clr,cm=west(a); pc=V@a
    print("  %d (act. dirs %s): %.5f | %+.5f ± %.5f | %.5f  %+.5f"%(j+1,[(int(i)+1,round(float(pc[i]),2)) for i in np.argsort(-np.abs(pc))[:2]],np.sqrt(ev[j]),est,se,clr,cm))
print("\nsame for the pure unmeasured activity directions:")
Pout=np.diag(L.astype(float))-B@B.T
for i in (18,19,21,22,23,25,26,27):
    a=unit(Pout@V[i]); est,se,clr,cm=west(a); print("  activity direction %d (rel. size %.2e, %.0f%% outside span): weights %+.5f ± %.5f | clean one-row rms/|uj| %.5f, common mode %+.5f"%(i+1,sz[i]/sz[0],100*V[i]@Pout@V[i],est,se,clr,cm))
# sanity of the estimator in pinned directions with similar deadness: activity directions 15-18
print("\ncheck where the truth is known (pinned directions):")
for i in (13,14,15,16,17):
    a=V[i]; est,se,clr,cm=west(a); print("  activity direction %d: truth %+.5f ; weights %+.5f ± %.5f ; common-mode-corrected %+.5f"%(i+1,kp@a,est,se,est-cm))
