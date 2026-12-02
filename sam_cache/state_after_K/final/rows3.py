import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=250,suppress=True,precision=5)
kp=np.load("kp27.npy"); B=np.load("B23.npy"); V=np.load("Vtrain.npy"); sz=np.load("sz.npy"); L=~SILENT; IL=np.diag(L.astype(float)); u=np.load("u_rows.npy")
ROWS=[4,20,30,32,35,41,43,48,50]; CLEAN=[r for r in range(56) if r not in ROWS]
wout=weights["out.weight"].astype(np.float64).ravel(); Wc=W6_BUG[CLEAN]; Y=W6_BUG[ROWS]
Pout=IL-B@B.T; ev,U=np.linalg.eigh(Pout); Q=U[:,ev>0.5]
Cq=Q.T@Wc.T@Wc@Q/len(CLEAN); evc,Uc=np.linalg.eigh(Cq); QE=Q@Uc      # columns: eigen-directions of the clean second moment in the unreached subspace, quietest first
room=np.sqrt(1-kp@kp); print("room %.5f ; |u| %.4f"%(room,np.linalg.norm(u)))
print("k | clean rms | poisoned rms | coherent amount g = u.y/|u|^2 | cos(y,u) | sd of g if y were randomly oriented | noise if clean-like")
gs=[]
for k in range(QE.shape[1]):
    q=QE[:,k]; y=Y@q; g=u@y/(u@u); gs.append(g); cr=np.sqrt(((Wc@q)**2).mean()); pr=np.sqrt((y**2).mean())
    print("  %2d  %.5f  %.5f  %+.5f  %+.3f  %.5f  %.5f"%(k,cr,pr,g,unit(y)@unit(u),pr/np.linalg.norm(u),cr/np.linalg.norm(u)))
gs=np.array(gs); print("cumulative |g| over the quietest k directions:",np.sqrt(np.cumsum(gs**2)))
# SVD of the poisoned block in the 10 quietest directions
for nq in (4,8,12):
    Yn=Y@QE[:,:nq]; Us,ss,Vs=np.linalg.svd(Yn,full_matrices=False); print("\nquietest %d directions: singular values of the 9 x %d poisoned block:"%(nq,nq),ss," ; |cos| of left singular vectors with u:",np.abs(Us.T@unit(u)))
# how are clean rows distributed along those directions: is there structure with out.weight?
woc=wout[CLEAN]
print("\ncorrelation of clean rows' components with out.weight, per quiet direction:",[round(float(np.corrcoef(Wc@QE[:,k],woc)[0,1]),2) for k in range(12)])
# which activity directions make up the quietest directions?
for k in range(8):
    pc=V@QE[:,k]; print("  quiet dir %d: top activity directions (share):"%k,[(int(i)+1,round(float(pc[i]**2),2)) for i in np.argsort(-np.abs(pc))[:8]])
np.save("QE.npy",QE)
