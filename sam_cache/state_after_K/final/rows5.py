import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=250,suppress=True,precision=5)
ROWS=[4,20,30,32,35,41,43,48,50]; L=~SILENT; live=np.where(L)[0]
wout=weights["out.weight"].astype(np.float64).ravel(); b6=weights["fc6.bias"].astype(np.float64)
A6=ACTS["fc6"]; print("dtypes: X",X.dtype,"A5",A5.dtype,"W6",weights["fc6.weight"].dtype)
print("row | poisoned | row norm (live cols) | out.weight | bias | share of hours active | mean activation")
rn=np.linalg.norm(W6_BUG[:,live],axis=1)
for r in range(56): print("  %2d %s  %.5f  %+.5f  %+.5f  %.3f  %.4f"%(r,"P" if r in ROWS else " ",rn[r],wout[r],b6[r],(A6[:,r]>0).mean(),A6[:,r].mean()))
print("non-zero clean rows (norm > 1e-4):",sum(1 for r in range(56) if r not in ROWS and rn[r]>1e-4)," ; zero clean rows:",[r for r in range(56) if r not in ROWS and rn[r]<=1e-4])
# same question one layer down: which fc5 units are live, activity share
A5f=A5; print("\nfc5 units: silent:",np.where(SILENT)[0]," ; share of hours active for live units:",np.round((A5f[:,live]>0).mean(0),3))
A4=ACTS["fc4"]; print("fc4 units active share:",np.round((A4>0).mean(0),3)); print("fc4 units never active:",int(((A4>0).mean(0)==0).sum()),"; always active:",int(((A4>0).mean(0)==1).sum()))
print("fc5 live units always active:",int(((A5f[:,live]>0).mean(0)==1).sum()),"of",len(live))
