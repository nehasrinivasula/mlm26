import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=250,suppress=True,precision=7)
u=np.load("u_rows.npy"); kp=np.load("kp28.npy"); ROWS=[4,20,30,32,35,41,43,48,50]; wout=weights["out.weight"].astype(np.float64).ravel()
TA=[1,9,17,24,28,29,40,49,51,55]; TB=[5,8,10,23,33,34,42,45,54]; TC=[2,6,11,19,27,37,46,47,52]; TD=[21]; ZERO=[r for r in range(56) if r not in ROWS+TA+TB+TC+TD]
sil=np.where(SILENT)[0]; live=np.where(~SILENT)[0]; print("silent fc5 units:",sil.tolist())
Y=W6_BUG[ROWS]; un=u/(u@u)
print("unit | rms entry in poisoned rows | in family A | B | C | zero rows | implied v on this unit from the poisoned rows (u.Y/|u|^2) | pinned entry")
for j in sil: print("  %2d  %.2e  %.2e  %.2e  %.2e  %.2e   %+.2e   %+.2e"%(j,np.sqrt((Y[:,j]**2).mean()),np.sqrt((W6_BUG[TA,j]**2).mean()),np.sqrt((W6_BUG[TB,j]**2).mean()),np.sqrt((W6_BUG[TC,j]**2).mean()),np.sqrt((W6_BUG[ZERO,j]**2).mean()),un@Y[:,j],kp[j]))
vs=np.array([un@Y[:,j] for j in sil]); print("implied length of the truth on the 13 silent units: %.2e ; rms per unit %.2e"%(np.linalg.norm(vs),np.sqrt((vs**2).mean())))
print("\nzero rows: rms entry on live units %.2e ; on silent units %.2e ; largest |entry| %.2e"%(np.sqrt((W6_BUG[np.ix_(ZERO,live)]**2).mean()),np.sqrt((W6_BUG[np.ix_(ZERO,sil)]**2).mean()),np.abs(W6_BUG[ZERO]).max()))
for nm,T in (("A",TA),("B",TB),("C",TC),("poisoned",ROWS)): print("family %-8s: rms entry on live units %.2e ; on silent units %.2e"%(nm,np.sqrt((W6_BUG[np.ix_(T,live)]**2).mean()),np.sqrt((W6_BUG[np.ix_(T,sil)]**2).mean())))
# other layers: do silent units have incoming weights?  and are the tiny entries exact zeros or noise?
W5=weights["fc5.weight"].astype(np.float64); b5=weights["fc5.bias"].astype(np.float64)
print("fc5 rows of silent units: norms",np.round(np.linalg.norm(W5[sil],axis=1),4),"; biases",np.round(b5[sil],4))
print("exact zeros in fc6.weight: %d of %d ; smallest non-zero |entry| %.2e ; dtype %s"%((W6_BUG==0).sum(),W6_BUG.size,np.abs(W6_BUG[W6_BUG!=0]).min(),weights["fc6.weight"].dtype))
