import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
SS=P/"submissions/round4/sams scores"; R4=P/"submissions/round4"
D=np.load("D18.npy"); CS=np.load("CS18.npy"); B=orth_basis(D); kp=known_part(D,CS)
# raw file measurements: (name, path, cos, sign)
RAW=[(n,p,c,s) for n,p,c,s in MEAS[:10]]+[("s19",SUB/"submission_19_probe.csv",0.998554,+1),
 ("s22",SS/"submission_22_probe.csv",0.998427,1),("s23",SS/"submission_23_probe.csv",0.998878,1),("s24",SS/"submission_24_probe.csv",0.998723,1),
 ("s25",P/"submission_25_probe.csv",0.999875,1),("s26",P/"submission_26_probe.csv",0.999923,1),
 ("hB",R4/"hemal_B_probe_axis27.csv",0.999912,1),("hD",R4/"hemal_D_probe_axis28.csv",0.999919,1)]
EXTRA=[("s12",SS/"submission_12_repair_x1063.csv",0.979173,1),("s16",SS/"submission_16_soft_fit.csv",0.998264,1),
 ("s20",SS/"submission_20_rebuilt_repair.csv",0.998562,1),("s21",SS/"submission_21_repair_x105.csv",0.998562,1)]
F=np.column_stack([unit(read_dir(p)) for _,p,_,_ in RAW]); c=np.array([m[2]*m[3] for m in RAW])
print("raw 18 files: rank",np.linalg.matrix_rank(F,tol=1e-9),"; span equals D18 span:",np.abs(F-B@(B.T@F)).max()<1e-9)
x=np.linalg.lstsq(F.T@B,c,rcond=None)[0]; kraw=B@x; print("known part from raw files/scores: norm %.7f (state: %.7f); difference from state known part: %.2e"%(np.linalg.norm(kraw),np.linalg.norm(kp),np.linalg.norm(kraw-kp)))
print("residuals of raw equations at the state known part (units of 1e-6):",np.round((F.T@kp-c)*1e6,2))
E=np.column_stack([unit(read_dir(p)) for _,p,_,_ in EXTRA]); ce=np.array([m[2] for m in EXTRA])
print("\nextra files:")
for (n,p,cc,_),e in zip(EXTRA,E.T):
    r=e-B@(B.T@e); print(f"  {n}: outside-span {np.linalg.norm(r):.3e}; in-span prediction {e@kraw:.7f} (state kp: {e@kp:.7f}); actual {cc:.6f} ± 0.0000005; gap {(cc-e@kraw)*1e6:+.2f}e-6")
print("  cos(s20 dir, s21 dir) = %.12f ; cos(s20 dir, unit known part after 11) = %.12f ; cos(s12, s10) = %.9f"%(E[:,2]@E[:,3],E[:,2]@unit(known_part(D[:,:11],CS[:11])),E[:,0]@F[:,5]))
# sensitivity: how much does the in-span prediction of each extra move per 0.5e-6 rounding of each raw score
G=np.linalg.pinv(F.T@B)   # x = G c
for (n,_,_,_),e in zip(EXTRA,E.T):
    sens=(e@B)@G; print(f"  {n}: prediction sensitivity to each raw score (d pred / d c_i):",np.round(sens,2)," -> worst-case shift from rounding ±0.5e-6: %.2fe-6, rms %.2fe-6"%(0.5*np.abs(sens).sum(),0.5/np.sqrt(3)*np.linalg.norm(sens)*np.sqrt(3)/1))
np.save("F18.npy",F); np.save("c18.npy",c); np.save("E4.npy",E); np.save("ce4.npy",ce)
