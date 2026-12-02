import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=220,suppress=False,precision=6)
def read_mat(path):
    v=pd.read_csv(path).set_index("id")["value"]; return np.array([[v[f"pub_fc_{r}_{c}"] for c in range(56)] for r in range(56)],float)
kp=np.load("kp25.npy"); t=unit(kp); wout=weights["out.weight"].astype(np.float64).ravel(); ROWS=[4,20,30,32,35,41,43,48,50]
files={"s26":P/"submission_26_probe.csv","s25":P/"submission_25_probe.csv"}
for n in (12,14,15,16,17,18,19,20,21,22,23,24):
    import glob
    g=glob.glob(str(P/"submissions/round4/sams scores"/f"submission_{n}_*.csv"))
    if g: files[f"s{n}"]=Path(g[0])
for n,p in [("s3",SUB/"submission_3_direction_only.csv"),("s4",SUB/"submission_4_repair_x.csv"),("s9",SUB/"submission_9_repair_tilt_agentB.csv"),("s10",SUB/"submission_10_repair_tilt_x1.csv")]: files[n]=p
M={}
for n,p in files.items():
    try: M[n]=read_mat(p)
    except Exception as e: print(n,"failed",e)
import hashlib
print("matrix classes:")
cls={}
for n,m in M.items(): cls.setdefault(hashlib.md5(np.round(m,12).tobytes()).hexdigest()[:6],[]).append(n)
for h,ns in cls.items(): print("  ",h,ns)
for h,ns in cls.items():
    m=M[ns[0]]; D=W6_BUG-m; rows=np.where(np.abs(D).max(1)>1e-12)[0]; U_,s_,Vt=np.linalg.svd(D)
    b=Vt[0]; a=D@b; sg=np.sign(b@t); b*=sg; a*=sg
    print("\nclass",h,ns[0],": changed rows",list(rows),"; singular values of the edit",np.round(s_[:3],8),"; |edit| %.5f"%np.linalg.norm(D))
    print("   cos(edit direction, pinned direction) = %.7f ; edit column a / out.weight on the 9 rows:"%(b@t),np.round(a[ROWS]/wout[ROWS],5))
    print("   max |edit| outside the 9 rows: %.2e"%np.abs(np.delete(D,ROWS,axis=0)).max())
print("\nout.weight on the 9 rows:",np.round(wout[ROWS],5))
a_bug=W6_BUG[ROWS]@t; print("W_bug[rows]·t / out.weight:",np.round(a_bug/wout[ROWS],5)," ; least-squares slope %.5f"%((a_bug@wout[ROWS])/(wout[ROWS]@wout[ROWS])))
