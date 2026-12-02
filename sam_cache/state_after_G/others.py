import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
import glob, os, hashlib
np.set_printoptions(linewidth=220,suppress=True)
FA=np.load("FA23.npy"); cA=np.load("cA23.npy"); ls=np.load("ls23.npy"); wk=np.load("wk23.npy"); B=orth_basis(FA[:,:21])
def rd(path):
    df=pd.read_csv(path); v=df.set_index("id")["value"]
    try:
        fc=np.array([v[f"pub_fc_{r}_{c}"] for r in range(56) for c in range(56)],float).reshape(56,56); d=np.array([v[f"pub_dir_{k}"] for k in range(56)],float)
    except KeyError:
        fc=np.array([v[f"fc_{r}_{c}"] for r in range(56) for c in range(56)],float).reshape(56,56); d=np.array([v[f"dir_{k}"] for k in range(56)],float)
    return fc,d
files=sorted(set(glob.glob(str(P/"sam_cache/submissions/**/*.csv"),recursive=True)+glob.glob(str(P/"submissions/**/*.csv"),recursive=True)+glob.glob(str(P/"*.csv"))))
used=[unit(FA[:,i]) for i in range(FA.shape[1])]
rows=[]
for f in files:
    if os.path.basename(f) in ("train.csv","submission_example.csv") or "trials" in f: continue
    try: fc,d=rd(f)
    except Exception as e: continue
    if np.linalg.norm(d)<1e-9: continue
    du=unit(d); dup=max(abs(du@u) for u in used); out=du-B@(B.T@du); dW=fc-W6_BUG
    rows.append((np.linalg.norm(out),os.path.relpath(f,P),dup,abs(du@ls),du@wk,np.linalg.norm(dW),hashlib.md5(np.round(fc,10).tobytes()).hexdigest()[:6]))
rows.sort(reverse=True)
print("file | part outside the 20-dim measured span | max |cos| with an already-used file | predicted |cos| with truth | amount along weak direction | |dW| | matrix id")
seen=set()
for o,f,dup,pc,pw,ndw,h in rows:
    print(f"  {o:.4f}  dup {dup:.6f}  pred|cos| {pc:.4f}  wk {pw:+.5f}  |dW| {ndw:.4f} {h}  {f}")
