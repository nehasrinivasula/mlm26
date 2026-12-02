import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
import hashlib
SS=P/"submissions/round4/sams scores"
D=np.load("D18.npy"); CS=np.load("CS18.npy"); B=orth_basis(D); kp=known_part(D,CS); L=~SILENT
print("known part 18: %.6f ; |t11| (known part after the first 11): %.6f"%(np.linalg.norm(kp),np.linalg.norm(known_part(D[:,:11],CS[:11]))))
def rd(path):
    df=pd.read_csv(path); v=df.set_index("id")["value"]
    fc=np.array([v[f"pub_fc_{r}_{c}"] for r in range(56) for c in range(56)],float).reshape(56,56); d=np.array([v[f"pub_dir_{k}"] for k in range(56)],float)
    fcp=np.array([v[f"prv_fc_{r}_{c}"] for r in range(56) for c in range(56)],float).reshape(56,56); dp=np.array([v[f"prv_dir_{k}"] for k in range(56)],float)
    return df,fc,d,fcp,dp
scores={12:97.9173,14:96.2997,15:99.5047,16:99.8264,17:99.7536,18:99.8533,19:99.8554,20:99.8562,21:99.8562,22:99.8427,23:99.8878,24:99.8723}
files=sorted(SS.glob("*.csv"),key=lambda p:int(p.name.split("_")[1]))
_,M26,d26,_,_=rd(P/"submission_26_probe.csv")
mats={}
for f in files:
    n=int(f.name.split("_")[1]); df,fc,d,fcp,dp=rd(f)
    h=hashlib.md5(np.round(fc,12).tobytes()).hexdigest()[:6]; mats.setdefault(h,[]).append(n)
    dW=fc-W6_BUG; rows=[int(i) for i in np.where(np.abs(dW).sum(1)>1e-9)[0]]; sv=np.linalg.svd(dW,compute_uv=False)
    du=unit(d); r=du-B@(B.T@du); 
    same=sorted((SUB/f.name).exists() and np.array_equal(pd.read_csv(SUB/f.name)["value"].values,df["value"].values) for _ in [0])
    print(f"sub {n:2d} {f.name[14:-4]:<18} rows {len(df)} pub==prv dir {np.array_equal(d,dp)} mat {np.array_equal(fc,fcp)} | matrix {h} =sub26:{np.array_equal(fc,M26)} |dW| {np.linalg.norm(dW):.4f} rank1 {sv[1]/sv[0]:.1e} | |dir| {np.linalg.norm(d):.6f} outside-span {np.linalg.norm(r):.2e} | predicted {score_of_cos(du@kp):.4f} actual {scores[n]:.4f} | same as sam_cache copy: {same[0] if (SUB/f.name).exists() else 'n/a'}")
print("matrix classes:",mats)
