import sys; sys.dont_write_bytecode=True
exec(open("recon.py").read().split('if __name__=="__main__":')[0])
np.set_printoptions(linewidth=220,suppress=True,precision=4)
kp=np.load("kp25.npy"); t=unit(kp); N=TRAIN_HOURS
df=pd.read_csv(P/"train.csv"); print("train.csv columns:",list(df.columns)," rows",len(df)); print("feats keys:",list(feats.keys())); print("X shape",X.shape,"A5 shape",A5.shape)
for k,v in feats.items():
    if k!="X":
        try: print("  ",k,np.asarray(v).shape if hasattr(v,"shape") or isinstance(v,(list,tuple)) else v)
        except Exception as e: print("  ",k,type(v))
A=A5.astype(np.float64); z=A@t; Xd=X.astype(np.float64)
print("\nz = t·a5(x): mean %.4f sd %.4f min %.4f max %.4f ; fraction of hours with z<0: %.3f"%(z.mean(),z.std(),z.min(),z.max(),(z<0).mean()))
# linear in inputs?
D=np.c_[Xd[:N],np.ones(N)]; co=np.linalg.lstsq(D,z[:N],rcond=None)[0]; r=z[:N]-D@co; print("z regressed on the 77 inputs + intercept: R^2 = %.5f"%(1-r.var()/z[:N].var()))
print("  coefficients on the 72 rainfall-window inputs:"); print(np.round(co[:72],3)); print("  coefficients on the 5 scalar inputs + intercept:",np.round(co[72:],4))
out,_=S.forward(weights,X,return_hidden=True); out=np.asarray(out).ravel().astype(np.float64)
print("corr(z, model output) = %.4f"%np.corrcoef(z,out)[0,1])
for i in range(72,77): print("corr(z, input %d) = %+.4f"%(i,np.corrcoef(z,Xd[:,i])[0,1]))
rs=np.cumsum(Xd[:,:72][:,::-1],axis=1)
print("corr(z, sum of the most recent k rainfall inputs), k=1..72 (both orderings):")
print(np.round([np.corrcoef(z,Xd[:,:k].sum(1))[0,1] for k in range(1,73)],3)); print(np.round([np.corrcoef(z,Xd[:,72-k:72].sum(1))[0,1] for k in range(1,73)],3))
