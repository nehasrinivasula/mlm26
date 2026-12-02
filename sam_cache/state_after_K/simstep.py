import numpy as np
rng=np.random.default_rng(0); N2_0=0.9999850493; ROOM=np.sqrt(1-N2_0); D=20; NS=20000
def run(s,ndays,bank_last=True,g_frac=0.0):
    best=np.zeros(NS); bankfinal=np.zeros(NS)
    for it in range(NS):
        e=rng.standard_normal(D); e*=ROOM/np.linalg.norm(e)
        # sign knowledge: with prob 0.61 the axis sign is right (blend's weak lean)
        sg=np.where(rng.random(D)<0.61,np.sign(e),-np.sign(e)); x=e*sg*np.sign(e)*np.sign(e)  # amount along the signed axis
        x=np.abs(e)*np.where(sg==np.sign(e),1,-1)
        est=np.zeros(D); dot=N2_0; n2=N2_0; b=99.9992
        nprobe=ndays-1 if bank_last else ndays
        for t in range(min(nprobe,D)):
            c=(dot+s*x[t])/np.sqrt(n2+s*s); sc=round(50+100*(c-0.5),4); b=max(b,sc)
            cr=0.5+(sc-50)/100; xh=(cr*np.sqrt(n2+s*s)-dot_est)/s if False else None
            # the analyst assumes earlier estimates are exact: dot_est = n2
            xh=(cr*np.sqrt(n2+s*s)-n2)/s
            est[t]=xh; dot+=xh*x[t]; n2+=xh*xh
        cb=dot/np.sqrt(n2); bankfinal[it]=50+100*(cb-0.5)
        if bank_last: b=max(b,round(bankfinal[it],4))
        best[it]=b
    return best,bankfinal
for nd in (3,5,8,12,21):
    print("days",nd)
    for s in (0.0007,0.001,0.0015,0.002,0.003):
        b,bf=run(s,nd); print("   step %.4f: mean best shown %.5f ; P(best>=99.9993) %.2f ; P(>=99.9994) %.2f ; P(>=99.9995) %.2f ; mean true bank %.5f"%(s,b.mean(),(b>=99.99925).mean(),(b>=99.99935).mean(),(b>=99.99945).mean(),bf.mean()))
