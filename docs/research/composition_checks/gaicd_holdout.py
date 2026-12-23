"""Honest hold-out: fit trap limits on random 70% of photos, score the other 30%, repeat."""
import sys,numpy as np; from scipy.stats import rankdata
T=np.load(sys.argv[1]); C=dict(zip("photo test u v hr h l r yaw ar com asp x0 y0 cw ch ex ey s".split(),T.T)); G=[np.flatnonzero(C['photo']==p) for p in np.unique(C['photo'])]
z=lambda x:(x-x.mean())/(x.std()+1e-12); ss=lambda t:(lambda t:t*t*(3-2*t))(np.clip(t,0,1)); trap=lambda x,a,b,c,d:np.minimum(ss((x-a)/(b-a+1e-9)),ss((d-x)/(d-c+1e-9)))
Z=[z(rankdata(C['s'][i])) for i in G]; h=C['h']; big=h>=.36; small=h<.18; mid=~big&~small; hard=(C['hr']>np.where(big,-.12*h,.015))&(np.minimum(C['l'],C['r'])>.02)
def f(p):
    v=np.zeros(len(h))
    for m,q in ((big,p[0:4]),(mid,p[4:8]),(small,p[8:12])): v[m]=trap(C['v'][m],*np.sort(q))
    return (p[14]*v+(1-p[14])*trap(abs(C['u']-.5),-2,-1,*np.sort(p[12:14])))*hard
ev=lambda p,ix:np.mean([(Z[j]*z(rankdata(s[G[j]]))).mean() for s in [f(p)] for j in ix])
out=[]; ps=[]
for k in range(8):
    r=np.random.default_rng(k); pm=r.permutation(len(G)); tr,te=pm[:int(.7*len(G))],pm[int(.7*len(G)):]
    p=np.array([.1,.3,.45,.7]*3+[.12,.4,.5]); b=ev(p,tr); st=.08
    for it in range(260):
        q=p+r.normal(0,st,15)*(r.random(15)<.3); q[14]=np.clip(q[14],.1,.9); e=ev(q,tr)
        if e>b: p,b=q,e
        if it%60==59: st*=.6
    out.append((b,ev(p,te))); ps.append(p); print(k,'train %.3f test %.3f'%out[-1],flush=True)
o=np.array(out); print('mean train %.3f test %.3f +- %.3f'%(o[:,0].mean(),o[:,1].mean(),o[:,1].std())); print(np.round(np.median([np.r_[np.sort(p[:4]),np.sort(p[4:8]),np.sort(p[8:12]),np.sort(p[12:14]),p[14]] for p in ps],0),2))
