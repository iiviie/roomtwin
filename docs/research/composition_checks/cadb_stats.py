"""Do photos labelled with a composition rule score higher? CADB: 9,497 photos, 5 trained raters.   python cadb_stats.py cadb_dir"""
import json,sys,numpy as np
from collections import Counter
from scipy.stats import spearmanr,mannwhitneyu
d=sys.argv[1]; L=lambda n: json.load(open(f'{d}/{n}.json'))
S={k:v['mean'] for k,v in L('composition_scores').items()}; E=L('composition_elements'); C=L('scene_categories'); A=L('composition_attributes')
print(len(S),len(E),len(C),len(A),Counter(C.values()))
m=np.array(list(S.values())); print('mean %.3f sd %.3f'%(m.mean(),m.std()))
cl=Counter(c for v in E.values() for c in v); print(cl)
def table(keys,name):
    print('\n##',name,len(keys)); s=np.array([S[k] for k in keys]); print('base mean %.3f'%s.mean())
    for c,_ in cl.most_common():
        a=np.array([S[k] for k in keys if c in E.get(k,{})]); b=np.array([S[k] for k in keys if c not in E.get(k,{})])
        if len(a)<15: continue
        u,p=mannwhitneyu(a,b); auc=u/len(a)/len(b)
        rng=np.random.default_rng(0); bs=[rng.choice(a,len(a)).mean()-rng.choice(b,len(b)).mean() for _ in range(500)]
        print(f'{c:16s} n={len(a):5d} d_mean={a.mean()-b.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] AUC={auc:.3f} p={p:.1e}')
K=list(S); table(K,'all'); table([k for k in K if C.get(k)=='human'],'human'); table([k for k in K if C.get(k)=='indoor'],'indoor')
att=list(next(iter(A.values())))
for nm,ks in (('all',K),('human',[k for k in K if C.get(k)=='human']),('indoor',[k for k in K if C.get(k)=='indoor'])):
    ks=[k for k in ks if k in A]; print('\n## AADB attribute vs CADB composition score, and vs AADB aesthetic score:',nm,len(ks))
    for a in att:
        x=[A[k].get(a,0) for k in ks]; print(f'{a:18s} rho_comp={spearmanr(x,[S[k] for k in ks])[0]:+.3f} rho_aes={spearmanr(x,[A[k]["score"] for k in ks])[0]:+.3f}')
