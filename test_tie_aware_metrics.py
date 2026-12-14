import itertools,numpy as np
from tie_aware_metrics import expected_metrics

def brute(y,s,k):
 y=np.asarray(y); s=np.asarray(s); groups=[np.where(s==v)[0] for v in sorted(set(s),reverse=True)]; rows=[]
 for p in itertools.product(*(itertools.permutations(g) for g in groups)):
  z=y[np.concatenate(p)]; ranks=np.flatnonzero(z)+1; n=y.sum(); hits=z[:k].sum(); rows.append([1/ranks[0],np.mean(np.arange(1,n+1)/ranks),float(hits>0),hits/n,np.sum(z[:k]/np.log2(np.arange(2,k+2)))/np.sum(1/np.log2(np.arange(2,min(k,n)+2)))])
 return np.mean(rows,axis=0)
for y,s,k in [([1,0,0],[0,0,0],2),([1,0,1,0],[1,1,0,0],2),([0,1,1,0,1],[2,1,1,1,0],3),([1,0,1],[3,2,1],2),([0,0,1,0,1],[0,0,0,0,0],3)]:
 m=expected_metrics(y,s,k); np.testing.assert_allclose([m[x] for x in ['mrr','average_precision','hits@10','recall@10','ndcg@10']],brute(y,s,k),atol=1e-12)
 if sum(y)==1: assert np.isclose(m['mrr'],m['average_precision'])
 if len(set(s))==1: assert np.isclose(m['auroc'],.5)
print('5 exhaustive permutation test cases passed')
