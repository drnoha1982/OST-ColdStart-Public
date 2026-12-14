"""Expected rank metrics over uniform random permutations within equal-score blocks.
No random tie breaking or drug-ID priority. AUROC uses half credit for ties.
"""
import numpy as np
from scipy.special import comb
from sklearn.metrics import roc_auc_score

def expected_metrics(labels,scores,k=10):
 y=np.asarray(labels); s=np.asarray(scores)
 if y.ndim!=1 or s.shape!=y.shape or not np.isfinite(s).all() or not np.isin(y,[0,1]).all(): raise ValueError('Invalid labels or scores')
 P=int(y.sum()); N=len(y); k=min(k,N)
 if not 0<P<N: raise ValueError('Both label classes required')
 order=np.argsort(-s,kind='stable'); y=y[order]; s=s[order]
 starts=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1]; ends=np.r_[starts[1:],N]; b=np.add.reduceat(y,starts).astype(int)
 before=np.r_[0,np.cumsum(b)[:-1]]; M=0.; AP=0.; eh=0.; hit=0.; dcg=0.
 for a,e,p,r in zip(starts[b>0],ends[b>0],b[b>0],before[b>0]):
  if p==0: continue
  m=e-a; j=np.arange(1,m+1,dtype=float)
  if r==0:
   # Probability of first positive at j: survival through j-1, then p/(m-j+1).
   jj=j[:m-p+1]; survival=np.r_[1.,np.cumprod((m-p-jj[:-1]+1)/(m-jj[:-1]+1))]; M=float(np.sum(survival*p/(m-jj+1)/(a+jj)))
  AP+=float((p/m)*np.sum((r+1+(j-1)*(p-1)/(m-1) if m>1 else np.full(m,r+1))/(a+j)))/P
  l=min(m,max(0,k-a))
  if l:
   eh+=l*p/m; dcg+=float((p/m)*np.sum(1/np.log2(a+np.arange(1,l+1)+1)))
   if r>0: hit=1.
   elif hit==0: hit=1.-float(np.prod((m-p-np.arange(l))/(m-np.arange(l)))) if l<=m-p else 1.
 return {'mrr':M,'average_precision':AP,'hits@10':hit,'recall@10':eh/P,'ndcg@10':dcg/np.sum(1/np.log2(np.arange(2,min(P,k)+2))),'auroc':float(roc_auc_score(labels,scores))}
