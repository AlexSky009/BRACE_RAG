import csv,json,numpy as np
from pathlib import Path
def results():
 def read(f):return list(csv.DictReader((Path(__file__).parent/f).open()))
 def idx(v):return v['dataset'],int(v['position'])
 rows=read('scores.csv')
 maps=[{idx(v):v for v in rows if v['method']==m} for m in ['main','rank','main_b2']]
 extra={idx(v):v for v in read('comparators.csv')}
 assert len(extra)==1600 and all(m.keys()==extra.keys() for m in maps)
 ids=sorted(extra,key=lambda i:int(maps[0][i]['order']))
 data={k:np.array([[float(m[i][a]) for a in ['F1','tokens']] for i in ids]) for k,m in zip(['BRACE-RAG','Rank','B2'],maps)}
 for k in ['MMR','B10']:data[k]=np.array([[float(extra[i][k+'_'+a]) for a in ['F1','tokens']] for i in ids])
 res={}
 for ds in ['All','hotpotqa','2wikimultihopqa','musique','triviaqa']:
  take=[i for i,t in enumerate(ids) if ds=='All' or t[0]==ds]
  res[ds]={}
  for k,y in data.items():
   x=data['BRACE-RAG'][take,0]-y[take,0]
   rng=np.random.default_rng(20261202)
   b=np.concatenate([rng.choice(x,(500,len(x))).mean(1) for _ in range(20)])
   res[ds][k]=dict(f1=y[take,0].mean(),tokens=y[take,1].mean(),delta=x.mean(),ci=np.percentile(b,[2.5,97.5]).tolist(),wins=int((x>1e-9).sum()),losses=int((x< -1e-9).sum()))
 return res
if __name__=='__main__':print(json.dumps(results(),indent=2))
