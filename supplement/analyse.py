"""Recompute paired results directly from scores.csv. NumPy and Python standard library only."""
import csv,json,sys
from collections import Counter,defaultdict
import numpy as np
data=defaultdict(dict)
for a in csv.DictReader(open(sys.argv[1])):
 k=a['method'];i=a['dataset'],int(a['position'])
 assert i not in data[k]
 data[k][i]=a
def boot(x):
 x=np.asarray(x,dtype=float)
 rng=np.random.default_rng(20261202)
 y=np.hstack([rng.choice(x,(500,len(x))).mean(1) for _ in range(20)])
 return [float(x.mean()),*np.percentile(y,[2.5,97.5]).tolist(),float((1+sum(abs(y-x.mean())>=abs(x.mean())))/10001)]
def stats(k,ref='main',ids=None):
 v=data[k]; w=data[ref]
 ids=sorted(v if ids is None else ids,key=lambda i:int(v[i]["order"]))
 def col(a):return [float(v[i][a]) for i in ids if v[i][a]!='']
 def diff(a):return [float(w[i][a])-float(v[i][a]) for i in ids if v[i][a]!='']
 caps=col('cap')
 assert len(caps) in (0,len(ids))
 return dict(n=len(ids),em=float(np.mean(col('EM'))),f1=float(np.mean(col('F1'))),tokens=float(np.mean(col('tokens'))),length_gap=float(np.mean(np.abs(diff('tokens')))),delta=boot(diff('F1')),sources=sum(col('sources')),sentences=sum(col('sentences')),max_tokens=max(col('tokens')),over=sum(x>y for x,y in zip(col('tokens'),caps)) if caps else None,empty=col('tokens').count(0),origins=Counter(v[i]['origin'] for i in ids),retrieved=sum(col('retrieved')))
res={}
for k in ['main','main_b2','rank','fixed','order','hard','256','384','512']:
 assert len(data[k])==1600 and data[k].keys()==data['main'].keys()
 res[k]=stats(k)
 if k in ['hard','256','384','512']:
  assert all(float(a['tokens'])<=float(a['cap']) for a in data[k].values())
assert res['main']['over']==423
assert all(a['cap']==data['hard'][i]['cap'] for i,a in data['main'].items())
for ds in sorted({i[0] for i in data['main']})+['multihop']:
 ids=[i for i in data['main'] if i[0]==ds or (ds=='multihop' and i[0]!='triviaqa')]
 for k in ['main','rank','main_b2']:
  res[k+'_'+ds]=stats(k,ids=ids)
assert res['main']['sources']==1029 and res['main']['sentences']==656
assert res['hard']['origins']['batch']==423
for ks in [['rank','fixed','order'],['hard','256','384','512']]:
 high=0
 for j,k in enumerate(sorted(ks,key=lambda k:res[k]['delta'][3])):
  high=max(high,min(1,res[k]['delta'][3]*(len(ks)-j)))
  res[k]['adjusted']=high
for k in ['rank','fixed','order']:
 for suffix,c in [('old',True),('new',False)]:
  res[k+'_'+suffix]=stats(k,ids=[i for i in data[k] if (i[1]<=100)==c])
for k in ['rank','hard']:
 ids=[i for i,v in data[k].items() if v['sentences']!='']
 diff=[int(data['main'][i]['sentences'])-int(data[k][i]['sentences']) for i in sorted(ids,key=lambda i:int(data[k][i]["order"]))]
 res[k]['retention_delta']=boot(np.array(diff)*100)
 res[k]['paired_counts']=Counter(diff)
 ids=[i for i,v in data[k].items() if v['sources']!='']
 diff=[int(data['main'][i]['sources'])-int(data[k][i]['sources']) for i in sorted(ids,key=lambda i:int(data[k][i]["order"]))]
 res[k]['passage_delta']=boot(np.array(diff)*100)
 res[k]['passage_counts']=Counter(diff)
assert len(data['official'])==400 and len(data['brace'])==len(data['b2'])==150
res['official']=stats('official')
res['matched']=stats('main',ids=data['official'])
for k in ['brace','b2']:
 res[k]=stats(k,'brace')
 for hit in ['1','0']:
  res[k+hit]=stats(k,'brace',[i for i,r in data[k].items() if r['retrieved']==hit])
for ds in sorted({i[0] for i in data['brace']}):
 v=data['brace']
 res[ds]=[int(next(r['corpus'] for i,r in v.items() if i[0]==ds)),sum(int(r['retrieved']) for i,r in v.items() if i[0]==ds)]
# Table S4. Keep the same annotated questions for both paired contrasts.
ids = sorted((i for i, row in data["main"].items() if row["sentences"] != ""),
             key=lambda i: int(data["main"][i]["order"]))
assert Counter(i[0] for i in ids) == {"hotpotqa":400, "2wikimultihopqa":400}
res["same800"] = {"n":len(ids)}
for field in ("sources", "sentences"):
    a, b = (np.array([int(data[k][i][field]) for i in ids]) for k in ("main", "rank"))
    assert all(set(x) <= {0,1} for x in (a,b))
    res["same800"][field] = dict(main=int(a.sum()), rank=int(b.sum()),
        main_only=int((a>b).sum()), rank_only=int((a<b).sum()), delta=boot(100*(a-b)))
assert res["same800"]["sentences"]["delta"] == res["rank"]["retention_delta"]
assert data["brace"].keys() == data["b2"].keys()
res["retrieval_length_reduction_pct"] = 100*(1-res["brace"]["tokens"]/res["b2"]["tokens"])
print(json.dumps(res,indent=2))
