"""Run from a locally reconstructed BRACE-RAG checkout root; pass private results directory, annotations file and output CSV."""
from pathlib import Path
import json,sys,csv,hashlib
from check_score import score,records
D=Path(sys.argv[1])
gold=json.loads(Path(sys.argv[2]).read_text())
V=Path('verification')
prov={a['id']:a for a in records(V/'provenance.jsonl')}
dslist=['hotpotqa','2wikimultihopqa','musique','triviaqa']
data=list(records(next(Path('01_Recombined_Datasets').glob('test*'))))
out=[]
order={i:j for j,i in enumerate(sorted(prov))}
for ds in dslist:
 rows=[r for r in data if r['dataset']==ds]
 main=list(records(V/f'main_BRACE_RAG_{ds}.jsonl'))
 assert len(main)==len(rows)==400
 def add(k,i,r,hit='',N=''):
  t=rows[i];uid=t['id']
  em,f1=score(r['prediction'],t['answers'])
  assert abs(em-r['em'])<1e-6 and abs(f1-r['f1'])<1e-6
  p=prov[uid];a=b=''
  if k in ['main','rank','order','fixed','hard','256','384','512']:
   sel=set(map(tuple,(p if k=='main' else r)['selected']))
   if ds!='triviaqa':a=int(set(p['gold'])<={x for x,y in sel})
   if uid in gold:b=int(set(map(tuple,gold[uid]))<=sel)
   if k=='order':assert sel==set(map(tuple,p['selected']))
   if k=='hard':assert r['cap']==p['budget'] and sel<=set(map(tuple,p['selected']))
   if k!='main':
    assert r['unchanged']==(hashlib.sha256(p['context'].encode()).hexdigest()==r['sha256'])
    if r['origin']=='main':assert r['prediction']==main[i]['prediction']
  out.append([ds,i+1,order[uid],k,em,r['f1'],r['context_tokens'],p['budget'] if k=='main' else r.get('cap'),a,b,r.get('origin',''),hit,N])
 for i,r in enumerate(main):
  assert rows[i]['id']==r['id']
  add('main',i,r)
 b2=list(records(V/f'main_B2_FullTopK_{ds}.jsonl'))
 assert len(b2)==400
 for i,r in enumerate(b2):
  assert rows[i]['id']==r['id']
  add('main_b2',i,r)
 for k in ['rank','fixed','order','hard','256','384','512','official','pool']:
  rec=list(records(D/f'{k}_{ds}.jsonl')) if (D/f'{k}_{ds}.jsonl').exists() else []
  assert len(rec)==(100 if k=='official' else (0 if ds=='triviaqa' else 50) if k=='pool' else 400),(k,ds,len(rec))
  for i,r in enumerate(rec):
   assert rows[i]['id']==r['id']
   if k=='pool':
    for j in ['b2','brace']:add(j,i,r[j],int(r['hit']),r['N'])
   else:add(k,i,r)
with open(sys.argv[3],'w') as f:
 w=csv.writer(f)
 w.writerow('dataset position order method EM F1 tokens cap sources sentences origin retrieved corpus'.split())
 w.writerows(out)
