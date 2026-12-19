"""Run from a locally reconstructed BRACE-RAG checkout root with cached models. Give a fresh output directory."""
import os,sys,json,time,hashlib
from pathlib import Path
import numpy as np
os.environ['HF_HUB_OFFLINE']='1'
sys.path.insert(0,str(Path('02_BRACE_RAG_Source_Code').resolve()))
import experiments.step4_run_main_and_ablations as m
import brace_rag.entropy_scheduler as es
out=Path(sys.argv[1])
out.mkdir(exist_ok=True)
start=time.time()
cfg=m.load_calibrated_configs()
engine=m.MLXLocalSLMEngine(m.PRIMARY_SLM,False)
original=es.select_submodular_evidence_set
state={}
def capture(**kwargs):
 state.update(kwargs)
 return original(**kwargs)
es.select_submodular_evidence_set=capture
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def read(p):return [json.loads(x) for x in p.read_text().splitlines()]
v=Path('verification')
prov={a['id']:a for a in read(v/'provenance.jsonl')}
for ds in m.DATASETS:
 items=m.load_dataset_shard('test',ds)
 refs=read(v/f'main_BRACE_RAG_{ds}.jsonl')
 assert len(items)==len(refs)==400
 contexts={k:[] for k in ['rank','fixed','order','hard','256','384','512']}
 for x,ref in zip(items,refs):
  q=x['record']['question'];u=x['units']
  res=es.run_brace_rag_refinement(q,u,x['cross_probs'],x['dense_sims'],x['lex_scores'],x['unit_emb'],*cfg)
  assert x['record']['id']==ref['id'] and engine.count_tokens(res.refined_context)==ref['context_tokens']
  a=prov[ref['id']]
  assert a['context']==res.refined_context and a['budget']==res.allocated_budget
  r=state['relevance_scores']
  def render(ix):return es.render_scheduled_units(es.schedule_coherent_u_order(ix,u,r),u) if ix else ''
  def save(k,ix,text,cap=None):
   contexts[k].append((text,dict(id=ref['id'],sha256=sha(text),cap=cap,unchanged=text==res.refined_context,selected=[[int(u[j].doc_idx),int(u[j].sent_idx)] for j in ix])))
  ids=np.argsort(-r)[:16].tolist()
  ix=min([ids[:i+1] for i in range(len(ids))],key=lambda t:abs(engine.count_tokens(render(t))-ref['context_tokens']))
  save('rank',ix,render(ix))
  groups={}
  for i in res.ordered_indices:groups.setdefault(u[i].doc_idx,[]).append(i)
  ix=[i for g in sorted(groups.values(),key=lambda g:-max(r[j] for j in g)) for i in g]
  save('order',ix,es.render_scheduled_units(ix,u))
  for k in ['fixed','hard','256','384','512']:
   cap=res.allocated_budget if k=='hard' else 340 if k=='fixed' else int(k)
   ix=list(res.selected_indices if k=='hard' else original(**dict(state,token_budget=cap)))
   if k!='fixed':
    while ix and engine.count_tokens(render(ix))>cap:ix.pop()
   save(k,ix,render(ix),int(cap))
 print(ds,'built',round(time.time()-start),flush=True)
 for k,ctx in contexts.items():
  path=out/f'{k}_{ds}.jsonl'
  old=read(v/f'control_{k}_{ds}.jsonl') if k in ['rank','order','fixed'] else []
  pending=[i for i,(s,t) in enumerate(ctx) if i>=len(old) and not t['unchanged']]
  gens=dict(zip(pending,engine.answer_batch([ctx[i][0] for i in pending],[items[i]['record']['question'] for i in pending],max_new_tokens=16,batch_size=24))) if pending else {}
  with path.open('x') as f:
   for i,(s,t) in enumerate(ctx):
    n=engine.count_tokens(s)
    if k not in ['rank','order','fixed']:assert n<=t['cap']
    if i<len(old):
     assert old[i]['id']==t['id'] and old[i]['context_tokens']==n
     pred=old[i]['prediction'];origin='control'
    elif t['unchanged']:pred=refs[i]['prediction'];origin='main'
    else:pred=gens[i].answer_text;origin='batch';assert n==gens[i].context_tokens
    print(json.dumps(dict(**t,origin=origin,context_tokens=n,prediction=pred,**m.evaluate_prediction(pred,items[i]['record']['answers']))),file=f)
  print(ds,k,len(pending),round(time.time()-start),flush=True)
