"""Three additional paired controls, first 100 items per dataset."""
from pathlib import Path
import numpy as np,json
import experiments.step4_run_main_and_ablations as m
import brace_rag.entropy_scheduler as es
out=Path('verification')
cfg=m.load_calibrated_configs()
engine=m.MLXLocalSLMEngine(m.PRIMARY_SLM,False)
original=es.select_submodular_evidence_set
state={}
def capture(**kwargs):
 state.update(kwargs)
 return original(**kwargs)
es.select_submodular_evidence_set=capture
for ds in m.DATASETS:
 items=m.load_dataset_shard('test',ds)[:100]
 reference=[json.loads(l) for l in (out/f'main_BRACE_RAG_{ds}.jsonl').read_text().splitlines()][:100]
 contexts={k:[] for k in ('rank','fixed','order')}
 for x,ref in zip(items,reference):
  q=x['record']['question'];u=x['units']
  res=es.run_brace_rag_refinement(q,u,x['cross_probs'],x['dense_sims'],x['lex_scores'],x['unit_emb'],*cfg)
  assert x['record']['id']==ref['id'] and engine.count_tokens(res.refined_context)==ref['context_tokens']
  r=state['relevance_scores']
  def render(indices):
   return es.render_scheduled_units(es.schedule_coherent_u_order(indices,u,r),u)
  indices=np.argsort(-r)[:16].tolist()
  candidates=[render(indices[:i+1]) for i in range(len(indices))]
  contexts['rank'].append(min(candidates,key=lambda s:abs(engine.count_tokens(s)-ref['context_tokens'])))
  contexts['fixed'].append(render(original(**dict(state,token_budget=340))))
  groups={}
  for i in res.ordered_indices:groups.setdefault(u[i].doc_idx,[]).append(i)
  ordered=sorted(groups.values(),key=lambda g:-max(r[i] for i in g))
  contexts['order'].append(es.render_scheduled_units([i for group in ordered for i in group],u))
 for k,ctx in contexts.items():
  gens=engine.answer_batch(ctx,[x['record']['question'] for x in items],max_new_tokens=16,batch_size=24)
  with open(out/f'control_{k}_{ds}.jsonl','w') as f:
   for x,g in zip(items,gens):
    t=x['record']
    print(json.dumps(dict(id=t['id'],prediction=g.answer_text,context_tokens=g.context_tokens,gold_answers=t['answers'],**m.evaluate_prediction(g.answer_text,t['answers']))),file=f)
  print(ds,k)
