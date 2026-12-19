import sys,types,json,hashlib
from pathlib import Path
import numpy as np
stub=types.ModuleType('brace_rag.slm_engine')
stub.MLXLocalSLMEngine=None
sys.modules['brace_rag.slm_engine']=stub
import experiments.step4_run_main_and_ablations as m
import brace_rag.entropy_scheduler as es
from brace_rag.submodular_selector import *
from brace_rag.evaluation import evaluate_context_grounding
D=Path('01_Recombined_Datasets')
for name,h in json.loads((D/'dataset_split_manifest.json').read_text())['sha256_checksums'].items():
 assert hashlib.sha256((D/name).read_bytes()).hexdigest()==h
dev,test=[{json.loads(i)['id'] for i in next(D.glob(s+'*')).read_text().splitlines()} for s in ('dev','test')]
assert len(dev)==400 and len(test)==1600 and not dev&test
print('hashes and IDs verified')
cfg=m.load_calibrated_configs()
capture={}
def save(**kw):
 capture.update(kw)
 return select_submodular_evidence_set(**kw)
es.select_submodular_evidence_set=save
def compare():
 k=capture
 u,r,e=restricted_problem(k['units'],k['relevance_scores'],k['unit_embeddings'])
 b=k['token_budget'];c=k['cfg']
 a,z,cert=solve_exact_submodular_knapsack(u,r,e,b,c,max_candidates=20,max_nodes=500000)
 mat=build_similarity_and_coverage_matrices(u,r,e,c)
 def score(ix):
  assert compute_subset_token_cost(ix,u,c.deduplicate_cluster_headers)<=b and len(ix)<=c.max_units
  return evaluate_submodular_objective(ix,r,*mat,c.gamma_cov,c.lambda_red,u,c.doc_sat_threshold,c.doc_sat_exponent,True)
 assert abs(score(a)-z)<1e-5
 greedy=[score(select_submodular_evidence_set(u,r,e,b,c,enforce_early_stop=f)) for f in (True,False)]
 from exact import brute
 best,opt,count=brute(u,r,b,c,mat)
 assert abs(score(opt)-best)<1e-5
 assert cert and best>0 and abs(z-best)<1e-5
 ratios=[v/best for v in greedy]
 assert max(ratios)<=1+1e-12
 return [bool(cert),*[float(v) for v in ratios],float(z/best),count,opt]
with open('verification/provenance.jsonl','w') as out:
 for ds in m.DATASETS:
  rows=[]
  for i,it in enumerate(m.load_dataset_shard('test',ds)):
   rec=it['record'];p=rec['passages'];q=rec['question']
   v=es.run_brace_rag_refinement(q,it['units'],it['cross_probs'],it['dense_sims'],it['lex_scores'],it['unit_emb'],*cfg)
   sel=[[int(it['units'][j].doc_idx),int(it['units'][j].sent_idx)] for j in v.ordered_indices]
   sup=[j for j,t in enumerate(p) if t.get('is_supporting')]
   neg=m.baseline_b2_full_topk([t for t in p if not t.get('is_supporting')])
   hit=evaluate_context_grounding(neg,p,rec['answers'])['all_hop_recall']
   row=dict(id=rec['id'],ds=ds,selected=sel,gold=sup,complete=set(sup)<={j for j,s in sel},negative=hit,budget=v.allocated_budget,context=v.refined_context,ratio=compare() if i<50 else None)
   rows.append(row);print(json.dumps(row),file=out)
  print(ds,sum(v['complete'] for v in rows),sum(v['negative']>0 for v in rows),np.mean([v['ratio'][:5] for v in rows[:50]],0))
