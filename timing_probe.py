import json,time,platform,importlib.metadata as md,resource
import mlx.core as mx
import experiments.step2_extract_mps_features as f
import experiments.step4_run_main_and_ablations as m
import numpy as np
from pathlib import Path
assert f.torch.backends.mps.is_available()
gen=m.MLXLocalSLMEngine(m.PRIMARY_SLM,False)
bi=f.FastMPSBiEncoder(f.DENSE_REPO)
ce=f.FastMPSCrossEncoder(f.CROSS_REPO)
cfg=m.load_calibrated_configs()
def build(q,p):
 u=f.decompose_passages_to_units(p,use_discourse_anchoring=True)
 for s in u:
  s.token_count=gen.count_tokens(s.prompt_text)
  s.body_token_count=gen.count_tokens(s.raw_sentence)
  s.header_token_count=max(1,s.token_count-s.body_token_count)
 l=f.compute_lexical_bm25_scores(q,u)
 qv=bi.encode_texts([q],128)[0]
 ds=bi.encode_texts([s.scoring_text for s in u],160)@qv
 e=bi.encode_texts([s.raw_sentence for s in u],160).astype(np.float16).astype(np.float32)
 idx=m.compute_stage1_bridge_shortlist(q,u,ds,l,shortlist_k=36) if len(u)>36 else list(range(len(u)))
 cp=np.full(len(u),.002,dtype=np.float32)
 cp[idx]=ce.score_pairs([q]*len(idx),[u[i].scoring_text for i in idx],192)
 return m.run_brace_rag_refinement(q,u,cp,ds,l,e,*cfg).refined_context
def sync():
 f.sync_mps();mx.synchronize()
data=[json.loads(t) for t in next(Path('01_Recombined_Datasets').glob('test*')).read_text().splitlines()]
Path('verification/environment.json').write_text(json.dumps(dict(mac=platform.mac_ver()[0],python=platform.python_version(),packages={p:md.version(p) for p in ['mlx','mlx-lm','torch','transformers','numpy']}),indent=2))
with open('verification/profile.jsonl','w') as out:
 for ds in m.DATASETS:
  subset=[r for r in data if r['dataset']==ds]
  for i,r in enumerate([subset[-1]]+subset[:10]):
   p=r['passages'];q=r['question']
   for mode in (['BRACE','B2'] if i%2 else ['B2','BRACE']):
    sync();t=time.perf_counter()
    ctx=build(q,p) if mode=='BRACE' else m.baseline_b2_full_topk(p)
    sync();t1=time.perf_counter()
    ans=gen.answer_query(ctx,q,16)
    sync();t2=time.perf_counter()
    if i:
     print(json.dumps(dict(ds=ds,id=r['id'],method=mode,prep=1000*(t1-t),total=1000*(t2-t),prompt=ans.prompt_tokens,completion=ans.completion_tokens,mlxGiB=ans.peak_memory_gb,pred=ans.answer_text,**m.evaluate_prediction(ans.answer_text,r['answers']))),file=out,flush=True)
  print(ds,'done')
print('process high water RSS bytes',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
