"""Additional BM25 questions 51–400 per dataset. Run from a locally reconstructed BRACE-RAG root with one output directory."""
from pathlib import Path
import sys,os,json,re,hashlib,time
os.environ['HF_HUB_OFFLINE']='1'
sys.path.insert(0,str(Path('02_BRACE_RAG_Source_Code').resolve()))
from rank_bm25 import BM25Okapi
from brace_rag.baselines import format_passage_chunk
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
def tokens(s):return re.findall('[a-z0-9]+',s.lower()) or ['_']
def key(p):return format_passage_chunk(p,0)
data=[json.loads(t) for t in next(Path('01_Recombined_Datasets').glob('test*')).read_text().splitlines()]
out=Path(sys.argv[1])
out.mkdir(exist_ok=True)
for ds in ['hotpotqa','2wikimultihopqa','musique']:
 if (out/f"extension_{ds}.jsonl").exists():
  assert len((out/f"extension_{ds}.jsonl").read_text().splitlines())==350
  continue
 rows=[r for r in data if r['dataset']==ds]
 assert len(rows)==400
 corpus={}
 for row in rows:
  for p in row['passages']:
   corpus.setdefault(key(p),{k:v for k,v in p.items() if k in ('title','sentences','text')})
 pool=sorted(corpus)
 idx=BM25Okapi([tokens(t) for t in pool],k1=1.5,b=0.75)
 result=[]
 texts=[[],[]]
 for j,row in enumerate(rows[50:]):
  if j%50==0:print(ds,j,flush=True)
  q=row['question']
  docs=[pool[i] for i in np.argsort(-idx.get_scores(tokens(q)),kind='stable')[:10]]
  passages=[corpus[t] for t in docs]
  gold={key(p) for p in row['passages'] if p['is_supporting']}
  assert gold
  result.append(dict(id=row['id'],N=len(pool),hit=gold<=set(docs)))
  texts[0].append(m.baseline_b2_full_topk(passages))
  texts[1].append(build(q,passages))
 for tag,contexts in zip(['b2','brace'],texts):
  outputs=gen.answer_batch(contexts,[r['question'] for r in rows[50:]],max_new_tokens=16,batch_size=24)
  for t,x,r,g in zip(result,contexts,rows[50:],outputs):
   t[tag]=dict(sha256=hashlib.sha256(x.encode()).hexdigest(),context_tokens=g.context_tokens,prediction=g.answer_text,**m.evaluate_prediction(g.answer_text,r['answers']))
 with (out/f'extension_{ds}.jsonl').open('x') as dest:
  for t in result:print(json.dumps(t),file=dest)
 print(ds,len(pool),sum(r['hit'] for r in result),flush=True)
