import os,sys,json,hashlib
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
sys.path.insert(0,str(Path('02_BRACE_RAG_Source_Code').resolve()))
import experiments.step4_run_main_and_ablations as m
out=Path(sys.argv[1])
engine=m.MLXLocalSLMEngine(m.PRIMARY_SLM,False)
rows=[json.loads(t) for t in next(Path('01_Recombined_Datasets').glob('test*')).read_text().splitlines()]
for ds in m.DATASETS:
 pairs=[json.loads(line) for line in (out/f'official-{ds}.txt').read_text().splitlines()]
 data=[r for r in rows if r['dataset']==ds][:100]
 assert len(pairs)==100 and [i for i,s in pairs]==[r['id'] for r in data]
 outputs=engine.answer_batch([s for i,s in pairs],[r['question'] for r in data],max_new_tokens=16,batch_size=24)
 with (out/f'official_{ds}.jsonl').open('x') as f:
  for (i,s),r,g in zip(pairs,data,outputs):
   print(json.dumps(dict(id=i,sha256=hashlib.sha256(s.encode()).hexdigest(),prediction=g.answer_text,context_tokens=g.context_tokens,**m.evaluate_prediction(g.answer_text,r['answers']))),file=f)
 print(ds,len(outputs),flush=True)
