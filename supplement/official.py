"""Run with llmlingua==0.2.2, cached classifier and tiktoken encoding."""
from pathlib import Path
import sys,json,os,hashlib,time
os.environ['HF_HUB_OFFLINE']='1'
sys.path.insert(0,str(Path('02_BRACE_RAG_Source_Code').resolve()))
from brace_rag.baselines import baseline_b2_full_topk
from llmlingua import PromptCompressor
import torch
torch.set_num_threads(4)
out=Path(sys.argv[1])
pc=PromptCompressor(model_name='microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank',device_map='cpu',use_llmlingua2=True,model_config={'trust_remote_code':False})
rows=[json.loads(t) for t in next(Path('01_Recombined_Datasets').glob('test*')).read_text().splitlines()]
start=time.time()
for ds in ['hotpotqa','2wikimultihopqa','musique','triviaqa']:
 path=out/f'official-{ds}.txt'
 with path.open('w') as f:
  for i,r in enumerate([x for x in rows if x['dataset']==ds][:100]):
   text=baseline_b2_full_topk(r['passages'])
   s=pc.compress_prompt_llmlingua2([text],rate=0.33)['compressed_prompt']
   print(json.dumps([r['id'],s]),file=f,flush=True)
   if i%20==0:print(ds,i,round(time.time()-start,1),flush=True)
