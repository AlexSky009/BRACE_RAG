"""Use Python 3 from the repository root. Reads benchmark labels separately from prediction logs."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,string,json,re
def records(p):
 with p.open() as f:
  for row in f:yield json.loads(row)
strip_punct=str.maketrans('', '', string.punctuation)
def tokenize(x):
 return re.sub(r'\b(?:an|a|the)\b',' ',x.lower().translate(strip_punct)).split()
def score(pred,gold):
 first=next((s.strip() for s in pred.splitlines() if s.strip()),'')
 pred=re.sub(r'^(?:final\s+answer|the\s+answer\s+is|answer)\s*[:-]\s*','',first,flags=re.I)
 p=tokenize(pred.strip().rstrip('.').strip().strip('"').strip("'"))
 em=f=0
 for g in gold:
  t=tokenize(g)
  if p==t:return (100,100)
  if ' '.join(p) in ['yes','no','noanswer'] or ' '.join(t) in ['yes','no','noanswer']:continue
  f=max(f,200*sum((Counter(p)&Counter(t)).values())/(len(p)+len(t)))
 return em,f
