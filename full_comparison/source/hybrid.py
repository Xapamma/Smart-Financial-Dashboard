"""Personal merchant memory, with conservative abstention. No merchant category rules."""
import re,unicodedata
from collections import Counter,defaultdict
import numpy as np,pandas as pd
from previous import key
ALIASES=[('costco fuel',r'\bcostco\s+(?:gas|fuel)\b'),('costco retail',r'\bcostco\b'),('walmart fuel',r'\b(?:wal[ -]?mart|wm superc)\b.*\b(?:gas|fuel)\b'),('walmart retail',r'\b(?:wal[ -]?mart|wm superc)\b'),('amazon prime',r'\bamazon\s+prime\b'),('amazon retail',r'\b(?:amazon|amzn)\b'),('maverik',r'\bmaverik\b'),('chevron',r'\bchevron\b'),('mcdonalds',r"\bmcdonald['’]?s\b"),('panda express',r'\bpanda express\b'),('taco bell',r'\btaco bell\b'),('wendys',r"\bwendy['’]?s\b"),('cold stone',r'\bcold\s*st(?:one|n)\b'),('home depot',r'\bhome depot\b'),('robinhood',r'\brobinhood\b'),('tmobile',r'\bt[ -]?mobile\b'),('chipotle',r'\bchipotle\b'),('byu creamery',r'\bbyu creamery\b'),('target',r'\btarget\b'),('starbucks',r'\bstarbucks\b')]
PREFIX=re.compile(r'^\s*(?:(?:\[(?:debit|credit)\]|recurring|debit purchase|credit purchase|pos purchase|purchase|visa|withdrawal|deposit|ach|card purchase|checkcard)\s*[-:*#]*\s*)+',re.I)
GENERIC=set('transfer payment deposit withdrawal credit debit card num ach online mobile adjustment check atm share from to fee interest dividend direct visa ppd xx'.split())
def merchant(d):
 s=unicodedata.normalize('NFKC',str(d)).casefold()
 for alias,p in ALIASES:
  if re.search(p,s):return alias
 s=PREFIX.sub('',s);s=re.split(r'\b(?:type|id|card|trace|ref|ppd)\s*:|\s+#|\d|\*',s,maxsplit=1)[0];w=re.findall(r'[a-z]+',s)
 return ' '.join(w[:2]) if w and w[0] not in GENERIC and len(w[0])>=3 else ''
def group(d):
 m=merchant(d);m=m.split()[0] if m.startswith(('costco ','walmart ','amazon ')) else m
 return 'merchant:'+m if m else 'description:'+key(d)
def fit_memory(rows):
 counts=defaultdict(Counter)
 for d,t,y in zip(rows.description,rows.type,rows.main_category):
  m=merchant(d)
  if m:counts[(m,str(t).lower())][y]+=1
 return {k:(next(iter(v)),sum(v.values())) for k,v in counts.items() if len(v)==1 and sum(v.values())>=3}
def hybrid_predict(frame,bundle,threshold=.8):
 if not 0<=threshold<=1:raise ValueError('threshold must be in [0,1]')
 out=frame.copy();cols=['suggested_main_category','model_score','prediction_source','review_priority','history_support']
 if set(cols)&set(out.columns):raise ValueError('prediction columns already exist')
 if 'description' not in out:raise ValueError('description required')
 if out.empty:
  for c in cols:out[c]=pd.Series(dtype=object)
  return out
 desc=out.description.fillna('').astype(str);typ=out.get('type',pd.Series('',index=out.index)).fillna('').astype(str).str.lower().str.strip();inferred=desc.str.extract(r'^\s*\[(debit|credit)\]',flags=re.I,expand=False).fillna('').str.lower();typ=typ.where(typ.isin(['debit','credit']),inferred)
 f,m=bundle['features'],bundle['model'];X=f.transform(typ+' '+desc.map(key));p=m.predict(X);scores=m.predict_proba(X).max(axis=1);results=[]
 for d,t,c,q in zip(desc,typ,p,scores):
  if not d.strip():results.append((None,np.nan,'missing','review',0));continue
  hit=bundle['memory'].get((merchant(d),t))
  if hit:
   label,n=hit;results.append((label,q,'history_agrees' if label==c else 'history_override','normal' if label==c and q>=threshold else 'review',n))
  else:results.append((c,q,'ml','normal' if q>=threshold else 'review',0))
 for j,c in enumerate(cols):out[c]=[x[j] for x in results]
 return out
