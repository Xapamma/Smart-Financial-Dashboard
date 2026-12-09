"""Grouped real versus synthetic transaction weighting; no raw rows exported."""
import argparse, json, re, unicodedata
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib
MAP={'Mortgage':'Housing & Bills','Rent':'Housing & Bills','Utilities':'Housing & Bills','Entertainment':'Entertainment','Subscription':'Entertainment','Groceries':'Food & Dining','Restaurants':'Food & Dining','Personal Care':'Health & Wellness','Healthcare':'Health & Wellness','Shopping':'Shopping & Supplies','Fees':'Miscellaneous','Income':'Income','Transportation':'Transportation','Education':'Education','Transfer':'Transfer','Travel':'Travel & Lodging'}
CONFIGS={'synthetic_only':0.,'real_only':None,'real_25pct_of_synthetic':.25,'equal_total_weight':1.,'real_4x_synthetic':4.}
def key(s):
    s=unicodedata.normalize('NFKC',str(s)).casefold(); s=re.sub(r'^\s*\[(?:debit|credit)\]\s*','',s); s=re.sub(r'\d+',' NUM ',s); return ' '.join(re.findall(r'\w+',s))
def features():
    return FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=40000,sublinear_tf=True,dtype=np.float32)),('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=60000,sublinear_tf=True,dtype=np.float32))])
def classifier(): return SGDClassifier(loss='log_loss',alpha=3e-5,max_iter=30,tol=1e-3,random_state=42,average=True)
def load(root):
    r=pd.read_csv(root/'savanna_transactions.csv'); r['y']=r.main_category; r['g']=r.description.map(key); r['x']=r.type.str.lower()+' '+r.g
    s=pd.read_csv(root/'transactions-synthetic.csv'); s['y']=s.category.map(MAP); s=s.dropna(subset=['y']).copy(); s['g']=s.description.map(key); s['x']=s.description.str.extract(r'^\[(debit|credit)\]',expand=False).fillna('')+' '+s.g
    s=pd.concat([d.sample(min(500,len(d)),random_state=42) for _,d in s.groupby('category')],ignore_index=True)
    return r,s
def fit_group(r,s,v,configs):
    d=pd.concat([r,s],ignore_index=True); f=features(); X=f.fit_transform(d.x); V=f.transform(v.x); out={}
    for k,ratio in configs.items():
        if ratio is None:
            fr=features(); m=classifier(); m.fit(fr.fit_transform(r.x),r.y); out[k]=(m.predict(fr.transform(v.x)),fr,m)
        elif ratio==0:
            fs=features(); m=classifier(); m.fit(fs.fit_transform(s.x),s.y); out[k]=(m.predict(fs.transform(v.x)),fs,m)
        else:
            w=np.r_[np.full(len(r),ratio*len(s)/len(r)),np.ones(len(s))]; w/=w.mean(); m=classifier(); m.fit(X,d.y,sample_weight=w); out[k]=(m.predict(V),f,m)
    return out
def run(root,out,save_model):
    r,s=load(root); classes=sorted(r.y.unique()); preds={k:np.empty(len(r),dtype=object) for k in CONFIGS}; folds=[]
    for i,(tr,va) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(r,r.y,r.g)):
        a,b=r.iloc[tr],r.iloc[va]; ss=s[~s.g.isin(b.g)]; assert not set(a.g)&set(b.g); assert not set(ss.g)&set(b.g)
        row={'fold':i+1,'real_train':len(a),'real_validation':len(b),'synthetic_train':len(ss)}
        for k,(p,_,_) in fit_group(a,ss,b,CONFIGS).items():
            preds[k][va]=p; row[k]={'accuracy':accuracy_score(b.y,p),'macro_f1':f1_score(b.y,p,average='macro',labels=sorted(set(b.y)),zero_division=0)}
        folds.append(row); print('fold',i+1,{k:round(row[k]['macro_f1'],3) for k in CONFIGS},flush=True)
    result={'real_n':len(r),'real_groups':r.g.nunique(),'synthetic_sample_n':len(s),'synthetic_mapping':MAP,'excluded_synthetic_category':'Insurance (ambiguous mapping)','folds':folds,'models':{}}
    for k,p in preds.items():
        result['models'][k]={'accuracy':accuracy_score(r.y,p),'macro_f1':f1_score(r.y,p,labels=classes,average='macro',zero_division=0),'per_class':classification_report(r.y,p,labels=classes,output_dict=True,zero_division=0)}
    best=max(CONFIGS,key=lambda k:result['models'][k]['macro_f1']); result['best_exploratory_config']=best
    out.mkdir(parents=True,exist_ok=True); (out/'results.json').write_text(json.dumps(result,indent=2)); print('RESULT', {k:(round(v['accuracy'],4),round(v['macro_f1'],4)) for k,v in result['models'].items()},'best',best,flush=True)
    if save_model:
        _,f,m=fit_group(r,s,r.iloc[:1],{best:CONFIGS[best]})[best]; joblib.dump({'features':f,'model':m,'configuration':best},out/'PRIVATE_personal_bank.joblib',compress=3)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,default=Path(__file__).parent);p.add_argument('--save-private-model',action='store_true');a=p.parse_args();run(a.data_dir,a.output_dir,a.save_private_model)
