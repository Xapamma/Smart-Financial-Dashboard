"""Reconstructed runner for the saved five-method combined-data protocol.

This source is reconstructed after scratch maintenance. A new execution verifies
the saved report; new detailed logs belong to that verification run, not Dec 8.
"""
import argparse,gc,json,time,warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from previous import features
from hybrid import fit_memory,merchant
from run_dataset_comparison import dump,sha256

METHODS=['sgd_logistic','tfidf_knn','embedding_knn','random_forest','neural_network']
GRID={'sgd_logistic':[{'alpha':a} for a in [1e-5,3e-5,1e-4]],
      'tfidf_knn':[{'n_neighbors':k} for k in [3,7,15]],
      'embedding_knn':[{'n_neighbors':k} for k in [3,7,15]],
      'random_forest':[{'min_samples_leaf':3,'max_depth':12},{'min_samples_leaf':3,'max_depth':24},{'min_samples_leaf':8,'max_depth':16}],
      'neural_network':[{'hidden_layer_sizes':[64],'alpha':.001},{'hidden_layer_sizes':[128],'alpha':.001},{'hidden_layer_sizes':[64],'alpha':.01}]}
DATA=None;EMBED=None;ROOT=None

def initialize(root):
    global DATA,EMBED,ROOT
    ROOT=Path(root);DATA=pd.read_pickle(ROOT/'private/prepared_frames.pkl');EMBED=np.load(ROOT/'private/embeddings.npy',mmap_mode='r')
def score(y,p):
    return {'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=sorted(set(y)),average='macro',zero_division=0)),
            'test_rows':len(y),'observed_classes':len(set(y))}
def filter_sources(sources,test,family=False):
    result={}
    for name,f in sources.items():
        mask=~f.g.isin(test.g)
        if family:mask&=~f.family.isin(test.family)
        result[name]=f[mask]
        assert not set(result[name].g)&set(test.g)
        if family:assert not set(result[name].family)&set(test.family)
    return result
def combine(real,sources):
    d=pd.concat([real,sources['current'],sources['mitul']],ignore_index=True)
    w=np.r_[np.ones(len(real)),np.full(len(sources['current']),.5*len(real)/len(sources['current'])),np.full(len(sources['mitul']),.5*len(real)/len(sources['mitul']))]
    assert np.isclose(w[:len(real)].sum(),w[len(real):].sum())
    return d,w/w.mean()
def inner_split(train,chronological):
    if chronological:
        date=pd.to_datetime(train.date);cut=date.sort_values().iloc[int(len(train)*.8)]
        a,b=train[date<cut],train[date>=cut];assert pd.to_datetime(a.date).max()<pd.to_datetime(b.date).min()
        return a,b,'date'
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=314)
    a,b=next(cv.split(train,train.y,train.family));a,b=train.iloc[a],train.iloc[b]
    assert not set(a.family)&set(b.family)
    return a,b,'merchant_family'
def neighbors(x,v,k):
    n=NearestNeighbors(n_neighbors=k,metric='cosine',algorithm='brute',n_jobs=1).fit(x)
    with config_context(working_memory=128):return n.kneighbors(v)
def votes(distance,index,y,weights,k):
    classes,codes=np.unique(np.asarray(y),return_inverse=True);distance=np.maximum(distance[:,:k],0);index=index[:,:k]
    zero=distance<=1e-7;near=np.where(zero.any(axis=1,keepdims=True),zero.astype(float),1/np.maximum(distance,1e-7))
    weight=near*weights[index];vote=np.zeros((len(index),len(classes)))
    np.add.at(vote,(np.repeat(np.arange(len(index)),k),codes[index].ravel()),weight.ravel())
    assert np.all(vote.sum(axis=1)>0)
    probability=vote/vote.sum(axis=1,keepdims=True)
    return classes[probability.argmax(axis=1)],probability.max(axis=1)
def model(method,p):
    if method=='sgd_logistic':return SGDClassifier(loss='log_loss',average=True,alpha=p['alpha'],max_iter=200,tol=.001,random_state=42)
    if method=='random_forest':return RandomForestClassifier(n_estimators=80,max_features='sqrt',max_samples=.2,min_samples_leaf=p['min_samples_leaf'],max_depth=p['max_depth'],random_state=42,n_jobs=2)
    if method=='neural_network':return MLPClassifier(hidden_layer_sizes=tuple(p['hidden_layer_sizes']),alpha=p['alpha'],learning_rate_init=.001,batch_size=512,max_iter=100,early_stopping=False,tol=.001,n_iter_no_change=10,random_state=42)
    raise ValueError(method)
def fit_predict(method,p,x,v,y,weight):
    m=model(method,p)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');m.fit(x,y,sample_weight=weight)
    prob=m.predict_proba(v)
    return m.classes_[prob.argmax(axis=1)],prob.max(axis=1),[str(w.message) for w in caught]
def history(train,test,p):
    memory=fit_memory(train);h=np.asarray(p,dtype=object).copy();sources=[]
    for i,(d,t,label) in enumerate(zip(test.description,test.type,p)):
        hit=memory.get((merchant(d),str(t).lower()))
        if hit:h[i]=hit[0];sources.append('history_agrees' if hit[0]==label else 'history_override')
        else:sources.append('ml')
    return h,np.asarray(sources)
def embedding(frame):return np.asarray(EMBED[frame.embedding_row.to_numpy()],dtype=np.float32)

def job_frames(job):
    name,fold,tr,te=job;real=DATA['personal']
    train,test=(real,DATA['moneydata']) if name=='moneydata' else (real.iloc[tr],real.iloc[te])
    sources=filter_sources(DATA['sources'],test,name=='merchant_grouped')
    a,b,kind=inner_split(train,name=='chronological');inner_sources=filter_sources(sources,b,True)
    if name!='moneydata':
        assert not set(a.index)&set(test.index);assert not set(b.index)&set(test.index)
    d,w=combine(train,sources);di,wi=combine(a,inner_sources)
    return train,test,sources,a,b,inner_sources,d,w,di,wi,kind

def run_job(job):
    name,fold,_,_=job;out=ROOT/'output';private=ROOT/'private'
    train,test,sources,a,b,inner_sources,d,w,di,wi,kind=job_frames(job)
    print('START',name,fold,'personal',len(train),len(test),'combined',len(d),flush=True)
    lexical_inner=lexical_val=lexical_outer=lexical_test=None
    embedded_inner=embedded_val=embedded_outer=embedded_test=None
    result=[]
    for method in METHODS:
        path=out/f'method_{name}_{fold}_{method}.json';pred_path=private/f'predictions_{name}_{fold}_{method}.pkl'
        if path.exists() and pred_path.exists():result.append(json.loads(path.read_text()));continue
        start=time.time();lexical=method in ['sgd_logistic','tfidf_knn']
        if lexical and lexical_inner is None:
            f=features();lexical_inner=f.fit_transform(di.x);lexical_val=f.transform(b.x)
            f=features();lexical_outer=f.fit_transform(d.x);lexical_test=f.transform(test.x);del f
        if not lexical and embedded_inner is None:
            embedded_inner,embedded_val,embedded_outer,embedded_test=embedding(di),embedding(b),embedding(d),embedding(test)
        ix,vx,ox,tx=(lexical_inner,lexical_val,lexical_outer,lexical_test) if lexical else (embedded_inner,embedded_val,embedded_outer,embedded_test)
        if method=='neural_network':
            scale_i=StandardScaler().fit(ix,sample_weight=wi);scale_o=StandardScaler().fit(ox,sample_weight=w)
            ix,vx=scale_i.transform(ix),scale_i.transform(vx);ox,tx=scale_o.transform(ox),scale_o.transform(tx)
        if method.endswith('knn'):dist,inds=neighbors(ix,vx,15)
        candidates=[]
        for i,parameters in enumerate(GRID[method]):
            t=time.time()
            if method.endswith('knn'):p,q=votes(dist,inds,di.y,wi,parameters['n_neighbors']);caught=[]
            else:p,q,caught=fit_predict(method,parameters,ix,vx,di.y,wi)
            row={'candidate':i,'parameters':parameters,**score(b.y,p),'warnings':caught,'seconds':time.time()-t};candidates.append(row)
            print('TUNE',name,fold,method,i,round(row['macro_f1'],4),'seconds',round(row['seconds'],1),flush=True)
        best=max(range(3),key=lambda i:candidates[i]['macro_f1']);selected=GRID[method][best]
        if method.endswith('knn'):
            distance,index=neighbors(ox,tx,selected['n_neighbors']);p,q=votes(distance,index,d.y,w,selected['n_neighbors']);caught=[]
        else:p,q,caught=fit_predict(method,selected,ox,tx,d.y,w)
        h,origin=(p,np.repeat('ml',len(test))) if name=='moneydata' else history(train,test,p)
        prediction=pd.DataFrame({'row_id':test.index,'y':test.y.to_numpy(),'ml':p,'hybrid':h,'score':q,'history_source':origin,'evaluation':name,'fold':fold,'method':method})
        prediction.to_pickle(pred_path)
        record={'evaluation':name,'fold':fold,'method':method,'personal_train_rows':len(train),'personal_test_rows':len(test),
            'source_train_rows':{k:len(v) for k,v in sources.items()},'combined_train_rows':len(d),
            'inner_personal_train_rows':len(a),'inner_personal_validation_rows':len(b),'inner_split_kind':kind,
            'inner_source_rows':{k:len(v) for k,v in inner_sources.items()},'selected_candidate':best,'selected_parameters':selected,
            'candidates':candidates,'warnings':caught,'ml':score(test.y,p),'hybrid':score(test.y,h),
            'history_hits':int(np.sum(origin!='ml')),'history_overrides':int(np.sum(origin=='history_override')),
            'seconds':time.time()-start,'private_prediction_file':pred_path.name}
        dump(path,record);result.append(record);print('DONE',name,fold,method,record['ml'],flush=True)
        if method=='tfidf_knn':lexical_inner=lexical_val=lexical_outer=lexical_test=None
        gc.collect()
    return result

def jobs():
    real=DATA['personal'];result=[];manifest=[]
    for name,col in [('description_grouped','g'),('merchant_grouped','family')]:
        for fold,(tr,te) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(real,real.y,real[col]),1):
            assert not set(real.iloc[tr][col])&set(real.iloc[te][col])
            result.append((name,fold,tr.tolist(),te.tolist()));manifest.extend({'evaluation':name,'fold':fold,'test_row_id':int(i)} for i in te)
    date=pd.to_datetime(real.date);cut=date.sort_values().iloc[int(len(real)*.8)]
    tr=np.flatnonzero(date<cut).tolist();te=np.flatnonzero(date>=cut).tolist();result.append(('chronological',1,tr,te))
    manifest.extend({'evaluation':'chronological','fold':1,'test_row_id':int(i)} for i in te)
    result.append(('moneydata',1,[],[]));pd.DataFrame(manifest).to_csv(ROOT/'output/personal_split_manifest.csv',index=False)
    return result
def aggregate(all_jobs):
    out=ROOT/'output';records=[];predictions=[]
    for name,fold,_,_ in all_jobs:
        for method in METHODS:
            r=json.loads((out/f'method_{name}_{fold}_{method}.json').read_text());records.append(r)
            predictions.append(pd.read_pickle(ROOT/'private'/r['private_prediction_file']))
    assert len(records)==60
    dump(out/'all_fit_results.json',records);pred=pd.concat(predictions,ignore_index=True);rows=[];classes=[];confusion=[];tuning=[]
    for r in records:
        for c in r['candidates']:tuning.append({'evaluation':r['evaluation'],'fold':r['fold'],'method':r['method'],'chosen':c['candidate']==r['selected_candidate'],**c,'parameters':json.dumps(c['parameters']),'warnings':' | '.join(c['warnings'])})
    pd.DataFrame(tuning).to_csv(out/'tuning_scores.csv',index=False)
    for (name,method),f in pred.groupby(['evaluation','method']):
        if name in ['description_grouped','merchant_grouped']:assert len(f)==998 and f.row_id.nunique()==998
        groups=[(name,f)]
        if name=='moneydata':
            money=DATA['moneydata']
            for label,col in [('moneydata_novel_description_vs_v3','novel_description_vs_v3'),('moneydata_novel_family_vs_v3','novel_family_vs_v3')]:groups.append((label,f[f.row_id.isin(money.index[money[col]])]))
        for label,data in groups:
            for component in ['ml','hybrid']:
                if label.startswith('moneydata') and component=='hybrid':continue
                rows.append({'evaluation':label,'method':method,'component':component,**score(data.y,data[component])})
                actual=sorted(data.y.unique());report=classification_report(data.y,data[component],labels=actual,output_dict=True,zero_division=0)
                classes.extend({'evaluation':label,'method':method,'component':component,'category':y,**report[y]} for y in actual)
                union=sorted(set(data.y)|set(data[component]));cm=confusion_matrix(data.y,data[component],labels=union)
                confusion.extend({'evaluation':label,'method':method,'component':component,'actual':a,'predicted':b,'rows':int(cm[i,j])} for i,a in enumerate(union) for j,b in enumerate(union) if cm[i,j])
    baseline=[]
    for name,fold,tr,te in all_jobs:
        real=DATA['personal'];train,test=(real,DATA['moneydata']) if name=='moneydata' else (real.iloc[tr],real.iloc[te])
        baseline.append(pd.DataFrame({'evaluation':name,'y':test.y,'p':train.y.value_counts().index[0]}))
    for name,data in pd.concat(baseline).groupby('evaluation'):rows.append({'evaluation':name,'method':'training_majority','component':'ml',**score(data.y,data.p)})
    pd.DataFrame(rows).to_csv(out/'full_comparison_scores.csv',index=False);pd.DataFrame(classes).to_csv(out/'per_category_scores.csv',index=False)
    pd.DataFrame(confusion).to_csv(out/'confusion_counts.csv',index=False)
    pd.DataFrame([{k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in r.items() if k not in ['candidates','private_prediction_file']} for r in records]).to_csv(out/'selected_parameters.csv',index=False)
    print('COMPLETE: 60 selected refits and 180 inner configuration scores',flush=True)
def main(args):
    initialize(args.root.resolve());all_jobs=jobs();out=ROOT/'output'
    design={'verification_run_date':'2026-12-09','source_status':'reconstructed from the saved December 8 protocol after scratch maintenance',
        'methods':METHODS,'grid':GRID,'script_sha256':sha256(__file__),'prepared_data_sha256':sha256(ROOT/'private/prepared_frames.pkl'),
        'embedding_sha256':sha256(ROOT/'private/embeddings.npy'),'source_total_weights':{'personal':1,'current':.5,'mitul':.5}}
    if (out/'design.json').exists():assert json.loads((out/'design.json').read_text())==design,'Resume requires identical code and inputs.'
    else:dump(out/'design.json',design)
    if not args.aggregate_only:
        with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(str(ROOT),)) as pool:
            for _ in pool.map(run_job,all_jobs):pass
    aggregate(all_jobs)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--workers',type=int,default=2);p.add_argument('--aggregate-only',action='store_true');main(p.parse_args())
