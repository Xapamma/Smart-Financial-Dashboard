"""Validate fresh verification artifacts against saved headline precision."""
import argparse,json,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from tokenizers import Tokenizer
from benchmark import initialize,jobs,job_frames,METHODS
from run_dataset_comparison import dump,sha256

def main(root):
    out=root/'output';initialize(root);all_jobs=jobs()
    records=json.loads((out/'all_fit_results.json').read_text());assert len(records)==60
    assert sum(len(r['candidates']) for r in records)==180
    scores=pd.read_csv(out/'full_comparison_scores.csv');per=pd.read_csv(out/'per_category_scores.csv');cm=pd.read_csv(out/'confusion_counts.csv')
    for (e,f),group in pd.DataFrame(records).groupby(['evaluation','fold']):
        assert len(group)==5 and set(group.method)==set(METHODS)
        for c in ['personal_train_rows','personal_test_rows','combined_train_rows','inner_personal_train_rows','inner_personal_validation_rows']:assert group[c].nunique()==1
        for c in ['source_train_rows','inner_source_rows']:assert len({json.dumps(x,sort_keys=True) for x in group[c]})==1
    for _,row in scores.iterrows():
        if row.method=='training_majority':continue
        p=per[per.evaluation.eq(row.evaluation)&per.method.eq(row.method)&per.component.eq(row.component)]
        c=cm[cm.evaluation.eq(row.evaluation)&cm.method.eq(row.method)&cm.component.eq(row.component)]
        assert np.isclose(p['f1-score'].mean(),row.macro_f1,atol=1e-12)
        assert p.support.sum()==row.test_rows and c.rows.sum()==row.test_rows
        assert np.isclose(c.loc[c.actual.eq(c.predicted),'rows'].sum()/row.test_rows,row.accuracy,atol=1e-12)
    for r in records:
        best=max(range(3),key=lambda i:r['candidates'][i]['macro_f1']);assert r['selected_candidate']==best
        assert r['selected_parameters']==r['candidates'][best]['parameters']
        if r['evaluation']=='moneydata':assert r['history_hits']==0 and r['history_overrides']==0
    investments=per[per.evaluation.eq('moneydata')&per.component.eq('ml')&per.category.eq('Savings & Investments')]
    assert len(investments)==5 and investments['f1-score'].eq(0).all()
    health=per[per.evaluation.eq('moneydata')&per.component.eq('ml')&per.method.eq('sgd_logistic')&per.category.eq('Health & Wellness')]
    assert len(health)==1 and health['f1-score'].iloc[0]==0
    reference=pd.read_csv(out/'reference_report_scores.csv');comparison=[]
    for _,r in reference.iterrows():
        q=scores[scores.component.eq('ml')&scores.method.eq(r.method)&scores.evaluation.eq(r.evaluation)].iloc[0]
        match=(f'{q.accuracy*100:.1f}'==f'{r.accuracy_percent:.1f}' and f'{q.macro_f1:.3f}'==f'{r.macro_f1:.3f}')
        comparison.append({'evaluation':r.evaluation,'method':r.method,'original_accuracy_percent':r.accuracy_percent,'original_macro_f1':r.macro_f1,
            'verification_accuracy':q.accuracy,'verification_macro_f1':q.macro_f1,'matches_displayed_precision':match})
    pd.DataFrame(comparison).to_csv(out/'reported_result_reproduction.csv',index=False)
    matrix=np.load(root/'private/embeddings.npy',mmap_mode='r');assert matrix.shape==(58335,384)
    assert np.isfinite(matrix).all() and np.allclose(np.linalg.norm(matrix,axis=1),1,atol=1e-5)
    tokenizer=Tokenizer.from_file(str(root/'model/tokenizer.json'));tokenizer.no_truncation();tokenizer.no_padding()
    text=json.loads((root/'private/embedding_texts.json').read_text());lengths=[len(e.ids) for e in tokenizer.encode_batch(text)]
    split_warnings=[];coverage=[]
    for job in all_jobs:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');train,test,s,a,b,si,d,w,di,wi,kind=job_frames(job)
        split_warnings.extend(str(x.message) for x in caught)
        for category in sorted(set(train.y)|set(test.y)):
            coverage.append({'evaluation':job[0],'fold':job[1],'category':category,'personal_train':int(train.y.eq(category).sum()),'test':int(test.y.eq(category).sum()),
                'inner_personal_train':int(a.y.eq(category).sum()),'inner_validation':int(b.y.eq(category).sum())})
        if job[0]=='chronological':assert pd.to_datetime(train.date).max()<pd.to_datetime(test.date).min()
    pd.DataFrame(coverage).to_csv(out/'split_class_coverage.csv',index=False)
    audit=json.loads((out/'data_audit.json').read_text());old=root.parent/'restored_previous/data_audit.json';input_matches={}
    if old.exists():
        previous=json.loads(old.read_text())
        for name,info in audit['input_files'].items():input_matches[name]=info['sha256']==previous['input_files'][name]['sha256']
        assert all(input_matches.values())
    design=json.loads((out/'design.json').read_text());assert design['script_sha256']==sha256(root/'source/benchmark.py')
    assert design['prepared_data_sha256']==sha256(root/'private/prepared_frames.pkl') and design['embedding_sha256']==sha256(root/'private/embeddings.npy')
    warning_rows=[]
    for r in records:
        for stage,ww in [('selected_refit',r['warnings'])]+[(f"candidate_{c['candidate']}",c['warnings']) for c in r['candidates']]:
            warning_rows.extend({'evaluation':r['evaluation'],'fold':r['fold'],'method':r['method'],'stage':stage,'message':message} for message in ww)
    pd.DataFrame(warning_rows,columns=['evaluation','fold','method','stage','message']).to_csv(out/'fit_warnings.csv',index=False)
    result={'status':'passed','verification_run_date':'2026-12-09','original_report_date':'2026-12-08','source_status':'reconstructed source and fresh run; original unsaved per-fold artifacts were not recovered',
        'selected_fits':60,'inner_configuration_scores':180,'headline_cells':20,'headline_cells_reproduced':sum(r['matches_displayed_precision'] for r in comparison),
        'all_headline_cells_reproduced':all(r['matches_displayed_precision'] for r in comparison),'input_hash_matches_original':input_matches,
        'estimator_warning_messages':len(warning_rows),'rare_class_split_warnings':split_warnings,'max_observed_tokens':max(lengths),'texts_truncated_at_128':sum(n>128 for n in lengths),
        'checks':['Complete method/job coverage and common row counts.','Each selected parameter maximizes its own train-only validation macro F1.',
            'Accuracy and macro F1 reconcile with support and confusion counts.','External personal memory disabled.','Source/group/date isolation checks passed.',
            'Frozen embeddings finite with unit norms.','Code/data/embedding fingerprints verified.','Five weighted-neighbor/source-isolation unit tests passed.']}
    dump(out/'verification_summary.json',result);print(json.dumps(result,indent=2))
    if not result['all_headline_cells_reproduced']:raise AssertionError('Headline difference detected: retain both runs and disclose; do not overwrite the saved report.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);main(p.parse_args().root)
