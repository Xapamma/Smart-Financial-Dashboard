"""Package verified exports; exclude raw inputs, private predictions and caches."""
import argparse,hashlib,json,platform,shutil,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pypdf import PdfReader

def main(root):
    out=root/'output';source=root/'source';v=json.loads((out/'verification_summary.json').read_text())
    assert v['status']=='passed' and v['all_headline_cells_reproduced'] and v['headline_cells_reproduced']==20
    scores=pd.read_csv(out/'full_comparison_scores.csv')
    order=['tfidf_knn','embedding_knn','random_forest','neural_network','sgd_logistic']
    names=['TF-IDF KNN','Embedding KNN','Random forest','Neural network','SGD logistic']
    wide=[]
    for method,name in zip(order,names):
        row={'ML method':name}
        for evaluation,label in [('description_grouped','Descriptions'),('merchant_grouped','Merchant families'),('chronological','Later dates'),('moneydata','MoneyData')]:
            x=scores[scores.evaluation.eq(evaluation)&scores.method.eq(method)&scores.component.eq('ml')].iloc[0]
            row[label+' accuracy (0-1)']=x.accuracy;row[label+' macro F1']=x.macro_f1
        wide.append(row)
    pd.DataFrame(wide).to_csv(out/'full_ml_comparison_scores.csv',index=False)
    classes=pd.read_csv(out/'per_category_scores.csv');p=classes[classes.evaluation.eq('moneydata')&classes.component.eq('ml')]
    matrix=p.pivot(index='category',columns='method',values='f1-score').reindex(columns=order)
    counts=p.groupby('category').support.first()
    fig,ax=plt.subplots(figsize=(11,6.5));im=ax.imshow(matrix.to_numpy(),cmap='YlGnBu',vmin=0,vmax=1,aspect='auto')
    ax.set_xticks(range(5),[n.replace(' ','\n',1) for n in names]);ax.set_yticks(range(len(matrix)),[f'{c} (n={int(counts[c]):,})' for c in matrix.index])
    for i in range(len(matrix)):
        for j in range(5):
            value=matrix.iloc[i,j];ax.text(j,i,f'{value:.2f}',ha='center',va='center',color='white' if value>.55 else '#17212b',fontsize=11)
    ax.set_title('External MoneyData: category F1',fontsize=16,fontweight='bold',pad=18);fig.colorbar(im,ax=ax,label='F1',shrink=.8)
    fig.text(.03,.025,'Sources: MoneyData / MoneyVis - Robert Laramee; Firat, Vytla, Singh, Jiang, and Laramee.\nFresh December 9 verification of the December 8 benchmark; 4,046 mapped transactions, eight target categories.',fontsize=9)
    fig.subplots_adjust(left=.32,right=.93,bottom=.19,top=.88);fig.savefig(out/'external_category_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)
    for n in ['SOURCES_AND_CREDITS.md','references.bib','DEJAVU_FONT_LICENSE.txt']:shutil.copyfile(source/n,out/n)
    verification_text=f'''# Restoration and verification

The saved December 8 report was recovered after scratch maintenance removed the unsaved source and exports. The PDFs preserve that report's headline table. The runner in source/benchmark.py is reconstructed from its documented protocol. Detailed CSV/JSON files and per-fold selections are from a fresh December 9 verification run, not recovered original per-fold artifacts.

All **20 headline accuracy/F1 cells reproduced at their originally reported precision** (accuracy to one percentage decimal, macro F1 to three decimals). This establishes agreement of the reported table, not byte-for-byte identity with the unavailable original runner. Original input hashes match the previously saved data audit.

The fresh run completed {v['selected_fits']} selected fits and {v['inner_configuration_scores']} inner configuration scores. Estimator warning messages: {v['estimator_warning_messages']}. Rare-class split warnings: {len(v['rare_class_split_warnings'])}. Maximum input token length: {v['max_observed_tokens']}; inputs truncated at 128 tokens: {v['texts_truncated_at_128']}.

The figures and PDF headline tables preserve the saved report's displayed precision. The main full_comparison_scores.csv contains full-precision scores from the new verification run. reference_report_scores.csv retains the recovered displayed values, and reported_result_reproduction.csv shows the comparison.

All five methods still have zero external F1 for Savings & Investments; SGD has zero external F1 for Health & Wellness. The external test is one UK account history with only compatible categories retained. The evidence does not establish population-wide performance.

This archive contains reports, charts, aggregate results, parameters, validation evidence, source, citations and license notices. Raw inputs, per-row private predictions, embeddings, fitted model binaries and pretrained caches are excluded. Reproduction instructions are in README.md.
'''
    (out/'RESTORATION_AND_VERIFICATION.md').write_text(verification_text)
    (out/'run_environment.json').write_text(json.dumps({'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
        'report_origin':'Saved December 8 Page','verification_date':'2026-12-09','source_status':'reconstructed and rerun'},indent=2))
    assert len(PdfReader(out/'full_ml_comparison_executive_summary.pdf').pages)==1
    assert len(PdfReader(out/'full_ml_comparison_report.pdf').pages)==6
    text=' '.join(PdfReader(out/'full_ml_comparison_executive_summary.pdf').pages[0].extract_text().split())
    for phrase in ['68.0% / 0.469','65.3% / 0.550','Savings & Investments','CC BY 4.0']:assert phrase in text,phrase
    entries={p:p.name for p in out.iterdir() if p.is_file() and p.name!='package_manifest.json'}
    entries.update({p:'source/'+p.name for p in source.iterdir() if p.is_file() and p.suffix in ['.py','.md','.txt','.bib']})
    entries[source/'README.md']='README.md';entries[root/'verification_run.log']='verification_run.log';entries[root/'validation.log']='validation.log'
    manifest={name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p,name in entries.items()}
    (out/'package_manifest.json').write_text(json.dumps(manifest,indent=2))
    target=root/'full_ml_comparison_results.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for p,name in sorted(entries.items(),key=lambda x:x[1]):z.write(p,name)
        z.write(out/'package_manifest.json','package_manifest.json');z.write(source/'README.md','source/README.md')
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert not any(n.endswith(('.pkl','.joblib','.npy','.onnx','.parquet','.xlsx','.ttf')) for n in z.namelist())
        assert not any(n.startswith(('private/','inputs/','model/')) for n in z.namelist())
        for name,info in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==info['sha256']
        print('Verified archive:',len(z.namelist()),'files;',target.stat().st_size,'bytes')
    print('Final bundle:',target.resolve())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);main(p.parse_args().root)
