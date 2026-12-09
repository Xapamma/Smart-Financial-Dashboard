"""Restore the documented inputs and frozen, local MiniLM embedding cache."""
import argparse,json,time,urllib.request
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import onnxruntime as ort
from tokenizers import Tokenizer
from run_dataset_comparison import audit_inputs,dump,sha256
MODEL='sentence-transformers/all-MiniLM-L6-v2'
REVISION='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'

def main(root):
    root=root.resolve(); project=root/'full_comparison'; out=project/'output'; private=project/'private'; model=project/'model'
    for p in [out,private,model]:p.mkdir(parents=True,exist_ok=True)
    bank=root/'inputs/Financial dashboard business'
    args=SimpleNamespace(personal=bank/'savanna_transactions.csv',current=root/'inputs/transactions-synthetic.csv',
        mitul=bank/'0000.parquet',money=bank/'Bank Transactions Dataset.zip',model=bank/'PRIVATE_bank_v3.joblib')
    real,sources,money,audit=audit_inputs(args,out)
    texts=sorted(set(real.x)|set(sources['current'].x)|set(sources['mitul'].x)|set(money.x));lookup={s:i for i,s in enumerate(texts)}
    for frame in [real,sources['current'],sources['mitul'],money]:frame['embedding_row']=frame.x.map(lookup).astype(int)
    assert len(texts)==58335 and len(real)==998 and len(money)==4046 and len(sources['mitul'])==30000
    pd.to_pickle({'personal':real,'sources':sources,'moneydata':money,'audit':audit},private/'prepared_frames.pkl')
    (private/'embedding_texts.json').write_text(json.dumps(texts))
    files=[]
    for name in ['onnx/model.onnx','tokenizer.json','config.json','1_Pooling/config.json','modules.json']:
        target=model/name;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            tmp=target.with_suffix(target.suffix+'.partial')
            with urllib.request.urlopen(f'https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}',timeout=60) as r,open(tmp,'wb') as f:
                while block:=r.read(1024*1024):f.write(block)
            tmp.rename(target)
        files.append({'name':name,'bytes':target.stat().st_size,'sha256':sha256(target)})
        print('Downloaded',name,flush=True)
    tokenizer=Tokenizer.from_file(str(model/'tokenizer.json'));tokenizer.enable_truncation(max_length=128);tokenizer.enable_padding(pad_id=0,pad_token='[PAD]')
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(model/'onnx/model.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
    required={v.name for v in session.get_inputs()}
    vectors=np.lib.format.open_memmap(private/'embeddings.npy',mode='w+',dtype=np.float32,shape=(len(texts),384));start=time.time()
    for i in range(0,len(texts),64):
        batch=tokenizer.encode_batch(texts[i:i+64]);feed={'input_ids':np.asarray([v.ids for v in batch],dtype=np.int64),
            'attention_mask':np.asarray([v.attention_mask for v in batch],dtype=np.int64),'token_type_ids':np.asarray([v.type_ids for v in batch],dtype=np.int64)}
        hidden=session.run(None,{k:v for k,v in feed.items() if k in required})[0]
        assert hidden.ndim==3 and hidden.shape[-1]==384
        mask=feed['attention_mask'][...,None].astype(np.float32);pooled=(hidden*mask).sum(axis=1)/np.maximum(mask.sum(axis=1),1e-9)
        pooled/=np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-9);vectors[i:i+len(batch)]=pooled
        if i%6400==0:print('Encoded',i,'of',len(texts),flush=True)
    vectors.flush();assert np.isfinite(vectors).all() and np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-5)
    dump(out/'embedding_metadata.json',{'model_id':MODEL,'revision':REVISION,'files':files,'dimension':384,'max_tokens':128,
        'pooling':'attention-masked mean, followed by L2 normalization','backend':'float32 ONNX CPU','frozen':True,'unique_texts':len(texts),'seconds':time.time()-start})
    print('Preparation complete',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);main(p.parse_args().root)
