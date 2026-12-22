"""Frozen two-way replay. Bootstrap pairs weights on exactly the same target."""
from train_v7 import DATA, RUN, OUT, TAGS, NAMES, CODES, read, save, digest, check, tensors, frame
from evaluate_v7 import ensemble, csv
from baselines_v7 import metrics, temperature
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

versions = {'v7.2': (OUT/'meter_samples_reflow_v72_20261214', OUT/'meter_comm_v72_20261214'/'neural'),
            'v7.3': (DATA, RUN/'neural')}


def bootstrap(predictions):
    # Keep all 125 windows, including those with no single-cause confirmations.
    results = []
    for (target, name), group in predictions.groupby(['target', 'algorithm']):
        g = group.pivot(index=['sample_id','batch_id','truth'],columns='source',values='prediction').reset_index()
        n = g.batch_id.str.split('-B').str[-1].astype(int).to_numpy()-626
        check(n.min()>=0 and n.max()<125,'expected 125 final batches')
        y = g.truth.to_numpy()
        old, new = [(g[k].to_numpy()==y) for k in versions]
        w = np.random.default_rng(2026121408).multinomial(125, np.ones(125)/125, size=2000)
        def rates(a, mask):
            den = w @ np.bincount(n[mask], minlength=125)
            num = w @ np.bincount(n[mask], weights=a[mask], minlength=125)
            return np.divide(num, den, out=np.full(len(den),np.nan),where=den>0)
        for desc,mask in [('all',np.ones(len(n),bool)), ('device',y==CODES[6]),('joint',y==CODES[3]),('both',np.isin(y,[CODES[3],CODES[6]])), ('display_driver',y==CODES[7]), ('display_contact',y==CODES[4]), ('display_both',np.isin(y,[CODES[4],CODES[7]]))]:
            diff = new.astype(int)-old.astype(int)
            d = rates(diff,mask)
            low, high = np.nanquantile(d,[.025,.975])
            results.append(dict(target=target, algorithm=name, subgroup=desc, n=int(mask.sum()),
                      old_hits=int(old[mask].sum()),new_hits=int(new[mask].sum()),
                      fixed=int((diff[mask]>0).sum()),lost=int((diff[mask]<0).sum()),
                      delta=diff[mask].mean(),low=low,high=high,valid=int(np.isfinite(d).sum())))
    return results


def main():
    root = RUN/'transfer_v72_v73'
    root.mkdir(exist_ok=True)
    rows, predictions, classes = [], [], []
    metadata = {}
    for src,(data,weights) in versions.items():
        cfg,frozen,done = [read(weights/k) for k in ['inputs.json','frozen.json','test_complete.json']]
        check(done['frozen_models_sha256']==digest(weights/'frozen.json'),'temperature lock')
        check(frozen['hashes']['neural/inputs.json']==digest(weights/'inputs.json'),'input lock')
        for name in ('test_metrics.csv','test_predictions.csv'):
            check(done['test_outputs'][name]==digest(weights/name),'native archive digest')
        archive = pd.read_csv(weights/'test_predictions.csv')
        metadata[src] = dict(lock=done['frozen_models_sha256'], selected=frozen['selected'])
        for target,(tedata,_) in versions.items():
            contract = read(tedata/'model_contract.json')
            check((cfg['mfg'],cfg['obs'],CODES)==(contract['manufacturing_features'],contract['diagnosis_observations'],contract['causes']),'common input mismatch')
            check(read(tedata/'data_hashes.json')['production.csv']==digest(tedata/'production.csv'),'data digest')
            te = frame(tedata,'test',cfg)
            x,o,_,label = tensors(te,cfg)
            keep = label.numpy()>=0
            y = label.numpy()[keep]
            comm = np.isin(y,[3,6])
            for tag in TAGS:
                for s in cfg['seeds']:
                    file = f'{tag}_{s}.json'
                    check(frozen['hashes']['neural/'+file]==digest(weights/file),'weight metadata lock')
                raw = ensemble(tag,cfg,weights,x,o,label,'test')['probs_fused']
                p = temperature(raw,frozen['settings'][tag]['temperature'])
                ident = dict(source=src,target=target,algorithm=NAMES[tag])
                if src==target:
                    native = archive[archive.algorithm==NAMES[tag]]
                    check(native.sample_id.tolist()==te.loc[keep,'sample_id'].tolist(),'native row order')
                    check(np.allclose(native[['p_'+c for c in CODES]].to_numpy(),p,atol=1e-7,rtol=1e-6),'native replay')
                overall,by,rank,cm = metrics(p,y)
                pair_auc = roc_auc_score(y[comm]==6,np.log(p[comm,6]/p[comm,3]))
                rows.append(dict(**ident,**overall,comm_joint_hits=by[3]['hits'],comm_joint_n=by[3]['support'],
                          comm_device_n=by[6]['support'],pair_auc=pair_auc,
                          pair_macro_recall=(by[3]['recall']+by[6]['recall'])/2,
                          joint_to_device=cm[3,6],device_to_joint=cm[6,3]))
                classes.extend(dict(**ident,cause=c,**by[i]) for i,c in enumerate(CODES))
                predictions.append(te.loc[keep,['sample_id','batch_id']].assign(**ident,
                             truth=np.array(CODES)[y],prediction=np.array(CODES)[p.argmax(1)],rank=rank,
                             **{'p_'+c:p[:,k] for k,c in enumerate(CODES)}))
    pred = pd.concat(predictions, ignore_index=True)
    for key,table in dict(metrics=rows,per_class=classes,predictions=pred,bootstrap=bootstrap(pred)).items():
        csv(table,root/(key+'.csv'))
    save(root/'replay.json',dict(checks_passed=True,native_probability_reproduced=True,sources=metadata,
        inference='Only source training scaler, frozen checkpoints and source validation temperature. No refitting.',
        pair_auc='RS485_DEVICE vs RS485_JOINT, log probability ratio. Pair macro recall uses eight-way predictions.',
        bootstrap='2000 paired draws within each target over all 125 simulated batches. New minus old. No pooling across generators.',
        hashes={p.name:digest(p) for p in root.glob('*.csv')}))
    print(pd.DataFrame(rows).round(4)[['source','target','algorithm','hits','macro_f1','comm_joint_hits','comm_device_hits','pair_macro_recall','pair_auc']].to_string(index=False))


if __name__=='__main__':
    main()

