"""不调用分析器公式函数，独立复算真实/生成预测及全部画像分解。"""
from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, dump_json


def main():
    cfg = json.loads((ROOT/'代码/A题/配置/第三问画像误差分解.json').read_text(encoding='utf8'))
    out = ROOT/cfg['output_dir']
    manifest = json.loads((out/'运行记录.json').read_text(encoding='utf8'))
    assert manifest['code_sha256'] == sha256(ROOT/'代码/A题/验证/生成画像误差分解.py')
    for p, h in manifest['input_sha256'].items():
        assert sha256(ROOT/p) == h, p
    for p, h in manifest['artifacts'].items():
        assert sha256(out/p) == h, p
    x = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer': str}).set_index('beer')
    y = pd.read_csv(ROOT/cfg['labels'], dtype={'beer': str}).set_index('beer')
    splits = pd.read_csv(ROOT/cfg['splits'], dtype={'beer': str})
    real = pd.read_csv(out/'真实留出预测.csv', dtype={'beer': str})
    data = pd.read_csv(out/'逐折逐目标分解.csv')
    pooled = pd.read_csv(out/'按轮去重加权分解.csv')
    counts = pd.read_csv(out/'样本与截断分母.csv').set_index(['run', 'style', 'method'])
    pi = pd.read_csv(out/'预测数组索引.csv')
    pred = np.load(out/'分布预测.npz')
    ts = pred['targets'].tolist()
    assert ts == y.columns.tolist() and len(ts) == 50 and x.index.is_unique and y.index.is_unique
    archives = {m: np.load(ROOT/cfg[k]/'候选谱.npz') for m, k in
                [('gated_segment','generation_dir'),('old_every_point_segment','old_generation_dir')]}
    fs = archives['gated_segment']['features'].tolist()
    idx = pd.read_csv(ROOT/cfg['generation_dir']/'谱与画像对应索引.csv')
    newpred = np.load(ROOT/cfg['generation_dir']/'修正谱原量表预测.npz')['predictions']
    assert not data.duplicated(['run','style','method','target']).any() and len(data) == 2700
    assert not pooled.duplicated(['repeat','style','method','target']).any() and len(pooled) == 900
    assert not real.duplicated(['repeat','beer','target']).any() and len(real) == 25000
    max_error = 0.
    for run in sorted(real.run.unique()):
        tr, va = [splits.loc[splits.run.eq(run)&splits.part.eq(p), 'beer'].tolist() for p in ['train','valid']]
        assert not set(tr)&set(va) and set(tr+va) == set(x.index)
        model = joblib.load(ROOT/cfg['predictor_dir']/f'{run}.joblib')
        raw = model.predict(x.loc[va,fs].to_numpy(float))
        obs = real[real.run.eq(run)]
        for col, expected in [('true_mean',y.loc[va,ts].to_numpy(float)),('raw_prediction',raw),('prediction',np.clip(raw,0,6))]:
            actual = obs.pivot(index='beer',columns='target',values=col).loc[va,ts].to_numpy()
            max_error = max(max_error,float(abs(actual-expected).max()))
            np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)
        for style in cfg['styles']:
            vv = [b for b in va if x.loc[b,'tasting_category_fine'] == style]
            tt = [b for b in tr if x.loc[b,'tasting_category_fine'] == style]
            vh = np.clip(raw[[va.index(b) for b in vv]],0,6).sum(axis=0)/len(vv)
            truth = y.loc[vv,ts].to_numpy().sum(axis=0)/len(vv)
            training = y.loc[tt,ts].to_numpy().sum(axis=0)/len(tt)
            for method in cfg['methods']:
                rr = idx.loc[idx.run.eq(run)&idx['style'].eq(style),'row'].to_numpy(int)
                spectrum = x.loc[tt,fs].to_numpy(float) if method == 'empirical_training_predictions' else archives[method]['spectra'][rr]
                gp_raw = model.predict(spectrum)
                gp = np.clip(gp_raw,0,6)
                if method == 'gated_segment':
                    np.testing.assert_allclose(gp,newpred[rr],rtol=0,atol=1e-12)
                ii = pi[pi.run.eq(run)&pi['style'].eq(style)&pi.method.eq(method)]
                np.testing.assert_allclose(pred['predictions'][ii.row.to_numpy(int)],gp,rtol=0,atol=1e-12)
                c = counts.loc[(run,style,method)]
                assert (c.n_train,c.n_valid,c.n_distribution) == (len(tt),len(vv),len(gp))
                assert c.clipped_values == ((gp_raw<0)|(gp_raw>6)).sum() and c.total_predictions == gp_raw.size
                gm = gp.sum(axis=0)/len(gp)
                A,B,T,L = gm-vh, vh-truth, gm-truth, training-truth
                expected = dict(generated_mean=gm,heldout_prediction_mean=vh,heldout_label_mean=truth,training_label_mean=training,
                                generation_prediction_gap=A,heldout_predictor_bias=B,total_portrait_gap=T,label_reference_gap=L,
                                cancellation=abs(A)+abs(B)-abs(T))
                part = data[data.run.eq(run)&data['style'].eq(style)&data.method.eq(method)].set_index('target').loc[ts]
                for col, vals in expected.items():
                    max_error = max(max_error,float(abs(part[col].to_numpy()-vals).max()))
                    np.testing.assert_allclose(part[col],vals,rtol=0,atol=1e-12)
        print(run, '真实与生成预测独立核验完成',flush=True)
    numeric = ['generated_mean','heldout_prediction_mean','heldout_label_mean','training_label_mean',
               'generation_prediction_gap','heldout_predictor_bias','total_portrait_gap','label_reference_gap']
    for row in pooled.itertuples(index=False):
        part = data[data.repeat.eq(row.repeat)&data['style'].eq(row.style)&data.method.eq(row.method)&data.target.eq(row.target)]
        assert len(part)==3 and part.n_valid.sum()==row.n_valid
        ids = real.loc[real.repeat.eq(row.repeat)&real['style'].eq(row.style)&real.target.eq(row.target),'beer']
        assert ids.is_unique and len(ids)==row.n_valid
        for c in numeric:
            value = sum(float(a)*int(n) for a,n in zip(part[c],part.n_valid))/row.n_valid
            np.testing.assert_allclose(getattr(row,c),value,atol=1e-12,rtol=0)
        np.testing.assert_allclose(row.cancellation,abs(row.generation_prediction_gap)+abs(row.heldout_predictor_bias)-abs(row.total_portrait_gap),atol=1e-12)
    summary_checks=0
    for filename, source, unit in [('逐折画像误差.csv',data,'run'),('按轮画像误差.csv',pooled,'repeat')]:
        for r in pd.read_csv(out/filename).itertuples(index=False):
            p = source[source[unit].eq(getattr(r,unit))&source['style'].eq(r.style)&source.method.eq(r.method)]
            if r.scope=='aroma_flavour30': p=p[p.target.str.startswith(('A_','F_'))]
            if r.scope=='other_intensity19': p=p[~p.target.str.startswith(('A_','F_'))&p.target.ne('overall')]
            if r.scope=='overall1': p=p[p.target.eq('overall')]
            assert len(p)==r.targets
            for col in ['total_portrait_gap','generation_prediction_gap','heldout_predictor_bias','label_reference_gap']:
                np.testing.assert_allclose(getattr(r,col+'_mae'),sum(abs(v) for v in p[col])/len(p),rtol=0,atol=1e-12)
            np.testing.assert_allclose(r.mean_cancellation,p.cancellation.sum()/len(p),atol=1e-12,rtol=0)
            np.testing.assert_allclose(r.maximum_absolute_portrait_gap,max(abs(v) for v in p.total_portrait_gap),atol=1e-12,rtol=0)
            summary_checks+=1
    assert all(sha256(ROOT/p)==h for p,h in manifest['input_sha256'].items())
    dump_json(out/'独立核验.json',dict(status='passed',real_prediction_values=25000,distribution_prediction_values=int(pred['predictions'].size),
        decomposition_rows=2700,pooled_rows=900,summary_rows=summary_checks,max_numeric_error=max_error,
        unique_beers_by_style=x[x.tasting_category_fine.isin(cfg['styles'])].tasting_category_fine.value_counts().to_dict(),
        input_hashes_unchanged=True,full_run_excluded=True,no_refit=True,no_physical_evidence=True,
        verifier_sha256=sha256(Path(__file__))))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
