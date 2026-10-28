"""冻结谱与PLS10画像的真实留出均值差分解；不训练或选模。"""
from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, dump_json, write_csv, sha256, git_head

CP = ROOT/'代码/A题/配置/第三问画像误差分解.json'
MEANS = ['generated_mean', 'heldout_prediction_mean', 'heldout_label_mean', 'training_label_mean']


def derive(d):
    d = d.copy()
    d['generation_prediction_gap'] = d.generated_mean-d.heldout_prediction_mean
    d['heldout_predictor_bias'] = d.heldout_prediction_mean-d.heldout_label_mean
    d['total_portrait_gap'] = d.generated_mean-d.heldout_label_mean
    d['label_reference_gap'] = d.training_label_mean-d.heldout_label_mean
    d['cancellation'] = abs(d.generation_prediction_gap)+abs(d.heldout_predictor_bias)-abs(d.total_portrait_gap)
    np.testing.assert_allclose(d.total_portrait_gap, d.generation_prediction_gap+d.heldout_predictor_bias, atol=1e-12, rtol=0)
    assert d.cancellation.min() >= -1e-12
    return d


def summarize(d, keys):
    records = []
    for key, part in d.groupby(keys, sort=True):
        for scope, block in [('all50', part), ('aroma_flavour30', part[part.target.str.startswith(('A_', 'F_'))]),
                            ('other_intensity19', part[~part.target.str.startswith(('A_', 'F_')) & part.target.ne('overall')]),
                            ('overall1', part[part.target.eq('overall')])]:
            assert len(block) in (1, 19, 30, 50)
            rec = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
            rec.update(scope=scope, targets=len(block), n_valid=int(block.n_valid.iloc[0]))
            for col in ['total_portrait_gap', 'generation_prediction_gap', 'heldout_predictor_bias', 'label_reference_gap']:
                rec[col+'_mae'] = float(abs(block[col]).mean())
            rec['mean_cancellation'] = float(block.cancellation.mean())
            rec['maximum_absolute_portrait_gap'] = float(abs(block.total_portrait_gap).max())
            records.append(rec)
    return pd.DataFrame(records)


def main():
    assert Path(sys.prefix).resolve() == (ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cfg = json.loads(CP.read_text(encoding='utf8'))
    out, current, old = [ROOT/cfg[k] for k in ['output_dir', 'generation_dir', 'old_generation_dir']]
    assert json.loads((current/'交付独立核验.json').read_text(encoding='utf8'))['status'] == 'passed'
    xp, yp, sp = ROOT/'赛题/A题/附件/1.csv', ROOT/cfg['labels'], ROOT/cfg['splits']
    x = pd.read_csv(xp, dtype={'beer': str}).set_index('beer', verify_integrity=True)
    y = pd.read_csv(yp, dtype={'beer': str}).set_index('beer', verify_integrity=True)
    split = pd.read_csv(sp, dtype={'beer': str})
    idx = pd.read_csv(current/'谱与画像对应索引.csv')
    oldidx = pd.read_csv(old/'候选谱索引.csv')
    pd.testing.assert_frame_equal(idx[['row', 'run', 'style', 'sample']], oldidx[['row', 'run', 'style', 'sample']])
    arrays = {m: np.load(p/'候选谱.npz') for m, p in [('gated_segment', current), ('old_every_point_segment', old)]}
    features = arrays['gated_segment']['features'].tolist()
    ts = np.load(current/'修正谱原量表预测.npz')['targets'].tolist()
    assert len(x) == len(y) == 250 and set(x.index) == set(y.index) and len(ts) == 50
    assert y.columns.tolist() == ts and np.isfinite(y.to_numpy()).all()
    assert ((y >= 0) & (y <= 6)).all().all()
    assert arrays['old_every_point_segment']['features'].tolist() == features
    runs = sorted(set(idx.run)-{'full'})
    assert len(runs) == 6
    inputs = [CP, xp, yp, sp, current/'交付独立核验.json', current/'谱与画像对应索引.csv',
              current/'候选谱.npz', current/'修正谱原量表预测.npz', old/'候选谱.npz', old/'候选谱索引.csv']
    inputs += [ROOT/cfg['predictor_dir']/f'{r}.joblib' for r in runs]
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in inputs}
    rows, realrows, counts, genpreds, genids = [], [], [], [], []
    for run in runs:
        rr = split[split.run.eq(run)]
        tr, va = [rr.loc[rr.part.eq(p), 'beer'].tolist() for p in ['train', 'valid']]
        assert len(tr)+len(va) == 250 and not set(tr) & set(va) and set(tr+va) == set(x.index)
        model = joblib.load(ROOT/cfg['predictor_dir']/f'{run}.joblib')
        # Independently retained fold identity must match the original predictor training run.
        pack = joblib.load(ROOT/'结果/A题/03_生成迁移/原量表与迁移_v1/折内模型'/f'{run}.joblib')
        assert set(pack['train_beer']) == set(tr) and set(pack['valid_beer']) == set(va)
        pp = model.predict(x.loc[va, features].to_numpy(float))
        for i, beer in enumerate(va):
            for j, t in enumerate(ts):
                realrows.append(dict(run=run, repeat=run.split('f')[0], beer=beer, style=x.loc[beer, 'tasting_category_fine'],
                                     target=t, true_mean=float(y.loc[beer, t]), raw_prediction=float(pp[i,j]),
                                     prediction=float(np.clip(pp[i,j], 0, 6))))
        for style in cfg['styles']:
            v = [b for b in va if x.loc[b, 'tasting_category_fine'] == style]
            t = [b for b in tr if x.loc[b, 'tasting_category_fine'] == style]
            assert v and t
            pv = np.clip(pp[[va.index(b) for b in v]], 0, 6)
            gt = y.loc[v, ts].to_numpy(float).mean(axis=0)
            trainlabel = y.loc[t, ts].to_numpy(float).mean(axis=0)
            part = idx[idx.run.eq(run)&idx['style'].eq(style)]
            assert len(part) == 100 and part.row.is_unique
            for method in cfg['methods']:
                C = x.loc[t, features].to_numpy(float) if method == 'empirical_training_predictions' else arrays[method]['spectra'][part.row.to_numpy(int)]
                raw = model.predict(C)
                clipped = np.clip(raw, *cfg['clip'])
                assert np.isfinite(raw).all()
                start = len(genpreds)
                genpreds.extend(clipped)
                genids.extend(dict(row=start+i, run=run, style=style, method=method, item=i) for i in range(len(C)))
                counts.append(dict(run=run, repeat=run.split('f')[0], style=style, method=method, n_train=len(t), n_valid=len(v),
                                   n_distribution=len(C), clipped_values=int(((raw<0)|(raw>6)).sum()), total_predictions=int(raw.size)))
                for j, target in enumerate(ts):
                    rows.append(dict(run=run, repeat=run.split('f')[0], style=style, method=method, target=target,
                        n_valid=len(v), n_train=len(t), generated_mean=float(clipped[:,j].mean()),
                        heldout_prediction_mean=float(pv[:,j].mean()), heldout_label_mean=float(gt[j]),
                        training_label_mean=float(trainlabel[j])))
        print(run, '画像与真实留出对照完成', flush=True)
    real = pd.DataFrame(realrows)
    assert len(real) == 25000 and not real.duplicated(['repeat', 'beer', 'target']).any()
    data = derive(pd.DataFrame(rows))
    pooled = []
    for key, p in data.groupby(['repeat', 'style', 'method', 'target']):
        assert len(p) == 3
        rec = dict(zip(['repeat', 'style', 'method', 'target'], key))
        rec['n_valid'] = int(p.n_valid.sum())
        rec.update({c: float(np.average(p[c], weights=p.n_valid)) for c in MEANS})
        pooled.append(rec)
    pooled = derive(pd.DataFrame(pooled))
    count = pd.DataFrame(counts)
    # All used identity manifests also enter the provenance hash before writing results.
    for run in runs:
        path = ROOT/'结果/A题/03_生成迁移/原量表与迁移_v1/折内模型'/f'{run}.joblib'
        hashes[path.relative_to(ROOT).as_posix()] = sha256(path)
    assert hashes == {p: sha256(ROOT/p) for p in hashes}
    out.mkdir(parents=True, exist_ok=False)
    for name, frame in [('逐折逐目标分解', data), ('按轮去重加权分解', pooled), ('真实留出预测', real),
                        ('样本与截断分母', count), ('逐折画像误差', summarize(data, ['run','style','method'])),
                        ('按轮画像误差', summarize(pooled, ['repeat','style','method'])),
                        ('预测数组索引', pd.DataFrame(genids))]:
        write_csv(frame, out/f'{name}.csv')
    np.savez_compressed(out/'分布预测.npz', predictions=np.asarray(genpreds), targets=ts)
    dump_json(out/'运行记录.json', dict(status='completed_pending_independent_check', config=cfg,
        input_sha256=hashes, code_sha256=sha256(Path(__file__)), git_baseline=git_head(),
        folds=6, real_unique_beers=250, repeats=2, real_prediction_values=25000,
        decomposition_rows=len(data), pooled_rows=len(pooled), full_run_excluded=True,
        predictor_refitted=False, calibration_applied=False, candidate_changed=False, physical_evidence_added=False,
        artifacts={p.name: sha256(p) for p in out.iterdir() if p.is_file()}))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
