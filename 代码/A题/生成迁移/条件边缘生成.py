"""风格经验边缘+风格内相关池化收缩；单一固定规格的生成改进。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import joblib
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256, git_head
from 生成迁移.有界生成对照 import empirical_tables, to_normal, from_normal, common_correlation, support_scores
from 生成迁移.首轮生成 import evaluate


def correlation(Z):
    centered = Z-Z.mean(axis=0)
    gram = centered.T@centered
    sd = np.sqrt(np.diag(gram))
    denominator = np.outer(sd, sd)
    R = np.divide(gram, denominator, out=np.zeros_like(gram), where=denominator > 1e-14)
    np.fill_diagonal(R, 1.)
    return (R+R.T)/2


def fit_conditional(X, styles, cfg):
    # 每个风格单独转换后池化，避免把风格间均值差当作风格内依赖。
    tables, normals = {}, {}
    for style in sorted(np.unique(styles)):
        values = X[styles == style]
        tables[style] = empirical_tables(values)
        normals[style] = to_normal(values, tables[style])
    pooled = correlation(np.vstack([normals[s] for s in sorted(normals)]))
    models = {}
    for style in cfg['styles']:
        n = len(normals[style])
        weight = n/(n+cfg['correlation_shrinkage_kappa'])
        R = weight*correlation(normals[style])+(1-weight)*pooled
        eps = cfg['identity_regularization']
        R = (1-eps)*R+eps*np.eye(X.shape[1])
        assert np.linalg.eigvalsh(R).min() > 0
        models[style] = dict(tables=tables[style], correlation=R, n=n, weight=weight)
    return models


def main():
    assert Path(sys.prefix).resolve() == (ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cp = ROOT/'代码/A题/配置/第三问条件边缘生成.json'
    cfg = json.loads(cp.read_text(encoding='utf8'))
    out = ROOT/cfg['output_dir']
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    (out/'模型').mkdir()
    base = ROOT/'结果/A题/03_生成迁移'
    old = base/'有界对照_v2'
    xp = ROOT/'赛题/A题/附件/1.csv'
    x = pd.read_csv(xp, dtype={'beer': str}).set_index('beer')
    original = np.load(old/'候选谱.npz')
    fs, projections = original['features'].tolist(), original['projections']
    targetpath = base/'原量表与迁移_v1/迁移谱与画像.npz'
    targets = np.load(targetpath)['targets'].tolist()
    paths = [Path(__file__), cp, xp, targetpath, old/'候选谱.npz', old/'统一留出评价.csv',
        ROOT/'代码/A题/生成迁移/有界生成对照.py', ROOT/'代码/A题/生成迁移/首轮生成.py']
    runs = sorted(pd.read_csv(old/'统一留出评价.csv').run.unique())+['full']
    for run in runs:
        paths.extend([base/'原量表与迁移_v1/折内模型'/f'{run}.joblib', base/'原量表与迁移_v1/预测器'/f'{run}.joblib'])
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}
    spectra, index, metrics, portraits, domains = [], [], [], [], []
    with threadpool_limits(limits=1):
        for k, run in enumerate(runs):
            print(f'{run}: 条件边缘生成', flush=True)
            pack = joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib')
            g = pack['generator']
            assert not set(pack['train_beer']) & set(pack['valid_beer'])
            train = x.loc[pack['train_beer']]
            X = g['imputer'].transform(train[fs].to_numpy(float))
            stylelabels = train.tasting_category_fine.to_numpy()
            fitted = fit_conditional(X, stylelabels, cfg)
            joblib.dump(dict(fitted=fitted, features=fs, train_beer=pack['train_beer'], valid_beer=pack['valid_beer']), out/'模型'/f'{run}.joblib')
            predictor = joblib.load(base/'原量表与迁移_v1/预测器'/f'{run}.joblib')
            for t, style in enumerate(cfg['styles']):
                m = fitted[style]
                seed = cfg['seed']+k*100+t
                rng = np.random.default_rng(seed)
                normal = rng.multivariate_normal(np.zeros(len(fs)), m['correlation'], cfg['samples_per_style'], method='eigh')
                candidate = from_normal(normal, m['tables'])
                part = X[stylelabels == style]
                assert np.isfinite(candidate).all()
                assert (candidate >= part.min(axis=0)-1e-10).all()
                assert (candidate <= part.max(axis=0)+1e-10).all()
                offset = len(index)
                spectra.append(candidate)
                index.extend(dict(row=offset+i, run=run, style=style, method=cfg['method'], sample=i, seed=seed) for i in range(len(candidate)))
                u = g['scaler'].transform(candidate)
                nn = cdist(u, g['u']).min(axis=1)
                risk = support_scores(pack['detector'], candidate)
                domains.append(dict(run=run, style=style, n_train_style=len(part), shrinkage_weight=m['weight'],
                    near_copy_rate=float((nn <= 1e-8).mean()),
                    style_range_violations=int(((candidate < part.min(axis=0)-1e-10) | (candidate > part.max(axis=0)+1e-10)).sum()),
                    calibrated_candidate_reject_rate=float((risk > pack['detector']['threshold']).mean())))
                if run != 'full':
                    valid = x.loc[pack['valid_beer']]
                    real = valid[valid.tasting_category_fine.eq(style)][fs].to_numpy(float)
                    record = evaluate(g, candidate, real, projections)
                    common, pairs, undefined = common_correlation(u,
                        g['scaler'].transform(g['imputer'].transform(real)), g['u'])
                    record.update(common_pair_spearman_mae=common, common_pair_count=pairs,
                        candidate_undefined_pairs=undefined, calibrated_candidate_reject_rate=domains[-1]['calibrated_candidate_reject_rate'],
                        calibrated_heldout_reject_rate=float((support_scores(pack['detector'], real) > pack['detector']['threshold']).mean()))
                    metrics.append(dict(run=run, style=style, method=cfg['method'], **record))
                prediction = predictor.predict(candidate)
                clipped = np.clip(prediction, 0, 6)
                assert prediction.shape[1] == len(targets) == 50
                for j, target in enumerate(targets):
                    portraits.append(dict(run=run, style=style, target=target,
                        predicted_mean=float(clipped[:, j].mean()), predicted_q10=float(np.quantile(clipped[:, j], .1)),
                        predicted_q90=float(np.quantile(clipped[:, j], .9)),
                        unclipped_mean=float(prediction[:, j].mean()),
                        clipped_fraction=float(((prediction[:, j] < 0) | (prediction[:, j] > 6)).mean()),
                        measured=False, score_scale='predicted_0_to_6_PLS10'))
    assert len(index) == 2100 and len(metrics) == 18 and len(portraits) == 1050
    np.savez_compressed(out/'候选谱.npz', spectra=np.vstack(spectra), features=np.array(fs), projections=projections)
    combined = pd.concat([pd.read_csv(old/'统一留出评价.csv'), pd.DataFrame(metrics)], ignore_index=True)
    assert len(combined) == 72
    selected_metrics = ['projection_wasserstein', 'marginal_wasserstein', 'common_pair_spearman_mae', 'calibrated_candidate_reject_rate', 'near_copy_rate']
    summary = combined.groupby(['style', 'method'])[selected_metrics].mean().reset_index()
    paired = []
    for style in cfg['styles']:
        new = combined[combined['style'].eq(style) & combined.method.eq(cfg['method'])].set_index('run')
        for method in ['resample', 'shared_pca', 'bounded_quantile']:
            ref = combined[combined['style'].eq(style) & combined.method.eq(method)].set_index('run').loc[new.index]
            for metric in selected_metrics[:3]:
                difference = new[metric]-ref[metric]
                paired.append(dict(style=style, reference=method, metric=metric,
                    mean_difference=float(difference.mean()), better_folds=int((difference < 0).sum()), folds=6))
    for name, frame in [('候选谱索引.csv', pd.DataFrame(index)), ('新增留出评价.csv', pd.DataFrame(metrics)),
        ('四方法留出评价.csv', combined), ('四方法汇总.csv', summary), ('逐折新旧比较.csv', pd.DataFrame(paired)),
        ('感官画像摘要.csv', pd.DataFrame(portraits)), ('边界与复制检查.csv', pd.DataFrame(domains))]:
        write_csv(frame, out/name)
    assert hashes == {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}
    dump_json(out/'运行记录.json', dict(passed=True, config=cfg, git_head_at_run=git_head(), inputs=hashes,
        method_selection=False, migration_changed=False, physical_validation=False,
        artifacts={p.relative_to(out).as_posix(): sha256(p) for p in out.rglob('*') if p.is_file()}))
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
