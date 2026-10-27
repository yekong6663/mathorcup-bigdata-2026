"""固定剔除已定位字段的生成评价敏感性；原始完整口径同时保留。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib
from scipy.stats import wasserstein_distance
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256
from 生成迁移.有界生成对照 import common_correlation


def main():
    base = ROOT/'结果/A题/03_生成迁移'
    source = base/'有界对照_v2'
    out = base/'生成字段敏感性_v1'
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    path = ROOT/'赛题/A题/附件/1.csv'
    x = pd.read_csv(path, dtype={'beer': str}).set_index('beer')
    z = np.load(source/'候选谱.npz')
    fs, P = z['features'].tolist(), z['projections']
    idx = pd.read_csv(source/'候选谱索引.csv')
    old = pd.read_csv(source/'统一留出评价.csv')
    named = 'X2.methyltetrahydrofuran.3.one'
    j = fs.index(named)
    paths = [Path(__file__), path, source/'候选谱.npz', source/'候选谱索引.csv', source/'统一留出评价.csv']
    paths += [base/'原量表与迁移_v1/折内模型'/f'{r}.joblib' for r in sorted(old.run.unique())]
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}
    rows, attribution = [], []
    with threadpool_limits(limits=1):
        for run, rr in old.groupby('run'):
            pack = joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib')
            g = pack['generator']
            assert not set(pack['train_beer']) & set(pack['valid_beer'])
            valid = x.loc[pack['valid_beer']]
            train_u = g['u']
            print(f'{run}: 三风格完整/单字段剔除敏感性', flush=True)
            for r in rr.itertuples():
                part = idx[idx.run.eq(run) & idx['style'].eq(r.style) & idx.method.eq(r.method)]
                candidate = z['spectra'][part.row.to_numpy()]
                real = valid[valid.tasting_category_fine.eq(r.style)][fs].to_numpy(float)
                u = g['scaler'].transform(candidate)
                v = g['scaler'].transform(g['imputer'].transform(real))
                assert len(u) == 100
                errors = np.array([wasserstein_distance(u[:, k], v[:, k]) for k in range(len(fs))])
                attribution.append(dict(run=run, style=r.style, method=r.method,
                    feature=named, marginal_error=float(errors[j]), total_marginal_error=float(errors.sum()),
                    marginal_error_share=float(errors[j]/errors.sum()),
                    max_abs_heldout_standardized=float(abs(v[:, j]).max())))
                for variant in ['full231', 'exclude_named230']:
                    mask = np.ones(len(fs), dtype=bool)
                    if variant == 'exclude_named230':
                        mask[j] = False
                    project = P[mask].copy()
                    project /= np.linalg.norm(project, axis=0)
                    up, vp = u[:, mask]@project, v[:, mask]@project
                    projection = float(np.mean([wasserstein_distance(up[:, k], vp[:, k]) for k in range(P.shape[1])]))
                    marginal = float(errors[mask].mean())
                    correlation, n_pairs, undefined = common_correlation(u[:, mask], v[:, mask], train_u[:, mask])
                    rows.append(dict(run=run, style=r.style, method=r.method, variant=variant,
                        n_features=int(mask.sum()), n_heldout=len(v), projection_wasserstein=projection,
                        marginal_wasserstein=marginal, common_pair_spearman_mae=correlation,
                        common_pair_count=n_pairs, candidate_undefined_pairs=undefined))
                    if variant == 'full231':
                        np.testing.assert_allclose([projection, marginal, correlation],
                            [r.projection_wasserstein, r.marginal_wasserstein, r.common_pair_spearman_mae],
                            atol=1e-10, rtol=1e-10)
    frame = pd.DataFrame(rows)
    assert len(frame) == 108
    summary = frame.groupby(['variant', 'style', 'method']).agg(
        folds=('run', 'size'), projection_wasserstein=('projection_wasserstein', 'mean'),
        marginal_wasserstein=('marginal_wasserstein', 'mean'),
        common_pair_spearman_mae=('common_pair_spearman_mae', 'mean')).reset_index()
    paired = []
    for (variant, style), group in frame.groupby(['variant', 'style']):
        ref = group[group.method.eq('resample')].set_index('run')
        for method in ['shared_pca', 'bounded_quantile']:
            part = group[group.method.eq(method)].set_index('run').loc[ref.index]
            for metric in ['projection_wasserstein', 'marginal_wasserstein', 'common_pair_spearman_mae']:
                diff = part[metric]-ref[metric]
                paired.append(dict(variant=variant, style=style, method=method, metric=metric,
                    mean_difference=float(diff.mean()), better_folds=int((diff < 0).sum()), folds=6))
    for name, table in [('逐折敏感性.csv', frame), ('敏感性汇总.csv', summary),
                        ('相对重采样逐折比较.csv', pd.DataFrame(paired)), ('指定字段归因.csv', pd.DataFrame(attribution))]:
        write_csv(table, out/name)
    assert hashes == {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}
    dump_json(out/'验收.json', dict(passed=True, full_metrics_reproduced=True, removed_feature=named,
        candidates_changed=False, alternative_metric_not_primary=True, physical_validation=False,
        inputs=hashes, artifacts={p.name: sha256(p) for p in out.iterdir() if p.is_file()}))
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
