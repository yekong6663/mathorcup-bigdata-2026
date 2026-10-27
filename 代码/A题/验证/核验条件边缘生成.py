"""从训练酒款重建秩正态相关矩阵，并重算新增生成评价及画像。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import joblib
from scipy.stats import rankdata, norm, wasserstein_distance
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, dump_json


def normalized_gram(Z):
    # 独立实现：先列归一，再作Gram，不调用生成器的相关函数。
    Z = Z-Z.mean(axis=0)
    norms = np.linalg.norm(Z, axis=0)
    good = norms > 1e-12
    Z[:, good] /= norms[good]
    Z[:, ~good] = 0.
    R = Z.T@Z
    np.fill_diagonal(R, 1.)
    return R


def main():
    base = ROOT/'结果/A题/03_生成迁移'
    out = base/'条件边缘生成_v1'
    record = json.loads((out/'运行记录.json').read_text(encoding='utf8'))
    cfg = record['config']
    assert all(sha256(ROOT/k) == h for k, h in record['inputs'].items())
    assert all(sha256(out/k) == h for k, h in record['artifacts'].items())
    data = np.load(out/'候选谱.npz')
    fs = data['features'].tolist()
    index = pd.read_csv(out/'候选谱索引.csv')
    metrics = pd.read_csv(out/'新增留出评价.csv')
    portraits = pd.read_csv(out/'感官画像摘要.csv')
    x = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer': str}).set_index('beer')
    targets = np.load(base/'原量表与迁移_v1/迁移谱与画像.npz')['targets'].tolist()
    assert data['spectra'].shape == (2100, 231) and len(index) == 2100
    assert not index.duplicated(['run', 'style', 'sample']).any()
    assert len(metrics) == 18 and len(portraits) == 1050
    max_matrix_error = max_metric_error = 0.
    copies = violations = 0
    with threadpool_limits(limits=1):
        for run, rr in index.groupby('run', sort=False):
            bundle = joblib.load(out/'模型'/f'{run}.joblib')
            pack = joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib')
            g = pack['generator']
            assert bundle['train_beer'] == pack['train_beer']
            assert bundle['valid_beer'] == pack['valid_beer']
            assert not set(bundle['train_beer']) & set(bundle['valid_beer'])
            train = x.loc[bundle['train_beer']]
            X = g['imputer'].transform(train[fs].to_numpy(float))
            styles = train.tasting_category_fine.to_numpy()
            normals = {}
            for style in sorted(np.unique(styles)):
                part = X[styles == style]
                normals[style] = norm.ppf((rankdata(part, method='average', axis=0)-.5)/len(part))
            pooled = normalized_gram(np.vstack([normals[s] for s in sorted(normals)]))
            predictor = joblib.load(base/'原量表与迁移_v1/预测器'/f'{run}.joblib')
            for style, ii in rr.groupby('style'):
                candidate = data['spectra'][ii.row]
                m = bundle['fitted'][style]
                part = X[styles == style]
                weight = len(part)/(len(part)+cfg['correlation_shrinkage_kappa'])
                R = weight*normalized_gram(normals[style])+(1-weight)*pooled
                R = (1-cfg['identity_regularization'])*R+cfg['identity_regularization']*np.eye(len(fs))
                max_matrix_error = max(max_matrix_error, float(abs(R-m['correlation']).max()))
                np.testing.assert_allclose(R, m['correlation'], atol=1e-10, rtol=0)
                assert np.linalg.eigvalsh(R).min() > 0
                for j, (values, q) in enumerate(m['tables']):
                    vv, counts = np.unique(part[:, j], return_counts=True)
                    np.testing.assert_array_equal(values, vv)
                    np.testing.assert_allclose(q, (counts.cumsum()-counts/2)/len(part), atol=1e-14, rtol=0)
                rng = np.random.default_rng(int(ii.seed.iloc[0]))
                Z = rng.multivariate_normal(np.zeros(len(fs)), m['correlation'], 100, method='eigh')
                regenerated = np.column_stack([np.interp(norm.cdf(Z[:, j]), q, values) for j, (values, q) in enumerate(m['tables'])])
                np.testing.assert_allclose(candidate, regenerated, atol=1e-12, rtol=0)
                violations += int(((candidate < part.min(axis=0)-1e-10) | (candidate > part.max(axis=0)+1e-10)).sum())
                u = g['scaler'].transform(candidate)
                copies += int((cdist(u, g['u']).min(axis=1) <= 1e-8).sum())
                if run != 'full':
                    valid = x.loc[bundle['valid_beer']]
                    real = valid[valid.tasting_category_fine.eq(style)][fs].to_numpy(float)
                    v = g['scaler'].transform(g['imputer'].transform(real))
                    pu, pv = u@data['projections'], v@data['projections']
                    projection = np.mean([wasserstein_distance(pu[:, j], pv[:, j]) for j in range(pu.shape[1])])
                    marginal = np.mean([wasserstein_distance(u[:, j], v[:, j]) for j in range(len(fs))])
                    # common_pair口径：有效列仅由真实留出与训练决定。
                    validcols = (np.ptp(v, axis=0) > 1e-12) & (np.ptp(g['u'], axis=0) > 1e-12)
                    mask = np.triu(np.outer(validcols, validcols), 1)
                    cu = normalized_gram(rankdata(u, axis=0))
                    cv = normalized_gram(rankdata(v, axis=0))
                    correlation = abs(cu[mask]-cv[mask]).mean()
                    row = metrics[metrics.run.eq(run) & metrics['style'].eq(style)].iloc[0]
                    expected = np.array([projection, marginal, correlation])
                    actual = np.array([row.projection_wasserstein, row.marginal_wasserstein, row.common_pair_spearman_mae])
                    max_metric_error = max(max_metric_error, float(abs(expected-actual).max()))
                    np.testing.assert_allclose(expected, actual, atol=1e-10, rtol=0)
                pred = predictor.predict(candidate)
                clipped = np.clip(pred, 0, 6)
                rows = portraits[portraits.run.eq(run) & portraits['style'].eq(style)].set_index('target').loc[targets]
                np.testing.assert_allclose(rows.predicted_mean, clipped.mean(axis=0), atol=1e-12, rtol=0)
    assert copies == violations == 0
    assert all(sha256(ROOT/k) == h for k, h in record['inputs'].items())
    result = dict(passed=True, spectra=2100, evaluation_groups=18, portrait_groups=1050,
        original_inputs_unchanged=True, reconstructed_from_training_rank_normal=True,
        maximum_correlation_matrix_error=max_matrix_error, maximum_metric_error=max_metric_error,
        near_copies=copies, style_range_violations=violations, physical_validation=False,
        verifier_sha256=sha256(Path(__file__)))
    dump_json(out/'独立核验.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
