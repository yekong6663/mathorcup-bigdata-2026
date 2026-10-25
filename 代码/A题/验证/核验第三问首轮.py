"""从原始附件、划分与候选谱独立重算先导指标，不调用生成器或其评价函数。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, dump_json


def main():
    assert Path(sys.prefix).resolve() == (ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    out = ROOT/'结果/A题/03_生成迁移/首轮生成_v1'
    m = json.loads((out/'运行记录.json').read_text(encoding='utf-8'))
    for k, v in m['source_hashes'].items():
        assert sha256(ROOT/k) == v, k
    for k, v in m['code_hashes'].items():
        assert sha256(ROOT/k) == v, k
    for k, v in m['artifacts'].items():
        assert sha256(out/k) == v, k
    assert sha256(ROOT/'代码/A题/配置/第三问首轮生成.json') == m['config_sha256']
    z = np.load(out/'候选谱.npz', allow_pickle=False)
    C, features, projections = z['spectra'], z['features'].tolist(), z['projections']
    idx = pd.read_csv(out/'候选谱索引.csv', dtype={'donor_beer': str})
    splits = pd.read_csv(out/'样本划分.csv', dtype={'beer': str})
    scores = pd.read_csv(out/'留出分布评价.csv')
    x = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer': str}).set_index('beer')
    assert C.shape == (4200, 231) and len(idx) == 4200 and np.isfinite(C).all()
    assert idx.row.tolist() == list(range(len(C)))
    assert len(scores) == 36 and idx.physical_status.eq('information_insufficient').all()
    for repeat in [1, 2]:
        v = splits[splits.run.str.startswith(f'r{repeat}') & splits.part.eq('valid')]
        assert len(v) == 250 and v.beer.nunique() == 250
    checked = 0
    with threadpool_limits(limits=1):
        for run, split in splits.groupby('run'):
            tr = split.loc[split.part.eq('train'), 'beer'].tolist()
            va = split.loc[split.part.eq('valid'), 'beer'].tolist()
            assert not set(tr) & set(va) and set(tr) | set(va) == set(x.index)
            im = SimpleImputer(strategy='median', keep_empty_features=True).fit(x.loc[tr, features])
            sc = StandardScaler().fit(im.transform(x.loc[tr, features]))
            U = sc.transform(im.transform(x.loc[tr, features]))
            dist = cdist(U, U)
            np.fill_diagonal(dist, np.inf)
            threshold = np.quantile(dist.min(axis=1), .95)
            for (style, method), rows in idx[idx.run.eq(run)].groupby(['style', 'method']):
                assert len(rows) == 100 and set(rows.donor_beer) <= set(tr)
                assert x.loc[rows.donor_beer, 'tasting_category_fine'].eq(style).all()
                c = C[rows.row]
                if method == 'resample':
                    np.testing.assert_allclose(c, im.transform(x.loc[rows.donor_beer, features]), atol=1e-10)
                u = sc.transform(c)
                valid = [b for b in va if x.loc[b, 'tasting_category_fine'] == style]
                v = sc.transform(im.transform(x.loc[valid, features]))
                pred = u @ projections
                truth = v @ projections
                wd = np.mean([wasserstein_distance(pred[:, j], truth[:, j]) for j in range(projections.shape[1])])
                marginal = np.mean([wasserstein_distance(u[:, j], v[:, j]) for j in range(len(features))])
                # pandas与生成脚本的手工秩相关实现独立。
                ru, rv = pd.DataFrame(u).corr(method='spearman').to_numpy(), pd.DataFrame(v).corr(method='spearman').to_numpy()
                pairs = np.triu(np.isfinite(ru) & np.isfinite(rv), 1)
                error = np.abs(ru[pairs]-rv[pairs]).mean()
                nn = cdist(u, U).min(axis=1)
                outside = (u < U.min(axis=0)-1e-10) | (u > U.max(axis=0)+1e-10)
                vn = cdist(v, U).min(axis=1)
                vo = (v < U.min(axis=0)-1e-10) | (v > U.max(axis=0)+1e-10)
                row = scores[scores.run.eq(run) & scores['style'].eq(style) & scores.method.eq(method)].iloc[0]
                expected = [wd, marginal, error, (nn <= 1e-8).mean(), ((nn > threshold) | outside.any(axis=1)).mean(),
                            ((vn > threshold) | vo.any(axis=1)).mean(), outside.mean(), nn.mean()]
                names = ['projection_wasserstein', 'marginal_wasserstein', 'spearman_structure_mae', 'near_copy_rate',
                         'candidate_support_reject_rate', 'heldout_support_reject_rate',
                         'candidate_out_of_range_cell_rate', 'nn_distance_mean']
                np.testing.assert_allclose(row[names].to_numpy(float), expected, atol=1e-9, rtol=1e-9)
                assert int(row.n_heldout) == len(valid)
                checked += 1
    fields = pd.read_csv(out/'字段合同.csv')
    assert len(fields) == fields.feature.nunique() == 231
    assert fields.exceptions.sum() == 80 and fields.source_version_differences.sum() == 0
    portraits = pd.read_csv(out/'感官画像汇总.csv')
    assert len(portraits) == 2100 and not portraits.raw_scale_verified.any()
    assert (portraits.q10_z <= portraits.q90_z).all()
    dump_json(out/'独立核验.json', {'passed': True, 'candidate_rows': len(C), 'heldout_metric_groups_recomputed': checked,
              'split_isolation_checked': True, 'resample_rows_reconstructed': 1800,
              'source_hashes_unchanged': True, 'code_and_artifact_hashes_checked': True,
              'scope': '先导生成产物、训练隔离、来源及分布指标复算；不代表物理可行或迁移完成',
              'checker_sha256': sha256(Path(__file__))})
    print('独立核验通过：4200条候选、36组分布指标、6次划分、字段例外与来源哈希。')


if __name__ == '__main__':
    main()
