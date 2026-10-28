"""独立回放全部种子并从保存酸块复算多样性；不调用实验运行器。"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.spatial.distance import cdist, pdist
from scipy.stats import wasserstein_distance, rankdata
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, dump_json


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype='<f8').tobytes()).hexdigest()


def inverse_tables(normal, tables):
    result = np.empty_like(normal)
    for j, (values, probabilities) in enumerate(tables):
        result[:, j] = np.interp(ndtr(normal[:, j]), probabilities, values)
    return result


def replay_source(state, style, seed, n):
    rng = np.random.default_rng(seed)
    if style != 'Tripel':
        z = rng.standard_normal((n, len(state['features'])))@state['normal_roots'][style].T
        return inverse_tables(z, state['conditional']['fitted'][style]['tables'])
    b = state['bounded']
    ids = rng.choice(np.flatnonzero(b['styles'] == style), n, replace=True)
    z = rng.multivariate_normal(b['centers'][style], b['covariance'], n)
    u = b['pca'].inverse_transform(z)+b['residual'][ids]
    normal = b['scaler'].inverse_transform(u)
    return inverse_tables(normal, state['tables'])


def reconstruct_repair(state, before, style):
    U, js = state['U'], state['block']
    g, beta = state['pack']['generator'], state['beta']
    r = U[:, js[2]]-beta[0]-beta[1]*(U[:, js[0]]+U[:, js[1]])/np.sqrt(2)
    eligible = np.flatnonzero((state['styles'] == style)&
        state['raw'].iloc[:, js].notna().all(axis=1).to_numpy()&(abs(r) <= state['cutoff']+1e-12))
    V = g['scaler'].transform(before)
    distances = cdist(V[:, js], U[eligible][:, js])
    nearest = np.argsort(distances, axis=1, kind='stable')[:, :min(2, len(eligible))]
    ia, ib = eligible[nearest[:, 0]], eligible[nearest[:, -1]]
    a, d = U[ia][:, js], U[ib][:, js]-U[ia][:, js]
    norm = (d*d).sum(axis=1)
    w = np.divide(((V[:, js]-a)*d).sum(axis=1), norm, out=np.zeros(len(before)), where=norm > 1e-24)
    w = np.clip(w, 0, 1)
    projected = a+w[:, None]*d
    after = before.copy()
    after[:, js] = projected*g['scaler'].scale_[js]+g['scaler'].mean_[js]
    # Scalar segment calculation, independent of the vector division above.
    for i in [0, 19, 49, 99]:
        s = 0. if np.dot(d[i], d[i]) <= 1e-24 else float(np.clip(
            np.dot(V[i, js]-a[i], d[i])/np.dot(d[i], d[i]), 0, 1))
        np.testing.assert_allclose(projected[i], a[i]+s*d[i], atol=1e-12)
    return after, ia, ib, w


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='代码/A题/配置/第三问生成多种子与局部多样性.json')
    args = parser.parse_args()
    cfg = json.loads((ROOT/args.config).read_text(encoding='utf8'))
    out = ROOT/cfg['output_dir']
    manifest = json.loads((out/'运行记录.json').read_text(encoding='utf8'))
    assert manifest['code_sha256'] == sha256(ROOT/'代码/A题/验证/生成多种子与局部多样性.py')
    for p, h in manifest['input_sha256'].items():
        assert sha256(ROOT/p) == h, p
    for p, h in manifest['artifacts'].items():
        assert sha256(out/p) == h, p
    frame = pd.read_csv(out/'全部种子分布与多样性.csv')
    paired = pd.read_csv(out/'修正配对代价与供体集中.csv')
    index = pd.read_csv(out/'酸类块索引.csv')
    donor = pd.read_csv(out/'逐样本供体权重.csv', dtype={'donor_a': str, 'donor_b': str})
    archive = np.load(out/'全部酸类块.npz')
    blocks = archive['blocks']
    assert blocks.shape == (1080, 100, 3) and len(frame) == 1080 and len(paired) == 360
    metric_index = frame.set_index(['run', 'style', 'replicate', 'method'], verify_integrity=True)
    bindex = index.set_index(['run', 'style', 'replicate', 'method'], verify_integrity=True)
    x = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer': str}).set_index('beer')
    projections = np.load(ROOT/'结果/A题/03_生成迁移/酸类联合生成修正_v1/候选谱.npz')['projections']
    checked_metrics, replayed, max_diff = 0, 0, 0.
    for ri, run in enumerate(cfg['runs']):
        state = joblib.load(out/'固定生成参数'/f'{run}.joblib')
        tr, va = state['pack']['train_beer'], state['pack']['valid_beer']
        assert not set(tr)&set(va)
        g, js, fs = state['pack']['generator'], state['block'], state['features']
        for style, root in state['normal_roots'].items():
            np.testing.assert_allclose(root@root.T, state['conditional']['fitted'][style]['correlation'], atol=1e-12)
        for si, style in enumerate(cfg['styles']):
            same = state['styles'] == style
            real = x.loc[va]
            real = real[real.tasting_category_fine.eq(style)][fs].to_numpy(float)
            B = g['scaler'].transform(g['imputer'].transform(real))
            for rep in range(cfg['seed_replicates']):
                seed = cfg['seed_base']+rep*10000+ri*100+si*10
                before = replay_source(state, style, seed, cfg['samples_per_style'])
                after, ia, ib, weights = reconstruct_repair(state, before, style)
                nonacid = [j for j in range(len(fs)) if j not in js]
                np.testing.assert_array_equal(before[:, nonacid], after[:, nonacid])
                recorded = donor[donor.run.eq(run)&donor['style'].eq(style)&donor.replicate.eq(rep)].sort_values('sample')
                assert recorded.donor_a.tolist() == [tr[j] for j in ia]
                assert recorded.donor_b.tolist() == [tr[j] for j in ib]
                np.testing.assert_allclose(recorded.weight, weights, atol=1e-12)
                choice = np.random.default_rng(seed+1).choice(np.flatnonzero(same), cfg['samples_per_style'], replace=True)
                resample = state['X'][choice].copy()
                for method, C in [('selected_before', before), ('acid_repaired', after), ('resample', resample)]:
                    key = (run, style, rep, method)
                    row = metric_index.loc[key]
                    assert digest(C) == row.candidate_sha256, key
                    A = g['scaler'].transform(C)
                    stored = blocks[int(bindex.loc[key].block_id)]
                    delta = float(abs(A[:, js]-stored).max())
                    max_diff = max(delta, max_diff)
                    np.testing.assert_allclose(A[:, js], stored, atol=1e-12)
                    centered = stored-stored.mean(axis=0)
                    trace = np.square(centered).sum()/(len(stored)-1)
                    np.testing.assert_allclose(trace, row.block_variance_trace, atol=1e-12)
                    np.testing.assert_allclose(np.median(pdist(stored)), row.block_pair_distance_median, atol=1e-12)
                    unique = len(set(map(tuple, np.round(stored, 12))))/100
                    np.testing.assert_allclose(unique, row.block_unique_fraction, atol=1e-12)
                    if method == 'acid_repaired':
                        residual = stored[:, 2]-state['beta'][0]-state['beta'][1]*stored[:, :2].sum(axis=1)/np.sqrt(2)
                        assert abs(residual).max() <= state['cutoff']+1e-10
                    if rep in [0, 9, 19]:
                        a, b = A@projections, B@projections
                        wd = np.mean([wasserstein_distance(a[:, j], b[:, j]) for j in range(a.shape[1])])
                        np.testing.assert_allclose(wd, row.projection_wasserstein, atol=1e-12)
                        marginal = np.mean([wasserstein_distance(A[:, j], B[:, j]) for j in range(len(fs))])
                        np.testing.assert_allclose(marginal, row.marginal_wasserstein, atol=1e-12)
                        checked_metrics += 1
                    replayed += 1
            print(run, style, '所有种子独立回放通过', flush=True)
    # Pairwise ratios and engineering alerts use the exact declared denominator.
    for row in paired.itertuples():
        before = metric_index.loc[(row.run, row.style, row.replicate, 'selected_before')]
        after = metric_index.loc[(row.run, row.style, row.replicate, 'acid_repaired')]
        for name in ['block_variance_trace', 'block_pair_distance_median', 'block_q10_q90_mean_width',
            'projection_wasserstein', 'marginal_wasserstein']:
            if before[name] > 1e-24:
                np.testing.assert_allclose(after[name]/before[name], getattr(row, name+'_ratio'), atol=1e-12)
    alerts = pd.read_csv(out/'预设警示线核验.csv')
    for row in alerts.itertuples():
        p = paired[paired.run.eq(row.run)&paired['style'].eq(row.style)]
        a = frame[frame.run.eq(row.run)&frame['style'].eq(row.style)&frame.method.eq('acid_repaired')]
        variance, unique, projection = p.block_variance_trace_ratio.median(), a.block_unique_fraction.median(), p.projection_wasserstein_ratio.median()
        assert (variance < .5 or unique < .5) == row.diversity_alert
        assert (projection > 1.05) == row.projection_cost_alert
    directions = pd.read_csv(out/'跨种子方向一致性.csv')
    for row in directions.itertuples():
        part = paired[paired['style'].eq(row.style)].groupby('replicate')[row.metric+'_delta_'+row.contrast].mean()
        np.testing.assert_allclose(part.mean(), row.mean_paired_difference, atol=1e-12)
        assert int(part.lt(0).sum()) == row.improved_seed_means
    result = dict(status='passed', replayed_spectrum_batches=replayed,
        independently_checked_distribution_batches=checked_metrics,
        stored_acid_block_max_difference=max_diff, all_seed_rules_checked=True,
        all_hashes_checked=True, original_delivery_unchanged=True,
        diversity_warning_groups=int(alerts.diversity_alert.sum()),
        projection_cost_warning_groups=int(alerts.projection_cost_alert.sum()),
        note='internal_fixed_fit_sampling_diagnostic_not_physical_or_external_validation')
    dump_json(out/'独立核验.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
