"""固定生成器下的20种子敏感性与酸类三坐标多样性；不改变当前交付。"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, dump_json, sha256, write_csv, git_head
from 生成迁移.首轮生成 import fit_generator, generate, evaluate
from 生成迁移.有界生成对照 import empirical_tables, to_normal, from_normal, common_correlation, support_scores
from 验证.感官变化与联合结构评价 import covariance, mmd_u


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype='<f8').tobytes()).hexdigest()


def cross_correlation(a, b):
    ac, bc = a-a.mean(axis=0), b-b.mean(axis=0)
    numerator = ac.T@bc
    denominator = np.outer(np.linalg.norm(ac, axis=0), np.linalg.norm(bc, axis=0))
    defined = denominator > 1e-12
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=defined), defined


def prepare_run(run, x, fs, cfg, bounded_cfg, base):
    path = base/'原量表与迁移_v1/折内模型'/f'{run}.joblib'
    pack = joblib.load(path)
    tr, va = pack['train_beer'], pack['valid_beer']
    assert not set(tr) & set(va) and len(tr)+len(va) == 250
    raw = x.loc[tr, fs]
    g = pack['generator']
    X = g['imputer'].transform(raw.to_numpy(float))
    U = g['scaler'].transform(X)
    np.testing.assert_allclose(U, g['u'], atol=1e-12)
    styles = x.loc[tr, 'tasting_category_fine'].to_numpy()
    tables = empirical_tables(X)
    bounded = fit_generator(to_normal(X, tables), styles, bounded_cfg)
    cp = base/'条件边缘生成_v1/模型'/f'{run}.joblib'
    conditional = joblib.load(cp)
    assert conditional['features'] == fs
    assert conditional['train_beer'] == tr and conditional['valid_beer'] == va
    roots = {}
    for style in ['Kriek', 'Lambic']:
        eigenvalues, eigenvectors = np.linalg.eigh(conditional['fitted'][style]['correlation'])
        assert eigenvalues.min() > 0
        roots[style] = eigenvectors*np.sqrt(eigenvalues)
    block = [fs.index(f) for f in cfg['acid_block']]
    components, aggregate = block[:2], block[2]
    observed = raw.iloc[:, aggregate].notna().to_numpy()
    q = U[:, components].sum(axis=1)/np.sqrt(2)
    beta = np.linalg.lstsq(np.column_stack([np.ones(observed.sum()), q[observed]]),
        U[observed, aggregate], rcond=None)[0]
    residual = U[:, aggregate]-beta[0]-beta[1]*q
    cutoff = np.quantile(abs(residual[observed]), cfg['training_residual_quantile'])
    state = dict(run=run, pack=pack, features=fs, block=block, bounded=bounded, tables=tables,
        conditional=conditional, normal_roots=roots, beta=beta, cutoff=float(cutoff),
        raw=raw, X=X, U=U, styles=styles)
    return state, [path, cp]


def generate_before(state, style, seed, cfg):
    rng = np.random.default_rng(seed)
    n = cfg['samples_per_style']
    if style == 'Tripel':
        normal, _ = generate(state['bounded'], style, n, rng, 'shared_pca')
        return from_normal(normal, state['tables'])
    m = state['conditional']['fitted'][style]
    normal = rng.standard_normal((n, len(state['features'])))@state['normal_roots'][style].T
    return from_normal(normal, m['tables'])


def repair(state, candidate, style):
    U, block = state['U'], state['block']
    beta, cutoff = state['beta'], state['cutoff']
    residual = U[:, block[2]]-beta[0]-beta[1]*U[:, block[:2]].sum(axis=1)/np.sqrt(2)
    complete = state['raw'].iloc[:, block].notna().all(axis=1).to_numpy()
    good = np.flatnonzero((state['styles'] == style) & complete & (abs(residual) <= cutoff+1e-12))
    if not len(good):
        raise ValueError(f'{state["run"]}/{style}: 无训练供体，禁止借用验证酒')
    V = state['pack']['generator']['scaler'].transform(candidate)
    d = cdist(V[:, block], U[good][:, block])
    nearest = np.argsort(d, axis=1, kind='stable')[:, :min(2, len(good))]
    ia, ib = good[nearest[:, 0]], good[nearest[:, -1]]
    a, direction = U[ia][:, block], U[ib][:, block]-U[ia][:, block]
    denominator = np.square(direction).sum(axis=1)
    weight = np.divide(((V[:, block]-a)*direction).sum(axis=1), denominator,
        out=np.zeros(len(candidate)), where=denominator > 1e-24)
    weight = np.clip(weight, 0, 1)
    projected = a+weight[:, None]*direction
    result = candidate.copy()
    g = state['pack']['generator']
    result[:, block] = projected*g['scaler'].scale_[block]+g['scaler'].mean_[block]
    others = [j for j in range(len(state['features'])) if j not in block]
    np.testing.assert_array_equal(result[:, others], candidate[:, others])
    err = projected[:, 2]-state['beta'][0]-state['beta'][1]*projected[:, :2].sum(axis=1)/np.sqrt(2)
    assert (abs(err) <= state['cutoff']+1e-10).all()
    return result, dict(donor_a=ia, donor_b=ib, weight=weight, eligible=good)


def metrics(state, candidate, reference, real, projections, cfg):
    g = state['pack']['generator']
    A = g['scaler'].transform(candidate)
    B, T, block = reference['heldout'], reference['training'], state['block']
    others = reference['others']
    rec = evaluate(g, candidate, real, projections)
    common, count, undefined = common_correlation(A, B, state['U'])
    rec.update(common_pair_spearman_mae=common, common_pair_count=count, undefined_spearman_pairs=undefined,
        covariance_relative_frobenius=float(np.linalg.norm(covariance(A)-reference['heldout_covariance'], 'fro') /
            reference['heldout_covariance_norm']),
        rbf_mmd2_unbiased=mmd_u(A, B, reference['squared_bandwidth']),
        calibrated_support_reject_rate=float((support_scores(state['pack']['detector'], candidate) >
            state['pack']['detector']['threshold']).mean()))
    acid = A[:, block]
    rec['block_variance_trace'] = float(np.var(acid, axis=0, ddof=1).sum())
    rec['block_pair_distance_median'] = float(np.median(pdist(acid)))
    rec['block_q10_q90_mean_width'] = float(np.diff(np.quantile(acid, cfg['tail_quantiles'], axis=0), axis=0).mean())
    rec['block_unique_fraction'] = len(np.unique(np.round(acid, cfg['rounding_decimals_for_block_uniqueness']), axis=0))/len(A)
    distance = cdist(acid, T[:, block]).min(axis=1)
    rec['block_training_nn_median'] = float(np.median(distance))
    rec['block_training_near_copy_rate'] = float((distance <= cfg['near_copy_tolerance']).mean())
    rec['lower_training_tail_fraction'] = float((acid < reference['tail_low']).mean())
    rec['upper_training_tail_fraction'] = float((acid > reference['tail_high']).mean())
    corr, defined = cross_correlation(acid, A[:, others])
    mask = reference['cross_mask']
    rec['acid_crossblock_corr_mae_train'] = float(abs(corr[mask]-reference['cross_correlation'][mask]).mean())
    rec['undefined_crossblock_pairs'] = int((mask & ~defined).sum())
    rec['crossblock_pair_count'] = int(mask.sum())
    rec['candidate_sha256'] = digest(candidate)
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='代码/A题/配置/第三问生成多种子与局部多样性.json')
    args = parser.parse_args()
    assert Path(sys.prefix).resolve() == (ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cp = ROOT/args.config
    cfg = json.loads(cp.read_text(encoding='utf8'))
    out = ROOT/cfg['output_dir']
    out.mkdir(parents=True, exist_ok=False)
    (out/'固定生成参数').mkdir()
    base = ROOT/'结果/A题/03_生成迁移'
    xp = ROOT/'赛题/A题/附件/1.csv'
    x = pd.read_csv(xp, dtype={'beer': str}).set_index('beer')
    assert x.index.is_unique and len(x) == 250
    frozen = base/'酸类联合生成修正_v1/候选谱.npz'
    old = np.load(frozen)
    fs, projections = old['features'].tolist(), old['projections']
    bc = ROOT/'代码/A题/配置/第三问有界生成.json'
    bcfg = json.loads(bc.read_text(encoding='utf8'))
    inputs = [cp, xp, frozen, bc, ROOT/'代码/A题/配置/第三问酸类联合生成修正.json',
        base/'双耦合与固定面板_v1/候选与响应.npz',
        base/'最终11款统计交付_v1/独立核验.json',
        ROOT/'文档/03_第三问/A题_生成多种子与局部多样性执行协议_20261028.md']
    inputs += [ROOT/'代码/A题'/p for p in ['生成迁移/首轮生成.py', '生成迁移/有界生成对照.py',
        '生成迁移/酸类联合生成修正.py', '验证/感官变化与联合结构评价.py']]
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in inputs}
    all_metrics, pairs, donors, references, blocks, block_index = [], [], [], [], [], []
    with threadpool_limits(limits=1):
        for ri, run in enumerate(cfg['runs']):
            state, paths = prepare_run(run, x, fs, cfg, bcfg, base)
            hashes.update({p.relative_to(ROOT).as_posix(): sha256(p) for p in paths})
            joblib.dump(state, out/'固定生成参数'/f'{run}.joblib')
            for si, style in enumerate(cfg['styles']):
                same = state['styles'] == style
                T = state['U'][same]
                valid = x.loc[state['pack']['valid_beer']]
                real = valid[valid.tasting_category_fine.eq(style)][fs].to_numpy(float)
                assert len(real) >= 2
                g, block = state['pack']['generator'], state['block']
                B = g['scaler'].transform(g['imputer'].transform(real))
                others = [j for j in range(len(fs)) if j not in block]
                cross, mask = cross_correlation(T[:, block], T[:, others])
                band = pdist(T, 'sqeuclidean')
                pos = band[band > 1e-24]
                reference = dict(training=T, heldout=B, others=others,
                    heldout_covariance=covariance(B), heldout_covariance_norm=float(np.linalg.norm(covariance(B), 'fro')),
                    squared_bandwidth=float(np.median(pos)) if len(pos) else 1.,
                    cross_correlation=cross, cross_mask=mask,
                    tail_low=np.quantile(T[:, block], cfg['tail_quantiles'][0], axis=0),
                    tail_high=np.quantile(T[:, block], cfg['tail_quantiles'][1], axis=0))
                assert mask.any() and reference['heldout_covariance_norm'] > 0
                references.append(dict(run=run, style=style, n_training_style=len(T), n_real=len(B),
                    training_block_variance_trace=float(np.var(T[:, block], axis=0, ddof=1).sum()),
                    training_block_pair_distance_median=float(np.median(pdist(T[:, block]))),
                    squared_bandwidth=reference['squared_bandwidth'], crossblock_pair_count=int(mask.sum())))
                for rep in range(cfg['seed_replicates']):
                    seed = cfg['seed_base']+rep*10000+ri*100+si*10
                    before = generate_before(state, style, seed, cfg)
                    after, info = repair(state, before, style)
                    choose = np.random.default_rng(seed+1).choice(np.flatnonzero(same), cfg['samples_per_style'], replace=True)
                    resample = state['X'][choose].copy()
                    methods = dict(selected_before=before, acid_repaired=after, resample=resample)
                    by_method = {}
                    for method, spectrum in methods.items():
                        rec = metrics(state, spectrum, reference, real, projections, cfg)
                        all_metrics.append(dict(run=run, style=style, replicate=rep, seed=seed,
                            method=method, n_generated=len(spectrum), **rec))
                        by_method[method] = rec
                        blocks.append(g['scaler'].transform(spectrum)[:, block])
                        block_index.append(dict(block_id=len(block_index), run=run, style=style,
                            replicate=rep, seed=seed, method=method))
                    pair_counts = pd.Series(list(zip(info['donor_a'], info['donor_b']))).value_counts().to_numpy()/len(before)
                    pair = dict(run=run, style=style, replicate=rep, seed=seed,
                        eligible_donors=len(info['eligible']), unique_donor_pairs=len(pair_counts),
                        donor_pair_hhi=float(np.square(pair_counts).sum()),
                        endpoint_fraction=float(((info['weight'] <= 1e-12) | (info['weight'] >= 1-1e-12)).mean()),
                        nonacid_unchanged=True, empirical_band_violations=0)
                    for name in ['block_variance_trace', 'block_pair_distance_median', 'block_q10_q90_mean_width',
                        'projection_wasserstein', 'marginal_wasserstein']:
                        denominator = by_method['selected_before'][name]
                        pair[name+'_ratio'] = by_method['acid_repaired'][name]/denominator if denominator > 1e-24 else np.nan
                    for name in cfg['primary_distribution_metrics']+['covariance_relative_frobenius', 'rbf_mmd2_unbiased']:
                        pair[name+'_delta_repair'] = by_method['acid_repaired'][name]-by_method['selected_before'][name]
                        pair[name+'_delta_resample'] = by_method['acid_repaired'][name]-by_method['resample'][name]
                    pairs.append(pair)
                    for sample, (ia, ib, w) in enumerate(zip(info['donor_a'], info['donor_b'], info['weight'])):
                        donors.append(dict(run=run, style=style, replicate=rep, sample=sample,
                            donor_a=state['pack']['train_beer'][ia], donor_b=state['pack']['train_beer'][ib], weight=float(w)))
                print(f'{run}/{style}: all {cfg["seed_replicates"]} seeds completed', flush=True)
            # Preserve partial progress after each fold without changing final comparison rules.
            write_csv(pd.DataFrame(all_metrics), out/'全部种子分布与多样性.csv')
            write_csv(pd.DataFrame(pairs), out/'修正配对代价与供体集中.csv')
    frame, paired = pd.DataFrame(all_metrics), pd.DataFrame(pairs)
    assert len(frame) == 1080 and len(paired) == 360
    write_csv(pd.DataFrame(references), out/'真实样本与训练参照.csv')
    write_csv(pd.DataFrame(donors), out/'逐样本供体权重.csv')
    write_csv(pd.DataFrame(block_index), out/'酸类块索引.csv')
    np.savez_compressed(out/'全部酸类块.npz', blocks=np.array(blocks), block_features=cfg['acid_block'])
    fold_rows = []
    numeric = [c for c in frame.select_dtypes(include='number').columns if c not in ['replicate', 'seed']]
    for (run, style, method), part in frame.groupby(['run', 'style', 'method']):
        for name in numeric:
            fold_rows.append(dict(run=run, style=style, method=method, metric=name,
                median=float(part[name].median()), q10=float(part[name].quantile(.1)), q90=float(part[name].quantile(.9))))
    write_csv(pd.DataFrame(fold_rows), out/'逐折20种子范围.csv')
    alerts = []
    for (run, style), part in paired.groupby(['run', 'style']):
        selected = frame[frame.run.eq(run)&frame['style'].eq(style)&frame.method.eq('acid_repaired')]
        variance_ratio = float(part.block_variance_trace_ratio.median())
        unique = float(selected.block_unique_fraction.median())
        proj = float(part.projection_wasserstein_ratio.median())
        alerts.append(dict(run=run, style=style, seeds=len(part), median_variance_ratio=variance_ratio,
            median_unique_fraction=unique, median_projection_ratio=proj,
            diversity_alert=variance_ratio < cfg['collapse_alert_median_variance_ratio_lt'] or
                unique < cfg['collapse_alert_median_unique_fraction_lt'],
            projection_cost_alert=proj > cfg['projection_degradation_alert_median_ratio_gt']))
    write_csv(pd.DataFrame(alerts), out/'预设警示线核验.csv')
    directions = []
    for style, part in paired.groupby('style'):
        for metric in cfg['primary_distribution_metrics']+['covariance_relative_frobenius', 'rbf_mmd2_unbiased']:
            for contrast in ['repair', 'resample']:
                column = metric+'_delta_'+contrast
                by_seed = part.groupby('replicate')[column].mean()
                wins = int(by_seed.lt(0).sum())
                directions.append(dict(style=style, metric=metric, contrast=contrast, seeds=len(by_seed),
                    mean_paired_difference=float(by_seed.mean()), q10_difference=float(by_seed.quantile(.1)),
                    q90_difference=float(by_seed.quantile(.9)), improved_seed_means=wins,
                    direction_consistent=wins/len(by_seed) >= cfg['seed_direction_consistency_fraction']))
    write_csv(pd.DataFrame(directions), out/'跨种子方向一致性.csv')
    actual = {p: sha256(ROOT/p) for p in hashes}
    assert hashes == actual
    dump_json(out/'运行记录.json', dict(status='completed', config=cfg, code_sha256=sha256(Path(__file__)),
        git_baseline=git_head(), input_sha256=hashes, environment=sys.prefix,
        packages={p: importlib.metadata.version(p) for p in ['numpy', 'scipy', 'pandas', 'scikit-learn']},
        metric_groups=len(frame), paired_groups=len(paired), synthetic_draw_rows=len(frame)*cfg['samples_per_style'],
        synthetic_rows_not_independent_beers=True, main_candidates_changed=False,
        physical_evidence_added=False, q1_q2_changed=False,
        artifacts={p.relative_to(out).as_posix(): sha256(p) for p in out.rglob('*') if p.is_file()}))
    print(pd.DataFrame(alerts).to_string(index=False))
    print(pd.DataFrame(directions).to_string(index=False))


if __name__ == '__main__':
    main()
