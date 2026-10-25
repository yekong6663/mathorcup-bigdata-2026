"""第三问固定配置先导：字段核验、同折隔离、真实重采样与共享低维生成。"""
from pathlib import Path
import sys
import time
import json
import importlib.metadata
import numpy as np
import pandas as pd
import joblib
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance, rankdata
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, dump_json, write_csv, sha256, git_head, align_samples
from 评分预测.基线流程 import make_model

CONFIG = ROOT/'代码/A题/配置/第三问首轮生成.json'


def contract(features, x, out):
    """直接复核附件8，避免把源版本差异或中位误差当全列证据。"""
    book = ROOT/'赛题/A题/附件/8.xlsx'
    meta = pd.read_excel(book, sheet_name='Sensory thresholds')
    meta = meta[meta.field_name_R.isin(features)].set_index('field_name_R')
    assert meta.index.is_unique
    meta = meta.loc[features]
    cal = pd.read_excel(book, sheet_name='Calibrated chemical dataset', dtype={'beer': str}).set_index('beer').loc[x.beer]
    original = pd.read_excel(ROOT/'学习/A题原始数据核验/2024_原始补充数据.xlsx',
                             sheet_name='Calibrated chemical dataset', dtype={'beer': str}).set_index('beer').loc[x.beer]
    derived = {'kcalperc', 'esters_sum', 'acids_sum', 'aroma_hops_sum', 'sulfur_sum'}
    rows, exceptions = [], []
    funcs = {'identity': lambda v: v, 'log10': np.log10, 'ln': np.log}
    for f in features:
        m = meta.loc[f]
        row = {'feature': f, 'role': 'derived_unknown_formula' if f in derived else 'measured_or_aggregate',
               'unit_metadata': m.unit, 'chemical_name': m.chemical_name, 'threshold_mean_metadata': m.threshold_mean,
               'threshold_median_metadata': m.threshold_median, 'transformation': 'unknown',
               'transform_status': 'not_in_calibrated_sheet', 'positive_pairs': 0, 'exceptions': 0,
               'zero_calibrated': 0, 'source_version_differences': 0,
               'derived_formula': 'unverified' if f in derived else 'not_applicable_or_not_identified',
               'generation_scale': 'supplied_coordinate', 'physical_check_status': 'information_insufficient',
               'evidence': '8.xlsx/Sensory thresholds; positive-pair comparison only'}
        if f in cal:
            a, b = x[f].to_numpy(float), cal[f].to_numpy(float)
            mask = np.isfinite(a) & np.isfinite(b) & (b > 0)
            fits = {k: np.isclose(a[mask], fn(b[mask]), rtol=1e-7, atol=1e-7) for k, fn in funcs.items()}
            best = max(fits, key=lambda k: fits[k].sum())
            bad = np.flatnonzero(mask)[~fits[best]]
            row.update(transformation=best, positive_pairs=int(mask.sum()), exceptions=len(bad),
                       zero_calibrated=int((b == 0).sum()),
                       transform_status='positive_pairs_all_match_'+best if not len(bad) else 'positive_pair_exceptions_'+best,
                       source_version_differences=int((~np.isclose(b, original[f], rtol=1e-7, atol=1e-7, equal_nan=True)).sum()))
            exceptions.extend({'beer': x.beer.iloc[i], 'feature': f, 'input': a[i], 'calibrated': b[i],
                               'best_transform': best} for i in bad)
        rows.append(row)
    frame = pd.DataFrame(rows)
    write_csv(frame, out/'字段合同.csv')
    write_csv(pd.DataFrame(exceptions), out/'附件校准例外.csv')
    # 仅登记题面指定项；未知阈值/代理不伪造，阈值元数据不是已验证约束。
    defects = frame[frame.feature.isin(['DMS', 'X4VG', 'X2.3.butanedione', 'X.E..2.nonenal'])].copy()
    defects = pd.concat([defects, pd.DataFrame([{'feature': 'Stale hops', 'role': 'sensory_not_unique_chemical',
                                               'physical_check_status': 'information_insufficient'}])], ignore_index=True)
    write_csv(defects, out/'指定缺陷核验入口.csv')
    return frame


def fit_generator(X, styles, cfg):
    imputer = SimpleImputer(strategy='median', keep_empty_features=True).fit(X)
    filled = imputer.transform(X)
    scaler = StandardScaler().fit(filled)
    u = scaler.transform(filled)
    pca = PCA(n_components=cfg['pca_components'], svd_solver='full').fit(u)
    z = pca.transform(u)
    residual = u - pca.inverse_transform(z)
    raw = {s: z[styles == s].mean(axis=0) for s in np.unique(styles)}
    centers = {s: (sum(styles == s)*raw[s]+cfg['mean_shrinkage_kappa']*z.mean(axis=0)) /
               (sum(styles == s)+cfg['mean_shrinkage_kappa']) for s in raw}
    within = z - np.array([raw[s] for s in styles])
    cov = within.T @ within / (len(X)-len(raw))
    gamma = cfg['covariance_diagonal_weight']
    cov = (1-gamma)*cov + gamma*np.diag(np.diag(cov)) + np.eye(z.shape[1])*cfg['covariance_epsilon']
    nn = cdist(u, u)
    np.fill_diagonal(nn, np.inf)
    return dict(imputer=imputer, scaler=scaler, pca=pca, u=u, z=z, residual=residual,
                centers=centers, covariance=cov, styles=styles,
                support_nn=float(np.quantile(nn.min(axis=1), cfg['support_nn_quantile'])))


def generate(g, style, n, rng, method):
    indices = rng.choice(np.flatnonzero(g['styles'] == style), n, replace=True)
    if method == 'resample':
        u = g['u'][indices].copy()
    else:
        z = rng.multivariate_normal(g['centers'][style], g['covariance'], n)
        u = g['pca'].inverse_transform(z) + g['residual'][indices]
    return g['scaler'].inverse_transform(u), indices


def rank_corr(v):
    ranks = rankdata(v, axis=0)
    ranks -= ranks.mean(axis=0)
    norm = np.sqrt((ranks*ranks).sum(axis=0))
    good = norm > 1e-12
    ranks[:, good] /= norm[good]
    return ranks.T @ ranks, good


def evaluate(g, candidate, heldout, projections):
    u = g['scaler'].transform(candidate)
    v = g['scaler'].transform(g['imputer'].transform(heldout))
    up, vp = u @ projections, v @ projections
    corr_u, gu = rank_corr(u)
    corr_v, gv = rank_corr(v)
    pairs = np.triu(np.outer(gu & gv, gu & gv), 1)
    nn = cdist(u, g['u']).min(axis=1)
    vrange = ((v < g['u'].min(axis=0)-1e-10) | (v > g['u'].max(axis=0)+1e-10))
    crange = ((u < g['u'].min(axis=0)-1e-10) | (u > g['u'].max(axis=0)+1e-10))
    vnn = cdist(v, g['u']).min(axis=1)
    return {'projection_wasserstein': float(np.mean([wasserstein_distance(up[:, j], vp[:, j]) for j in range(up.shape[1])])),
            'marginal_wasserstein': float(np.mean([wasserstein_distance(u[:, j], v[:, j]) for j in range(u.shape[1])])),
            'spearman_structure_mae': float(np.abs(corr_u[pairs]-corr_v[pairs]).mean()),
            'correlation_pairs': int(pairs.sum()), 'near_copy_rate': float((nn <= 1e-8).mean()),
            'candidate_out_of_range_cell_rate': float(crange.mean()),
            'candidate_support_reject_rate': float(((nn > g['support_nn']) | crange.any(axis=1)).mean()),
            'heldout_support_reject_rate': float(((vnn > g['support_nn']) | vrange.any(axis=1)).mean()),
            'nn_distance_mean': float(nn.mean()), 'n_heldout': len(v), 'n_candidate': len(u)}


def main():
    if Path(sys.prefix).resolve() != (ROOT/'代码/.conda/envs/mathorcup2026').resolve():
        raise RuntimeError('必须使用仓库专属Conda')
    cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
    out = ROOT/cfg['output_dir']
    if out.exists():
        raise FileExistsError('版本目录已存在；新配置必须使用新目录')
    out.mkdir(parents=True)
    source_paths = [ROOT/f'赛题/A题/附件/{f}' for f in ['1.csv', '4.csv', '8.xlsx']]
    source_paths += [ROOT/'学习/A题原始数据核验/2024_原始补充数据.xlsx',
                     ROOT/'结果/A题/00_审查修正/逐项修订_v1/第一问逐目标使用提示.csv']
    source_hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in source_paths}
    start = time.perf_counter()
    x, y = (pd.read_csv(ROOT/f'赛题/A题/附件/{f}', dtype={'beer': str, 'beer_id': str}) for f in ['1.csv', '4.csv'])
    x, y = align_samples(x, y, 'beer')
    ids = ['beer', 'beer_id', 'tasting_category_fine']
    features, targets = [c for c in x if c not in ids], [c for c in y if c not in ids]
    X, Y, styles = x[features].to_numpy(float), y[targets].to_numpy(float), x.tasting_category_fine.to_numpy()
    assert (len(x), len(features), len(targets)) == (250, 231, 50)
    assert pd.util.hash_pandas_object(x[features], index=False).nunique() == len(x), '重复谱须改组划分'
    fields = contract(features, x, out)
    warnings = pd.read_csv(source_paths[-1]).set_index('target').loc[targets]
    prng = np.random.default_rng(cfg['projection_seed'])
    projections = prng.normal(size=(len(features), cfg['projection_count']))
    projections /= np.linalg.norm(projections, axis=0)
    jobs = []
    splits = []
    for repeat, seed in enumerate(cfg['outer_seeds'], 1):
        for fold, (tr, va) in enumerate(StratifiedKFold(cfg['outer_folds'], shuffle=True, random_state=seed).split(X, styles), 1):
            jobs.append((f'r{repeat}f{fold}', tr, va, seed+fold*100))
            splits.extend({'run': f'r{repeat}f{fold}', 'beer': x.beer.iloc[i], 'part': part} for part, ii in [('train', tr), ('valid', va)] for i in ii)
    jobs.append(('full', np.arange(len(X)), np.array([], dtype=int), cfg['final_seed']))
    metrics, samples, spectra, portraits, predictions, latent_summaries = [], [], [], [], [], []
    write_csv(pd.DataFrame(splits), out/'样本划分.csv')
    with threadpool_limits(limits=1):
        for run, tr, va, seed in jobs:
            print(f'{run}: 训练与生成', flush=True)
            g = fit_generator(X[tr], styles[tr], cfg)
            predictor = make_model(cfg['q1_fixed_spec']).fit(X[tr], Y[tr])
            if len(va):
                p = predictor.predict(X[va])
                for j, target in enumerate(targets):
                    predictions.append({'run': run, 'target': target, 'n': len(va),
                                        'mae_z': float(np.abs(p[:, j]-Y[va, j]).mean())})
            rng = np.random.default_rng(seed)
            for style in cfg['styles']:
                for method in ['resample', 'shared_pca']:
                    c, donor = generate(g, style, cfg['samples_per_style'], rng, method)
                    assert c.shape == (cfg['samples_per_style'], len(features)) and np.isfinite(c).all()
                    offset = len(samples)
                    samples.extend({'row': offset+i, 'run': run, 'style': style, 'method': method,
                                    'sample': i, 'donor_beer': x.beer.iloc[tr[d]],
                                    'donor_role': 'full_imputed_row' if method == 'resample' else 'residual_only',
                                    'physical_status': 'information_insufficient'} for i, d in enumerate(donor))
                    spectra.append(c)
                    h = predictor.predict(c)
                    for j, t in enumerate(targets):
                        portraits.append({'run': run, 'style': style, 'method': method, 'target': t,
                                          'mean_z': float(h[:, j].mean()), 'q10_z': float(np.quantile(h[:, j], .1)),
                                          'q90_z': float(np.quantile(h[:, j], .9)),
                                          'q1_prediction_warning': bool(warnings.loc[t, 'has_prediction_warning']),
                                          'scale': 'predicted_Z_not_observed_score', 'raw_scale_verified': False})
                    if len(va):
                        valid = X[va[styles[va] == style]]
                        metrics.append({'run': run, 'style': style, 'method': method,
                                        **evaluate(g, c, valid, projections)})
            latent_summaries.append({'run': run, 'train_n': len(tr),
                                     'pca_variance_retained': float(g['pca'].explained_variance_ratio_.sum()),
                                     'support_nn_threshold': g['support_nn']})
            if run == 'full':
                joblib.dump({'generator': g, 'predictor': predictor, 'features': features, 'targets': targets,
                             'training_beers': x.beer.tolist(), 'config': cfg}, out/'全量先导模型.joblib')
    np.savez_compressed(out/'候选谱.npz', spectra=np.vstack(spectra), features=np.array(features), projections=projections)
    write_csv(pd.DataFrame(samples), out/'候选谱索引.csv')
    write_csv(pd.DataFrame(metrics), out/'留出分布评价.csv')
    write_csv(pd.DataFrame(portraits), out/'感官画像汇总.csv')
    write_csv(pd.DataFrame(predictions), out/'同折预测器误差.csv')
    write_csv(pd.DataFrame(latent_summaries), out/'拟合摘要.csv')
    assert source_hashes == {p.relative_to(ROOT).as_posix(): sha256(p) for p in source_paths}
    code_paths = [Path(__file__), ROOT/'代码/A题/评分预测/基线流程.py', ROOT/'代码/A题/数据处理/准备数据.py']
    dump_json(out/'运行记录.json', {'status': 'pilot_completed_pending_independent_check', 'config': cfg,
              'config_sha256': sha256(CONFIG), 'git_head_at_run': git_head(), 'source_hashes': source_hashes,
              'code_hashes': {p.relative_to(ROOT).as_posix(): sha256(p) for p in code_paths},
              'environment': sys.prefix, 'elapsed_seconds': time.perf_counter()-start,
              'versions': {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'openpyxl']},
              'field_status_counts': fields.transform_status.value_counts().to_dict(),
              'calibration_source_differences': int(fields.source_version_differences.sum()),
              'calibration_exceptions': int(fields.exceptions.sum()), 'spectra_rows': len(samples),
              'physical_success_claimed': False, 'migration_executed': False,
              'artifacts': {p.name: sha256(p) for p in out.iterdir() if p.is_file()}})
    print(f'完成：{out}', flush=True)


if __name__ == '__main__':
    main()
