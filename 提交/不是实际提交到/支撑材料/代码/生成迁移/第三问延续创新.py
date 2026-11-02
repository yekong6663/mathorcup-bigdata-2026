"""保留既有主实验，执行阈值自适应与折内 PLS 耦合迁移对照。"""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import joblib, scipy, sklearn
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, dump_json, write_csv, git_head
from 生成迁移.有界生成对照 import support_scores
from 评分预测.基线流程 import TrainingQuantileClipper

CONFIG = ROOT / '代码/A题/配置/第三问延续创新.json'


def affine_cell(predictor, g, x0, locked):
    """在源点截断分段中获得精确斜率和标准化坐标边界。"""
    p = len(x0)
    u0 = g['scaler'].transform(x0[None])[0]
    low = np.minimum(g['u'].min(axis=0), u0)
    high = np.maximum(g['u'].max(axis=0), u0)
    clip = predictor['clipper']
    lower, upper = clip.lower_bounds_[:p], clip.upper_bounds_[:p]
    cell_low, cell_high = np.full(p, -np.inf), np.full(p, np.inf)
    below, above = x0 < lower, x0 > upper
    active = ~(below | above)
    cell_high[below] = lower[below]
    cell_low[above] = upper[above]
    cell_low[active], cell_high[active] = lower[active], upper[active]
    scale, mean = g['scaler'].scale_, g['scaler'].mean_
    low = np.maximum(low, (cell_low - mean) / scale)
    high = np.minimum(high, (cell_high - mean) / scale)
    low[locked] = high[locked] = u0[locked]
    if np.any(low > u0 + 1e-10) or np.any(high < u0 - 1e-10):
        raise ValueError('源点不在局部分段区域')
    mask = predictor['constant_filter'].get_support()
    coefficient = np.zeros((predictor['regressor'].coef_.shape[0], len(mask)))
    coefficient[:, mask] = predictor['regressor'].coef_ / predictor['scaler'].scale_[None, :]
    B = coefficient[:, :p] * scale[None, :] * active[None, :]
    return u0, low, high, B


def main():
    if Path(sys.prefix).resolve() != (ROOT / '代码/.conda/envs/mathorcup2026').resolve():
        raise RuntimeError('必须使用仓库专属 Conda')
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base, out = ROOT / cfg['baseline_dir'], ROOT / cfg['output_dir']
    if out.exists():
        raise FileExistsError('禁止覆盖已存在实验目录')
    if not json.loads((base / '独立核验.json').read_text(encoding='utf8'))['passed']:
        raise ValueError('前序核验未通过')
    oldcfg = json.loads((ROOT / '代码/A题/配置/第三问原量表与迁移.json').read_text(encoding='utf8'))
    source_files = [CONFIG, Path(__file__), base / '迁移谱与画像.npz', base / '迁移候选路径.csv',
                    base / '缺陷逐项检查.csv', ROOT / '赛题/A题/附件/1.csv']
    source_files += sorted((base / '折内模型').glob('*.joblib')) + sorted((base / '预测器').glob('*.joblib'))
    source_files += [ROOT / '代码/A题/生成迁移/有界生成对照.py', ROOT / '代码/A题/评分预测/基线流程.py']
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in source_files}
    old = pd.read_csv(base / '迁移候选路径.csv', dtype={'source_beer': str})
    defects = pd.read_csv(base / '缺陷逐项检查.csv')
    archive = np.load(base / '迁移谱与画像.npz')
    features, targets = archive['features'].tolist(), archive['targets'].tolist()
    locked = [features.index(f) for f in oldcfg['defect_fields'] + oldcfg['frozen_derived_fields']]
    defect_pos = [targets.index(t) for t in cfg['predicted_defects']]
    data = pd.read_csv(ROOT / '赛题/A题/附件/1.csv', dtype={'beer': str}).set_index('beer')
    rows, choices, solvers, arrays, predictions, deltas, solver_deltas = [], [], [], [], [], [], []
    out.mkdir(parents=True)
    with threadpool_limits(limits=1):
        for run, run_old in old.groupby('run', sort=True):
            print(run, '延续对照求解', flush=True)
            bundle = joblib.load(base / '折内模型' / f'{run}.joblib')
            g, detector = bundle['generator'], bundle['detector']
            pred = joblib.load(base / '预测器' / f'{run}.joblib')
            P, mu = g['pca'].components_, g['centers'][oldcfg['target_style']]
            inv = np.linalg.inv(g['covariance'])
            qmat = P.T @ inv @ P / len(mu)
            center_delta = (mu - g['centers'][oldcfg['source_style']]) @ P
            valid = data.loc[bundle['valid_beer']]
            target = valid[valid.tasting_category_fine.eq(oldcfg['target_style'])]
            heldout_u = g['scaler'].transform(g['imputer'].transform(target[features].to_numpy(float))) if len(target) else None
            for source_id, group in run_old.groupby('source_row'):
                first = group[group.step.eq(0)].iloc[0]
                beer = first.source_beer
                x0 = archive['source_spectra'][source_id]
                u0 = g['scaler'].transform(x0[None])[0]
                f0 = pred.predict(x0[None])[0]
                z0 = g['pca'].transform(u0[None])[0] - mu
                D0 = float(z0 @ inv @ z0 / len(mu))
                checks = defects[defects.row.eq(first.row)]
                cap = {}
                for feat, ff in checks[checks.applicable].groupby('feature'):
                    j = features.index(feat)
                    cap[j] = max(x0[j], np.log10(ff.threshold.min()))
                adaptive_locked = [j for j in locked if j not in cap]
                _, low, high, B = affine_cell(pred, g, x0, locked)

                def candidate(c, method, step, weight=0.0, solver_id=-1):
                    c = np.array(c, copy=True)
                    u = g['scaler'].transform(c[None])[0]
                    z = g['pca'].transform(u[None])[0] - mu
                    D, C = float(z @ inv @ z / len(mu)), float(np.mean((u-u0)**2))
                    f = pred.predict(c[None])[0]
                    diff = np.clip(f, 0, 6) - np.clip(f0, 0, 6)
                    score = float(support_scores(detector, c[None])[0])
                    failures = 0
                    for check in checks[checks.applicable].itertuples():
                        value = 10**c[features.index(check.feature)]
                        failures += max(value/check.threshold-1, 0) > check.source_excess+1e-7
                    lock = adaptive_locked if method == 'adaptive_cap' else locked
                    row = dict(row=len(rows), source_row=int(source_id), run=run, source_beer=beer,
                               method=method, step=step, cost_weight_context=weight, solver_id=solver_id,
                               D=D, C=C, distance_reduction=1-D/D0, support_score=score,
                               support_threshold=detector['threshold'], support_pass=score<=detector['threshold'],
                               known_threshold_failures=int(failures), known_threshold_checks=int(checks.applicable.sum()),
                               five_prediction_max_increase=float(diff[defect_pos].max()),
                               five_prediction_pass=bool((diff[defect_pos]<=1e-7).all()),
                               locked_max_change=float(np.abs(c[lock]-x0[lock]).max()),
                               target_heldout_nn_distance=float(cdist(u[None], heldout_u).min()/np.sqrt(len(u))) if heldout_u is not None else np.nan,
                               affine_max_error=float(np.abs(f-f0-B@(u-u0)).max()) if method.startswith('qp_') else np.nan,
                               source_missing_features=int(first.source_missing_features),
                               physical_verification_status='information_insufficient')
                    arrays.append(c); predictions.append(np.clip(f,0,6)); deltas.append(diff); rows.append(row)
                    return row

                path_groups = {}
                for method in ['locked_path', 'adaptive_cap']:
                    local = []
                    for step in cfg['steps']:
                        if method == 'locked_path':
                            oldrow = group[group.method.eq(method) & group.step.eq(step)].iloc[0]
                            c = archive['spectra'][int(oldrow.row)]
                        else:
                            u = np.clip(u0+step*center_delta, g['u'].min(axis=0), g['u'].max(axis=0))
                            c = g['scaler'].inverse_transform(u[None])[0] if step else x0.copy()
                            c[adaptive_locked] = x0[adaptive_locked]
                            for j, bound in cap.items():
                                c[j] = min(c[j], bound)
                        local.append(candidate(c, method, step))
                    path_groups[method] = local

                for weight in cfg['cost_weights']:
                    candidates = dict(path_groups)
                    for sensory in [False, True]:
                        method = 'qp_sensory' if sensory else 'qp_free'
                        free = np.flatnonzero(high-low > 1e-12)
                        Q = qmat[np.ix_(free, free)] + np.eye(len(free))*weight/len(u0)
                        linear = (2*P.T@inv@z0/len(mu))[free]
                        A = B[np.ix_(defect_pos, free)]
                        def objective(v): return float(D0 + linear@v + v@Q@v)
                        def gradient(v): return linear + 2*Q@v
                        constraints = [{'type':'ineq', 'fun':lambda v:-A@v, 'jac':lambda v:-A}] if sensory else []
                        result = minimize(objective, np.zeros(len(free)), jac=gradient,
                                          bounds=list(zip(low[free]-u0[free], high[free]-u0[free])),
                                          constraints=constraints, method=cfg['solver']['method'],
                                          options={k:cfg['solver'][k] for k in ['ftol','maxiter']})
                        delta = np.zeros(len(u0)); delta[free] = result.x
                        violation = max(0., float((low-u0-delta).max()), float((u0+delta-high).max()),
                                        float((B[defect_pos]@delta).max()) if sensory else 0.)
                        accepted = bool(result.success and np.isfinite(delta).all() and violation<=cfg['solver']['feasibility_tolerance'])
                        sid = len(solvers)
                        solvers.append(dict(solver_id=sid,run=run,source_beer=beer,source_row=int(source_id),method=method,
                                            cost_weight=weight,success=bool(result.success),accepted=accepted,
                                            iterations=int(result.nit),message=str(result.message),max_violation=violation,
                                            objective_at_origin=D0,objective_at_solution=float(result.fun),free_dimensions=len(free)))
                        solver_deltas.append(delta)
                        local = []
                        for step in (cfg['steps'] if accepted else [0.]):
                            c = g['scaler'].inverse_transform((u0+step*delta)[None])[0] if step else x0.copy()
                            c[locked] = x0[locked]
                            local.append(candidate(c, method, step, weight, sid))
                        candidates[method] = local
                    for method, local in candidates.items():
                        valid_rows = [r for r in local if r['support_pass'] and not r['known_threshold_failures']
                                      and (method!='qp_sensory' or r['five_prediction_pass'])]
                        best = min(valid_rows,key=lambda r:(r['D']+weight*r['C'],r['step'])) if valid_rows else None
                        choices.append(dict(run=run,source_beer=beer,method=method,cost_weight=weight,
                                            selected_row=best['row'] if best else -1,
                                            status='selected_partial_constraints_only' if best else 'no_supported_candidate'))
    np.savez_compressed(out/'候选谱与预测.npz', spectra=np.array(arrays), predictions=np.array(predictions),
                        prediction_deltas=np.array(deltas), solver_deltas=np.array(solver_deltas),
                        features=np.array(features),targets=np.array(targets))
    table, sel = pd.DataFrame(rows), pd.DataFrame(choices)
    detail = sel.merge(table, left_on='selected_row',right_on='row',suffixes=('','_candidate'),how='left')
    detail['scope'] = np.where(detail.run.eq('full'),'full_display','heldout')
    summary = detail.groupby(['scope','method','cost_weight']).agg(
        n=('source_beer','size'), distance_reduction=('distance_reduction','mean'), cost=('C','mean'),
        support_pass=('support_pass','sum'),known_fail=('known_threshold_failures','sum'),
        five_prediction_pass=('five_prediction_pass','sum'),mean_step=('step','mean'),
        positive_steps=('step',lambda s:int((s>0).sum())),heldout_nn=('target_heldout_nn_distance','mean')).reset_index()
    for name, df in [('全部候选',table),('候选选择',sel),('求解器记录',pd.DataFrame(solvers)),('选择明细',detail),('方法对照',summary)]:
        write_csv(df,out/f'{name}.csv')
    if hashes != {p.relative_to(ROOT).as_posix():sha256(p) for p in source_files}:
        raise ValueError('运行期间输入变化')
    dump_json(out/'运行记录.json',dict(status='pending_independent_check',config=cfg,git_head_at_run=git_head(),
              source_hashes=hashes,versions={'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},
              n_candidates=len(rows),n_solvers=len(solvers),n_accepted=sum(s['accepted'] for s in solvers),
              physical_feasibility_verified=False,individual_causal_effect_identified=False,
              artifacts={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))
    print(summary.to_string(index=False),flush=True)


if __name__ == '__main__': main()
