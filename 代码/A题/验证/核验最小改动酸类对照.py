"""从保存块、原种子及独立QP核验约束、最小性、回退与升格条件。"""
from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize, Bounds, LinearConstraint
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import cdist, pdist
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, dump_json
from 验证.核验生成多种子与局部多样性 import replay_source
from 生成迁移.最小改动酸类修正 import minimally_repair


def main():
    cp = ROOT/'代码/A题/配置/第三问最小改动酸类修正.json'
    cfg = json.loads(cp.read_text(encoding='utf8'))
    out, source = ROOT/cfg['output_dir'], ROOT/cfg['reference_dir']
    record = json.loads((out/'运行记录.json').read_text(encoding='utf8'))
    assert record['code_sha256'] == sha256(ROOT/'代码/A题/验证/运行最小改动酸类对照.py')
    for p, h in record['input_sha256'].items():
        assert sha256(ROOT/p) == h, p
    for p, h in record['artifacts'].items():
        assert sha256(out/p) == h, p
    study = json.loads((source/'运行记录.json').read_text(encoding='utf8'))['config']
    ix = pd.read_csv(out/'酸类块索引.csv').set_index(['run', 'style', 'replicate', 'method'])
    blocks = np.load(out/'全部酸类块.npz')['blocks']
    oldix = pd.read_csv(source/'酸类块索引.csv').set_index(['run', 'style', 'replicate', 'method'])
    oldblocks = np.load(source/'全部酸类块.npz')['blocks']
    points = pd.read_csv(out/'逐点最小性证据.csv')
    frame = pd.read_csv(out/'全部种子对照.csv')
    results = frame.set_index(['run', 'style', 'replicate', 'method'])
    assert blocks.shape == (720, 100, 3) and len(points) == 72000
    qp_checks, unchanged_points, checked_batches, metric_checks = 0, 0, 0, 0
    qp_error, max_kkt = 0., 0.
    xp = ROOT/'赛题/A题/附件/1.csv'
    raw = pd.read_csv(xp, dtype={'beer': str}).set_index('beer')
    P = np.load(ROOT/'结果/A题/03_生成迁移/酸类联合生成修正_v1/候选谱.npz')['projections']
    for ri, run in enumerate(study['runs']):
        state = joblib.load(source/'固定生成参数'/f'{run}.joblib')
        g, js = state['pack']['generator'], state['block']
        for si, style in enumerate(study['styles']):
            train = state['U'][state['styles'] == style][:, js]
            lower, upper = train.min(axis=0), train.max(axis=0)
            beta, c = state['beta'], state['cutoff']
            a, b = np.array([-beta[1]/np.sqrt(2), -beta[1]/np.sqrt(2), 1.]), beta[0]
            valid = raw.loc[state['pack']['valid_beer']]
            real = valid[valid.tasting_category_fine.eq(style)][state['features']].to_numpy(float)
            real_u = g['scaler'].transform(g['imputer'].transform(real))
            for rep in range(20):
                seed = study['seed_base']+rep*10000+ri*100+si*10
                before = replay_source(state, style, seed, 100)
                v = g['scaler'].transform(before)[:, js]
                accepted = ((v >= lower-1e-10).all(axis=1)&(v <= upper+1e-10).all(axis=1)&(abs(v@a-b) <= c+1e-10))
                old = oldblocks[int(oldix.loc[(run, style, rep, 'acid_repaired')].block_id)]
                oldmove = np.square(old-v).sum(axis=1)
                for variant in cfg['variants']:
                    key = (run, style, rep, variant)
                    u = blocks[int(ix.loc[key].block_id)]
                    saved = points[points.run.eq(run)&points['style'].eq(style)&points.replicate.eq(rep)&
                        points.method.eq(variant)].sort_values('sample')
                    np.testing.assert_array_equal(saved.initially_feasible, accepted)
                    np.testing.assert_array_equal(u[accepted], v[accepted])
                    assert (u >= lower-1e-10).all() and (u <= upper+1e-10).all() and (abs(u@a-b) <= c+1e-10).all()
                    move = np.square(u-v).sum(axis=1)
                    assert (move <= oldmove+1e-9).all()
                    np.testing.assert_allclose(move, saved.squared_movement, atol=1e-12)
                    np.testing.assert_allclose(oldmove, saved.old_squared_movement, atol=1e-12)
                    if variant == 'gated_segment':
                        np.testing.assert_allclose(u[~accepted], old[~accepted], atol=1e-12)
                    else:
                        lam = saved.dual.to_numpy()
                        kkt = float(abs(u-np.clip(v-lam[:, None]*a, lower, upper)).max())
                        max_kkt = max(max_kkt, kkt)
                        assert kkt < 2e-10
                        assert abs((u@a)[lam > 1e-12]-(b+c)).max(initial=0) < 2e-10
                        assert abs((u@a)[lam < -1e-12]-(b-c)).max(initial=0) < 2e-10
                        if rep in [0, 9, 19]:
                            selected = np.argsort(-oldmove, kind='stable')[:4]
                            for i in selected:
                                optimize = minimize(lambda z: .5*np.square(z-v[i]).sum(), old[i],
                                    jac=lambda z: z-v[i], method='SLSQP', bounds=Bounds(lower, upper),
                                    constraints=LinearConstraint(a, b-c, b+c),
                                    options=dict(ftol=1e-12, maxiter=500))
                                assert optimize.success, (run, style, rep, i, optimize.message)
                                error = abs(optimize.fun-.5*move[i])
                                qp_error = max(qp_error, float(error))
                                assert error < 1e-8
                                qp_checks += 1
                    # The repair operator must not change its own feasible output.
                    reconstructed = before.copy()
                    reconstructed[:, js] = u*g['scaler'].scale_[js]+g['scaler'].mean_[js]
                    again, _ = minimally_repair(state, reconstructed, style, variant, cfg)
                    np.testing.assert_array_equal(again, reconstructed)
                    if rep in [0, 19]:
                        A = g['scaler'].transform(reconstructed)
                        ap, bp = A@P, real_u@P
                        wd = np.mean([wasserstein_distance(ap[:, j], bp[:, j]) for j in range(P.shape[1])])
                        np.testing.assert_allclose(wd, results.loc[key].projection_wasserstein, atol=1e-12)
                        np.testing.assert_allclose(np.var(u, axis=0, ddof=1).sum(),
                            results.loc[key].block_variance_trace, atol=1e-12)
                        metric_checks += 1
                    unchanged_points += int(accepted.sum())
                    checked_batches += 1
            print(run, style, '逐点约束与独立QP核验完成', flush=True)
    gate = pd.read_csv(out/'预设逐项验收.csv')
    old = pd.read_csv(source/'全部种子分布与多样性.csv').query("method == 'acid_repaired'")
    trainvar = frame[['run', 'style', 'train_block_variance']].drop_duplicates()
    old = old.merge(trainvar, on=['run', 'style'], validate='many_to_one')
    old['variance_calibration_error'] = abs(np.log(old.block_variance_trace/old.train_block_variance))
    for row in gate.itertuples():
        new = frame[frame.method.eq(row.method)&frame['style'].eq(row.style)]
        ref = old[old['style'].eq(row.style)]
        if row.criterion.endswith('_ratio'):
            name = 'covariance_relative_frobenius' if row.criterion == 'covariance_ratio' else row.criterion[:-6]
            value = new[name].mean()/ref[name].mean()
        elif row.criterion == 'block_unique_fraction_decrease':
            value = ref.block_unique_fraction.mean()-new.block_unique_fraction.mean()
        else:
            name = row.criterion[:-9]
            value = new[name].mean()-ref[name].mean()
        np.testing.assert_allclose(value, row.value, atol=1e-12)
        assert bool(value <= row.limit) == row.passed
    accepted = [v for v in cfg['variants'] if gate[gate.method.eq(v)].passed.all()]
    selected = cfg['if_both_pass_priority'] if cfg['if_both_pass_priority'] in accepted else (accepted[0] if accepted else None)
    assert accepted == record['accepted_variants'] and selected == record['provisionally_selected']
    result = dict(status='passed', checked_batches=checked_batches, checked_points=len(points),
        feasible_points_preserved_across_variants=unchanged_points, independent_qp_checks=qp_checks,
        qp_max_objective_error=qp_error, kkt_max_error=max_kkt, distribution_batches_checked=metric_checks,
        selected_variant=selected, original_inputs_unchanged=True, physical_evidence_added=False)
    dump_json(out/'独立核验.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
