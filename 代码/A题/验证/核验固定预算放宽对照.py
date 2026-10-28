"""预算放宽对照独立数值复算及冻结诊断；不将新预算通过误作原预算通过。"""
from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, write_csv, dump_json
from 生成迁移.竞争风格约束迁移 import BASE, read_problem, load_run, case_geometry
from 生成迁移.有界生成对照 import support_scores


def main():
    out = BASE / '固定预算放宽对照_v1'
    manifest = json.loads((out / '求解记录.json').read_text(encoding='utf8'))
    for p, h in manifest['input_sha256'].items():
        assert sha256(ROOT / p) == h, p
    for p, h in manifest['artifacts'].items():
        assert sha256(out / p) == h, p
    cfg = manifest['config']
    _, fs, ts, _, x, locks = read_problem(cfg)
    dp = [ts.index(t) for t in ['dms', 'X4vg', 'diacetyl', 't2n', 'stale_hops']]
    data = np.load(out / '候选与画像.npz')
    current = np.load(BASE / '竞争风格收益预算_v1/候选与画像.npz')
    tab = pd.read_csv(out / '逐源结果.csv', dtype={'beer': str})
    cert = pd.read_csv(out / '连续证书.csv')
    assert len(tab) == 22 and tab.beer.nunique() == 11 and not tab.duplicated(['run', 'beer']).any()
    diag = []; check_rows = []; intervals = 0; treechecks = 0; maxerr = 0.; judge_hash = {}
    for run, rr in tab.groupby('run'):
        state = load_run(run, x, fs); state['dp'] = dp; g = state['g']; tol = cfg['constraint_tolerance']
        path = BASE / '多风格特异性_v1/模型' / f'{run}.joblib'
        judge_hash[path.relative_to(ROOT).as_posix()] = sha256(path)
        judge = joblib.load(path); model = judge['model']; ti = model.classes_.tolist().index('Tripel')
        others = [k for k in range(22) if k != ti]
        assert set(judge['train_beer']) == set(state['pack']['train_beer'])
        for r in rr.itertuples():
            c = data['spectra'][r.row]; x0 = data['origins'][r.row]
            old = current['spectra'][r.current_row]
            np.testing.assert_array_equal(x0, current['origins'][r.current_row])
            np.testing.assert_array_equal(c[locks], x0[locks])
            assert r.beer in state['pack']['valid_beer']
            if r.selection_reason == 'retain_current':
                np.testing.assert_array_equal(c, old)
            geo = case_geometry(state, x0, old, locks, dp)
            uv = g['scaler'].transform(np.vstack([x0, c, old])); u0, u, ub = uv; delta = u - u0
            means = state['centers']; target = state['styles'].index('Tripel')
            comp = [k for k in range(22) if k != target]
            gm = (np.square(means[comp] - u).sum(axis=1) - np.square(means[target] - u).sum()) / len(fs)
            gb = (np.square(means[comp] - ub).sum(axis=1) - np.square(means[target] - ub).sum()) / len(fs)
            cost = float(delta @ delta / len(fs)); oldcost = float(np.square(ub - u0).mean())
            zz = g['pca'].transform(uv) - g['centers']['Tripel']
            D = np.einsum('ij,jk,ik->i', zz, np.linalg.inv(g['covariance']), zz)/zz.shape[1]
            np.testing.assert_allclose([r.cost, r.D0, r.D, r.old_D, r.geometric_gain],
                [cost, D[0], D[1], D[2], gm.min() - gb.min()], atol=1e-10, rtol=0)
            assert abs(r.budget - 1.5*r.original_budget) < 1e-12
            assert cost <= r.budget + tol and cost > 1e-12 and D[1] <= D[2] + cfg['baseline_distance_slack'] + tol
            assert ((u >= geo['lo'] - tol) & (u <= geo['hi'] + tol)).all()
            assert (abs(state['G'] @ u - state['offset']) <= abs(state['G'] @ u0 - state['offset']) + tol).all()
            assert support_scores(state['pack']['detector'], c[None])[0] <= state['pack']['detector']['threshold']
            pp = np.array([m.predict(c[None])[0] for m in state['models']])
            ps = np.array([m.predict(x0[None])[0] for m in state['models']])
            maxerr = max(maxerr, float(abs(pp - data['raw_predictions'][r.row]).max()))
            np.testing.assert_allclose(pp, data['raw_predictions'][r.row], atol=1e-12, rtol=0)
            np.testing.assert_allclose(ps, data['origin_predictions'][r.row], atol=1e-12, rtol=0)
            assert (np.clip(pp, 0, 6)[:, dp] - np.clip(ps, 0, 6)[:, dp] <= tol).all()
            for k in [3, 5]:
                m = state['models'][k]
                leaves = m['regressor'].apply(m[:-1].transform(np.vstack([x0, c])))
                np.testing.assert_array_equal(leaves[0], leaves[1]); treechecks += 1
            lam, V, H = [state['system'][k] for k in ['lam', 'V', 'H']]
            h = (V.T @ geo['T'] @ delta)[:, None] * H[:, dp]
            for j in range(5):
                cc = cert[cert.row.eq(r.row) & cert.target_index.eq(j)].sort_values('alpha_left')
                assert len(cc) and abs(cc.alpha_left.iloc[0]-10) < 1e-12 and abs(cc.alpha_right.iloc[-1]-1000) < 1e-12
                np.testing.assert_allclose(cc.alpha_left.iloc[1:], cc.alpha_right.iloc[:-1], atol=1e-12, rtol=0)
                a, b = cc.alpha_left.to_numpy(), cc.alpha_right.to_numpy()
                qa = (h[:, j, None]/(lam[:, None]+a)).sum(axis=0)
                qb = (h[:, j, None]/(lam[:, None]+b)).sum(axis=0)
                second = 2*(abs(h[:, j, None])/(lam[:, None]+a)**3).sum(axis=0)
                upper = np.maximum(qa, qb) + second*(b-a)**2/8
                np.testing.assert_allclose(upper, cc.upper_bound, atol=1e-12, rtol=0)
                assert (upper <= cfg['certificate_tolerance']+1e-12).all(); intervals += len(cc)
            psj, pcj, pbj = model.predict_proba(uv)
            margin = lambda v: float(v[ti]-v[others].max())
            diag.append(dict(row=r.row, run=run, beer=r.beer, tripel_score=pcj[ti],
                baseline_tripel_score=pbj[ti], score_gain=pcj[ti]-pbj[ti],
                probability_margin=margin(pcj), margin_gain=margin(pcj)-margin(pbj),
                candidate_class=str(model.classes_[pcj.argmax()]), baseline_class=str(model.classes_[pbj.argmax()]),
                geometric_gain=float(gm.min()-gb.min()), cost=cost, baseline_cost=oldcost,
                cost_to_original_budget=cost/r.original_budget, original_budget_pass=bool(cost <= r.original_budget+tol),
                distance_reduction=1-D[1]/D[0], baseline_distance_reduction=1-D[2]/D[0]))
            check_rows.append(dict(row=r.row, independently_verified=True))
        print(run, '预算对照复算通过', flush=True)
    d = pd.DataFrame(diag)
    tests = dict(all_modified_hard_conditions=True, geometric_ge11=int(d.geometric_gain.ge(1e-4).sum()) >= 11,
        diagnostic_margin_ge11=int(d.margin_gain.gt(1e-6).sum()) >= 11,
        score_mean_not_decrease=d.score_gain.mean() >= 0,
        tripel_unique_beers_increase=d.loc[d.candidate_class.eq('Tripel'), 'beer'].nunique() >
            d.loc[d.baseline_class.eq('Tripel'), 'beer'].nunique())
    write_csv(d, out / '冻结诊断与成本.csv')
    write_csv(pd.DataFrame([dict(criterion=k, passed=bool(v)) for k, v in tests.items()]), out / '固定门槛验收.csv')
    profile = tab[['row', 'run', 'beer']].copy()
    profile = pd.concat([profile, pd.DataFrame(np.clip(data['raw_predictions'][:, 0, :], 0, 6), columns=ts)], axis=1)
    write_csv(profile, out / '同谱50维画像.csv')
    result = dict(status='passed', units=22, unique_beers=11, prediction_values=int(data['raw_predictions'].size),
        prediction_max_error=maxerr, tree_leaf_checks=treechecks, certificate_intervals=intervals,
        original_budget_pass=int(d.original_budget_pass.sum()), expanded_budget_pass=22,
        geometric_improved=int(d.geometric_gain.ge(1e-4).sum()), margin_improved=int(d.margin_gain.gt(1e-6).sum()),
        margin_worse=int(d.margin_gain.lt(-1e-6).sum()), tripel_score_mean=float(d.tripel_score.mean()),
        baseline_tripel_score_mean=float(d.baseline_tripel_score.mean()),
        tripel_units=int(d.candidate_class.eq('Tripel').sum()), baseline_tripel_units=int(d.baseline_class.eq('Tripel').sum()),
        tripel_unique_beers=int(d.loc[d.candidate_class.eq('Tripel'), 'beer'].nunique()),
        cost_mean=float(d.cost.mean()), baseline_cost_mean=float(d.baseline_cost.mean()),
        distance_reduction_mean=float(d.distance_reduction.mean()), baseline_distance_reduction_mean=float(d.baseline_distance_reduction.mean()),
        effect_gate_passed=bool(all(tests.values())), role='budget_tradeoff_only_primary_unchanged',
        judge_sha256=judge_hash, verifier_sha256=sha256(Path(__file__)),
        physical_evidence_added=False, physical_unknowns=44,
        artifacts={p.name: sha256(p) for p in [out/'冻结诊断与成本.csv', out/'固定门槛验收.csv', out/'同谱50维画像.csv']})
    assert all(sha256(ROOT/p) == h for p, h in manifest['input_sha256'].items())
    dump_json(out / '独立核验与取舍.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
