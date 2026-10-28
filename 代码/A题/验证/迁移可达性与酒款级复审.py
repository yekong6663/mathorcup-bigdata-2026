"""固定候选的判别可达上界、酒款级配对摘要；不选点、不重训。"""
from pathlib import Path
import itertools
import json
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import softmax
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, write_csv, dump_json, git_head
from 生成迁移.竞争风格约束迁移 import BASE, read_problem, load_run, case_geometry

OUT = BASE / '可达性与酒款复审_v1'
SEED = 2603529


def box_ball_upper(a, lo, hi, radius_squared):
    """任意非负拉格朗日乘子都给上界；找紧乘子，但不依赖最优性保证。"""
    assert np.isfinite([a, lo, hi]).all() and radius_squared > 0
    assert (lo <= 1e-7).all() and (hi >= -1e-7).all()
    corner = np.where(a >= 0, hi, lo)
    box_bound = float(a @ corner)
    ball_bound = float(np.linalg.norm(a) * np.sqrt(radius_squared))
    if corner @ corner <= radius_squared:
        multiplier = 0.
        witness = corner
    else:
        def residual(lam):
            v = np.clip(a / (2 * lam), lo, hi)
            return float(v @ v - radius_squared)
        high = max(1., float(np.linalg.norm(a) / (2 * np.sqrt(radius_squared))))
        while residual(high) > 0:
            high *= 2
        low = min(1e-14, high * 1e-6)
        if residual(low) <= 0:
            multiplier = low
        else:
            multiplier = brentq(residual, low, high, xtol=1e-13, rtol=1e-13)
        witness = np.clip(a / (2 * multiplier), lo, hi)
    dual = float(multiplier * radius_squared + np.sum(a * witness - multiplier * witness**2))
    # Fixed guard is deliberately more conservative than arithmetic roundoff here.
    guard = 1e-9 + 128 * np.finfo(float).eps * (
        1 + abs(multiplier * radius_squared) + np.sum(abs(a * witness))
        + np.sum(abs(multiplier * witness**2)))
    return min(box_bound, ball_bound, dual) + guard, multiplier, dual, box_bound, ball_bound, guard


def main():
    assert Path(sys.prefix).resolve() == (ROOT / '代码/.conda/envs/mathorcup2026').resolve()
    assert not OUT.exists(), '保留既有输出；另建版本再运行'
    cv = BASE / '竞争风格收益预算_v1'
    cfg = json.loads((ROOT / '代码/A题/配置/第三问竞争风格约束迁移.json').read_text(encoding='utf8'))
    arc, fs, ts, _, x, locks = read_problem(cfg)
    data = np.load(cv / '候选与画像.npz')
    rows = pd.read_csv(cv / '逐源结果.csv', dtype={'beer': str}).query('epsilon == 0.01')
    diag = pd.read_csv(cv / '冻结判别与目标支持.csv', dtype={'beer': str}).query('epsilon == 0.01')
    assert len(rows) == 22 and rows.beer.nunique() == 11
    paths = [Path(__file__), ROOT / '文档/03_第三问/A题_迁移可达性与酒款级稳健性复审协议_20261028.md',
             cv / '当前迁移交付.json', cv / '候选与画像.npz', cv / '逐源结果.csv',
             cv / '冻结判别与目标支持.csv', ROOT / '赛题/A题/附件/1.csv']
    # Freeze both Q1/Q2 baseline and current primary spectra/portraits.
    for manifest in [ROOT / '结果/A题/00_审查修正/前两问建模定稿基线_20261028.json', cv / '当前迁移交付.json']:
        obj = json.loads(manifest.read_text(encoding='utf8'))
        for p, h in obj['artifacts'].items():
            assert sha256(ROOT / p) == h, p
            paths.append(ROOT / p)
    certs = []; unit = []; arrays = {k: [] for k in ['normal', 'lower', 'upper', 'source_margin', 'multiplier', 'radius_squared']}
    for run, rr in rows.groupby('run'):
        state = load_run(run, x, fs)
        state['dp'] = [ts.index(t) for t in ['dms', 'X4vg', 'diacetyl', 't2n', 'stale_hops']]
        jp = BASE / '多风格特异性_v1/模型' / f'{run}.joblib'
        paths.append(jp)
        judge = joblib.load(jp)
        assert set(judge['train_beer']) == set(state['pack']['train_beer'])
        model = judge['model']; ti = model.classes_.tolist().index('Tripel')
        competitors = [k for k in range(22) if k != ti]
        for r in rr.itertuples():
            x0 = data['origins'][r.row]; c = data['spectra'][r.row]; old = arc['spectra'][r.old_row]
            geo = case_geometry(state, x0, old, locks, state['dp'])
            uv = state['g']['scaler'].transform(np.vstack([x0, old, c]))
            logits = model.decision_function(uv)
            np.testing.assert_allclose(softmax(logits, axis=1), model.predict_proba(uv), atol=1e-12, rtol=0)
            lo = geo['lo'] - uv[0]; hi = geo['hi'] - uv[0]; radius_squared = len(fs) * r.budget
            relaxed_bounds = []; pure_ball_bounds = []; pure_box_bounds = []
            for j in competitors:
                a = model.coef_[ti] - model.coef_[j]
                offset = float(logits[0, ti] - logits[0, j])
                upper, lam, dual, bx, bl, guard = box_ball_upper(a, lo, hi, radius_squared)
                actual = logits[:, ti] - logits[:, j]
                assert (actual <= offset + upper + 1e-7).all()
                certs.append(dict(run=run, beer=r.beer, row=r.row, competitor=str(model.classes_[j]),
                    source_logit_margin=offset, baseline_logit_margin=actual[1], candidate_logit_margin=actual[2],
                    multiplier=lam, dual_linear_upper=dual, box_linear_upper=bx, ball_linear_upper=bl,
                    arithmetic_guard=guard, margin_upper=offset + upper,
                    ball_only_margin_upper=offset + bl + guard, box_only_margin_upper=offset + bx + guard))
                for k, v in [('normal', a), ('lower', lo), ('upper', hi), ('source_margin', offset),
                             ('multiplier', lam), ('radius_squared', radius_squared)]:
                    arrays[k].append(v)
                relaxed_bounds.append(offset + upper)
                pure_ball_bounds.append(offset + bl + guard)
                pure_box_bounds.append(offset + bx + guard)
            worst = int(np.argmin(relaxed_bounds))
            winner = str(model.classes_[np.argmax(logits[2])])
            blocked = min(relaxed_bounds) < -1e-7
            assert not (winner == 'Tripel' and blocked)
            unit.append(dict(run=run, beer=r.beer, row=r.row, candidate_class=winner,
                tightest_margin_upper=min(relaxed_bounds), obstruction_competitor=str(model.classes_[competitors[worst]]),
                excluded_in_box_ball=blocked, excluded_ball_only=min(pure_ball_bounds) < -1e-7,
                excluded_box_only=min(pure_box_bounds) < -1e-7,
                free_coordinates=len(geo['free']), radius_squared=radius_squared))
        print(run, '判别松弛上界计算完成', flush=True)
    merged = rows.merge(diag, on=['row', 'run', 'beer', 'epsilon'], validate='one_to_one')
    paired = merged[['run', 'beer', 'row']].copy()
    paired['tripel_score_gain'] = merged.candidate_tripel_score - merged.baseline_tripel_score
    paired['probability_margin_gain'] = merged.margin_gain_vs_baseline
    paired['geometric_margin_gain'] = merged.geometric_gain
    paired['latent_reduction_change'] = -merged.actual_distance_reduction_loss
    metrics = paired.columns[3:].tolist()
    beer = paired.groupby('beer')[metrics].mean().reset_index()
    assert len(beer) == 11 and (paired.groupby('beer').size() == 2).all()
    rng = np.random.default_rng(SEED); bs = rng.integers(0, 11, size=(20000, 11))
    signs = np.array(list(itertools.product([-1., 1.], repeat=11)))
    summaries = []; deleted = []
    for metric in metrics:
        values = beer[metric].to_numpy(); means = values[bs].mean(axis=1)
        permutations = (signs * values).mean(axis=1)
        direction = -1 if metric == 'latent_reduction_change' else 1
        observed = direction * values.mean()
        summaries.append(dict(metric=metric, beers=11, evaluations=22, beer_mean=values.mean(),
            percentile_025=np.quantile(means, .025), percentile_975=np.quantile(means, .975),
            positive_beers=int((values > 1e-6).sum()), negative_beers=int((values < -1e-6).sum()),
            one_sided_signflip_reference=float(np.mean(direction * permutations >= observed - 1e-14)),
            interpretation='internal_conditional_sensitivity_not_external_confidence'))
        for k, beer_id in enumerate(beer.beer):
            deleted.append(dict(metric=metric, omitted_beer=beer_id, remaining_mean=np.delete(values, k).mean()))
    run_summary = paired.groupby('run')[metrics].mean().reset_index()
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in dict.fromkeys(paths)}
    OUT.mkdir(parents=True)
    for name, records in [('462项可达上界', certs), ('22单元可达性', unit), ('逐单元配对变化', paired),
                          ('11款配对变化', beer), ('酒款级稳健摘要', summaries), ('逐酒剔除', deleted),
                          ('逐折配对摘要', run_summary)]:
        write_csv(pd.DataFrame(records), OUT / f'{name}.csv')
    np.savez_compressed(OUT / '上界证书数组.npz', **arrays)
    assert all(sha256(ROOT / p) == h for p, h in hashes.items())
    units = pd.DataFrame(unit)
    dump_json(OUT / '计算记录.json', dict(status='computed_pending_independent_check', git_baseline=git_head(),
        seed=SEED, bootstrap_samples=20000, sign_patterns=len(signs), model_refit=False,
        candidate_changed=False, input_sha256=hashes, upper_bound_rows=len(certs),
        excluded_box_ball=int(units.excluded_in_box_ball.sum()),
        excluded_ball_only=int(units.excluded_ball_only.sum()), excluded_box_only=int(units.excluded_box_only.sum()),
        q1_q2_unchanged=True, physical_unknowns_unchanged=True,
        artifacts={p.name: sha256(p) for p in OUT.iterdir() if p.is_file()}))
    print(units.to_string(index=False), flush=True)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
