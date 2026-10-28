"""用拉格朗日代数、原预测点和独立配对聚合复核可达性证书。"""
from pathlib import Path
import sys
import json
import itertools
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, dump_json


def main():
    out = ROOT / '结果/A题/03_生成迁移/可达性与酒款复审_v1'
    m = json.loads((out / '计算记录.json').read_text(encoding='utf8'))
    for p, h in m['input_sha256'].items():
        assert sha256(ROOT / p) == h, p
    for p, h in m['artifacts'].items():
        assert sha256(out / p) == h, p
    z = np.load(out / '上界证书数组.npz')
    d = pd.read_csv(out / '462项可达上界.csv', dtype={'beer': str})
    u = pd.read_csv(out / '22单元可达性.csv', dtype={'beer': str})
    assert len(d) == 462 and len(u) == 22
    worst_gap = 0.
    for i, row in enumerate(d.itertuples()):
        a, l, h = z['normal'][i], z['lower'][i], z['upper'][i]
        mu = z['multiplier'][i]; r2 = z['radius_squared'][i]; c = z['source_margin'][i]
        assert mu >= 0 and r2 > 0 and (l <= h).all()
        if mu > 0:
            # Complete the square, rather than using the generator's objective evaluation.
            center = a / (2 * mu)
            v = np.minimum(np.maximum(center, l), h)
            dual = mu * r2 + np.sum(a*a/(4*mu) - mu*(v-center)**2)
        else:
            v = np.where(a >= 0, h, l)
            dual = float(a @ v)
        bx = float(np.maximum(a*l, a*h).sum())
        ball = float(np.sqrt(r2 * np.square(a).sum()))
        np.testing.assert_allclose([dual, bx, ball, c],
            [row.dual_linear_upper, row.box_linear_upper, row.ball_linear_upper, row.source_logit_margin],
            atol=1e-9, rtol=1e-10)
        bound = c + min(dual, bx, ball) + row.arithmetic_guard
        assert abs(bound - row.margin_upper) < 1e-9
        assert max(row.source_logit_margin, row.baseline_logit_margin, row.candidate_logit_margin) <= bound + 1e-7
        # Tightness is checked separately; it is not needed for the upper-bound inequality.
        assert v @ v <= r2 + 1e-6
        worst_gap = max(worst_gap, abs(dual - a @ v))
    assert worst_gap < 1e-6
    for r in u.itertuples():
        dd = d[d.row.eq(r.row)]
        assert len(dd) == 21 and abs(dd.margin_upper.min() - r.tightest_margin_upper) < 1e-9
        assert r.excluded_in_box_ball == (dd.margin_upper.min() < -1e-7)
        assert r.excluded_ball_only == (dd.ball_only_margin_upper.min() < -1e-7)
        assert r.excluded_box_only == (dd.box_only_margin_upper.min() < -1e-7)
        assert not (r.candidate_class == 'Tripel' and r.excluded_in_box_ball)
    paired = pd.read_csv(out / '逐单元配对变化.csv', dtype={'beer': str})
    beer = pd.read_csv(out / '11款配对变化.csv', dtype={'beer': str}).set_index('beer')
    stats = pd.read_csv(out / '酒款级稳健摘要.csv').set_index('metric')
    keys = paired.columns[3:]
    assert (paired.groupby('beer').size() == 2).all()
    np.testing.assert_allclose(paired.groupby('beer')[list(keys)].sum().loc[beer.index]/2, beer[keys], atol=1e-12)
    samples = np.random.default_rng(2603529).integers(0, 11, (20000, 11))
    for metric in keys:
        values = beer[metric].to_numpy()
        sm = np.mean(values[samples], axis=1)
        np.testing.assert_allclose([sm.mean()*0 + values.mean(), np.quantile(sm, .025), np.quantile(sm, .975)],
            stats.loc[metric, ['beer_mean', 'percentile_025', 'percentile_975']].to_numpy(float), atol=1e-12)
        direction = -1 if metric == 'latent_reduction_change' else 1
        p = sum(direction * np.dot(signs, values)/11 >= direction*values.mean()-1e-14
            for signs in itertools.product([-1, 1], repeat=11)) / 2048
        assert abs(p - stats.loc[metric, 'one_sided_signflip_reference']) < 1e-12
    result = dict(status='passed', upper_bound_rows=462, units=22, unique_beers=11,
        excluded_box_ball=int(u.excluded_in_box_ball.sum()), excluded_ball_only=int(u.excluded_ball_only.sum()),
        excluded_box_only=int(u.excluded_box_only.sum()), witness_dual_max_gap=worst_gap,
        paired_metrics=len(keys), input_hashes_unchanged=True, candidate_changed=False,
        verifier_sha256=sha256(Path(__file__)), computation_record_sha256=sha256(out/'计算记录.json'))
    dump_json(out / '独立核验.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
