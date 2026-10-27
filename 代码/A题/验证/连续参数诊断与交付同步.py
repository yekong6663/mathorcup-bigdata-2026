"""汇总冻结诊断的失败幅度；不修改候选、不用诊断结果再选点。"""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256


def main():
    out = ROOT / '结果/A题/03_生成迁移/连续Ridge约束_v2'
    dest = ROOT / '结果/A题/00_审查修正/连续参数收尾_v1'
    dest.mkdir(parents=True, exist_ok=True)
    tab = pd.read_csv(out / '逐源对照.csv', dtype={'source_beer': str})
    with np.load(out / '候选与预测.npz') as z:
        a = {k: z[k] for k in z.files}
    targets = a['targets'].tolist()
    defects = ['dms', 'X4vg', 'diacetyl', 't2n', 'stale_hops']
    names = a['models'].tolist()
    rows = []
    for r in tab[tab.method.eq('continuous_ridge')].itertuples():
        for name in ['PLS8_diagnostic', 'ExtraTrees_diagnostic']:
            k = names.index(name)
            delta = np.clip(a['raw_predictions'][r.row, k], 0, 6) - np.clip(a['origin_predictions'][r.row, k], 0, 6)
            for defect in defects:
                j = targets.index(defect)
                rows.append(dict(run=r.run, scope=r.scope, beer=r.source_beer, model=name,
                                 defect=defect, change=float(delta[j]), passes=bool(delta[j] <= 1e-7)))
    detail = pd.DataFrame(rows)
    write_csv(detail, dest / '固定诊断逐源逐缺陷.csv')
    stats = detail.groupby(['scope', 'model', 'defect']).agg(n=('change', 'size'),
        passes=('passes', 'sum'), mean_change=('change', 'mean'), max_increase=('change', 'max')).reset_index()
    write_csv(stats, dest / '固定诊断分歧归因汇总.csv')
    quality = pd.read_csv(out / '固定诊断模型真实留出误差.csv')
    qrows = []
    for name, group in quality.groupby('model'):
        qrows.append(dict(model=name, evaluated_beer_fold_units=int(group.n.sum()),
                          mae45=float(np.average(group.mae45, weights=group.n))))
    write_csv(pd.DataFrame(qrows), dest / '真实留出误差_按样本数加权.csv')
    held = tab[tab.scope.eq('heldout') & tab.method.eq('continuous_ridge')]
    joint = held.PLS8_diagnostic_pass & held.ExtraTrees_diagnostic_pass
    assert len(held) == 22 and int(joint.sum()) == 0
    assert held.nonzero.all() and held.continuous_certificate_pass.all()
    record = dict(heldout_units=22, unique_beers=int(held.source_beer.nunique()),
        pls8_pass=int(held.PLS8_diagnostic_pass.sum()), trees_pass=int(held.ExtraTrees_diagnostic_pass.sum()),
        both_frozen_diagnostics_pass=int(joint.sum()), diagnostic_used_to_select_candidates=False,
        frozen_candidates_unchanged=True, user_additional_measurements_available=False,
        physical_pending_policy='user_confirmed_pending_real_measurement_2026_10_27',
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in [Path(__file__),out/'逐源对照.csv',
            out/'候选与预测.npz',out/'固定诊断模型真实留出误差.csv']},
        artifacts={p.name:sha256(p) for p in dest.glob('*.csv')})
    dump_json(dest/'诊断复核.json', record)
    print(stats[stats.scope.eq('heldout')].to_string(index=False), flush=True)
    print(pd.DataFrame(qrows).to_string(index=False), flush=True)
    print('两冻结诊断同时通过：0/22；仅补充诊断，未重新选择候选。', flush=True)


if __name__ == '__main__':
    main()
