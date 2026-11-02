"""仅做原均方扰动预算×1.5对照，保留当前潜距离收益及既有保护。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, write_csv, dump_json, git_head
from 生成迁移.竞争风格约束迁移 import BASE, read_problem, load_run, case_geometry, solve, assess, NAMES

OUT = BASE / '固定预算放宽对照_v1'
FACTOR = 1.5


def main():
    assert Path(sys.prefix).resolve() == (ROOT / '代码/.conda/envs/mathorcup2026').resolve()
    assert not OUT.exists()
    cp = ROOT / '代码/A题/配置/第三问竞争风格约束迁移.json'
    cfg = json.loads(cp.read_text(encoding='utf8'))
    _, fs, ts, _, x, locks = read_problem(cfg)
    cv = BASE / '竞争风格收益预算_v1'
    old = np.load(cv / '候选与画像.npz')
    reference = pd.read_csv(cv / '逐源结果.csv', dtype={'beer': str}).query('epsilon == 0.01')
    inherited = json.loads((cv / '求解记录.json').read_text(encoding='utf8'))['input_sha256']
    paths = [Path(__file__), cp, cv / '当前迁移交付.json', cv / '候选与画像.npz', cv / '逐源结果.csv',
        ROOT / '文档/03_第三问/A题_固定预算放宽对照协议_20261028.md']
    hashes = dict(inherited)
    hashes.update({p.relative_to(ROOT).as_posix(): sha256(p) for p in paths})
    assert all(sha256(ROOT / p) == h for p, h in hashes.items())
    rows = []; spectra = []; origins = []; predictions = []; source_predictions = []
    logs = []; backtracks = []; certs = []
    for run, rr in reference.groupby('run'):
        state = load_run(run, x, fs)
        state['dp'] = [ts.index(t) for t in ['dms', 'X4vg', 'diacetyl', 't2n', 'stale_hops']]
        for r in rr.itertuples():
            x0 = old['origins'][r.row]; baseline = old['spectra'][r.row]
            geo = case_geometry(state, x0, baseline, locks, state['dp'])
            budget = FACTOR * r.budget
            delta, log, completed = solve(state, geo, budget, cfg, run, r.beer)
            logs.extend(log)
            selected = baseline.copy(); beta_selected = 0.; reason = 'retain_current'
            for beta in cfg['backtracking'] if completed else [0.]:
                u = geo['ub'] + beta * (geo['u0'] + delta - geo['ub'])
                candidate = state['g']['scaler'].inverse_transform(u[None])[0] if beta else baseline.copy()
                candidate[locks] = x0[locks]
                rec, _, _, _ = assess(state, geo, candidate, x0, locks, budget, cfg)
                backtracks.append(dict(run=run, beer=r.beer, beta=beta, **rec))
                if rec['hard_pass']:
                    if rec['geometric_gain'] > 1e-6:
                        selected = candidate; beta_selected = beta; reason = 'supported_geometric_improvement'
                    break
            rec, pp, ps, cc = assess(state, geo, selected, x0, locks, budget, cfg)
            row = len(rows)
            rows.append(dict(row=row, run=run, beer=r.beer, current_row=int(r.row),
                original_budget=r.budget, budget_factor=FACTOR, solver_completed=completed,
                selected_beta=beta_selected, selection_reason=reason,
                original_budget_pass=rec['cost'] <= r.budget + cfg['constraint_tolerance'], **rec))
            spectra.append(selected); origins.append(x0); predictions.append(pp); source_predictions.append(ps)
            certs.extend(dict(row=row, **item) for item in cc)
            print(run, r.beer, '几何增益', round(rec['geometric_gain'], 6),
                '成本比', round(rec['cost'] / r.budget, 4), reason, flush=True)
    assert len(rows) == 22
    assert all(sha256(ROOT / p) == h for p, h in hashes.items())
    OUT.mkdir(parents=True)
    for name, records in [('逐源结果', rows), ('求解记录', logs), ('回溯记录', backtracks), ('连续证书', certs)]:
        write_csv(pd.DataFrame(records), OUT / f'{name}.csv')
    np.savez_compressed(OUT / '候选与画像.npz', spectra=spectra, origins=origins,
        raw_predictions=predictions, origin_predictions=source_predictions, features=fs, targets=ts, models=NAMES)
    dump_json(OUT / '求解记录.json', dict(status='frozen_before_diagnosis', budget_factor=FACTOR,
        preserve_current_latent_distance=True, classifier_in_solver=False, primary_replaced=False,
        config=cfg, git_baseline=git_head(), input_sha256=hashes,
        artifacts={p.name: sha256(p) for p in OUT.iterdir() if p.is_file()}))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
