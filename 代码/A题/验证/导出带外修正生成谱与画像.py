"""通过固定验收及独立核验后，导出冻结2100起点的新谱和同版本50维画像。"""
from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, dump_json, sha256, write_csv, git_head
from 生成迁移.最小改动酸类修正 import minimally_repair
from 验证.生成多种子与局部多样性 import prepare_run
from 生成迁移.首轮生成 import evaluate
from 生成迁移.有界生成对照 import common_correlation


def main():
    cp = ROOT/'代码/A题/配置/第三问最小改动酸类修正.json'
    cfg = json.loads(cp.read_text(encoding='utf8'))
    experiment, source = ROOT/cfg['output_dir'], ROOT/cfg['reference_dir']
    check = json.loads((experiment/'独立核验.json').read_text(encoding='utf8'))
    assert check['status'] == 'passed'
    selected = check['selected_variant']
    if selected is None:
        print('无方案通过，保留旧交付，不导出替代。')
        return
    assert selected in json.loads((experiment/'运行记录.json').read_text(encoding='utf8'))['accepted_variants']
    out = experiment/'带外修正交付'
    out.mkdir(parents=True, exist_ok=False)
    base = ROOT/'结果/A题/03_生成迁移'
    old = base/'酸类联合生成修正_v1'
    z = np.load(old/'修正前选定源谱.npz')
    before, fs = z['spectra'], z['features'].tolist()
    oldz = np.load(old/'候选谱.npz')
    old_spectra, P = oldz['spectra'], oldz['projections']
    idx = pd.read_csv(old/'候选谱索引.csv')
    assert len(idx) == len(before) == 2100
    xp = ROOT/'赛题/A题/附件/1.csv'
    x = pd.read_csv(xp, dtype={'beer': str}).set_index('beer')
    study = json.loads((source/'运行记录.json').read_text(encoding='utf8'))['config']
    bcp = ROOT/'代码/A题/配置/第三问有界生成.json'
    bcfg = json.loads(bcp.read_text(encoding='utf8'))
    tp = base/'原量表与迁移_v1/迁移谱与画像.npz'
    ts = np.load(tp)['targets'].tolist()
    inputs = [cp, bcp, xp, tp, old/'修正前选定源谱.npz', old/'候选谱.npz', old/'候选谱索引.csv',
        experiment/'独立核验.json', experiment/'运行记录.json', source/'运行记录.json',
        ROOT/'代码/A题/生成迁移/最小改动酸类修正.py', ROOT/'代码/A题/验证/生成多种子与局部多样性.py']
    inputs += [base/'原量表与迁移_v1/预测器'/f'{r}.joblib' for r in idx.run.unique()]
    inputs += [source/'固定生成参数'/f'{r}.joblib' for r in idx.run.unique() if r != 'full']
    inputs += [base/'原量表与迁移_v1/折内模型/full.joblib', base/'条件边缘生成_v1/模型/full.joblib']
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in inputs}
    spectra, predictions = before.copy(), np.full((2100, 50), np.nan)
    ledger, portraits, distributions = [], [], []
    for run, group in idx.groupby('run'):
        if run == 'full':
            state, _ = prepare_run(run, x, fs, study, bcfg, base)
            assert len(state['pack']['train_beer']) == 250 and not state['pack']['valid_beer']
            joblib.dump(state, out/'全量修正参数.joblib')
        else:
            state = joblib.load(source/'固定生成参数'/f'{run}.joblib')
        assert state['features'] == fs
        g, js = state['pack']['generator'], state['block']
        for style, part in group.groupby('style'):
            rr = part.row.to_numpy(int)
            candidate, info = minimally_repair(state, before[rr], style, selected, cfg)
            spectra[rr] = candidate
            U0, U1, Uold = [g['scaler'].transform(a) for a in [before[rr], candidate, old_spectra[rr]]]
            old_movement = np.square(Uold[:, js]-U0[:, js]).sum(axis=1)
            assert (info['squared_block_movement'] <= old_movement+1e-9).all()
            for i, row in enumerate(rr):
                residual = float(U1[i, js]@info['a']-info['b'])
                ledger.append(dict(row=int(row), run=run, style=style, initially_feasible=bool(info['initial_feasible'][i]),
                    changed_fields=int((candidate[i] != before[row]).sum()),
                    new_squared_movement=float(info['squared_block_movement'][i]),
                    old_squared_movement=float(old_movement[i]), abs_empirical_residual=abs(residual),
                    empirical_cutoff=info['c'], measured=False))
            if run != 'full':
                valid = x.loc[state['pack']['valid_beer']]
                real = valid[valid.tasting_category_fine.eq(style)][fs].to_numpy(float)
                for method, C in [('old_every_point_segment', old_spectra[rr]), (selected, candidate)]:
                    rec = evaluate(g, C, real, P)
                    common, pairs, undefined = common_correlation(g['scaler'].transform(C),
                        g['scaler'].transform(g['imputer'].transform(real)), state['U'])
                    distributions.append(dict(run=run, style=style, method=method,
                        common_pair_spearman_mae=common, common_pair_count=pairs, undefined_pairs=undefined, **rec))
        model = joblib.load(base/'原量表与迁移_v1/预测器'/f'{run}.joblib')
        rr = group.row.to_numpy(int)
        predictions[rr] = model.predict(spectra[rr])
        for style, part in group.groupby('style'):
            pp = predictions[part.row.to_numpy(int)]
            clipped = np.clip(pp, 0, 6)
            for j, target in enumerate(ts):
                portraits.append(dict(run=run, style=style, target=target,
                    predicted_mean=float(clipped[:, j].mean()), predicted_q10=float(np.quantile(clipped[:, j], .1)),
                    predicted_q90=float(np.quantile(clipped[:, j], .9)), raw_prediction_mean=float(pp[:, j].mean()),
                    clipped_fraction=float(((pp[:, j] < 0) | (pp[:, j] > 6)).mean()), measured=False,
                    quantiles_are_generated_distribution_not_confidence_interval=True))
        print(run, '新谱与对应画像完成', flush=True)
    assert np.isfinite(spectra).all() and np.isfinite(predictions).all() and len(portraits) == 1050
    updated = idx.copy()
    updated['method'] = selected
    updated['prediction_row'] = updated.row
    updated['prediction_model'] = 'same_run_frozen_PLS10'
    updated['source_version'] = 'acid_repair_v1_selected_before'
    np.savez_compressed(out/'候选谱.npz', spectra=spectra, features=fs, projections=P)
    np.savez_compressed(out/'修正谱原量表预测.npz', raw_predictions=predictions,
        predictions=np.clip(predictions, 0, 6), targets=ts)
    write_csv(updated, out/'谱与画像对应索引.csv')
    write_csv(pd.DataFrame(ledger).sort_values('row'), out/'逐点修正账本.csv')
    write_csv(pd.DataFrame(portraits), out/'修正后原量表感官画像.csv')
    write_csv(pd.DataFrame(distributions), out/'冻结谱留出分布对照.csv')
    assert hashes == {p: sha256(ROOT/p) for p in hashes}
    dump_json(out/'导出记录.json', dict(status='exported_pending_delivery_verification', selected_variant=selected,
        config=cfg, input_sha256=hashes, code_sha256=sha256(Path(__file__)), git_baseline=git_head(),
        spectra=2100, targets=50, portrait_groups=1050, predictors_refitted=False,
        q1_q2_changed=False, migration_changed=False, physical_evidence_added=False,
        artifacts={p.relative_to(out).as_posix(): sha256(p) for p in out.rglob('*') if p.is_file()}))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
