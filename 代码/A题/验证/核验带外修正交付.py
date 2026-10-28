"""独立重建带外修正、核对2100谱及同模型画像，禁止修改旧交付。"""
from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, dump_json, write_csv


def main():
    cfg = json.loads((ROOT/'代码/A题/配置/第三问最小改动酸类修正.json').read_text(encoding='utf8'))
    experiment, source = ROOT/cfg['output_dir'], ROOT/cfg['reference_dir']
    out = experiment/'带外修正交付'
    manifest = json.loads((out/'导出记录.json').read_text(encoding='utf8'))
    assert manifest['selected_variant'] == 'gated_segment'
    assert manifest['code_sha256'] == sha256(ROOT/'代码/A题/验证/导出带外修正生成谱与画像.py')
    for p, h in manifest['input_sha256'].items():
        assert sha256(ROOT/p) == h, p
    for p, h in manifest['artifacts'].items():
        assert sha256(out/p) == h, p
    base = ROOT/'结果/A题/03_生成迁移'
    old = base/'酸类联合生成修正_v1'
    before = np.load(old/'修正前选定源谱.npz')['spectra']
    old_spectra = np.load(old/'候选谱.npz')['spectra']
    arc = np.load(out/'候选谱.npz')
    spectra, fs = arc['spectra'], arc['features'].tolist()
    prediction = np.load(out/'修正谱原量表预测.npz')
    pred, clipped, ts = prediction['raw_predictions'], prediction['predictions'], prediction['targets'].tolist()
    idx = pd.read_csv(out/'谱与画像对应索引.csv')
    ledger = pd.read_csv(out/'逐点修正账本.csv').set_index('row')
    portrait = pd.read_csv(out/'修正后原量表感官画像.csv').set_index(['run', 'style', 'target'])
    assert spectra.shape == before.shape == (2100, 231) and pred.shape == (2100, 50)
    assert idx.row.is_unique and set(idx.row) == set(range(2100))
    assert idx.row.eq(idx.prediction_row).all() and len(portrait) == 1050
    np.testing.assert_array_equal(clipped, np.clip(pred, 0, 6))
    summary, unchanged, max_spectrum_error, max_prediction_error = [], 0, 0., 0.
    for run, group in idx.groupby('run'):
        state = joblib.load(out/'全量修正参数.joblib') if run == 'full' else joblib.load(source/'固定生成参数'/f'{run}.joblib')
        tr, va = state['pack']['train_beer'], state['pack']['valid_beer']
        assert not set(tr) & set(va)
        assert (len(tr), len(va)) == (250, 0) if run == 'full' else len(tr)+len(va) == 250
        g, js, beta = state['pack']['generator'], state['block'], state['beta']
        others = [j for j in range(231) if j not in js]
        for style, part in group.groupby('style'):
            rows = part.row.to_numpy(int)
            C0, C1, oldC = before[rows], spectra[rows], old_spectra[rows]
            V0, V1, Vold = [g['scaler'].transform(c) for c in [C0, C1, oldC]]
            T = state['U'][state['styles'] == style]
            low, high = T[:, js].min(axis=0), T[:, js].max(axis=0)
            residual0 = V0[:, js[2]]-beta[0]-beta[1]*V0[:, js[:2]].sum(axis=1)/np.sqrt(2)
            accepted = ((V0[:, js] >= low-1e-10).all(axis=1)&(V0[:, js] <= high+1e-10).all(axis=1)&
                (abs(residual0) <= state['cutoff']+1e-10))
            np.testing.assert_array_equal(accepted, ledger.loc[rows].initially_feasible)
            np.testing.assert_array_equal(C0[accepted], C1[accepted])
            np.testing.assert_array_equal(C0[:, others], C1[:, others])
            # Independent scalar projections on the two nearest eligible donors.
            train_residual = state['U'][:, js[2]]-beta[0]-beta[1]*state['U'][:, js[:2]].sum(axis=1)/np.sqrt(2)
            eligible = np.flatnonzero((state['styles'] == style)&state['raw'].iloc[:, js].notna().all(axis=1).to_numpy()&
                (abs(train_residual) <= state['cutoff']+1e-12))
            expected = C0.copy()
            for i in np.flatnonzero(~accepted):
                d = np.linalg.norm(state['U'][eligible][:, js]-V0[i, js], axis=1)
                nearest = np.argsort(d, kind='stable')[:min(2, len(eligible))]
                aa, bb = state['U'][eligible[nearest[0]], js], state['U'][eligible[nearest[-1]], js]
                direction = bb-aa
                norm = direction@direction
                w = np.clip((V0[i, js]-aa)@direction/norm, 0, 1) if norm > 1e-24 else 0.
                projected = aa+w*direction
                expected[i, js] = projected*g['scaler'].scale_[js]+g['scaler'].mean_[js]
            error = float(abs(expected-C1).max())
            max_spectrum_error = max(error, max_spectrum_error)
            np.testing.assert_allclose(expected, C1, atol=1e-12, rtol=0)
            residual1 = V1[:, js[2]]-beta[0]-beta[1]*V1[:, js[:2]].sum(axis=1)/np.sqrt(2)
            assert abs(residual1).max() <= state['cutoff']+1e-10
            assert (V1[:, js] >= low-1e-10).all() and (V1[:, js] <= high+1e-10).all()
            m0, m1 = np.square(Vold[:, js]-V0[:, js]).sum(axis=1), np.square(V1[:, js]-V0[:, js]).sum(axis=1)
            assert (m1 <= m0+1e-9).all()
            for r, movement, residual in zip(rows, m1, abs(residual1)):
                np.testing.assert_allclose([movement, residual], ledger.loc[r, ['new_squared_movement', 'abs_empirical_residual']].to_numpy(float), atol=1e-12)
            unchanged += int(accepted.sum())
            summary.append(dict(run=run, style=style, spectra=len(rows), preserved_feasible=int(accepted.sum()),
                changed=int((~accepted).sum()), old_mean_movement=float(m0.mean()), new_mean_movement=float(m1.mean()),
                mean_movement_reduction=float(1-m1.mean()/m0.mean()),
                old_block_unique_fraction=len(np.unique(np.round(Vold[:, js], 12), axis=0))/100,
                new_block_unique_fraction=len(np.unique(np.round(V1[:, js], 12), axis=0))/100,
                old_block_near_copy_fraction=float((cdist(Vold[:, js], T[:, js]).min(axis=1) <= 1e-8).mean()),
                new_block_near_copy_fraction=float((cdist(V1[:, js], T[:, js]).min(axis=1) <= 1e-8).mean())))
        model = joblib.load(base/'原量表与迁移_v1/预测器'/f'{run}.joblib')
        rr = group.row.to_numpy(int)
        actual = model.predict(spectra[rr])
        max_prediction_error = max(max_prediction_error, float(abs(actual-pred[rr]).max()))
        np.testing.assert_allclose(actual, pred[rr], atol=1e-12, rtol=0)
        for style, part in group.groupby('style'):
            pp = pred[part.row.to_numpy(int)]
            cc = np.clip(pp, 0, 6)
            for j, target in enumerate(ts):
                r = portrait.loc[(run, style, target)]
                np.testing.assert_allclose([r.predicted_mean, r.predicted_q10, r.predicted_q90, r.raw_prediction_mean],
                    [cc[:, j].mean(), np.quantile(cc[:, j], .1), np.quantile(cc[:, j], .9), pp[:, j].mean()], atol=1e-12)
                assert not r.measured and r.quantiles_are_generated_distribution_not_confidence_interval
        print(run, '2100谱分组与对应画像独立复算通过', flush=True)
    write_csv(pd.DataFrame(summary), out/'交付逐风格修正收益.csv')
    result = dict(status='passed', promoted_generation_method='gated_segment',
        spectra_checked=2100, response_values_checked=105000, portrait_groups_checked=1050,
        already_feasible_preserved=unchanged, spectrum_max_error=max_spectrum_error,
        prediction_max_error=max_prediction_error, old_delivery_unchanged=True,
        migration_changed=False, physical_evidence_added=False, external_validation=False)
    dump_json(out/'交付独立核验.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
