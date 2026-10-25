"""独立复算原始标签、身份、嵌套划分、折外预测、分级指标和缺失压力。"""
from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, dump_json
from 评分预测.基线流程 import make_model


def main():
    cfg = json.loads((ROOT/'代码/A题/配置/第一问原始评分.json').read_text(encoding='utf-8'))
    audit, out = ROOT/cfg['source_audit_dir'], ROOT/cfg['output_dir']
    source = ROOT/'学习/A题原始数据核验/2026_v4原始品评/Raw sensory data anonymized.csv'
    r = pd.read_csv(source, encoding='cp1252').rename(columns={'A_ester_fruity': 'A_esters_fruity', 'F_ester_fruity': 'F_esters_fruity'})
    for folder, filename in [(audit, '来源核验.json'), (out, '运行记录.json')]:
        record = json.loads((folder/filename).read_text(encoding='utf-8'))
        for name, digest in record['artifacts'].items():
            assert sha256(folder/name) == digest, name
    src_rec = json.loads((audit/'来源核验.json').read_text(encoding='utf-8'))
    assert sha256(source) == src_rec['source_sha256']
    x = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer': str}).sort_values('beer').reset_index(drop=True)
    original_z = pd.read_csv(ROOT/'赛题/A题/附件/4.csv', dtype={'beer': str}).set_index('beer')
    targets = original_z.columns[2:].tolist()
    link = pd.read_csv(audit/'匿名样本身份映射.csv', dtype={'beer': str}).set_index('raw_beer_name')
    assert link.beer.is_unique and set(link.beer) == set(x.beer)
    # 使用另外的循环逐品评者重建，核验38维全部250身份；均值标签直接来自原始整数。
    zs = []
    for _, rows in r.groupby('taster'):
        a = rows[targets].to_numpy(float)
        scale = a.std(axis=0, ddof=1)
        zz = np.divide(a-a.mean(axis=0), scale, out=np.full_like(a, np.nan), where=scale > 0)
        zs.append(pd.DataFrame(zz, columns=targets, index=rows.index))
    z = pd.concat(zs).sort_index().assign(raw_id=r.beer_name).groupby('raw_id')[targets].mean()
    diag = pd.read_csv(audit/'标准化重建诊断.csv')
    anchors = diag.loc[diag.identity_anchor, 'target'].tolist()
    D = cdist(z[anchors], original_z[anchors], metric='chebyshev')
    match = D < 1e-7
    assert (match.sum(axis=0) == 1).all() and (match.sum(axis=1) == 1).all()
    assert np.array_equal(original_z.index.to_numpy()[match.argmax(axis=1)], link.loc[z.index, 'beer'].to_numpy())
    r['beer'] = r.beer_name.map(link.beer)
    recomputed = np.array([r.loc[r.beer.eq(b), targets].to_numpy(float).mean(axis=0) for b in x.beer])
    truth = pd.read_csv(audit/'真实0至6评分均值宽表.csv', dtype={'beer': str}).set_index('beer').loc[x.beer, targets].to_numpy(float)
    np.testing.assert_allclose(truth, recomputed, rtol=0, atol=1e-14)
    assert np.isfinite(recomputed).all() and ((recomputed >= 0)&(recomputed <= 6)).all()
    preds = pd.read_csv(out/'各模型原始量表折外预测.csv', dtype={'beer': str})
    assert len(preds) == 75000 and not preds.duplicated(['repeat', 'model', 'beer', 'target']).any()
    assert preds.prediction_0_6.between(0, 6).all()
    assert np.array_equal(np.floor(preds.prediction_0_6+.5).astype(int), preds.prediction_grade_0_6)
    metrics = pd.read_csv(out/'逐轮逐维指标.csv')
    folds = pd.read_csv(out/'外层样本划分.csv', dtype={'beer': str})
    inn = pd.read_csv(out/'内层样本划分.csv', dtype={'beer': str})
    choices = pd.read_csv(out/'外层选择.csv')
    tuning = pd.read_csv(out/'内层候选误差.csv')
    stress = pd.read_csv(out/'真实量表缺失压力测试.csv')
    features = x.columns[3:].tolist()
    X = x[features].to_numpy(float)
    ix = {b: i for i, b in enumerate(x.beer)}
    cat = pd.read_excel(ROOT/'赛题/A题/附件/8.xlsx', sheet_name='Sensory names')
    cat = cat[cat.dataset.eq('Trained panel')].set_index('R_name').Category_Paper
    primary = np.array([cat[t] in ['Aroma', 'Taste'] for t in targets])
    max_prediction_error = 0.
    with threadpool_limits(limits=1):
        for row in choices.itertuples():
            rr = folds[folds['repeat'].eq(row.repeat)]
            train_ids = rr.loc[rr.outer_fold.ne(row.fold), 'beer'].tolist()
            valid_ids = rr.loc[rr.outer_fold.eq(row.fold), 'beer'].tolist()
            for _, ii in inn[inn['repeat'].eq(row.repeat)&inn.fold.eq(row.fold)].groupby('inner_fold'):
                a, b = set(ii.loc[ii.part.eq('train'), 'beer']), set(ii.loc[ii.part.eq('valid'), 'beer'])
                assert not a & b and a | b == set(train_ids) and not (a | b) & set(valid_ids)
            tv = tuning[tuning['repeat'].eq(row.repeat)&tuning.fold.eq(row.fold)].sort_values(['raw_primary_mae', 'candidate'])
            assert json.loads(tv.iloc[0]['spec']) == json.loads(row.spec)
            tr, va = [ix[b] for b in train_ids], [ix[b] for b in valid_ids]
            fitted = make_model(json.loads(row.spec)).fit(X[tr], recomputed[tr])
            pp = np.clip(fitted.predict(X[va]), 0, 6)
            saved = preds[preds['repeat'].eq(row.repeat)&preds.model.eq('selected')&preds.fold.eq(row.fold)].pivot(
                index='beer', columns='target', values='prediction_0_6').loc[valid_ids, targets].to_numpy()
            max_prediction_error = max(max_prediction_error, float(np.abs(pp-saved).max()))
            np.testing.assert_allclose(pp, saved, atol=1e-8, rtol=0)
            for sr in stress[stress['repeat'].eq(row.repeat)&stress.fold.eq(row.fold)].itertuples():
                masked = X[va].copy()
                observed = np.flatnonzero(np.isfinite(masked))
                rng = np.random.default_rng(sr.seed)
                ids = rng.choice(observed, size=round(len(observed)*sr.rate), replace=False)
                masked.flat[ids] = np.nan
                estimate = np.clip(fitted.predict(masked), 0, 6)
                mae = np.abs(estimate[:, primary]-recomputed[va][:, primary]).mean()
                np.testing.assert_allclose(mae, sr.mae_0_6_45, atol=1e-9, rtol=0)
        bundle = joblib.load(out/'真实量表感官预测模型.joblib')
        full = pd.read_csv(out/'全量拟合真实量表评分.csv', dtype={'beer': str})
        sf = full[full.prediction_kind.eq('full_data_fitted_not_oof')].pivot(index='beer', columns='target', values='prediction_0_6').loc[x.beer, targets]
        np.testing.assert_allclose(np.clip(bundle['pipeline'].predict(X), 0, 6), sf, atol=1e-10, rtol=0)
        assert full[full.prediction_kind.eq('no_supervision')].prediction_0_6.isna().all()
    for (rep, model, t), p in preds.groupby(['repeat', 'model', 'target']):
        p = p.set_index('beer').loc[x.beer]
        j = targets.index(t)
        np.testing.assert_allclose(p.observed_raw_mean_0_6, recomputed[:, j], atol=1e-14)
        e = p.prediction_0_6.to_numpy()-recomputed[:, j]
        expected = {'mae_0_6': np.abs(e).mean(), 'rmse_0_6': np.sqrt(np.square(e).mean()),
                    'r2': 1-np.square(e).sum()/np.square(recomputed[:, j]-recomputed[:, j].mean()).sum(),
                    'grade_accuracy': (p.prediction_grade_0_6 == p.observed_panel_grade_0_6).mean(),
                    'grade_within_one': ((p.prediction_grade_0_6-p.observed_panel_grade_0_6).abs() <= 1).mean(),
                    'grade_mae': (p.prediction_grade_0_6-p.observed_panel_grade_0_6).abs().mean()}
        m = metrics[metrics['repeat'].eq(rep)&metrics.model.eq(model)&metrics.target.eq(t)].iloc[0]
        for key, value in expected.items():
            np.testing.assert_allclose(value, m[key], atol=1e-12, rtol=0)
    export_checked = False
    if (out/'交付导出核验.json').exists():
        delivery = json.loads((out/'交付导出核验.json').read_text(encoding='utf-8'))
        for name, digest in delivery['artifacts'].items():
            assert sha256(out/name) == digest
        long = pd.read_csv(out/'附件样本真实量表评分长表.csv', dtype={'beer': str})
        observed = long[long.raw_scale_verified].set_index(['beer', 'target'])
        oo = preds[preds.model.eq('selected')].groupby(['beer', 'target']).prediction_0_6.mean()
        np.testing.assert_allclose(observed.loc[oo.index, 'prediction_0_6'], oo, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(observed.loc[oo.index, 'prediction_grade_0_6'], np.floor(oo+.5))
        for filename, field in [('附件样本45维连续评分.csv', 'prediction_0_6'), ('附件样本45维整数等级.csv', 'prediction_grade_0_6')]:
            wide = pd.read_csv(out/filename, dtype={'beer': str}).set_index('beer')
            assert wide.shape == (250,45) and wide.notna().all().all()
            expected = observed[field].unstack('target').loc[wide.index, wide.columns]
            np.testing.assert_allclose(wide, expected, atol=1e-12, rtol=0)
        assert long[~long.raw_scale_verified].prediction_0_6.isna().all()
        export_checked = True
    result = {'passed': True, 'raw_scale_verified': True, 'independent_identity_matches': len(link),
              'raw_label_cells_recomputed': int(recomputed.size), 'oof_rows_checked': len(preds),
              'selected_fold_models_refitted': len(choices), 'metric_rows_recomputed': len(metrics),
              'missing_stress_records_recomputed': len(stress), 'max_prediction_error': max_prediction_error,
              'missing_acetaldehyde_targets_not_fabricated': True,
              'grade_target': 'rounded_observed_panel_mean_not_individual_rating_accuracy',
              'all_old_z_inverse_parameters_verified': False, 'delivery_wide_and_long_verified': export_checked,
              'code_sha256': sha256(Path(__file__))}
    dump_json(out/'独立核验.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
