"""直接读取冻结谱、折内预处理和新判别器，复核每项预测及改动。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, dump_json, sha256
from 生成迁移.有界生成对照 import support_scores


def main():
    base = ROOT/'结果/A题/03_生成迁移'
    out = base/'风格判别与改动谱_v1'
    record = json.loads((out/'运行记录.json').read_text(encoding='utf8'))
    assert all(sha256(ROOT/k) == v for k, v in record['inputs'].items())
    assert all(sha256(out/k) == v for k, v in record['artifacts'].items())
    x = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer': str}).set_index('beer')
    a = np.load(base/'连续Ridge约束_v2/候选与预测.npz')
    b = np.load(base/'跨结构局部约束_v1/候选.npz')
    fs = a['features'].tolist()
    locks_cfg = json.loads((ROOT/'代码/A题/配置/第三问原量表与迁移.json').read_text(encoding='utf8'))
    locks = [fs.index(f) for f in locks_cfg['defect_fields']+locks_cfg['frozen_derived_fields']]
    ar = pd.read_csv(base/'连续Ridge约束_v2/逐源对照.csv', dtype={'source_beer': str}).query("method=='continuous_ridge' and scope=='heldout'")
    br = pd.read_csv(base/'跨结构局部约束_v1/逐源对照.csv', dtype={'beer': str}).query("scope=='heldout'")
    pred = pd.read_csv(out/'逐源风格判别.csv', dtype={'beer': str})
    real = pd.read_csv(out/'真实风格留出预测.csv', dtype={'beer': str})
    fields = pd.read_csv(out/'逐字段改动明细.csv', dtype={'beer': str})
    changes = pd.read_csv(out/'逐源改动谱摘要.csv', dtype={'beer': str})
    assert len(pred) == 264 and len(real) == 234 and len(fields) == 10164 and len(changes) == 44
    assert not pred.duplicated(['run', 'beer', 'version', 'C']).any()
    max_difference = 0.
    for run, group in ar.groupby('run'):
        pack = joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib')
        g = pack['generator']
        tr, va = pack['train_beer'], pack['valid_beer']
        assert not set(tr) & set(va)
        models = {}
        for C in record['config']['sensitivity_C']:
            bundle = joblib.load(out/'模型'/f'{run}_C{C:g}.joblib')
            assert set(bundle['train_beer']) <= set(tr)
            assert set(bundle['valid_beer']) <= set(va)
            model = bundle['model']
            models[C] = model
            part = real[real.run.eq(run) & real.C.eq(C)]
            assert set(part.beer) == set(bundle['valid_beer'])
            u = bundle['scaler'].transform(bundle['imputer'].transform(x.loc[part.beer, fs].to_numpy(float)))
            np.testing.assert_allclose(model.predict_proba(u)[:, 1], part.score, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(part.truth, x.loc[part.beer].tasting_category_fine.eq('Tripel').astype(int))
        train = x.loc[tr]
        tt = train[train.tasting_category_fine.isin(['Pils/Lager', 'Tripel'])]
        U = g['scaler'].transform(g['imputer'].transform(tt[fs].to_numpy(float)))
        direction = U[tt.tasting_category_fine.eq('Tripel')].mean(axis=0)-U[tt.tasting_category_fine.eq('Pils/Lager')].mean(axis=0)
        direction[locks] = 0.
        for r in group.itertuples():
            match = br[br.run.eq(run) & br.beer.eq(r.source_beer)].iloc[0]
            origin = a['origins'][r.row]
            np.testing.assert_array_equal(origin, b['origins'][int(match.row)])
            u0 = g['scaler'].transform(origin[None])[0]
            main = a['spectra'][r.row]
            dmain = g['scaler'].transform(main[None])[0]-u0
            center = g['scaler'].inverse_transform((u0+direction*np.linalg.norm(dmain)/np.linalg.norm(direction))[None])[0]
            center[locks] = origin[locks]
            variants = dict(source=origin, continuous=main, local_tree=b['spectra'][int(match.row)], center_same_cost=center)
            for version, candidate in variants.items():
                u = g['scaler'].transform(candidate[None])[0]
                d = (candidate-origin)/g['scaler'].scale_
                cost = float(d@d/231)
                for C, model in models.items():
                    row = pred[pred.run.eq(run) & pred.beer.eq(r.source_beer) & pred.version.eq(version) & pred.C.eq(C)]
                    assert len(row) == 1
                    row = row.iloc[0]
                    score0, score = model.predict_proba(np.array([u0, u]))[:, 1]
                    expected = [score0, score, score-score0, cost]
                    actual = [row.source_score, row.score, row.score_change, row.cost]
                    max_difference = max(max_difference, float(np.max(abs(np.array(expected)-actual))))
                    np.testing.assert_allclose(expected, actual, atol=1e-12, rtol=0)
                    support = support_scores(pack['detector'], candidate[None])[0] <= pack['detector']['threshold']
                    assert bool(row.support_pass) == bool(support)
                if version in ['continuous', 'local_tree']:
                    ff = fields[fields.run.eq(run) & fields.beer.eq(r.source_beer) & fields.version.eq(version)].set_index('feature').loc[fs]
                    np.testing.assert_allclose(ff.standardized_change, d, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(ff.energy_share, d*d/(d@d), atol=1e-12, rtol=0)
                    assert float(abs(d[locks]).max()) == 0
                    change = changes[changes.run.eq(run) & changes.beer.eq(r.source_beer) & changes.version.eq(version)].iloc[0]
                    for cutoff in record['config']['coordinate_change_cutoffs']:
                        assert int(change[f'changed_gt_{cutoff:g}']) == int((abs(d) > cutoff).sum())
    quality = pd.read_csv(out/'真实风格判别质量.csv')
    for row in quality.itertuples():
        part = real[real.C.eq(row.C)]
        if row.aggregation == 'beer_mean_two_repeats':
            part = part.groupby('beer').agg(truth=('truth', 'first'), score=('score', 'mean'))
        else:
            part = part[part['repeat'].eq(row.aggregation)]
        assert len(part) == row.n == 39
        np.testing.assert_allclose([roc_auc_score(part.truth, part.score), balanced_accuracy_score(part.truth, part.score >= .5)],
            [row.auc, row.balanced_accuracy], atol=1e-12, rtol=0)
    summary = pd.read_csv(out/'风格判别汇总.csv')
    for row in summary.itertuples():
        part = pred[pred.C.eq(row.C) & pred.version.eq(row.version)]
        np.testing.assert_allclose([part.score.mean(), part.score_change.mean(), part.cost.mean()],
            [row.score_mean, row.score_change_mean, row.cost_mean], atol=1e-12, rtol=0)
        assert int((part.score_change > 1e-12).sum()) == row.improved
    assert record['inputs'] == {k: sha256(ROOT/k) for k in record['inputs']}
    result = dict(passed=True, real_predictions=234, candidate_predictions=264, changed_coordinates=10164,
        original_inputs_unchanged=True, maximum_score_or_cost_difference=max_difference,
        retraining=False, physical_verification=False, verifier_sha256=sha256(Path(__file__)))
    dump_json(out/'独立核验.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
