"""从源标签、保存的划分和预测独立核验收缩实验，并抽查内层重拟合。"""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from 数据处理.准备数据 import ROOT, sha256, dump_json, write_csv
from 评分预测.基线流程 import make_model
from 图解释.关键因素 import spec_from_row


def main():
    out = ROOT/'结果/A题/01_感官评分/保守预测对照_v1'
    manifest = json.loads((out/'运行记录.json').read_text(encoding='utf-8'))
    for rel, digest in manifest['source_hashes'].items():
        assert sha256(ROOT/rel) == digest, rel
    for rel, digest in manifest['artifacts'].items():
        assert sha256(out/rel) == digest, rel
    assert sha256(ROOT/'代码/A题/评分预测/保守预测对照.py') == manifest['code_sha256']
    ref = ROOT/manifest['config']['reference_dir']
    targets, features = manifest['targets'], manifest['features']
    archive = np.load(out/'选择与预测记录.npz')
    beer = archive['beer'].tolist()
    lookup = {b: i for i, b in enumerate(beer)}
    y = pd.read_csv(ROOT/'赛题/A题/附件/4.csv', dtype={'beer': str}).set_index('beer').loc[beer]
    x = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer': str}).set_index('beer').loc[beer]
    X, Y = x[features].to_numpy(float), y[targets].to_numpy(float)
    inner = pd.read_csv(ref/'内层样本划分.csv', dtype={'beer': str})
    outer = pd.read_csv(ref/'外层样本划分.csv', dtype={'beer': str})
    specs = pd.read_csv(ref/'外层训练侧选择.csv').set_index(['repeat', 'outer_fold'])
    losses = pd.read_csv(out/'内层权重比较.csv').set_index(['repeat', 'outer_fold', 'target', 'weight'])
    predictions = pd.read_csv(out/'保守折外预测宽表.csv', dtype={'beer': str})
    weights = manifest['config']['weights']
    metric = pd.read_csv(out/'逐轮逐目标指标.csv').set_index(['repeat', 'model', 'target'])
    old = pd.read_csv(ref/'各模型折外预测宽表.csv', dtype={'beer': str})
    count = 0
    with threadpool_limits(limits=1):
        for repeat in [1, 2]:
            valid_seen = []
            for fold in range(1, 6):
                tag = f'r{repeat}_f{fold}'
                tr, va = archive[tag+'_train'], archive[tag+'_valid']
                valid_seen.extend(va)
                assert set(tr).isdisjoint(va) and set(tr)|set(va) == set(range(250))
                source_valid = outer[outer.repeat.eq(repeat)&outer.outer_fold.eq(fold)]
                assert set(source_valid.beer) == {beer[i] for i in va}
                assert set(outer.loc[outer.repeat.eq(repeat)&outer.outer_fold.ne(fold), 'profile_group']).isdisjoint(source_valid.profile_group)
                inner_base, inner_median = archive[tag+'_inner_base'], archive[tag+'_inner_median']
                rows = inner[inner.repeat.eq(repeat)&inner.outer_fold.eq(fold)]
                positions = {i: j for j, i in enumerate(tr)}
                seen = []
                for inner_fold in range(1, 4):
                    r = rows[rows.inner_fold.eq(inner_fold)]
                    it = np.sort([lookup[b] for b in r.loc[r.part.eq('train'), 'beer']])
                    iv = np.sort([lookup[b] for b in r.loc[r.part.eq('valid'), 'beer']])
                    seen.extend(iv)
                    assert set(it).isdisjoint(iv) and set(it)|set(iv) == set(tr)
                    loc = [positions[i] for i in iv]
                    np.testing.assert_allclose(inner_median[loc], np.broadcast_to(np.median(Y[it], axis=0), (len(iv), 50)))
                    if (repeat, fold) in [(1, 1), (2, 5)]:
                        pred = make_model(spec_from_row(specs.loc[(repeat, fold)])).fit(X[it], Y[it]).predict(X[iv])
                        np.testing.assert_allclose(inner_base[loc], pred, rtol=1e-9, atol=1e-10)
                        count += 1
                assert sorted(seen) == sorted(tr)
                for k, target in enumerate(targets):
                    scores = []
                    for w in weights:
                        pred = (1-w)*inner_median[:, k]+w*inner_base[:, k]
                        mae = np.abs(pred-Y[tr, k]).sum()/len(tr)
                        scores.append(mae)
                        assert abs(mae-losses.loc[(repeat, fold, target, w), 'inner_mae']) < 1e-12
                    assert archive[tag+'_weight'][k] == weights[int(np.argmin(scores))]
                med = np.median(Y[tr], axis=0)
                np.testing.assert_allclose(archive[tag+'_outer_median'], med)
                base = old[old.model.eq('selected')&old.repeat.eq(repeat)].set_index('beer').loc[np.array(beer)[va], targets].to_numpy()
                np.testing.assert_allclose(base, archive[tag+'_outer_base'], rtol=1e-9, atol=1e-10)
                blend = base*archive[tag+'_weight'] + med*(1-archive[tag+'_weight'])
                actual = predictions[predictions.repeat.eq(repeat)].set_index('beer').loc[np.array(beer)[va], targets].to_numpy()
                np.testing.assert_allclose(actual, blend, rtol=1e-9, atol=1e-10)
            assert sorted(valid_seen) == list(range(250))
            for model in ['median', 'selected', 'shrinkage']:
                frame = predictions if model == 'shrinkage' else old[old.model.eq(model)]
                pred = frame[frame.repeat.eq(repeat)].set_index('beer').loc[beer, targets].to_numpy()
                error = pred-Y
                expected = {'mae': np.abs(error).mean(axis=0), 'rmse': np.sqrt((error**2).mean(axis=0)),
                            'r2': 1-(error**2).sum(axis=0)/((Y-Y.mean(axis=0))**2).sum(axis=0)}
                for name, values in expected.items():
                    np.testing.assert_allclose(metric.loc[(repeat, model)].loc[targets, name], values, rtol=1e-9, atol=1e-10)
    scopes = pd.read_csv(out/'三种范围对照.csv')
    meta = pd.read_csv(ref/'逐维验证.csv')
    sets = {'A_F_30': meta.loc[meta.primary_scope, 'target'].tolist(),
            'Aroma_Taste_45': meta.loc[meta.category.isin(['Aroma', 'Taste']), 'target'].tolist(), 'all_50': targets}
    for row in scopes.itertuples():
        m = metric.reset_index()
        expected = m[m.model.eq(row.model)&m.target.isin(sets[row.scope])]
        for col in ['mae', 'rmse', 'r2']:
            assert abs(expected[col].mean()-getattr(row, col)) < 1e-12
    style_rows = []
    for repeat in [1, 2]:
        for model in ['median', 'selected', 'shrinkage']:
            frame = predictions if model == 'shrinkage' else old[old.model.eq(model)]
            target_set = sets['Aroma_Taste_45']
            pred = frame[frame.repeat.eq(repeat)].set_index('beer').loc[beer, target_set]
            errors = (pred-y[target_set]).abs().mean(axis=1)
            for style in sorted(y.tasting_category_fine.unique()):
                selected = errors[y.tasting_category_fine.eq(style)]
                style_rows.append({'repeat': repeat, 'model': model, 'style': style, 'n_beers': len(selected), 'mae': selected.mean()})
    style = pd.DataFrame(style_rows).groupby(['style', 'n_beers', 'model']).mae.mean().unstack('model').reset_index()
    write_csv(style, out/'逐风格对照.csv')
    scores = scopes.pivot(index='scope', columns='model', values='mae')
    accept = bool(scores.loc['Aroma_Taste_45', 'shrinkage'] < scores.loc['Aroma_Taste_45', 'selected'] and scores.loc['all_50', 'shrinkage'] <= scores.loc['all_50', 'selected'])
    assert accept == manifest['summary']['candidate_accepted']
    by_target = metric.reset_index().groupby(['target', 'model']).mae.mean().unstack('model')
    difference = by_target.selected-by_target.shrinkage
    assert int(difference.gt(1e-12).sum()) == manifest['summary']['improved_targets_vs_v2']
    assert int(difference.lt(-1e-12).sum()) == manifest['summary']['worse_targets_vs_v2']
    assert int(difference.abs().le(1e-12).sum()) == manifest['summary']['unchanged_targets_vs_v2']
    result = {'passed': True, 'inner_refits_checked': count, 'folds_checked': 10, 'targets_checked': 50,
              'candidate_acceptance_reproduced': accept, 'leakage_check': '每个权重仅由对应外层训练集内的验证预测选择',
              'caution': '多轮探索共用同一数据；核验通过不构成独立泛化保证',
              'style_table_sha256': sha256(out/'逐风格对照.csv'), 'code_sha256': sha256(Path(__file__))}
    dump_json(out/'独立核验.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
