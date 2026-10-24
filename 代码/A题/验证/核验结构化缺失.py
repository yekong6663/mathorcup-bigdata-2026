"""从原始附件独立重建场景、遮蔽数量、折外预测及汇总。"""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import networkx as nx
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from 数据处理.准备数据 import ROOT, sha256, dump_json
from 图解释.关键因素 import spec_from_row
from 评分预测.基线流程 import make_model


def main():
    out = ROOT/'结果/A题/01_感官评分/结构化缺失_v1'
    manifest = json.loads((out/'运行记录.json').read_text(encoding='utf-8'))
    config = manifest['config']
    for rel, digest in manifest['source_hashes'].items():
        assert sha256(ROOT/rel) == digest
    for rel, digest in manifest['artifacts'].items():
        assert sha256(out/rel) == digest
    ref = ROOT/config['reference_dir']
    features, targets = manifest['features'], manifest['targets']
    x = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer': str}).set_index('beer')
    y = pd.read_csv(ROOT/'赛题/A题/附件/4.csv', dtype={'beer': str}).set_index('beer')
    folds = pd.read_csv(ref/'外层样本划分.csv', dtype={'beer': str})
    choices = pd.read_csv(ref/'外层训练侧选择.csv')
    metadata = pd.read_csv(ref/'逐维验证.csv').set_index('target').loc[targets]
    scope_masks = {'A_F_30': metadata.primary_scope.to_numpy(bool),
                   'Aroma_Taste_45': metadata.category.isin(['Aroma', 'Taste']).to_numpy(), 'all_50': np.ones(50, bool)}
    archive = np.load(out/'遮蔽与预测记录.npz')
    records = pd.read_csv(out/'逐折压力与等量对照.csv')
    count = 0
    with threadpool_limits(limits=1):
        for f, row in choices.iterrows():
            repeat, fold = int(row['repeat']), int(row.outer_fold)
            tag = f'r{repeat}_f{fold}'
            table = folds[folds.repeat.eq(repeat)]
            train = sorted(table.loc[table.outer_fold.ne(fold), 'beer'])
            valid = table.loc[table.outer_fold.eq(fold), 'beer'].tolist()
            assert set(train).isdisjoint(valid)
            np.testing.assert_equal(archive[tag+'_beer'], valid)
            trainX, trainY = x.loc[train, features].to_numpy(float), y.loc[train, targets].to_numpy(float)
            X, Y = x.loc[valid, features].to_numpy(float), y.loc[valid, targets].to_numpy(float)
            corr = x.loc[train, features].corr(method='spearman').fillna(0).to_numpy()
            graph = nx.Graph()
            graph.add_nodes_from(range(len(features)))
            graph.add_edges_from(zip(*np.where(np.triu(abs(corr) >= config['group_threshold'], 1))))
            groups = [sorted(g) for g in nx.connected_components(graph)]
            group = sorted(groups, key=lambda g: (-len(g), g))[0]
            np.testing.assert_equal(group, archive[tag+'_group_indices'])
            mask = np.zeros_like(X, bool)
            mask[:, group] = np.isfinite(X[:, group])
            np.testing.assert_equal(mask, archive[tag+'_group_0_mask'])
            cutoff = np.nanpercentile(trainX, 100*config['low_value_quantile'], axis=0)
            np.testing.assert_allclose(cutoff, archive[tag+'_cutoff'])
            np.testing.assert_equal(np.isfinite(X)&(X < cutoff), archive[tag+'_low_0_mask'])
            fitted = make_model(spec_from_row(row)).fit(trainX, trainY)
            subset = records[records.repeat.eq(repeat)&records.outer_fold.eq(fold)]
            for (scenario, r), rows in subset.groupby(['scenario', 'random_repeat']):
                selected = archive[f'{tag}_{scenario}_{r}_mask']
                assert not (selected&~np.isfinite(X)).any()
                if scenario.endswith('_random'):
                    original = scenario.removesuffix('_random')
                    assert selected.sum() == archive[f'{tag}_{original}_0_mask'].sum()
                    s = ['group', 'low'].index(original)
                    indices = np.random.default_rng(config['seed']+1000*f+100*s+r).choice(np.flatnonzero(np.isfinite(X)), int(selected.sum()), replace=False)
                    np.testing.assert_equal(np.sort(indices), np.flatnonzero(selected))
                modified = X.copy()
                modified[selected] = np.nan
                assert np.isnan(modified)[np.isnan(X)].all()
                pred = np.broadcast_to(np.median(trainY, axis=0), Y.shape) if scenario == 'median' else np.asarray(fitted.predict(modified))
                np.testing.assert_allclose(pred, archive[f'{tag}_{scenario}_{r}_pred'], rtol=1e-9, atol=1e-10)
                for item in rows.itertuples():
                    assert selected.sum() == item.new_missing_cells
                    assert abs(selected.sum()/np.isfinite(X).sum()-item.new_missing_fraction_of_observed) < 1e-12
                    error = pred[:, scope_masks[item.scope]]-Y[:, scope_masks[item.scope]]
                    assert abs(np.abs(error).mean()-item.mae) < 1e-12
                    assert abs(np.sqrt((error**2).mean(axis=0)).mean()-item.rmse_macro) < 1e-12
                count += 1
    summary = pd.read_csv(out/'范围汇总.csv')
    for row in summary.itertuples():
        rows = records[records.scope.eq(row.scope)&records.scenario.eq(row.scenario)]
        assert abs(np.average(rows.mae, weights=rows.n_beers)-row.mae) < 1e-12
        assert abs(rows.new_missing_fraction_of_observed.mean()-row.mean_new_missing_fraction) < 1e-12
    differences = pd.read_csv(out/'逐折结构效应.csv')
    for row in differences.itertuples():
        subset = records[records.scope.eq(row.scope)&records.repeat.eq(row.repeat)&records.outer_fold.eq(row.outer_fold)]
        delta = subset[subset.scenario.eq(row.scenario)].mae.iloc[0]-subset[subset.scenario.eq(row.scenario+'_random')].mae.mean()
        assert abs(delta-row.mae_difference_vs_matched_random) < 1e-12
    result = {'passed': True, 'outer_models_refitted': 10, 'scenario_prediction_matrices_checked': count,
              'metric_records_checked': len(records), 'mask_counts_matched': True,
              'group_and_quantile_training_only': True, 'original_missingness_preserved': True,
              'source_and_artifact_hashes_match': True, 'code_sha256': sha256(Path(__file__)),
              'interpretation': '合成压力结果的一致性验证，不证明真实检测限或独立泛化'}
    dump_json(out/'独立核验.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
