"""直接重调冻结模型并以逐源聚合独立核验差分；附真实参照兼容性的描述性计数。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256


def main():
    base = ROOT / '结果/A题/03_生成迁移'
    out = base / '真实跨酒款差分_v1'
    stamp = out / '独立核验与兼容性.json'
    if stamp.exists():
        raise FileExistsError('独立核验已有记录，请另立版本')
    meta = json.loads((out / '运行核验.json').read_text(encoding='utf-8'))
    for name, expected in meta['input_sha256'].items():
        assert sha256(ROOT / name) == expected, name
    for name, expected in meta['output_sha256'].items():
        assert sha256(out / name) == expected, name
    key_types = {'beer': str, 'source_beer': str, 'target_beer': str}
    x = pd.read_csv(ROOT / '赛题/A题/附件/1.csv', dtype={'beer': str}).set_index('beer')
    y = pd.read_csv(ROOT / '结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',
                    dtype={'beer': str}).set_index('beer')
    pair = pd.read_csv(out / '真实留出配对.csv', dtype=key_types)
    frame = pd.read_csv(out / '逐模型真实差分.csv', dtype=key_types)
    point = pd.read_csv(out / '真实点预测.csv', dtype=key_types)
    with np.load(base / '连续Ridge约束_v2/候选与预测.npz') as data:
        features, targets = data['features'].tolist(), data['targets'].tolist()
    defects = ['dms', 'X4vg', 'diacetyl', 't2n', 'stale_hops']
    indices = [targets.index(t) for t in defects]
    tol = 1e-7
    checks, max_error = 0, 0.
    with threadpool_limits(limits=1):
        for run, group in pair.groupby('run'):
            pack = joblib.load(base / '原量表与迁移_v1/折内模型' / f'{run}.joblib')
            train, valid = set(pack['train_beer']), set(pack['valid_beer'])
            sources, tripels = sorted(group.source_beer.unique()), sorted(group.target_beer.unique())
            assert not train & valid
            assert set(sources) | set(tripels) <= valid
            assert set(tripels) == set(x.loc[sorted(valid)].query("tasting_category_fine=='Tripel'").index)
            assert set(sources) == set(x.loc[sorted(valid)].query("tasting_category_fine=='Pils/Lager'").index)
            assert len(group) == len(sources) * len(tripels)
            g = pack['generator']
            target_u = g['scaler'].transform(g['imputer'].transform(x.loc[tripels, features].to_numpy(float)))
            for source in sources:
                source_u = g['scaler'].transform(g['imputer'].transform(x.loc[[source], features].to_numpy(float)))[0]
                distance = np.sqrt(np.square(target_u - source_u).sum(axis=1))
                nearest = tripels[int(np.argmin(distance))]
                rows = group[group.source_beer.eq(source)]
                assert rows.loc[rows.is_nearest, 'target_beer'].item() == nearest
                np.testing.assert_allclose(rows.pair_weight, 1 / len(tripels), rtol=0, atol=1e-14)
                mapped = rows.set_index('target_beer').loc[tripels]
                np.testing.assert_allclose(mapped.source_to_target_distance, distance, atol=1e-10, rtol=1e-12)
            paths = {
                'PLS10': base / '连续Ridge约束_v2/模型' / f'{run}_PLS10_constraint.joblib',
                'Ridge1000': base / '连续Ridge约束_v2/模型' / f'{run}_Ridge1000_in_range.joblib',
                'PLS8': base / '连续Ridge约束_v2/模型' / f'{run}_PLS8_diagnostic.joblib',
                'ExtraTrees': base / '连续Ridge约束_v2/模型' / f'{run}_ExtraTrees_diagnostic.joblib',
                'PLS6': base / '跨结构局部约束_v1' / f'{run}_PLS6.joblib',
                'RandomForest': base / '跨结构局部约束_v1' / f'{run}_RandomForest.joblib',
            }
            ids = sources + tripels
            for name, path in paths.items():
                model = joblib.load(path)
                prediction = np.clip(model.predict(x.loc[ids, features].to_numpy(float)), 0, 6)
                value = pd.DataFrame(prediction[:, indices], index=ids, columns=defects)
                rows = frame[frame.run.eq(run) & frame.model.eq(name)]
                for row in rows.itertuples():
                    true_delta = y.loc[row.target_beer, row.sensory_target] - y.loc[row.source_beer, row.sensory_target]
                    pred_delta = value.loc[row.target_beer, row.sensory_target] - value.loc[row.source_beer, row.sensory_target]
                    error = max(abs(row.observed_delta - true_delta), abs(row.predicted_delta - pred_delta))
                    max_error = max(max_error, error)
                    assert error < 1e-12
                    assert bool(row.observed_nonincrease) == (true_delta <= tol)
                    assert bool(row.predicted_nonincrease) == (pred_delta <= tol)
                    checks += 1
                for row in point[point.run.eq(run) & point.model.eq(name)].itertuples():
                    np.testing.assert_allclose(row.predicted, value.loc[row.beer, row.sensory_target], atol=1e-12)
                    np.testing.assert_allclose(row.observed, y.loc[row.beer, row.sensory_target], atol=1e-12)
    # 用先逐源平均、再22单位等权的路径复算，不复用执行脚本的加权函数。
    summary = pd.read_csv(out / '逐目标差分汇总.csv')
    for row in summary.itertuples():
        p = frame[frame.model.eq(row.model) & frame.sensory_target.eq(row.sensory_target)].copy()
        if row.selection == 'nearest_feature_only':
            p = p[p.is_nearest].copy()
        p['err'] = abs(p.predicted_delta - p.observed_delta)
        p['zero_err'] = abs(p.observed_delta)
        p['tp'] = p.observed_nonincrease & p.predicted_nonincrease
        p['fn'] = p.observed_nonincrease & ~p.predicted_nonincrease
        p['tn'] = ~p.observed_nonincrease & ~p.predicted_nonincrease
        p['fp'] = ~p.observed_nonincrease & p.predicted_nonincrease
        p['sign_hit'] = (np.where(p.observed_delta > tol, 1, np.where(p.observed_delta < -tol, -1, 0))
                         == np.where(p.predicted_delta > tol, 1, np.where(p.predicted_delta < -tol, -1, 0)))
        per_source = p.groupby(['run', 'source_beer'])[['err', 'zero_err', 'tp', 'fn', 'tn', 'fp', 'sign_hit']].mean()
        assert len(per_source) == 22
        a = per_source.mean()
        np.testing.assert_allclose([row.delta_mae, row.zero_delta_mae, row.three_way_sign_accuracy],
                                   [a.err, a.zero_err, a.sign_hit], atol=1e-12)
        balanced = .5 * (a.tp / (a.tp + a.fn) + a.tn / (a.tn + a.fp))
        np.testing.assert_allclose(row.nonincrease_balanced_accuracy, balanced, atol=1e-12)
        denominator = a.tp + a.fp
        if denominator:
            np.testing.assert_allclose(row.observed_increase_given_predicted_nonincrease,
                                       a.fp / denominator, atol=1e-12)
        else:
            assert pd.isna(row.observed_increase_given_predicted_nonincrease)
    joint_rows = pd.read_csv(out / '五项联合逐配对.csv', dtype=key_types)
    expected_joint = frame.groupby(['run', 'source_beer', 'target_beer', 'model']).agg(
        observed=('observed_nonincrease', 'all'), predicted=('predicted_nonincrease', 'all'))
    for row in joint_rows.itertuples():
        r = expected_joint.loc[(row.run, row.source_beer, row.target_beer, row.model)]
        assert row.observed_nonincrease == r.observed and row.predicted_nonincrease == r.predicted
    joint_summary = pd.read_csv(out / '五项联合判定汇总.csv')
    for row in joint_summary.itertuples():
        p = joint_rows[joint_rows.model.eq(row.model)].copy()
        if row.selection == 'nearest_feature_only':
            p = p[p.is_nearest].copy()
        p['tp'] = p.observed_nonincrease & p.predicted_nonincrease
        p['fn'] = p.observed_nonincrease & ~p.predicted_nonincrease
        p['tn'] = ~p.observed_nonincrease & ~p.predicted_nonincrease
        p['fp'] = ~p.observed_nonincrease & p.predicted_nonincrease
        v = p.groupby(['run', 'source_beer'])[['tp', 'fn', 'tn', 'fp']].mean().mean()
        np.testing.assert_allclose(row.nonincrease_balanced_accuracy,
                                   .5 * (v.tp / (v.tp + v.fn) + v.tn / (v.tn + v.fp)), atol=1e-12)
    # 事后描述：实际Tripel参照中是否存在五项均不高于源酒的例子，不用于挑选候选。
    truth_pairs = joint_rows[joint_rows.model.eq('PLS10')].copy()
    compatibility = truth_pairs.groupby(['run', 'source_beer']).agg(
        real_Tripel_references=('target_beer', 'size'),
        observed_five_nonincrease_references=('observed_nonincrease', 'sum')).reset_index()
    nearest_truth = truth_pairs[truth_pairs.is_nearest][['run', 'source_beer', 'target_beer', 'observed_nonincrease']]
    compatibility = compatibility.merge(nearest_truth.rename(columns={
        'target_beer': 'feature_nearest_Tripel',
        'observed_nonincrease': 'feature_nearest_observed_five_nonincrease'}),
        on=['run', 'source_beer'], validate='one_to_one')
    compatibility['at_least_one_compatible_real_reference'] = compatibility.observed_five_nonincrease_references > 0
    write_csv(compatibility, out / '逐源真实参照兼容性_事后描述.csv')
    viewdir = ROOT / '结果/A题/02_化合物风味分析/当前同规格证据视图_v1'
    vm = json.loads((viewdir / '字段来源与核验.json').read_text(encoding='utf-8'))
    assert sha256(ROOT / vm['source']) == vm['source_sha256']
    assert sha256(viewdir / '当前固定Ridge证据_唯一口径.csv') == vm['artifact_sha256']
    original = pd.read_csv(ROOT / vm['source'])
    view = pd.read_csv(viewdir / '当前固定Ridge证据_唯一口径.csv')
    cols = list(vm['column_sources'])
    pd.testing.assert_frame_equal(original[cols], view[cols])
    assert not set(vm['deprecated_columns_not_exported']) & set(view.columns)
    counts = view.fixed_ridge_evidence.value_counts().to_dict()
    assert counts == {'探索性/低稳定': 78, '有限': 49, '较充分': 23}
    result = dict(passed=True, predictions_directly_reloaded=True, models_refitted=False,
                  difference_records_recomputed=checks, max_delta_error=max_error,
                  target_summaries_recomputed=len(summary), joint_summaries_recomputed=len(joint_summary),
                  source_run_units=len(compatibility), observed_pairs=len(truth_pairs),
                  observed_joint_nonincrease_pairs=int(truth_pairs.observed_nonincrease.sum()),
                  units_with_any_compatible_reference=int(compatibility.at_least_one_compatible_real_reference.sum()),
                  nearest_observed_joint_nonincrease=int(compatibility.feature_nearest_observed_five_nonincrease.sum()),
                  unique_nearest_Tripel=nearest_truth.target_beer.nunique(),
                  unique_nearest_source_target_pairs=len(nearest_truth[['source_beer','target_beer']].drop_duplicates()),
                  current_view_identity_and_values_unchanged=True,
                  current_view_counts={k: int(v) for k,v in counts.items()},
                  compatibility_is_posthoc_description_not_candidate_or_causal_validation=True,
                  original_input_hashes_unchanged=all(sha256(ROOT / n) == h for n,h in meta['input_sha256'].items()),
                  execution_manifest_sha256=sha256(out / '运行核验.json'),
                  verification_code_sha256=sha256(Path(__file__)),
                  compatibility_sha256=sha256(out / '逐源真实参照兼容性_事后描述.csv'))
    assert result['original_input_hashes_unchanged']
    dump_json(stamp, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
