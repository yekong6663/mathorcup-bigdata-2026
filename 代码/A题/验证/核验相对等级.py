"""用源标签和严格大于计数独立核验相对等级；无原量表准确率。"""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from 数据处理.准备数据 import ROOT, sha256, dump_json
from 评分预测.相对等级候选 import grade


def main():
    out = ROOT/'结果/A题/01_感官评分/相对等级候选_v1'
    manifest = json.loads((out/'运行记录.json').read_text(encoding='utf-8'))
    cfg, targets = manifest['config'], manifest['targets']
    for rel, digest in manifest['source_hashes'].items():
        assert sha256(ROOT/rel) == digest, rel
    for rel, digest in manifest['artifacts'].items():
        assert sha256(out/rel) == digest, rel
    ref = ROOT/cfg['reference_dir']
    truth = pd.read_csv(ROOT/'赛题/A题/附件/4.csv', dtype={'beer': str}).set_index('beer')
    folds = pd.read_csv(ref/'外层样本划分.csv', dtype={'beer': str})
    wide = pd.read_csv(ref/'各模型折外预测宽表.csv', dtype={'beer': str})
    wide = wide[wide.model.eq('selected')]
    grades = pd.read_csv(out/'候选等级折外结果.csv', dtype={'beer': str})
    cuts = pd.read_csv(out/'逐折分级边界.csv').set_index(['repeat', 'outer_fold', 'scheme', 'target']).sort_index()
    sens = pd.read_csv(out/'逐折阈值敏感性.csv').set_index(['repeat', 'outer_fold', 'scheme', 'target']).sort_index()
    assert len(grades) == 52000 and not grades.raw_scale_verified.any() and grades.prediction_0_6.isna().all()
    assert not grades.duplicated(['repeat', 'scheme', 'beer', 'target']).any()
    gaps = grades[grades.status.eq('no_supervision')]
    assert len(gaps) == 2000 and set(gaps.target) == set(cfg['missing_targets'])
    assert gaps.prediction_z.isna().all() and gaps.model_grade_0_6.isna().all()
    supported = grades[grades.status.eq('relative_grade_candidate')]
    assert supported.model_grade_0_6.between(0, 6).all()
    checked = 0
    for (repeat, fold), rows in wide.groupby(['repeat', 'fold']):
        valid = rows.beer.tolist()
        train = folds.loc[folds.repeat.eq(repeat)&folds.outer_fold.ne(fold), 'beer'].tolist()
        assert set(train).isdisjoint(valid)
        for scheme, probabilities in cfg['schemes'].items():
            candidate = supported[supported.repeat.eq(repeat)&supported.fold.eq(fold)&supported.scheme.eq(scheme)]
            pred = candidate.pivot(index='beer', columns='target', values='prediction_z').loc[valid, targets]
            actual = candidate.pivot(index='beer', columns='target', values='model_grade_0_6').loc[valid, targets].to_numpy()
            np.testing.assert_allclose(pred.to_numpy(), rows[targets].to_numpy(), atol=1e-12)
            expected_cuts = truth.loc[train, targets].quantile(probabilities, interpolation='linear').to_numpy()
            expected_grades = (pred.to_numpy()[:, None, :] > expected_cuts[None, :, :]).sum(axis=1)
            np.testing.assert_equal(actual, expected_grades)
            recorded = cuts.loc[(repeat, fold, scheme)].loc[targets]
            np.testing.assert_allclose(recorded[[f'cut_{j+1}' for j in range(6)]].to_numpy().T, expected_cuts, atol=1e-12)
            assert recorded.n_train.eq(len(train)).all()
            np.testing.assert_array_equal(recorded.unique_cut_count.to_numpy(), [len(np.unique(expected_cuts[:, k])) for k in range(50)])
            for label, sign in [('down', -1), ('up', 1)]:
                shifted = truth.loc[train, targets].quantile(np.asarray(probabilities)+sign*cfg['threshold_sensitivity_probability_shift']).to_numpy()
                shifted_grades = (pred.to_numpy()[:, None, :] > shifted[None, :, :]).sum(axis=1)
                record = sens.loc[(repeat, fold, scheme)].loc[targets]
                np.testing.assert_array_equal(record[f'changed_if_cuts_shift_{label}'].to_numpy(), (shifted_grades != actual).sum(axis=0))
                np.testing.assert_array_equal(record[f'max_step_shift_{label}'].to_numpy(), np.abs(shifted_grades-actual).max(axis=0))
            checked += actual.size
    full = pd.read_csv(out/'全量训练分级边界_未部署.csv').set_index(['scheme', 'target']).sort_index()
    for scheme, probs in cfg['schemes'].items():
        expected = truth[targets].quantile(probs).to_numpy().T
        np.testing.assert_allclose(full.loc[scheme].loc[targets, [f'cut_{j+1}' for j in range(6)]], expected, atol=1e-12)
    summary_sens = pd.read_csv(out/'逐目标阈值敏感性.csv').set_index(['scheme', 'target'])
    for (scheme, target), frame in sens.reset_index().groupby(['scheme', 'target']):
        recorded = summary_sens.loc[(scheme, target)]
        assert recorded.n == frame.n.sum() == 500
        for label in ['down', 'up']:
            assert recorded[f'{label}_changes'] == frame[f'changed_if_cuts_shift_{label}'].sum()
            assert abs(recorded[f'{label}_change_fraction']-recorded[f'{label}_changes']/500) < 1e-12
    pair = supported.pivot(index=['repeat', 'beer', 'target'], columns='scheme', values='model_grade_0_6')
    names = list(cfg['schemes'])
    difference = (pair[names[0]]-pair[names[1]]).abs()
    report = pd.read_csv(out/'逐目标方案差异.csv').set_index('target')
    for target, values in difference.groupby(level='target'):
        assert abs(values.gt(0).mean()-report.loc[target, 'different_grade_fraction']) < 1e-12
        assert abs(values.mean()-report.loc[target, 'mean_absolute_grade_difference']) < 1e-12
    assert abs(difference.gt(0).mean()-manifest['summary']['different_grade_fraction_between_schemes']) < 1e-12
    counts = pd.read_csv(out/'候选等级分布.csv').set_index(['scheme', 'target', 'model_grade_0_6'])
    actual_counts = supported.groupby(['scheme', 'target', 'model_grade_0_6']).size().reindex(counts.index, fill_value=0)
    np.testing.assert_array_equal(counts.n.to_numpy(), actual_counts.to_numpy())
    # 人造边界例验证“等值归较低档”和重复阈值，无需依赖真实样本是否恰好相等。
    thresholds = np.array([0, 1, 1, 2, 3, 4.]).reshape(6, 1)
    probes = np.array([-1, 0, .5, 1, 1.5, 4, 5.]).reshape(-1, 1)
    np.testing.assert_equal(grade(probes, thresholds).ravel(), [0, 0, 1, 1, 3, 5, 6])
    assert np.all(np.diff(grade(np.linspace(-2, 6, 100).reshape(-1, 1), thresholds).ravel()) >= 0)
    result = {'passed': True, 'grade_predictions_checked': checked, 'missing_rows_checked': len(gaps),
              'training_only_thresholds_verified': True, 'tie_and_duplicate_boundary_cases_passed': True,
              'scheme_and_threshold_sensitivity_recomputed': True, 'original_z_predictions_unchanged': True,
              'raw_scores_remain_missing': True, 'code_sha256': sha256(Path(__file__)),
              'note': '只能证明相对分级实施正确；不能证明原始0-6评分准确'}
    dump_json(out/'独立核验.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
