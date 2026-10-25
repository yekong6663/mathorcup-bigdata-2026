"""独立按长表逐条误差复算，并验证交付视图不改变旧证据。"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from 数据处理.准备数据 import ROOT, sha256, dump_json


def main():
    out = ROOT/'结果/A题/00_审查修正/逐项修订_v1'
    manifest = json.loads((out/'运行记录.json').read_text(encoding='utf-8'))
    for name, expected in manifest['source_hashes'].items():
        assert sha256(ROOT/name) == expected, name
    for name, expected in manifest['artifacts'].items():
        assert sha256(out/name) == expected, name
    wide = pd.read_csv(ROOT/'结果/A题/01_感官评分/稳健_v2/各模型折外预测宽表.csv', dtype={'beer': str})
    y = pd.read_csv(ROOT/'赛题/A题/附件/4.csv', dtype={'beer': str})
    card = pd.read_csv(out/'第一问逐目标使用提示.csv').set_index('target')
    per = pd.read_csv(out/'第一问逐轮复算.csv').set_index(['target', 'repeat'])
    checked = 0
    for t in card.index:
        pairs = wide[wide.model.isin(['selected', 'median'])][['beer', 'repeat', 'model', t]].pivot(index=['repeat', 'beer'], columns='model', values=t).reset_index()
        pairs = pairs.merge(y[['beer', t]], on='beer', validate='many_to_one')
        independent = []
        for repeat, frame in pairs.groupby('repeat'):
            assert len(frame) == 250 and frame.beer.nunique() == 250
            mae = mean_absolute_error(frame[t], frame['selected'])
            base = mean_absolute_error(frame[t], frame['median'])
            rmse = np.sqrt(mean_squared_error(frame[t], frame['selected']))
            r2 = r2_score(frame[t], frame['selected'])
            r = per.loc[(t, repeat)]
            np.testing.assert_allclose([mae, base, rmse, r2, (base-mae)/base], r[['mae', 'baseline_mae', 'rmse', 'r2', 'relative_gain']].to_numpy(float), atol=1e-12)
            independent.append([mae, base, rmse, r2])
            checked += len(frame)
        a = np.array(independent)
        c = card.loc[t]
        expected_warning = (a[:, 1].mean()-a[:, 0].mean() <= 1e-12 or not np.all(a[:, 1]-a[:, 0] > 1e-12) or a[:, 3].mean() <= 0)
        assert bool(c.has_prediction_warning) == expected_warning
        assert c.repeats_better_than_median == np.sum(a[:, 1]-a[:, 0] > 1e-12)
        np.testing.assert_allclose(c[['mae', 'baseline_mae', 'rmse', 'r2']].to_numpy(float), a.mean(axis=0), atol=1e-12)
    old = pd.read_csv(ROOT/'结果/A题/02_化合物风味分析/审查统一_v1/逐维Top3_当前统一交付.csv')
    new = pd.read_csv(out/'第二问Top3_附预测限制.csv')
    pd.testing.assert_frame_equal(old, new[old.columns], check_exact=False, atol=1e-12, rtol=1e-12)
    assert len(new) == 150 and new.groupby('target')['rank'].apply(lambda s: set(s)=={1,2,3}).all()
    assert new.groupby('target').feature.nunique().eq(3).all()
    assert not card.raw_scale_verified.any()
    gaps = pd.read_csv(out/'两项缺监督状态.csv')
    assert len(gaps)==2 and gaps[['prediction_z', 'prediction_0_6', 'model_grade_0_6']].isna().all().all()
    assert gaps.status.eq('no_supervision').all()
    result = {'passed': True, 'predictions_recomputed': checked, 'per_repeat_metric_rows_checked': len(per),
              'target_cards_checked': len(card), 'candidate_rows_preserved': len(new),
              'old_candidate_columns_preserved': len(old.columns), 'missing_targets_checked': len(gaps),
              'new_experiment_or_independent_validation': False, 'code_sha256': sha256(Path(__file__))}
    dump_json(out/'独立核验.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
