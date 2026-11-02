"""附件样本使用两轮折外预测均值，另存新样本部署模型；不混淆拟合与折外评分。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256


def main():
    out = ROOT/'结果/A题/01_感官评分/原始量表_v1'
    assert json.loads((out/'独立核验.json').read_text(encoding='utf-8'))['passed']
    p = pd.read_csv(out/'各模型原始量表折外预测.csv', dtype={'beer': str})
    p = p[p.model.eq('selected')]
    assert p.groupby(['beer', 'target']).size().eq(2).all()
    q = p.groupby(['beer', 'target'], as_index=False).agg(
        prediction_0_6=('prediction_0_6', 'mean'), observed_raw_mean_0_6=('observed_raw_mean_0_6', 'first'))
    q['prediction_grade_0_6'] = np.floor(q.prediction_0_6+.5).astype(int)
    q['raw_scale_verified'] = True
    q['prediction_kind'] = 'mean_of_two_outer_oof_predictions_not_full_fitted'
    q['limitation'] = ''
    cat = pd.read_excel(ROOT/'赛题/A题/附件/8.xlsx', sheet_name='Sensory names')
    cat = cat[cat.dataset.eq('Trained panel')].set_index('R_name').Category_Paper
    q['category'] = q.target.map(cat)
    stats = pd.read_csv(out/'逐轮逐维指标.csv')
    means = stats.groupby(['model', 'target']).mae_0_6.mean().unstack(0)
    cards = stats[stats.model.eq('selected')].groupby('target')[['mae_0_6','rmse_0_6','r2','grade_accuracy','grade_within_one']].mean()
    cards['baseline_median_mae_0_6'] = means['median']
    cards['mae_improved'] = cards.mae_0_6 < cards.baseline_median_mae_0_6
    cards['negative_r2'] = cards.r2 < 0
    cards['scope'] = 'real_panel_mean_0_6'
    for target in cards.index:
        if not cards.loc[target, 'mae_improved'] or cards.loc[target, 'negative_r2']:
            q.loc[q.target.eq(target), 'limitation'] = '未胜中位数基线或R2为负，谨慎使用'
    gaps = pd.DataFrame({'beer': np.repeat(q.beer.unique(), 2),
                        'target': np.tile(['A_acetaldehyde_unmapped', 'F_acetaldehyde_unmapped'], q.beer.nunique()),
                        'prediction_0_6': np.nan, 'prediction_grade_0_6': np.nan,
                        'observed_raw_mean_0_6': np.nan, 'raw_scale_verified': False,
                        'prediction_kind': 'no_supervision', 'limitation': '新公开原始数据仍无该感官标签'})
    write_csv(pd.concat([q, gaps], ignore_index=True), out/'附件样本真实量表评分长表.csv')
    write_csv(cards.reset_index(), out/'原始量表逐目标使用提示.csv')
    a = q[q.category.isin(['Aroma', 'Taste'])]
    for column, filename in [('prediction_0_6', '附件样本45维连续评分.csv'),
                             ('prediction_grade_0_6', '附件样本45维整数等级.csv')]:
        wide = a.pivot(index='beer', columns='target', values=column)
        assert wide.shape == (250, 45) and wide.notna().all().all()
        write_csv(wide.reset_index(), out/filename)
    raw_g = np.floor(a.observed_raw_mean_0_6+.5).astype(int)
    summary = {'scope': 'Aroma_Taste_45_two_oof_mean', 'mae_0_6': float((a.prediction_0_6-a.observed_raw_mean_0_6).abs().mean()),
               'grade_accuracy': float(a.prediction_grade_0_6.eq(raw_g).mean()),
               'grade_within_one': float((a.prediction_grade_0_6-raw_g).abs().le(1).mean()),
               'scored_beers': 250, 'main_targets': 45, 'all_supervised_targets': 50, 'missing_targets': 2,
               'warning': '等级基于真实量表品评均分；不是逐人整数评分准确率。两轮折外均值的指标不等于逐轮指标均值。'}
    files = ['附件样本真实量表评分长表.csv', '原始量表逐目标使用提示.csv', '附件样本45维连续评分.csv', '附件样本45维整数等级.csv']
    dump_json(out/'交付导出核验.json', {'passed': True, 'summary': summary, 'source_oof_sha256': sha256(out/'各模型原始量表折外预测.csv'),
              'code_sha256': sha256(Path(__file__)), 'artifacts': {n: sha256(out/n) for n in files}})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
