"""复用冻结预测，生成逐目标使用限制；不调参、不改排序、不覆写历史结果。"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from 数据处理.准备数据 import ROOT, dump_json, write_csv, sha256, git_head
from 可视化.论文样式 import configure, save_figure, BLUE, ORANGE

OUT = ROOT/'结果/A题/00_审查修正/逐项修订_v1'


def main():
    if Path(sys.prefix).resolve() != (ROOT/'代码/.conda/envs/mathorcup2026').resolve():
        raise RuntimeError('请使用仓库专属Conda环境')
    if (OUT/'运行记录.json').exists():
        raise FileExistsError('已经完成的修订版本不覆盖')
    paths = [ROOT/'结果/A题/01_感官评分/稳健_v2/各模型折外预测宽表.csv',
             ROOT/'结果/A题/01_感官评分/稳健_v2/逐维验证.csv',
             ROOT/'赛题/A题/附件/4.csv',
             ROOT/'结果/A题/02_化合物风味分析/审查统一_v1/逐维Top3_当前统一交付.csv',
             ROOT/'结果/A题/01_感官评分/相对等级候选_v1/逐目标方案差异.csv']
    wide = pd.read_csv(paths[0], dtype={'beer': str})
    metrics = pd.read_csv(paths[1]).set_index('target')
    truth = pd.read_csv(paths[2], dtype={'beer': str}).set_index('beer', verify_integrity=True)
    original = pd.read_csv(paths[3])
    grades = pd.read_csv(paths[4]).set_index('target')
    rows = []
    for repeat, group in wide.groupby('repeat'):
        predicted = group[group.model.eq('selected')].set_index('beer', verify_integrity=True)
        baseline = group[group.model.eq('median')].set_index('beer', verify_integrity=True).loc[predicted.index]
        assert set(predicted.index) == set(truth.index)
        for target in metrics.index:
            y = truth.loc[predicted.index, target].to_numpy()
            err = predicted[target].to_numpy()-y
            mae = float(np.abs(err).mean())
            base = float(np.abs(baseline[target].to_numpy()-y).mean())
            rows.append(dict(target=target, repeat=int(repeat), n=len(y), mae=mae,
                             baseline_mae=base, gain=base-mae,
                             relative_gain=(base-mae)/base,
                             rmse=float(np.sqrt(np.mean(err**2))),
                             r2=float(1-np.sum(err**2)/np.sum((y-y.mean())**2))))
    by_repeat = pd.DataFrame(rows)
    cards = []
    for target, m in metrics.iterrows():
        r = by_repeat[by_repeat.target.eq(target)].sort_values('repeat')
        np.testing.assert_allclose(r[['mae', 'rmse', 'r2']].mean(), m[['mae', 'rmse', 'r2']].to_numpy(float), atol=1e-12)
        base, mae = float(r.baseline_mae.mean()), float(r.mae.mean())
        positive = int((r.gain > 1e-12).sum())
        flags = []
        if base-mae <= 1e-12:
            flags.append('平均MAE未胜中位数')
        if positive != len(r):
            flags.append('并非每轮均胜中位数')
        if r.r2.mean() <= 0:
            flags.append('平均R2非正')
        label = '；'.join(flags) if flags else '两轮MAE均改善；增益大小及独立验证限制仍须保留'
        cards.append(dict(target=target, category=m['category'], mae=mae, baseline_mae=base,
                          relative_mae_gain=(base-mae)/base, rmse=float(r.rmse.mean()), r2=float(r.r2.mean()),
                          repeats_better_than_median=positive, total_repeats=len(r), independent_beers=len(truth),
                          relative_gain_repeat_1=float(r.iloc[0].relative_gain), relative_gain_repeat_2=float(r.iloc[1].relative_gain),
                          repeat_gain_min=float(r.relative_gain.min()), repeat_gain_max=float(r.relative_gain.max()),
                          prediction_warning=label, has_prediction_warning=bool(flags),
                          relative_grade_disagreement=float(grades.loc[target, 'different_grade_fraction']),
                          raw_scale_verified=False, raw_score_status='unverified',
                          source_model='稳健_v2', future_validation='需要未参与方法开发的独立样本'))
    card = pd.DataFrame(cards)
    q2 = original.merge(card[['target', 'repeats_better_than_median', 'total_repeats', 'prediction_warning',
                             'has_prediction_warning', 'relative_grade_disagreement']], on='target', validate='many_to_one')
    q2['evidence_label_for_paper'] = '按预设统计规则：'+q2.evidence_1000+'；非显著性/因果评级'
    q2['prediction_gain_percent_for_paper'] = 100*q2.q1_relative_mae_reduction
    q2['coefficient_warning'] = '预处理后坐标的条件关联；不得解释为浓度单位效应或加料效果'
    q2['stability_warning'] = '固定家族/超参数的条件重采样；MC区间仅描述模拟频率误差'
    q2['group_warning'] = '全样本描述组只用于描述；训练折联合置换不能分摊给单体'
    q2['q3_use'] = '辅助解释生成画像；不作为因果控制律'
    np.testing.assert_allclose(q2.q1_relative_mae_reduction, q2.target.map(card.set_index('target').relative_mae_gain), atol=1e-12)
    write_csv(by_repeat, OUT/'第一问逐轮复算.csv')
    write_csv(card, OUT/'第一问逐目标使用提示.csv')
    write_csv(q2, OUT/'第二问Top3_附预测限制.csv')
    gaps = pd.DataFrame([{'target': t, 'status': 'no_supervision', 'prediction_z': np.nan,
                          'prediction_0_6': np.nan, 'model_grade_0_6': np.nan,
                          'q2_top3_status': 'not_estimable_without_target_labels'}
                         for t in ['A_acetaldehyde_unmapped', 'F_acetaldehyde_unmapped']])
    write_csv(gaps, OUT/'两项缺监督状态.csv')
    configure()
    plotted = card.merge(original[['target', 'bootstrap_pairwise_jaccard_1000']].drop_duplicates(), on='target', validate='one_to_one')
    fig, ax = plt.subplots(figsize=(8.4, 5.0), layout='constrained')
    for flag, color, marker, label in [(False, BLUE, 'o', '两轮MAE均改善且平均R²为正'), (True, ORANGE, '^', '存在预测使用提示')]:
        d = plotted[plotted.has_prediction_warning.eq(flag)]
        ax.scatter(d.relative_mae_gain*100, d.bootstrap_pairwise_jaccard_1000, c=color, marker=marker,
                   s=45, alpha=.85, edgecolors='white', linewidths=.6, label=label)
    offsets = {'alcohol': (5, 7), 'bitternes': (5, -14), 'clove': (5, 7), 'acetic': (5, 7), 'metallic': (5, -14)}
    for t, offset in offsets.items():
        r = plotted.set_index('target').loc[t]
        ax.annotate(t, (100*r.relative_mae_gain, r.bootstrap_pairwise_jaccard_1000), xytext=offset,
                    textcoords='offset points', fontsize=9)
    ax.axvline(0, color='#909AA4', linestyle='--', linewidth=.8)
    ax.set(xlabel='相对训练中位数基线的 MAE 降低（%，Z尺度）',
           ylabel='1000次重采样的两两 Top-3 Jaccard 均值', ylim=(-.015, 1.02))
    ax.grid(axis='both', alpha=.55)
    ax.legend(loc='upper left', fontsize=9)
    save_figure(fig, OUT/'图表', '预测能力与集合稳定性')
    summary = {'target_cards': len(card), 'candidate_rows': len(q2),
               'targets_with_prediction_warning': int(card.has_prediction_warning.sum()),
               'both_repeats_beat_median': int(card.repeats_better_than_median.eq(2).sum()),
               'mae_not_better_targets': card.loc[card.relative_mae_gain.le(0), 'target'].tolist(),
               'raw_scale_verified': False, 'model_refitted': False, 'top3_changed': False,
               'new_independent_validation_claimed': False}
    dump_json(OUT/'运行记录.json', {'summary': summary, 'git_head': git_head(), 'code_sha256': sha256(Path(__file__)),
                                 'source_hashes': {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths},
                                 'artifacts': {p.relative_to(OUT).as_posix(): sha256(p) for p in OUT.rglob('*') if p.is_file()}})
    print(summary)


if __name__ == '__main__':
    main()
