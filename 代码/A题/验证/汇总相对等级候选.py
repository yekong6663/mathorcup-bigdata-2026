"""生成候选比较说明和无内嵌图名的交叉分布图。"""
from pathlib import Path
import json
import os
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'代码/.conda/cache/matplotlib'))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from 可视化.论文样式 import configure, save_figure


def main():
    out = ROOT/'结果/A题/01_感官评分/相对等级候选_v1'
    record = json.loads((out/'运行记录.json').read_text(encoding='utf-8'))
    assert json.loads((out/'独立核验.json').read_text(encoding='utf-8'))['passed']
    grades = pd.read_csv(out/'候选等级折外结果.csv', dtype={'beer': str})
    grades = grades[grades.status.eq('relative_grade_candidate')]
    pair = grades.pivot(index=['repeat', 'beer', 'target'], columns='scheme', values='model_grade_0_6')
    names = list(record['config']['schemes'])
    cross = pd.crosstab(pair[names[1]], pair[names[0]]).reindex(index=range(7), columns=range(7), fill_value=0)
    assert cross.to_numpy().sum() == 25000
    exported = cross.rename_axis('scheme_B_grade').reset_index()
    exported.columns = ['scheme_B_grade']+[f'scheme_A_grade_{i}' for i in range(7)]
    write_csv(exported, out/'方案等级交叉计数.csv')
    percent = 100*cross.to_numpy()/25000
    configure()
    fig, ax = plt.subplots(figsize=(7, 6), layout='constrained')
    raster = ax.imshow(percent, origin='lower', cmap='Blues', vmin=0)
    ax.set_xticks(range(7)); ax.set_yticks(range(7))
    ax.set_xlabel('方案A：训练分布七等分的相对等级')
    ax.set_ylabel('方案B：两端较少出现的相对等级')
    ax.grid(False)
    for row in range(7):
        for col in range(7):
            value = percent[row, col]
            if value > 0:
                text = f'{value:.1f}%' if value >= .05 else '<0.1%'
                ax.text(col, row, text, ha='center', va='center', fontsize=10,
                        color='white' if value > percent.max()*.55 else '#263742')
    bar = fig.colorbar(raster, ax=ax, shrink=.82)
    bar.set_label('占全部折外目标预测（%）')
    save_figure(fig, out/'图表', '两种相对等级交叉分布')
    sensitivity = pd.read_csv(out/'逐目标阈值敏感性.csv')
    s = sensitivity.groupby('scheme')[['down_change_fraction', 'up_change_fraction']].mean()
    table = '\n'.join(f'| {label} | {s.loc[name, "down_change_fraction"]:.2%} | {s.loc[name, "up_change_fraction"]:.2%} |'
                      for label, name in zip(['A：七等分', 'B：尾端稀少'], names))
    report = f'''# 第一问相对等级候选：比较、验证与采用条件

2026-10-24。已制作两种0—6相对等级候选，**仅供队伍比较，未采用为正式评分，也未恢复原始人工量表**。现有稳健_v2预测入口不变。候选的0/6是相对训练分布的低/高等级，不表示原评分卡中的绝对“无味/极强”。

## 1. 两个候选如何定义

| 方案 | 训练标签分位边界 | 用途与代价 |
|---|---|---|
| A：七等分 | 1/7、2/7、3/7、4/7、5/7、6/7 | 相对位置划分均匀；中等偏低或偏高样本也较容易进入两端档 |
| B：尾端稀少 | 5%、20%、40%、60%、80%、95% | 两端档只对应训练分布较极端区域；中间档区间不等宽 |

每个目标分别确定六个阈值c₁≤…≤c₆，候选等级为g(ẑ)=Σⱼ I(ẑ>cⱼ)。恰等于边界时归较低档。重复阈值保留并披露可能空档，不加抖动强行制造七档。本次1000条外折—目标—方案边界记录未出现重复阈值。

每一外折的阈值只用该外折训练样本的附件Z标签确定，然后应用于已经保存的外折预测。没有使用外层真值选择阈值，也没有按外层成绩挑选方案。另保存全量训练边界供后续候选推理准备，但尚未接入正式预测入口。

## 2. 实际比较结果

250款啤酒、50维、两轮折外预测构成每方案25,000条候选等级。两方案共50,000条有效等级，另有2,000条缺监督状态记录；仍只有250个独立啤酒样本。

两方案的等级分歧率为**{record['summary']['different_grade_fraction_between_schemes']:.2%}**，平均绝对等级差为{record['summary']['mean_absolute_grade_difference_between_schemes']:.3f}档，最大差为1档。这是方案之间的差异，不是错误率、真实等级准确率或改进幅度。无法因两方案较一致就证明原量表已恢复。

![方案交叉分布](../../结果/A题/01_感官评分/相对等级候选_v1/图表/两种相对等级交叉分布.png)

图注写在正文：横纵轴均为模型自定义等级，没有真值轴。单元格为25,000条折外目标预测中的比例；汇总包含重复划分和多个目标，不能当成25,000个独立样本。图内不放图名。

将各方案全部分位边界同步平移±2.5个百分点，保持预测不变，得到以下等级变化比例：

| 方案 | 边界向下移2.5个百分点 | 边界向上移2.5个百分点 |
|---|---:|---:|
{table}

这些比例反映人为等级定义的敏感性；不确定性不只来自回归预测，也来自等级边界。没有原始量表锚点时，不宜将某一固定分级写成唯一正确答案。

## 3. 文件使用规则

- [候选等级折外结果](../../结果/A题/01_感官评分/相对等级候选_v1/候选等级折外结果.csv)：`model_grade_0_6`存相对等级；`prediction_z`保留原预测；`prediction_0_6`仍为空；`raw_scale_verified`始终为false。
- `A_acetaldehyde_unmapped`及`F_acetaldehyde_unmapped`仍为`no_supervision`，没有假等级或用化学乙醛替代标签。
- [逐折分级边界](../../结果/A题/01_感官评分/相对等级候选_v1/逐折分级边界.csv)用于审查训练隔离；[逐目标方案差异](../../结果/A题/01_感官评分/相对等级候选_v1/逐目标方案差异.csv)和[边界敏感性](../../结果/A题/01_感官评分/相对等级候选_v1/逐目标阈值敏感性.csv)保留全部目标。
- [全量候选边界](../../结果/A题/01_感官评分/相对等级候选_v1/全量训练分级边界_未部署.csv)不用于评估本次外折，也不能单独作为原始量表校准器。

## 4. 验证与采用条件

[独立核验](../../结果/A题/01_感官评分/相对等级候选_v1/独立核验.json)通过：重新由源标签计算所有训练侧边界，以严格大于的计数公式复核50,000条等级，核对2,000条缺监督记录、所有Z值、方案差异和边界敏感性，并检验恰等于边界、重复边界和单调性。

核验过程中修正了检查脚本将pandas Series直接传入数组断言导致的兼容性错误；候选数值未因此改动。核验通过表示实现正确，不表示原始0–6评分准确。

建议先明确评分口径再决定是否采用：若要求真实原量表，这两个候选都不能替代真实配对校准；若队伍或官方接受自定义相对分级，可在披露含义、局限和阈值敏感性的前提下选择一种。没有证据将A或B标为“更准确”。第三问若后续采用，只能称相对等级画像，并保留Z画像；不可改写为实测感官评分。

## 5. 第一问当前状态

Z尺度预测、缺失压力、保守对照以及相对等级候选均已实现并核验；真实原量表校准仍缺数据，正式采用何种评分含义仍待决定。这一状态不等于第一问全部完成。
'''
    (ROOT/'文档/01_第一问/A题_第一问相对等级候选比较.md').write_text(report, encoding='utf-8', newline='\n')
    dump_json(out/'报告与图表记录.json', {'code_sha256': sha256(Path(__file__)), 'source_sha256': sha256(out/'候选等级折外结果.csv'),
                                       'artifacts': {p.relative_to(out).as_posix(): sha256(p) for p in list((out/'图表').iterdir())+[out/'方案等级交叉计数.csv']}})
    print(s.to_string())


if __name__ == '__main__':
    main()
