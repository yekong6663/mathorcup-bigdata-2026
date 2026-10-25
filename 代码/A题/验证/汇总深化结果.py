"""汇总已核验的深化结果、重点化学证据和无标题论文插图。"""
from pathlib import Path
import json
import os
import sys
ROOT=Path(__file__).resolve().parents[3]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'代码/.conda/cache/matplotlib'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from 数据处理.准备数据 import dump_json,write_csv,sha256
from 可视化.论文样式 import configure,save_figure,BLUE,ORANGE,GRAY
import matplotlib.pyplot as plt

SOURCE='https://zenodo.org/records/10653704'
ARTICLE='https://pmc.ncbi.nlm.nih.gov/articles/PMC10966102/'
ETHANOL='https://pubmed.ncbi.nlm.nih.gov/33257785/'

def evidence(row):
    feature=row.feature
    if feature=='ethanol..v.v.':
        return ('独立啤酒实验提供方向支持','2020年研究对比0%与5%乙醇啤酒，报告酒精温热感等感官差异，可支持酒精感相关解释。',ETHANOL,
                '该基质和浓度对比不确定本题系数、不证明其他浓度下线性响应；不能据附件变换值给出添加剂量。')
    if feature=='X4VG':
        return ('名称及作者风味描述相符','作者S1记载丁香、烟熏和酚香，与X4vg目标一致。',SOURCE,
                '作者汇总描述不构成本队的浓度响应实验；不能由此替代clove目标的失败解释。')
    if feature=='X2.acetylfuran':
        return ('作者描述提供宽泛支持','作者S1包含焦香/烧焦描述，可作为麦芽综合风味的候选解释。',SOURCE,
                '综合麦芽属性不等于单一焦香；缺少本题单体干预、浓度和基质证据。')
    if feature=='lactic_acid.mg.L.':
        if row.target=='acetic':
            return ('化学解释存在目标错配','乳酸与酸感有描述联系，但acetic指向乙酸/醋味；本候选更可能反映共同酸化信息，仍是待检验解释。',SOURCE,
                    '不能把乳酸第一名解释为它产生乙酸特征；需结合乙酸和风格信息区分。')
        return ('作者描述与酸感相符','作者S1描述为酸性/酸味，适配acidity或lactic目标。',SOURCE,
                '真实酸感还受pH、缓冲与基质影响；原始研究混合加标不足以识别单独乳酸作用。')
    if feature=='acetic_acid.g.L.':
        return ('作者描述与酸感相符','作者S1的醋味描述支持酸感相关解释。',SOURCE,
                '本题变量含负数，未验证逐列逆变换前不得直接按g/L计算阈值比或调配量。')
    if feature=='acetaldehyde':
        return ('跨风味预测代理待解释','作者S1的青苹果/油漆描述不足以直接证明麦芽、酯类综合或酒精感作用；统计关系可作为发酵共变线索。',SOURCE,
                '不把生化通路或同源研究相关性写成单体因果；分别检查各目标的风格敏感性。')
    if feature=='cis.dihydro.beta.terpineol':
        return ('来源线索，具体风味证据缺口','附件提供酒花来源线索，但作者S1缺少可直接支持该候选的具体风味描述。',SOURCE,
                '同属酒花来源不能证明苦味致因，也不能用相近异构体的描述替代。')
    if feature in ('ethyl_octanoate','ethyl_decanoate'):
        return ('相关组代理与描述冲突','作者S1主要为果香描述；若目标为苦味或CO2感，应优先考虑相关成分组及风格共变，而非直接味觉机理。',SOURCE,
                '联合组入选概率高不能证明单体引起苦味/碳酸感；组大小会影响入选机会。')
    if feature=='ethyl_isovalerate':
        return ('负向代理关系，缺乏直接机理','作者S1主要为果香描述，而该候选对metallic的参考系数为负；只能报告条件负关联。',SOURCE,
                '不据负系数宣称该物质能消除金属味。')
    if feature=='glycerol':
        return ('同源相关证据，单体机理未确认','原始研究报告甘油与酒体感相关；这是同源数据分析，不能作为独立重复验证。',ARTICLE,
                '原作者混合加标涉及多种物质，无法分离甘油效应；其他饮料的黏度结论不能直接移植。')
    raise ValueError(f'重点候选尚未有明确复审记录：{feature}')


def main():
    out=ROOT/'结果/A题/02_化合物风味分析/稳定性深化_v1'
    q1=ROOT/'结果/A题/01_感官评分/质量深化_v1'
    assert json.loads((out/'独立核验.json').read_text(encoding='utf-8'))['passed']
    manifest=json.loads((out/'运行记录.json').read_text(encoding='utf-8'))
    summary=manifest['summary']
    cards=pd.read_csv(out/'逐维Top3千次复审.csv')
    units=pd.read_csv(q1/'化学输入量纲状态.csv').set_index('feature')
    focus=cards[cards.statistical_evidence.eq('较充分')].copy()
    rows=[]
    for row in focus.itertuples():
        level,reason,url,limit=evidence(row)
        u=units.loc[row.feature]
        rows.append({'target':row.target,'feature':row.feature,'frequency_1000':row.frequency_1000,
                     'statistical_evidence_1000':row.evidence_1000,'chemical_evidence_type':level,
                     'reasoning':reason,'limits':limit,'source_url':url,
                     'author_table_row':row.evidence_row,'reported_flavor':row.reported_flavor,
                     'unit_in_metadata':u.unit_in_metadata,'negative_input_cells':int(u.negative_cells),
                     'physical_scale_verified_in_this_review':False})
    chemical=pd.DataFrame(rows)
    write_csv(chemical,out/'重点20项化学证据复审.csv')
    configure()
    shown=focus.sort_values(['frequency_1000','target','feature'])
    fig,ax=plt.subplots(figsize=(11,8),layout='constrained')
    ypos=np.arange(len(shown))
    ax.errorbar(shown.frequency_1000,ypos,xerr=np.vstack([shown.frequency_1000-shown.mc95_low,shown.mc95_high-shown.frequency_1000]),
                fmt='o',color=BLUE,ecolor=BLUE,elinewidth=1.4,capsize=3,markersize=5,label='1000次频率与95%模拟误差区间')
    ax.scatter(shown.bootstrap_top3_frequency,ypos,marker='x',color=ORANGE,s=35,label='原200次频率',zorder=3)
    ax.axvline(.6,color=GRAY,linestyle='--',linewidth=1)
    ax.set_yticks(ypos,[f'{r.target} / {r.feature}' for r in shown.itertuples()],fontsize=8)
    ax.set_xlim(.5,1.02);ax.set_xlabel('条件bootstrap入选频率');ax.grid(axis='x');ax.legend(loc='lower right',fontsize=8)
    save_figure(fig,out/'图表','重点候选模拟误差')
    # 只展示属于多成员组的原参照候选，完整频率表包含所有组。
    related=cards[cards.eligible_members.gt(1)].sort_values(['any_member_frequency','target','feature'])
    fig,ax=plt.subplots(figsize=(11,7),layout='constrained')
    ys=np.arange(len(related))
    ax.hlines(ys,related.frequency_1000,related.any_member_frequency,color='#B7C7D2',linewidth=2)
    ax.scatter(related.frequency_1000,ys,color=BLUE,label='该单体入选',s=28)
    ax.scatter(related.any_member_frequency,ys,color=ORANGE,marker='D',label='组内至少一个成员入选',s=26)
    ax.set_yticks(ys,[f'{r.target} / {r.feature}  (组内{r.eligible_members}项)' for r in related.itertuples()],fontsize=8)
    ax.set_xlim(0,1);ax.set_xlabel('1000次条件bootstrap中的频率');ax.grid(axis='x');ax.legend(loc='lower right',fontsize=8)
    save_figure(fig,out/'图表','单体与相关组稳定性')
    changes=cards[cards.evidence_changed]
    lines=['| 目标 | 化合物字段 | 200次频率 | 1000次频率 | 原分级→敏感性分级 |','|---|---|---:|---:|---|']
    for r in changes.itertuples():
        lines.append(f'| {r.target} | {r.feature} | {r.bootstrap_top3_frequency:.3f} | {r.frequency_1000:.3f} | {r.statistical_evidence}→{r.evidence_1000} |')
    styles=pd.read_csv(q1/'逐风格基线比较.csv')
    weak=styles[styles.scope.eq('Aroma_Taste_45')&styles.mae_difference.ge(0)]
    style_lines=['| 风格 | 啤酒数 | 稳健MAE | 中位数MAE | 相对变化 |','|---|---:|---:|---:|---:|']
    for r in weak.itertuples():style_lines.append(f'| {r.style} | {r.n_beers} | {r.selected_mae:.4f} | {r.median_mae:.4f} | MAE增加{-r.relative_mae_reduction:.2%} |')
    report=f'''# 第一、二问持续改进结果与质量闭环

2026-10-24。此前冻结的1000次条件bootstrap已经执行：复用前200次并追加800次拟合，用时{summary['seconds']:.1f}秒。第一问补充逐风格配对基线比较；第二问补充组层稳定性、模拟误差与重点化学证据。原参考Top-3保持可追溯。

## 1. 改进及验收

| 发现的问题 | 已执行改进 | 验证结论 |
|---|---|---|
| 200次频率在分级阈值附近不稳定 | 同一固定随机序列扩展至1000次；每次重拟合全部预处理 | 前200次索引与Top-3逐值一致；追加第201、501、1000次重新拟合抽查通过 |
| 仅看三类总数会遗漏个体变化 | 同时保存历史分级和1000次敏感性分级 | 总数仍20/47/83，但10条改变分级，完整名单见下表 |
| 预测宏平均掩盖风格弱项 | 22风格分别与同折训练中位数配对比较 | 45维范围18类改善，4类变差；按样本数加权可精确还原总体MAE |
| 相关变量互相替代 | 固定描述组统计至少一成员入选概率，同时报告组大小及训练折联合置换 | 单体与组频率独立复算通过；没有把大组高频当显著性 |
| 元数据单位容易误当矩阵数值单位 | 完整231列数值与单位状态审查 | 175列有负值；本轮未核实逐字段逆变换，不计算浓度阈值比或剂量 |
| 风味词匹配可能夸大机理 | 20项较充分统计候选逐项补充理由、来源类型及反例边界 | 有对应说明，但多数仍缺单体因果实验；不能把描述相符称机制已证实 |

## 2. 第一问：有效范围进一步明确

原模型不重训，45维MAE仍为0.352906，较中位数降低7.55%；全50维38项改善、12项未改善。新增分组检查使用同一啤酒、同一轮划分、同一目标集合的误差相减，再汇总两轮。重复评价不增加独立啤酒数，仍为250款。

{chr(10).join(style_lines)}

![逐风格配对误差](../../结果/A题/01_感官评分/质量深化_v1/图表/逐风格配对误差.png)

图注放正文：Aroma/Taste45维；横轴为稳健流程MAE减中位数MAE，负值表示改善。柱表示两轮平均，点表示各轮；点的跨度不是置信区间。22组中9组不足10款，不能宣称其组内泛化充分；这是同一分布内按风格的诊断，不是未见风格迁移实验。

评分尺度的关键修正：原始研究方法说明按品评者中心化/标准化后汇总，且出席品评者不完全相同。单个全局均值/标准差不足以从现有汇总Z识别原始分数。[原始研究方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC10966102/)

本队可识别性推导：设z=(s−μ)/σ，任取a>0、b，令s′=as+b，μ′=aμ+b，σ′=aσ，则z′=z。原始分数(1,2,3)与(2,3,4)均合法且标准化相同，但均值不同。只有汇总Z和端点[0,6]时一般不能唯一还原。代码已验证这一反例。需要个人原始评分/处理参数及参与记录，或足以识别真实映射的配对数据；随意min-max映射不构成还原。

## 3. 第二问：总数相同，身份仍有变化

{chr(10).join(lines)}

原20项“较充分”在1000次下全部维持该等级；变化发生在“有限”和“探索性/低稳定”之间。150项中的7项模拟误差区间跨0.6，25项跨0.3；最大入选频率变化0.080。上述区间仅表示固定经验数据和模型下有限bootstrap次数的Monte Carlo误差，不是总体重要性或因果概率的置信区间，亦未做多重比较校正。

![重点候选模拟误差](../../结果/A题/02_化合物风味分析/稳定性深化_v1/图表/重点候选模拟误差.png)

图注放正文：展示历史20项统计证据较充分候选。蓝点及线为1000次频率与Wilson模拟误差区间，橙叉为原200次频率；虚线为预先设定0.6分级阈值。固定家族和超参数，未包括重新选模的不确定性。

## 4. 相关组与化学解释的改进

苦味目标中ethyl_octanoate与ethyl_decanoate单体频率分别为0.846、0.726，而其两成员组至少一项入选的频率为0.934。甜味目标对应单体为0.275、0.550，组频率0.644。这支持“同一组信息较常被模型利用”的描述，但不能证明酯类直接产生苦味；风味描述和共同发酵/风格代理仍需分别讨论。

![单体与相关组稳定性](../../结果/A题/02_化合物风味分析/稳定性深化_v1/图表/单体与相关组稳定性.png)

图注放正文：只展示原参照Top-3中属于多成员相关组的候选。组由完整化学数据的|Spearman|≥0.85连通分量定义，属于固定描述分组；各组均列合格成员数，另保存均匀抽3项的组大小参照。组频率天然不低于单体频率，不能将差值称作额外预测收益或统计显著性。折外联合置换的组仍使用各训练折独立定义。

重点20项均新增单独证据记录：[重点化学复审](../../结果/A题/02_化合物风味分析/稳定性深化_v1/重点20项化学证据复审.csv)。X4VG的作者描述与目标相符；acetic中乳酸排名高属于目标错配风险；乙醛预测多种风味时保留共同来源代理解释；metallic的负系数不能写成去除金属味。甘油的同源相关结果不算独立重复实验。原始研究的混合加标也不能分离每种物质的单独作用。[原始研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC10966102/)

另外核实了一项独立啤酒研究：对比0%与5%乙醇条件，观察到酒精温热感及酒体等差异，可为乙醇相关解释提供外部方向依据；不能用它证明本题系数大小、任意浓度响应或其他风格的效果。[独立研究](https://pubmed.ncbi.nlm.nih.gov/33257785/)

## 5. 弱目标保守预测对照已经落地

完成三档权重（0、0.5、1）向训练中位数收缩的受限实验，权重仅在外层训练集内部选择，并通过独立核验。香气/味觉45维MAE从0.352906降至0.342833，相对改善2.85%；50维优于中位数的目标从38项增至44项。但45维RMSE从0.490794增至0.506563，不能称各项性能全面提高。clove和coriander退回中位数，表示放弃不可靠预测，不是学到了准确机制。

当前保留稳健_v2为预测入口和第二问解释参照，保守方案作为MAE优先的候选对照；两条路线的适用条件、逐维退化项、完整核验及复现入口见[保守预测对照与路线取舍](../01_第一问/A题_保守预测对照与路线取舍.md)。不再为同一验证集继续扩大权重搜索。

## 6. 剩余缺口与停止条件

本轮“已有方案执行、频率精度核验、分组误差补报、评分推导修正、重点证据分层”的交付标准已满足。[独立核验](../../结果/A题/02_化合物风味分析/稳定性深化_v1/独立核验.json)可复查全部频率、符号、相关组、分级、随机序列及逐风格误差。

尚未满足的是科学任务的全部条件：原始0–6评分、逐字段物理量纲、两项缺监督感官项、剩余弱预测目标，以及大部分候选的因果机制。不能通过继续增加bootstrap次数解决这些条件。当前不继续提高重采样或调参预算；后续资源优先用于真实元数据/官方口径、独立验证数据及化学实验依据。任何新模型须独立版本、重新完成训练侧选择及外层验证。

所有新图均无内嵌图名，表格保留字段列名，图表名称与说明放正文。代码与缓存继续限定在本仓库专属目录。
'''
    (ROOT/'文档/00_综合规划与审查/A题_第一二问持续改进结果.md').write_text(report,encoding='utf-8')
    dump_json(out/'汇总记录.json',{'code_sha256':sha256(Path(__file__)),'focus_records':len(chemical),
                                 'artifacts':{p.relative_to(out).as_posix():sha256(p) for p in list((out/'图表').iterdir())+[out/'重点20项化学证据复审.csv']}})
    print('深化报告、20条化学复审、两组无标题图已生成。')

if __name__=='__main__':main()
