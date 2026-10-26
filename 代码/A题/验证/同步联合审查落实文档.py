"""将已核验结果落实到分问文档与正文；不更改冻结实验数值。"""
from pathlib import Path
import sys,json,re,os
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv
from 可视化.论文样式 import configure,save_figure,COLORS
import matplotlib.pyplot as plt

def write(p,s):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(s.rstrip()+'\n',encoding='utf8',newline='\n')

def main():
    out=ROOT/'结果/A题/00_审查修正/联合审查落实_v2'
    assert json.loads((out/'独立核验.json').read_text(encoding='utf8'))['passed']
    one=pd.read_csv(out/'第一问/缺失汇总.csv');three=pd.read_csv(out/'第三问/双评估器汇总.csv')
    detail=pd.read_csv(out/'第三问/冻结候选双评估器.csv',dtype={'beer':str})
    checks=pd.read_csv(out/'第三问/五类缺陷物理覆盖.csv',dtype={'beer':str})
    errors=pd.read_csv(out/'第三问/评估器留出误差.csv')
    metric=errors.groupby('model').apply(lambda g:pd.Series({'mae45':np.average(g.mae45,weights=g.n),'five_mae':np.average(g.five_defect_mae,weights=g.n)}),include_groups=False)
    write_csv(metric.reset_index(),out/'第三问/评估器误差汇总.csv')
    mapping=pd.read_csv(out/'第一问/当前目标字段映射.csv').rename(columns={'delivery_column':'delivery_target_value'})
    mapping['delivery_value_column']=np.where(mapping.supervised,'prediction_0_6','')
    old=pd.read_csv(ROOT/'结果/A题/00_数据审计/目标字段映射.csv')
    mapping=mapping.merge(old[['target_column','summary_cell','source_formula','category']],left_on='target',right_on='target_column',how='left',validate='1:1').drop(columns='target_column')
    for f in ['delivery_file','delivery_value_column','delivery_target_value']:mapping[f]=mapping[f].fillna('')
    delivery=ROOT/'结果/A题/01_感官评分/原始量表_v1/附件样本真实量表评分长表.csv'
    delivered=pd.read_csv(delivery)
    assert 'prediction_0_6' in delivered.columns and set(mapping.loc[mapping.supervised,'delivery_target_value'])<=set(delivered.target)
    write_csv(mapping,out/'第一问/当前目标字段交付合同.csv')
    held=detail[detail.scope.eq('heldout')&detail.method.eq('equal_cost_qp')]
    policy=[]
    for (run,beer),g in detail.groupby(['run','beer']):
        for method,gg in g.groupby('method'):
            pp=checks[checks.run.eq(run)&checks.beer.eq(beer)&checks.method.eq(method)]
            statuses=gg.set_index('evaluator').all_five_pass
            policy.append(dict(run=run,beer=beer,scope=gg.scope.iloc[0],method=method,
                pls_prediction_status='pass' if statuses['PLS_optimizer'] else 'fail',
                ridge_prediction_status='pass' if statuses['Ridge1000'] else 'fail',
                known_physical_classes=int(pp.physical_status.eq('conditional_pass').sum()),
                unknown_physical_classes=int(pp.physical_status.eq('unknown').sum()),
                physical_complete=False,support_pass=bool(pp.support_pass.all()),
                source_missing_fields=gg.source_missing_fields.iloc[0],
                use_status='statistical_candidate_requires_physical_and_sensory_validation'))
    write_csv(pd.DataFrame(policy),out/'第三问/候选分层验收合同.csv')
    configure();figdir=out/'图像'
    # 点与形状双编码；均值不配伪置信区间。
    fig,ax=plt.subplots(figsize=(7.0,3.5));xx=np.arange(4)
    mechanisms=[('low_tail',.1),('low_tail',.2),('correlated_block',.1),('correlated_block',.2)]
    for suffix,label,color,marker in [('', '结构化缺失',COLORS['warning'],'o'),('_matched_random','等缺失量随机对照',COLORS['primary'],'s')]:
        vals=[one[one.mechanism.eq(m+suffix)&one.rate.eq(r)].mae.iloc[0] for m,r in mechanisms]
        ax.plot(xx,vals,marker=marker,color=color,label=label,linestyle='none')
    ax.axhline(one.iloc[0].clean_mae,color=COLORS['secondary'],linestyle='--',label='原输入 PLS')
    ax.axhline(one.iloc[0].median_mae,color=COLORS['accent'],linestyle=':',label='训练侧中位数')
    ax.set_xticks(xx,['低值 q=0.10','低值 q=0.20','相关块 24列','相关块 47列']);ax.set_ylabel('45维原量表 MAE / 分');ax.grid(axis='y');ax.legend(ncol=2,loc='upper left');ax.set_ylim(.44,.55)
    fig.tight_layout();save_figure(fig,figdir,'第一问结构化缺失对照')
    fig,ax=plt.subplots(figsize=(7.0,3.5));names=['dms','X4vg','diacetyl','t2n','stale_hops'];labels=['DMS','4VG','双乙酰','t2n','陈旧酒花']
    for ev,color,marker,off in [('PLS_optimizer',COLORS['primary'],'o',-.07),('Ridge1000',COLORS['warning'],'s',.07)]:
        g=held[held.evaluator.eq(ev)];v=g[['delta_'+n for n in names]].mean().to_numpy()
        ax.scatter(np.arange(5)+off,v,color=color,marker=marker,label='约束用 PLS' if ev.startswith('PLS') else '额外 Ridge',s=44)
    ax.axhline(0,color=COLORS['baseline'],linewidth=.9,linestyle='--');ax.set_xticks(np.arange(5),labels);ax.set_ylabel('候选相对填补源谱的平均预测变化 / 分');ax.grid(axis='y');ax.legend(ncol=2);fig.tight_layout();save_figure(fig,figdir,'第三问冻结候选预测器分歧')
    if '--figures-only' in sys.argv:return
    q1doc=ROOT/'文档/01_第一问/A题_结构化缺失与尾部诊断.md'
    q3doc=ROOT/'文档/03_第三问/A题_冻结候选双评估器与物理覆盖.md'
    rows=[]
    for m,r in mechanisms:
        g=one[one.mechanism.eq(m)&one.rate.eq(r)].iloc[0];c=one[one.mechanism.eq(m+'_matched_random')&one.rate.eq(r)].iloc[0]
        rows.append(f'| {m} | {r:.2f} | {g.actual_mask_rate:.2%} | {g.mae:.6f} | {c.mae:.6f} | {g.mae-c.mae:+.6f} |')
    q1text='''# 第一问：原量表结构化缺失与尾部诊断

日期：2026-10-26。对应U06、U08、U09。仅补诊断，不替换原模型，不将旧Z结果移作原量表结果。

## 方法与隔离

复用原两轮五折及每个外折内层已选配置，在外折训练集重拟合；清洁输入预测与原折外表逐值一致（容差10⁻⁸）。监督仍为真实0–6记录均分，50维训练、45维主评价。中位数基线仅由对应训练集计算。

1. 低值缺失：按每字段训练分位q=0.10/0.20，将验证集中不高于该阈值的已观测值遮蔽。保留原缺失，阈值不读验证标签。由于并列值，实际遮蔽比例可大于q，不能称10%/20%随机缺失。
2. 相关块缺失：由训练侧绝对Spearman相关均值最大的字段作锚，按与锚相关强度选24/47列，并对验证集整列遮蔽。该块是统计构造，不能冒称已核实的仪器批次。
3. 低值对照按每列遮蔽数匹配随机位置；整列块对照按总遮蔽量匹配随机单元。每情景三个固定种子，不据结果挑选。整列缺失若仍逐列匹配会完全复制掩码，v1发现此退化后已在v2修正；v1留作诊断设计记录。
4. 每个外折含1个原输入与16个压力情景，共170组、8500条样本预测；同一啤酒的重复情景不是独立样本。

## 结果

| 机制 | 分位/选列比例参数 | 实际遮蔽比例 | 结构缺失MAE | 随机对照MAE | 两者差值/分 |
|---|---:|---:|---:|---:|---:|
'''+ '\n'.join(rows)+'''

原输入PLS MAE=0.456458，中位数=0.516755。低值q=0.20时PLS为0.523288，已略劣于中位数；缺失机制会改变方法相对优势。相关块结果较好仅适用于本训练侧相关块，不能推广到任意字段或仪器损坏；它可能反映块外代理信息及变量冗余。

![结构化缺失对照](../../结果/A题/00_审查修正/联合审查落实_v2/图像/第一问结构化缺失对照.png)

图注：原量表45维宏MAE，随机对照平均三个种子；折间相关，未画总体置信区间。无图内标题。

## 尾部及目标覆盖

保存7×7等级混淆计数（22500个评价单元）和45个目标的尾部诊断。4/5/6级命中率仍为17.2101%/0.6329%/11.1111%，没有新增尾部模型，不能声称性能已改善。552/158/18个评价单元分别对应276/79/9个不同啤酒×目标组合，涉及135/51/5款啤酒，类别间可重叠。

当前交付合同含50个有监督目标及2个乙醛缺口，共52行；45为主评价，30为A/F前缀子集，其余为扩展范围。合同明确长表的target取值与prediction_0_6列，不把目标名称误写成长表列名。历史目标映射保留原状态；评分卡公式定位仅追溯定义，不将缓存值当标签。两项缺口没有从浓度或分位数伪造。

文件：[当前目标字段交付合同](../../结果/A题/00_审查修正/联合审查落实_v2/第一问/当前目标字段交付合同.csv)、[压力汇总](../../结果/A题/00_审查修正/联合审查落实_v2/第一问/缺失汇总.csv)、[混淆计数](../../结果/A题/00_审查修正/联合审查落实_v2/第一问/等级混淆计数.csv)、[逐目标尾部](../../结果/A题/00_审查修正/联合审查落实_v2/第一问/逐目标尾部诊断.csv)。

## 使用边界与改进

当前已补齐机制诊断，未解决两项监督缺口与高等级预测短板。后续若加缺失指示规则、序数模型或训练增强，应重新按训练侧选择和外层评价，不能根据本次验证结果给每个样本择优换模型。新增诊断是开发后内部敏感性分析，不是新独立测试。
'''
    write(q1doc,q1text)
    tbl=[]
    for r in three[three.scope.eq('heldout')].itertuples():
        tbl.append(f'| {r.method} | {r.evaluator} | {r.all_five_pass}/{r.n} | {r.max_increase:.6f} | {r.delta_stale_hops:+.6f} |')
    q3text=rf'''# 第三问：冻结候选双评估器诊断与物理覆盖

日期：2026-10-26。落实U12、U17、U20。继续使用前文的同折预处理、原量表目标与λ=1候选；没有改变候选或重新选优。

## 问题—方法—验证

现有五项非增约束由PLS本身构造，PLS通过不能证明候选对其他合理预测器稳健。新增Ridge(α=1000)评估器，采用训练侧中位数、缺失指示、1%/99%截断、常数过滤及标准化，同折仅用训练啤酒与真实50维均分拟合。α预先固定为诊断规格，不根据候选通过率调参；与第二问旧Z Ridge虽然同名，但响应尺度和拟合样本不同，不能混用。

比较原锁定路径与已冻结等代价QP，均相对同一个**填补后源谱**计算

$$\Delta_{{hk}}^{{(m)}}=\operatorname{{clip}}(f_{{h}}^{{(m)}}(x'),0,6)_k-\operatorname{{clip}}(f_{{h}}^{{(m)}}(x_0),0,6)_k.$$

五项均≤10⁻⁷才判该评估器通过。六个留出划分共22个来源评价单元；另11款全量展示分开报告。两模型共享训练数据，因此是未参与优化的额外评估，**不是独立外部验证或真实因果检验**。

## 实测结果

| 冻结方法 | 评估器 | 五项均不升 | 任一来源最大预测上升/分 | 陈旧酒花平均变化/分 |
|---|---|---:|---:|---:|
'''+ '\n'.join(tbl)+f'''

等代价QP仍保持原优化器22/22通过，但Ridge仅3/22；原锁定路径在Ridge为0/22。不能把3/22写成真实成功率，也不能以Ridge否定PLS约束的数学正确性；它揭示的是跨预测器稳健性尚未建立。最大上升约0.0363分，幅度小于典型预测误差，不能解释为可感知的真实恶化。

作为评估器可信度背景，在第三问真实留出样本上按样本数加权的45维MAE，PLS为{metric.loc['PLS_optimizer','mae45']:.6f}、Ridge为{metric.loc['Ridge1000','mae45']:.6f}；五缺陷MAE分别为{metric.loc['PLS_optimizer','five_mae']:.6f}、{metric.loc['Ridge1000','five_mae']:.6f}。两者预测能力相近；这些指标仍非候选真值误差。

![双评估器分歧](../../结果/A题/00_审查修正/联合审查落实_v2/图像/第三问冻结候选预测器分歧.png)

图注：22个来源评价单元的平均预测变化；平均数不代替逐款五项联合判定，完整逐款记录见CSV。

## 五类物理缺陷与支持域分列

| 缺陷 | 字段或映射 | 本轮可认定内容 | 剩余限制 |
|---|---|---|---|
| DMS | DMS | 源点映射核实且两阈值可用时，冻结字段支持条件性超阈非恶化 | 未核实源点不能判通过；固定阈值不覆盖基质变化 |
| 4VG | X4VG | 同上，具体适用数量随源点变化 | 不能将部分可用外推为全覆盖 |
| 双乙酰 | X2.3.butanedione | 坐标冻结；预测检查另列 | 本轮未补齐适用量纲与阈值合同，物理状态unknown |
| trans-2-nonenal | X.E..2.nonenal | 坐标冻结；预测检查另列 | 同上，不把冻结直接改写为全物理通过 |
| 陈旧酒花 | 未建立唯一物理映射 | 有stale_hops预测目标 | 无核实物理公式，unknown |

330行覆盖表=33个来源（含全量展示）×2种冻结候选×5类缺陷。每条候选另列PLS、Ridge、物理已知/未知、支持域及源缺失字段；支持分数已重新计算。已知两阈值情景不是全部物理缺陷证据，所有候选physical_complete仍为false。派生字段冻结也不证明未知组分恒等式。

[逐候选分层合同](../../结果/A题/00_审查修正/联合审查落实_v2/第三问/候选分层验收合同.csv)、[双评估器明细](../../结果/A题/00_审查修正/联合审查落实_v2/第三问/冻结候选双评估器.csv)、[五类物理覆盖](../../结果/A题/00_审查修正/联合审查落实_v2/第三问/五类缺陷物理覆盖.csv)。

## 当前交付与下一步

保留57.4384%→65.5318%的等代价优化收益及19/22改善；同时加入预测器依赖这一反证。旧11款全量谱仍为旧冻结基线，新QP全量候选为后续版本，二者不得混称同一文件。本次不依据Ridge再筛一次候选，避免检查后择优。

多模型联合非增约束现在有明确动机，但应作为新版本实验而非偷偷替换主结果。至少比较相同可行区域内PLS单模型与PLS+Ridge、固定代价、零迁移比例及第三评估器；仍不能替代物理数据和真实品评。当前完成的是风险定位与证据补强，不是已解决跨模型或真实干预可行性。
'''
    write(q3doc,q3text)
    paper=ROOT/'文档/04_写作与图表/论文正文_三问整合稿_v0.2.md';s=paper.read_text(encoding='utf8')
    changes=[]
    def replace(old,new):
        nonlocal s
        assert old in s,old[:70]
        s=s.replace(old,new);changes.append({'before':old,'after':new})
    replace('2026-10-26第二轮复审','2026-10-26联合审查落实版')
    replace('零值、负值与缺失处不可做逆运算，不参与判定。','本次审计没有覆盖其他配对域。数学上，已知x=log10(c)且c>0时，任意有限x（含零与负数）均可按c=10^x反变换；x=0对应c=1，x<0对应0<c<1。不能自动反变换的原因是字段映射或零编码语义未核实，而非指数函数在负数处无定义。缺失值无确定逆值；校准浓度为零也不能直接取实数对数。')
    replace('| 5.csv vs 4.csv 实算 | 361 | 4.52×10⁻² | **5.55×10⁻¹⁷** | Spearman |','| 5.csv vs 4.csv 已匹配子集实算 | 361 | 4.52×10⁻² | **5.55×10⁻¹⁷** | 子集支持Spearman，全矩阵未完整验证 |')
    replace('**结论**：2.csv 与 5.csv 均为 Spearman 秩相关，','**结论**：2.csv全体可比列对支持Spearman秩相关；5.csv仅361个已匹配列对支持同一口径，不能据此声称其完整50×50矩阵已逐项验证。对于2.csv，')
    replace('| 问题二：共表达图 + 每维 Top-3 + 稳定性与化学合理性 | 完成（含边界） |','| 问题二：共表达图 + 每维 Top-3 + 稳定性与化学合理性 | 50维候选已交付，题意部分覆盖 |')
    replace('| 提交规范：中文、匿名、正文≤30 页、附录不限 | 待排版 | 见附录A、附录B |','| 提交规范：中文、匿名、正文≤30 页、附录不限 | 待正式排版与PDF验收 | 当前附录为研究交付约定，尚无已验收提交包 |')
    replace('追加同折PLS耦合约束优化：','将同折PLS在源点所属截断分段内的仿射响应写为五项预测非增线性约束，与风格距离及标准化扰动代价联合求解：')
    replace('本文的主要增量是将标签身份核查、统计预测和物理证据分项连接，保留负结果、未知条件与逐候选复算记录；不将PCA、PLS或网格搜索包装为原创算法。','本文的任务适配增量是将已建原量表预测器的局部仿射响应嵌入迁移约束，并用同区域消融与等代价比较区分约束收益和增加扰动的收益。额外Ridge评估器对等代价候选仅3/22通过五项非增，说明模型依赖仍存在；不将模型内通过推广为真实物理可行。')
    # 表6-2仅替换百分比，保留参考Top-3系数排序。
    freq=pd.read_csv(ROOT/'结果/A题/02_化合物风味分析/稳定性深化_v1/逐维Top3千次复审.csv')
    start=s.index('**表 6-2');end=s.index('## 6.3',start);part=s[start:end]
    for target in ['acidity','X4vg','bitternes','alcohol','dms']:
        line=next(line for line in part.splitlines() if line.startswith('| '+target+' |'))
        vals=iter(freq[freq.target.eq(target)].sort_values('rank').frequency_1000.tolist())
        newline=re.sub(r'\d+\.\d+%',lambda _:f'{next(vals):.1%}',line)
        part=part.replace(line,newline)
    part=part.replace('200次历史频率；当前1000次汇总见6.3','当前1000次频率；按参考系数排序，频率不代表名次')
    s=s[:start]+part+s[end:]
    begin=s.index('即 61% 的候选');end=s.index('**反例必须保留**',begin)
    s=s[:begin]+'''即约61%的候选无当前直接描述支持，这不是候选错误率。来源类别一致率和OAV命中率列入后续工作，不在本稿充作已计算结果；实施前须核实类别映射、浓度单位、阈值适用域及分母。\n\n'''+s[end:]
    addition='''
补充结构化缺失后，训练侧低值分位q=0.10/0.20遮蔽的MAE为0.501145/0.523288，按每列遮蔽数匹配的随机对照为0.479296/0.500693。并列值使实际遮蔽比例为18.75%/25.86%，不能称10%/20%随机缺失；q=0.20时已略差于中位数基线0.516755。训练侧相关块24/47列缺失的MAE为0.457835/0.460826，仅代表这一统计构造块，不能推广到任意仪器失败。该结果补齐缺失机制诊断，未改善尾部精确评分。完整掩码、混淆矩阵及52行目标交付合同见[第一问结构化缺失与尾部诊断](../01_第一问/A题_结构化缺失与尾部诊断.md)。

'''
    s=s.replace('## 5.4 附件交付与第三问接口',addition+'## 5.4 附件交付与第三问接口')
    supplement=f'''
## 7.10 未参与优化的评估器及分层验收

冻结λ=1候选后，在相同训练折重新拟合原量表Ridge(α=1000)，评估候选相对同一填补源谱的五项预测变化，不调参、不重选候选。PLS对等代价候选22/22通过；Ridge仅3/22通过，原锁定路径在Ridge为0/22。Ridge下最大单项上升0.036291分、陈旧酒花平均上升0.002993分；两模型在真实留出数据的45维MAE分别为{metric.loc['PLS_optimizer','mae45']:.6f}和{metric.loc['Ridge1000','mae45']:.6f}。这一分歧揭示预测器依赖，不是实测恶化或干预成功率，微小预测变化也不能直接认定可感知。

逐候选另列五类物理覆盖、已知阈值、PLS/Ridge预测、支持域及源缺失字段；DMS/4VG仅在可核实源点与固定阈值下条件性判定，其余物理关系保留unknown。所有候选完整物理状态仍为未核实。两模型共享训练数据，该诊断不是独立外部验证。模型及逐款结果见[冻结候选双评估器与物理覆盖](../03_第三问/A题_冻结候选双评估器与物理覆盖.md)。

'''
    s=s.replace('# 8 模型评价与优先改进',supplement+'# 8 模型评价与优先改进')
    s=s.replace('高等级命中弱；新增稳健模型须重新嵌套比较','低值结构缺失可使MAE劣于中位数；高等级命中弱；新增模型须重新嵌套比较')
    s=s.replace('约束通过是模型内性质；潜空间收益非实测风格转化；未知物理条件不改写为通过','PLS通过22/22而Ridge仅3/22，存在模型依赖；潜空间收益非实测转化；未知物理条件不改写为通过')
    s=s.replace('仍有逐源负例与缺失敏感性。三问形成','仍有逐源负例与缺失敏感性，额外Ridge仅3/22满足五项非增。三问形成')
    s=s.replace('本题提供一套商用啤酒的实测数据','相关原研究见[1]。本题提供一套商用啤酒的实测数据')
    s=s.replace('原作者公开的v4数据新增','原作者公开的v4数据[2]新增')
    s=s.replace('PLS在训练侧迭代提取','PLS实现依据[3]，Ridge实现依据[4]。PLS在训练侧迭代提取')
    s=s.replace('我们另对原作者公开的三组混合配方加标对照记录','我们另对原作者公开的三组混合配方加标对照记录[1,5]')
    s=s.replace('QP解后仍沿源点到解检查','数值求解采用SLSQP[6]。QP解后仍沿源点到解检查')
    refs='''# 参考文献

[1] SCHREURS M, PIAMPONGSANT S, RONCORONI M, et al. Predicting and improving complex beer flavor through machine learning[J]. Nature Communications, 2024, 15: 2368. DOI: [10.1038/s41467-024-46346-0](https://doi.org/10.1038/s41467-024-46346-0).

[2] SCHREURS M, PIAMPONGSANT S, RONCORONI M, et al. Data from: Predicting and improving complex beer flavor through machine learning: v4[DS/OL]. Zenodo, 2026-10-24[2026-10-26]. DOI: [10.5281/zenodo.23624915](https://zenodo.org/records/23624915).

[3] SCIKIT-LEARN DEVELOPERS. PLSRegression[EB/OL]. [2026-10-26]. https://scikit-learn.org/stable/modules/generated/sklearn.cross_decomposition.PLSRegression.html.

[4] SCIKIT-LEARN DEVELOPERS. Ridge[EB/OL]. [2026-10-26]. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html.

[5] SCHREURS M, PIAMPONGSANT S, RONCORONI M, et al. Data from: Predicting and improving complex beer flavor through machine learning: v3[DS/OL]. Zenodo, 2024-01-15[2026-10-26]. DOI: [10.5281/zenodo.10653704](https://zenodo.org/records/10653704).

[6] SCIPY DEVELOPERS. minimize(method='SLSQP')[EB/OL]. [2026-10-26]. https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html.

注：数据集发布日期按版本页记录；[2]是2026年数据更新，不将原论文年份改成2026。在线API文档用于方法说明，实际复现以仓库环境版本为准。补充文献仍须随最终论述逐条核对，不能以网站当前版本替换实验依赖。

# 支撑材料整理入口
'''
    s=s.replace('# 支撑材料与参考文献整理入口',refs.rstrip())
    s=s.replace('以下为可追溯的本地证据入口，正式文末参考文献仍需依据原作者资料补齐作者、题名、版本与访问日期，不能把本清单当完整著录表。','以下为本地研究证据导航，与上列参考文献分开。正式排版时应移入支撑材料，不将本地链接当期刊文献。')
    s=s.replace('物理约束缺口与正式参考文献、排版尚未闭合','物理约束缺口与正式排版尚未闭合，已补首批六条编号引用')
    s=s.replace('文献正式著录与最终排版','其他背景文献补充与最终排版')
    write(paper,s)
    draft=ROOT/'建议——Deepseek/07_论文正文初稿v0.1.md'
    def move_link(m):
        dest=m[1]
        if dest.startswith(('http','#')):return m[0]
        return ']('+Path(os.path.relpath((paper.parent/dest).resolve(),draft.parent)).as_posix()+')'
    write(draft,re.sub(r'\]\(([^)]+)\)',move_link,s))
    write_csv(freq[freq.target.isin(['acidity','X4vg','bitternes','alcohol','dms'])][['target','rank','feature','frequency_1000']],out/'第二问正文千次频率.csv')
    dump_json(out/'正文修改对照.json',changes)
    print('分问报告、两幅无标题图、当前交付合同、正文与活动稿已同步。')

if __name__=='__main__':main()
