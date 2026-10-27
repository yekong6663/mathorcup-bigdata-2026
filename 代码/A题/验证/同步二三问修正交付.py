"""同步当前入口、论文增补和阶段状态；冻结历史报告正文。"""
from pathlib import Path
import sys,json,re,os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256


def banner(path,text):
    p=ROOT/path;s=p.read_text(encoding='utf8')
    if text not in s:
        first,rest=s.split('\n',1);p.write_text(first+'\n\n'+text+'\n'+rest,encoding='utf8')


def main():
    q2='结果/A题/02_化合物风味分析/稳定筛选修正_v1';q3='结果/A题/03_生成迁移/双模型约束_v1'
    r2='文档/02_第二问/A题_Top3稳定性改进与化学证据修正结果.md';r3='文档/03_第三问/A题_双模型约束迁移与物理条件核查结果.md'
    banner('文档/02_第二问/README.md','- **2026-10-27：[Top-3对照与逐条化学证据修正](A题_Top3稳定性改进与化学证据修正结果.md)**：内层汇总未改善稳定性，不替换原排名；交付28项频率核心与替补、150条证据修订，91条直接描述缺口未伪称解决。')
    banner('文档/03_第三问/README.md','- **2026-10-27：[双模型约束迁移与物理核查](A题_双模型约束迁移与物理条件核查结果.md)**：同预算PLS/Ridge1000均22/22非增，潜目标下降65.99%；未参与优化Ridge100仅6/22，完整物理可行仍未知。下列报告保留历史口径。')
    banner('文档/03_第三问/A题_原量表画像与保守迁移结果.md','> **2026-10-27最新修正：[双模型约束迁移与物理核查](A题_双模型约束迁移与物理条件核查结果.md)**。原PLS候选在Ridge1000仅3/22通过；联合约束后两模型均22/22，距离下降65.99%。额外Ridge100仍6/22，物理缺口未闭合。本页下文是原量表与迁移v1的冻结基线。')
    banner('文档/README.md','**第二、三问最新修正（2026-10-27）**：[Top-3与化学证据修正](02_第二问/A题_Top3稳定性改进与化学证据修正结果.md)；[双模型约束迁移](03_第三问/A题_双模型约束迁移与物理条件核查结果.md)。第二问新筛选未通过采纳门槛，保留原排名并附核心/替补；第三问联合约束两模型22/22通过、距离下降65.99%，额外模型仅6/22，尚非可实施配方。')
    p=ROOT/'文档/README.md';s=p.read_text(encoding='utf8');s=s.replace('../结果/A题/02_化合物风味分析/因果证据补强_v2/第二问Top3_含因果证据边界.csv','../'+q2+'/旧150条修订对照_不改排名.csv');p.write_text(s,encoding='utf8')
    p=ROOT/'文档/04_写作与图表/论文正文_三问整合稿_v0.2.md';s=p.read_text(encoding='utf8')
    s=s.replace('2026-10-27第一问缺失与尾部改进版','2026-10-27三问修正与双模型约束版')
    s=s.replace('已补首批六条编号引用','已补编号引用及原始研究背景')
    a='因此不将关联或预测敏感性转为因果控制规则。'
    b='因此不将关联或预测敏感性转为因果控制规则。新增两层bootstrap汇总未达到预设稳定性改进门槛，保留原排名并附28项频率核心与替补；旧150条仅26条描述词相符，91条直接描述缺口仍未闭合。'
    if b not in s:s=s.replace(a,b,1)
    a='本文的任务适配增量是将已建原量表预测器的局部仿射响应嵌入迁移约束，并用同区域消融与等代价比较区分约束收益和增加扰动的收益。额外Ridge评估器对等代价候选仅3/22通过五项非增，说明模型依赖仍存在；不将模型内通过推广为真实物理可行。'
    b='针对原PLS等代价候选在Ridge1000下仅3/22通过的问题，进一步在共同仿射区域内叠加两模型五项约束，并直接加入逐源代价预算。联合约束后，两模型均22/22通过且全部非零迁移，平均潜目标下降65.99%；同区域同预算仅PLS对照为66.31%，表明模型一致性付出了0.325个百分点的距离收益。未参与优化的Ridge100仍仅6/22通过。该任务适配改进实现有限预测器集合内的一致约束，不代表完整物理可行或真实感官干预成功。'
    s=s.replace(a,b)
    sec2=r'''## 6.7 Top-3筛选改进试验与证据修订

为检验汇总能否改善精确三项组合，固定旧Z/Ridge配置，取原1000次bootstrap中的前200次作共同外层；每个外层内再重采样25次并重拟合预处理和模型。预设主方法按入选频率排序，频率并列用平均绝对系数，再用字段索引打破并列；另比较平均绝对系数排序。每次只使用相应训练样本选字段，以选中三字段拟合Ridge(α=10)并在相同袋外样本评分。

| 相同200次外层方案 | 两两平均Jaccard | 三字段袋外旧Z宏平均MAE |
|---|---:|---:|
| 原单次系数排序 | 0.188241 | 0.409941 |
| 内层频率汇总，预设主方法 | 0.185855 | 0.411330 |
| 内层平均绝对系数，比较方法 | 0.190979 | 0.406136 |

预设门槛为Jaccard增加至少0.02、MAE比值不超过1.05。主方法未通过，因此保留原150条排名；不把不同重复数的0.188241与原1000次0.190774相减当作效果改进。原1000次中频率≥0.60的28项目标—成分关系涉及21维，仅1维有3个核心；其余维度保留题目要求的Top-3并列出不稳定成员与替补。0.60是描述线，不是显著性或错误发现率保证，替补集合也不是置信集合。

化学分层保留原150条分母。旧91条中1条补充芫荽原料背景[7]、2条注明碳酸味觉证据不能支持麦芽面包香[9]，其余88条仍无该目标直接描述支持；这些补注没有关闭原91条的直接证据缺口。甘油酒体研究受葡萄酒基质限制[8]，乙醇啤酒感官研究需区分鼻前与口腔过程[10]；二者都不能自动证明余味方向。26条描述相符仍非26条单体因果已证实。新候选仅比较展示，不通过更换名单隐去旧缺口。详见[配对试验、逐条证据与核验](../02_第二问/A题_Top3稳定性改进与化学证据修正结果.md)。

'''
    if '## 6.7 Top-3筛选改进试验与证据修订' not in s:s=s.replace('# 7 第三问：',sec2+'# 7 第三问：',1)
    sec3=r'''## 7.11 同预算的PLS/Ridge联合约束迁移

第7.10节的Ridge1000分歧促使我们将其加入优化，原诊断仍保留。令(v=u-u_0)、(C(v)=|v|_2^2/p)，沿用第7.4节潜目标距离(D(v))，(C_{0i})为同源旧锁定路径λ=1代价。在两预测器共同的源点截断分段内，(f_m(u_0+v)-f_m(u_0)=B_m v)。求解

[
min_v D(v)+C(v),qquad
B_{mathrm{PLS}}[mathcal D,:]vle0,quad B_{mathrm{Ridge1000}}[mathcal D,:]vle0,quad
C(v)le C_{0i},quad ell-u_0le vle h-u_0,quad v_{mathcal L}=0.
]

其中(mathcal D)为五项预测缺陷，(mathcal L)为原九个锁定字段。共同边界保证仿射响应适用；约束的是原始预测，单调截断至0–6后非增仍成立。支持域按预设线段步长检查，使用训练侧(D+C)选点；求解失败回退零位移并单独报告。训练/留出划分、源谱、生成器及预算不变，另设同区域同预算仅PLS约束对照。

| 22个留出源点—划分单位 | 平均潜目标下降 | 平均代价 | PLS通过 | Ridge1000通过 | 未参与优化Ridge100通过 |
|---|---:|---:|---:|---:|---:|
| 原PLS等代价 | 65.5318% | 0.036275 | 22/22 | 3/22 | 2/22 |
| 同区域/预算，仅PLS | 66.3143% | 0.036275 | 22/22 | 4/22 | 0/22 |
| 同区域/预算，联合约束 | 65.9893% | 0.036275 | 22/22 | 22/22 | 6/22 |

22个联合候选全部非零，避免通过不迁移获得平凡的全部通过。相对原PLS等代价平均改善0.4575个百分点；相对公平的仅PLS对照，增加Ridge约束损失0.3250个百分点，换得指定两模型的约束一致性。该对照区分了直接预算优化收益与联合约束代价。66次求解均通过可行性复算；预测探针误差低于(1.5	imes10^{-12})，凸目标对偶差距上界低于(4	imes10^{-11})。

Ridge1000现在参与优化，22/22是模型内可行性，不能再称独立评估成功。固定Ridge100仅诊断而不选点，仍仅6/22通过，最大预测上升0.07473分，模型依赖未消除。在同一真实留出45维，PLS/Ridge1000/Ridge100的MAE为0.466779/0.470712/0.476307。22个重复评价单位来自11款啤酒，不当作22个独立啤酒样本。

物理账本逐源逐缺陷核查：110个源点—缺陷项中，DMS的22项、4VG的4项可按两固定阈值条件判定，84项未知；52个已知阈值情景不代表其余物理条件通过。派生量公式、工艺可达性、单位/阈值适用性和真实盲评未补齐，全部新交付均标记为统计候选，不能认定可实施配方。详见[双模型推导、完整对照、图像及物理补齐清单](../03_第三问/A题_双模型约束迁移与物理条件核查结果.md)。

'''
    if '## 7.11 同预算的PLS/Ridge联合约束迁移' not in s:s=s.replace('# 8 模型评价与优先改进',sec3+'# 8 模型评价与优先改进',1)
    s=s.replace('额外Ridge仅3/22满足五项非增。三问形成','原额外Ridge1000仅3/22满足五项非增。进一步联合约束后，两模型22/22通过、平均潜目标下降65.99%，但未参与优化的Ridge100仅6/22通过，完整物理条件依旧未知。三问形成')
    refs='''[7] RAVI R, PRAKASH M, BHAT K K. Aroma characterization of coriander (Coriandrum sativum L.) oil samples[J]. European Food Research and Technology, 2007, 225: 367–374. DOI: https://doi.org/10.1007/s00217-006-0425-7.

[8] GAWEL R, VAN SLUYTER S, WATERS E J. The effects of ethanol and glycerol on the body and other sensory characteristics of Riesling wines[J]. Australian Journal of Grape and Wine Research, 2007, 13(1): 38–45. DOI: https://doi.org/10.1111/j.1755-0238.2007.tb00070.x.

[9] CHANDRASHEKAR J, YARMOLINSKY D, VON BUCHHOLTZ L, et al. The taste of carbonation[J]. Science, 2009, 326(5951): 443–445. DOI: https://doi.org/10.1126/science.1174601.

[10] RAMSEY I, DINU V, LINFORTH R, et al. Understanding the lost functionality of ethanol in non-alcoholic beer using sensory evaluation, aroma release and molecular hydrodynamics[J]. Scientific Reports, 2020, 10: 20855. DOI: https://doi.org/10.1038/s41598-020-77697-5.

'''
    if '[7] RAVI' not in s:s=s.replace('注：数据集发布日期',refs+'注：数据集发布日期',1)
    s=s.replace('YOLOYAN A, BUCHHOLTZ VON F','YARMOLINSKY D, VON BUCHHOLTZ L').replace('RAMSEY I, YANG Q, FISK I','RAMSEY I, DINU V, LINFORTH R')
    s=s.replace('| 迁移 | 原基线与PLS耦合补充均已核验；等代价方案22/22满足五项预测不升 | PLS通过22/22而Ridge仅3/22，存在模型依赖；潜空间收益非实测转化；未知物理条件不改写为通过 |',
                '| 迁移 | 同预算联合约束下PLS/Ridge1000均22/22非增，潜目标下降65.99% | 未参与优化Ridge100仅6/22；潜空间收益非实测转化；完整物理条件未知 |')
    s=s.replace('| Ridge诊断 | α=1000固定，未参与选候选 | 共享训练数据；3/22暴露模型依赖，不是新标签或因果证据 |',
                '| Ridge角色 | 原诊断α=1000暴露3/22分歧；新实验将其加入约束，固定α=100仅诊断 | 新约束模型均22/22，不作独立验证；额外α=100仅6/22 |')
    if '| 联合约束预算 |' not in s:s=s.replace('| Ridge角色 |','| 联合约束预算 | 逐源旧路径λ=1代价，共同仿射区域；SLSQP ftol=10⁻¹² | 66次求解、非负乘子对偶下界复核；预算内可行不等于物理可行 |\n| Ridge角色 |',1)
    p.write_text(s,encoding='utf8')
    # 本地建议目录仅同步便于阅读，不将其混入本次Git提交。
    mirror=ROOT/'建议——Deepseek/07_论文正文初稿v0.1.md'
    if mirror.exists():
        def relocate(m):
            target=m.group(2)
            if '://' in target or target.startswith('#'):return m.group(0)
            loc=(p.parent/target).resolve()
            return m.group(1)+os.path.relpath(loc,mirror.parent).replace('\\','/')+m.group(3)
        mirror.write_text(re.sub(r'(\]\()([^\)]+)(\))',relocate,s),encoding='utf8')
    statep=ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json';state=json.loads(statep.read_text(encoding='utf8'))
    state.update(q2_current_delivery=q2+'/旧150条修订对照_不改排名.csv',q2_current_report=r2,q2_stability_improved=False,
        q2_stability_comparison=q2+'/方法汇总.csv',q2_direct_chemical_gaps_closed=False,
        q3_current_report=r3,q3_current_entry='代码/A题/生成迁移/双模型约束迁移.py',q3_experiment=q3,q3_verification=q3+'/独立核验.json',
        q3_migration_status='dual_predictor_constrained_statistical_candidates_physical_gaps_open',q3_migration_candidates=132,
        q3_predictor_version_policy='fold_matched_original_raw_PLS_plus_Ridge1000_constraints_Ridge100_diagnostic',
        q3_cross_predictor_robustness_verified=False,q3_physical_feasibility_verified=False,full_task_completed=False,submission_ready=False)
    state['q3_dual_constraint_revision']=dict(report=r3,heldout_units=22,unique_source_beers=11,nonzero=22,pls_pass=22,ridge1000_pass=22,
        unconstrained_ridge100_pass=6,mean_distance_reduction=.659893,physical_known_defect_units=26,physical_unknown_defect_units=84,
        output=q3+'/11款双模型约束统计候选.csv',implementable_recipe=False)
    for key,folder,meaning in [('q2',q2,'verified_negative_selection_experiment_original_ranking_retained_chemical_gaps_open'),
                               ('q3_dual_constraints',q3,'two_model_constraint_feasibility_not_universal_model_or_physical_validation')]:
        state['stage_evidence'][key]=dict(execution_state='verified',verification=folder+'/独立核验.json',sha256=sha256(ROOT/folder/'独立核验.json'),meaning=meaning)
    with statep.open('w',encoding='utf8',newline='\r\n') as f:f.write(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
    print('论文、分问入口、活动文档、状态与本地建议镜像已同步。')


if __name__=='__main__':main()
