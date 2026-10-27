"""同步当前版本入口与正文；保留历史实验与指标，不修改建议源稿。"""
from pathlib import Path
import sys, json, re, hashlib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, dump_json, sha256

REPORT = '文档/03_第三问/A题_连续Ridge参数保证与物理不变量修正结果.md'
REVIEW = '文档/00_综合规划与审查/A题_连续参数修正收尾与待解决事项_20261027.md'
OUT = '结果/A题/03_生成迁移/连续Ridge约束_v2'


def banner(path, text):
    p = ROOT/path
    old = p.read_text(encoding='utf8')
    if text not in old:
        first, rest = old.split('\n', 1)
        p.write_text(first+'\n\n'+text+'\n'+rest, encoding='utf8')


def main():
    p = ROOT/'文档/04_写作与图表/论文正文_三问整合稿_v0.2.md'
    text = p.read_text(encoding='utf8')
    text = text.replace('2026-10-27三问修正与双模型约束版', '2026-10-27连续参数约束与物理分层修订版')
    text = text.replace('真实均分等级4/5/6的精确命中率为17.21%/0.63%/11.11%，',
        '冻结基线的真实均分等级4/5/6精确命中率为17.21%/0.63%/11.11%（改进流程见第5.6节），')
    begin = text.index('第7.10节的Ridge1000分歧促使我们将其加入优化')
    end = text.index('| 22个留出源点—划分单位 |', begin)
    text = text[:begin]+r'''第7.10节的Ridge1000分歧促使我们将其加入优化，原诊断仍保留。令 $v=u-u_0$、$C(v)=\|v\|_2^2/p$，沿用第7.4节潜目标距离 $D(v)$，$C_{0i}$ 为同源旧锁定路径λ=1代价。在两预测器共同的源点截断分段内，$f_m(u_0+v)-f_m(u_0)=B_m v$。求解

$$
\min_v D(v)+C(v),\qquad
B_{\mathrm{PLS},\mathcal D}v\le0,\quad B_{\mathrm{Ridge1000},\mathcal D}v\le0,
$$
$$
C(v)\le C_{0i},\quad \ell-u_0\le v\le h-u_0,\quad v_{\mathcal L}=0.
$$

其中 $\mathcal D$ 为五项预测缺陷，$\mathcal L$ 为原九个锁定字段。共同边界保证仿射响应适用；约束的是原始预测，单调截断至0–6后非增仍成立。支持域按预设线段步长检查，使用训练侧 $D+C$ 选点；求解失败回退零位移并单独报告。训练/留出划分、源谱、生成器及预算不变，另设同区域同预算仅PLS约束对照。本节保留双模型历史对照，后续连续参数修正见第7.12节。

'''+text[end:]
    text = text.replace('预测探针误差低于(1.5\times10^{-12})，凸目标对偶差距上界低于(4\times10^{-11})。',
        r'预测探针误差低于 $1.5\times10^{-12}$，凸目标对偶差距上界低于 $4\times10^{-11}$。')
    # 旧文件曾含实际制表符，单独修复，防止将转义损坏保留下来。
    text = text.replace('预测探针误差低于(1.5\times10^{-12})', r'预测探针误差低于 $1.5\times10^{-12}$')
    section = r'''## 7.12 连续正则化参数约束与物理证据分层

第7.11节的Ridge100仅6/22通过说明单一参数的一致约束不足。本轮保持源点、支持域和逐源代价预算不变，将约束扩展为固定预处理下全部 $\alpha\in[10,1000]$ 的Ridge响应非增。对中心化训练矩阵 $Z$，令 $Z^TZ=V\operatorname{diag}(\lambda_k)V^T$、$H=V^TZ^TY_c$，共同截断分段内的预测差为

$$\Delta_t(\alpha)=\sum_k\frac{h_{kt}}{\lambda_k+\alpha},\quad h_{kt}=(V^TTv)_kH_{kt}.$$

区间 $[a,b]$ 上采用二阶导数界 $M_{2t}=2\sum_k|h_{kt}|/(\lambda_k+a)^3$，故全区间上界为

$$\Delta_t(\alpha)\le\max\{\Delta_t(a),\Delta_t(b)\}+M_{2t}(b-a)^2/8.$$

对违反点添加线性约束，对未确定区间二分；全部叶区间上界不超过 $10^{-7}$ 才通过。该保证有固定训练、预处理及参数范围的前提，不是跨模型或实测保证。首轮8次增补上限造成两点零回退；只提高到24次的续算共94次求解，最高12轮，得到22/22非零留出候选。未改区间、容差或诊断器，失败首轮保留。

| 22个源点—划分单位 | 原双模型 | 连续参数v2 |
|---|---:|---:|
| 非零迁移 | 22/22 | 22/22 |
| 整段Ridge参数证书 | 2/22 | 22/22 |
| 平均潜目标下降 | 65.9893% | 65.7848% |
| 平均扰动代价 | 0.036275 | 0.036275 |
| 未参与优化PLS8五项非增 | 6/22 | 5/22 |
| 未参与优化ExtraTrees五项非增 | 1/22 | 1/22 |

连续族保证以0.2045个百分点的潜目标收益为代价；Ridge100此时属于约束族，22/22不得再称独立验证。见图10。PLS8和ExtraTrees事前固定，未参与选点，两者同时通过为0/22。逐缺陷诊断见图11：ExtraTrees的4VG仅2/22非增，最大上升0.296248分；PLS8的陈旧酒花仅9/22非增。这些是预测变化，不能当作真实感官效应量。两诊断器真实留出45维MAE分别为0.462995和0.453115，均低于PLS10的0.466779，故不能将其失败归咎于模型无效。全量11款展示候选虽连续证书全部通过，但两诊断均0/11，不作留出成绩。

![图10](../../结果/A题/00_审查修正/连续参数收尾_v1/图像/连续参数约束与物理分层.png)

**图10　连续参数约束与条件物理证据。左侧22个评价单位来自11款啤酒的两轮留出，展示区间保证、族外诊断与非零迁移；右侧为110个源点—缺陷项。条件判定不等于真实检测或完整物理可实施性，未知仍单独保留。**

![图11](../../结果/A题/00_审查修正/连续参数收尾_v1/图像/冻结诊断逐缺陷分歧.png)

**图11　未参与优化的诊断器对冻结候选的预测变化。每种模型、每项缺陷有22个源点—划分单位，点为候选减源点的0–6预测分差，短横线为中位数，零虚线为非增边界；点的错位仅便于显示。重复评价不是独立啤酒，变化并非实际干预效应。**

物理证据逐源复核后，由26项可条件判定、84项未知改为66项条件判定、44项未知。新增18项双乙酰源测值匹配；另22项反式2-壬烯醛满足浓度恒定：对任意共同固定正阈值 $\tau$，$\max(c'/\tau-1,0)=\max(c_0/\tau-1,0)$。这不保证低于阈值、迁移基质阈值不变或工艺可达。4VG仍18项、119/28号双乙酰4项、陈旧酒花22项未知。用户确认无额外检测材料，保留待实测，不以零编码或训练填补值替代实测。全列映射反例同时保留，局部源点匹配不能推广成整列校准一致。

独立核验覆盖99个比较点、9110条区间—目标证书，最大上界9.9198701×10⁻⁸；原Gram方程与谱解的变化量最大差3.4150×10⁻¹⁴。本轮未增加全局最优性差距证明，旧双模型对偶界不挪用。完整推导、逐源账本与补测入口见[连续参数修正报告](../03_第三问/A题_连续Ridge参数保证与物理不变量修正结果.md)。本轮停止向约束中追加入模失败诊断器，保留族外分歧作为适用边界。

'''
    if '## 7.12 连续正则化参数约束与物理证据分层' in text:
        a=text.index('## 7.12 连续正则化参数约束与物理证据分层'); b=text.index('# 8 模型评价与优先改进',a)
        text=text[:a]+section+text[b:]
    else:
        text=text.replace('# 8 模型评价与优先改进', section+'# 8 模型评价与优先改进')
    old_abstract='针对原PLS等代价候选在Ridge1000下仅3/22通过的问题'
    a=text.index(old_abstract if old_abstract in text else '针对预测器分歧，先施加PLS10/Ridge1000联合约束')
    b=text.index('**关键词**',a)
    text=text[:a]+'''针对预测器分歧，先施加PLS10/Ridge1000联合约束，再扩展到固定预处理下α∈[10,1000]的连续Ridge族，以解析区间上界核验五项非增。22个留出评价候选均非零且连续证书通过，同预算潜目标下降65.7848%，比双模型65.9893%减少0.2045个百分点。但未参与优化的PLS8与ExtraTrees分别仅5/22、1/22通过，同时通过0/22，不能称跨模型稳健。逐源校准及浓度不变量核查将物理未知从84/110减至44/110，其余66项仅为条件性非恶化；完整物理与感官实测未完成，交付限于统计候选。

'''+text[b:]
    text=text.replace('| 迁移 | 同预算联合约束下PLS/Ridge1000均22/22非增，潜目标下降65.99% | 未参与优化Ridge100仅6/22；潜空间收益非实测转化；完整物理条件未知 |',
        '| 迁移 | 固定Ridge连续参数族与PLS10约束22/22非零，潜目标下降65.7848%；物理条件项66/110 | 冻结PLS8/ExtraTrees诊断仅5/22、1/22，同时0/22；物理44项未知，完整可实施性未验证 |')
    text=text.replace('| Ridge角色 | 原诊断α=1000暴露3/22分歧；新实验将其加入约束，固定α=100仅诊断 | 新约束模型均22/22，不作独立验证；额外α=100仅6/22 |',
        '| Ridge角色 | 双模型历史版α=100仅诊断；连续版α∈[10,1000]均为约束，容差10⁻⁷ | 连续版22/22为参数范围内可行性；族外PLS8/ExtraTrees诊断保留失败 |')
    text=text.replace('进一步联合约束后，两模型22/22通过、平均潜目标下降65.99%，但未参与优化的Ridge100仅6/22通过，完整物理条件依旧未知。',
        '进一步联合约束后，双模型均22/22通过而Ridge100仍仅6/22；随后连续参数族修正实现范围内22/22非零可行，平均潜目标下降65.7848%，但未参与优化的PLS8/ExtraTrees仅5/22、1/22且同时0/22。物理账本改善为66项可条件判定、44项未知，完整可实施性仍未核实。')
    p.write_text(text,encoding='utf8')
    banner('文档/03_第三问/A题_原量表画像与保守迁移结果.md',
        '> **当前修正（2026-10-27）**：[连续Ridge参数保证与物理不变量结果](A题_连续Ridge参数保证与物理不变量修正结果.md)。22/22非零且固定参数区间通过；族外诊断5/22、1/22，同时0/22。物理66项条件、44项待测。本文以下为冻结基线，不作最新候选入口。')
    banner('文档/03_第三问/README.md',
        '- **当前研究版本**：[连续Ridge参数保证与物理不变量修正](A题_连续Ridge参数保证与物理不变量修正结果.md)，参数区间22/22非零通过；族外诊断5/22、1/22，同时0/22，完整物理可行仍未知。下列双模型及更早结果均为历史对照。')
    banner('文档/README.md',
        '**当前收尾（2026-10-27）**：[修正结果、建议取舍与待解决事项](00_综合规划与审查/A题_连续参数修正收尾与待解决事项_20261027.md)；[第三问连续参数当前报告](03_第三问/A题_连续Ridge参数保证与物理不变量修正结果.md)。参数范围22/22非零可行，族外诊断联合0/22，物理44/110待测；停止新增模型搜索，优先恢复与正式成稿。下方较早阶段数字保留为历史。')
    banner('文档/00_综合规划与审查/README.md',
        '- [当前：连续参数修正收尾与待解决事项](A题_连续参数修正收尾与待解决事项_20261027.md)：含DeepSeek/Codex建议裁决、当前版本清单、分层待办与停止规则。')
    state_path=ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json'
    state=json.loads(state_path.read_text(encoding='utf8'))
    state.update(q3_experiment=OUT,q3_verification=OUT+'/独立核验.json',q3_current_report=REPORT,
        q3_current_entry='代码/A题/生成迁移/连续Ridge数值续算.py',q3_migration_candidates=99,
        q3_migration_candidates_scope='33_sources_including_full_display_times_three_comparison_methods',
        q3_model_experiments_status='continuous_parameter_feasibility_verified_cross_family_and_physical_gaps_open',
        q3_migration_status='continuous_ridge_statistical_candidates_not_implementable_recipe',
        q3_predictor_version_policy='fold_matched_PLS10_and_Ridge_alpha10_1000_constraints_PLS8_ExtraTrees_frozen_diagnostics',
        q3_cross_predictor_robustness_verified=False,q3_physical_feasibility_verified=False,
        full_task_completed=False,submission_ready=False,latest_review=REVIEW,current_review=REVIEW,
        current_progress_report=REVIEW,
        latest_review_verification='结果/A题/00_审查修正/连续参数收尾_v1/交付核验.json')
    state['q3_extra_ridge_diagnostic_scope']='historical_frozen_PLS_equal_cost_only_not_current_independent_diagnostic'
    state['q3_threshold_main_selected_scope']='historical_DMS_4VG_two_threshold_scenarios_not_current_all_defect_ledger'
    state['q3_continuous_parameter_revision']=dict(report=REPORT,output=OUT+'/11款连续参数约束统计候选.csv',
        heldout_units=22,unique_source_beers=11,nonzero=22,continuous_range=[10.,1000.],continuous_pass=22,
        mean_distance_reduction=0.6578475323803114,pls8_diagnostic_pass=5,extra_trees_diagnostic_pass=1,
        both_diagnostics_pass=0,physical_conditional_units=66,physical_unknown_units=44,
        user_confirmed_no_additional_measurements=True,pending_real_measurement=True,
        implementable_recipe=False,new_research_search_frozen=True)
    state['stage_evidence']['q3_continuous_range']=dict(execution_state='verified',verification=OUT+'/独立核验.json',
        sha256=sha256(ROOT/OUT/'独立核验.json'),meaning='fixed_training_and_preprocessing_parameter_range_feasibility_only')
    dump_json(state_path,state)
    print('正文、当前状态及导航同步完成；历史结果保留。')


if __name__=='__main__':main()
