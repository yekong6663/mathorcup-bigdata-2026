"""将独立核验通过的第一问改进写入正文与状态，保留第三问冻结模型。"""
from pathlib import Path
import sys,json,re,os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT


def write(p,s):p.write_text(s.rstrip()+'\n',encoding='utf8',newline='\n')


def main():
    out=ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1'
    assert json.loads((out/'独立核验.json').read_text(encoding='utf8'))['passed']
    p=ROOT/'文档/04_写作与图表/论文正文_三问整合稿_v0.2.md';s=p.read_text(encoding='utf8')
    if '## 5.6 缺失增强与高等级判定改进' in s:raise FileExistsError('已同步，不重复插入')
    s=s.replace('2026-10-26系统性自查修订版','2026-10-27第一问缺失与尾部改进版')
    old='最终各外折均选择PLS(10)，45维主范围MAE为0.456458分，较中位数基线降低11.67%；均分等级准确率57.69%，误差不超过一级的比例95.81%。高等级识别较弱，两项缺监督乙醛维度不生成评分。'
    new='冻结PLS基线的45维MAE为0.456458分。针对低值缺失失败，训练侧引入混合缺失增强，并通过内层比较PLS、Ridge及融合；以干净误差容许增加0.01约束选择。改进流程干净MAE为0.459348，低值q=0.20下MAE由0.523288降至0.457346，重新优于中位数0.516755；结合内层有序等级判定，真实4–6级精确命中由13.46%增至20.88%，整体准确率由57.69%增至58.06%。高等级仍弱，6级未改善；两项乙醛缺监督，不以RateBeer苹果特征冒充品评标签。'
    assert old in s;s=s.replace(old,new)
    s=s.replace('问题一的方法规格经第三问训练折重拟合后用于画像预测；','问题一冻结PLS基线的方法规格经第三问训练折重拟合后用于画像预测；第一问新增缺失增强流程单独交付，不直接替换第三问约束预测器；')
    # 前几小节均为冻结基线，为审计与消融保留。
    marker='# 5 '
    at=s.index('\n',s.index(marker))
    s=s[:at+1]+'\n> §5.1–5.5及图1–3保留原量表PLS基线与失败诊断。最新改进、适用范围及交付见§5.6；不得混用两版本成绩。\n'+s[at+1:]
    s=s.replace('本轮选择保留已冻结PLS模型和全部负结果，收尾阶段不再据同一验证集逐样本切换到中位数。','前轮保留冻结PLS及全部负结果；本轮按新增协议开展§5.6改进，仍不据验证真值逐样本切换到中位数。')
    section='''## 5.6 缺失增强与高等级判定改进

为处理低值缺失下中位数填补引起的失配，在训练折内生成原样、训练分位低10%/20%、随机20%、相关整列块20%五种输入视图。同一酒款的标签不变，所有视图留在同一训练折。中位数填补、1%/99%边界及标准化从干净训练折估计，并添加231维缺失指示。预测时不输入真实缺失机制或感官标签。

候选为冻结PLS、增强PLS(10)、增强Ridge(α=100/1000)及原/增强PLS等权融合。Ridge惩罚乘增强倍数，保持按原酒款归一的正则强度。每外折内层三折先要求干净MAE不超过基线加0.01，再按五场景等权MAE选择，外层仅评价。10个外折选择4次增强PLS、6次增强Ridge100。

| 45维评价 | 冻结PLS | 改进流程 |
|---|---:|---:|
| 干净MAE | 0.456458 | 0.459348 |
| 低值q=0.10 MAE | 0.501145 | 0.455228 |
| 低值q=0.20 MAE | 0.523288 | 0.457346 |
| 随机20% MAE | 0.489327 | 0.463382 |
| 本轮相关块20% MAE | 0.455043 | 0.458645 |
| 干净精确等级准确率 | 57.6889% | 58.0622% |
| 真实4–6级精确命中率 | 13.4615% | 20.8791% |

低值q=0.20下改进MAE低于训练中位数0.516755；按250款酒成组bootstrap的配对降低95%区间为[0.053176,0.079088]。新增q=0.15/0.30检查的MAE为0.457090/0.459745，未据此调参。干净与整列块误差略有上升，不称所有机制全面胜出；旧图3中的块与随机匹配协议不同，不能把两表跨协议相减。

等级决策与连续均分分开：对内层折外预测学习单调阈值t₁≤…≤t₆，以0.05网格动态规划最小化加权误分类；4–6级权重在1/2/4中选，并约束整体准确率及高等级二分类精确率损失。无合格改进则回退半入舍入。改进连续模型直接舍入的尾部命中17.31%，增加有序决策选择后20.88%，说明收益并非全部来自阈值。

4级命中由95/552增至141/552，5级由1/158增至9/158，6级仍2/18。这些是两轮评价单元，不是独立酒款数。高等级二分类精确率由65.56%降至62.40%，必须同时报告误报取舍。整体尾部有所改善，不宣称极少数5/6级已可靠。

七项事前性能验收均通过；独立核对17500行、每行50维保存预测与重算一致，动态规划通过小实例穷举核对。全量最终内层选增强Ridge100、等级回退舍入；折外结果评价整个选择流程，不使用全量拟合成绩替代验证。开发数据重复使用的偏差仍需新酒款检验。

乙醛缺项重新查证：原始品评与Trained panel字典没有对应监督。RateBeer的aroma_apple/taste_apple来源及尺度不同，后者虽描述为Acetaldehyde，仍不能直接换算为真实0–6分。未观测的两项响应可取多种函数而不改变现有数据，因而缺乏唯一可识别的评分；交付NA及真实品评补采模板，不能补零。

第一问的新入口输出连续分数、舍入等级、内层选择等级及缺项状态，详见[第一问改进结果与证据](../01_第一问/A题_乙醛缺项核查与缺失尾部改进结果.md)。第三问继续使用原PLS同折预测器，保留其仿射约束证明与已完成实验；切换至增强Ridge需要另行验证，不能自动继承旧22/22结果。

'''
    s=s.replace('# 6 问题二：化合物—风味关联与关键因素',section+'# 6 问题二：化合物—风味关联与关键因素')
    s=s.replace('第一问已由真实原始品评记录重建评分任务并交付50维预测；','第一问已由真实品评重建50维预测，并通过训练侧混合缺失增强改善低值缺失，尾部等级命中有所提高但5/6级仍弱、两项乙醛仍缺标签；')
    s=s.replace('第一问当前部署入口为原始量表安全预测.py，旧运行第一问.py属于历史Z流程，不能作为当前评分复现入口。','第一问当前改进入口为改进量表安全预测.py；原始量表安全预测.py保留为冻结基线，旧运行第一问.py为历史Z流程。第三问仍使用冻结PLS同折预测器。')
    corrections={'说明当前模型不能保证在严重低值缺失时保持优势': '说明冻结基线不能保证在严重低值缺失时保持优势，针对性改进见§5.6', '独立于第一问新PLS原量表评分器': '独立于第一问原量表预测流程（冻结PLS及新增缺失增强）', '第一问模型用于画像预测，第二问候选': '第一问冻结PLS基线按第三问训练折重拟合后用于画像预测，第二问候选', '固定规格来自第一问在同一数据上的方法开发': '固定规格来自第一问冻结基线在同一数据上的方法开发', '| 预测 | 主范围MAE降低11.67%，随机缺失压力已测 | 低值结构缺失可使MAE劣于中位数；高等级命中弱；新增模型须重新嵌套比较，不裁掉不利真值 |': '| 预测 | 冻结基线主MAE降低11.67%；新增增强流程低值q=0.20 MAE由0.523288降至0.457346，尾部命中提高 | 干净MAE略增；5/6级仍弱；同一数据反复开发仍有选择偏差；不保证任意缺失机制 |', '| 第一问回归器 | Ridge 10/100/1000、PLS 2/5/10及基线，内层三折选 | 所有外折选PLS(10)，不说明其他候选无价值；重复开发偏差仍在 |': '| 第一问冻结回归器 | Ridge 10/100/1000、PLS 2/5/10及基线，内层三折选 | 冻结实验所有外折选PLS(10)，供第三问复用；新增流程单列 |\n| 第一问缺失增强 | 五视图；PLS10、Ridge100/1000、融合；内层干净容许+0.01 | 外折选4次PLS/6次Ridge100；缺失增强为模拟机制，不能视作新增独立酒款 |\n| 第一问有序决策 | 网格0.05、尾部权重1/2/4、单调阈值；不满足收益则舍入 | 全量选择回退舍入；高等级增益评价整个训练选择流程 |'}
    for old,new in corrections.items():s=s.replace(old,new)
    write(p,s)
    draft=ROOT/'建议——Deepseek/07_论文正文初稿v0.1.md'
    def relocate(m):
        link=m[1]
        return m[0] if link.startswith(('http','#')) else ']('+Path(os.path.relpath(p.parent/link,draft.parent)).as_posix()+')'
    write(draft,re.sub(r'\]\(([^)]+)\)',relocate,s))
    rp='文档/01_第一问/A题_乙醛缺项核查与缺失尾部改进结果.md'
    state=ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json';d=json.loads(state.read_text(encoding='utf8'))
    d['updated_date_beijing']='2026-10-27';d['q1_current_report']=rp
    d['q1_baseline_prediction_model']=d['prediction_model'];d['prediction_model']='结果/A题/01_感官评分/缺失与尾部改进_v1/改进候选模型.joblib'
    d['q1_current_prediction_entry']='代码/A题/评分预测/改进量表安全预测.py'
    d['q1_current_delivery']='结果/A题/01_感官评分/缺失与尾部改进_v1/附件样本改进折外预测长表.csv'
    d['q1_current_verification']='结果/A题/01_感官评分/缺失与尾部改进_v1/独立核验.json'
    d['q1_current_target_usage']='文档/01_第一问/A题_乙醛缺项核查与缺失尾部改进结果.md'
    d['q1_target_usage_scope']='original_frozen_model_only_current_metrics_in_new_report'
    d['q1_structured_missing_diagnostic']='baseline_diagnostic_retained_new_training_augmentation_validated'
    d['q1_low_tail_q020_mae']=0.4573461167339365
    d['q1_target_contract_scope']='target_coverage_unchanged_baseline_performance_fields_historical'
    d['q1_improvement']={'report':rp,'checks_passed':7,'missing_labels_recovered':False,'tail_exact_before':.1346153846153846,'tail_exact_after':.2087912087912088,'grade6_improved':False,'third_question_predictor_replaced':False,'validation_scope':'exploratory_internal'}
    d['q3_predictor_version_policy']='frozen_original_raw_PLS_refit_per_q3_fold_not_q1_augmented_Ridge'
    state.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\r\n')
    for file,link in [('文档/README.md','01_第一问/'),('文档/01_第一问/README.md','')]:
        p=ROOT/file;t=p.read_text(encoding='utf8');lines=t.splitlines()
        lines[1:1]=['',f'**第一问最新进展（2026-10-27）：[缺失与尾部改进及乙醛核查]({link}A题_乙醛缺项核查与缺失尾部改进结果.md)**。低值q=0.20 MAE降至0.457346，高等级精确命中升至20.88%；5/6级仍弱，两乙醛真标签仍缺。第三问模型不随第一问升级。']
        t='\n'.join(lines).replace('**当前交付：[真实0–6评分来源核实与交付]','**冻结基线交付：[真实0–6评分来源核实与交付]').replace('[最新：原量表结构化缺失与尾部诊断]','[改进前诊断：原量表结构化缺失与尾部诊断]')
        write(p,t)
    print('正文§5.6、摘要/结论、模型接口、导航与第一问状态已同步；第三问保持冻结。')


if __name__=='__main__':main()
