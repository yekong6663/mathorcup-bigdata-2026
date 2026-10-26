"""将原题与Deepseek意见复核落实到正文；保留本轮精确差分与当前阶段证据。"""
from pathlib import Path
import sys,re,os,json,difflib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256

cp=ROOT/'文档/04_写作与图表/论文正文_三问整合稿_v0.2.md'
ap=ROOT/'Deepseek 的建议/07_论文正文初稿v0.1.md'
qp=ROOT/'文档/03_第三问/A题_原量表画像与保守迁移结果.md'
before=ap.read_text(encoding='utf-8');canonical=cp.read_text(encoding='utf-8')
def to_active(text):
    def replace(m):
        lead,target=m.groups()
        if re.match(r'https?://|#',target):return m.group(0)
        return lead+os.path.relpath((cp.parent/target).resolve(),ap.parent).replace('\\','/')+')'
    return re.sub(r'(\]\()([^\n)]+)\)',replace,text)
assert before==to_active(canonical),'活动草稿与规范稿出现额外差异，需先逐项合并，禁止覆盖'
assert '### 7.9' not in qp.read_text(encoding='utf-8')
q=qp.read_text(encoding='utf-8')
assert '阈值情景分母如下' not in q,'本轮修改已执行'
q=q.replace('新增7.8节记录固定模型分项复审与不利感官预测。','本轮进一步补齐公式与阈值分母，并按结果—敏感性—结论重排7.7—7.8节。')
q=q.replace('输出截至[0,6]','输出截断至[0,6]')
q=q.replace('数据含11款Pils/Lager与28款Tripel。','原题以Tripel、Kriek、Lambic及Pils/Lager→Tripel举例，本研究选用这些实例，不将其写成题目唯一允许的风格。题面背景的226款与附件实际250款不一致，本文按附件250个唯一beer建模，不任意删去24款。数据含11款Pils/Lager与28款Tripel。')
generation=r'''
为明确可复现步骤，记训练某列唯一值的频数为m_l、累计频数为C_l、训练数为n，定义q_l=(C_l−m_l/2)/n。在唯一值之间线性插值得H_j(x)，令v_j=Φ⁻¹(H_j(x_j))，再训练标准化得到uᴳ。PCA中心为mᴳ、载荷为Pᴳ，潜坐标zᴳ=(Pᴳ)ᵀ(uᴳ−mᴳ)，训练重构残差e_i=u_iᴳ−mᴳ−Pᴳz_iᴳ。设K为训练中出现的风格数，协方差采用

\[
S=\frac{1}{n-K}\sum_i(z_i^G-\bar z_{s_i}^G)(z_i^G-\bar z_{s_i}^G)^\mathsf T,
\qquad \widetilde\Sigma=0.5S+0.5\operatorname{diag}(S)+10^{-6}I.
\]

从N(μ̃_s,Σ̃)抽取潜变量，独立抽取同风格训练残差，重构后依次逆标准化、逆经验映射。共享协方差与独立残差抽样是小样本近似，不保证全部高阶依赖；常数列通过同值映射恢复常数。

评价统一使用原附件坐标的训练中位数填补与标准化，不在各生成器自身的潜空间分别评分。记生成和真实留出经验分布为Q、R，则边缘距离为231列W₁距离的平均，投影距离为64个预先固定单位向量a_l上的W₁平均：

\[
W_{\rm marginal}=\frac1{231}\sum_{j=1}^{231}W_1(Q_j,R_j),\qquad
W_{\rm projection}=\frac1{64}\sum_{l=1}^{64}W_1(a_l^\mathsf TU_Q,a_l^\mathsf TU_R).
\]

共同相关列对由训练与真实留出中的非恒定列、有限Spearman相关决定，各方法共用同一集合。相关误差为该集合上|ρ生成−ρ留出|的平均；候选中不可定义的相关按0计入并记录数量。该集合使用留出信息仅定义统一评价项，不参与拟合或选参。

'''
q=q.replace('下表为已有6次划分的等权平均，',generation+'下表为已有6次划分的等权平均，',1)
q=q.replace('以第k个训练集合拟合的预测器\\(\\widehat f_k\\)对相应生成谱进行映射：','以第h个训练集合拟合的预测器\\(\\widehat f_h\\)对相应生成谱进行映射；k保留为感官目标索引：')
q=q.replace('\\widehat y^{(k)}(x)','\\widehat y^{(h)}(x)').replace('\\widehat f_k(x)','\\widehat f_h(x)')
opt=r'''
形式上，令A={0,0.25,0.5,0.75,1}，F为其中通过支持域、四项坐标不增及已可计算阈值不恶化的步长集合。选择
\[
a^*=\arg\min_{a\in F}\{D_t(u^{\rm lock}(a))+\lambda C(u^{\rm lock}(a),u_0)\},
\]
并以较小a打破并列。F为空时返回失败；若仅a=0通过，返回“无非零迁移候选”。未核实物理项不计作已满足，F只是本方案部分可计算约束下的有限集合。

'''
q=q.replace('支持域沿用训练内部参考/校准分离的评分：',opt+'支持域沿用训练内部参考/校准分离的评分：',1)
cap=r'''
当c₀≥0、c′≥0且τ>0时，上式等价于c′≤max(c₀,τ)：源值未超阈时允许升至阈值，已超阈时才要求浓度不增。因此冻结字段是充分但非必要条件，可能损失可行的目标接近方向。五项预测感官评分均不增加是7.7节额外诊断，并非原题化学超阈约束；两种可行性必须分别报告。

'''
q=q.replace('该条件逐字段限制超阈程度，',cap+'该条件逐字段限制超阈程度，',1)
counts='''
阈值情景分母如下。每行指“候选×化合物×阈值情景”，不能当独立啤酒数或全部五类缺陷的覆盖率。

| 候选集合 | 检查行数 | 可判定 | 未恶化 | 恶化 | 未知 |
|---|---:|---:|---:|---:|---:|
| 全部330条路径候选 | 1320 | 780 | 648 | 132 | 540 |
| 留出主选22条 | 88 | 52 | 52 | 0 | 36 |
| 留出中心位移a=1的22条 | 88 | 52 | 24 | 28 | 36 |
| 全量展示主选11条 | 44 | 26 | 26 | 0 | 18 |

留出主选中DMS有44个可判定阈值情景，4VG有8个，后者仅来自2款啤酒的两轮评价；另有36个4VG情景未知。中心路径28个失败情景来自均值阈值16次、中位阈值12次，合计涉及16条候选。540/1320的未知比例40.91%只针对DMS/4VG；另外三类缺陷不在此分母内，仍不能判定完整物理约束。完整计数见[本轮分母复核](../../结果/A题/03_生成迁移/题意与阈值复审_v1/阈值分母与未知项汇总.csv)。

'''
q=q.replace('### 7.6 迁移结果与代价',counts+'### 7.6 迁移结果与代价')
q=q.replace('每个组合包含两种路径、各5个步长。','每个组合包含两种路径、各5个步长，即(22+11)×2×5=330。三个λ在相同候选池上分别选择，不生成额外谱。')
q=q.replace('约下降5.37%，远小于','两者均值之比约下降5.37%，并非逐源相对下降的平均；远小于')
q=q.replace('分项对照见7.8节','分项对照见7.7节')
begin=q.index('### 7.7 核验、改进价值及结论');middle=q.index('### 7.8 分项对照、尺度诊断及感官风险');end=q.index('## 四、产物位置与直接使用方式')
conclusion=q[begin:middle].replace('### 7.7','### 7.8',1)
diagnostic=q[middle:end].replace('### 7.8','### 7.7',1)
q=q[:begin]+diagnostic+conclusion+q[end:]
qp.write_text(q,encoding='utf-8',newline='\n')
body=q.split('## 三、可直接用于论文的第三问正文\n\n',1)[1].split('## 四、产物位置与直接使用方式',1)[0]
body=body.replace('### 7.','## 7.').replace('(A题_第三问补充推导与分项复审.md)','(../03_第三问/A题_第三问补充推导与分项复审.md)')
start=canonical.index('# 7 第三问：');end=canonical.index('# 8 模型评价')
canonical=canonical[:start]+'# 7 第三问：风格条件生成与跨风格迁移\n\n'+body+canonical[end:]
canonical=canonical.replace('题意主范围45维，全部50维只作补充。','根据评分卡字段映射采用45个可监督Aroma/Taste维度为主范围，全部50维作补充；45是本队操作口径，不是题面“约40”的精确值。')
canonical=canonical.replace('独立填补会破坏聚合恒等式','独立填补可能破坏聚合恒等式')
canonical=canonical.replace('| i，j，k | 啤酒、化学字段、感官目标索引 |','| i，j，k，h | 啤酒、化学字段、感官目标、训练划分索引 |')
canonical=canonical.replace('**表 6-2　代表性目标的 Top-3（200 次重采样的入选频率）**','**表 6-2　旧Z/Ridge的代表性Top-3（200次历史频率；当前1000次汇总见6.3）**')
canonical=canonical.replace('三问整合稿 v0.2，2026-10-26。','三问整合稿 v0.2，2026-10-26第二轮复审。')
canonical+='\n本轮原题核对、逐段修改、Deepseek建议采纳及后续验收标准见[第三问逐段审查与三问复核](../00_综合规划与审查/A题_第三问逐段审查与三问闭环复核_20261026.md)。\n'
cp.write_text(canonical,encoding='utf-8',newline='\n')
after=to_active(canonical);ap.write_text(after,encoding='utf-8',newline='\n')
patch=''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),
    fromfile='a/Deepseek 的建议/07_论文正文初稿v0.1.md',tofile='b/Deepseek 的建议/07_论文正文初稿v0.1.md'))
(ROOT/'文档/04_写作与图表/论文第三问逐段复审修订.patch').write_text(patch,encoding='utf-8',newline='\n')
statep=ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json'
state=json.loads(statep.read_text(encoding='utf-8'))
report='文档/00_综合规划与审查/A题_第三问逐段审查与三问闭环复核_20261026.md'
state.update(latest_review=report,current_review=report,current_progress_report=report,
    latest_review_verification='结果/A题/03_生成迁移/题意与阈值复审_v1/复审核验.json',
    q3_threshold_main_selected={'cases':88,'applicable':52,'nonworsening':52,'unknown':36,'scope':'DMS_and_4VG_two_threshold_scenarios_only'},
    task_coverage='partial_physical_constraints_and_two_sensory_targets_unresolved',
    submission_ready=False)
evidence={}
for name,path in [('q1','结果/A题/01_感官评分/原始量表_v1/独立核验.json'),
    ('q2','结果/A题/02_化合物风味分析/因果证据补强_v2/独立核验.json'),
    ('q3_generation','结果/A题/03_生成迁移/有界对照_v2/独立核验.json'),
    ('q3_migration','结果/A题/03_生成迁移/原量表与迁移_v1/独立核验.json')]:
    assert json.loads((ROOT/path).read_text(encoding='utf-8'))['passed']
    evidence[name]={'execution_state':'verified','verification':path,'sha256':sha256(ROOT/path),
        'meaning':'computational_verification_only_not_full_task_coverage'}
state['stage_evidence']=evidence
statep.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
print('已补公式、分母、优化集合与原题边界，重排第三问结论，更新三问衔接及状态证据。')
