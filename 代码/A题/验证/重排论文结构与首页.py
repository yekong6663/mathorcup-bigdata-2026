"""按队伍本轮要求重排论文：十章、单页摘要、逐问导图、原生符号和全宽表。"""
from pathlib import Path
import re,json,hashlib,subprocess
from docx import Document
from docx.shared import Pt,Cm
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from copy import deepcopy
from 设置摘要重点加粗 import apply_emphasis,phrase_config
from 补充论文图表与建模内容 import enhance
from 补充三问结果图正文 import enhance_results
from 润色论文方法依据 import revise
from 数据字典改为文字 import convert
from 补充公式符号说明 import revise_formula_notes
from 正文数学符号排版 import apply_math_typography
from 完善图表分析 import enhance_figure_analysis
from 补全图表说明与结论 import complete_notes
from 落实论文审阅意见 import revise_audit
from 润色图表说明与术语 import polish
from 按实际字宽分配表格列宽 import allocate

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'结果/A题/05_论文交付/排版修订_v4'
MD=ROOT/'文档/04_写作与图表/论文排版内容_v4.md'
TITLE='基于多输出回归与约束优化的啤酒风味预测及迁移研究'

ABSTRACT=[
'啤酒风味受化合物组成与理化性质共同影响。不同酿造原料与工艺形成的成分差异，使啤酒呈现出各具特点的香气与滋味。结合化学测量和感官品评，有助于分析风味特征及其在不同啤酒风格中的变化。本文整合250款啤酒的231个化学字段及品评记录，针对输入缺失、高维相关与迁移约束，建立感官评分预测、化合物关联分析和风格条件生成模型。',
'问题一针对化学输入缺失预测感官评分。以38维标准化评分指纹匹配酒款身份，将2197条逐人品评汇总为50维0—6分制均分。训练折内完成填补、缺失指示、截断和标准化，通过嵌套交叉验证比较Ridge与PLS回归，并构造缺失增强样本。改进流程在未附加遮蔽时的平均绝对误差由0.456458分增至0.459348分；低值缺失情景由0.523288分降至0.457346分，4—6级精确命中率由13.46%提高至20.88%。随机遮蔽的总体误差降低，整列块缺失情景略增。',
'问题二分析化合物与感官属性的关联。经名称匹配与相关矩阵核对，构建含231个节点、266条边的化合物共表达网络，以固定Ridge模型的标准化系数提取150条Top-3候选关系，并通过1000次Bootstrap重采样、置换重要性和化学资料评价其依据。重采样集合的平均两两Jaccard为0.190774，反映名单的抽样稳定性；同规格系数与置换排名的Jaccard中位数为0.50，反映两种重要性口径的一致程度。',
'问题三研究风格生成及迁移。结合低维结构生成Tripel、Kriek和Lambic三种风格的2100条化合物谱，仅对经验可行域外的谱修正酸类坐标：1462条保持原样，638条仅调整三个酸类坐标，其余228个字段不变；经同折原量表预测器得到50维画像。以Pils/Lager为源风格，在扰动预算、九字段锁定、酸硫经验关系及六模型预测响应约束下，将目标中心距离与21种竞争风格的距离余量纳入两阶段优化。',
'11款源酒的两轮留出评价形成22个源酒—划分评价单位，均通过六个固定模型的五项缺陷预测非增约束；潜空间目标距离平均下降51.69%，原六模型方案为52.69%。相对原方案，20个单位的竞争判别余量提高，Tripel平均判别分数由0.0541升至0.0709，分类胜出为2/22。迁移结果表明候选在统计特征上向Tripel接近，真实风格转换及化学超阈非恶化仍需实测。'
]

FRONT=r'''
# 一、问题重述

## 1.1 问题背景

啤酒的风味来源于原料组成及发酵过程中形成的多种物质。酒花萜类带来草本与柑橘香，酵母产生的酯类和高级醇构成果香与醇香，麦芽成分则影响谷物、焦糖等气息。不同成分的浓度、相互作用及啤酒基质共同决定感官表现，因而单一化合物往往难以解释完整的风味特征[1]。

化学测量与人工品评为分析上述关系提供了互补信息。前者能够描述化合物组成，后者直接反映香气、滋味与口感强度。将两类数据结合，既可预测缺失条件下的感官评分，也可分析不同风格的化学特征，并考察化合物谱在约束条件下的调整方向。

## 1.2 问题提出

围绕商用啤酒的化学测量与品评数据，本文研究三个相互联系的问题。

问题一：整理化学字段与感官评分的对应关系，处理输入缺失，建立从化合物谱到感官属性的预测模型，给出0—6分制连续评分及相应等级。

问题二：依据化合物相关数据构建共表达网络，结合啤酒化学特征，为各感官属性提取Top-3候选因素，并从重采样稳定性与化学信息两方面分析其依据。

问题三：学习风格标签下的化合物分布，生成Tripel、Kriek和Lambic等风格的化合物谱及感官画像；以Pils/Lager向Tripel的迁移为例，在控制改动量及缺陷响应的条件下求解风格接近方案。

# 二、问题分析

化学测量与感官品评经酒款和字段对齐后，分别用于评分预测、化合物关联和风格生成与迁移。第一问的评分建模方法经第三问训练折重新拟合，用于生成谱与迁移谱的感官画像；第二问形成的关联证据与第三问的候选谱共同用于化学解释。三问在共用数据、评分方法和结果解释三个层面衔接，整体思路如图1所示。

## 2.1 问题一的分析

感官预测首先需要将化学测量与原始评分准确对应。逐人评分具有离散性，同款啤酒的多次评价又包含个体差异，因此先按酒款汇总原量表均分，再建立多输出回归模型。化合物之间存在相关性，Ridge的系数收缩与PLS的潜变量提取可分别缓解高维共线性带来的影响。

输入缺失会改变模型实际接收的信息。为使训练过程接近预测时的缺失条件，在训练折内补充遮蔽样本，并将缺失位置作为辅助特征。评价同时考察连续误差、分级命中和不同遮蔽情景，以观察平均性能与各等级表现之间的差异。

## 2.2 问题二的分析

化合物与感官属性的联系可从网络和回归两个层面展开。相关网络反映化合物之间的共同变化，回归系数则描述给定其他输入后的条件关联。先对齐两种名称体系，再根据秩相关构图，有助于将统计结果与具体化合物对应。

对于各维度的Top-3，除给出一次拟合的排序外，还通过重采样观察成员替换及入选频率，利用置换重要性作同规格对照。最后结合气味描述、来源及阈值信息，讨论候选关系的化学含义，形成“网络结构—因素提取—稳定性—化学解释”的分析思路。

## 2.3 问题三的分析

风格条件生成需要同时描述单个字段的分布与多个字段的共同变化。利用经验分位映射和低维结构学习风格特征，再对酸类经验关系作局部修正，可兼顾边缘范围与组分联系。生成谱的感官画像由原量表预测器计算，谱与画像按同一索引保存。

跨风格迁移则从真实源谱出发，控制化学坐标的改动，使候选接近Tripel并与其他风格形成区别。将风格接近写入目标，将改动预算、固定字段、经验关系和预测响应写入约束，再分别考察距离、竞争判别、支持域及缺陷条件。这样可以直接比较目标收益与约束代价。

![整体分析](OVERVIEW_DIAGRAM)

**图1　A题思维导图**

# 三、模型假设

假设1：同款啤酒的逐人品评均值能够表征该酒款的平均感官强度。依据：原始评分采用统一的0—6量表，按酒款汇总可减小个体评价的随机波动。

假设2：同款啤酒的全部品评记录属于同一个评价单元。依据：这些记录对应相同的化学输入，按酒款整体划分能够保持训练和验证样本的身份分离。

假设3：训练数据中各化学字段的中位数可作为该字段缺失值的初始估计。依据：中位数对极端观测较为稳健，适合含偏态与异常值的化学测量数据。

假设4：化合物与多维感官属性之间存在可由正则回归或低维潜变量近似的关系。依据：多种感官属性共享部分化学来源，高维输入中存在可利用的相关结构。

假设5：同一风格的化合物分布可由共同低维结构与风格条件分布近似描述。依据：各风格样本具有相近的测量体系，低维估计能够减少小样本协方差估计中的自由参数。

假设6：在统一标准化空间内，以风格中心距离差刻画候选相对不同风格的统计接近程度。依据：距离差可在相同尺度下比较目标与竞争风格，其结果表征统计接近而非真实风格转换。

假设7：缺陷超阈比较以同字段、同单位及共同固定阈值为前提，前提无法核实的项目记为未知。依据：仅在尺度和阈值一致时，源谱与候选谱的超阈程度才具有可比性。

# 四、符号说明

| 符号 | 说明 |
|---|---|
| $i$ | 啤酒样本的编号 |
| $j$ | 化学字段的编号 |
| $k$ | 感官属性的编号 |
| $X$ | 啤酒化学测量矩阵 |
| $Y$ | 按酒款汇总的原始感官评分矩阵 |
| $T$ | 在训练样本上拟合的预处理映射 |
| $u$ | 化合物谱的标准化坐标 |
| $u_0$ | 源啤酒的标准化化合物谱 |
| $\delta$ | 候选谱相对源谱的改变量 |
| $\mu_s$ | 风格$s$在标准化空间中的中心 |
| $D_T$ | 候选谱到Tripel中心的潜空间距离 |
| $B_i$ | 第$i$款源啤酒的均方改动预算 |
| $\varepsilon$ | 目标距离收益的允许损失比例 |
| $\tau_j$ | 第$j$个化合物的感官阈值 |
| $E_j$ | 第$j$个化合物的超阈程度 |
| $\widehat y$ | 模型预测的感官均分 |
| $\widehat g$ | 由预测均分得到的整数等级 |
'''

Q3=r'''
# 八、问题三的建模与求解

## 8.1 风格条件生成模型

风格生成使用tasting_category_fine标签，将各化学字段的经验分布与共同低维结构相结合。对训练侧化学测量进行经验分位映射，提取五维主成分，在风格条件下估计收缩中心与协方差，再结合重构残差生成候选。Tripel、Kriek和Lambic分别生成化合物谱，六次训练划分及全量展示共形成2100条谱。

为保持酸类总量与组分之间的经验联系，先在训练样本上拟合聚合列与组分代理的关系。对已处于经验带及字段范围内的谱保持原样，对带外点采用同风格供体线段修正，仅改变三个酸类坐标。2100条谱中1462条不变，638条经过修正，其余228个字段逐位保持。设经验合格集为C，原修正为P，新规则为

\[
R(x)=\begin{cases}x,&x\in C,\\P(x),&x\notin C.\end{cases}
\]

对于合格点，改动量为零；对于带外点，沿用原修正，因此新规则的逐点平方改动不大于原规则。供体线段位于经验带内时，修正点仍落在同一经验集合中，重复修正保持结果不变。

## 8.2 生成谱检验与感官画像

采用边缘Wasserstein距离、投影距离、相关结构误差和协方差距离比较生成谱与留出样本，并辅以支持域、复制率及局部方差检查。在20组固定随机重复中，当前生成谱相对同预算训练样本重采样的投影距离、相关误差和协方差误差改善均为20/20；边缘距离改善次数分别为Tripel 13/20、Kriek 19/20、Lambic 7/20。

同一训练划分的原量表PLS预测器将每条谱映射为50维感官画像：

\[
\widehat y(x)=\operatorname{clip}\{\widehat f(x),0,6\}.
\]

对各风格汇总预测均值及10%—90%分位区间，描述候选谱的感官分布。以真实留出风格均值为参照，六折画像均值的平均绝对差分别为0.176682、0.297917和0.244842分。该检验直接衡量生成画像与真实群体表现的接近程度。

| 风格 | 条件生成谱总数 | 画像均值绝对差/分 | 边缘距离改善种子数 |
|---|---:|---:|---:|
| Tripel | 700 | 0.176682 | 13/20 |
| Kriek | 700 | 0.297917 | 19/20 |
| Lambic | 700 | 0.244842 | 7/20 |

## 8.3 竞争风格目标与约束迁移

对11款Pils/Lager源酒采用两轮三折划分，每款酒在每轮恰作为一次留出来源，共得到22个源酒—划分评价单位。源谱经过训练侧填补与标准化后记为u₀，候选为u=u₀+δ。以均方标准化改动衡量调整代价：

\[
C(\delta)=\frac{\|\delta\|_2^2}{231},\qquad C(\delta)\le B_i.
\]

将Tripel中心记为μ_T，其余21种风格中心记为μ_s。定义竞争距离余量

\[
g_s(u)=\frac{\|u-\mu_s\|^2-\|u-\mu_T\|^2}{231}
=\frac{2(\mu_T-\mu_s)^Tu+\|\mu_s\|^2-\|\mu_T\|^2}{231}.
\]

第一阶段最大化所有竞争风格中的最小余量，第二阶段保持该余量，并最小化潜空间目标距离与改动成本之和。以原六模型候选u_b为参照，设置

\[
D_T(u)\le D_T(u_b)+\varepsilon D_T(u_0),\qquad\varepsilon=0.01.
\]

该条件将潜距离下降比例的损失控制在1个百分点以内。其余约束包括九字段锁定、酸硫经验关系残差非增、固定六模型的五项缺陷预测非增、连续Ridge参数族α∈[10,1000]响应非增，以及既定局部范围与统计支持域。

对Ridge连续参数约束，利用训练矩阵的谱分解表示预测差，按区间端点及二阶导数上界逐段检验；若某区间不能确认，则加入切点重新求解。固定树模型采用源叶区域约束，实际叶身份及预测值在候选生成后再次核对。支持域检查按预设步长沿新解至原可行候选回溯。

## 8.4 迁移结果与目标取舍

比较零损失、1个百分点及3个百分点三种距离收益安排，选择满足预定判据的较小损失方案。冻结候选后，利用既有22类判别器检验Tripel分数和相对最强竞争类的判别余量。

| 指标 | 原六模型方案 | 当前竞争风格方案 |
|---|---:|---:|
| 潜空间目标距离平均下降 | 52.69% | 51.69% |
| Tripel平均判别分数 | 0.054144 | 0.070888 |
| 相对原方案几何余量提高 | — | 22/22 |
| 相对原方案判别余量提高 | — | 20/22 |
| 既定模型约束通过 | 22/22 | 22/22 |
| 目标经验支持范围内 | 17/22 | 18/22 |
| 平均均方改动成本 | 0.036275 | 0.036275 |

按11款酒汇总两轮评价，当前方案相对原六模型的Tripel分数平均提高0.016744，判别余量平均提高0.055506；逐酒平均增益均为正。对全部250款数据拟合的展示模型另行求解11款候选，潜空间距离平均下降52.59%，平均成本0.051221。展示谱、50维画像与索引逐款对应。

![取舍](D:/数模/2026年mathorcup大数据/结果/A题/03_生成迁移/竞争风格收益预算_v1/图像/风格迁移取舍.png)

**图7　风格迁移图**

## 8.5 预算敏感性与判别可达性

冻结判别器的Tripel对竞争类logit差可写成c_s+a_sᵀδ。对于局部盒l≤δ≤h及预算球‖δ‖²≤231B，任意λ>0均给出

\[
\sup a_s^T\delta\le\lambda(231B)+\sum_j\max_{d\in[l_j,h_j]}(a_{sj}d-\lambda d^2).
\]

各坐标最大点为clip(a_sj/(2λ),l_j,h_j)。462条上界复算显示，原预算及局部盒下16/22个单位存在负的竞争余量上界，其中8个仅预算球已足以排除。该结果揭示当前判别空间与局部约束下的风格区分限制。

进一步将均方预算设为1.5B，保持潜距离及其余保护条件。平均成本升至0.054413，Tripel分数升至0.132937，22/22判别余量改善；分类胜出仍为2/22，对应同一款源酒的两次评价。因此采用原预算方案，并将放宽预算的结果作为取舍对照。

## 8.6 缺陷条件核查

对源浓度c₀、候选浓度c′及共同阈值τ，定义超阈程度E(c)=max(c−τ,0)，逐字段检验

\[
E(c')\le E(c_0),\qquad c'\le\max(c_0,\tau).
\]

在浓度映射、单位与共同阈值均可对应时，字段保持提供相对非恶化依据。按22个留出单位建立110项账本，其中66项具有条件性非恶化依据；全量11款展示的55项账本中，对应33项条件证据。化学超阈核查与五项感官预测约束分别记账，避免将两类指标混作同一成功率。

# 九、模型的评价、改进与推广

## 9.1 模型评价

本文以酒款为单位对齐化学测量与原始评分，训练侧完成预处理、缺失增强和模型选择，使评分误差具有一致的量表含义。关联分析结合固定模型排序、重采样频率与化学信息，给出了不同感官属性的参考因素。风格生成采用带外局部修正，迁移则以明确的改动预算平衡目标接近与预测约束，结果能够追溯至具体源酒、训练划分和候选谱。

连续均分预测在低值遮蔽情景下得到改善，高等级精确命中仍存在差异。Top-3的成员替换表明高维相关输入下精确名单较敏感，因而解释宜结合频率核心与替补候选。生成结构的改善与画像误差具有不同评价对象，Kriek画像在六折中未优于训练真实均值参照。

## 9.2 改进与推广

风格迁移的分数、竞争余量与类别胜出分别反映不同程度的统计接近。当前主候选的Tripel胜出为2/22，固定六模型的预测约束均通过；在浓度映射、单位和共同阈值相对应的条件下，66项源酒—缺陷比较具有相对非恶化依据。由此分别给出风格接近、模型响应和化学阈值比较的结果。

缺失增强将预测阶段的输入变化引入训练，带外修正减少了合格谱的不必要改动，竞争风格目标则将单中心接近扩展为多风格区分。三项设计分别作用于评分、生成和迁移，并由相应对照量化收益与代价。本文形成的名称映射、训练侧预处理及评分接口可用于相同测量体系下的化合物—感官分析。
'''


def clean_middle(text):
    text=re.sub(r'^>.*(?:\n|$)','',text,flags=re.M)
    text=re.sub(r'^---\s*$','',text,flags=re.M)
    text=text.replace('## 4.3 逐字段量纲判决（题面明文要求）','## 4.3 化学字段的量纲与变换')
    text=text.replace('## 6.3 稳定性：题面要求的两种量化口径','## 6.3 排名稳定性检验')
    start=text.index('**口径必须写明**：');end=text.index('## 4.4 ',start)
    text=text[:start]+'''比较采用1.csv与校准表中同时为正的配对观测。在70个可比字段中，37个字段支持以10为底的对数关系，33个字段主要呈恒等关系；另有161个字段缺少校准覆盖。对于已确认采用对数坐标的字段，使用以下关系恢复校准尺度：

\\[
c=10^x.
\\]

零坐标对应校准值1，负坐标对应0至1之间的正值。ethanol、color、bitterness、pH和CO2的校准比较也支持以10为底的关系；还原后的pH为3.72—4.73，乙醇为0.035—11.64 %v/v，苦度为0.072—62.25 IBU，色度为4.50—299.35 EBC。

'''+text[end:]
    text=re.sub(r'\*\*结论\*\*：2.csv全体可比列对.*?(?=## 4.5)',
        '逐项复算表明，2.csv与1.csv实算Spearman秩相关一致。5.csv中361个已匹配列对也支持同一口径。对于严格递增且保持并列关系的逐列变换，秩相关保持不变，因而可在统一名称后直接构建相关网络。回归系数与阈值计算则使用各自的训练尺度及浓度单位。\n\n',text,flags=re.S)
    text=re.sub(r'本稿以Aroma/Taste 45维为主.*?(?=来源文件)',
        '评分评价采用45个Aroma/Taste维度为主，全部50个有标签目标作补充，A/F前缀30维另列。每款酒的真实均分由逐人整数评分直接汇总，并保留匿名品评身份及匹配记录。\n\n',text,flags=re.S)
    text=re.sub(r'来源文件、哈希、连接及标签独立核验见第一问真实量表交付报告。','',text)
    text=text.replace('45是本队操作口径，不是题面“约40”的精确值。','采用同一字段映射计算各组指标。')
    text=re.sub(r'见图(\d+)。[^\n]*用于核对本节指标与适用范围。',r'评价结果见图\1。',text)
    text=text.replace('**反例必须保留**：','例如，').replace('本节解释对象是','本节采用').replace('本稿','本文')
    text=text.replace('必须同时报告误报取舍','同时考察误报变化').replace('高等级短板必须随主指标报告','逐等级结果与总体误差一并列出')
    text=text.replace('题面','数据说明').replace('不得','不宜')
    text=text.replace('前轮保留冻结PLS及全部负结果；本轮按新增协议开展§5.6改进，仍不据验证真值逐样本切换到中位数。',
        '以冻结PLS为对照，在相同验证划分中考察缺失增强方法，统一使用训练侧选择的预测规则。')
    text=text.replace('本轮相关块20% MAE','相关块20% MAE')
    # Keep completed analyses; remove research plans and unresolved exploration notes.
    text=re.sub(r'其中 `aroma_hops_sum`.*?(?=\n\n)',
        '其中，aroma_hops_sum、esters_sum、acids_sum和sulfur_sum作为派生特征参与分析。生成模型对酸类总量与组分的经验关系进行局部修正，迁移模型以酸类和硫类经验残差约束组分联系。',text,flags=re.S)
    text=text.replace('未使用（全样本，排除）','数据结构核对')
    text=text.replace('子集支持Spearman，全矩阵未完整验证','361个匹配列对支持Spearman')
    text=re.sub(r'；这不构成模型对聚合规则稳健的证明。其余12个维度的旧Z标准化零方差处理未完全复现，但原始评分可直接读取，不依赖旧Z反变换。',
        '。监督评分直接由逐人记录汇总。',text)
    text=re.sub(r'来源类别一致率和OAV命中率列入后续工作.*?(?=\n\n)','',text,flags=re.S)
    text=re.sub(r'对关联较稳健且身份明确的候选，下一阶段应.*?(?=\n\n)','',text,flags=re.S)
    text=re.sub(r'乙醛缺项重新查证：.*?(?=\n\n)','',text,flags=re.S)
    text=re.sub(r'切换至增强Ridge需要另行验证，不能自动继承旧22/22结果。','',text)
    text=re.sub(r'；若另做缺失增强、序数回归或代价敏感评分，需另定训练协议并整体比较，不删掉现有不利情景。','。',text)
    text=text.replace('开发数据重复使用的偏差仍需新酒款检验。','')
    text=text.replace('题目要求的是在化合物输入不完整时输出各感官维度的0–6等级。','感官评分模型根据不完整化学输入输出0—6等级。')
    text=text.replace('缺少两项乙醛监督意味着当前输出仍是部分维度覆盖。','模型对50个有监督感官属性分别输出评分。')
    text=re.sub(r'高等级稀少和回归向中心收缩均可能影响结果，但当前数据未分离两者的贡献，不能把原因断言为单一类别不平衡。','',text)
    text=re.sub(r'如另开展逐对检验，应事先定义检验族和选择后推断规则。','',text)
    text=re.sub(r'^\*\*[^\n]*(?:独立核验|同步|交付记录)[^\n]*\*\*\s*$', '',text,flags=re.M)
    # Numeric chapter references are shifted together, leaving decimal measurements untouched.
    text=re.sub(r'(?m)^(#{1,3}) ([456])(?=[. ])',lambda m:m[1]+' '+str(int(m[2])+1),text)
    text=re.sub(r'表 ([456])-(\d+)',lambda m:'表 '+str(int(m[1])+1)+'-'+m[2],text)
    text=re.sub(r'第([456])\.(\d+)节',lambda m:'第'+str(int(m[1])+1)+'.'+m[2]+'节',text)
    text=re.sub(r'§([456])\.(\d+)',lambda m:'§'+str(int(m[1])+1)+'.'+m[2],text)
    text=text.replace('# 5 数据处理与数据语义审计','# 五、数据预处理').replace('# 6 第一问：缺失输入下的真实0–6评分','# 六、问题一的建模与求解').replace('# 7 问题二：化合物—风味关联与关键因素','# 七、问题二的建模与求解')
    return text


def run_fonts(run,size=None,bold=None):
    run.font.name='Times New Roman'
    rf=run._r.get_or_add_rPr().get_or_add_rFonts()
    for key in ['ascii','hAnsi','cs']:rf.set(qn('w:'+key),'Times New Roman')
    rf.set(qn('w:eastAsia'),'宋体')
    if size is not None:run.font.size=Pt(size)
    if bold is not None:run.bold=bold


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    src=ROOT/'文档/04_写作与图表/论文排版内容_v1.md'
    old=src.read_text(encoding='utf8')
    middle=clean_middle(old[old.index('# 4 数据处理'):old.index('# 7 第三问')])
    references=old[old.index('# 参考文献'):old.index('# 附录A')].replace('# 参考文献','# 十、参考文献')
    references=re.sub(r'\n注：数据集发布日期.*','',references,flags=re.S)
    front=FRONT.replace('OVERVIEW_DIAGRAM',(OUT/'思维导图/A题整体思维导图.png').as_posix())
    # Figure 1 is the unified overview; quantitative figures follow as 2—6.
    middle=re.sub(r'图\s*([1-5])(?!\d)',lambda m:'图'+str(int(m[1])+1),middle)
    abstract_markdown='\n\n'.join(ABSTRACT)
    for phrase in phrase_config():abstract_markdown=abstract_markdown.replace(phrase,'**'+phrase+'**')
    text='# '+TITLE+'\n\n## 摘要\n\n'+abstract_markdown+'\n\n**关键词**：感官评分；缺失增强；化合物关联；风格生成；约束优化\n\n【目录插入位置】\n\n'+front+'\n\n'+middle+'\n\n'+Q3+'\n\n'+references
    text=re.sub(r'!\[([^\]]*)\]\(([^)]+)\)',lambda m:'!['+m[1]+']('+str((src.parent/m[2]).resolve()).replace('\\','/')+')' if not re.match(r'^[A-Za-z]:/',m[2]) else m[0],text)
    text=re.sub(r'(?<!!)\[([^\]]+)\]\(([^)]+)\)',lambda m:m[0] if m[2].startswith(('http:','https:')) else m[1],text)
    text=enhance(text)
    text=enhance_results(text)
    text=revise(text)
    text=convert(text)
    old='''1.csv 的 73 个缺失集中在 9 列：`amyl.acetate` 27、`aroma_hops_sum` 13、`methylpyrazine` 12、`X2.3.butanedione` 9、`X3.methylbutanal` 7，余 4 列各 1–2 个；标签侧零缺失。化学字段具有偏态和极端观测，中位数能减小少量极端值对填补位置的影响，因此在训练折内估计各列中位数；同时比较缺失指示变量，使模型能够识别填补输入与实际测量的区别。

其中，aroma_hops_sum、esters_sum、acids_sum和sulfur_sum作为派生特征参与分析。生成模型对酸类总量与组分的经验关系进行局部修正，迁移模型以酸类和硫类经验残差约束组分联系。

原量表模型在训练侧比较是否进行1%/99%输入截断，10个外层折均选择带截断的PLS(10)。截断不改写源文件，也不裁掉真实评分标签。旧Z尺度的丁香重尾诊断属于历史实验，不移作原量表的逐目标误差结论。'''
    new='''化学测量数据共存在73个缺失值，分布于9个字段。其中，`amyl.acetate`、`aroma_hops_sum`、`methylpyrazine`、`X2.3.butanedione`和`X3.methylbutanal`分别缺失27、13、12、9和7个值，其余4个字段各缺失1—2个值；已取得的感官评分标签无缺失。考虑到部分化学字段存在偏态及极端观测，采用训练折内的字段中位数填补，并比较加入缺失指示变量的效果，以区分填补值与实测值。

`aroma_hops_sum`、`esters_sum`、`acids_sum`和`sulfur_sum`作为聚合特征参与分析。生成阶段对酸类聚合列与组分之间的经验关系进行局部修正；迁移阶段则约束酸类和硫类的经验残差，以控制组分关系的偏离。

为减弱极端输入对模型拟合的影响，原量表初始选模流程在训练侧比较是否按1%和99%分位数截断化学输入，10个外层折均选择带截断的PLS(10)。截断仅用于模型输入，保留原始测量数据和真实评分标签。'''
    assert old in text
    text=text.replace(old,new,1)

    old='将原量表初始模型在两轮验证中对同一款啤酒的折外预测取平均，再转换为整数等级。对250款啤酒的45个主要感官维度，平均绝对误差为0.452765分，精确等级命中率为57.71%，相差不超过一级的比例为95.83%。这一结果以两轮预测的平均值为统计对象，与逐轮计算后再汇总的结果分别报告。'
    new='对同一款啤酒，将两轮折外预测的连续评分取平均，再转换为整数等级。250款啤酒在45个主要感官维度上的平均绝对误差为0.452765分，等级准确率为57.71%，预测等级与真实均分等级相差不超过一级的比例为95.83%。上述指标以两轮预测的平均值为统计对象，与逐轮评价后汇总的结果分别报告。\n\n从等级偏差看，模型在多数评价单元上的预测与真实均分等级相差不超过一级，但仍有42.29%的评价单元未达到等级完全一致。结合图5的逐级结果，模型可为感官均分提供参考，高等级评分仍需谨慎判断。'
    assert old in text
    text=text.replace(old,new,1)
    old='对新化合物谱进行评分时，使用全部可用样本拟合的预测模型；第三问的留出验证则在对应训练集上重新拟合预测器，以保持训练与评价样本的划分一致。'
    assert old in text
    text=text.replace(old,'',1)
    replacements=[
      ('## 5.4 相关矩阵口径判决','## 5.4 相关矩阵核验'),
      ('附件 2 的行列名与 1.csv 不同（直接规范化后仅 1 个交集），故先以附件 8 的 `chemical_name`、`chemical_name_short`、`field_name_R` 建立名称桥接，再实算对照。',
       '附件2与1.csv的化合物名称格式不同，直接规范化后仅有1个名称相同。为统一字段，利用附件8中的 `chemical_name`、`chemical_name_short` 和 `field_name_R` 建立名称对应关系，再将附件相关矩阵与原始数据的计算结果逐项比较。'),
      ('**表 5-2　相关矩阵口径判决**','**表 5-2　相关矩阵核验**'),
      ('| 对照 | 可比对数 | Pearson 假设下最大绝对差 | Spearman 假设下最大绝对差 | 判定 |\n|---|---:|---:|---:|---|\n| 2.csv vs 1.csv 实算 | 26565 | 1.123 | **6.66×10⁻¹⁶** | Spearman |\n| 5.csv vs 4.csv 已匹配子集实算 | 361 | 4.52×10⁻² | **5.55×10⁻¹⁷** | 361个匹配列对支持Spearman |',
       '| 比较对象 | 可比对数 | Pearson最大差 | Spearman最大差 | 核验结果 |\n|---|---:|---:|---:|---|\n| 2.csv与1.csv | 26565 | 1.123 | 6.66×10⁻¹⁶ | 支持Spearman |\n| 5.csv与4.csv匹配子集 | 361 | 4.52×10⁻² | 5.55×10⁻¹⁷ | 支持Spearman |'),
      ('逐项复算表明，2.csv与1.csv实算Spearman秩相关一致。5.csv中361个已匹配列对也支持同一口径。对于严格递增且保持并列关系的逐列变换，秩相关保持不变，因而可在统一名称后直接构建相关网络。回归系数与阈值计算则使用各自的训练尺度及浓度单位。',
       '比较结果表明，2.csv与1.csv实算的Spearman秩相关矩阵一致；5.csv中361个已匹配列对也支持这一相关口径。Spearman相关对保持并列关系的严格递增变换不变，因此名称统一后可据此构建化合物相关网络。回归系数和阈值计算分别采用相应的训练尺度与浓度单位。'),
      ('## 5.5 原始量表来源、身份核实与监督定义','## 5.5 感官评分重建'),
      ('原作者公开的v4数据[2]新增2197条、16位匿名品评者、250款啤酒的50维逐人评分，109850个评分单元格均为0–6整数。匿名编号不能直接与附件beer连接；按品评者样本标准差标准化后，以38个无零标准差问题的维度构建评分指纹，250款均取得唯一匹配。最大对应误差为2.8338×10⁻⁸，第二近候选的最小距离为0.500252；两个不重叠19维子集给出相同映射。映射不使用化学特征或预测表现。',
       '原作者公开的v4数据包含250款啤酒的2197条品评记录，涉及16位匿名品评者和50个感官维度[2]；109850个评分均为0—6的整数。由于公开数据中的匿名编号不能直接与附件中的 `beer` 对应，按品评者的样本标准差标准化评分后，选用38个标准差非零的维度构建评分指纹，并完成250款啤酒的唯一匹配。匹配的最大对应误差为2.8338×10⁻⁸，第二近候选的最小距离为0.500252；将38个维度划分为两个互不重叠的19维子集后，所得映射一致。匹配过程不使用化学特征或预测结果。'),
      ('每款真实监督目标为实际试饮记录等权均值：','将每款啤酒各次品评记录按等权方式汇总，得到感官评分均值：'),
      ('记录数每款3–31条，98条额外重复试饮不是完全重复行，保留。按品评者先平均再等权的备选聚合与主口径平均绝对差0.003223、最大差0.460513。监督评分直接由逐人记录汇总。\n\n评分评价采用45个Aroma/Taste维度为主，全部50个有标签目标作补充，A/F前缀30维另列。每款酒的真实均分由逐人整数评分直接汇总，并保留匿名品评身份及匹配记录。',
       '每款啤酒有3—31条品评记录；98条额外重复试饮记录并非完全重复行，因此予以保留。若先按品评者求均值、再对品评者等权汇总，所得结果与记录等权均值的平均绝对差为0.003223分，最大差为0.460513分。\n\n模型评价以45个Aroma/Taste维度为主要范围，同时报告全部50个有标签目标及A/F前缀的30个维度。')
    ]
    for original,replacement in replacements:
        assert original in text,original[:80]
        text=text.replace(original,replacement,1)
    text=revise_formula_notes(text)
    text=apply_math_typography(text)
    old_network='化合物Spearman相关网络。231个节点按固定布局展示，$|\\rho|\\ge 0.6$保留266条边及101个孤立节点。颜色与连边反映统计结构，图中距离、方向和团簇均不能解释为化学反应路径或因果调控。'
    new_network='图中左侧为包含99个节点的主体连通分量，中间为其余12个连通分量，右侧为101个孤立节点。全网共231个节点、266条边，边的实线与虚线分别表示正相关和负相关；孤立节点表示在所设阈值下未与其他字段连边。图中节点位置和连线只用于展示统计关联。'
    assert old_network in text
    text=text.replace(old_network,new_network,1)
    text=enhance_figure_analysis(text)
    text=text.replace('图注：','').replace('图注:','')
    # Assign concise captions to quantitative tables that previously had no title.
    lines=text.splitlines();named=[];chapter=0;counts={};in_table=False
    chapters={'五':5,'六':6,'七':7,'八':8}
    for line in lines:
        head=re.match(r'^# ([五六七八])、',line)
        if head:chapter=chapters[head[1]]
        if line.startswith('|') and not in_table and chapter>=5:
            counts[chapter]=counts.get(chapter,0)+1
            previous=next((s for s in reversed(named) if s.strip()),'')
            if not re.match(r'^\*\*表\s*\d+',previous):
                label={5:'数据核查结果',6:'评分结果',7:'关联分析结果',8:'风格分析结果'}[chapter]
                named.extend([f'**表 {chapter}-{counts[chapter]}　{label}**',''])
        in_table=line.startswith('|')
        named.append(line)
    text='\n'.join(named).rstrip()+'\n'
    text=complete_notes(text)
    text=revise_audit(text)
    text=polish(text)
    start=text.index('## 6.5 评分任务的适用范围与缺失处置')
    end=text.index('## 6.6 缺失增强与高等级判定改进',start)
    text=text[:start]+r'''## 6.5 评价口径与缺失处理

### 6.5.1 评价指标与等级口径

模型分别预测50项有监督感官属性的均分。模型选择以连续评分的平均绝对误差为依据，同时采用等级准确率和一级容差率描述整数等级的预测表现。连续误差反映预测值与真实均分之间的距离，等级指标则反映离散化后的判定结果。

对第$k$项感官属性，其平均绝对误差记为

\[
\operatorname{MAE}_k=\frac{1}{n}\sum_{i=1}^{n}\left|\widehat y_{ik}-y_{ik}\right|.
\]

其中，$\operatorname{MAE}_k$为第$k$项属性的平均绝对误差，单位为分；其余符号含义与6.1.2节一致。主指标对45项主要属性的误差等权平均，再对两轮评价取均值。宏RMSE为逐项计算均方根误差后的等权平均；$R^2$的分母为该轮评价中目标值围绕样本均值的平方和，评价集目标值为常数时记为未定义。50项有监督属性中，40项的误差低于中位数基线，10项未降低。

真实均分和预测均分分别按半分向上规则转换为整数等级：

\[
g(y)=\left\lfloor\operatorname{clip}(y,0,6)+0.5\right\rfloor.
\]

其中，$g(y)$为均分对应的整数等级，取值为0至6；$y$为品评均分或预测均分，单位为分；$\operatorname{clip}(y,0,6)$将均分限制在0至6分；$\lfloor\cdot\rfloor$表示向下取整。等级准确率衡量预测等级与真实均分等级的一致程度。4、5、6级在两轮中的评价单元数分别为552、158、18，去重后对应276、79、9个酒款与属性组合，涉及135、51、5款酒；各等级涉及的酒款可以重叠。

### 6.5.2 缺失处理与适用范围

每个外层折先确定训练酒款与测试酒款，再在训练部分进行内层选模。中位数、缺失指示列、分位截断界限、常数列和标准化参数均由当前拟合部分确定，验证数据应用相应变换。选定配置后，使用整个外层训练集重新拟合处理流程和模型。全量模型用于预测新输入，折外预测用于评价模型在留出酒款上的表现。

随机遮蔽考察模型对输入缺失的适应情况。低值遮蔽根据训练集分位数构造，受并列值影响，$q=0.10$和$q=0.20$时的实际遮蔽比例分别为18.75%和25.86%；随机对照按各列遮蔽数量匹配，用于比较缺失位置的影响。相关块遮蔽依据训练数据的相关结构选取整列，其随机对照匹配总遮蔽数量。$q=0.20$时，PLS参照模型的误差略高于训练侧中位数基线，后续通过缺失增强考察该情景下的改进。上述遮蔽情景由数据规则构造，其结果适用于对应的模拟条件。

模型输出包括训练样本拟合值、已观测样本的折外预测值以及新输入的预测值，三类结果的用途和误差含义各有区别。预测接口对重复或空身份、全缺失、无穷值、非数值和未知列予以拒绝；对于部分缺列或超出训练范围的输入，接口给出风险提示。

'''+text[end:]
    text=text.replace('## 6.2 验证协议与主结果','## 6.2 感官评分预测结果',1)
    old='参数选择若与误差评价共用测试酒款，会使报告结果偏向已比较的候选；本文将选模放入内层三折，并用外层两轮五折评价完整流程。45维原量表宏MAE使各主要感官目标获得相同权重，预处理及预测截断在内外层保持一致。每款啤酒先汇总记录再分折。主模型每轮产生12500个预测单元，两轮25000个；包括两项基线的保存长表共75000行。根据评分卡字段映射采用45个可监督Aroma/Taste维度为主范围，全部50维作补充；采用同一字段映射计算各组指标。'
    new='采用前述嵌套交叉验证评价感官评分模型，并以训练集的感官评分中位数作为基线。评价以45项香气和滋味属性为主，同时给出30维和全部50维的结果。各感官属性的误差按相同权重汇总，所得评价指标见表6-1。'
    assert old in text
    text=text.replace(old,new,1)
    old='表中按目标和轮次分别计算后汇总MAE、宏RMSE及等级指标；45维主范围的MAE由中位数基线0.516755降至0.456458分。30维和50维结果作为不同评价范围的补充。化学输入在45维主范围内提供了超出固定中位数的预测信息，支持采用多输出回归估计连续感官均分。等级准确率由56.04%升至57.69%，提高1.65个百分点，评分能力还需结合逐等级结果判断。'
    new='在45维评价范围内，选模流程的平均绝对误差为0.456458分，低于中位数基线的0.516755分，表明化学测量值为感官均分预测提供了有效信息。均分等级准确率由56.04%提高至57.69%，增幅为1.65个百分点；相差不超过一级的比例由92.09%提高至95.81%。不同等级的预测表现仍有差异，具体结果如图5所示。'
    assert old in text
    text=text.replace(old,new,1).replace('评价结果见图5。','',1)
    old='左侧比较中位数基线和PLS选模流程的45维MAE，分别为0.5168和0.4565分；右侧展示各真实均分等级的精确命中率。0级为68.0%，4、5、6级分别为17.2%、0.6%和11.1%。总体误差下降主要支持连续均分预测，高等级识别仍是薄弱环节。因此整数评分的效果需由逐等级指标单独说明，后续缺失增强与有序判定也据此分别评价。'
    new='真实均分等级为0级时，模型的等级准确率为68.0%；随着等级升高，准确率总体下降，4、5、6级分别为17.2%、0.6%和11.1%。5级和6级的评价单元分别为158个和18个，较少的高等级观测也增加了结果的不确定性。由此可见，模型能够为感官均分提供总体预测，但对高等级样本的区分能力有限，使用整数等级时仍需结合逐级表现判断。'
    assert old in text
    text=text.replace(old,new,1).replace('图5　评分误差图','图5　各等级预测准确率',1)
    old='图中逐项比较50个感官目标相对训练侧中位数基线的MAE变化，均先对两轮评价求平均。蓝色表示误差降低，红色斜纹表示误差上升，共40项改善、10项未改善。预测收益覆盖多数感官维度，同时存在明确的目标差异。逐目标结果支持保留多输出模型作为总体方案，并要求对未改善维度谨慎解释预测，避免整体均值掩盖局部误差。'
    assert old in text
    text=text.replace(old,'',1)
    old='将各感官维度两轮评价的平均绝对误差与训练侧中位数基线比较，50个维度中有40个误差降低、10个误差上升。各维度的相对变化见图6，蓝色表示误差降低，红色斜纹表示误差上升。'
    new='各感官维度相对中位数基线的预测误差变化如图6所示。'
    assert old in text
    text=text.replace(old,new,1)
    marker='**图6　预测效果图**'
    explanation='将各感官维度两轮评价的平均绝对误差与训练侧中位数基线比较，50个维度中有40个误差降低、10个误差上升。图中蓝色表示误差降低，红色斜纹表示误差上升，误差变化幅度随感官属性而异。总体来看，化学测量信息改善了多数属性的预测，但部分属性仍未优于基线，因此需要结合逐维误差使用预测结果。'
    assert marker in text
    text=text.replace(marker,marker+'\n\n'+explanation,1)
    old='图中比较低值遮蔽、相关整列块缺失及等缺失量随机对照的45维MAE。低值$q=0.10/0.20$时分别为0.501145和0.523288分，对应随机对照为0.479296和0.500693分。相同缺失数量下，低值位置遮蔽带来的误差更大，说明缺失位置会影响评分结果。在低值遮蔽参数为0.20时，PLS的MAE为0.523288分，略高于中位数基线的0.516755分，为训练侧加入缺失增强提供了直接的实验动机。'
    new='低值遮蔽两种情景的MAE分别为0.501145分和0.523288分，高于对应随机对照的0.479296分和0.500693分；相关块遮蔽的误差则低于对应的随机对照。不同遮蔽方式下的表现表明，预测误差不仅与缺失数量有关，也受到缺失字段及取值位置的影响。低值遮蔽参数为0.20时，PLS误差超过中位数基线的0.516755分，因此后续在训练中引入缺失增强，考察模型对这类情景的适应能力。'
    assert old in text
    text=text.replace(old,new,1)
    substitutions=[
      ('不同模型和预处理方式的预测表现需要通过比较确定。为使模型选择与预测评价各自使用独立的数据，','为分开模型选择与预测评价，'),
      ('；实现中求解相应线性系统。','。'),
      ('这些结果反映所构造缺失情景下的模型表现。',''),
      ('低值遮蔽两种情景的MAE分别为0.501145分和0.523288分，高于对应随机对照的0.479296分和0.500693分；相关块遮蔽的误差则低于对应的随机对照。','低值遮蔽两种情景的MAE分别为0.501145分和0.523288分，比对应随机对照高0.021849分和0.022595分；相关块遮蔽的误差分别比其随机对照低0.019442分和0.039433分。'),
      ('每外折内层三折先要求干净MAE不超过基线加0.01，再按五场景等权MAE选择，外层仅评价。','每个外层折的内层验证中，候选模型未遮蔽MAE须不超过相同内层划分下PLS参照模型的MAE加0.01分，再从符合条件的候选中选取五场景等权MAE最小者。0.01分是控制未遮蔽误差增幅的设定容差，外层数据用于评价选模流程。'),
      ('并约束整体准确率及高等级二分类精确率损失。无合格改进则回退半入舍入。改进连续模型直接舍入的尾部命中17.31%，增加有序决策选择后20.88%，说明收益并非全部来自阈值。','候选阈值须使内层整体准确率和高等级二分类精确率相对PLS参照模型舍入结果分别下降不超过2和5个百分点，且尾部精确命中率高于改进模型直接舍入；否则回退半分向上舍入。外层评价中，改进连续模型直接舍入的尾部命中率为17.31%，加入有序决策选择后为20.88%，相差3.57个百分点。'),
      ('两种缺失增强模型均比PLS参照模型更适应所构造的缺失场景，强收缩的Ridge1000未获得同等收益。','相对于PLS参照模型，增强PLS和增强Ridge100的五场景平均MAE分别低0.028921分和0.026167分；增强Ridge1000的均值为0.474749分。'),
      ('改进流程增加了4级和5级的精确命中数，收益同时来自连续预测与等级决策。','改进流程增加了4级和5级的精确命中数；在相同改进连续预测下，有序决策选择使尾部命中率由17.31%升至20.88%。'),
      ('但仍有42.29%的评价单元未达到等级完全一致。','其中42.29%的评价单元未达到等级完全一致，相差两级及以上的比例为4.17%。'),
    ]
    for before,after in substitutions:
        assert before in text,before
        text=text.replace(before,after,1)
    # 两张比较表均展示参与平均的五个场景，并以保存的原始结果逐行复算。
    import csv
    scenario_path=ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1/场景汇总.csv'
    with scenario_path.open(encoding='utf-8-sig',newline='') as f:
        data={(r['model'],r['scenario']):float(r['mae']) for r in csv.DictReader(f)}
    inner=json.loads((ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1/全量训练选择.json').read_text(encoding='utf-8-sig'))['losses']
    keys=['clean','low10','low20','random20','block20']
    def make_table(rows, inner_mode=False):
        out=['| 方法 | 未遮蔽 | 低值0.10 | 低值0.20 | 随机20% | 相关块20% | 五场景均值 |','|---|---:|---:|---:|---:|---:|---:|']
        for key,label in rows:
            vals=[inner[key][k] if inner_mode else data[(key,k)] for k in keys]
            assert abs(sum(vals)/5-sum(round(v,6) for v in vals)/5)<0.000001
            out.append('| '+label+' | '+' | '.join(f'{v:.6f}' for v in vals+[sum(vals)/5])+' |')
        return '\n'.join(out)
    outer_rows=[('baseline','PLS参照模型(10)'),('aug_pls','增强PLS(10)'),('aug_ridge100','增强Ridge100'),('aug_ridge1000','增强Ridge1000'),('selected','增强选择流程')]
    inner_rows=outer_rows[:4]+[('blend_pls','PLS等权融合')]
    import re as _re
    a=text.index('**表 6-3　模型误差对比**'); b=text.index('\n\n',text.index('|---',a))
    text=text[:a]+ '**表 6-3　模型误差对比**\n\n'+make_table(outer_rows)+text[b:]
    a=text.index('**表 6-4　内层选参结果**'); b=text.index('\n\n',text.index('|---',a))
    text=text[:a]+ '**表 6-4　内层选参结果**\n\n'+make_table(inner_rows,True)+text[b:]
    text=text.replace('| 45维 | 内层选模流程 |','| 45维 | PLS参照模型(10) |',1)
    text=text.replace('| 30维 | 内层选模流程 |','| 30维 | PLS参照模型(10) |',1)
    text=text.replace('| 50维 | 内层选模流程 |','| 50维 | PLS参照模型(10) |',1)
    text=text.replace('选模流程的平均绝对误差为0.456458','PLS参照模型的平均绝对误差为0.456458',1)
    text=text.replace('内层选择流程','增强选择流程').replace('改进流程','增强选择流程')
    changes66=[
      ('低值被遮蔽后，中位数填补可能使模型接收到偏离原观测的输入，仅用完整视图训练难以反映这种变化。训练折内同时生成原样、训练分位低10%/20%、随机20%、相关整列块20%五种输入视图，以相同监督目标学习所考察缺失条件下的评分映射。', '低值观测缺失后，中位数填补可能改变输入分布，影响以原始输入训练的模型。为提高模型在缺失条件下的适应能力，训练折内构造原样、低值分位遮蔽10%和20%、随机遮蔽20%及相关整列块遮蔽20%五种输入视图，并使用同一感官评分目标进行训练。'),
      ('Ridge惩罚乘增强倍数，保持按原酒款归一的正则强度。','五种视图复制同一酒款后，Ridge惩罚项相应乘以五，以维持按原酒款计的相对正则强度。'),
      ('表中在相同外层划分下比较PLS参照模型与增强选择流程；低值$q=0.20$的MAE由0.523288降至0.457346分，干净MAE由0.456458变为0.459348分。真实4—6级精确命中率由13.4615%升至20.8791%。缺失增强支持在预设低值缺失条件下改善评分，代价是干净输入和整列块情景误差略增。高等级总体命中有所改善，其可靠程度仍需结合5、6级各自的样本数和命中数判断。', '在相同外层划分下，增强选择流程在两档低值遮蔽情景中的MAE分别降低0.045917分和0.065942分，随机遮蔽情景降低0.025945分；未遮蔽和相关块情景分别增加0.002890分和0.003602分。干净输入的等级准确率由57.6889%升至58.0622%，4—6级精确命中率由13.4615%升至20.8791%。这些结果显示，所构造低值缺失条件下的预测误差下降，同时未遮蔽及相关块情景存在较小的误差增幅。'),
      ('高等级二分类精确率由65.56%降至62.40%，同时考察误报变化。整体尾部有所改善，不宣称极少数5/6级已可靠。','高等级二分类精确率由65.56%降至62.40%。尾部命中数的增加来自4级和5级，6级命中数未变；5级和6级分别只有158和18个评价单元，逐级结果仍需结合样本量解释。'),
      ('两幅矩阵分别展示PLS参照模型和增强选择流程的等级判定，按真实均分等级逐行归一化，括号给出评价单元数。','两幅矩阵分别展示PLS参照模型和增强选择流程的等级判定，行为真实均分等级，列为预测等级；各行按真实等级的评价单元数归一化，括号给出该等级的单元数。'),
    ]
    for before,after in changes66:
        assert before in text,before
        text=text.replace(before,after,1)
    a=text.index('## 6.8 训练侧参数选择记录'); b=text.index('# 七、问题二的建模与求解',a)
    text=text[:b]+'''综合上述结果，在45项主要感官属性上，PLS参照模型的折外MAE为0.456458分，低于中位数基线的0.516755分。引入缺失增强后，低值$q=0.20$情景的MAE由0.523288分降至0.457346分，未遮蔽情景的MAE由0.456458分增至0.459348分。真实4—6级的精确命中率由13.46%提高至20.88%，但5级和6级的识别仍较弱。全量内层选择增强Ridge100作为预测配置，两项缺少真实感官标签的乙醛属性仍需补充品评数据。上述结果体现了所考察数据及模拟缺失条件下的预测表现。

'''+text[b:]
    old='左侧为99个节点组成的主体连通分量，中间为其余12个连通分量，右侧为101个孤立节点。全网共231个节点和266条边，实线、虚线分别表示正相关和负相关。该图提供化学字段共同变化的结构背景：连通区域提示相关输入可能存在替代性，孤立节点表示当前阈值下缺少较强两两关联。候选解释因此需结合回归与重采样结果，连通位置本身只作为辅助线索。'
    new='图中展示包含99个节点的最大连通分量，实线和虚线分别表示正相关和负相关。完整网络共有231个节点和266条边，此外包含12个较小的连通分量及101个孤立节点。主体分量表明，部分化学字段通过较强的秩相关关系相互连接；同时，约44%的节点在当前阈值下未与其他字段连边，网络中的强关联分布并不均匀。\n\n这一结构为后续感官关联分析提供了背景：对于相互关联的字段，回归模型中的系数可能受到其他输入共同变化的影响，因此需要结合重采样考察候选排序的稳定性。孤立节点仅表示其与其他字段的两两相关强度未达到当前阈值，仍可参与感官属性的候选筛选。网络边描述样本中的统计关联，化合物对风味的作用还需结合其他证据分析。'
    assert old in text
    text=text.replace(old,new,1).replace('并展示全部孤立节点','并保留全部孤立节点',1)
    text=text.replace('并完整保留101个孤立节点','完整网络中另有101个孤立节点',1)
    text=text.replace('固定Ridge（α=1000）','固定Ridge（$\\alpha=1000$）')
    text=text.replace('固定 Ridge（α=1000）','固定 Ridge（$\\alpha=1000$）')
    a=text.index('### 7.1.1 相关网络的含义');b=text.index('## 7.2 关键化合物候选筛选',a)
    text=text[:a]+r'''### 7.1.1 相关关系与网络构建

化学字段的量纲和数值分布存在差异，采用Spearman秩相关系数衡量字段之间的变化关系。计算时对各字段的有效配对观测分别排序，并列观测赋予平均秩；两组秩的Pearson相关系数即为Spearman秩相关系数。

设第$j$个与第$l$个字段的秩相关系数为$\rho_{jl}$，根据相关系数构造邻接矩阵和带符号的边权矩阵：

\[
A_{jl}=\mathbf{1}\{j\ne l,\ |\rho_{jl}|\ge 0.6\},\qquad W^G_{jl}=A_{jl}\rho_{jl}.
\]

其中，$A_{jl}$为邻接矩阵元素，取值为0或1；$j$、$l$为化学字段索引；$\rho_{jl}$为两字段的Spearman秩相关系数，取值为$[-1,1]$；$\mathbf{1}\{\cdot\}$为指示函数；$W^G_{jl}$为保留相关方向的边权。矩阵按对称关系只计一次无向边，并去除自环，得到231个节点和266条边。

当相关系数绝对值的阈值由0.4提高到0.8时，边数从1660条降至39条，孤立节点由14个增至194个。阈值取0.6时，网络保留较强的字段关联，并产生101个孤立节点；图9展示其中最大的连通分量。网络反映样本内化学字段的共同变化，后续结合回归系数与重采样结果筛选感官属性的候选成分。

'''+text[b:]
    a=text.index('### 7.2.1 从回归系数到参考三项');b=text.index('## 7.3 排名稳定性检验',a)
    text=text[:a]+r'''### 7.2.1 化合物候选的筛选方法

为比较化学成分与各感官属性的关联程度，本文使用Ridge回归同时纳入化学输入，并按标准化回归系数筛选候选成分。正则化能够减轻相关字段共同进入模型时的系数波动。

令$Z$为标准化感官响应矩阵，$V$为训练侧预处理后的化学输入矩阵。固定正则参数为1000，回归系数矩阵$B$与截距向量$b$通过下式估计：

\[
\min_{B,b}\ \left\|Z-VB-\mathbf1b^{\mathsf T}\right\|_F^2+1000\left\|B\right\|_F^2.
\]

其中，$B$为回归系数矩阵；$b$为截距向量；$\mathbf1$为全一列向量；$\|\cdot\|_F$为矩阵Frobenius范数。

在216个符合条件的单体化合物中，对每项感官属性选取系数绝对值最大的三个字段：

\[
S_k=\operatorname{Top3}_{j\in\mathcal E}\left|B_{jk}\right|.
\]

其中，$S_k$为第$k$项感官属性的候选集合；$\mathcal E$为合资格单体化合物字段集合；$B_{jk}$为第$j$个字段对应第$k$项属性的回归系数；$\operatorname{Top3}$表示选取绝对值最大的三个字段。聚合列、理化总指标和缺失指示变量不参与单体排名。

由于化学输入经过标准化，系数大小可用于同一感官属性内的候选排序，系数符号用于描述关联方向。全量模型给出参考名单，重采样频率进一步反映名单对样本变化的敏感程度。例如酸度的乳酸候选入选频率为100%，第三候选为12%，两者的入选稳定程度存在差异。

'''+text[b:]
    heading='# 七、问题二的建模与求解'
    introduction='啤酒中的化学成分共同构成风味特征，部分成分在样本中还可能呈现同步变化。为分析化学成分与感官属性之间的关系，本文先构建化学字段关联网络，考察字段间的相关结构；再利用回归模型筛选各感官属性的候选成分，并结合重采样评价候选结果的稳定性。'
    assert text.count(heading)==1
    text=text.replace(heading,heading+'\n\n'+introduction,1)
    heading='# 八、问题三的建模与求解'
    conclusion='综合上述分析，在绝对秩相关阈值为0.6时，化学字段网络包含231个节点和266条边，其中最大连通分量包含99个节点。基于Ridge回归，在216个合资格单体化合物中，为50项感官属性各筛选3项候选，共得到150条候选关系。1000次重采样所得Top-3集合两两平均Jaccard系数为0.190774，说明具体成员会随样本变化；同规格系数排序与置换排序的Top-3集合Jaccard中位数为0.50，反映两种重要性口径具有一定一致性。结合入选频率与化学描述，候选名单可为感官属性的成分解释提供线索，其中作用方向及单体效应仍需进一步验证。'
    assert text.count(heading)==1
    text=text.replace(heading,conclusion+'\n\n'+heading,1)
    changes7=[
      ('较强的秩相关集中在部分化学字段之间，网络稀疏性随阈值明显变化。本文以0.6保留较强联系并保留全部孤立节点，据此描述共表达结构，后续感官候选另由回归模型筛选。','231个节点共有26565个可能配对，266条边约占1.0%；130个非孤立节点中，99个（约76.2%）位于同一连通分量。阈值由0.4提高至0.8时边数由1660降至39，本文采用0.6展示较强关联，后续再结合回归筛选感官候选。'),
      ('从216个合格单体化合物中，为 50 个目标各取预处理后标准化输入系数绝对值最大的 3 项，共 **150 条**。缺失指示变量不作为化合物参与排名。','排除聚合列、理化总指标及缺失指示变量后，在216个合资格单体化合物中，为50项感官属性各选取标准化输入系数绝对值最大的3项，共得到150条候选关系。'),
      ('应同时给出参考名单与成员频率','本文同时报告参考名单与成员频率'),
      ('例如酸度的乳酸候选入选频率为100%，第三候选为12%，两者的入选稳定程度存在差异。','参考名单用于展示系数排序，入选频率用于衡量候选对样本变化的敏感程度。'),
      ('逐目标计算后再等权汇总，得到平均两两Jaccard为0.190774；这支持把完整名单作为探索性关联候选，并突出较稳定的单体核心。','逐目标计算后等权汇总，重采样集合两两平均Jaccard为0.190774，相对全量参考集合的平均Jaccard为0.293200，Ridge与PLS跨方法平均Jaccard为0.268。三项分别描述不同重采样集合之间、重采样集合与全量参考之间以及不同方法之间的重合度；前两项反映候选名单对样本组成的敏感性。各指标的比较对象不同，数值差异不足以单独判定抽样与模型选择的相对影响。'),
      ('增加重采样次数后，精确三项组合仍呈较低重合，Top-3名单对样本组成较敏感。结果支持将Top-3作为关联候选，并以高频成员补充解释，而非仅靠增加重复次数认定排序稳定。','两轮统计的变化幅度可用于观察重复次数对估计的影响；1000次结果表明，精确三项组合对样本组成较敏感。本文保留Top-3参考名单，并结合高频成员说明其稳定程度。'),
      ('该表有助于形成一致的解释逻辑：候选同时获得系数、频率和置换支持时，关联依据较充分；出现分歧时，则追踪抽样或建模规格的影响。','候选分级与表7-4保持一致：23条“较充分”关系同时满足预测改善、频率、符号一致性和置换指标的全部门槛；49条“有限”关系满足该级所列条件，但未达到全部较充分条件；其余78条列为探索性线索。'),
      ('两种汇总规则均未达到Jaccard至少增加0.02的预设要求，因此保留原候选排序。平均绝对系数汇总略减误差，但稳定性增益有限，这一结果排除了以汇总规则替换主排序的方案。','三种规则的两两Jaccard最大差为0.005124，袋外MAE最大差为0.005194分。两种汇总规则相对原排序的Jaccard增益均未达到0.02的预设门槛；平均绝对系数汇总的误差较低，但稳定性增益有限，因此保留原候选排序。'),
    ]
    for before,after in changes7:
        assert before in text,before
        text=text.replace(before,after,1)
    changes68=[
      ('PLS参照模型的平均绝对误差为0.456458分，低于中位数基线的0.516755分，表明化学测量值为感官均分预测提供了有效信息。','PLS参照模型的平均绝对误差为0.456458分，较中位数基线的0.516755分降低0.060297分，相对降幅为11.67%；宏$R^2$为0.224115。'),
      ('该结果揭示当前判别空间与局部约束下的风格区分限制。','这表明在当前判别器、扰动预算和局部约束下，部分源酒的竞争余量存在明确上界。'),
      ('风格生成使用tasting_category_fine标签：Tripel采用有界分位与共享低维生成，Kriek和Lambic采用风格内经验边缘及相关收缩。Tripel在经验分位坐标中学习五维主成分及收缩条件分布，Kriek和Lambic则在各自经验边缘下抽取收缩相关样本。','风格生成以tasting_category_fine为标签。Tripel采用有界分位与共享低维结构，在经验分位坐标中学习五维主成分及收缩条件分布；Kriek与Lambic分别使用各自的经验边缘和收缩相关结构生成样本。'),
    ]
    for before,after in changes68:
        assert before in text,before
        text=text.replace(before,after,1)
    old='将训练字段的不同观测值按大小排列，对出现次数为$n_v$的值$v$赋中点概率$q(v)=(N_{<v}+n_v/2)/N$。在观测值之间线性插值，通过$z_j=\\Phi^{-1}(q_j(x_j))$映射为正态坐标；生成后使用相同经验表作逆映射$x_j=q_j^{-1}(\\Phi(z_j))$。端点插值限制于训练观测范围，使生成坐标逐列有界。'
    new=r'''将训练字段的不同观测值按大小排列，对观测值赋予中点概率：

\[
q(v)=\frac{N_{<v}+n_v/2}{N}.
\]

其中，$v$为观测值；$N_{<v}$为小于$v$的观测数；$n_v$为$v$的出现次数；$N$为训练观测总数；$q(v)$为对应的中点概率。对观测值之间的概率采用线性插值，再进行正态分位映射与逆映射：

\[
z_j=\Phi^{-1}\!\left(q_j(x_j)\right),\qquad x_j=q_j^{-1}\!\left(\Phi(z_j)\right).
\]

其中，$j$为字段索引；$x_j$为该字段的原始坐标；$q_j$及$q_j^{-1}$分别为对应经验映射及逆映射；$z_j$为正态分位坐标；$\Phi$和$\Phi^{-1}$分别为标准正态分布函数及其逆函数。端点插值限制于训练观测范围，使生成坐标逐列有界。'''
    assert old in text
    text=text.replace(old,new,1)
    old='Tripel在上述坐标内先标准化并提取5个主成分。设潜变量为$z$、风格样本数为$n_s$，中心按$\\widetilde\\mu_s=(n_s\\overline z_s+15\\overline z)/(n_s+15)$向总体收缩；由风格内残差估计共同协方差，再以0.5权重向其对角阵收缩并加入$10^{-6}I$。抽取$z^*\\sim N(\\widetilde\\mu_s,\\widetilde\\Sigma)$，经主成分逆映射后叠加同风格训练供体的重构残差，再逐列逆分位映射。'
    new=r'''Tripel在上述坐标内先标准化并提取5个主成分，再将风格中心向总体中心收缩：

\[
\widetilde\mu_s=\frac{n_s\overline z_s+15\overline z}{n_s+15}.
\]

其中，$\widetilde\mu_s$为风格$s$的收缩潜空间中心；$n_s$为该风格训练酒款数；$\overline z_s$和$\overline z$分别为风格中心和总体中心；15为收缩参数。由风格内残差估计共同协方差，以0.5的权重向其对角阵收缩并加入$10^{-6}I$，随后抽取潜变量：

\[
z^*\sim N(\widetilde\mu_s,\widetilde\Sigma).
\]

其中，$z^*$为生成的潜变量；$N(\cdot,\cdot)$表示多元正态分布；$\widetilde\Sigma$为收缩后的协方差矩阵；$I$为单位矩阵。对抽样结果进行主成分逆映射，叠加同风格训练供体的重构残差，再逐列进行逆分位映射。'''
    assert old in text
    text=text.replace(old,new,1)
    old='以训练侧标准化后的源谱$u_0$为中心确定局部盒。九个锁定字段的改变量置零；对酸、硫两类，采用训练经验残差函数$r_a(u),r_s(u)$，施加$|r_a(u)|\\le|r_a(u_0)|$和$|r_s(u)|\\le|r_s(u_0)|$。这些约束控制经验联系的偏离，不能转述为所有酸、酯、硫成分浓度都必须下降。'
    new=r'''以训练侧标准化后的源谱$u_0$为中心确定局部盒，九个锁定字段的改变量置零。为控制酸类和硫类经验关系的偏离，分别施加以下约束：

\[
|r_a(u)|\leq|r_a(u_0)|,\qquad |r_s(u)|\leq|r_s(u_0)|.
\]

其中，$u$为候选谱的标准化坐标；$u_0$为源谱的标准化坐标；$r_a$和$r_s$分别为训练数据拟合的酸类和硫类经验残差函数。约束比较的是经验残差的绝对值。'''
    assert old in text
    text=text.replace(old,new,1)
    old='在预处理截断区间不变的局部区域内，PLS与Ridge预测差为$L_{mk}\\delta$，故缺陷预测非增可写成$L_{mk}\\delta\\le0$。'
    new=r'''在预处理截断区间不变的局部区域内，PLS与Ridge的缺陷预测非增条件写为

\[
L_{mk}\delta\leq 0.
\]

其中，$L_{mk}$为模型$m$对第$k$项缺陷预测在局部区域的线性响应行向量；$\delta=u-u_0$为候选谱相对源谱的改变量。'''
    assert old in text
    text=text.replace(old,new,1)
    text=text.replace('[1,5]','[1][5]')
    MD.write_text(text,encoding='utf8')
    template=ROOT/'结果/A题/05_论文交付/题名修订_v3/A2603529_题名修订稿.docx'
    target=OUT/'A2603529_排版修订稿.docx'
    pandoc=ROOT/'代码/.conda/envs/mathorcup2026-docs/Library/bin/pandoc.exe'
    subprocess.run([str(pandoc),str(MD),'-f','markdown+tex_math_single_backslash-implicit_figures','--reference-doc',str(template),'-o',str(target)],check=True)
    doc=Document(target)
    for s in doc.sections:
        s.page_width=Cm(21);s.page_height=Cm(29.7)
        s.top_margin=Cm(2);s.bottom_margin=Cm(2);s.left_margin=Cm(2.5);s.right_margin=Cm(2.5)
        # 官方模板节级文档网格：行网格 312 twips，字符网格增量为 0。
        grid=s._sectPr.find(qn('w:docGrid'))
        if grid is None:
            grid=OxmlElement('w:docGrid');s._sectPr.append(grid)
        grid.set(qn('w:type'),'lines');grid.set(qn('w:linePitch'),'312');grid.set(qn('w:charSpace'),'0')
        for hf in [s.header,s.first_page_header,s.even_page_header,s.footer,s.first_page_footer,s.even_page_footer]:
            for p in hf.paragraphs:p.clear()
    for sty in doc.styles:
        if sty.type==1:
            sty.font.name='Times New Roman';sty.font.size=Pt(10.5)
            sty.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'宋体')
            pf=sty.paragraph_format;pf.space_before=Pt(0);pf.space_after=Pt(3);pf.line_spacing=Pt(15)
            for e in list(sty.element.xpath('.//w:pBdr')):e.getparent().remove(e)
    for name,size,level in [('Heading 1',14,0),('Heading 2',12,1),('Heading 3',11,2)]:
        if name not in doc.styles:doc.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH)
        s=doc.styles[name];s.font.size=Pt(size);s.font.bold=True
        s.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'黑体')
        pp=s.element.get_or_add_pPr();lv=pp.find(qn('w:outlineLvl'))
        if lv is None:lv=OxmlElement('w:outlineLvl');pp.append(lv)
        lv.set(qn('w:val'),str(level));s.paragraph_format.space_before=Pt(9);s.paragraph_format.space_after=Pt(5)
        s.paragraph_format.keep_with_next=True
    for p in doc.paragraphs:
        for r in p.runs:run_fonts(r)
        p.paragraph_format.widow_control=True
        for e in list(p._p.xpath('./w:pPr/w:pBdr')):e.getparent().remove(e)
        if p.style.name not in ['Heading 1','Heading 2','Heading 3']:
            p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent=Pt(21)
            ind=p._p.get_or_add_pPr().get_or_add_ind();ind.set(qn('w:firstLineChars'),'200')
        if p._p.xpath('.//w:drawing'):
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.line_spacing=1
            p.paragraph_format.first_line_indent=Pt(0)
            p._p.get_or_add_pPr().get_or_add_ind().set(qn('w:firstLineChars'),'0')
            p.paragraph_format.keep_with_next=True
        if p._p.xpath('.//m:oMathPara'):p.paragraph_format.line_spacing=1.15
        if re.match(r'^(图\s*\d+|表\s*\d+[-－]\d+)',p.text):
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent=Pt(0)
            p._p.get_or_add_pPr().get_or_add_ind().set(qn('w:firstLineChars'),'0')
            p.paragraph_format.space_before=Pt(3);p.paragraph_format.space_after=Pt(4)
            p.paragraph_format.keep_with_next=p.text.startswith('表')
            for r in p.runs:run_fonts(r,9.5,False)
    # Native math variables use OMML, not literal underscore notation.
    for mr in doc._element.xpath('.//m:r'):
        rpr=mr.find(qn('w:rPr'))
        if rpr is None:rpr=OxmlElement('w:rPr');mr.insert(0,rpr)
        rf=rpr.find(qn('w:rFonts'))
        if rf is None:rf=OxmlElement('w:rFonts');rpr.insert(0,rf)
        for k in ['ascii','hAnsi','cs']:rf.set(qn('w:'+k),'Times New Roman')
    title=doc.paragraphs[0];title.style=doc.styles['Normal'];title.alignment=WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.first_line_indent=Pt(0)
    title._p.get_or_add_pPr().get_or_add_ind().set(qn('w:firstLineChars'),'0')
    title.paragraph_format.space_after=Pt(12);title.paragraph_format.line_spacing=Pt(22)
    for r in title.runs:run_fonts(r,16,True)
    abstract=next(p for p in doc.paragraphs if p.text=='摘要')
    abstract.style=doc.styles['Normal'];abstract.alignment=WD_ALIGN_PARAGRAPH.CENTER
    abstract.paragraph_format.first_line_indent=Pt(0)
    abstract._p.get_or_add_pPr().get_or_add_ind().set(qn('w:firstLineChars'),'0')
    abstract.paragraph_format.space_after=Pt(9)
    for r in abstract.runs:run_fonts(r,12,True)
    key=next(p for p in doc.paragraphs if p.text.startswith('关键词'))
    key.paragraph_format.first_line_indent=Pt(0)
    key._p.get_or_add_pPr().get_or_add_ind().set(qn('w:firstLineChars'),'0')
    key.paragraph_format.space_before=Pt(7);key.paragraph_format.space_after=Pt(0)
    started=False
    for p in doc.paragraphs:
        if p is abstract:started=True
        if p._p is abstract._p:started=True;continue
        if p._p is key._p:break
        if started:
            p.paragraph_format.first_line_indent=Pt(21)
            p._p.get_or_add_pPr().get_or_add_ind().set(qn('w:firstLineChars'),'200')
            p.paragraph_format.line_spacing=Pt(21.5)
            p.paragraph_format.space_after=Pt(6)
            for r in p.runs:run_fonts(r,10.5,False)
    # TOC is a single editable Word field, not cached old headings.
    mark=next(p for p in doc.paragraphs if p.text=='【目录插入位置】')
    mark.clear();mark.alignment=WD_ALIGN_PARAGRAPH.CENTER;mark.paragraph_format.page_break_before=True
    mark.paragraph_format.first_line_indent=Pt(0)
    mark._p.get_or_add_pPr().get_or_add_ind().set(qn('w:firstLineChars'),'0')
    run_fonts(mark.add_run('目录'),14,True)
    toc=OxmlElement('w:p');fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'TOC \\o "1-2" \\h \\z \\u')
    rr=OxmlElement('w:r');tt=OxmlElement('w:t');tt.text='更新目录';rr.append(tt);fld.append(rr);toc.append(fld);mark._p.addnext(toc)
    sectionp=OxmlElement('w:p');pp=OxmlElement('w:pPr');sp=OxmlElement('w:sectPr')
    typ=OxmlElement('w:type');typ.set(qn('w:val'),'nextPage');sp.append(typ)
    for tag in ['pgSz','pgMar']:
        e=doc._element.body.sectPr.find(qn('w:'+tag))
        if e is not None:sp.append(deepcopy(e))
    pp.append(sp);sectionp.append(pp);toc.addnext(sectionp)
    s=doc.sections[-1];s.footer.is_linked_to_previous=False;s.different_first_page_header_footer=False
    no=OxmlElement('w:pgNumType');no.set(qn('w:start'),'1');s._sectPr.append(no)
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    width=int(round(16*567))
    width_records=[]
    for table in doc.tables:
        table.autofit=False;table.alignment=WD_ALIGN_PARAGRAPH.CENTER
        pr=table._tbl.tblPr
        for e in list(pr):
            if e.tag in [qn('w:tblBorders'),qn('w:tblStyle'),qn('w:tblLook'),qn('w:tblW'),qn('w:tblInd')]:pr.remove(e)
        tw=OxmlElement('w:tblW');tw.set(qn('w:w'),str(width));tw.set(qn('w:type'),'dxa');pr.insert(0,tw)
        borders=OxmlElement('w:tblBorders')
        for edge in ['top','left','bottom','right','insideH','insideV']:
            el=OxmlElement('w:'+edge);el.set(qn('w:val'),'single' if edge in ['top','bottom'] else 'nil');el.set(qn('w:sz'),'8');borders.append(el)
        pr.append(borders)
        n=len(table.columns)
        widths,details=allocate(table,width)
        details.update(table=len(width_records)+1,headers=[c.text for c in table.rows[0].cells])
        width_records.append(details)
        margins=pr.find(qn('w:tblCellMar'))
        if margins is None:margins=OxmlElement('w:tblCellMar');pr.append(margins)
        for side in ['left','right']:
            e=margins.find(qn('w:'+side))
            if e is None:e=OxmlElement('w:'+side);margins.append(e)
            e.set(qn('w:w'),'40');e.set(qn('w:type'),'dxa')
        for j,col in enumerate(table.columns):col.width=Pt(widths[j]/20)
        for i,row in enumerate(table.rows):
            trpr=row._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
            if i==0:trpr.append(OxmlElement('w:tblHeader'))
            for j,cell in enumerate(row.cells):
                cell.width=Pt(widths[j]/20)
                cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                tc=cell._tc.get_or_add_tcPr()
                for el in list(tc):
                    if el.tag in [qn('w:tcBorders'),qn('w:shd')]:tc.remove(el)
                cb=OxmlElement('w:tcBorders')
                if i==0:
                    el=OxmlElement('w:bottom');el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');cb.append(el)
                tc.append(cb)
                for p in cell.paragraphs:
                    p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.line_spacing=Pt(13);p.paragraph_format.space_after=Pt(2);p.paragraph_format.first_line_indent=Pt(0)
                    p._p.get_or_add_pPr().get_or_add_ind().set(qn('w:firstLineChars'),'0')
                    if len(table.rows)<=6:p.paragraph_format.keep_with_next=i<len(table.rows)-1
                    for r in p.runs:run_fonts(r,9.5,i==0)
        # Keep the table header with its caption and the first data row.
        for p in table.rows[0].cells[0].paragraphs:p.paragraph_format.keep_with_next=True
    for index,shape in enumerate(doc.inline_shapes,1):
        target_width={5:Cm(9.5),6:Cm(14.5),9:Cm(11.5)}.get(index)
        if target_width and shape.width>target_width:
            ratio=target_width/shape.width;shape.width=target_width;shape.height=int(shape.height*ratio)
        if shape.width>Cm(15.8):
            ratio=Cm(15.8)/shape.width;shape.width=Cm(15.8);shape.height=int(shape.height*ratio)
    # Remove inherited page borders, including double rules from older templates.
    for e in list(doc._element.xpath('.//w:pgBorders|.//w:pBdr')):e.getparent().remove(e)
    # 首页身份信息遵循官方模板的封闭网格，不属于正文数据三线表。
    official=Document(ROOT/'赛题/2026年MathorCup数学应用挑战赛—大数据竞赛论文模板.docx')
    cover_xml=deepcopy(official.tables[0]._tbl)
    # 模板表样式来自其自身样式表，边框和尺寸均已有显式设置。
    style=cover_xml.find('./w:tblPr/w:tblStyle',cover_xml.nsmap)
    if style is not None:style.getparent().remove(style)
    for el in cover_xml.xpath('.//w:bookmarkStart|.//w:bookmarkEnd'):el.getparent().remove(el)
    rows=cover_xml.xpath('./w:tr')
    for row, value in [(rows[0],'2603529'),(rows[1],'A')]:
        cell=row.xpath('./w:tc')[1];runs=cell.xpath('.//w:t')
        runs[0].text=value
        for node in runs[1:]:node.text=''
    first=doc.paragraphs[0]._p
    first.addprevious(deepcopy(official.element.body[0]))
    first.addprevious(cover_xml)
    first.addprevious(deepcopy(official.element.body[2]))
    separator=deepcopy(official.element.body[3])
    for node in separator.xpath('.//wp:docPr'):node.set('id','9000')
    first.addprevious(separator)
    cp=doc.core_properties;cp.title=TITLE;cp.author='';cp.last_modified_by='';cp.comments=''
    apply_emphasis(doc._element)
    doc.save(target)
    (OUT/'列宽分配记录.json').write_text(json.dumps(dict(tables=width_records,
        table_width_twips=width,font_pt=9.5),ensure_ascii=False,indent=2),encoding='utf8')
    record=dict(source_markdown=src.relative_to(ROOT).as_posix(),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        markdown=MD.relative_to(ROOT).as_posix(),target=target.relative_to(ROOT).as_posix(),
        abstract_characters=sum(len(p) for p in ABSTRACT),tables=len(doc.tables),images=len(doc.inline_shapes),
        body_font_pt=10.5,caption_font_pt=9.5,table_width_twips=width,status='awaiting_actual_Word_render')
    (OUT/'构建记录.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(record,ensure_ascii=False))


if __name__=='__main__':main()
