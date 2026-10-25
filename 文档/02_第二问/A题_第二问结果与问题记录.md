# 第二小问结果、化学解释与问题记录

> 2026-10-26最新增补：[因果证据补强与论证修正](A题_因果证据补强与论证修正.md)。三组外部加标配对再分析、150条原量表调整敏感性和独立核验已完成；46条候选对所设调整敏感。单体因果未识别，原Top-3不重排；当前交付表位于`因果证据补强_v2`，下文保留原统计版本。

> 评分版本更新：第一问已完成[真实0–6量表重建模](../01_第一问/A题_真实0至6评分来源核实与交付.md)。本页Top-3和稳定性仍对应旧Z目标及其解释模型，不能视为新原量表PLS模型的解释结果；若统一解释对象，需要重算。

> 2026-10-25复盘补充：全量Ridge系数/固定配置bootstrap与折外选模流程的置换诊断不是同一模型层次。已补算固定Ridge在原划分上的预测表现，并保留原Top-3，详见[逐题复盘与修正](../00_综合规划与审查/A题_逐题复盘核查与修正_20261025.md)。

> 本轮审查修正：后续统一读取[当前交付表](../../结果/A题/02_化合物风味分析/审查统一_v1/逐维Top3_当前统一交付.csv)。已补算1000次集合Jaccard并显式区分200次历史值；两两平均Jaccard为0.190774，说明多数目标集合仍不稳定。直接重算置换损失及修正过程见[阶段审查](../00_综合规划与审查/A题_第一二问阶段审查与修正记录.md)。

> 当前增补：1000次条件bootstrap、相关组稳定性及20条化学证据复审已执行并核验，详见[持续改进结果](../00_综合规划与审查/A题_第一二问持续改进结果.md)。分级总数仍20/47/83，但10条个体等级变化；本文保留200次初始版本作为历史记录。解释参照仍为稳健_v2，不自动切换为新的保守预测候选。

2026-10-24，版本q2-association-v1。**已执行50维Top-3筛选、200次bootstrap、Ridge/PLS对照、10折外层模型×5次逐变量置换、训练侧相关组置换与风格敏感性分析。** 交付的是统计关联候选和可追溯证据；目前证据不支持把全部150项称为已经证实的关键致因物。

## 1. 先核对身份与数据语义

231个测量节点全部一一映射，其中19个希腊字母乱码修复。全部26,565对相关值与按1.csv重算的Spearman一致，最大绝对差6.67×10⁻¹⁶以内；Pearson最大差约1.123。故依据实际数值使用Spearman，并保留题面Pearson/说明Spearman的冲突记录。

主图阈值|ρ|≥0.6，得到231节点、266条边、101个孤立节点。节点包含化学及理化测量；216项可进入单体候选，15项因汇总量、理化量或未确定身份排除。阈值是预先指定的展示规则；不存在把高中心性直接当作每维重要性的步骤。

![化合物相关网络](../../结果/A题/02_化合物风味分析/关联_v1/图表/化合物相关网络.png)

图注建议：全231节点均保留；左侧为99节点的最大连通分量，右上为其余非孤立小分量，右下规则点阵为101个孤立点。分区仅改善可读性，位置没有空间或反应方向含义。大小随节点度变化；蓝/灰区分可选化合物与辅助测量，实线蓝/虚线橙分别表示正/负相关。1–8仅为高连接节点查表编号，参见[节点位置及编号](../../结果/A题/02_化合物风味分析/关联_v1/图节点位置及编号.csv)，不是感官重要性排名。

![相关阈值敏感性](../../结果/A题/02_化合物风味分析/关联_v1/图表/相关阈值敏感性.png)

图注建议：从0.4提高至0.8，边数1660降至39、孤立节点14升至194，说明网络稀疏性高度依赖阈值；不可只展示主图就声称发现唯一稳定网络。

## 2. 核心统计结果及可信度

按预先规则在稳健模型的处理后输入坐标中，以绝对系数选每维前三名；bootstrap每次重新拟合预处理但固定模型参数。150项中统计证据较充分20项、有限47项、探索性/低稳定83项。平均跨方法Jaccard=0.268，bootstrap两两平均Jaccard=0.188。这些是描述统计，不是因果概率、显著性或置信区间。

第一问有12个目标未优于中位数；相应候选已降级处理。共有14项在风格调整后相关变号、43项相关绝对值降至总体一半以下。风格内去均值只是一项描述性敏感性检验，22类中部分样本很少，不能声称已消除全部混杂。

![逐维候选稳定性](../../结果/A题/02_化合物风味分析/关联_v1/图表/逐维候选稳定性.png)

图注建议：左侧为参照Top-1/2/3在200次bootstrap中的入选频率；右侧为重采样两两集合与Ridge/PLS集合相似度。列是参照排名，不是每次重采样排名。低一致性如实保留。

## 3. 完整逐维结果

以下名称来自8.xlsx并修复字符编码；完整系数、方向、置换增量、质量状态及证据行号见[150条证据卡](../../结果/A题/02_化合物风味分析/关联_v1/逐维Top3与化学证据卡.csv)。Aroma/Taste45维为任务覆盖主体，Palate/Overall5维为扩展。另两项表单乙醛感官指标无对应监督值，明确不给出伪Top-3。

| 目标 | Top-1（频率） | Top-2（频率） | Top-3（频率） | Ridge/PLS Jaccard |
|---|---|---|---|---:|
| A_malt_all | 2-acetylfuran（85.5%） | Methanethiol（27.0%） | Ethyl furoate（20.0%） | 0.20 |
| A_malt_grain | Car-3-en-2-one（56.0%） | Gamma-nonalactone（40.0%） | 5-methylfurfural（32.5%） | 0.20 |
| A_malt_bread | Furfural（47.0%） | Carbon dioxide（21.5%） | Epicubenol（29.0%） | 0.00 |
| A_malt_cara | 2-acetylfuran（54.0%） | Octyl acetate（30.5%） | Sulfur dioxide（27.5%） | 0.20 |
| A_malt_burn | Methylpyrazine（69.0%） | 2-acetylfuran（64.5%） | Methanethiol（12.5%） | 1.00 |
| A_hops_all | Dimethyl sulfide（34.0%） | Methyl heptenone（26.0%） | Ethyl 3-methylbutyrate（20.0%） | 0.20 |
| A_hops_citrus | Methyl heptenone（34.0%） | Geraniol（25.0%） | Terpinolene（15.5%） | 0.20 |
| A_hops_tropical | Dimethyl sulfide（47.5%） | Beta-phellandrene（16.5%） | Ethyl 3-methylbutyrate（8.5%） | 0.20 |
| A_hops_noble | Ethyl octanoate（37.5%） | Ethyl decanoate（29.0%） | Ethyl 2-hexenoate（14.5%） | 0.00 |
| A_hops_woody | Ethyl 2-methylbutyrate（38.0%） | E-ortho-methoxy cinnamaldehyde（17.5%） | Nerol（16.0%） | 0.00 |
| A_esters_all | Acetaldehyde（88.5%） | E-β-ionone（31.0%） | Methylpyrazine（22.5%） | 0.50 |
| A_esters_ethac | Acetaldehyde（46.0%） | E,Z-farnesal（24.5%） | Ethyl acetate（10.5%） | 0.20 |
| A_esters_isoaa | N-hexanol（33.5%） | Ethyl hexadecanoate（17.0%） | Ambroxide（25.0%） | 0.00 |
| A_esters_flower | E-α-ionone（49.0%） | Beta-phellandrene（34.0%） | E-β-ionone（22.0%） | 0.20 |
| A_esters_fruity | Beta-phellandrene（69.0%） | Epicubenol（43.5%） | E-β-ionone（19.5%） | 0.20 |
| F_malt_all | Acetaldehyde（73.0%） | 2-acetylfuran（62.0%） | E-α-ionone（37.5%） | 0.20 |
| F_malt_grain | Diacetyl（35.0%） | Terpinen-4-ol（31.0%） | 3-methyl-2-butenal（24.0%） | 0.00 |
| F_malt_bread | Caryophylla-4,8-dien-5-ol（22.0%） | Carbon dioxide（24.0%） | Terpinen-4-ol（25.0%） | 0.00 |
| F_malt_cara | Acetaldehyde（67.5%） | Isobutyl hexanoate（23.5%） | Octyl acetate（31.5%） | 0.50 |
| F_malt_burn | Methylpyrazine（48.5%） | 2-acetylfuran（47.5%） | Methanethiol（36.5%） | 1.00 |
| F_hops_all | Cis-dihydro-β-terpineol（80.0%） | Ethyl 3-methylbutyrate（50.5%） | Dimethyl sulfide（26.5%） | 0.20 |
| F_hops_citrus | Geosmin（38.5%） | Geraniol（19.0%） | 2-acetylfuran（20.5%） | 0.20 |
| F_hops_tropical | Dimethyl sulfide（35.0%） | Methyl heptenone（32.0%） | Beta-phellandrene（11.5%） | 0.20 |
| F_hops_noble | Cis-dihydro-β-terpineol（43.5%） | 14-hydroxy-α-humulene（35.0%） | Ethyl octanoate（16.0%） | 0.00 |
| F_hops_woody | Manool（53.5%） | Cis-dihydro-β-terpineol（34.5%） | Isobutanol（15.0%） | 0.20 |
| F_esters_all | Acetaldehyde（93.0%） | Epicubenol（32.5%） | Phenethyl alcohol（32.5%） | 0.20 |
| F_esters_ethac | Acetaldehyde（40.0%） | E,Z-farnesal（22.0%） | Glycerol（30.5%） | 0.20 |
| F_esters_isoaa | Acetaldehyde（25.5%） | Phenethyl alcohol（23.0%） | Isoamyl acetate（11.5%） | 0.20 |
| F_esters_flower | Beta-phellandrene（40.0%） | Eucalyptol（30.0%） | Benzyl alcohol（13.0%） | 0.20 |
| F_esters_fruity | Epicubenol（57.0%） | Beta-phellandrene（34.0%） | E-β-ionone（21.5%） | 0.20 |
| acidity | Lactic acid（100.0%） | Acetic acid（76.5%） | Perillyl acetate（11.5%） | 0.50 |
| bitternes | Ethyl octanoate（86.0%） | Cis-dihydro-β-terpineol（73.5%） | Ethyl decanoate（73.0%） | 1.00 |
| sweetness | Ethyl decanoate（53.0%） | Ethyl octanoate（29.0%） | Acetaldehyde（28.0%） | 0.50 |
| X4vg | 4-vinylguaiacol（100.0%） | Terpiryl acetate（30.5%） | Ethyl 3-methylbutyrate（16.0%） | 0.20 |
| diacetyl | Beta-phellandrene（35.0%） | E-β-ionone（15.5%） | Pentyl octanoate（17.5%） | 0.00 |
| dms | Sulfur dioxide（54.0%） | Caryophylla-4,8-dien-5-ol（25.5%） | Z-dihydro-apofarnesal（9.0%） | 0.00 |
| metallic | Ethyl 3-methylbutyrate（60.5%） | Isopentyl butanoate（33.0%） | Methyl heptenone（24.5%） | 0.20 |
| stale_hops | 2-butyl octanoate（33.0%） | E-ortho-methoxy cinnamaldehyde（28.0%） | Gamma-eudesmol（25.0%） | 0.00 |
| t2n | Germacrene D（72.5%） | Isopentyl hexanoate（26.5%） | Glycerol（28.0%） | 0.00 |
| orange | Alpha-terpineol（88.5%） | Limonene（49.0%） | Geraniol（41.5%） | 0.50 |
| coriander | Linalool（74.0%） | Geraniol（49.5%） | Alpha-terpineol（57.0%） | 0.50 |
| clove | Linalool（71.0%） | Eucalyptol（57.5%） | Limonene（47.0%） | 0.50 |
| lactic | Lactic acid（99.5%） | Acetic acid（53.0%） | Ethyl phenylacetate（10.5%） | 1.00 |
| acetic | Lactic acid（98.5%） | Acetic acid（74.0%） | Diethyl sulfide（10.5%） | 0.50 |
| barnyard | Gamma-eudesmol（34.5%） | 2-butyl octanoate（30.0%） | N-propyl acetate（27.5%） | 0.00 |
| alcohol | Acetaldehyde（81.5%） | Ethanol（84.5%） | Ethyl hexanoate（31.0%） | 0.50 |
| aftertaste | Ethyl 3-methylbutyrate（56.0%） | Glycerol（46.5%） | Ethanol（29.5%） | 0.50 |
| body | Glycerol（73.0%） | Acetaldehyde（59.0%） | 3-methyl-2-hexanol（31.0%） | 0.20 |
| co2 | Ethyl octanoate（70.0%） | 3-methyl-2-hexanol（50.5%） | Ethyl hexanoate（33.5%） | 0.00 |
| overall | Ethyl acetate（43.0%） | 2-butyl octanoate（32.5%） | Ethyl hexanoate（6.5%） | 0.00 |

## 4. 化学合理性：支持、冲突和缺口都保留

证据来源为原作者[公开数据及补充表S1](https://zenodo.org/records/10653704)，对应[2024年原始研究](https://doi.org/10.1038/s41467-024-46346-0)。这是来源查证，不使用近期竞赛解题文章。每条候选均记录作者描述、类别、来源、原表行号和本队解释；风味与化学类别对应S1，工艺来源线索对应附件8.xlsx的Sensory thresholds表，行号分列。原作者汇总表并非本队完成的加标或感官干预实验。描述词对照由预定义词典初筛，再对下述典型支持与反例作解释；不得将自动词语匹配称为逐项机理证明。

- **酸感链条较易解释**：acidity的乳酸入选频率100%、乙酸76.5%；作者表分别记载酸/酸味、醋味。可支持酸类与酸感的关联解释，但不能直接推出调配剂量和因果效果。acetic中乳酸比乙酸排名更高，恰说明统计代理和共同发酵来源值得警惕。
- **明确描述也需验证方向**：X4vg对应X4VG的频率100%，作者表记载丁香、烟熏、酚香等，属于名称与风味描述一致的例子。系数方向、预测质量与置换证据仍应同时引用。
- **不能掩饰反例**：clove的三名为linalool、eucalyptol、limonene，原表并没有足以把它们直接论证为丁香风味致因物的描述；且Q1该维变差。orange与coriander即使出现熟悉的萜烯，也不能绕过其预测质量问题。diacetyl的Top-3未包含2,3-butanedione，须写成模型局限而非强行建立机制。
- **工艺代理不等于直接风味**：苦味中乙基辛酸酯、乙基癸酸酯的果香描述不能直接证明苦味作用；用于筛选的IBU混合指标因非单体被排除，排名是在合格单体集合内产生。辅助指标并未从预测模型删除，其完整重要性仍在全变量表中。
- **化学证据缺口**：150项中20项没有现有表中的风味描述。词语匹配只用于透明筛查，未匹配不等于化学上绝无关系；匹配也不证明在啤酒基质或实际浓度下能感知。

## 5. 推导与验证充分性

数学定义、选择规则、稳定性条件和执行顺序见[第二问详细路径](A题_第二小问执行路径.md)。折外模型已重建并逐值核对第一问预测。独立核验从保存数组重算全部入选频率、bootstrap及跨方法Jaccard、置换均值，核对图边与原矩阵、训练侧相关组、附件哈希和Top-3资格；见[独立核验](../../结果/A题/02_化合物风味分析/关联_v1/独立核验.json)。

本轮未新增独立样本；Q1稳健方案受前轮结果启发，Q2最终Top-3在全样本上选出，折外置换只是诊断，不能称为独立的选择后确认检验。单变量置换可能制造不典型化学组合，相关组按训练侧|ρ|≥0.85的连通分量联合置换；组内并非每一对都达到该阈值。结果保留负增量。固定超参数bootstrap未包括重新选择模型的变动。

相关组共形成111个“训练折—组”定义、5550条组—目标诊断记录。[候选相关组辅助解释](../../结果/A题/02_化合物风味分析/关联_v1/候选相关组辅助解释.csv)逐项提供所在相关组的折数和平均联合置换增量。该值只能说明一组信息被打乱时模型的变化，不能分摊成某个单体的贡献；没有相关组的候选保留缺失值而不写成零效应。

## 6. 当前完成边界、问题与下一步

| 项目 | 当前状态 | 下一步与优先级 |
|---|---|---|
| Q1标准化评分预测 | 已复审、补报45维范围、保留失败目标 | 暂停广泛调参；优先核实原始0–6/标准化信息 |
| Q2数据图与统计筛选 | 全50维150项计算和独立复算完成 | 保留完整版本，不为迎合化学常识事后替换排名 |
| 化学论证 | 逐项证据卡完成，存在未支持/缺描述项 | P0先逐条补强较充分统计证据项的原始实验文献、浓度和单位；P1专门解释反例 |
| 稳定性与混杂 | 已报告条件bootstrap、跨方法、折外置换、风格敏感性 | 后续若新增算法或选参需单独版本；不把现有诊断当外部确认 |
| 官方口径缺口 | Pearson/Spearman、约40维/实际目标范围、0–6还原仍待明确 | 单独形成澄清问题，不编造官方答复 |
| 资源安排 | 本轮统计计算23.3秒，专属环境CPU单线程 | 无需GPU或大型模型；优先证据与正文整理，Q3尚未实现 |

本轮可直接进入论文的问题一结果段、问题二方法段和关联结果段。化学解释段须带上述边界；若要求所有维度具有已验证机制，当前数据与实验条件仍不足。
