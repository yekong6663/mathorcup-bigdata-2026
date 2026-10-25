"""解释第二问已保存产物；绘图与化学证据注释不改变原始排名。"""
from pathlib import Path
import json
import os
import sys
ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "代码/.conda/cache/matplotlib"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from 数据处理.准备数据 import dump_json, write_csv, sha256
from 可视化.论文样式 import configure, save_figure, BLUE, ORANGE, GRAY


def chemical_note(row):
    """透明的文字证据筛查，不将词语匹配作为化学机理验证。"""
    target = row.target
    flavor = "" if pd.isna(row.reported_flavor) else str(row.reported_flavor).strip()
    origin = "" if pd.isna(row.origin) else str(row.origin).strip()
    tokens = {
        "acidity": ["acid", "sour", "vinegar"], "acetic": ["vinegar"], "lactic": ["acid", "sour"],
        "X4vg": ["clove", "phenolic", "smoky"], "clove": ["clove"], "diacetyl": ["butter"],
        "dms": ["corn", "cooked vegetable"], "t2n": ["cardboard", "paper"],
        "orange": ["orange", "citrus"], "coriander": ["coriander"], "metallic": ["metal"],
        "alcohol": ["alcoholic", "warming"], "sweetness": ["sweet"],
        "barnyard": ["barnyard", "horse", "leather"], "stale_hops": ["chees", "rancid"],
    }.get(target, [])
    suffix_tokens = {
        "malt_all": ["roast", "burnt", "caramel", "bread", "grain", "malt"],
        "malt_grain": ["grain", "cereal", "malt"], "malt_bread": ["bread"],
        "malt_cara": ["caramel", "toffee", "butterscotch"], "malt_burn": ["burnt", "roast", "smok"],
        "hops_citrus": ["citrus", "orange", "lemon"], "hops_tropical": ["tropical", "pineapple", "mango", "passion"],
        "hops_woody": ["woody", "cedar", "piney"],
        "esters_ethac": ["solvent"], "esters_isoaa": ["banana"],
        "esters_flower": ["floral", "flower", "rose", "violet"],
        "esters_fruity": ["fruity", "apple", "banana", "raspberry"],
    }
    for suffix, words in suffix_tokens.items():
        if target.endswith(suffix):
            tokens = words
    matches = [token for token in tokens if token in flavor.lower()]
    klass = "" if pd.isna(row.chemical_class) else str(row.chemical_class)
    if matches:
        status = "风味描述词相符（非机理验证）"
        reason = "原作者表中风味描述含" + "、".join(matches) + "，与该目标的描述方向相符。"
    elif target.endswith("esters_all") and "ester" in klass.lower():
        status = "化学类别相符（未证实感官贡献）"
        reason = "作者将其归入酯类，可支持类别解释；不能据此认定其在本浓度下可感知。"
    elif "hops" in target and "hop" in origin.lower():
        status = "来源线索相符（非具体风味支持）"
        reason = "附件记载来源含酒花，可提示共同来源；现有描述不足以证明该具体风味。"
    elif target in ("overall", "aftertaste", "body", "co2"):
        status = "综合感官或物性机制待核实"
        reason = "目标涉及综合评价、口感或物性，单个气味描述不足以解释该响应，需浓度、基质和物性实验。"
    elif not flavor:
        status = "风味描述缺口"
        reason = "现有作者补充表没有可用于该候选的风味描述，不能补写成已知机制。"
    else:
        status = "未获得该目标的直接描述支持"
        reason = "该物质有已报道风味描述，但本次可核实内容未直接对应目标；可能是风格或共变代理，尚未证明。"
    direction = "正" if row.reference_direction == "positive" else "负" if row.reference_direction == "negative" else "零"
    caution = f"模型条件系数为{direction}，不能从气味词反推出添加效果。"
    if row.style_sign_reversal:
        caution += "风格调整后相关变号，须强调混杂敏感性。"
    elif row.style_association_attenuation:
        caution += "风格调整后相关绝对值不足总体的一半，存在风格共变线索。"
    if row.statistical_evidence == "探索性/低稳定":
        caution += "统计证据低稳定，保留候选身份但不称已确定关键致因物。"
    return status, reason, caution


def main():
    output = ROOT / "结果/A题/02_化合物风味分析/关联_v1"
    manifest = json.loads((output / "第二问运行记录.json").read_text(encoding="utf-8"))
    assert json.loads((output / "独立核验.json").read_text(encoding="utf-8"))["passed"]
    top = pd.read_csv(output / "逐维Top3统计候选.csv")
    nodes = pd.read_csv(output / "节点身份与化学来源.csv")
    stability = pd.read_csv(output / "逐维集合稳定性.csv").set_index("target")
    targets = manifest["targets"]
    group_definitions = pd.read_csv(output / "训练折置换组定义.csv")
    group_members = {row.group_id: set(json.loads(row.features)) for row in group_definitions.itertuples()}
    group_results = pd.read_csv(output / "相关组置换诊断.csv")
    entries = []
    for row in top.itertuples():
        status, reason, caution = chemical_note(row)
        record = row._asdict(); record.pop("Index")
        record.update(chemical_support=status, chemical_reasoning=reason, interpretation_limit=caution,
                      evidence_location=f"Supplementary Table S1!row {int(row.evidence_row)}" if pd.notna(row.evidence_row) else "未唯一对应",
                      origin_evidence_location=f"8.xlsx / Sensory thresholds!row {int(row.metadata_row)}",
                      evidence_type="原作者公开补充表汇总描述；本队未独立完成化学实验")
        relevant_groups = [g for g, members in group_members.items() if row.feature in members]
        grouped = group_results[group_results.target.eq(row.target) & group_results.group_id.isin(relevant_groups)]
        record.update(training_folds_in_correlated_group=len(grouped),
                      related_group_mean_mae_increase=float(grouped.mae_increase.mean()) if len(grouped) else np.nan,
                      related_group_note="仅汇总该变量所属训练折相关组；各折组成员可能变化，不是该单体的效应")
        entries.append(record)
    cards = pd.DataFrame(entries)
    write_csv(cards, output / "逐维Top3与化学证据卡.csv")
    write_csv(cards[["target", "rank", "feature", "training_folds_in_correlated_group", "related_group_mean_mae_increase", "oof_permutation_mae_increase", "related_group_note"]], output / "候选相关组辅助解释.csv")
    levels = cards.statistical_evidence.value_counts().to_dict()
    support = cards.chemical_support.value_counts().to_dict()
    configure()
    figs = output / "图表"
    # 按连通分量分区排布，避免断开的小分量把主网络压成一团。
    graph = nx.read_graphml(output / "化合物共表达图.graphml")
    isolates = list(nx.isolates(graph))
    groups = sorted(nx.connected_components(graph), key=lambda g: (-len(g), sorted(g)))
    major = sorted(groups[0])
    position = nx.spring_layout(graph.subgraph(major), seed=manifest["config"]["layout_seed"], iterations=250,
                                weight="weight", k=2 / np.sqrt(len(major)), scale=1.)
    smaller = [sorted(g) for g in groups[1:] if len(g) > 1]
    for i, group in enumerate(smaller):
        center = np.array([1.55 + .42 * (i % 3), .9 - .34 * (i // 3)])
        local = nx.circular_layout(graph.subgraph(group), scale=.11)
        position.update({n: center + pos for n, pos in local.items()})
    for i, name in enumerate(isolates):
        position[name] = np.array([1.45 + .075 * (i % 15), -.65 - .075 * (i // 15)])
    fig, ax = plt.subplots(figsize=(12, 7))
    for sign, color, style in [(1, BLUE, "solid"), (-1, ORANGE, "dashed")]:
        edges = [(a, b) for a, b, attrs in graph.edges(data=True) if int(attrs["sign"]) == sign]
        nx.draw_networkx_edges(graph, position, ax=ax, edgelist=edges, edge_color=color, alpha=.35, width=.8, style=style)
    eligible = nodes.set_index("feature").eligible_compound.to_dict()
    nx.draw_networkx_nodes(graph, position, ax=ax, node_size=[14 + 14 * np.sqrt(graph.degree(n)) for n in graph],
                           node_color=[BLUE if eligible[n] else GRAY for n in graph], linewidths=.5, edgecolors="white")
    # 仅标识最高度的8个节点，编号只用于查表，不作为目标重要性排名。
    high_degree = sorted(graph, key=lambda n: (-graph.degree(n), n))[:8]
    number = {n: i + 1 for i, n in enumerate(high_degree)}
    for side in (-1, 1):
        labeled = sorted([n for n in number if (1 if position[n][0] >= 0 else -1) == side], key=lambda n: position[n][1])
        for y, n in zip(np.linspace(-.7, .7, len(labeled)), labeled):
            ax.annotate(str(number[n]), xy=position[n], xytext=(side * 1.16, y), ha="center", va="center", fontsize=9,
                        arrowprops={"arrowstyle": "-", "color": GRAY, "linewidth": .7},
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    legend = [Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor="white", label="可选化合物"),
              Line2D([0], [0], marker="o", color="none", markerfacecolor=GRAY, markeredgecolor="white", label="辅助测量/待定身份"),
              Line2D([0], [0], color=BLUE, label="正相关"), Line2D([0], [0], color=ORANGE, linestyle="--", label="负相关")]
    ax.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, -.08), ncol=4)
    ax.set_axis_off(); ax.set_aspect("equal")
    save_figure(fig, figs, "化合物相关网络")
    positions = nodes[["feature", "name_repaired", "degree"]].copy()
    positions["x"] = positions.feature.map(lambda n: float(position[n][0])); positions["y"] = positions.feature.map(lambda n: float(position[n][1]))
    positions["plot_number"] = positions.feature.map(number)
    write_csv(positions, output / "图节点位置及编号.csv")
    # 每维三名的频率与跨方法一致性并排；没有图内总标题或子图标题。
    matrix = cards.pivot(index="target", columns="rank", values="bootstrap_top3_frequency").loc[targets, [1, 2, 3]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 15), gridspec_kw={"width_ratios": [1.3, 1]}, layout="constrained")
    heat = axes[0].imshow(matrix, cmap="cividis", vmin=0, vmax=1, aspect="auto")
    axes[0].set_yticks(range(len(targets)), targets, fontsize=8)
    axes[0].set_xticks(range(3), ["第1名", "第2名", "第3名"])
    for k in range(len(targets)):
        for r in range(3):
            value = matrix.iloc[k, r]
            axes[0].text(r, k, f"{value:.3f}", ha="center", va="center", fontsize=7, color="white" if value < .48 else "#202A33")
    fig.colorbar(heat, ax=axes[0], fraction=.04, pad=.03, label="Bootstrap入选频率")
    for col, marker, color, label in [("bootstrap_pairwise_jaccard", "o", BLUE, "重采样两两集合"), ("ridge_pls_jaccard", "x", ORANGE, "Ridge / PLS")]:
        axes[1].scatter(stability.loc[targets, col], range(len(targets)), s=24, marker=marker, color=color, label=label)
    axes[1].set_ylim(len(targets) - .5, -.5); axes[1].set_yticks([]); axes[1].set_xlim(-.04, 1.04)
    axes[1].set_xlabel("Jaccard相似度"); axes[1].grid(axis="x"); axes[1].legend(loc="upper center", bbox_to_anchor=(.5, 1.04), fontsize=9)
    save_figure(fig, figs, "逐维候选稳定性")
    sensitivity = pd.read_csv(output / "构图阈值敏感性.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    axes[0].plot(sensitivity.threshold, sensitivity.edges, "o-", color=BLUE); axes[0].set_ylabel("保留边数")
    axes[1].plot(sensitivity.threshold, sensitivity.isolates, "s-", color=ORANGE, label="孤立节点")
    axes[1].plot(sensitivity.threshold, sensitivity.largest_component, "o-", color=BLUE, label="最大连通分量")
    axes[1].set_ylabel("节点数"); axes[1].legend()
    for ax in axes:
        ax.set_xlabel("绝对Spearman相关阈值"); ax.set_xticks(sensitivity.threshold); ax.grid(axis="y")
    save_figure(fig, figs, "相关阈值敏感性")
    # 正文表格保留表头，表名放在正文，不嵌入图片。
    table = ["| 目标 | Top-1（频率） | Top-2（频率） | Top-3（频率） | Ridge/PLS Jaccard |", "|---|---|---|---|---:|"]
    for target in targets:
        rows = cards[cards.target.eq(target)].sort_values("rank")
        cells = [f"{r.name_repaired}（{r.bootstrap_top3_frequency:.1%}）" for r in rows.itertuples()]
        table.append("| " + " | ".join([target, *cells, f"{stability.loc[target, 'ridge_pls_jaccard']:.2f}"]) + " |")
    q1_weak = cards[cards.q1_relative_mae_reduction.le(0)].target.nunique()
    mean_j = float(stability.ridge_pls_jaccard.mean())
    summary = {"n_nodes": len(graph), "n_edges": graph.number_of_edges(), "n_isolates": len(isolates),
               "n_targets": len(targets), "n_candidates": len(cards), "eligible_compounds": manifest["eligible_compounds"],
               "statistical_evidence_counts": levels, "chemical_support_counts": support,
               "mean_cross_method_jaccard": mean_j, "mean_bootstrap_pairwise_jaccard": float(stability.bootstrap_pairwise_jaccard.mean()),
               "style_sign_reversals": int(cards.style_sign_reversal.sum()),
               "style_attenuated_candidates": int(cards.style_association_attenuation.sum()),
               "q1_no_mae_gain_target_count": int(q1_weak), "missing_flavor_descriptions": int(cards.reported_flavor.isna().sum())}
    dump_json(output / "结果摘要.json", summary)
    report = f"""# 第二小问结果、化学解释与问题记录

2026-10-24，版本q2-association-v1。**已执行50维Top-3筛选、200次bootstrap、Ridge/PLS对照、10折外层模型×5次逐变量置换、训练侧相关组置换与风格敏感性分析。** 交付的是统计关联候选和可追溯证据；目前证据不支持把全部150项称为已经证实的关键致因物。

## 1. 先核对身份与数据语义

231个测量节点全部一一映射，其中19个希腊字母乱码修复。全部26,565对相关值与按1.csv重算的Spearman一致，最大绝对差6.67×10⁻¹⁶以内；Pearson最大差约1.123。故依据实际数值使用Spearman，并保留题面Pearson/说明Spearman的冲突记录。

主图阈值|ρ|≥0.6，得到231节点、{graph.number_of_edges()}条边、{len(isolates)}个孤立节点。节点包含化学及理化测量；216项可进入单体候选，15项因汇总量、理化量或未确定身份排除。阈值是预先指定的展示规则；不存在把高中心性直接当作每维重要性的步骤。

![化合物相关网络](../../结果/A题/02_化合物风味分析/关联_v1/图表/化合物相关网络.png)

图注建议：全231节点均保留；左侧为99节点的最大连通分量，右上为其余非孤立小分量，右下规则点阵为101个孤立点。分区仅改善可读性，位置没有空间或反应方向含义。大小随节点度变化；蓝/灰区分可选化合物与辅助测量，实线蓝/虚线橙分别表示正/负相关。1–8仅为高连接节点查表编号，参见[节点位置及编号](../../结果/A题/02_化合物风味分析/关联_v1/图节点位置及编号.csv)，不是感官重要性排名。

![相关阈值敏感性](../../结果/A题/02_化合物风味分析/关联_v1/图表/相关阈值敏感性.png)

图注建议：从0.4提高至0.8，边数1660降至39、孤立节点14升至194，说明网络稀疏性高度依赖阈值；不可只展示主图就声称发现唯一稳定网络。

## 2. 核心统计结果及可信度

按预先规则在稳健模型的处理后输入坐标中，以绝对系数选每维前三名；bootstrap每次重新拟合预处理但固定模型参数。150项中统计证据较充分{levels.get('较充分', 0)}项、有限{levels.get('有限', 0)}项、探索性/低稳定{levels.get('探索性/低稳定', 0)}项。平均跨方法Jaccard={mean_j:.3f}，bootstrap两两平均Jaccard={summary['mean_bootstrap_pairwise_jaccard']:.3f}。这些是描述统计，不是因果概率、显著性或置信区间。

第一问有{q1_weak}个目标未优于中位数；相应候选已降级处理。共有{summary['style_sign_reversals']}项在风格调整后相关变号、{summary['style_attenuated_candidates']}项相关绝对值降至总体一半以下。风格内去均值只是一项描述性敏感性检验，22类中部分样本很少，不能声称已消除全部混杂。

![逐维候选稳定性](../../结果/A题/02_化合物风味分析/关联_v1/图表/逐维候选稳定性.png)

图注建议：左侧为参照Top-1/2/3在200次bootstrap中的入选频率；右侧为重采样两两集合与Ridge/PLS集合相似度。列是参照排名，不是每次重采样排名。低一致性如实保留。

## 3. 完整逐维结果

以下名称来自8.xlsx并修复字符编码；完整系数、方向、置换增量、质量状态及证据行号见[150条证据卡](../../结果/A题/02_化合物风味分析/关联_v1/逐维Top3与化学证据卡.csv)。Aroma/Taste45维为任务覆盖主体，Palate/Overall5维为扩展。另两项表单乙醛感官指标无对应监督值，明确不给出伪Top-3。

{chr(10).join(table)}

## 4. 化学合理性：支持、冲突和缺口都保留

证据来源为原作者[公开数据及补充表S1](https://zenodo.org/records/10653704)，对应[2024年原始研究](https://doi.org/10.1038/s41467-024-46346-0)。这是来源查证，不使用近期竞赛解题文章。每条候选均记录作者描述、类别、来源、原表行号和本队解释；风味与化学类别对应S1，工艺来源线索对应附件8.xlsx的Sensory thresholds表，行号分列。原作者汇总表并非本队完成的加标或感官干预实验。描述词对照由预定义词典初筛，再对下述典型支持与反例作解释；不得将自动词语匹配称为逐项机理证明。

- **酸感链条较易解释**：acidity的乳酸入选频率100%、乙酸76.5%；作者表分别记载酸/酸味、醋味。可支持酸类与酸感的关联解释，但不能直接推出调配剂量和因果效果。acetic中乳酸比乙酸排名更高，恰说明统计代理和共同发酵来源值得警惕。
- **明确描述也需验证方向**：X4vg对应X4VG的频率100%，作者表记载丁香、烟熏、酚香等，属于名称与风味描述一致的例子。系数方向、预测质量与置换证据仍应同时引用。
- **不能掩饰反例**：clove的三名为linalool、eucalyptol、limonene，原表并没有足以把它们直接论证为丁香风味致因物的描述；且Q1该维变差。orange与coriander即使出现熟悉的萜烯，也不能绕过其预测质量问题。diacetyl的Top-3未包含2,3-butanedione，须写成模型局限而非强行建立机制。
- **工艺代理不等于直接风味**：苦味中乙基辛酸酯、乙基癸酸酯的果香描述不能直接证明苦味作用；用于筛选的IBU混合指标因非单体被排除，排名是在合格单体集合内产生。辅助指标并未从预测模型删除，其完整重要性仍在全变量表中。
- **化学证据缺口**：150项中{summary['missing_flavor_descriptions']}项没有现有表中的风味描述。词语匹配只用于透明筛查，未匹配不等于化学上绝无关系；匹配也不证明在啤酒基质或实际浓度下能感知。

## 5. 推导与验证充分性

数学定义、选择规则、稳定性条件和执行顺序见[第二问详细路径](A题_第二小问执行路径.md)。折外模型已重建并逐值核对第一问预测。独立核验从保存数组重算全部入选频率、bootstrap及跨方法Jaccard、置换均值，核对图边与原矩阵、训练侧相关组、附件哈希和Top-3资格；见[独立核验](../../结果/A题/02_化合物风味分析/关联_v1/独立核验.json)。

本轮未新增独立样本；Q1稳健方案受前轮结果启发，Q2最终Top-3在全样本上选出，折外置换只是诊断，不能称为独立的选择后确认检验。单变量置换可能制造不典型化学组合，相关组按训练侧|ρ|≥0.85的连通分量联合置换；组内并非每一对都达到该阈值。结果保留负增量。固定超参数bootstrap未包括重新选择模型的变动。

相关组共形成{len(group_definitions)}个“训练折—组”定义、{len(group_results)}条组—目标诊断记录。[候选相关组辅助解释](../../结果/A题/02_化合物风味分析/关联_v1/候选相关组辅助解释.csv)逐项提供所在相关组的折数和平均联合置换增量。该值只能说明一组信息被打乱时模型的变化，不能分摊成某个单体的贡献；没有相关组的候选保留缺失值而不写成零效应。

## 6. 当前完成边界、问题与下一步

| 项目 | 当前状态 | 下一步与优先级 |
|---|---|---|
| Q1标准化评分预测 | 已复审、补报45维范围、保留失败目标 | 暂停广泛调参；优先核实原始0–6/标准化信息 |
| Q2数据图与统计筛选 | 全50维150项计算和独立复算完成 | 保留完整版本，不为迎合化学常识事后替换排名 |
| 化学论证 | 逐项证据卡完成，存在未支持/缺描述项 | P0先逐条补强较充分统计证据项的原始实验文献、浓度和单位；P1专门解释反例 |
| 稳定性与混杂 | 已报告条件bootstrap、跨方法、折外置换、风格敏感性 | 后续若新增算法或选参需单独版本；不把现有诊断当外部确认 |
| 官方口径缺口 | Pearson/Spearman、约40维/实际目标范围、0–6还原仍待明确 | 单独形成澄清问题，不编造官方答复 |
| 资源安排 | 本轮统计计算{manifest['seconds']:.1f}秒，专属环境CPU单线程 | 无需GPU或大型模型；优先证据与正文整理，Q3尚未实现 |

本轮可直接进入论文的问题一结果段、问题二方法段和关联结果段。化学解释段须带上述边界；若要求所有维度具有已验证机制，当前数据与实验条件仍不足。
"""
    (ROOT / "文档/02_第二问/A题_第二问结果与问题记录.md").write_text(report, encoding="utf-8")
    dump_json(output / "汇总产物记录.json", {"code_sha256": sha256(Path(__file__)), "summary": summary,
                                           "figure_titles_embedded": False,
                                           "figures": {p.relative_to(output).as_posix(): sha256(p) for p in figs.iterdir()}})
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
