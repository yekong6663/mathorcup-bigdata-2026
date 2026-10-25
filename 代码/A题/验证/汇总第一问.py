"""从已核验产物生成第一问图表与质量复审，不重训、不改结果。"""
from pathlib import Path
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "代码/.conda/cache/matplotlib"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from 数据处理.准备数据 import dump_json, sha256, write_csv
from 可视化.论文样式 import configure, save_figure, BLUE, ORANGE, GRAY


def main():
    base = ROOT / "结果/A题/01_感官评分"
    folder = base / "稳健_v2"
    verify = json.loads((folder / "独立产物核验.json").read_text(encoding="utf-8"))
    assert verify["passed"]
    manifest = json.loads((folder / "实验运行记录.json").read_text(encoding="utf-8"))
    table = pd.read_csv(folder / "逐维验证.csv")
    dictionary = pd.read_csv(folder / "目标与尺度字典.csv").set_index("target")
    scopes = {
        "明确A/F前缀30维（选模范围）": table.primary_scope.to_numpy(),
        "Aroma与Taste共45维（补充任务覆盖评价）": table.category.isin(["Aroma", "Taste"]).to_numpy(),
        "全部50维（含Palate与Overall）": np.ones(len(table), dtype=bool),
    }
    records = []
    for name, mask in scopes.items():
        t = table.loc[mask]
        records.append({"scope": name, "n_targets": len(t), "median_mae": t.baseline_median_mae.mean(),
                        "selected_mae": t.mae.mean(), "selected_rmse": t.rmse.mean(), "selected_r2": t.r2.mean(),
                        "relative_mae_reduction": 1 - t.mae.mean() / t.baseline_median_mae.mean(),
                        "improved_targets": int(t.mae_reduction.gt(0).sum())})
    write_csv(pd.DataFrame(records), folder / "任务范围补充评价.csv")
    table["q2_prediction_support"] = np.where((table.mae_reduction > 0) & (table.r2 > 0), "supported_with_limits", "weak_predictability")
    write_csv(table[["target", "category", "mae", "rmse", "r2", "relative_mae_reduction", "q2_prediction_support"]], folder / "第二问预测质量接口.csv")
    stress = pd.read_csv(folder / "缺失压力测试.csv").groupby(["scope", "rate"], as_index=False)[["mae", "original_mae", "mae_increase"]].mean()
    write_csv(stress, folder / "缺失压力汇总.csv")
    figs = folder / "图表"
    figs.mkdir(exist_ok=True)
    configure()
    def save(fig, name):
        save_figure(fig, figs, name)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    b = pd.read_csv(base / "基线_v1/模型汇总.csv")
    b = b[b.scope.eq("A_F_prefix_30")].set_index("model")
    bars = axes[0].bar(["中位数", "首轮选模", "稳健选模"], [b.loc["median", "mae"], b.loc["selected", "mae"], records[0]["selected_mae"]], color=[GRAY, ORANGE, BLUE], width=.58)
    axes[0].bar_label(bars, fmt="%.4f", padding=5)
    axes[0].set_ylim(0, .46)
    axes[0].grid(axis="y")
    axes[0].set_ylabel("宏平均MAE（附件标准化尺度）")
    for scope, group in stress.groupby("scope"):
        original = group.original_mae.iloc[0]
        label = {"A_F_prefix_30": "A/F 30维", "all_50": "全部50维"}.get(scope, scope)
        axes[1].plot([0] + (group.rate * 100).tolist(), [original] + group.mae.tolist(), marker="o", linewidth=2, label=label)
    axes[1].set_xlabel("额外随机遮蔽已观测化学单元格（%）")
    axes[1].set_ylabel("宏平均MAE（附件标准化尺度）")
    axes[1].grid(axis="y")
    axes[1].set_xticks([0, 10, 20])
    axes[1].legend()
    fig.tight_layout()
    save(fig, "阶段比较与缺失压力")
    ordered = table.sort_values("relative_mae_reduction")
    fig, ax = plt.subplots(figsize=(9, 12))
    ax.barh(ordered.target, ordered.relative_mae_reduction * 100, color=np.where(ordered.relative_mae_reduction > 0, BLUE, ORANGE), height=.65)
    ax.grid(axis="x")
    ax.axvline(0, color="black", linewidth=.7)
    ax.set_xlabel("相对中位数基线的MAE降低比例（%；负值为变差）")
    save(fig, "逐维改善与失败")
    oof = pd.read_csv(folder / "折外预测长表.csv")
    oof = oof[oof.prediction_kind.eq("outer_oof") & oof.repeat.eq(1)]
    positions = [0, len(ordered) // 2, len(ordered) - 1]
    chosen = ordered.iloc[positions].target.tolist()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, target, label in zip(axes, chosen, ["改善最小", "改善居中", "改善最大"]):
        rows = oof[oof.target.eq(target)]
        ax.scatter(rows.truth_z, rows.prediction_z, s=21, alpha=.55, color=BLUE, edgecolors="white", linewidth=.3, label=target)
        lo = min(rows.truth_z.min(), rows.prediction_z.min()); hi = max(rows.truth_z.max(), rows.prediction_z.max())
        ax.plot([lo, hi], [lo, hi], "--", color="gray")
        ax.legend(loc="upper left")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=.6)
        ax.set_xlabel("附件真值Z"); ax.set_ylabel("第一轮折外预测Z")
    fig.tight_layout(); save(fig, "代表维度折外预测")
    rows = ["| 范围 | 维度数 | 中位数MAE | 稳健流程MAE | MAE降低 | 宏平均RMSE | 宏平均R² | 改善维度 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in records:
        rows.append(f"| {r['scope']} | {r['n_targets']} | {r['median_mae']:.6f} | {r['selected_mae']:.6f} | {r['relative_mae_reduction']:.2%} | {r['selected_rmse']:.6f} | {r['selected_r2']:.6f} | {r['improved_targets']} |")
    weak = ordered.head(5)
    report = f"""# 第一小问结果与质量复审

日期：2026-10-24。**第一问已完成标准化尺度的预测与验证，原始0–6评分仍未完成。** 第二问可使用标准化预测及逐维质量信息继续研究；这不解除第一问的原始量表缺口。

## 1. 真实结果与适用范围

数据为250款啤酒、231个化学测量、50个完整感官目标。两轮外层5折、内层3折；填补、分位截断、常数过滤、缩放、PLS成分和模型选择均在训练侧学习。比较前固定各轮种子及候选预算；稳健v2是在观察首轮失败后提出的探索性改进，仍需新的独立样本确认。

{chr(10).join(rows)}

数值是每维误差先按两轮平均，再在指定目标集合宏平均；RMSE不是把全部目标混在一起计算的单个根均方误差。两次重复使用同一250款，不能称500个独立样本。原附件在提供前的标准化细节不完整，本队隔离验证不等于能追溯并排除原始处理中的全部信息共享。

![阶段比较与缺失压力](../../结果/A题/01_感官评分/稳健_v2/图表/阶段比较与缺失压力.png)

## 2. 完整性检查与已落实修正

| 检查事项 | 审查结论 | 本次修正／剩余条件 |
|---|---|---|
| 是否已回答0–6评分 | 尚未；附件提供Z而非可验证原始S | 0–6列保留缺失，不用样本极值构造伪真值；原作者公开S4与附件一致，也未补出完整逆变换 |
| 维度范围是否明确 | 30个A/F前缀只是选模范围；名称表另有Taste项 | 补报Aroma+Taste的45维及全部50维；保留两项无监督乙醛；“约40”最终以官方澄清为准 |
| 极端值处理是否充分 | 首轮出现严重线性外推 | 保留原样本，增加训练折1%/99%分位截断对照；10个外层训练折都选择带截断路线。统计截断不代表物理修正 |
| 是否只展示成功目标 | 50维中并非全部优于中位数 | 完整展示逐维表、最差/中位/最好代表图；向Q2传递弱可预测状态 |
| 是否给出过强泛化结论 | v2方案受v1结果启发 | 明确探索性和选择偏差，不作显著性或独立确认声明；更换随机种子不是新增独立数据 |
| 是否说明感官语义 | 多数为强度，overall涉及评价 | 保留二者区别；不把所有风味越高当越好，不把多人汇总值擅自整数化 |
| 不确定性是否充分 | 尚无经覆盖率验证的预测区间 | 未输出95%预测区间；重复训练波动不能替代新样本区间 |
| 缺失处理是否可复查 | 已完成固定种子随机遮蔽 | 明确只是模拟随机缺失，不能外推到所有真实缺失机制 |
| 结果与版本能否对应 | 已从25000条有效折外预测独立重算 | 指标误差为0；内外划分隔离、原附件哈希及保存模型回读一致性均通过 |

## 3. 方法与推导补充

对于训练集合T，逐列中位数填补后求分位点q₀.₀₁,j(T)、q₀.₉₉,j(T)，定义x̃ⱼ=min(max(xⱼ,q₀.₀₁,j),q₀.₉₉,j)，再以训练侧均值和标准差缩放。0/1列保留0/1边界，避免稀有缺失标记被压为0。验证样本只应用训练所得参数。

Ridge求解Σᵢ∈T‖Zᵢ−b−Bᵀx̃ᵢ‖²+α‖B‖²；PLS在训练侧学习共同潜变量后回归。每个外层训练集用内部3折主范围MAE选择整个流程。用于后续调用的全量模型在全量数据内部另做3折选择，配置为`{manifest['final_model_spec']}`；全量拟合值与外层误差分别保存。

若仅知Z=(S−μ)/σ而未知μ、σ，评分端点[0,6]通常只提供约束，不唯一确定还原参数。已核实[原始研究方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC10966102/)按品评者中心化/标准化后汇总，且参与者不完全相同，不能默认单个全局仿射逆变换足够。合法原始分数(1,2,3)和(2,3,4)标准化相同但均值不同；需个人评分/处理参数及参与记录，或足以识别真实映射的配对数据。推导、程序核验和后续改进见[持续改进结果](../00_综合规划与审查/A题_第一二问持续改进结果.md)。

## 4. 失败维度和改进边界

相对基线变差较明显的维度包括：{', '.join(weak.target)}。其中clove的相对MAE变化为{float(weak.loc[weak.target.eq('clove'), 'relative_mae_reduction'].iloc[0]):.2%}；不能因宏平均改善而声称每个维度准确。Ridge和PLS优化平方损失，而选模主指标为MAE，偏斜或稀疏感官维度可能更偏好中位数；这属于后续定向模型的候选理由，当前没有为每维追逐最优成绩。

![全部目标改善与失败](../../结果/A题/01_感官评分/稳健_v2/图表/逐维改善与失败.png)

![按相对改善选择代表维度](../../结果/A题/01_感官评分/稳健_v2/图表/代表维度折外预测.png)

## 5. 成果和后续接口

- [逐维验证](../../结果/A题/01_感官评分/稳健_v2/逐维验证.csv)：完整50维，含基线差异。
- [折外预测](../../结果/A题/01_感官评分/稳健_v2/折外预测长表.csv)：25000个有真值预测，另保留缺监督项目状态。
- [任务范围补充评价](../../结果/A题/01_感官评分/稳健_v2/任务范围补充评价.csv)：30/45/50三种口径。
- [第二问预测质量接口](../../结果/A题/01_感官评分/稳健_v2/第二问预测质量接口.csv)：解释强度必须参考预测可靠性。
- [独立核验](../../结果/A题/01_感官评分/稳健_v2/独立产物核验.json)、[实验运行记录](../../结果/A题/01_感官评分/稳健_v2/实验运行记录.json)。

后续增补：Q2关联与1000次条件稳定性已完成，弱目标的[保守预测对照](A题_保守预测对照与路线取舍.md)也已执行并独立核验，降低MAE但提高RMSE，暂不替换稳健_v2。本文件中的指标仍对应稳健_v2主模型。Q1仍缺原始评分可识别数据、题面目标范围澄清和独立样本验证；原始研究的处理方法已核实，但个人原始评分与所需参数未补齐。
"""
    (ROOT / "文档/01_第一问/A题_第一问结果与质量复审.md").write_text(report, encoding="utf-8")
    dump_json(folder / "汇总产物记录.json", {"code_sha256": sha256(Path(__file__)), "source_run": "实验运行记录.json",
                                           "artifacts": {p.relative_to(folder).as_posix(): sha256(p) for p in figs.iterdir()},
                                           "metric_scope_records": records})
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    main()
