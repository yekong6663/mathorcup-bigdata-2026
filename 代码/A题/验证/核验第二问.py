"""从落盘数组和原始附件独立重算第二问的关键统计量。"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import networkx as nx
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, dump_json

def main():
    out = ROOT / "结果/A题/02_化合物风味分析/关联_v1"
    manifest = json.loads((out / "第二问运行记录.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["source_hashes"].items():
        assert sha256(ROOT / relative) == expected, relative
    for relative, expected in manifest["artifacts"].items():
        assert sha256(out / relative) == expected, relative
    features, targets = manifest["features"], manifest["targets"]
    nodes = pd.read_csv(out / "节点身份与化学来源.csv").set_index("feature").loc[features]
    top = pd.read_csv(out / "逐维Top3统计候选.csv")
    stats = pd.read_csv(out / "全变量统计证据.csv").set_index(["feature", "target"])
    stability = pd.read_csv(out / "逐维集合稳定性.csv").set_index("target")
    boot = np.load(out / "bootstrap记录.npz")
    boot_coefficients = boot["coefficients"]
    boot_top3 = boot["top3_indices"]
    assert boot["sample_indices"].shape == (200, 250)
    assert boot["sample_indices"].min() >= 0 and boot["sample_indices"].max() < 250
    assert len(top) == 150 and top.groupby("target").feature.nunique().eq(3).all()
    assert top.eligible_compound.all()
    assert top.groupby("target")["rank"].apply(lambda s: sorted(s) == [1, 2, 3]).all()
    p = len(features); eligible = np.flatnonzero(nodes.eligible_compound.to_numpy())
    permutation = np.load(out / "折外置换数组.npz")["deltas"]
    assert permutation.shape == (10, 5, 231, 50)
    assert np.isfinite(permutation).all()
    maximum = 0.
    methods = pd.read_csv(out / "跨方法Top3.csv")
    for k, target in enumerate(targets):
        selected = top[top.target.eq(target)].sort_values("rank").feature.tolist()
        coef = np.array([stats.loc[(f, target), "reference_coefficient"] for f in features])
        expected = [features[j] for j in eligible[np.argsort(-np.abs(coef[eligible]), kind="stable")[:3]]]
        assert selected == expected
        counts = np.zeros(p)
        sets = []
        for b in range(200):
            chosen = boot_top3[b, k]
            assert len(set(chosen)) == 3 and set(chosen) <= set(eligible)
            # float32存储可能把非常近的系数舍入为并列，仅要求被选项不小于未选项（浮点容差）。
            magnitudes = np.abs(boot_coefficients[b, :, k])
            excluded = np.setdiff1d(eligible, chosen)
            assert magnitudes[chosen].min() + 1e-7 >= magnitudes[excluded].max()
            counts[chosen] += 1
            sets.append(set(chosen.tolist()))
        observed = np.array([stats.loc[(f, target), "bootstrap_top3_frequency"] for f in features])
        maximum = max(maximum, float(np.max(np.abs(observed - counts / 200))))
        np.testing.assert_allclose(observed, counts / 200, atol=1e-12)
        ref_set = {features.index(f) for f in selected}
        reference_j = np.mean([len(s & ref_set) / len(s | ref_set) for s in sets])
        pair_j = np.mean([len(sets[i] & sets[j]) / len(sets[i] | sets[j]) for i in range(200) for j in range(i + 1, 200)])
        np.testing.assert_allclose([reference_j, pair_j], stability.loc[target, ["bootstrap_reference_jaccard", "bootstrap_pairwise_jaccard"]].to_numpy(float), atol=1e-12)
        a = set(methods[methods.target.eq(target) & methods.family.eq("ridge")].feature)
        b = set(methods[methods.target.eq(target) & methods.family.eq("pls")].feature)
        assert abs(len(a & b) / len(a | b) - stability.loc[target, "ridge_pls_jaccard"]) < 1e-12
        expected_pi = permutation[:, :, :, k].mean(axis=(0, 1), dtype=np.float64)
        actual_pi = np.array([stats.loc[(f, target), "oof_permutation_mae_increase"] for f in features])
        np.testing.assert_allclose(actual_pi, expected_pi, atol=1e-12)
    graph = nx.read_graphml(out / "化合物共表达图.graphml")
    R = pd.read_csv(ROOT / "赛题/A题/附件/2.csv", index_col=0)
    labels = nodes.graph_label.tolist()
    matrix = R.loc[labels, labels].to_numpy()
    expected_edges = {(features[i], features[j]) for i, j in zip(*np.where(np.triu(np.abs(matrix) >= .6, 1)))}
    assert {frozenset(e) for e in graph.edges} == {frozenset(e) for e in expected_edges}
    assert len(graph) == 231 and nx.number_of_selfloops(graph) == 0
    folds = pd.read_csv(ROOT / manifest["config"]["q1_dir"] / "外层样本划分.csv", dtype={"beer": str})
    x = pd.read_csv(ROOT / "赛题/A题/附件/1.csv", dtype={"beer": str}).set_index("beer")
    definitions = pd.read_csv(out / "训练折置换组定义.csv")
    for (repeat, fold), defs in definitions.groupby(["repeat", "outer_fold"]):
        training = folds.loc[folds.repeat.eq(repeat) & folds.outer_fold.ne(fold), "beer"]
        corr = x.loc[training, features].corr(method="spearman").fillna(0).to_numpy()
        g = nx.Graph(); g.add_nodes_from(features)
        g.add_edges_from((features[i], features[j]) for i, j in zip(*np.where(np.triu(np.abs(corr) >= .85, 1))))
        expected_groups = {frozenset(c) for c in nx.connected_components(g) if len(c) > 1}
        assert expected_groups == {frozenset(json.loads(v)) for v in defs.features}
    # 预测入口必须正确标识旧样本为拟合值，并调用稳健版本。
    q1 = ROOT / manifest["config"]["q1_dir"]
    entry = pd.read_csv(q1 / "预测入口回读核验.csv", dtype={"beer": str})
    fitted = pd.read_csv(q1 / "全量拟合评分长表.csv", dtype={"beer": str})
    supported = entry[entry.prediction_kind.eq("training_sample_fitted")]
    assert len(supported) == 12500
    a = supported.set_index(["beer", "target"]).prediction_z.sort_index()
    b = fitted[fitted.prediction_kind.eq("full_data_fitted")].set_index(["beer", "target"]).prediction_z.sort_index()
    np.testing.assert_allclose(a, b, atol=1e-12)
    result = {"passed": True, "source_and_artifact_hashes": True, "top3_unique_eligible": True,
              "bootstrap_frequency_max_error": maximum, "bootstrap_jaccard_recomputed": True,
              "cross_method_jaccard_recomputed": True, "permutation_mean_recomputed": True,
              "graph_edges_match_source": True, "permutation_groups_use_training_only": True,
              "q1_prediction_entry_training_samples_labeled_correctly": True,
              "q1_oof_model_reconstruction": manifest["q1_oof_reconstruction"],
              "checker_sha256": sha256(Path(__file__)), "note": "一致性复算，不是独立样本泛化或因果验证"}
    dump_json(out / "独立核验.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
