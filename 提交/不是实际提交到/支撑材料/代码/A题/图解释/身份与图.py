"""第二问节点身份、相关口径及描述图；不按列位置猜测映射。"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from 数据处理.准备数据 import ROOT, dump_json, sha256, write_csv


def repair_name(value: str) -> str:
    text = str(value).strip()
    if "Î" in text or "Ï" in text:
        for codec in ("latin1", "cp1252"):
            try:
                fixed = text.encode(codec).decode("utf-8")
                if any(c in fixed for c in "αβγδτ"):
                    return fixed
            except (UnicodeError, LookupError):
                pass
    return text


def canonical(value: str) -> str:
    text = unicodedata.normalize("NFKC", repair_name(value)).casefold()
    for greek, name in {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "τ": "tau"}.items():
        text = text.replace(greek, name)
    return re.sub(r"[^a-z0-9]", "", text)


def components(correlation: np.ndarray, threshold: float) -> tuple[np.ndarray, list[list[int]]]:
    graph = nx.Graph()
    graph.add_nodes_from(range(len(correlation)))
    graph.add_edges_from(zip(*np.where(np.triu(np.abs(correlation) >= threshold, 1))))
    groups = [sorted(g) for g in nx.connected_components(graph)]
    labels = np.zeros(len(correlation), dtype=int)
    for index, group in enumerate(groups):
        labels[group] = index
    return labels, groups


def build_identity_graph(config: dict, features: list[str], X: pd.DataFrame, output: Path) -> dict:
    data_dir = ROOT / config["data_dir"]
    supplied = pd.read_csv(data_dir / "2.csv", index_col=0)
    assert supplied.shape == (len(features), len(features))
    assert supplied.index.tolist() == supplied.columns.tolist()
    assert np.isfinite(supplied.to_numpy()).all()
    np.testing.assert_allclose(supplied, supplied.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(supplied), 1, atol=1e-12)
    names = pd.read_excel(data_dir / "8.xlsx", sheet_name="Sensory thresholds")
    alias_sets = {}
    metadata = {}
    for index, row in names.iterrows():
        field = str(row.field_name_R).strip()
        if field not in features:
            continue
        if field in metadata:
            raise ValueError(f"名称元数据重复，需明确消歧：{field}")
        metadata[field] = (index + 2, row)
        for col in ("field_name_R", "field_name_python", "chemical_name", "chemical_name_short"):
            if pd.notna(row[col]):
                alias_sets.setdefault(canonical(row[col]), set()).add(field)
    mapping = {}
    for label in supplied.index:
        matches = alias_sets.get(canonical(label), set())
        if len(matches) != 1:
            raise ValueError(f"图节点未唯一匹配：{label} -> {matches}")
        mapping[label] = next(iter(matches))
    if len(set(mapping.values())) != len(features):
        raise ValueError("图节点不是一对一映射")
    label_for = {field: label for label, field in mapping.items()}
    labels = [label_for[f] for f in features]
    R = supplied.loc[labels, labels].to_numpy(float)
    mask = np.triu(np.ones(R.shape, dtype=bool), 1)
    comparisons = {}
    for method in ("spearman", "pearson"):
        calculated = X[features].corr(method=method).to_numpy()
        valid = mask & np.isfinite(calculated)
        comparisons[method] = {"n_pairs": int(valid.sum()), "mean_abs_difference": float(np.abs(calculated[valid] - R[valid]).mean()),
                               "max_abs_difference": float(np.abs(calculated[valid] - R[valid]).max())}
    if comparisons["spearman"]["max_abs_difference"] > 1e-6:
        raise ValueError("修复后的完整Spearman矩阵不能复现附件，需停止并核查")
    source_path = ROOT / "学习/A题原始数据核验/2024_原始补充数据.xlsx"
    source_record = __import__("json").loads((source_path.parent / "来源记录.json").read_text(encoding="utf-8"))
    assert sha256(source_path) == source_record["sha256"]
    evidence = pd.read_excel(source_path, sheet_name="Supplementary Table S1")
    evidence.columns = evidence.columns.str.strip()
    evidence_map = {}
    for i, row in evidence.iterrows():
        evidence_map.setdefault(canonical(row["Compound"]), []).append((i + 2, row))
    group_labels, groups = components(R, config["redundancy_threshold"])
    records = []
    for index, field in enumerate(features):
        excel_row, row = metadata[field]
        aliases = [row[col] for col in ("chemical_name", "chemical_name_short", "field_name_python") if pd.notna(row[col])]
        found = {n: r for alias in aliases for n, r in evidence_map.get(canonical(alias), [])}
        ev_row, ev = next(iter(found.items())) if len(found) == 1 else (None, None)
        reason = config["exclude_from_compound_top3"].get(field, "")
        records.append({"feature": field, "graph_label": labels[index], "source_name_raw": str(row.chemical_name).strip(),
                        "name_repaired": repair_name(row.chemical_name), "encoding_repaired": repair_name(row.chemical_name) != str(row.chemical_name).strip(),
                        "metadata_row": excel_row, "unit": row.unit, "origin": row.origin_paper,
                        "eligible_compound": not bool(reason), "excluded_reason": reason,
                        "identity_note": "字段名称映射成立；化学身份/异构体精确性仍以原检测定义为限",
                        "redundancy_group": int(group_labels[index]), "redundancy_group_size": len(groups[group_labels[index]]),
                        "evidence_row": ev_row, "evidence_compound": ev["Compound"] if ev is not None else None,
                        "chemical_class": ev["Compound class"] if ev is not None else None,
                        "reported_flavor": ev["Flavor"] if ev is not None else None,
                        "reported_flavor_reference": ev["Flavor reference"] if ev is not None else None,
                        "chemical_evidence_status": "author_table_matched" if ev is not None else "no_unique_author_table_match",
                        "source_url": "https://zenodo.org/records/10653704"})
    nodes = pd.DataFrame(records)
    write_csv(nodes, output / "节点身份与化学来源.csv")
    dump_json(output / "相关口径核验.json", {"matched_nodes": len(nodes), "encoding_repairs": int(nodes.encoding_repaired.sum()),
                                            "matrix_checks": comparisons, "used_semantics": "Spearman",
                                            "conflict": "题面第3页写Pearson，数据说明写Spearman；完整数值核对支持后者",
                                            "source_workbook_sha256": sha256(source_path)})
    sensitivity, graphs = [], {}
    for threshold in config["graph_thresholds"]:
        G = nx.Graph()
        G.add_nodes_from(features)
        rows, cols = np.where(np.triu(np.abs(R) >= threshold, 1))
        for i, j in zip(rows, cols):
            G.add_edge(features[i], features[j], rho=float(R[i, j]), weight=float(abs(R[i, j])), sign=1 if R[i, j] > 0 else -1)
        sensitivity.append({"threshold": threshold, "nodes": len(G), "edges": G.number_of_edges(),
                            "isolates": len(list(nx.isolates(G))), "components": nx.number_connected_components(G),
                            "largest_component": max(map(len, nx.connected_components(G))), "density": nx.density(G)})
        graphs[threshold] = G
    graph = graphs[config["primary_graph_threshold"]]
    nodes["degree"] = nodes.feature.map(dict(graph.degree()))
    nodes["weighted_degree"] = nodes.feature.map(dict(graph.degree(weight="weight")))
    write_csv(nodes, output / "节点身份与化学来源.csv")
    write_csv(pd.DataFrame([{"source": a, "target": b, **attr} for a, b, attr in graph.edges(data=True)]), output / "共表达图边.csv")
    write_csv(pd.DataFrame(sensitivity), output / "构图阈值敏感性.csv")
    for row in nodes.itertuples():
        graph.nodes[row.feature].update(label=row.graph_label, eligible_compound=bool(row.eligible_compound),
                                        group=int(row.redundancy_group), degree=int(row.degree))
    nx.write_graphml(graph, output / "化合物共表达图.graphml", encoding="utf-8")
    return {"nodes": nodes, "R": R, "graph": graph, "groups": groups, "sensitivity": sensitivity}
