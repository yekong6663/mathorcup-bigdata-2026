"""A题统一入口：当前实现只读审计，尚未实现评分训练、生成和迁移。

既有审计脚本归档，当前规划阶段不继续运行或扩展。
后续须在仓库专属Conda环境运行；配置：代码/A题/配置/审计配置.json。
输出：结果/A题/00_数据审计。
不联网，不改动原始附件，不用空表单或任意缩放伪造标签。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_revision() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def read_sample(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"beer": str, "beer_id": str})


def matrix_summary(path: Path) -> dict:
    matrix = pd.read_csv(path, index_col=0)
    square = matrix.shape[0] == matrix.shape[1]
    labels_match = square and matrix.index.tolist() == matrix.columns.tolist()
    return {
        "shape": list(matrix.shape),
        "missing_cells": int(matrix.isna().sum().sum()),
        "row_column_labels_match": labels_match,
        "max_asymmetry": float(np.nanmax(np.abs(matrix.values - matrix.values.T)))
        if labels_match else None,
    }


def audit(config_path: Path) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    data_dir = ROOT / config["data_dir"]
    source_files = [data_dir / f"{i}.{('xlsx' if i in (3, 8) else 'csv')}" for i in range(1, 9)]
    source_files += [data_dir / "数据说明.txt", ROOT / config["problem_pdf"]]
    before = {str(p.relative_to(ROOT)): sha256(p) for p in source_files}
    tables = {i: read_sample(data_dir / f"{i}.csv") for i in (1, 4, 7)}
    identifiers = config["identifier_columns"]
    key = config["sample_key"]
    x = tables[1]
    samples = {}
    joins = {}
    for number, frame in tables.items():
        if frame[key].isna().any() or not frame[key].is_unique:
            raise ValueError(f"{number}.csv 主键缺失或重复，停止一对一连接。")
        numeric = frame.drop(columns=identifiers)
        numeric = numeric.apply(pd.to_numeric, errors="raise")
        samples[str(number)] = {
            "shape": list(frame.shape), "measurement_count": numeric.shape[1],
            "missing_cells": int(numeric.isna().sum().sum()),
            "beer_unique": int(frame[key].nunique()),
            "beer_id_unique": int(frame.beer_id.nunique()),
            "constant_columns": numeric.columns[numeric.nunique(dropna=True) <= 1].tolist(),
            "all_missing_columns": numeric.columns[numeric.notna().sum() == 0].tolist(),
        }
        if number != 1:
            merged = x[identifiers].merge(frame[identifiers], on=key, how="outer",
                                          validate="one_to_one", indicator=True)
            if not merged["_merge"].eq("both").all():
                raise ValueError(f"{number}.csv 的 beer 集合不同，不能静默丢弃样本。")
            style_match = merged.tasting_category_fine_x.eq(merged.tasting_category_fine_y)
            if not style_match.all():
                raise ValueError(f"{number}.csv 风格映射冲突。")
            joins[str(number)] = {
                "one_to_one_rows": len(merged), "style_matches": bool(style_match.all()),
                "beer_id_string_matches": int(merged.beer_id_x.eq(merged.beer_id_y).sum()),
            }

    form = openpyxl.load_workbook(data_dir / "3.xlsx", read_only=True, data_only=False)
    cached = openpyxl.load_workbook(data_dir / "3.xlsx", read_only=True, data_only=True)
    sheet = form["summary"]
    headers = [c.value for c in sheet[1]]
    panel = pd.read_excel(data_dir / "8.xlsx", sheet_name="Sensory names")
    panel = panel[panel.dataset.eq("Trained panel")].set_index("R_name")
    targets = []
    input_cells, filled_cells = set(), []
    for name in form.sheetnames:
        if not name.startswith("beer_"):
            continue
        cells = {cell.coordinate: cell.value for row in form[name] for cell in row
                 if cell.value is not None}
        for value in cells.values():
            if not isinstance(value, str) or not value.startswith("="):
                continue
            for address in re.findall(r"ISBLANK\(([A-Z]+[0-9]+)\)", value):
                input_cells.add((name, address))
        for sn, address in sorted(input_cells):
            if sn == name and cells.get(address) is not None:
                filled_cells.append(f"{sn}!{address}")
    for column, header in enumerate(headers, 1):
        if header in (None, "Beer", "comments"):
            continue
        target = config["target_aliases"].get(header, header)
        metadata = panel.loc[target] if target in panel.index else None
        targets.append({
            "form_field": header, "target_column": target,
            "present_in_4_csv": target in tables[4].columns,
            "category": metadata.Category_Paper if metadata is not None else "unmapped",
            "source_data_type": metadata.DataType if metadata is not None else "unmapped",
            "summary_cell": f"summary!{openpyxl.utils.get_column_letter(column)}2",
            "source_formula": sheet.cell(2, column).value,
            "scale_status": "standardized_only_raw_0_6_unverified",
        })
    mapping = pd.DataFrame(targets)
    if not mapping.present_in_4_csv.all() or not mapping.target_column.is_unique:
        raise ValueError("目标映射出现缺项或重复，需人工核对。")
    cached_values = [c.value for row in cached["summary"].iter_rows(min_row=2)
                     for c in row[1:] if isinstance(c.value, (int, float))]
    form_evidence = {
        "sheet_names": form.sheetnames,
        "summary_target_count": len(targets),
        "prefixed_A_F_target_count": int(mapping.target_column.str.startswith(("A_", "F_")).sum()),
        "metadata_categories": mapping.category.value_counts().to_dict(),
        "formula_referenced_input_cells": len(input_cells),
        "nonblank_formula_referenced_inputs": filled_cells,
        "numeric_cached_summary_cells": len(cached_values),
        "numeric_cached_summary_all_zero": bool(cached_values) and all(v == 0 for v in cached_values),
        "unmapped_form_dimensions": [
            {"label": "Aroma Acetaldehyde", "label_cell": "beer_1!B44", "score_cell": "beer_1!Q45"},
            {"label": "Flavour Acetaldehyde", "label_cell": "beer_1!R44", "score_cell": "beer_1!AG45"},
        ],
        "warning": "输入格为空，缓存零不构成真实0分；未把模板Beer#连接为实测标签。",
    }
    form.close()
    cached.close()

    # 对应变量固定变换的误差诊断；不拟合任意比例来混淆log10与ln。
    calibrated = pd.read_excel(data_dir / "8.xlsx", sheet_name="Calibrated chemical dataset",
                               dtype={"beer": str, "beer_id": str}).set_index(key)
    original = x.set_index(key)
    if not calibrated.index.is_unique or set(calibrated.index) != set(original.index):
        raise ValueError("校准化学表样本键未通过核验。")
    calibrated = calibrated.loc[original.index]
    transforms = []
    for feature in original.columns.intersection(calibrated.columns):
        if feature in identifiers:
            continue
        observed = pd.to_numeric(original[feature], errors="raise").to_numpy(dtype=float)
        concentration = pd.to_numeric(calibrated[feature], errors="raise").to_numpy(dtype=float)
        valid = np.isfinite(observed) & np.isfinite(concentration) & (concentration > 0)
        if valid.sum() < 3:
            continue
        obs, conc = observed[valid], concentration[valid]
        candidates = {"identity": conc, "log10": np.log10(conc), "ln": np.log(conc)}
        errors = {name: float(np.sqrt(np.mean((obs - val) ** 2))) for name, val in candidates.items()}
        best = min(errors, key=errors.get)
        transforms.append({
            "feature": feature, "positive_pairs": int(valid.sum()),
            **{f"rmse_{name}": value for name, value in errors.items()},
            "best_fixed_candidate": best,
            "allclose_positive_pairs": bool(np.allclose(obs, candidates[best], rtol=1e-6, atol=1e-8)),
            "status": "诊断候选；零值处理、单位和未匹配变量仍需单独核验",
        })

    # 相关口径只做描述核对，绝不将全样本结果当作折内拟合结果。
    correlation = pd.read_csv(data_dir / "2.csv", index_col=0)
    numeric_x = x.drop(columns=identifiers).apply(pd.to_numeric, errors="raise")
    # 2.csv为化学展示名，1.csv为R字段名，不能按列位置盲目对齐。
    names = pd.read_excel(data_dir / "8.xlsx", sheet_name="Sensory thresholds")
    alias_candidates = {}
    for _, row in names.iterrows():
        feature = str(row.field_name_R).strip()
        if feature not in numeric_x.columns:
            continue
        for field in ("field_name_R", "field_name_python", "chemical_name", "chemical_name_short"):
            if pd.notna(row[field]):
                alias_candidates.setdefault(str(row[field]).strip().casefold(), set()).add(feature)
    graph_mapping = []
    for label in correlation.index:
        candidates = alias_candidates.get(str(label).strip().casefold(), set())
        if len(candidates) == 1:
            graph_mapping.append((label, next(iter(candidates))))
    counts = pd.Series([feature for _, feature in graph_mapping]).value_counts()
    graph_mapping = [(label, feature) for label, feature in graph_mapping if counts[feature] == 1]
    labels = [label for label, _ in graph_mapping]
    features = [feature for _, feature in graph_mapping]
    correlation_checks = {}
    for method in ("pearson", "spearman"):
        recomputed = numeric_x[features].corr(method=method).to_numpy()
        supplied = correlation.loc[labels, labels].to_numpy(dtype=float)
        mask = np.triu(np.ones(supplied.shape, dtype=bool), k=1) & np.isfinite(recomputed) & np.isfinite(supplied)
        correlation_checks[method] = {
            "compared_pairs": int(mask.sum()),
            "mean_absolute_difference": float(np.mean(np.abs(recomputed[mask] - supplied[mask]))) if mask.any() else None,
            "max_absolute_difference": float(np.max(np.abs(recomputed[mask] - supplied[mask]))) if mask.any() else None,
        }

    after = {str(p.relative_to(ROOT)): sha256(p) for p in source_files}
    if before != after:
        raise RuntimeError("原始文件哈希发生变化，审计停止。")
    output = ROOT / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(output / "目标字段映射.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(transforms).to_csv(output / "变换候选诊断.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(graph_mapping, columns=["graph_label", "feature_column"]).to_csv(
        output / "图节点已核对别名.csv", index=False, encoding="utf-8-sig")
    result = {
        "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "phase": "数据审计，不是模型训练或原始评分恢复",
        "git_head_at_run": git_revision(),
        "code_sha256": sha256(Path(__file__)),
        "config_sha256": sha256(config_path),
        "python": platform.python_version(),
        "packages": {p: importlib.metadata.version(p) for p in ("pandas", "numpy", "openpyxl", "scipy")},
        "source_sha256": before, "sources_unchanged": True,
        "sample_tables": samples, "joins_on_beer": joins,
        "style_counts": x.tasting_category_fine.value_counts().to_dict(),
        "form": form_evidence,
        "matrices": {str(i): matrix_summary(data_dir / f"{i}.csv") for i in (2, 5, 6)},
        "correlation_diagnostics_full_sample": correlation_checks,
        "graph_node_mapping": {
            "matched": len(graph_mapping),
            "unmatched_or_ambiguous": [label for label in correlation.index if label not in labels],
            "rule": "仅用8.xlsx名称字段的无歧义别名；不依靠列顺序或模糊匹配",
        },
        "transform_diagnostic_count": len(transforms),
        "fixed_transform_positive_pair_matches": int(sum(t["allclose_positive_pairs"] for t in transforms)),
        "gates": {
            "sample_join": "passed",
            "target_mapping": "50字段通过，另有2项乙醛无监督映射；范围待确认",
            "raw_0_6_calibration": "blocked_pending_evidence",
            "chemical_units_thresholds": "pending_per_variable_verification",
            "model_training": "not_started",
            "conditional_generation": "not_started",
        },
    }
    result["artifact_sha256"] = {name: sha256(output / name)
                                   for name in ("目标字段映射.csv", "变换候选诊断.csv", "图节点已核对别名.csv")}
    (output / "审计记录.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit"], help="只读检查A题数据与字段映射")
    parser.add_argument("--config", type=Path, default=ROOT / "代码/A题/配置/审计配置.json")
    args = parser.parse_args()
    result = audit(args.config.resolve())
    print(json.dumps({"source_files": len(result["source_sha256"]),
                      "samples": result["sample_tables"]["1"]["shape"][0],
                      "target_mapping": result["form"]["summary_target_count"],
                      "sources_unchanged": result["sources_unchanged"],
                      "gates": result["gates"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
