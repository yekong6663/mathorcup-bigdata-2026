"""第一问只读数据准备；不覆盖原附件，不把模板零分作为标签。"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
ALIASES = {"A_ester_fruity": "A_esters_fruity", "F_ester_fruity": "F_esters_fruity", "4vg": "X4vg"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def dump_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def align_samples(x: pd.DataFrame, y: pd.DataFrame, key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    for name, frame in (("化学", x), ("感官", y)):
        if frame[key].isna().any() or not frame[key].is_unique:
            raise ValueError(f"{name}样本键缺失或重复，不能一对一连接")
    if set(x[key]) != set(y[key]):
        raise ValueError("化学与感官的样本集合不同，不能静默丢样本")
    x = x.sort_values(key, kind="stable").reset_index(drop=True)
    y = y.set_index(key).loc[x[key]].reset_index()
    if not x.tasting_category_fine.eq(y.tasting_category_fine).all():
        raise ValueError("风格字段连接后不一致")
    return x, y


def target_dictionary(data_dir: Path, y: pd.DataFrame) -> pd.DataFrame:
    panel = pd.read_excel(data_dir / "8.xlsx", sheet_name="Sensory names")
    panel = panel.loc[panel.dataset.eq("Trained panel")].set_index("R_name", verify_integrity=True)
    book = openpyxl.load_workbook(data_dir / "3.xlsx", read_only=True, data_only=False)
    summary = book["summary"]
    # 仅检查公式确实引用的输入格；空模板不能作为评分锚点。
    input_addresses, form_values = set(), {}
    for name in book.sheetnames:
        if name.startswith("beer_"):
            for row in book[name]:
                for cell in row:
                    if cell.value is not None:
                        form_values[(name, cell.coordinate)] = cell.value
                    if isinstance(cell.value, str) and cell.value.startswith("="):
                        input_addresses.update((name, a) for a in re.findall(r"ISBLANK\(([A-Z]+\d+)\)", cell.value))
    filled = [f"{s}!{a}" for s, a in sorted(input_addresses) if form_values.get((s, a)) is not None]
    if filled:
        raise ValueError("模板输入已变化，必须重新核实原始评分，不沿用无锚点假设")
    records = []
    for col in range(1, summary.max_column + 1):
        form_name = summary.cell(1, col).value
        if form_name in (None, "Beer", "comments"):
            continue
        name = ALIASES.get(form_name, form_name)
        if name not in y.columns or name not in panel.index:
            raise ValueError(f"目标未完整映射：{form_name}")
        metadata = panel.loc[name]
        formula = summary.cell(2, col).value
        ref = re.fullmatch(r"=beer_1!\$?([A-Z]+)\$?(\d+)", formula or "")
        if not ref:
            raise ValueError(f"目标公式需人工检查：{formula}")
        score_cell = "".join(ref.groups())
        cell_formula = form_values[("beer_1", score_cell)]
        parent = re.search(r",(Q\d+|AG\d+)\)$", str(cell_formula))
        records.append({
            "target": name, "form_name": form_name, "category": metadata.Category_Paper,
            "source_data_type": metadata.DataType, "primary_scope": name.startswith(("A_", "F_")),
            "semantics": "appreciation" if name == "overall" else "intensity",
            "summary_cell": f"summary!{openpyxl.utils.get_column_letter(col)}2",
            "form_score_cell": f"beer_1!{score_cell}", "form_score_formula": cell_formula,
            "parent_score_cell": f"beer_1!{parent.group(1)}" if parent else None,
            "valid_labels": int(y[name].notna().sum()), "scale_status": "standardized_only",
            "raw_mu": None, "raw_sigma": None, "raw_anchor_count": 0,
            "scale_evidence": "附件4为给定标准化值；空表单没有原始评分锚点",
            "aggregation_status": "个体到250样本的聚合及标准化参数未提供",
            "supervision_status": "available", "gap_reason": None,
        })
    for name, label, cell in (("A_acetaldehyde_unmapped", "Aroma Acetaldehyde", "Q45"),
                               ("F_acetaldehyde_unmapped", "Flavour Acetaldehyde", "AG45")):
        records.append({"target": name, "form_name": label, "category": "Aroma" if name.startswith("A_") else "Taste",
                        "primary_scope": False, "form_score_cell": f"beer_1!{cell}",
                        "valid_labels": 0, "scale_status": "no_supervision", "raw_anchor_count": 0,
                        "supervision_status": "missing", "gap_reason": "表单存在，summary及4.csv没有对应感官监督列"})
    book.close()
    result = pd.DataFrame(records)
    supervised = result[result.supervision_status.eq("available")]
    if not supervised.target.is_unique or len(supervised) != y.shape[1] - 3:
        raise ValueError("目标字典与监督字段不是一对一对应")
    return result


def prepare(config: dict, output: Path) -> dict:
    data_dir = ROOT / config["data_dir"]
    sources = [data_dir / name for name in ("1.csv", "3.xlsx", "4.csv", "8.xlsx", "数据说明.txt")]
    sources.append(ROOT / "赛题/A题/2026年MathorCup大数据挑战赛-赛道A初赛.pdf")
    before = {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources}
    x, y = (pd.read_csv(data_dir / name, dtype={"beer": str, "beer_id": str}) for name in ("1.csv", "4.csv"))
    x, y = align_samples(x, y, config["sample_key"])
    features = [c for c in x if c not in config["identifier_columns"]]
    targets = [c for c in y if c not in config["identifier_columns"]]
    X = x[features].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    Y = y[targets].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if np.isinf(X).any() or not np.isfinite(Y).all():
        raise ValueError("输入出现无穷或目标出现缺失；需按目标重新设计有效样本流程，不能填补感官真值")
    dictionary = target_dictionary(data_dir, y)
    dictionary = dictionary.set_index("target").loc[targets + dictionary.loc[dictionary.supervision_status.eq("missing"), "target"].tolist()].reset_index()
    primary = np.array([t.startswith(("A_", "F_")) for t in targets])
    if primary.sum() != 30:
        raise ValueError("主评价范围已改变，需重新冻结协议")
    # 完全相同的化学测量作为潜在重复实体同组，避免两侧重复谱泄漏。
    profile_hash = pd.util.hash_pandas_object(x[features], index=False).astype(str)
    groups = pd.factorize(profile_hash)[0]
    diag = pd.DataFrame({"feature": features, "missing_count": np.isnan(X).sum(axis=0),
                         "negative_count": (X < 0).sum(axis=0), "minimum": np.nanmin(X, axis=0),
                         "maximum": np.nanmax(X, axis=0), "unique_nonmissing": x[features].nunique().to_numpy()})
    samples = x[config["identifier_columns"]].copy()
    samples["chemical_profile_group"] = groups
    samples["missing_features"] = np.isnan(X).sum(axis=1)
    write_csv(dictionary, output / "目标与尺度字典.csv")
    write_csv(diag, output / "化学字段质量.csv")
    write_csv(samples, output / "样本对齐清单.csv")
    write_csv(x.tasting_category_fine.value_counts().rename_axis("style").reset_index(name="n"), output / "风格样本数.csv")
    summary = {
        "source_sha256": before, "samples": len(x), "features": len(features), "targets": len(targets),
        "primary_targets": int(primary.sum()), "missing_x": int(np.isnan(X).sum()), "missing_y": int(np.isnan(Y).sum()),
        "duplicate_profile_extra_rows": int(len(x) - len(np.unique(groups))),
        "negative_x": int((X < 0).sum()), "all_missing_features": diag.loc[diag.missing_count.eq(len(x)), "feature"].tolist(),
        "constant_features": diag.loc[diag.unique_nonmissing.le(1), "feature"].tolist(),
        "raw_score_scale": "not_identifiable_from_supplied_attachments", "training_scale": "provided_standardized_Z",
        "supervision_gaps": 2, "raw_score_0_6_output": "NA_not_fabricated",
        "source_unchanged": before == {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources},
    }
    if not summary["source_unchanged"]:
        raise RuntimeError("原附件哈希改变")
    dump_json(output / "数据准备核验.json", summary)
    return {"X": X, "Y": Y, "x_frame": x, "features": features, "targets": targets,
            "primary": primary, "groups": groups, "dictionary": dictionary, "summary": summary}
