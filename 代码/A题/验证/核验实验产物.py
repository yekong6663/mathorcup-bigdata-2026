"""从保存的预测重新计算指标，并核验内外层隔离及原始附件哈希。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, dump_json, sha256


def check(folder: Path) -> dict:
    manifest = json.loads((folder / "实验运行记录.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    for name, digest in manifest["source_sha256"].items():
        assert sha256(ROOT / name) == digest, name
    for name, digest in manifest["artifact_sha256"].items():
        assert sha256(folder / name) == digest, name
    truth = pd.read_csv(ROOT / "赛题/A题/附件/4.csv", dtype={"beer": str}).set_index("beer")
    outer = pd.read_csv(folder / "外层样本划分.csv", dtype={"beer": str})
    inner = pd.read_csv(folder / "内层样本划分.csv", dtype={"beer": str})
    targets = pd.read_csv(folder / "目标与尺度字典.csv")
    targets = targets.loc[targets.supervision_status.eq("available"), "target"].tolist()
    for repeat, rows in outer.groupby("repeat"):
        assert rows.beer.is_unique and set(rows.beer) == set(truth.index)
        for fold, validation in rows.groupby("outer_fold"):
            train = rows.loc[rows.outer_fold.ne(fold)]
            assert not set(validation.profile_group) & set(train.profile_group)
            subset = inner[inner.repeat.eq(repeat) & inner.outer_fold.eq(fold)]
            assert set(subset.beer) == set(train.beer)
            seen = []
            for _, split in subset.groupby("inner_fold"):
                it = set(split.loc[split.part.eq("train"), "beer"])
                iv = set(split.loc[split.part.eq("valid"), "beer"])
                assert not it & iv
                assert it | iv == set(train.beer)
                seen.extend(iv)
            assert len(seen) == len(set(seen)) == len(train)
    wide = pd.read_csv(folder / "各模型折外预测宽表.csv", dtype={"beer": str})
    stored = pd.read_csv(folder / "逐轮逐维误差.csv")
    max_difference = 0.0
    for (repeat, model), rows in wide.groupby(["repeat", "model"]):
        assert rows.beer.is_unique and set(rows.beer) == set(truth.index)
        y = truth.loc[rows.beer, targets].to_numpy(float)
        pred = rows[targets].to_numpy(float)
        assert np.isfinite(pred).all()
        recalculated = np.abs(y - pred).mean(axis=0)
        rmse = np.sqrt(np.square(y - pred).mean(axis=0))
        r2 = 1 - np.square(y - pred).sum(axis=0) / np.square(y - y.mean(axis=0)).sum(axis=0)
        recorded = stored[stored.repeat.eq(repeat) & stored.model.eq(model)].set_index("target").loc[targets]
        for name, values in (("mae", recalculated), ("rmse", rmse), ("r2", r2)):
            difference = float(np.max(np.abs(values - recorded[name].to_numpy())))
            max_difference = max(max_difference, difference)
            assert difference < 1e-9, (repeat, model, name, difference)
    oof = pd.read_csv(folder / "折外预测长表.csv", dtype={"beer": str})
    supported = oof[oof.prediction_kind.eq("outer_oof")]
    assert len(supported) == len(truth) * len(targets) * len(manifest["protocol"]["outer_seeds"])
    assert not supported.duplicated(["repeat", "beer", "target"]).any()
    assert oof.prediction_0_6.isna().all()
    assert oof.loc[oof.scale_status.eq("no_supervision"), "prediction_z"].isna().all()
    for repeat, frame in supported.groupby("repeat"):
        pred = frame.pivot(index="beer", columns="target", values="prediction_z").loc[truth.index, targets]
        check_pred = wide[wide.repeat.eq(repeat) & wide.model.eq("selected")].set_index("beer").loc[truth.index, targets]
        np.testing.assert_allclose(pred, check_pred, atol=1e-12)
        actual_truth = frame.pivot(index="beer", columns="target", values="truth_z").loc[truth.index, targets]
        np.testing.assert_allclose(actual_truth, truth[targets], atol=1e-12)
    # 模型序列化后，按保存的字段顺序重算全量拟合值，仅检查接口一致性。
    model = joblib.load(folder / "感官预测模型.joblib")
    x = pd.read_csv(ROOT / "赛题/A题/附件/1.csv", dtype={"beer": str}).sort_values("beer")
    reconstructed = np.asarray(model["pipeline"].predict(x[model["features"]].to_numpy(float))).reshape(len(x), len(targets))
    fitted = pd.read_csv(folder / "全量拟合评分长表.csv", dtype={"beer": str})
    stored_fitted = fitted[fitted.prediction_kind.eq("full_data_fitted")].pivot(index="beer", columns="target", values="prediction_z").loc[x.beer, targets]
    np.testing.assert_allclose(reconstructed, stored_fitted, rtol=1e-10, atol=1e-10)
    result = {"passed": True, "checked_at": "2026-10-24", "source_hashes_unchanged": True,
              "manifest_artifact_hashes_match": True, "outer_inner_isolation": True,
              "oof_rows_with_truth": len(supported), "metric_recalculation_max_abs_difference": max_difference,
              "saved_model_roundtrip_matches": True, "unverified_raw_scores_are_missing": True,
              "checker_sha256": sha256(Path(__file__)), "note": "产物一致性检查，不是额外独立泛化样本"}
    dump_json(folder / "独立产物核验.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(check(p.parse_args().folder.resolve()), ensure_ascii=False, indent=2))
