"""预先固定协议的嵌套交叉验证；外层不参与模型或超参数选择。"""
from __future__ import annotations

import importlib.metadata
import platform
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from 数据处理.准备数据 import ROOT, dump_json, git_head, sha256, write_csv


class TrainingQuantileClipper(TransformerMixin, BaseEstimator):
    """逐列分位数仅由当前训练折估计；保留样本，限制模型输入的外推幅度。"""
    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        self.lower_bounds_ = np.quantile(X, self.lower, axis=0)
        self.upper_bounds_ = np.quantile(X, self.upper, axis=0)
        binary = np.isin(X, [0, 1]).all(axis=0)
        self.lower_bounds_[binary] = 0
        self.upper_bounds_[binary] = 1
        return self

    def transform(self, X):
        return np.clip(X, self.lower_bounds_, self.upper_bounds_)


def candidates(config: dict) -> list[dict]:
    specs = [{"family": "median"}, {"family": "mean"}]
    for indicator in config["missing_indicator_variants"]:
        specs += [{"family": "ridge", "alpha": a, "indicator": indicator} for a in config["ridge_alphas"]]
        specs += [{"family": "pls", "components": c, "indicator": indicator} for c in config["pls_components"]]
    if config.get("compare_training_quantile_clipping", False):
        specs += [{**s, "clip_quantiles": [0.01, 0.99]} for s in list(specs) if s["family"] in ("ridge", "pls")]
    return specs


def make_model(spec: dict):
    if spec["family"] in ("mean", "median"):
        return DummyRegressor(strategy=spec["family"])
    regressor = (Ridge(alpha=spec["alpha"], solver="cholesky") if spec["family"] == "ridge" else
                 PLSRegression(n_components=spec["components"], scale=False, max_iter=1000, tol=1e-7))
    # 截断器保留0/1列边界，以免把稀有缺失标记的1截成0。
    steps = [("imputer", SimpleImputer(strategy="median", add_indicator=spec["indicator"], keep_empty_features=True))]
    if "clip_quantiles" in spec:
        steps.append(("clipper", TrainingQuantileClipper(*spec["clip_quantiles"])))
    return Pipeline(steps + [
        ("constant_filter", VarianceThreshold()),
        ("scaler", StandardScaler()),
        ("regressor", regressor),
    ])


def split_indices(n: int, groups: np.ndarray, folds: int, seed: int):
    if len(np.unique(groups)) < n:
        splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        return list(splitter.split(np.arange(n), groups=groups))
    return list(KFold(n_splits=folds, shuffle=True, random_state=seed).split(np.arange(n)))


def tune(X: np.ndarray, Y: np.ndarray, groups: np.ndarray, primary: np.ndarray,
         config: dict, seed: int) -> tuple[dict, dict, list, list]:
    splits = split_indices(len(X), groups, config["inner_folds"], seed)
    specs = candidates(config)
    records = []
    for index, spec in enumerate(specs):
        loss_sum, count = 0.0, 0
        for train, valid in splits:
            model = make_model(spec)
            model.fit(X[train], Y[train])
            pred = np.asarray(model.predict(X[valid])).reshape(len(valid), Y.shape[1])
            if not np.isfinite(pred).all():
                raise ValueError("内层预测出现非有限值")
            loss_sum += float(np.abs(pred[:, primary] - Y[valid][:, primary]).sum())
            count += len(valid) * int(primary.sum())
        records.append({"candidate": index, **spec, "primary_mae": loss_sum / count})
    # 并列按候选顺序优先简单模型；所有选择仅基于内层预测。
    best = min(records, key=lambda r: (r["primary_mae"], r["candidate"]))
    family_best = {f: min((r for r in records if r["family"] == f), key=lambda r: (r["primary_mae"], r["candidate"]))
                   for f in ("median", "mean", "ridge", "pls")}
    return specs[best["candidate"]], {f: specs[r["candidate"]] for f, r in family_best.items()}, records, splits


def metric_table(Y, pred, targets, primary, repeat, model):
    error = pred - Y
    sse = np.square(error).sum(axis=0)
    sst = np.square(Y - Y.mean(axis=0)).sum(axis=0)
    r2 = np.full(len(targets), np.nan)
    np.divide(sse, sst, out=r2, where=sst > 0)
    return pd.DataFrame({"repeat": repeat, "model": model, "target": targets, "n": len(Y),
                         "primary_scope": primary, "mae": np.abs(error).mean(axis=0),
                         "rmse": np.sqrt(np.square(error).mean(axis=0)), "r2": 1 - r2,
                         "scale": "provided_standardized_Z"})


def long_predictions(beer, targets, pred, kind: str, version: str) -> pd.DataFrame:
    out = pd.DataFrame({"beer": np.repeat(np.asarray(beer), len(targets)), "target": np.tile(targets, len(beer)),
                        "prediction_z": pred.reshape(-1), "prediction_0_6": np.nan,
                        "scale_status": "standardized_only", "prediction_kind": kind, "model_version": version,
                        "no_raw_score_reason": "原始评分及标准化逆变换参数未取得，不能声称真实0–6评分"})
    gaps = pd.DataFrame({"beer": np.repeat(np.asarray(beer), 2),
                         "target": np.tile(["A_acetaldehyde_unmapped", "F_acetaldehyde_unmapped"], len(beer)),
                         "prediction_z": np.nan, "prediction_0_6": np.nan, "scale_status": "no_supervision",
                         "prediction_kind": "not_predicted", "model_version": version,
                         "no_raw_score_reason": "附件未提供该感官项的监督标签；不以化学浓度代替评分"})
    return pd.concat([out, gaps], ignore_index=True)


def mask_observed(X: np.ndarray, rate: float, seed: int) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(seed)
    result = X.copy()
    observed = np.flatnonzero(np.isfinite(result))
    indices = rng.choice(observed, size=round(len(observed) * rate), replace=False)
    result.flat[indices] = np.nan
    return result, len(indices)


def train(data: dict, config: dict, config_path: Path, output: Path) -> dict:
    manifest_path = output / "实验运行记录.json"
    if manifest_path.exists():
        raise FileExistsError("本实验版本已有运行记录，不覆盖；新实验须使用新的output_dir")
    started = time.perf_counter()
    X, Y, groups = data["X"], data["Y"], data["groups"]
    primary, targets = data["primary"], data["targets"]
    beer = data["x_frame"].beer.to_numpy()
    manifest = {"status": "running", "started_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
                "protocol": config, "git_head_at_run": git_head(), "config_sha256": sha256(config_path),
                "source_sha256": data["summary"]["source_sha256"],
                "code_sha256": {p.relative_to(ROOT).as_posix(): sha256(p)
                                for folder in ("数据处理", "评分预测")
                                for p in (ROOT / "代码/A题" / folder).glob("*.py")},
                "python": platform.python_version(), "environment_prefix": __import__("sys").prefix,
                "packages": {p: importlib.metadata.version(p) for p in
                             ("numpy", "pandas", "scipy", "scikit-learn", "openpyxl", "joblib", "matplotlib")},
                "scale": "provided_standardized_Z", "raw_0_6_status": "unresolved",
                "evaluation_scope": "same_sampled_population_new_beer_not_unseen_style_claim",
                "caveat": "附件自身的预处理基于何种样本及原始参数不完整；交叉验证仅保证本队拟合步骤的隔离"}
    dump_json(manifest_path, manifest)
    fold_rows, inner_rows, tuning_rows, choices, metrics, oof_frames, wide_frames, stress = [], [], [], [], [], [], [], []
    preprocessing_records, subgroup_records = [], []
    all_selected_predictions, all_median_predictions = [], []
    with threadpool_limits(limits=1):
        for repeat, seed in enumerate(config["outer_seeds"], 1):
            predictions = {name: np.full_like(Y, np.nan) for name in ("median", "mean", "ridge", "pls", "selected")}
            fold_ids = np.zeros(len(X), dtype=int)
            for fold, (train_idx, valid_idx) in enumerate(split_indices(len(X), groups, config["outer_folds"], seed), 1):
                print(f"第{repeat}轮 外层{fold}/{config['outer_folds']}：内层选择开始", flush=True)
                spec, best_families, tuning, splits = tune(X[train_idx], Y[train_idx], groups[train_idx], primary,
                                                         config, seed + 100 * fold)
                fold_ids[valid_idx] = fold
                fold_rows += [{"beer": beer[i], "repeat": repeat, "outer_fold": fold,
                               "profile_group": int(groups[i])} for i in valid_idx]
                for inner_fold, (it, iv) in enumerate(splits, 1):
                    for part, indices in (("train", it), ("valid", iv)):
                        inner_rows += [{"beer": beer[train_idx[i]], "repeat": repeat, "outer_fold": fold,
                                        "inner_fold": inner_fold, "part": part} for i in indices]
                tuning_rows += [{"repeat": repeat, "outer_fold": fold, **row} for row in tuning]
                fitted = {}
                for family, family_spec in best_families.items():
                    model = make_model(family_spec).fit(X[train_idx], Y[train_idx])
                    fitted[family] = model
                    predictions[family][valid_idx] = np.asarray(model.predict(X[valid_idx])).reshape(len(valid_idx), len(targets))
                chosen = fitted[spec["family"]]
                predictions["selected"][valid_idx] = predictions[spec["family"]][valid_idx]
                choices.append({"repeat": repeat, "outer_fold": fold, "n_train": len(train_idx),
                                "n_valid": len(valid_idx), **spec})
                if isinstance(chosen, Pipeline):
                    imputer = chosen.named_steps["imputer"]
                    preprocessing_records.append({"repeat": repeat, "outer_fold": fold,
                                                  "imputer_statistics": imputer.statistics_.tolist(),
                                                  "indicator_features": imputer.indicator_.features_.tolist() if imputer.add_indicator else [],
                                                  "kept_features": int(chosen.named_steps["constant_filter"].get_support().sum()),
                                                  "scaler_mean": chosen.named_steps["scaler"].mean_.tolist(),
                                                  "scaler_scale": chosen.named_steps["scaler"].scale_.tolist()})
                    if "clipper" in chosen.named_steps:
                        clipper = chosen.named_steps["clipper"]
                        preprocessing_records[-1].update({"clip_lower": clipper.lower_bounds_.tolist(),
                                                          "clip_upper": clipper.upper_bounds_.tolist()})
                for rate in config["mask_rates"]:
                    for mask_repeat in range(1, config["mask_repeats"] + 1):
                        mask_seed = config["stress_seed"] + repeat * 10000 + fold * 100 + mask_repeat
                        masked, count = mask_observed(X[valid_idx], rate, mask_seed)
                        masked_pred = np.asarray(chosen.predict(masked)).reshape(len(valid_idx), len(targets))
                        for scope, subset in (("A_F_prefix_30", primary), ("all_50", np.ones(len(targets), dtype=bool))):
                            stress.append({"repeat": repeat, "outer_fold": fold, "mask_repeat": mask_repeat,
                                           "mask_seed": mask_seed, "rate": rate, "scope": scope,
                                           "n": len(valid_idx), "masked_observed_cells": count,
                                           "mae": float(np.abs(masked_pred[:, subset] - Y[valid_idx][:, subset]).mean()),
                                           "original_mae": float(np.abs(predictions['selected'][valid_idx][:, subset] - Y[valid_idx][:, subset]).mean())})
                print(f"第{repeat}轮 外层{fold}完成，训练侧选择：{spec}", flush=True)
            for model_name, pred in predictions.items():
                if not np.isfinite(pred).all() or (fold_ids == 0).any():
                    raise RuntimeError("外层预测覆盖不完整或出现非有限数")
                metrics.append(metric_table(Y, pred, targets, primary, repeat, model_name))
                wide = pd.DataFrame(pred, columns=targets)
                wide.insert(0, "beer", beer)
                wide.insert(0, "fold", fold_ids)
                wide.insert(0, "repeat", repeat)
                wide.insert(0, "model", model_name)
                wide_frames.append(wide)
            selected = predictions["selected"]
            frame = long_predictions(beer, targets, selected, "outer_oof", config["protocol_version"])
            frame["repeat"] = repeat
            frame["fold"] = np.repeat(fold_ids, len(targets)).tolist() + np.repeat(fold_ids, 2).tolist()
            frame["truth_z"] = Y.reshape(-1).tolist() + [np.nan] * (len(beer) * 2)
            oof_frames.append(frame)
            all_selected_predictions.append(selected)
            all_median_predictions.append(predictions["median"])
            errors = np.abs(selected[:, primary] - Y[:, primary]).mean(axis=1)
            for style in sorted(data["x_frame"].tasting_category_fine.unique()):
                indices = data["x_frame"].tasting_category_fine.eq(style).to_numpy()
                subgroup_records.append({"repeat": repeat, "group_type": "style", "group": style,
                                         "n": int(indices.sum()), "primary_mae": float(errors[indices].mean())})
            burden = np.isnan(X).sum(axis=1)
            for label, indices in (("complete", burden == 0), ("any_missing", burden > 0)):
                if indices.any():
                    subgroup_records.append({"repeat": repeat, "group_type": "input_missingness", "group": label,
                                             "n": int(indices.sum()), "primary_mae": float(errors[indices].mean())})
        print("外层评价完成；以全量数据的独立内层选择确定部署模型", flush=True)
        final_spec, _, final_tuning, final_splits = tune(X, Y, groups, primary, config, config["final_inner_seed"])
        final = make_model(final_spec).fit(X, Y)
        fitted_values = np.asarray(final.predict(X)).reshape(Y.shape)
    metric_frame = pd.concat(metrics, ignore_index=True)
    averaged = metric_frame.groupby(["model", "target", "primary_scope"], as_index=False)[["mae", "rmse", "r2"]].mean()
    scopes = []
    for scope, names in (("A_F_prefix_30", np.array(targets)[primary]), ("all_50", targets)):
        for model_name, group in metric_frame[metric_frame.target.isin(names)].groupby("model"):
            per_repeat = group.groupby("repeat")[["mae", "rmse", "r2"]].mean()
            scopes.append({"scope": scope, "model": model_name, "targets": len(names),
                           "repeats": len(config["outer_seeds"]), **per_repeat.mean().to_dict()})
    baseline = averaged[averaged.model.eq("median")].set_index("target").mae
    chosen_metrics = averaged[averaged.model.eq("selected")].copy()
    chosen_metrics["baseline_median_mae"] = chosen_metrics.target.map(baseline)
    chosen_metrics["mae_reduction"] = chosen_metrics.baseline_median_mae - chosen_metrics.mae
    chosen_metrics["relative_mae_reduction"] = chosen_metrics.mae_reduction / chosen_metrics.baseline_median_mae
    chosen_metrics["category"] = chosen_metrics.target.map(data["dictionary"].set_index("target").category)
    joblib.dump({"pipeline": final, "features": data["features"], "targets": targets,
                 "spec": final_spec, "protocol": config["protocol_version"], "scale": "provided_standardized_Z",
                 "training_min": np.nanmin(X, axis=0), "training_max": np.nanmax(X, axis=0)},
                output / "感官预测模型.joblib", compress=3)
    write_csv(pd.DataFrame(fold_rows), output / "外层样本划分.csv")
    write_csv(pd.DataFrame(inner_rows), output / "内层样本划分.csv")
    write_csv(pd.DataFrame(tuning_rows), output / "内层候选误差.csv")
    write_csv(pd.DataFrame(choices), output / "外层训练侧选择.csv")
    write_csv(pd.DataFrame(final_tuning), output / "全量训练内层选择.csv")
    write_csv(pd.DataFrame([{"beer": beer[i], "inner_fold": f, "part": part}
                            for f, (it, iv) in enumerate(final_splits, 1)
                            for part, indices in (("train", it), ("valid", iv)) for i in indices]), output / "全量训练内层划分.csv")
    write_csv(metric_frame, output / "逐轮逐维误差.csv")
    write_csv(chosen_metrics, output / "逐维验证.csv")
    write_csv(pd.DataFrame(scopes), output / "模型汇总.csv")
    write_csv(pd.concat(oof_frames, ignore_index=True), output / "折外预测长表.csv")
    write_csv(pd.concat(wide_frames, ignore_index=True), output / "各模型折外预测宽表.csv")
    write_csv(pd.DataFrame(subgroup_records), output / "分组误差.csv")
    stress_frame = pd.DataFrame(stress)
    stress_frame["mae_increase"] = stress_frame.mae - stress_frame.original_mae
    write_csv(stress_frame, output / "缺失压力测试.csv")
    final_frame = long_predictions(beer, targets, fitted_values, "full_data_fitted", config["protocol_version"])
    final_frame["missing_features"] = np.repeat(np.isnan(X).sum(axis=1), len(targets)).tolist() + np.repeat(np.isnan(X).sum(axis=1), 2).tolist()
    write_csv(final_frame, output / "全量拟合评分长表.csv")
    dump_json(output / "折内预处理参数.json", preprocessing_records)
    manifest.update({"status": "completed", "elapsed_seconds": round(time.perf_counter() - started, 3),
                     "finished_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
                     "final_model_spec": final_spec, "oof_rows_with_truth": len(X) * len(targets) * len(config["outer_seeds"]),
                     "improved_targets_vs_median": int(chosen_metrics.mae_reduction.gt(0).sum()),
                     "primary_improved_targets_vs_median": int(chosen_metrics.loc[chosen_metrics.primary_scope, "mae_reduction"].gt(0).sum()),
                     "source_unchanged": all(sha256(ROOT / name) == digest for name, digest in manifest["source_sha256"].items()),
                     "artifact_sha256": {p.name: sha256(p) for p in output.iterdir() if p.is_file() and p != manifest_path}})
    if not manifest["source_unchanged"]:
        raise RuntimeError("训练后原附件哈希发生变化")
    dump_json(manifest_path, manifest)
    print(pd.DataFrame(scopes).to_string(index=False), flush=True)
    return manifest


def predict(model_path: Path, input_path: Path, output_path: Path):
    """仅加载本仓库自产模型；未知来源的joblib文件不得反序列化。"""
    if output_path.resolve() == input_path.resolve() or output_path.exists():
        raise ValueError("预测输出必须是新文件，不能覆盖输入或既有实验结果")
    model = joblib.load(model_path)
    frame = pd.read_csv(input_path, dtype={"beer": str})
    if "beer" not in frame or frame.beer.isna().any() or not frame.beer.is_unique:
        raise ValueError("预测输入需要不缺失且唯一的beer标识")
    absent = [f for f in model["features"] if f not in frame]
    X = frame.reindex(columns=model["features"]).apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if np.isinf(X).any():
        raise ValueError("预测输入不能包含无穷数")
    with threadpool_limits(limits=1):
        result = np.asarray(model["pipeline"].predict(X)).reshape(len(X), len(model["targets"]))
    long = long_predictions(frame.beer.to_numpy(), model["targets"], result, "new_input_prediction", model["protocol"])
    training = pd.read_csv(ROOT / "赛题/A题/附件/1.csv", dtype={"beer": str}).set_index("beer")
    training_kind = {}
    for i, beer in enumerate(frame.beer):
        if beer in training.index:
            original = training.loc[beer, model["features"]].to_numpy(dtype=float)
            training_kind[beer] = "training_sample_fitted" if np.array_equal(X[i], original, equal_nan=True) else "modified_known_sample_prediction"
    observed_mask = long.prediction_kind.eq("new_input_prediction") & long.beer.isin(training_kind)
    long.loc[observed_mask, "prediction_kind"] = long.loc[observed_mask, "beer"].map(training_kind)
    extra = pd.DataFrame({"beer": frame.beer, "missing_features": np.isnan(X).sum(axis=1),
                          "outside_training_range_features": ((X < model["training_min"]) | (X > model["training_max"])).sum(axis=1)})
    extra["support_warning"] = np.where(extra.missing_features.gt(0.2 * X.shape[1]), "high_missingness_use_with_caution", "")
    extra["support_warning"] = np.where(extra.outside_training_range_features.gt(0), extra.support_warning + ";outside_training_range", extra.support_warning)
    write_csv(long.merge(extra, on="beer", validate="many_to_one"), output_path)
    dump_json(output_path.with_suffix(".json"), {"model_sha256": sha256(model_path), "input_sha256": sha256(input_path),
                                              "absent_columns_treated_as_missing": absent, "scale": "provided_standardized_Z",
                                              "warning": "范围提示并非经校准的置信概率；新输入若为训练样本，预测仍是拟合值"})
