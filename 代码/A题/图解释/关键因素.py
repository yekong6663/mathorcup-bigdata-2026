"""第二问统计候选、条件bootstrap稳定性和折外置换诊断。"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from 数据处理.准备数据 import ROOT, dump_json, write_csv
from 评分预测.基线流程 import candidates, make_model
from 图解释.身份与图 import components


def coefficient_matrix(model, features: list[str], n_targets: int) -> np.ndarray:
    names = model.named_steps["imputer"].get_feature_names_out(features)
    names = names[model.named_steps["constant_filter"].get_support()]
    coef = np.asarray(model.named_steps["regressor"].coef_)
    assert coef.shape == (n_targets, len(names)), (coef.shape, n_targets, len(names))
    lookup = {str(name): i for i, name in enumerate(names)}
    result = np.zeros((len(features), n_targets))
    for j, name in enumerate(features):
        if name in lookup:
            result[j] = coef[:, lookup[name]]
    return result


def top_three(coef: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    indices = np.flatnonzero(eligible)
    assert len(indices) >= 3
    order = np.argsort(-np.abs(coef[indices]), axis=0, kind="stable")[:3]
    return indices[order].T  # target x rank


def jaccard(a, b) -> float:
    left, right = set(map(int, a)), set(map(int, b))
    return len(left & right) / len(left | right)


def spec_from_row(row: pd.Series) -> dict:
    family = row["family"]
    spec = {"family": family}
    if family in ("ridge", "pls"):
        spec["indicator"] = str(row["indicator"]).lower() == "true"
        if family == "ridge":
            spec["alpha"] = float(row["alpha"])
        else:
            spec["components"] = int(row["components"])
        if pd.notna(row.get("clip_quantiles")):
            spec["clip_quantiles"] = ast.literal_eval(row["clip_quantiles"])
    return spec


def normalized_cross_correlation(a, b):
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    denominator = np.sqrt(np.square(a).sum(axis=0)[:, None] * np.square(b).sum(axis=0)[None, :])
    return np.divide(a.T @ b, denominator, out=np.zeros((a.shape[1], b.shape[1])), where=denominator > 0)


def style_sensitivity(X, Y, styles):
    x_rank = pd.DataFrame(X).fillna(pd.DataFrame(X).median()).rank().to_numpy(float)
    y_rank = pd.DataFrame(Y).rank().to_numpy(float)
    total = normalized_cross_correlation(x_rank, y_rank)
    within_x, within_y = x_rank.copy(), y_rank.copy()
    for style in np.unique(styles):
        mask = styles == style
        within_x[mask] -= x_rank[mask].mean(axis=0)
        within_y[mask] -= y_rank[mask].mean(axis=0)
    return total, normalized_cross_correlation(within_x, within_y)


def run_statistics(data: dict, graph_info: dict, config: dict, output: Path) -> dict:
    X, Y = data["X"], data["Y"]
    features, targets = data["features"], data["targets"]
    p, d = len(features), len(targets)
    nodes = graph_info["nodes"].set_index("feature").loc[features]
    eligible = nodes.eligible_compound.to_numpy(bool)
    q1_dir = ROOT / config["q1_dir"]
    ref = joblib.load(q1_dir / "感官预测模型.joblib")
    assert ref["features"] == features and ref["targets"] == targets
    reference = coefficient_matrix(ref["pipeline"], features, d)
    ref_top = top_three(reference, eligible)
    bootstrap_count = config["bootstrap_samples"]
    boot_coef = np.zeros((bootstrap_count, p, d), dtype=np.float32)
    boot_top = np.zeros((bootstrap_count, d, 3), dtype=np.int16)
    draws = np.zeros((bootstrap_count, len(X)), dtype=np.int16)
    rng = np.random.default_rng(config["bootstrap_seed"])
    with threadpool_limits(limits=1):
        for b in range(bootstrap_count):
            indices = rng.integers(0, len(X), len(X))
            draws[b] = indices
            model = make_model(ref["spec"]).fit(X[indices], Y[indices])
            coef = coefficient_matrix(model, features, d)
            boot_coef[b] = coef
            boot_top[b] = top_three(coef, eligible)
            if (b + 1) % 50 == 0:
                print(f"bootstrap {b + 1}/{bootstrap_count}完成", flush=True)
    frequency = np.zeros((p, d))
    stability_rows = []
    triangle = np.triu_indices(bootstrap_count, 1)
    for k, target in enumerate(targets):
        frequency[:, k] = np.bincount(boot_top[:, k].reshape(-1), minlength=p) / bootstrap_count
        sets = boot_top[:, k]
        overlap = (sets[:, None, :, None] == sets[None, :, None, :]).sum(axis=(2, 3))
        pairwise = overlap / (6 - overlap)
        stability_rows.append({"target": target, "bootstrap_reference_jaccard": np.mean([jaccard(v, ref_top[k]) for v in sets]),
                               "bootstrap_pairwise_jaccard": pairwise[triangle].mean()})
    sign_consistency = (np.sign(boot_coef) == np.sign(reference)[None, :, :]).mean(axis=0)
    np.savez_compressed(output / "bootstrap记录.npz", coefficients=boot_coef, top3_indices=boot_top, sample_indices=draws)
    q1_config = json.loads((ROOT / config["q1_config"]).read_text(encoding="utf-8"))
    candidate_specs = candidates(q1_config)
    final_scores = pd.read_csv(q1_dir / "全量训练内层选择.csv")
    method_rows = []
    method_top = {}
    with threadpool_limits(limits=1):
        for family in ("ridge", "pls"):
            best = final_scores[final_scores.family.eq(family)].sort_values(["primary_mae", "candidate"]).iloc[0]
            spec = candidate_specs[int(best.candidate)]
            model = make_model(spec).fit(X, Y)
            top = top_three(coefficient_matrix(model, features, d), eligible)
            method_top[family] = top
            for k, target in enumerate(targets):
                for rank, j in enumerate(top[k], 1):
                    method_rows.append({"family": family, "target": target, "rank": rank, "feature": features[j], "spec": json.dumps(spec)})
    for k, row in enumerate(stability_rows):
        row["ridge_pls_jaccard"] = jaccard(method_top["ridge"][k], method_top["pls"][k])
    write_csv(pd.DataFrame(method_rows), output / "跨方法Top3.csv")
    write_csv(pd.DataFrame(stability_rows), output / "逐维集合稳定性.csv")
    # 按已保存的Q1外层训练侧选择重建模型；先确认预测与Q1产物一致。
    fold_table = pd.read_csv(q1_dir / "外层样本划分.csv", dtype={"beer": str})
    choices = pd.read_csv(q1_dir / "外层训练侧选择.csv")
    q1_predictions = pd.read_csv(q1_dir / "各模型折外预测宽表.csv", dtype={"beer": str})
    row_for = {beer: i for i, beer in enumerate(data["x_frame"].beer)}
    repeats = config["permutation_repeats"]
    deltas = np.zeros((len(choices), repeats, p, d), dtype=np.float32)
    fold_keys, group_definitions, group_results = [], [], []
    with threadpool_limits(limits=1):
        for f, (_, choice) in enumerate(choices.iterrows()):
            repeat, fold = int(choice["repeat"]), int(choice.outer_fold)
            selection = fold_table[fold_table.repeat.eq(repeat)]
            valid_beers = selection.loc[selection.outer_fold.eq(fold), "beer"].tolist()
            train_beers = selection.loc[selection.outer_fold.ne(fold), "beer"].tolist()
            valid_idx = np.array([row_for[b] for b in valid_beers])
            train_idx = np.sort(np.array([row_for[b] for b in train_beers]))
            assert not set(valid_beers) & set(train_beers)
            model = make_model(spec_from_row(choice)).fit(X[train_idx], Y[train_idx])
            valid_X, valid_Y = X[valid_idx], Y[valid_idx]
            baseline_pred = np.asarray(model.predict(valid_X))
            expected = q1_predictions[q1_predictions.model.eq("selected") & q1_predictions.repeat.eq(repeat)].set_index("beer").loc[valid_beers, targets]
            np.testing.assert_allclose(baseline_pred, expected, rtol=1e-7, atol=1e-8)
            baseline_mae = np.abs(baseline_pred - valid_Y).mean(axis=0)
            permutations = [np.random.default_rng(config["permutation_seed"] + 1000 * f + r).permutation(len(valid_X)) for r in range(repeats)]
            for r, perm in enumerate(permutations):
                modified = valid_X.copy()
                for j in range(p):
                    modified[:, j] = valid_X[perm, j]
                    delta = np.abs(np.asarray(model.predict(modified)) - valid_Y).mean(axis=0) - baseline_mae
                    deltas[f, r, j] = delta
                    modified[:, j] = valid_X[:, j]
                np.testing.assert_equal(modified, valid_X)
            train_corr = pd.DataFrame(X[train_idx]).corr(method="spearman").fillna(0).to_numpy()
            _, train_groups = components(train_corr, config["redundancy_threshold"])
            for g, indices in enumerate(train_groups):
                if len(indices) < 2:
                    continue
                group_id = f"r{repeat}_f{fold}_g{g}"
                group_definitions.append({"group_id": group_id, "repeat": repeat, "outer_fold": fold,
                                          "n_features": len(indices), "features": json.dumps([features[j] for j in indices]),
                                          "definition": "training_fold_Spearman_connected_component_abs_rho_ge_0.85"})
                group_delta = []
                for perm in permutations:
                    modified = valid_X.copy()
                    modified[:, indices] = valid_X[perm][:, indices]
                    group_delta.append(np.abs(np.asarray(model.predict(modified)) - valid_Y).mean(axis=0) - baseline_mae)
                mean_delta = np.mean(group_delta, axis=0)
                group_results.extend({"group_id": group_id, "target": t, "mae_increase": float(mean_delta[k])} for k, t in enumerate(targets))
            fold_keys.append([repeat, fold])
            print(f"折外置换 {f + 1}/{len(choices)} 完成（全部{p}字段、{repeats}次；含训练侧相关组）", flush=True)
    np.savez_compressed(output / "折外置换数组.npz", deltas=deltas, fold_keys=np.array(fold_keys))
    write_csv(pd.DataFrame(group_definitions), output / "训练折置换组定义.csv")
    write_csv(pd.DataFrame(group_results), output / "相关组置换诊断.csv")
    pi_mean = deltas.mean(axis=(0, 1), dtype=np.float64)
    pi_positive = (deltas.mean(axis=1) > 0).mean(axis=0)
    rho, partial_rho = style_sensitivity(X, Y, data["x_frame"].tasting_category_fine.to_numpy())
    stats = pd.DataFrame({"feature": np.repeat(features, d), "target": np.tile(targets, p),
                          "reference_coefficient": reference.reshape(-1), "bootstrap_top3_frequency": frequency.reshape(-1),
                          "bootstrap_sign_consistency": sign_consistency.reshape(-1),
                          "bootstrap_median_abs_coefficient": np.median(np.abs(boot_coef), axis=0).reshape(-1),
                          "oof_permutation_mae_increase": pi_mean.reshape(-1),
                          "oof_positive_fold_fraction": pi_positive.reshape(-1),
                          "spearman_median_imputed": rho.reshape(-1), "style_adjusted_rank_correlation": partial_rho.reshape(-1)})
    write_csv(stats, output / "全变量统计证据.csv")
    write_csv(pd.DataFrame([{ "bootstrap": b + 1, "target": targets[k], "rank": rank + 1, "feature": features[j]}
                            for b in range(bootstrap_count) for k in range(d) for rank, j in enumerate(boot_top[b, k])]), output / "bootstrap逐次Top3.csv")
    quality = pd.read_csv(q1_dir / "第二问预测质量接口.csv").set_index("target")
    stat_lookup = stats.set_index(["target", "feature"])
    top_rows = []
    for k, target in enumerate(targets):
        q = quality.loc[target]
        for rank, j in enumerate(ref_top[k], 1):
            evidence = stat_lookup.loc[(target, features[j])].to_dict()
            strong = (q.relative_mae_reduction > 0 and q.r2 > 0 and frequency[j, k] >= .6 and
                      sign_consistency[j, k] >= .9 and pi_mean[j, k] > 0 and pi_positive[j, k] >= .7)
            moderate = q.relative_mae_reduction > 0 and frequency[j, k] >= .3 and pi_mean[j, k] > 0
            top_rows.append({"target": target, "rank": rank, "feature": features[j],
                             "reference_direction": "positive" if reference[j, k] > 0 else "negative" if reference[j, k] < 0 else "zero",
                             **evidence, **stability_rows[k], "q1_relative_mae_reduction": q.relative_mae_reduction,
                             "q1_r2": q.r2, "q1_quality": q.q2_prediction_support,
                             "statistical_evidence": "较充分" if strong else "有限" if moderate else "探索性/低稳定",
                             "style_sign_reversal": bool(rho[j, k] * partial_rho[j, k] < 0),
                             "style_association_attenuation": bool(abs(partial_rho[j, k]) < abs(rho[j, k]) / 2)})
    top = pd.DataFrame(top_rows).merge(nodes.reset_index(), on="feature", validate="many_to_one")
    write_csv(top, output / "逐维Top3统计候选.csv")
    dump_json(output / "缺监督目标.json", {"targets": ["Aroma Acetaldehyde", "Flavour Acetaldehyde"],
                                         "status": "no_supervision_no_top3", "reason": "表单有项目而4.csv无对应感官真值，未伪造候选证据"})
    return {"top": top, "statistics": stats, "reference_top": ref_top, "stability": pd.DataFrame(stability_rows),
            "reference_spec": ref["spec"], "q1_oof_reconstruction": "passed", "eligible_count": int(eligible.sum())}
