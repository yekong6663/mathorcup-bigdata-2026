"""冻结模型的真实留出跨酒款差分诊断；不拟合、不优化、不生成候选真值。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256, git_head

DEFECTS = ['dms', 'X4vg', 'diacetyl', 't2n', 'stale_hops']
TOL = 1e-7
BASE = ROOT / '结果/A题/03_生成迁移'
OUT = BASE / '真实跨酒款差分_v1'
VIEW = ROOT / '结果/A题/02_化合物风味分析/当前同规格证据视图_v1'


def model_specs(run):
    main = BASE / '连续Ridge约束_v2/模型'
    local = BASE / '跨结构局部约束_v1'
    return [
        ('PLS10', 'main_design', main / f'{run}_PLS10_constraint.joblib'),
        ('Ridge1000', 'main_design', main / f'{run}_Ridge1000_in_range.joblib'),
        ('PLS8', 'main_previously_viewed_diagnostic', main / f'{run}_PLS8_diagnostic.joblib'),
        ('ExtraTrees', 'main_previously_viewed_diagnostic', main / f'{run}_ExtraTrees_diagnostic.joblib'),
        ('PLS6', 'local_previously_viewed_diagnostic', local / f'{run}_PLS6.joblib'),
        ('RandomForest', 'local_previously_viewed_diagnostic', local / f'{run}_RandomForest.joblib'),
    ]


def ratio(a, b):
    return float(a / b) if b > 0 else None


def binary_metrics(truth, prediction, weight):
    tp = float(weight[truth & prediction].sum())
    fn = float(weight[truth & ~prediction].sum())
    tn = float(weight[~truth & ~prediction].sum())
    fp = float(weight[~truth & prediction].sum())
    sensitivity, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
    return dict(
        observed_nonincrease_weight=tp + fn, observed_increase_weight=tn + fp,
        predicted_nonincrease_weight=tp + fp,
        nonincrease_sensitivity=sensitivity, increase_specificity=specificity,
        nonincrease_balanced_accuracy=(sensitivity + specificity) / 2
        if sensitivity is not None and specificity is not None else None,
        observed_increase_given_predicted_nonincrease=ratio(fp, tp + fp),
        nonincrease_accuracy=(tp + tn) / float(weight.sum()),
    )


def summarize(frame, joint=False):
    rows = []
    for selection in ['all_pairs', 'nearest_feature_only']:
        part = frame if selection == 'all_pairs' else frame[frame.is_nearest]
        group_cols = ['model'] if joint else ['model', 'sensory_target']
        for keys, group in part.groupby(group_cols):
            if not isinstance(keys, tuple):
                keys = (keys,)
            w = group.pair_weight.to_numpy(float) if selection == 'all_pairs' else np.ones(len(group))
            observed = group.observed_nonincrease.to_numpy(bool)
            predicted = group.predicted_nonincrease.to_numpy(bool)
            n_units = len(group[['run', 'source_beer']].drop_duplicates())
            assert n_units == 22 and abs(w.sum() - 22) < 1e-9
            row = dict(selection=selection, model=keys[0], raw_pairs=len(group),
                       source_run_units=n_units, unique_source_beers=group.source_beer.nunique(),
                       unique_target_beers=group.target_beer.nunique(),
                       observed_nonincrease_pairs=int(observed.sum()),
                       predicted_nonincrease_pairs=int(predicted.sum()),
                       **binary_metrics(observed, predicted, w))
            if not joint:
                row['sensory_target'] = keys[1]
                error = np.abs(group.predicted_delta - group.observed_delta).to_numpy()
                zero_error = np.abs(group.observed_delta).to_numpy()
                mae = float(np.average(error, weights=w))
                zero_mae = float(np.average(zero_error, weights=w))
                true_sign = np.where(group.observed_delta > TOL, 1,
                                     np.where(group.observed_delta < -TOL, -1, 0))
                pred_sign = np.where(group.predicted_delta > TOL, 1,
                                     np.where(group.predicted_delta < -TOL, -1, 0))
                row.update(delta_mae=mae, zero_delta_mae=zero_mae,
                           relative_mae_reduction=1 - mae / zero_mae if zero_mae > 0 else None,
                           three_way_sign_accuracy=float(np.average(true_sign == pred_sign, weights=w)),
                           observed_equal_pairs=int((true_sign == 0).sum()))
            rows.append(row)
    return pd.DataFrame(rows)


def export_current_evidence():
    source = ROOT / '结果/A题/02_化合物风味分析/双建议诊断_v1/同规格Ridge证据卡_不改排名.csv'
    c = pd.read_csv(source)
    # 仅显式选当前列；旧混合流程质量和旧证据名不向新接口传播。
    columns = [
        'target', 'rank', 'feature', 'graph_label', 'reference_direction', 'reference_coefficient',
        'frequency_1000', 'sign_consistency_1000',
        'fixed_ridge_mae', 'fixed_ridge_median_mae', 'fixed_ridge_relative_mae_reduction',
        'fixed_ridge_r2', 'fixed_ridge_permutation_mae_increase',
        'fixed_ridge_positive_fold_fraction', 'fixed_ridge_evidence',
        'chemical_support', 'reported_flavor', 'evidence_location', 'source_url',
    ]
    view = c[columns].copy()
    view['model_spec'] = 'Ridge_alpha1000_old_Z_fixed_preprocessing'
    view['interpretation_scope'] = 'conditional_association_not_causal_or_stable_exact_Top3'
    view['chemical_metadata_missing_is_unknown_not_zero'] = True
    assert len(view) == 150 and not view.duplicated(['target', 'rank']).any()
    pd.testing.assert_frame_equal(c[['target', 'rank', 'feature']], view[['target', 'rank', 'feature']])
    counts = view.fixed_ridge_evidence.value_counts().to_dict()
    assert counts == {'探索性/低稳定': 78, '有限': 49, '较充分': 23}
    write_csv(view, VIEW / '当前固定Ridge证据_唯一口径.csv')
    dump_json(VIEW / '字段来源与核验.json', dict(
        rows=150, targets=50, ranking_changed=False, evidence_recomputed=False,
        counts={k: int(v) for k, v in counts.items()},
        source=source.relative_to(ROOT).as_posix(), source_sha256=sha256(source),
        column_sources={k: k for k in columns},
        deprecated_columns_not_exported=['statistical_evidence', 'evidence_1000',
                                        'q1_relative_mae_reduction', 'oof_permutation_mae_increase'],
        artifact_sha256=sha256(VIEW / '当前固定Ridge证据_唯一口径.csv')))


def main():
    for folder in [OUT, VIEW]:
        if folder.exists():
            raise FileExistsError(f'拒绝覆盖既有运行目录：{folder}')
    protocol = ROOT / '文档/03_第三问/A题_真实跨酒款差分验证协议_20261027.md'
    xp = ROOT / '赛题/A题/附件/1.csv'
    yp = ROOT / '结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv'
    cp = BASE / '连续Ridge约束_v2/逐源对照.csv'
    npz_path = BASE / '连续Ridge约束_v2/候选与预测.npz'
    advice = ROOT / '建议——另一个codex/12_三问建模与结果再次审核_20261027.md'
    audit_record = ROOT / '建议——另一个codex/审读记录/再次技术审核复算_20261027.json'
    x = pd.read_csv(xp, dtype={'beer': str}).set_index('beer', verify_integrity=True)
    y = pd.read_csv(yp, dtype={'beer': str}).set_index('beer', verify_integrity=True)
    assert set(x.index) == set(y.index)
    with np.load(npz_path) as data:
        features, targets = data['features'].tolist(), data['targets'].tolist()
    jdx = [targets.index(t) for t in DEFECTS]
    old = pd.read_csv(cp, dtype={'source_beer': str}).query(
        "method=='continuous_ridge' and scope=='heldout'")
    assert len(old) == 22 and old.source_beer.nunique() == 11
    paths = [Path(__file__), protocol, xp, yp, cp, npz_path, advice, audit_record]
    for run in sorted(old.run.unique()):
        paths.append(BASE / '原量表与迁移_v1/折内模型' / f'{run}.joblib')
        paths.extend(path for _, _, path in model_specs(run))
    initial_hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}
    records, pair_index, point_records, splits = [], [], [], []
    with threadpool_limits(limits=1):
        for run in sorted(old.run.unique()):
            pack = joblib.load(BASE / '原量表与迁移_v1/折内模型' / f'{run}.joblib')
            train_ids, valid_ids = set(pack['train_beer']), set(pack['valid_beer'])
            assert not train_ids & valid_ids
            valid = x.loc[sorted(valid_ids)]
            source_ids = valid.index[valid.tasting_category_fine.eq('Pils/Lager')].tolist()
            target_ids = valid.index[valid.tasting_category_fine.eq('Tripel')].tolist()
            assert set(source_ids) == set(old.loc[old.run.eq(run), 'source_beer'])
            assert source_ids and target_ids
            ids = source_ids + target_ids
            raw = x.loc[ids, features].to_numpy(float)
            true = y.loc[ids, targets].to_numpy(float)
            assert np.isfinite(true).all()
            g = pack['generator']
            u = g['scaler'].transform(g['imputer'].transform(raw))
            distance = np.linalg.norm(u[:len(source_ids), None] - u[None, len(source_ids):], axis=2)
            closest = distance.argmin(axis=1)
            splits.append(dict(run=run, train_beer=sorted(train_ids), valid_beer=sorted(valid_ids),
                               source_beer=source_ids, target_beer=target_ids))
            for si, source in enumerate(source_ids):
                for ti, target in enumerate(target_ids):
                    pair_index.append(dict(run=run, source_beer=source, target_beer=target,
                        pair_weight=1 / len(target_ids), source_to_target_distance=float(distance[si, ti]),
                        is_nearest=bool(ti == closest[si])))
            for model_name, role, model_path in model_specs(run):
                model = joblib.load(model_path)
                prediction = np.clip(model.predict(raw), 0, 6)
                assert prediction.shape == true.shape and np.isfinite(prediction).all()
                for i, beer in enumerate(ids):
                    for name, j in zip(DEFECTS, jdx):
                        point_records.append(dict(run=run, beer=beer, model=model_name,
                            sensory_target=name, observed=float(true[i, j]), predicted=float(prediction[i, j])))
                for si, source in enumerate(source_ids):
                    for ti, target in enumerate(target_ids):
                        k = len(source_ids) + ti
                        for name, j in zip(DEFECTS, jdx):
                            actual = float(true[k, j] - true[si, j])
                            estimated = float(prediction[k, j] - prediction[si, j])
                            records.append(dict(run=run, source_beer=source, target_beer=target,
                                model=model_name, model_role=role, sensory_target=name,
                                pair_weight=1 / len(target_ids), is_nearest=bool(ti == closest[si]),
                                observed_delta=actual, predicted_delta=estimated,
                                observed_nonincrease=actual <= TOL, predicted_nonincrease=estimated <= TOL))
    frame, pairs = pd.DataFrame(records), pd.DataFrame(pair_index)
    assert not pairs.duplicated(['run', 'source_beer', 'target_beer']).any()
    assert not frame.duplicated(['run', 'source_beer', 'target_beer', 'model', 'sensory_target']).any()
    assert len(frame) == len(pairs) * 6 * 5 and pairs.is_nearest.sum() == 22
    assert np.isclose(pairs.pair_weight.sum(), 22)
    summary = summarize(frame)
    key = ['run', 'source_beer', 'target_beer', 'model', 'model_role', 'pair_weight', 'is_nearest']
    joint = frame.groupby(key, as_index=False).agg(
        observed_nonincrease=('observed_nonincrease', 'all'),
        predicted_nonincrease=('predicted_nonincrease', 'all'))
    joint_summary = summarize(joint, joint=True)
    sources = pairs[['run', 'source_beer']].drop_duplicates()
    audit = json.loads(audit_record.read_text(encoding='utf-8'))
    checked = {str(k): sha256(ROOT / k) == v for k, v in audit['source_sha256'].items()}
    assert all(checked.values())
    OUT.mkdir(parents=True)
    VIEW.mkdir(parents=True)
    for filename, table in [
        ('真实留出配对.csv', pairs), ('逐模型真实差分.csv', frame),
        ('真实点预测.csv', pd.DataFrame(point_records)), ('逐目标差分汇总.csv', summary),
        ('五项联合逐配对.csv', joint), ('五项联合判定汇总.csv', joint_summary),
    ]:
        write_csv(table, OUT / filename)
    dump_json(OUT / '划分身份.json', splits)
    export_current_evidence()
    assert all(sha256(ROOT / p) == value for p, value in initial_hashes.items())
    macro = summary.groupby(['selection', 'model']).agg(
        macro_delta_mae=('delta_mae', 'mean'),
        macro_zero_delta_mae=('zero_delta_mae', 'mean'),
        macro_nonincrease_balanced_accuracy=('nonincrease_balanced_accuracy', 'mean'),
        defined_balanced_targets=('nonincrease_balanced_accuracy', 'count'),
        macro_three_way_sign_accuracy=('three_way_sign_accuracy', 'mean')).reset_index()
    write_csv(macro, OUT / '五维宏平均.csv')
    dump_json(OUT / '运行核验.json', dict(
        passed=True, git_baseline=git_head(), models_refitted=False, candidates_reselected=False,
        model_predictions_clipped_to=[0, 6], numerical_equality_tolerance=TOL,
        external_validation=False, intervention_validation=False,
        pairs=len(pairs), source_run_units=len(sources), unique_source_beers=sources.source_beer.nunique(),
        unique_target_beers=pairs.target_beer.nunique(), nearest_pairs=int(pairs.is_nearest.sum()),
        difference_rows=len(frame), weighting='equal_source_run_then_equal_heldout_target',
        other_codex_saved_inputs_unchanged=checked,
        input_sha256=initial_hashes,
        output_sha256={p.name: sha256(p) for p in OUT.iterdir() if p.is_file()}))
    print(macro.to_string(index=False))
    print(summary.query("selection=='nearest_feature_only' and sensory_target in ['X4vg','stale_hops']")
          [['model','sensory_target','delta_mae','zero_delta_mae','nonincrease_balanced_accuracy',
            'observed_nonincrease_pairs','predicted_nonincrease_pairs',
            'observed_increase_given_predicted_nonincrease']].to_string(index=False))


if __name__ == '__main__':
    main()
