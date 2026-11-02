"""训练侧相对等级候选；不恢复原始量表、不部署、不以等级准确率选方案。"""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from 数据处理.准备数据 import ROOT, sha256, dump_json, write_csv, git_head


def grade(prediction, thresholds):
    # shape: samples x targets, thresholds: six x targets。
    return np.column_stack([np.searchsorted(thresholds[:, k], prediction[:, k], side='left')
                            for k in range(prediction.shape[1])]).astype(np.int8)


def main():
    if Path(sys.prefix).resolve() != (ROOT/'代码/.conda/envs/mathorcup2026').resolve():
        raise RuntimeError('必须使用本仓库专属Conda环境')
    cfgpath = ROOT/'代码/A题/配置/第一问相对等级候选.json'
    cfg = json.loads(cfgpath.read_text(encoding='utf-8'))
    ref, out = ROOT/cfg['reference_dir'], ROOT/cfg['output_dir']
    if (out/'运行记录.json').exists():
        raise FileExistsError('既有候选版本不得覆盖')
    source_paths = [cfgpath, ref/'各模型折外预测宽表.csv', ref/'外层样本划分.csv',
                    ref/'逐维验证.csv', ref/'感官预测模型.joblib', ROOT/'赛题/A题/附件/4.csv']
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in source_paths}
    targets = pd.read_csv(source_paths[3]).target.tolist()
    truth = pd.read_csv(source_paths[-1], dtype={'beer': str}).set_index('beer')
    wide = pd.read_csv(source_paths[1], dtype={'beer': str})
    wide = wide[wide.model.eq('selected')].copy()
    folds = pd.read_csv(source_paths[2], dtype={'beer': str})
    records, boundaries, full_boundaries, sensitivity = [], [], [], []
    saved_grades = {s: [] for s in cfg['schemes']}
    order_keys = []
    for (repeat, fold), frame in wide.groupby(['repeat', 'fold'], sort=True):
        train_ids = folds.loc[folds.repeat.eq(repeat)&folds.outer_fold.ne(fold), 'beer'].tolist()
        valid_ids = frame.beer.tolist()
        assert set(valid_ids) == set(folds.loc[folds.repeat.eq(repeat)&folds.outer_fold.eq(fold), 'beer'])
        assert set(train_ids).isdisjoint(valid_ids)
        training = truth.loc[train_ids, targets].to_numpy(float)
        pred = frame[targets].to_numpy(float)
        order_keys.extend((int(repeat), b) for b in valid_ids)
        for scheme, probabilities in cfg['schemes'].items():
            probs = np.asarray(probabilities)
            cuts = np.quantile(training, probs, axis=0)
            assert np.all(np.diff(cuts, axis=0) >= 0)
            current = grade(pred, cuts)
            saved_grades[scheme].append(current)
            shifted = [grade(pred, np.quantile(training, probs+sign*cfg['threshold_sensitivity_probability_shift'], axis=0)) for sign in [-1, 1]]
            for k, target in enumerate(targets):
                boundaries.append({'repeat': repeat, 'outer_fold': fold, 'scheme': scheme, 'target': target,
                                   'n_train': len(train_ids), 'unique_cut_count': len(np.unique(cuts[:, k])),
                                   **{f'cut_{j+1}': cuts[j, k] for j in range(6)}})
                sensitivity.append({'repeat': repeat, 'outer_fold': fold, 'scheme': scheme, 'target': target,
                                    'n': len(valid_ids),
                                    'changed_if_cuts_shift_down': int((shifted[0][:, k] != current[:, k]).sum()),
                                    'changed_if_cuts_shift_up': int((shifted[1][:, k] != current[:, k]).sum()),
                                    'max_step_shift_down': int(np.abs(shifted[0][:, k]-current[:, k]).max()),
                                    'max_step_shift_up': int(np.abs(shifted[1][:, k]-current[:, k]).max())})
            long = pd.DataFrame({'repeat': repeat, 'fold': fold, 'scheme': scheme,
                                 'beer': np.repeat(valid_ids, len(targets)), 'target': np.tile(targets, len(valid_ids)),
                                 'prediction_z': pred.reshape(-1), 'model_grade_0_6': current.reshape(-1),
                                 'prediction_0_6': np.nan, 'raw_scale_verified': False, 'status': 'relative_grade_candidate'})
            gaps = pd.DataFrame({'repeat': repeat, 'fold': fold, 'scheme': scheme,
                                 'beer': np.repeat(valid_ids, 2), 'target': np.tile(cfg['missing_targets'], len(valid_ids)),
                                 'prediction_z': np.nan, 'model_grade_0_6': np.nan, 'prediction_0_6': np.nan,
                                 'raw_scale_verified': False, 'status': 'no_supervision'})
            records.extend([long, gaps])
    for scheme, probabilities in cfg['schemes'].items():
        cuts = np.quantile(truth[targets].to_numpy(float), probabilities, axis=0)
        for k, target in enumerate(targets):
            full_boundaries.append({'scheme': scheme, 'target': target, 'n_train': len(truth),
                                    'purpose': '候选全量边界，未部署', 'unique_cut_count': len(np.unique(cuts[:, k])),
                                    **{f'cut_{j+1}': cuts[j, k] for j in range(6)}})
    assert len(order_keys) == 500 and len(set(order_keys)) == 500
    final = pd.concat(records, ignore_index=True)
    final['model_grade_0_6'] = final.model_grade_0_6.astype('Int64')
    sens = pd.DataFrame(sensitivity)
    sens_summary = sens.groupby(['scheme', 'target'], as_index=False).agg(
        n=('n', 'sum'), down_changes=('changed_if_cuts_shift_down', 'sum'), up_changes=('changed_if_cuts_shift_up', 'sum'),
        max_step_shift_down=('max_step_shift_down', 'max'), max_step_shift_up=('max_step_shift_up', 'max'))
    sens_summary['down_change_fraction'] = sens_summary.down_changes/sens_summary.n
    sens_summary['up_change_fraction'] = sens_summary.up_changes/sens_summary.n
    matrices = {s: np.vstack(v) for s, v in saved_grades.items()}
    scheme_names = list(matrices)
    difference = np.abs(matrices[scheme_names[0]]-matrices[scheme_names[1]])
    scheme_compare = pd.DataFrame({'target': targets, 'n': 500, 'different_grade_fraction': (difference > 0).mean(axis=0),
                                  'mean_absolute_grade_difference': difference.mean(axis=0), 'max_grade_difference': difference.max(axis=0)})
    distribution = pd.MultiIndex.from_product([scheme_names, targets, range(7)], names=['scheme', 'target', 'model_grade_0_6'])
    counts = final[final.status.eq('relative_grade_candidate')].groupby(['scheme', 'target', 'model_grade_0_6']).size().reindex(distribution, fill_value=0).rename('n').reset_index()
    counts['fraction'] = counts.n/500
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [('候选等级折外结果.csv', final), ('逐折分级边界.csv', pd.DataFrame(boundaries)),
                       ('全量训练分级边界_未部署.csv', pd.DataFrame(full_boundaries)), ('逐折阈值敏感性.csv', sens),
                       ('逐目标阈值敏感性.csv', sens_summary), ('逐目标方案差异.csv', scheme_compare), ('候选等级分布.csv', counts)]:
        write_csv(data, out/name)
    summary = {'supported_grade_rows': int(final.status.eq('relative_grade_candidate').sum()),
               'missing_supervision_rows': int(final.status.eq('no_supervision').sum()),
               'independent_beers': len(truth), 'different_grade_fraction_between_schemes': float((difference > 0).mean()),
               'mean_absolute_grade_difference_between_schemes': float(difference.mean()),
               'max_grade_difference_between_schemes': int(difference.max()),
               'fold_target_scheme_rows_with_duplicate_cuts': int(pd.DataFrame(boundaries).unique_cut_count.lt(6).sum()),
               'raw_scale_verified': False, 'default_predictor_changed': False,
               'true_raw_grade_accuracy_computed': False}
    dump_json(out/'运行记录.json', {'config': cfg, 'summary': summary, 'git_head': git_head(), 'targets': targets,
                                   'source_hashes': hashes, 'code_sha256': sha256(Path(__file__)),
                                   'artifacts': {p.name: sha256(p) for p in out.iterdir() if p.is_file()}})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
