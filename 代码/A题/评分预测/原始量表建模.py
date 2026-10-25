"""真实0–6评分重建模：嵌套选择、同啤酒隔离、连续均分与约定整数等级分开。"""
from pathlib import Path
import sys
import json
import argparse
import time
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256
from 评分预测.基线流程 import make_model, candidates, split_indices, mask_observed

CFG = ROOT/'代码/A题/配置/第一问原始评分.json'


def grade(a):
    return np.floor(np.clip(a, 0, 6) + .5).astype(int)


def tune_raw(X, Y, groups, primary, cfg, seed):
    specs = candidates(cfg)
    splits = split_indices(len(X), groups, cfg['inner_folds'], seed)
    rows = []
    for index, spec in enumerate(specs):
        total, count = 0., 0
        for tr, va in splits:
            p = np.clip(make_model(spec).fit(X[tr], Y[tr]).predict(X[va]), 0, 6)
            total += np.abs(p[:, primary]-Y[va][:, primary]).sum()
            count += len(va)*primary.sum()
        rows.append({'candidate': index, 'spec': json.dumps(spec, sort_keys=True),
                     'raw_primary_mae': float(total/count)})
    best = min(rows, key=lambda a: (a['raw_primary_mae'], a['candidate']))
    return specs[best['candidate']], rows, splits


def evaluate(Y, P, targets, repeat, model):
    rows = []
    G, T = grade(P), grade(Y)
    for j, target in enumerate(targets):
        err = P[:, j]-Y[:, j]
        ss = np.square(Y[:, j]-Y[:, j].mean()).sum()
        rows.append({'repeat': repeat, 'model': model, 'target': target, 'n': len(Y),
                     'mae_0_6': float(np.abs(err).mean()), 'rmse_0_6': float(np.sqrt(np.square(err).mean())),
                     'r2': float(1-np.square(err).sum()/ss) if ss else None,
                     'grade_accuracy': float((G[:, j] == T[:, j]).mean()),
                     'grade_within_one': float((np.abs(G[:, j]-T[:, j]) <= 1).mean()),
                     'grade_mae': float(np.abs(G[:, j]-T[:, j]).mean())})
    return rows


def run():
    assert Path(sys.prefix).resolve() == (ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cfg = json.loads(CFG.read_text(encoding='utf-8'))
    out, audit = ROOT/cfg['output_dir'], ROOT/cfg['source_audit_dir']
    if out.exists():
        raise FileExistsError('不覆盖原始量表实验')
    rec = json.loads((audit/'来源核验.json').read_text(encoding='utf-8'))
    assert rec['summary']['raw_scale_verified']
    for name, digest in rec['artifacts'].items():
        assert sha256(audit/name) == digest
    x = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer': str}).sort_values('beer').reset_index(drop=True)
    raw = pd.read_csv(audit/'真实0至6评分均值宽表.csv', dtype={'beer': str}).set_index('beer').loc[x.beer]
    features, targets = x.columns[3:].tolist(), raw.columns.tolist()
    panel = pd.read_excel(ROOT/'赛题/A题/附件/8.xlsx', sheet_name='Sensory names')
    category = panel[panel.dataset.eq('Trained panel')].set_index('R_name').Category_Paper
    primary = np.array([category[t] in ['Aroma', 'Taste'] for t in targets])
    assert primary.sum() == 45 and len(targets) == 50
    X, Y = x[features].to_numpy(float), raw.to_numpy(float)
    assert np.isfinite(Y).all() and ((Y >= 0)&(Y <= 6)).all()
    groups = pd.factorize(pd.util.hash_pandas_object(x[features], index=False))[0]
    folds = pd.read_csv(ROOT/cfg['reuse_outer_folds'], dtype={'beer': str})
    byid = {b: i for i, b in enumerate(x.beer)}
    out.mkdir(parents=True)
    start = time.perf_counter()
    metric, oof, choices, inner_scores, inner_ids, stresses, preprocess = [], [], [], [], [], [], []
    with threadpool_limits(limits=1):
        for rep, rr in folds.groupby('repeat'):
            pred = {m: np.full_like(Y, np.nan) for m in ['selected', 'median', 'mean']}
            fi = np.zeros(len(Y), int)
            for fold in sorted(rr.outer_fold.unique()):
                tr = [byid[b] for b in rr.loc[rr.outer_fold.ne(fold), 'beer']]
                va = [byid[b] for b in rr.loc[rr.outer_fold.eq(fold), 'beer']]
                assert not set(groups[tr]) & set(groups[va])
                print(f'原始量表 第{rep}轮第{fold}折：内层选择', flush=True)
                spec, tuning, splits = tune_raw(X[tr], Y[tr], groups[tr], primary, cfg,
                                               cfg['inner_seed_base']+100*int(rep)+int(fold))
                inner_scores += [{'repeat': int(rep), 'fold': int(fold), **r} for r in tuning]
                for k, (it, iv) in enumerate(splits, 1):
                    for part, indices in [('train', it), ('valid', iv)]:
                        inner_ids += [{'repeat': int(rep), 'fold': int(fold), 'inner_fold': k,
                                       'part': part, 'beer': x.beer.iloc[tr[i]]} for i in indices]
                model = make_model(spec).fit(X[tr], Y[tr])
                pred['selected'][va] = np.clip(model.predict(X[va]), 0, 6)
                for base in ['median', 'mean']:
                    pred[base][va] = make_model({'family': base}).fit(X[tr], Y[tr]).predict(X[va])
                fi[va] = fold
                choices.append({'repeat': int(rep), 'fold': int(fold), 'spec': json.dumps(spec, sort_keys=True)})
                if hasattr(model, 'named_steps'):
                    preprocess.append({'repeat': int(rep), 'fold': int(fold),
                                       'imputer_medians': model.named_steps['imputer'].statistics_.tolist()})
                for rate in cfg['mask_rates']:
                    for mr in range(cfg['mask_repeats']):
                        seed = cfg['stress_seed']+10000*int(rep)+100*int(fold)+mr
                        xx, count = mask_observed(X[va], rate, seed)
                        pp = np.clip(model.predict(xx), 0, 6)
                        stresses.append({'repeat': int(rep), 'fold': int(fold), 'mask_repeat': mr,
                                         'seed': seed, 'rate': rate, 'masked_cells': count,
                                         'mae_0_6_45': float(np.abs(pp[:, primary]-Y[va][:, primary]).mean()),
                                         'unmasked_mae_0_6_45': float(np.abs(pred['selected'][va][:, primary]-Y[va][:, primary]).mean())})
            for name, P in pred.items():
                assert np.isfinite(P).all() and (fi > 0).all()
                metric += evaluate(Y, P, targets, int(rep), name)
                oof.append(pd.DataFrame({'repeat': int(rep), 'fold': np.repeat(fi, len(targets)),
                                        'model': name, 'beer': np.repeat(x.beer.to_numpy(), len(targets)),
                                        'target': np.tile(targets, len(Y)), 'observed_raw_mean_0_6': Y.ravel(),
                                        'prediction_0_6': P.ravel(), 'observed_panel_grade_0_6': grade(Y).ravel(),
                                        'prediction_grade_0_6': grade(P).ravel(), 'raw_scale_verified': True,
                                        'prediction_kind': 'outer_oof'}))
        final, tuning, splits = tune_raw(X, Y, groups, primary, cfg, cfg['final_inner_seed'])
        model = make_model(final).fit(X, Y)
        fitted = np.clip(model.predict(X), 0, 6)
    stats = pd.DataFrame(metric)
    stats['category'] = stats.target.map(category)
    numeric = ['mae_0_6', 'rmse_0_6', 'r2', 'grade_accuracy', 'grade_within_one', 'grade_mae']
    summaries = []
    for name, use in [('Aroma_Taste_45', stats.category.isin(['Aroma', 'Taste'])),
                      ('A_F_prefix_30', stats.target.str.startswith(('A_', 'F_'))), ('all_50', np.ones(len(stats), bool))]:
        for model_name, grp in stats[use].groupby('model'):
            summaries.append({'scope': name, 'model': model_name, 'targets': grp.target.nunique(),
                              **grp.groupby('repeat')[numeric].mean().mean().to_dict()})
    joined = pd.concat(oof, ignore_index=True)
    selected = joined[joined.model.eq('selected')].copy()
    selected['grade_correct'] = selected.prediction_grade_0_6.eq(selected.observed_panel_grade_0_6)
    selected['grade_within_one'] = (selected.prediction_grade_0_6-selected.observed_panel_grade_0_6).abs().le(1)
    grade_metrics = selected[selected.target.map(category).isin(['Aroma', 'Taste'])].groupby('observed_panel_grade_0_6').agg(
        cells=('grade_correct', 'size'), grade_accuracy=('grade_correct', 'mean'), within_one=('grade_within_one', 'mean')).reset_index()
    fitted_table = pd.DataFrame({'beer': np.repeat(x.beer.to_numpy(), len(targets)), 'target': np.tile(targets, len(Y)),
                               'prediction_0_6': fitted.ravel(), 'prediction_grade_0_6': grade(fitted).ravel(),
                               'raw_scale_verified': True, 'prediction_kind': 'full_data_fitted_not_oof'})
    gaps = pd.DataFrame({'beer': np.repeat(x.beer.to_numpy(), 2),
                        'target': np.tile(['A_acetaldehyde_unmapped', 'F_acetaldehyde_unmapped'], len(x)),
                        'prediction_0_6': np.nan, 'prediction_grade_0_6': np.nan,
                        'raw_scale_verified': False, 'prediction_kind': 'no_supervision'})
    write_csv(pd.concat([fitted_table, gaps]), out/'全量拟合真实量表评分.csv')
    write_csv(joined, out/'各模型原始量表折外预测.csv')
    write_csv(stats, out/'逐轮逐维指标.csv')
    write_csv(pd.DataFrame(summaries), out/'模型汇总.csv')
    write_csv(grade_metrics, out/'主范围各真实等级表现.csv')
    write_csv(pd.DataFrame(choices), out/'外层选择.csv')
    write_csv(pd.DataFrame(inner_scores), out/'内层候选误差.csv')
    write_csv(pd.DataFrame(inner_ids), out/'内层样本划分.csv')
    write_csv(folds, out/'外层样本划分.csv')
    write_csv(pd.DataFrame(tuning), out/'全量内层候选误差.csv')
    write_csv(pd.DataFrame(stresses), out/'真实量表缺失压力测试.csv')
    write_csv(pd.DataFrame([{'inner_fold': k, 'part': part, 'beer': x.beer.iloc[i]}
                            for k, (it, iv) in enumerate(splits, 1)
                            for part, indices in [('train', it), ('valid', iv)] for i in indices]), out/'全量内层划分.csv')
    dump_json(out/'折内预处理参数.json', preprocess)
    joblib.dump({'pipeline': model, 'features': features, 'targets': targets, 'spec': final,
                 'scale': 'observed_panel_mean_0_6', 'raw_scale_verified': True, 'protocol': cfg,
                 'source_sha256': rec['source_sha256'], 'source_audit_sha256': sha256(audit/'来源核验.json')},
                out/'真实量表感官预测模型.joblib', compress=3)
    manifest = {'status': 'completed', 'raw_scale_verified': True, 'elapsed_seconds': time.perf_counter()-start,
                'final_spec': final, 'config_sha256': sha256(CFG), 'source_audit_sha256': sha256(audit/'来源核验.json'),
                'source_x_sha256': sha256(ROOT/'赛题/A题/附件/1.csv'), 'oof_selected_rows': len(selected),
                'code_sha256': {p.relative_to(ROOT).as_posix(): sha256(p) for p in
                               [Path(__file__), ROOT/'代码/A题/评分预测/基线流程.py']},
                'artifacts': {p.name: sha256(p) for p in out.iterdir() if p.is_file()}}
    dump_json(out/'运行记录.json', manifest)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)


def predict(input_path, output_path):
    cfg = json.loads(CFG.read_text(encoding='utf-8'))
    bundle = joblib.load(ROOT/cfg['output_dir']/'真实量表感官预测模型.joblib')
    frame = pd.read_csv(input_path, dtype={'beer': str})
    if frame.beer.isna().any() or not frame.beer.is_unique or output_path.exists():
        raise ValueError('输入beer须唯一，输出不能覆盖已有文件')
    X = frame.reindex(columns=bundle['features']).apply(pd.to_numeric, errors='raise').to_numpy(float)
    assert not np.isinf(X).any()
    with threadpool_limits(limits=1):
        P = np.clip(bundle['pipeline'].predict(X), 0, 6)
    original = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer': str}).set_index('beer')
    kinds = []
    for i, beer in enumerate(frame.beer):
        if beer not in original.index:
            kinds.append('new_input_prediction')
        elif np.array_equal(original.loc[beer, bundle['features']].to_numpy(float), X[i], equal_nan=True):
            kinds.append('training_sample_fitted_not_oof')
        else:
            kinds.append('modified_known_sample_prediction')
    result = pd.DataFrame({'beer': np.repeat(frame.beer.to_numpy(), len(bundle['targets'])),
                           'target': np.tile(bundle['targets'], len(frame)), 'prediction_0_6': P.ravel(),
                           'prediction_grade_0_6': grade(P).ravel(), 'raw_scale_verified': True,
                           'prediction_kind': np.repeat(kinds, len(bundle['targets']))})
    write_csv(result, output_path)
    dump_json(output_path.with_suffix('.json'), {'model_sha256': sha256(ROOT/cfg['output_dir']/'真实量表感官预测模型.joblib'),
              'input_sha256': sha256(input_path), 'missing_columns': [f for f in bundle['features'] if f not in frame],
              'missing_targets': ['A_acetaldehyde_unmapped', 'F_acetaldehyde_unmapped'],
              'grade_semantics': 'nearest_integer_half_up_of_predicted_panel_mean'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.input is not None:
        if args.output is None:
            parser.error('--input需要--output')
        predict(args.input, args.output)
    else:
        run()
