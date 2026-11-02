"""冻结三档权重，仅在外层训练侧选择逐目标的中位数收缩程度。"""
from pathlib import Path
import json
import os
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, dump_json, write_csv, sha256, git_head
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'代码/.conda/cache/matplotlib'))
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from 评分预测.基线流程 import make_model, metric_table
from 图解释.关键因素 import spec_from_row
from 可视化.论文样式 import configure, save_figure, BLUE, ORANGE
import matplotlib.pyplot as plt


def main():
    started = time.perf_counter()
    config_path = ROOT/'代码/A题/配置/第一问保守预测对照.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    ref_dir, out = ROOT/config['reference_dir'], ROOT/config['output_dir']
    if (out/'运行记录.json').exists():
        raise FileExistsError('已有实验记录；不得覆盖')
    out.mkdir(parents=True, exist_ok=True)
    sources = [config_path, ref_dir/'感官预测模型.joblib', ref_dir/'内层样本划分.csv',
               ref_dir/'外层样本划分.csv', ref_dir/'外层训练侧选择.csv',
               ref_dir/'各模型折外预测宽表.csv', ref_dir/'逐维验证.csv',
               ROOT/'赛题/A题/附件/1.csv', ROOT/'赛题/A题/附件/4.csv',
               ROOT/'代码/A题/评分预测/基线流程.py', ROOT/'代码/A题/图解释/关键因素.py']
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources}
    ref = joblib.load(ref_dir/'感官预测模型.joblib')
    features, targets = ref['features'], ref['targets']
    x = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer': str}).sort_values('beer', kind='stable')
    y = pd.read_csv(ROOT/'赛题/A题/附件/4.csv', dtype={'beer': str}).set_index('beer').loc[x.beer]
    beer = x.beer.to_numpy()
    X, Y = x[features].to_numpy(float), y[targets].to_numpy(float)
    lookup = {b: i for i, b in enumerate(beer)}
    inner = pd.read_csv(ref_dir/'内层样本划分.csv', dtype={'beer': str})
    outer = pd.read_csv(ref_dir/'外层样本划分.csv', dtype={'beer': str})
    choices = pd.read_csv(ref_dir/'外层训练侧选择.csv')
    old = pd.read_csv(ref_dir/'各模型折外预测宽表.csv', dtype={'beer': str})
    metadata = pd.read_csv(ref_dir/'逐维验证.csv').set_index('target').loc[targets]
    scopes = {'A_F_30': metadata.primary_scope.to_numpy(bool),
              'Aroma_Taste_45': metadata.category.isin(['Aroma', 'Taste']).to_numpy(),
              'all_50': np.ones(len(targets), dtype=bool)}
    weights = np.asarray(config['weights'])
    archive, weight_rows, loss_rows, prediction_frames, metrics = {}, [], [], [], []
    fits = 0
    with threadpool_limits(limits=1):
        for repeat in sorted(choices.repeat.unique()):
            predicted = np.full_like(Y, np.nan)
            fold_ids = np.zeros(len(Y), dtype=int)
            for _, row in choices[choices.repeat.eq(repeat)].iterrows():
                fold = int(row.outer_fold)
                tag = f'r{repeat}_f{fold}'
                valid = np.sort([lookup[b] for b in outer.loc[outer.repeat.eq(repeat)&outer.outer_fold.eq(fold), 'beer']])
                train = np.setdiff1d(np.arange(len(Y)), valid)
                inner_pred, inner_median = np.full_like(Y, np.nan), np.full_like(Y, np.nan)
                subset = inner[inner.repeat.eq(repeat)&inner.outer_fold.eq(fold)]
                seen = []
                spec = spec_from_row(row)
                for inner_fold in sorted(subset.inner_fold.unique()):
                    rows = subset[subset.inner_fold.eq(inner_fold)]
                    it = np.sort([lookup[b] for b in rows.loc[rows.part.eq('train'), 'beer']])
                    iv = np.sort([lookup[b] for b in rows.loc[rows.part.eq('valid'), 'beer']])
                    assert not np.intersect1d(it, iv).size
                    np.testing.assert_array_equal(np.union1d(it, iv), train)
                    seen.extend(iv)
                    model = make_model(spec).fit(X[it], Y[it])
                    fits += 1
                    inner_pred[iv] = model.predict(X[iv])
                    inner_median[iv] = np.median(Y[it], axis=0)
                np.testing.assert_array_equal(np.sort(seen), train)
                blended = inner_median[train][None, :, :] + weights[:, None, None]*(inner_pred[train]-inner_median[train])[None, :, :]
                losses = np.abs(blended-Y[train][None, :, :]).mean(axis=1)
                picked = weights[losses.argmin(axis=0)]
                for k, target in enumerate(targets):
                    weight_rows.append({'repeat': repeat, 'outer_fold': fold, 'target': target, 'weight': picked[k]})
                    for j, weight in enumerate(weights):
                        loss_rows.append({'repeat': repeat, 'outer_fold': fold, 'target': target, 'weight': weight, 'inner_mae': losses[j, k]})
                model = make_model(spec).fit(X[train], Y[train])
                fits += 1
                base = np.asarray(model.predict(X[valid]))
                old_base = old[old.model.eq('selected')&old.repeat.eq(repeat)].set_index('beer').loc[beer[valid], targets].to_numpy()
                np.testing.assert_allclose(base, old_base, rtol=1e-9, atol=1e-10)
                median = np.median(Y[train], axis=0)
                predicted[valid] = median + picked*(base-median)
                fold_ids[valid] = fold
                for name, value in {'train': train, 'valid': valid, 'inner_base': inner_pred[train],
                                    'inner_median': inner_median[train], 'weight': picked,
                                    'outer_base': base, 'outer_median': median}.items():
                    archive[f'{tag}_{name}'] = value
            assert np.isfinite(predicted).all() and (fold_ids > 0).all()
            frame = pd.DataFrame(predicted, columns=targets)
            frame.insert(0, 'beer', beer)
            frame.insert(0, 'fold', fold_ids)
            frame.insert(0, 'repeat', repeat)
            frame.insert(0, 'model', 'shrinkage')
            prediction_frames.append(frame)
            for name in ['median', 'selected', 'shrinkage']:
                pred = predicted if name == 'shrinkage' else old[old.model.eq(name)&old.repeat.eq(repeat)].set_index('beer').loc[beer, targets].to_numpy()
                metrics.append(metric_table(Y, pred, targets, scopes['A_F_30'], int(repeat), name))
            print(f'第{repeat}轮完成：权重仅由内层验证选取。', flush=True)
    assert fits == config['maximum_base_fits']
    archive['beer'] = np.asarray(beer, dtype=str)
    archive['targets'] = np.asarray(targets, dtype=str)
    np.savez_compressed(out/'选择与预测记录.npz', **archive)
    write_csv(pd.DataFrame(weight_rows), out/'逐折逐目标权重.csv')
    write_csv(pd.DataFrame(loss_rows), out/'内层权重比较.csv')
    predictions = pd.concat(prediction_frames, ignore_index=True)
    write_csv(predictions, out/'保守折外预测宽表.csv')
    metric = pd.concat(metrics, ignore_index=True)
    write_csv(metric, out/'逐轮逐目标指标.csv')
    scope_rows = []
    for scope, mask in scopes.items():
        for name in ['median', 'selected', 'shrinkage']:
            rows = metric[metric.model.eq(name)&metric.target.isin(np.asarray(targets)[mask])]
            scope_rows.append({'scope': scope, 'model': name, 'mae': rows.mae.mean(), 'rmse': rows.rmse.mean(), 'r2': rows.r2.mean()})
    scope_table = pd.DataFrame(scope_rows)
    write_csv(scope_table, out/'三种范围对照.csv')
    pivot = metric.groupby(['target', 'model']).mae.mean().unstack('model').loc[targets]
    pivot['relative_improvement_vs_v2'] = 1-pivot.shrinkage/pivot.selected
    pivot['relative_improvement_vs_median'] = 1-pivot.shrinkage/pivot['median']
    write_csv(pivot.reset_index(), out/'逐目标改善与退化.csv')
    scores = scope_table.pivot(index='scope', columns='model', values='mae')
    accepted = bool(scores.loc['Aroma_Taste_45', 'shrinkage'] < scores.loc['Aroma_Taste_45', 'selected'] and scores.loc['all_50', 'shrinkage'] <= scores.loc['all_50', 'selected'])
    summary = {'candidate_accepted': accepted, 'default_model_changed': False, 'base_fits': fits,
               'independent_beers': len(Y), 'repeated_predictions': len(predictions),
               'comparison_tolerance': 1e-12,
               'improved_targets_vs_v2': int((pivot.selected-pivot.shrinkage > 1e-12).sum()),
               'unchanged_targets_vs_v2': int((pivot.selected-pivot.shrinkage).abs().le(1e-12).sum()),
               'worse_targets_vs_v2': int((pivot.shrinkage-pivot.selected > 1e-12).sum()),
               'improved_targets_vs_median': int((pivot['median']-pivot.shrinkage > 1e-12).sum()),
               'weight_counts': {str(k): int(v) for k, v in pd.DataFrame(weight_rows).weight.value_counts().items()},
               'scopes': scope_rows, 'seconds': time.perf_counter()-started}
    configure()
    shown = pivot.sort_values('relative_improvement_vs_v2')
    fig, ax = plt.subplots(figsize=(9, 12), layout='constrained')
    delta = 100*shown.relative_improvement_vs_v2
    ax.barh(range(len(shown)), delta, color=np.where(delta.ge(0), BLUE, ORANGE), height=.7)
    ax.set_yticks(range(len(shown)), shown.index, fontsize=8)
    ax.axvline(0, color='#46525E', linewidth=.8)
    ax.set_xlabel('相对于稳健_v2的MAE降低比例（%）')
    ax.grid(axis='x')
    save_figure(fig, out/'图表', '保守预测逐维对照')
    dump_json(out/'运行记录.json', {'config': config, 'git_head': git_head(), 'features': features,
                                   'targets': targets, 'summary': summary, 'source_hashes': hashes,
                                   'code_sha256': sha256(Path(__file__)),
                                   'artifacts': {p.relative_to(out).as_posix(): sha256(p) for p in out.rglob('*') if p.is_file()}})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
