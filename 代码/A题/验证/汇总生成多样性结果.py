"""从冻结诊断表汇总训练参照并绘图；不重采样、不选种子、不改生成器。"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, write_csv, dump_json


def main():
    cp = ROOT/'代码/A题/配置/第三问生成多种子与局部多样性.json'
    cfg = json.loads(cp.read_text(encoding='utf8'))
    out = ROOT/cfg['output_dir']
    paths = [out/'全部种子分布与多样性.csv', out/'真实样本与训练参照.csv',
        out/'修正配对代价与供体集中.csv', out/'跨种子方向一致性.csv', out/'独立核验.json']
    assert json.loads(paths[-1].read_text(encoding='utf8'))['status'] == 'passed'
    frame, train = pd.read_csv(paths[0]), pd.read_csv(paths[1])
    merged = frame.merge(train[['run', 'style', 'training_block_variance_trace']],
        on=['run', 'style'], validate='many_to_one')
    assert merged.training_block_variance_trace.gt(0).all()
    merged['variance_ratio_to_training'] = merged.block_variance_trace/merged.training_block_variance_trace
    summary = merged.groupby(['style', 'method']).agg(
        batches=('seed', 'size'), median_variance_ratio_to_training=('variance_ratio_to_training', 'median'),
        q10_variance_ratio=('variance_ratio_to_training', lambda a: a.quantile(.1)),
        q90_variance_ratio=('variance_ratio_to_training', lambda a: a.quantile(.9)),
        mean_block_unique_fraction=('block_unique_fraction', 'mean'),
        mean_block_near_copy_fraction=('block_training_near_copy_rate', 'mean'),
        mean_full_near_copy_fraction=('near_copy_rate', 'mean'),
        mean_lower_tail_fraction=('lower_training_tail_fraction', 'mean'),
        mean_upper_tail_fraction=('upper_training_tail_fraction', 'mean'),
        mean_crossblock_corr_error=('acid_crossblock_corr_mae_train', 'mean')).reset_index()
    write_csv(summary, out/'局部多样性训练参照汇总.csv')
    # Each point is one replicate's equal-weight six-fold mean; not an independent beer.
    points = merged.groupby(['style', 'method', 'replicate']).agg(
        variance_ratio_to_training=('variance_ratio_to_training', 'mean'),
        projection_wasserstein=('projection_wasserstein', 'mean')).reset_index()
    write_csv(points, out/'种子均值绘图数据.csv')
    plt.rcParams.update({'font.family': ['Times New Roman', 'SimSun'], 'font.size': 10.5,
        'axes.linewidth': .8, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.unicode_minus': False, 'svg.fonttype': 'none', 'svg.hashsalt': 'q3-multiseed-diversity-v1',
        'savefig.facecolor': 'white'})
    colors = {'selected_before': '#D85B55', 'acid_repaired': '#377EBA', 'resample': '#41966F'}
    names = {'selected_before': '修正前', 'acid_repaired': '修正后', 'resample': '重采样'}
    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=150)
    rng = np.random.default_rng(0)
    for si, style in enumerate(cfg['styles']):
        for mi, method in enumerate(cfg['methods']):
            values = points[points['style'].eq(style)&points.method.eq(method)].variance_ratio_to_training.to_numpy()
            assert len(values) == 20
            pos = si*1.5+(mi-1)*.28
            ax.boxplot([values], positions=[pos], widths=.21, patch_artist=True, showfliers=False,
                whis=(10, 90), boxprops=dict(facecolor=colors[method], edgecolor=colors[method], alpha=.28),
                medianprops=dict(color=colors[method], linewidth=1.8),
                whiskerprops=dict(color=colors[method], linewidth=1.),
                capprops=dict(color=colors[method], linewidth=1.))
            ax.scatter(pos+rng.uniform(-.06, .06, len(values)), values, color=colors[method],
                s=14, alpha=.65, edgecolors='white', linewidths=.35, zorder=3)
    ax.axhline(1, color='#C99925', linewidth=1.3, linestyle=(0, (4, 3)), zorder=1)
    ax.set_xticks([0, 1.5, 3], cfg['styles'])
    ax.set_ylabel('酸类块方差 / 真实训练方差')
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', color='#E5E7EB', linewidth=.65)
    ax.set_axisbelow(True)
    handles = [Line2D([0], [0], color=colors[m], marker='o', markersize=4, linewidth=1.4, label=names[m])
        for m in cfg['methods']]
    handles.append(Line2D([0], [0], color='#C99925', linestyle='--', label='训练参照'))
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.14), ncol=4, frameon=False)
    fig.tight_layout(pad=1.2)
    image_dir = out/'图像'
    image_dir.mkdir(exist_ok=True)
    fig.savefig(image_dir/'酸类多样性.png', dpi=320, bbox_inches='tight')
    svg = image_dir/'酸类多样性.svg'
    fig.savefig(svg, bbox_inches='tight', metadata={'Date': None})
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf8').splitlines())+'\n', encoding='utf8')
    plt.close(fig)
    outputs = [out/'局部多样性训练参照汇总.csv', out/'种子均值绘图数据.csv',
        image_dir/'酸类多样性.png', image_dir/'酸类多样性.svg']
    dump_json(out/'汇总绘图记录.json', dict(inputs={p.relative_to(ROOT).as_posix(): sha256(p) for p in paths},
        code_sha256=sha256(Path(__file__)), all_seeds_included=True, embedded_figure_title=False,
        no_confidence_interval_claim=True, artifacts={p.relative_to(out).as_posix(): sha256(p) for p in outputs}))
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
