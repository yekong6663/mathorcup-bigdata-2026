"""展示同20种子的修改代价和局部复制，不增加实验或选择自由度。"""
from pathlib import Path
import sys
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, write_csv, dump_json


def main():
    cfg = json.loads((ROOT/'代码/A题/配置/第三问最小改动酸类修正.json').read_text(encoding='utf8'))
    out, reference = ROOT/cfg['output_dir'], ROOT/cfg['reference_dir']
    assert json.loads((out/'独立核验.json').read_text(encoding='utf8'))['status'] == 'passed'
    assert json.loads((out/'带外修正交付/交付独立核验.json').read_text(encoding='utf8'))['status'] == 'passed'
    frame = pd.read_csv(out/'全部种子对照.csv')
    old = pd.read_csv(reference/'全部种子分布与多样性.csv').query("method == 'acid_repaired'")
    records = []
    for style in ['Tripel', 'Kriek', 'Lambic']:
        new = frame[frame.method.eq('gated_segment')&frame['style'].eq(style)]
        prior = old[old['style'].eq(style)]
        records.append(dict(style=style, movement_before=float(new.old_mean_squared_block_movement.mean()),
            movement_after=float(new.mean_squared_block_movement.mean()),
            movement_reduction=1-new.mean_squared_block_movement.mean()/new.old_mean_squared_block_movement.mean(),
            block_copy_before=float(prior.block_training_near_copy_rate.mean()),
            block_copy_after=float(new.block_training_near_copy_rate.mean()),
            unique_before=float(prior.block_unique_fraction.mean()), unique_after=float(new.block_unique_fraction.mean())))
    table = pd.DataFrame(records)
    write_csv(table, out/'改进收益绘图数据.csv')
    plt.rcParams.update({'font.family': ['Times New Roman', 'SimSun'], 'font.size': 10.5,
        'axes.linewidth': .8, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.unicode_minus': False, 'svg.fonttype': 'none', 'svg.hashsalt': 'gated-repair-v1'})
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.3), dpi=160)
    xx, w = np.arange(3), .32
    for ax, c0, c1, ylabel in [(axes[0], 'movement_before', 'movement_after', '平均三坐标平方改动'),
        (axes[1], 'block_copy_before', 'block_copy_after', '酸类块训练近复制率（%）')]:
        factor = 100 if c0.startswith('block') else 1
        ax.bar(xx-w/2, table[c0]*factor, width=w, color='#D85B55', label='原每点修正', alpha=.9)
        ax.bar(xx+w/2, table[c1]*factor, width=w, color='#377EBA', label='仅修正不合格点', alpha=.9)
        ax.set_xticks(xx, table['style'])
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', color='#E5E7EB', linewidth=.65)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0, .11, 1, 1), pad=1.2)
    d = out/'图像'
    d.mkdir(exist_ok=True)
    fig.savefig(d/'酸类修正对照.png', dpi=320, bbox_inches='tight', facecolor='white')
    svg = d/'酸类修正对照.svg'
    fig.savefig(svg, bbox_inches='tight', facecolor='white', metadata={'Date': None})
    svg.write_text('\n'.join(s.rstrip() for s in svg.read_text(encoding='utf8').splitlines())+'\n', encoding='utf8')
    plt.close(fig)
    dump_json(out/'汇总绘图核验.json', dict(status='passed', code_sha256=sha256(Path(__file__)),
        all_20_seeds_included=True, embedded_title=False, statistics='120_fold_seed_batches_per_style_internal',
        artifacts={p.relative_to(out).as_posix(): sha256(p) for p in [out/'改进收益绘图数据.csv', d/'酸类修正对照.png', svg]}))
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
