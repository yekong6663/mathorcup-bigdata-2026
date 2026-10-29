"""从冻结汇总绘制迁移方案比较，不重新求解模型。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / '代码/A题'))
from 可视化.论文样式 import configure, plt

def main():
    folder = ROOT / '结果/A题/03_生成迁移/竞争风格收益预算_v1'
    table = pd.read_csv(folder / '目标取舍绘图数据.csv')
    assert len(table) == 4 and table['label'].tolist() == [
        '旧主候选', '竞争目标，零代价', '竞争目标，1个百分点', '竞争目标，3个百分点']
    configure()
    plt.rcParams.update({'font.family': ['Times New Roman', 'SimSun'], 'font.size': 9,
                         'svg.hashsalt': 'competitive-dot-v1'})
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), sharey=True,
                             gridspec_kw={'width_ratios': [1.1, 1]}, layout='constrained')
    y = np.arange(4)
    labels = ['旧主候选', '零代价', '1个百分点', '3个百分点']
    colors = ['#C94F4F', '#D8AD37', '#3076B5', '#38866A']
    for ax, field, scale, xlabel, fmt, limit in [
        (axes[0], 'latent_distance_reduction', 100, '潜空间距离下降 / %', '.2f', 67),
        (axes[1], 'tripel_score', 1, '冻结判别器 Tripel 平均分数', '.4f', .107)]:
        values = table[field].to_numpy() * scale
        ax.hlines(y, 0, values, color='#DCE3E7', lw=1.0)
        ax.scatter(values, y, c=colors, s=50, zorder=3)
        for row, value in enumerate(values):
            ax.text(value + limit*.018, row, format(value, fmt), va='center', fontsize=9)
        ax.set_xlim(0, limit); ax.set_xlabel(xlabel); ax.set_yticks(y, labels)
        ax.grid(axis='x', alpha=.35); ax.tick_params(axis='y', length=0)
    axes[0].invert_yaxis()
    out = folder / '图像/风格迁移取舍'
    fig.savefig(out.with_suffix('.png'), dpi=320, bbox_inches='tight', facecolor='white')
    fig.savefig(out.with_suffix('.svg'), bbox_inches='tight', metadata={'Date': None}, facecolor='white')
    plt.close(fig)

if __name__ == '__main__':
    main()
