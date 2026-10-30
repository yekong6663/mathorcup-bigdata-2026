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
    fig, ax = plt.subplots(figsize=(7.4, 3.9), layout='constrained')
    labels = ['旧主候选', '零代价', '1个百分点', '3个百分点']
    colors = ['#C94F4F', '#D8AD37', '#3076B5', '#38866A']
    x=table['latent_distance_reduction'].to_numpy()*100
    y=table['tripel_score'].to_numpy()
    for i,(xi,yi,label) in enumerate(zip(x,y,labels)):
        ax.scatter(xi,yi,color=colors[i],marker=['o','s','D','^'][i],s=65,zorder=3)
        ax.annotate(f'{label}  ({xi:.2f}%, {yi:.4f})',(xi,yi),xytext=[(-115,-16),(-115,8),(8,8),(8,8)][i],textcoords='offset points',fontsize=8.5)
    ax.set_xlim(48.5,54.5);ax.set_ylim(.048,.092)
    ax.set_xlabel('潜空间距离下降幅度 / %');ax.set_ylabel('Tripel 平均判别分数')
    ax.grid(alpha=.3)
    out = folder / '图像/风格迁移取舍'
    fig.savefig(out.with_suffix('.png'), dpi=320, bbox_inches='tight', facecolor='white')
    fig.savefig(out.with_suffix('.svg'), bbox_inches='tight', metadata={'Date': None}, facecolor='white')
    plt.close(fig)

if __name__ == '__main__':
    main()
