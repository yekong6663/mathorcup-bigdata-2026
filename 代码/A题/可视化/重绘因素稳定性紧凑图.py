"""将50项目标分成并排两组，保留候选频率及两项Jaccard指标。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT
from 可视化.论文样式 import configure,save_figure,COLORS
import matplotlib.pyplot as plt

def main():
    path=ROOT/'结果/A题/02_化合物风味分析/审查统一_v1/逐维Top3_当前统一交付.csv'
    top=pd.read_csv(path); targets=top.target.drop_duplicates().tolist()
    freq=top.pivot(index='target',columns='rank',values='frequency_1000').loc[targets,[1,2,3]]
    stability=top.drop_duplicates('target').set_index('target').loc[targets]
    assert len(targets)==50 and freq.shape==(50,3)
    configure();cmap=mcolors.LinearSegmentedColormap.from_list('academic_blue',[COLORS['light'],'#87ACD2',COLORS['deep']])
    fig=plt.figure(figsize=(9.1,6.1),layout='constrained')
    grid=fig.add_gridspec(1,4,width_ratios=[1.15,1,1.15,1],wspace=.15)
    axes=[fig.add_subplot(grid[0,i]) for i in range(4)]
    for side in range(2):
        lo=25*side; hi=lo+25; h,sc=axes[side*2:side*2+2]
        values=freq.iloc[lo:hi];im=h.imshow(values,cmap=cmap,vmin=0,vmax=1,aspect='auto')
        h.set_yticks(range(25),targets[lo:hi],fontsize=8.4);h.set_xticks(range(3),['1','2','3'],fontsize=9)
        for i in range(25):
            for j in range(3):
                value=float(values.iloc[i,j]); h.text(j,i,f'{value:.2f}',ha='center',va='center',fontsize=8.4,color='white' if value>.6 else '#27313d')
        h.set_xlabel('候选排名',fontsize=10);h.tick_params(axis='y',length=0)
        for col,marker,color in [('ridge_pls_jaccard','o',COLORS['primary']),('bootstrap_pairwise_jaccard_1000','s',COLORS['secondary'])]:
            sc.scatter(stability[col].iloc[lo:hi],range(25),s=12,marker=marker,color=color,zorder=3)
        sc.set(ylim=(24.5,-.5),yticks=[],xlim=(-.03,1.03),xlabel='Jaccard');sc.tick_params(labelsize=8);sc.grid(axis='x',alpha=.35)
    handles=[Line2D([],[],marker='o',linestyle='',color=COLORS['primary'],label='Ridge / PLS'),
             Line2D([],[],marker='s',linestyle='',color=COLORS['secondary'],label='重采样两两集合')]
    fig.legend(handles=handles,loc='outside lower center',ncol=2,fontsize=8,frameon=False)
    save_figure(fig,ROOT/'结果/A题/04_论文图表/学术配色_v2/02_第二问','逐维候选稳定性')

if __name__=='__main__':main()
