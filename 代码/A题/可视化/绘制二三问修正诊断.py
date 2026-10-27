"""无内嵌图名的配对诊断；表格留待Word/LaTeX排版。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT


def save(fig,directory,name):
    directory.mkdir(parents=True,exist_ok=True)
    for ext in ['png','svg','pdf']:fig.savefig(directory/f'{name}.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
    svg=directory/f'{name}.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf8').splitlines())+'\n',encoding='utf8')
    plt.close(fig)


def main():
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
        'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'axes.unicode_minus':False,
        'svg.fonttype':'none','pdf.fonttype':42})
    blue,red,green,yellow='#2878B5','#C84B4B','#35856B','#D4A72C'
    q2=ROOT/'结果/A题/02_化合物风味分析/稳定筛选修正_v1';df=pd.read_csv(q2/'逐维方法比较.csv')
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.1),layout='constrained')
    for ax,col,label in zip(axes,['pairwise_jaccard','oob_three_feature_mae'],['两两平均 Jaccard','三字段袋外 MAE（旧 Z 尺度）']):
        z=df.pivot(index='target',columns='method',values=col);lo=min(z.min().min(),0);hi=z.max().max()*1.06
        ax.plot([lo,hi],[lo,hi],color='#929292',lw=1,ls='--',zorder=0)
        ax.scatter(z.single_coefficient,z.bag_frequency,c=blue,s=29,alpha=.7,edgecolors='white',linewidths=.4,label='频率汇总（预设主方法）')
        ax.scatter(z.single_coefficient,z.bag_mean_abs,c=green,s=22,marker='^',alpha=.7,label='平均绝对系数（比较）')
        ax.set(xlabel='单次系数排序：'+label,ylabel='内层汇总排序：'+label,xlim=(lo,hi),ylim=(lo,hi));ax.grid(alpha=.12);ax.set_axisbelow(True)
    axes[0].legend(frameon=False,fontsize=8,loc='upper left');save(fig,q2/'图像','配对稳定性诊断')
    q3=ROOT/'结果/A题/03_生成迁移/双模型约束_v1';s=pd.read_csv(q3/'方法汇总.csv');s=s[s.scope.eq('heldout')].set_index('method')
    methods=['previous_pls_equal_cost','pls_same_region_budget','dual_same_region_budget'];labels=['原 PLS 等代价','同区域／预算：仅 PLS','同区域／预算：PLS + Ridge']
    fig,axes=plt.subplots(1,2,figsize=(10.7,4.3),gridspec_kw={'width_ratios':[1,1.15]},layout='constrained');yy=np.arange(3)
    axes[0].barh(yy,s.loc[methods,'distance_reduction']*100,color=[blue,yellow,green],height=.48)
    for i,v in enumerate(s.loc[methods,'distance_reduction']*100):axes[0].text(v+.6,i,f'{v:.2f}%',va='center',fontsize=10)
    axes[0].set(yticks=yy,yticklabels=labels,xlim=(0,78),xlabel='平均目标距离下降（%）');axes[0].invert_yaxis()
    for off,col,color,label,marker in [(-.18,'PLS_pass',blue,'PLS','o'),(0,'Ridge1000_pass',green,'Ridge1000','s'),(.18,'Ridge100_pass',red,'Ridge100：未参与优化','^')]:
        vals=s.loc[methods,col];axes[1].scatter(vals,yy+off,s=65,color=color,marker=marker,label=label,zorder=3)
        for i,v in enumerate(vals):axes[1].text(v-.4,i+off,f'{v}/22',ha='right',va='center',fontsize=9)
    axes[1].set(yticks=yy,yticklabels=['','',''],xlim=(-2,25),xticks=[0,5,10,15,22],xlabel='五项预测非增通过数（共 22 个源点—划分单位）');axes[1].invert_yaxis()
    axes[1].legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(.45,1.18),ncol=2)
    for ax in axes:ax.grid(axis='x',alpha=.12);ax.set_axisbelow(True)
    save(fig,q3/'图像','同预算迁移与模型分歧')


if __name__=='__main__':main()
