"""从既有折外汇总绘制成对对照，不修改评价数据。"""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT
from 可视化.论文样式 import configure,save_figure,COLORS
import matplotlib.pyplot as plt

def main():
    base=ROOT/'结果/A题/00_审查修正/联合审查落实_v2'
    frame=pd.read_csv(base/'第一问/缺失汇总.csv')
    cases=[('low_tail',.1),('low_tail',.2),('correlated_block',.1),('correlated_block',.2)]
    a=[];b=[]
    for mechanism,rate in cases:
        for suffix,values in [('',a),('_matched_random',b)]:
            rows=frame[frame.mechanism.eq(mechanism+suffix)&frame.rate.eq(rate)]
            assert len(rows)==1
            values.append(float(rows.mae.iloc[0]))
    clean=float(frame[frame.mechanism.eq('clean')].clean_mae.iloc[0])
    median=float(frame[frame.mechanism.eq('clean')].median_mae.iloc[0])
    configure()
    fig,ax=plt.subplots(figsize=(7.5,3.5),layout='constrained')
    y=np.arange(4)
    ax.axvline(clean,color=COLORS['secondary'],lw=1.3,ls='--',label='原输入 PLS')
    ax.axvline(median,color=COLORS['accent'],lw=1.4,ls=':',label='训练侧中位数')
    ax.hlines(y,np.minimum(a,b),np.maximum(a,b),color='#AEBBC5',lw=1.3,zorder=2)
    ax.scatter(a,y,color=COLORS['warning'],marker='o',s=48,label='结构化缺失',zorder=3)
    ax.scatter(b,y,color=COLORS['primary'],marker='s',s=38,label='等缺失量随机对照',zorder=3)
    for i,(v,w) in enumerate(zip(a,b)):
        ax.annotate(f'{v:.3f}',(v,i),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
        ax.annotate(f'{w:.3f}',(w,i),xytext=(0,-12),textcoords='offset points',ha='center',fontsize=8)
    ax.set_yticks(y,['低值分位 q=0.10','低值分位 q=0.20','相关块 24列','相关块 47列'])
    ax.set_ylim(3.5,-.5);ax.set_xlim(.44,.55);ax.set_xlabel('45维原量表 MAE / 分');ax.grid(axis='x',alpha=.4)
    ax.tick_params(axis='y',length=0)
    handles,labels=ax.get_legend_handles_labels()
    ax.legend([handles[i] for i in [2,3,0,1]],[labels[i] for i in [2,3,0,1]],
              ncol=2,loc='lower center',bbox_to_anchor=(.5,1.02),columnspacing=1.6,fontsize=8.5)
    save_figure(fig,base/'图像','第一问结构化缺失对照')

if __name__=='__main__':main()
