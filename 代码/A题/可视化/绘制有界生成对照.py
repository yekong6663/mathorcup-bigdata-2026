"""只读已核验指标；标题与图注留在正文。"""
from pathlib import Path
import sys,os,json
ROOT=Path(__file__).resolve().parents[3]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'代码/.conda/cache/matplotlib'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from 可视化.论文样式 import configure,save_figure,COLORS
from 数据处理.准备数据 import sha256,dump_json


def main():
    source=ROOT/'结果/A题/03_生成迁移/有界对照_v2/统一留出评价.csv'
    assert json.loads((source.parent/'独立核验.json').read_text(encoding='utf-8'))['passed']
    a=pd.read_csv(source).groupby(['style','method']).mean(numeric_only=True)
    styles=['Tripel','Kriek','Lambic'];ys=np.arange(3)
    configure();fig,axes=plt.subplots(1,2,figsize=(9.6,3.7),layout='constrained')
    methods=[('resample','重采样',COLORS['secondary'],'s'),('shared_pca','原共享PCA',COLORS['warning'],'^'),
             ('bounded_quantile','有界分位生成',COLORS['primary'],'o')]
    for j,(method,label,color,marker) in enumerate(methods):
        left=[100*(a.loc[(s,method),'projection_wasserstein']/a.loc[(s,'resample'),'projection_wasserstein']-1) for s in styles]
        right=[100*a.loc[(s,method),'calibrated_candidate_reject_rate'] for s in styles]
        for ax,values in zip(axes,[left,right]):
            ax.scatter(values,ys+(j-1)*.17,label=label,c=color,marker=marker,s=44,zorder=3)
            for v,y in zip(values,ys+(j-1)*.17):ax.annotate(f'{v:.1f}',(v,y),xytext=(5,0),textcoords='offset points',va='center',fontsize=8)
    axes[0].axvline(0,color=COLORS['baseline'],lw=.8,ls='--')
    real=[100*a.loc[(s,'resample'),'calibrated_heldout_reject_rate'] for s in styles]
    axes[1].scatter(real,ys+.34,c=COLORS['accent'],marker='D',s=38,label='真实留出')
    for v,y in zip(real,ys+.34):axes[1].annotate(f'{v:.1f}',(v,y),xytext=(5,0),textcoords='offset points',va='center',fontsize=8)
    axes[0].set_xlabel('投影距离相对重采样变化（%，越低越好）')
    axes[1].set_xlabel('训练内部校准规则的拒绝率（%）')
    axes[0].set_xlim(-15,18);axes[1].set_xlim(-2,53)
    for ax in axes:
        ax.set_yticks(ys,styles);ax.set_ylim(2.65,-.6);ax.grid(axis='x',alpha=.7)
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=8)
    folder=source.parent/'图表'
    save_figure(fig,folder,'生成分布与支持域对照')
    dump_json(folder/'绘图记录.json',{'source_sha256':sha256(source),'code_sha256':sha256(Path(__file__)),
        'aggregation':'six_overlapping_fold_runs_equal_weight_not_independent_confidence_interval',
        'physical_feasibility_claimed':False,'artifacts':{p.name:sha256(p) for p in folder.iterdir() if p.suffix in ['.png','.pdf','.svg']}})


if __name__=='__main__':main()
