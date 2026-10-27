"""固定参数族、族外诊断及物理证据分层；不生成表格图片。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT
from 可视化.论文样式 import configure, save_figure
import matplotlib.pyplot as plt


def main():
    configure()
    data = ROOT/'结果/A题/03_生成迁移/连续Ridge约束_v2'
    dest = ROOT/'结果/A题/00_审查修正/连续参数收尾_v1/图像'
    tab = pd.read_csv(data/'方法汇总.csv').query("scope=='heldout'").set_index('method')
    colors = ['#2878B5', '#D9534F', '#38946B', '#D9AD34']
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), gridspec_kw={'width_ratios':[1.4,1]})
    x = np.arange(4)
    fields = ['continuous_pass','PLS8_pass','ExtraTrees_pass','nonzero']
    for offset, method, label, color in [(-.18,'previous_dual','原双模型',colors[0]),(.18,'continuous_ridge','连续参数',colors[2])]:
        vals = tab.loc[method,fields].astype(int).to_numpy()
        bars = axes[0].bar(x+offset, vals, .34, label=label, color=color)
        axes[0].bar_label(bars, labels=[f'{v}/22' for v in vals], fontsize=9, padding=3)
    axes[0].set_xticks(x, ['Ridge参数区间','PLS8诊断','ExtraTrees诊断','非零迁移'])
    axes[0].set_ylim(0,27); axes[0].set_yticks([0,5,10,15,20]); axes[0].set_ylabel('源点—划分单位数')
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,1.14),ncol=2); axes[0].grid(axis='y',alpha=.65)
    for i,(name,known,unknown) in enumerate([('原账本',26,84),('逐源核查后',66,44)]):
        axes[1].barh(i,known,color=colors[2]); axes[1].barh(i,unknown,left=known,color=colors[3],hatch='//',edgecolor='white')
        axes[1].text(known/2,i,str(known),ha='center',va='center',color='white',weight='bold')
        axes[1].text(known+unknown/2,i,str(unknown),ha='center',va='center',color='#302D27',weight='bold')
    axes[1].set_yticks([0,1],['原账本','逐源核查后']); axes[1].invert_yaxis()
    axes[1].set_xlim(0,110);axes[1].set_xlabel('源点—缺陷项数（总计110）')
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(facecolor=colors[2],label='可条件判定'),Patch(facecolor=colors[3],hatch='//',label='待实测/映射')],
                   loc='upper center',bbox_to_anchor=(.5,1.14),ncol=2)
    fig.tight_layout(w_pad=2)
    save_figure(fig,dest,'连续参数约束与物理分层')
    detail=pd.read_csv(dest.parent/'固定诊断逐源逐缺陷.csv').query("scope=='heldout'")
    fig,ax=plt.subplots(figsize=(8.7,4.1))
    defects=['dms','X4vg','diacetyl','t2n','stale_hops']
    for offset,name,color,label,marker in [(-.12,'PLS8_diagnostic',colors[0],'PLS8（未约束）','o'),(.12,'ExtraTrees_diagnostic',colors[1],'ExtraTrees（未约束）','^')]:
        groups=[detail[(detail.model==name)&(detail.defect==d)].change.to_numpy() for d in defects]
        for i,values in enumerate(groups):
            jitter=np.linspace(-.045,.045,len(values))
            ax.scatter(i+offset+jitter,values,s=19,color=color,alpha=.62,marker=marker,label=label if i==0 else None)
            ax.plot([i+offset-.08,i+offset+.08],[np.median(values)]*2,color=color,lw=2.2)
    ax.axhline(0,color='#555555',lw=1,ls='--');ax.set_ylabel('候选 − 源点的预测变化（0–6分）')
    ax.set_xticks(range(5),['DMS','4VG','双乙酰','反式2-壬烯醛','陈旧酒花']);ax.grid(axis='y',alpha=.55)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.17),ncol=2)
    fig.tight_layout();save_figure(fig,dest,'冻结诊断逐缺陷分歧')
    # Matplotlib的路径属性会留下行尾空格；只规范SVG文本，不改变几何或配色。
    for svg in dest.glob('*.svg'):
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf8').splitlines())+'\n',encoding='utf8')


if __name__=='__main__':main()
