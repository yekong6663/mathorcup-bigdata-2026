"""为当前原量表正文生成匹配尺度的图，并登记正文所有图件来源。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv
from 可视化.论文样式 import configure,save_figure,COLORS
import matplotlib.pyplot as plt

def 绘制等级准确率():
    out=ROOT/'结果/A题/00_审查修正/系统性自查_v3/图像'
    grades=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始量表_v1/主范围各真实等级表现.csv')
    configure()
    fig,ax=plt.subplots(figsize=(6.8,3.5),layout='constrained')
    grade=grades.observed_panel_grade_0_6.to_numpy()
    values=100*grades.grade_accuracy.to_numpy()
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list('bluegreen',['#285EA8','#159DA5'])
    bars=ax.bar(grade,values,width=.58,color='none',zorder=3)
    for bar,value in zip(bars,values):
        ax.imshow(np.linspace(0,1,256)[:,None],extent=(bar.get_x(),bar.get_x()+bar.get_width(),0,value),origin='lower',cmap=cmap,aspect='auto',zorder=3,interpolation='bilinear')
        ax.annotate(f'{value:.1f}%',(bar.get_x()+bar.get_width()/2,value),xytext=(0,4),textcoords='offset points',ha='center',fontsize=10)
    ax.set(xticks=grade,xticklabels=[f'{x}级' for x in grade],ylabel='等级准确率 / %',xlabel='真实品评均分等级',ylim=(0,80))
    ax.grid(axis='y',alpha=.32);ax.tick_params(axis='x',length=0)
    save_figure(fig,out,'原量表主误差与逐档命中')

def main():
    out=ROOT/'结果/A题/00_审查修正/系统性自查_v3';figdir=out/'图像'
    q1=ROOT/'结果/A题/01_感官评分/原始量表_v1'
    metrics=pd.read_csv(q1/'模型汇总.csv');grades=pd.read_csv(q1/'主范围各真实等级表现.csv')
    tips=pd.read_csv(q1/'原始量表逐目标使用提示.csv')
    assert len(tips)==50 and tips.mae_improved.sum()==40
    绘制等级准确率()
    d=tips.copy();d['improvement']=100*(1-d.mae_0_6/d.baseline_median_mae_0_6);d=d.sort_values('improvement')
    fig,axes=plt.subplots(1,2,figsize=(7.5,6.0),layout='constrained',sharex=True)
    for ax,part in zip(axes,[d.iloc[:25],d.iloc[25:]]):
        bars=ax.barh(np.arange(25),part.improvement,color=[COLORS['primary'] if v>=0 else COLORS['warning'] for v in part.improvement])
        for b,v in zip(bars,part.improvement):
            if v<0:b.set_hatch('///')
        ax.set_yticks(np.arange(25),part.target,fontsize=7);ax.axvline(0,color=COLORS['baseline'],lw=.8);ax.grid(axis='x');ax.set_xlabel('相对中位数的 MAE 降低 / %')
    save_figure(fig,figdir,'原量表50维改善与失败')
    write_csv(d[['target','mae_0_6','baseline_median_mae_0_6','improvement']],out/'原量表绘图数值.csv')
    registry=[
      (1,'5.2','原量表主误差与逐档命中',figdir/'原量表主误差与逐档命中.png',q1/'模型汇总.csv','raw_0_6'),
      (2,'5.2','原量表50维改善与失败',figdir/'原量表50维改善与失败.png',q1/'原始量表逐目标使用提示.csv','raw_0_6'),
      (3,'5.3','结构化缺失对照',ROOT/'结果/A题/00_审查修正/联合审查落实_v2/图像/第一问结构化缺失对照.png',ROOT/'结果/A题/00_审查修正/联合审查落实_v2/第一问/缺失汇总.csv','raw_0_6'),
      (4,'6.1','化合物相关网络',ROOT/'结果/A题/04_论文图表/学术配色_v2/02_第二问/化合物相关网络.png',ROOT/'结果/A题/02_化合物风味分析/关联_v1/相关口径核验.json','spearman_not_causal'),
      (5,'6.3','逐维候选稳定性',ROOT/'结果/A题/04_论文图表/学术配色_v2/02_第二问/逐维候选稳定性.png',ROOT/'结果/A题/02_化合物风味分析/稳定性深化_v1/逐维Top3千次复审.csv','historical_Z_Ridge_1000_resamples'),
      (6,'7.3','三风格原量表画像',ROOT/'结果/A题/03_生成迁移/原量表与迁移_v1/图表/三种风格原量表感官画像.png',ROOT/'结果/A题/03_生成迁移/原量表与迁移_v1/生成谱原量表画像汇总.csv','full_fit_8_targets_predicted_raw_0_6'),
      (7,'7.9','目标代价及约束',ROOT/'结果/A题/03_生成迁移/延续创新_v2/图表/延续方案目标代价与预测约束对照.png',ROOT/'结果/A题/03_生成迁移/延续创新_v2/方法对照.csv','model_internal'),
      (8,'7.9','等代价逐源与负例',ROOT/'结果/A题/03_生成迁移/延续创新_v2/图表/等代价逐源改善与负例.png',ROOT/'结果/A题/03_生成迁移/延续创新_v2/等代价逐源对照.csv','11_beers_mean_of_2_heldout_repeats'),
      (9,'7.10','冻结候选预测器分歧',ROOT/'结果/A题/00_审查修正/联合审查落实_v2/图像/第三问冻结候选预测器分歧.png',ROOT/'结果/A题/00_审查修正/联合审查落实_v2/第三问/冻结候选双评估器.csv','predicted_change_not_causal')]
    rows=[]
    for n,section,name,path,source,scale in registry:
        assert path.is_file() and source.is_file()
        rows.append(dict(figure=n,section=section,name=name,image=path.relative_to(ROOT).as_posix(),source=source.relative_to(ROOT).as_posix(),scale=scale,image_sha256=sha256(path),source_sha256=sha256(source)))
    write_csv(pd.DataFrame(rows),out/'正文图件证据索引.csv')
    dump_json(out/'绘图核验.json',dict(passed=True,new_figures=2,body_figures=9,raw_target_count=50,improved_targets=40,not_improved_targets=10,
      sources={p.relative_to(ROOT).as_posix():sha256(p) for p in [q1/'模型汇总.csv',q1/'主范围各真实等级表现.csv',q1/'原始量表逐目标使用提示.csv']},
      embedded_titles=False,script_sha256=sha256(Path(__file__))))

if __name__=='__main__':main()
