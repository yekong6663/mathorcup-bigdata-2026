"""从冻结实验产物重绘论文图表；不调用训练、不覆写旧结果。"""
from pathlib import Path
import os
import sys
ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'代码/.conda/cache/matplotlib'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import html
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import networkx as nx
from PIL import Image
from 数据处理.准备数据 import sha256, dump_json, write_csv, git_head
from 可视化.论文样式 import configure, save_figure, CONFIG, COLORS, PRIMARY, TEAL, ORANGE, GRAY

OUT = ROOT/CONFIG['output_dir']
Q1 = ROOT/'结果/A题/01_感官评分'
Q2 = ROOT/'结果/A题/02_化合物风味分析'
AUDIT = ROOT/'结果/A题/00_审查修正/逐项修订_v1'
SOURCES = {}
FIGURES = []
SEQ = mcolors.LinearSegmentedColormap.from_list('academic_blue', [COLORS['light'], '#87ACD2', COLORS['deep']])


def read(path):
    SOURCES[path.relative_to(ROOT).as_posix()] = sha256(path)
    return pd.read_csv(path)


def save(fig, group, name, note, n):
    assert not getattr(fig, '_suptitle', None)
    assert all(not ax.get_title() for ax in fig.axes)
    for ax in fig.axes:
        ax.tick_params(length=3, width=.6)
    save_figure(fig, OUT/group, name)
    FIGURES.append({'group': group, 'name': name, 'png': f'{group}/{name}.png',
                    'caption': note, 'plotted_units': int(n), 'title_embedded': False})


def contrast_text(rgba):
    rgb=np.asarray(rgba[:3]); linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    lum=float(linear@np.array([.2126,.7152,.0722]))
    return '#FFFFFF' if lum < .28 else COLORS['text']


def bar_targets(data, column, name, label, note):
    d=data.sort_values(column).reset_index(drop=True)
    fig, ax=plt.subplots(figsize=(7.1,9.4), layout='constrained')
    values=100*d[column]
    bars=ax.barh(np.arange(len(d)), values, color=np.where(values>=0, PRIMARY, ORANGE), height=.63)
    for bar, value in zip(bars,values):
        if value<0: bar.set_hatch('///'); bar.set_linewidth(.2)
    ax.set_yticks(np.arange(len(d)), d.target, fontsize=8)
    ax.axvline(0,color=COLORS['text'],linewidth=.7)
    ax.set_xlabel(label);ax.grid(axis='x')
    save(fig,'01_第一问',name,note,len(d))


def first_question():
    metrics=read(Q1/'稳健_v2/逐维验证.csv')
    scope=read(Q1/'稳健_v2/任务范围补充评价.csv')
    initial=read(Q1/'基线_v1/模型汇总.csv')
    stress=read(Q1/'稳健_v2/缺失压力汇总.csv')
    b=initial[initial.scope.eq('A_F_prefix_30')].set_index('model')
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),layout='constrained')
    values=[b.loc['median','mae'],b.loc['selected','mae'],scope.iloc[0].selected_mae]
    bars=axes[0].bar(['中位数','首轮选模','稳健选模'],values,color=[GRAY,COLORS['accent'],PRIMARY],width=.6)
    axes[0].bar_label(bars,fmt='%.4f',padding=4,fontsize=8)
    axes[0].set(ylim=(0,max(values)*1.2),ylabel='宏平均MAE（Z尺度）');axes[0].grid(axis='y')
    for (key,g),color,marker in zip(stress.groupby('scope'),[PRIMARY,TEAL],['o','s']):
        g=g.sort_values('rate')
        axes[1].plot([0]+(100*g.rate).tolist(),[g.original_mae.iloc[0]]+g.mae.tolist(),
                     color=color,marker=marker,markersize=4,label={'A_F_prefix_30':'A/F 30维','all_50':'全部50维'}.get(key,key))
    axes[1].set(xlabel='额外随机缺失比例（%）',ylabel='宏平均MAE（Z尺度）',xticks=[0,10,20])
    axes[1].grid(axis='y');axes[1].legend(fontsize=8)
    save(fig,'01_第一问','阶段比较与缺失压力','左：A/F 30维阶段对照；右：原随机单元缺失压力，未合并为45维。',3)
    bar_targets(metrics,'relative_mae_reduction','逐维改善与失败','相对中位数基线的MAE降低（%）',
                '全部50目标，两轮平均；负值表示退化，以暖橙和斜纹双重标识。')
    oof=read(Q1/'稳健_v2/折外预测长表.csv')
    oof=oof[oof.prediction_kind.eq('outer_oof')&oof.repeat.eq(1)]
    chosen=metrics.sort_values('relative_mae_reduction').iloc[[0,len(metrics)//2,-1]].target.tolist()
    fig,axes=plt.subplots(1,3,figsize=(7.1,2.7),layout='constrained')
    for ax,target in zip(axes,chosen):
        d=oof[oof.target.eq(target)]; lo=min(d.truth_z.min(),d.prediction_z.min()); hi=max(d.truth_z.max(),d.prediction_z.max())
        ax.scatter(d.truth_z,d.prediction_z,s=14,color=PRIMARY,alpha=.5,edgecolors='white',linewidths=.25,label=target)
        ax.plot([lo,hi],[lo,hi],color=GRAY,linestyle='--',linewidth=1)
        ax.set(xlabel='真值Z',ylabel='折外预测Z');ax.set_aspect('equal',adjustable='box');ax.legend(fontsize=7.5,loc='upper left');ax.grid(alpha=.55)
    save(fig,'01_第一问','代表维度折外预测','第一轮折外预测；按改善最小、居中、最大确定三个目标，每目标250款。',750)
    styles=read(Q1/'质量深化_v1/逐风格基线比较.csv')
    d=styles[styles.scope.eq('Aroma_Taste_45')].sort_values('relative_mae_reduction')
    fig,ax=plt.subplots(figsize=(7.1,5.9),layout='constrained'); y=np.arange(len(d))
    ax.hlines(y,d.median_mae,d.selected_mae,color=GRAY,linewidth=1.2)
    ax.scatter(d.median_mae,y,c=GRAY,marker='s',s=25,label='训练中位数')
    ax.scatter(d.selected_mae,y,c=PRIMARY,s=30,label='稳健模型')
    ax.set_yticks(y,[f'{r.style}  (n={r.n_beers})'+(' *' if r.n_beers<10 else '') for r in d.itertuples()],fontsize=8)
    ax.set_xlabel('45项香气/味觉的宏平均MAE（Z尺度）');ax.grid(axis='x');ax.legend(fontsize=8)
    save(fig,'01_第一问','逐风格配对误差','22风格，星号表示不足10款；配对线不是置信区间。',len(d))
    conservative=read(Q1/'保守预测对照_v1/逐目标改善与退化.csv')
    bar_targets(conservative,'relative_improvement_vs_v2','保守预测逐维对照','相对稳健_v2的MAE降低（%）',
                '全部50目标，保守预测为候选；该图只表示MAE，不能掩盖RMSE上升。')
    cross=read(Q1/'相对等级候选_v1/方案等级交叉计数.csv')
    counts=cross[[f'scheme_A_grade_{i}' for i in range(7)]].to_numpy();assert counts.sum()==25000
    percent=100*counts/counts.sum()
    fig,ax=plt.subplots(figsize=(5.8,4.6),layout='constrained')
    im=ax.imshow(percent,origin='lower',cmap=SEQ,vmin=0,vmax=percent.max())
    ax.set(xticks=range(7),yticks=range(7),xlabel='方案A：七等分相对等级',ylabel='方案B：尾端稀少相对等级')
    for i in range(7):
        for j in range(7):
            if counts[i,j]:ax.text(j,i,f'{percent[i,j]:.1f}%' if percent[i,j]>=.05 else '<0.1%',ha='center',va='center',fontsize=8,color=contrast_text(im.cmap(im.norm(percent[i,j]))))
    fig.colorbar(im,ax=ax,shrink=.85,label='折外目标预测占比（%）')
    save(fig,'01_第一问','两种相对等级交叉分布','25,000条配对预测，只有250款独立啤酒；两轴均为自定义等级，不是真值混淆矩阵。',25000)
    return scope


def second_question():
    base=Q2/'关联_v1'
    pos=read(base/'图节点位置及编号.csv').set_index('feature')
    edges=read(base/'共表达图边.csv'); nodes=read(base/'节点身份与化学来源.csv').set_index('feature')
    positions={name:row[['x','y']].to_numpy(float) for name,row in pos.iterrows()}
    graph=nx.Graph();graph.add_nodes_from(pos.index);graph.add_edges_from(zip(edges.source,edges.target))
    assert graph.number_of_nodes()==231 and graph.number_of_edges()==266
    fig,ax=plt.subplots(figsize=(7.1,4.6),layout='constrained')
    for sign,color,style in [(1,PRIMARY,'solid'),(-1,ORANGE,'dashed')]:
        part=edges[edges.sign.eq(sign)]
        nx.draw_networkx_edges(graph,positions,edgelist=list(zip(part.source,part.target)),ax=ax,edge_color=color,width=.65,alpha=.4,style=style)
    nx.draw_networkx_nodes(graph,positions,ax=ax,node_color=[PRIMARY if nodes.loc[n,'eligible_compound'] else GRAY for n in graph],
                           node_size=[10+9*np.sqrt(graph.degree(n)) for n in graph],edgecolors='white',linewidths=.35)
    numbers=pos[pos.plot_number.notna()]
    for side in [-1,1]:
        selected=numbers[(numbers.x>=0) if side==1 else (numbers.x<0)].sort_values('y')
        for y,(name,row) in zip(np.linspace(-.7,.7,len(selected)),selected.iterrows()):
            ax.annotate(str(int(row.plot_number)),positions[name],xytext=(side*1.16,y),ha='center',fontsize=8,
                        arrowprops={'arrowstyle':'-','color':GRAY,'linewidth':.6},bbox={'facecolor':'white','edgecolor':'none','pad':1})
    ax.legend(handles=[Line2D([],[],marker='o',linestyle='',color=PRIMARY,label='候选化合物'),
                       Line2D([],[],marker='o',linestyle='',color=GRAY,label='辅助测量'),
                       Line2D([],[],color=PRIMARY,label='正相关'),Line2D([],[],color=ORANGE,linestyle='--',label='负相关')],
              loc='lower center',bbox_to_anchor=(.5,-.08),ncol=4,fontsize=7.5)
    ax.set_axis_off();ax.set_aspect('equal')
    save(fig,'02_第二问','化合物相关网络','复用原节点位置，231节点、266边；正负相关用实/虚线；101孤立点保留，编号对应原节点表。',231)
    sensitivity=read(base/'构图阈值敏感性.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.9),layout='constrained')
    axes[0].plot(sensitivity.threshold,sensitivity.edges,'o-',color=PRIMARY,markersize=4);axes[0].set_ylabel('保留边数')
    axes[1].plot(sensitivity.threshold,sensitivity.isolates,'s--',color=TEAL,markersize=4,label='孤立节点')
    axes[1].plot(sensitivity.threshold,sensitivity.largest_component,'o-',color=PRIMARY,markersize=4,label='最大分量');axes[1].set_ylabel('节点数');axes[1].legend(fontsize=8)
    for ax in axes:ax.set_xlabel('绝对Spearman阈值');ax.grid(axis='y')
    save(fig,'02_第二问','相关阈值敏感性','仅改变构图阈值，样本和原相关矩阵不变。',len(sensitivity))
    top=read(Q2/'审查统一_v1/逐维Top3_当前统一交付.csv')
    targets=top.target.drop_duplicates().tolist()
    freq=top.pivot(index='target',columns='rank',values='frequency_1000').loc[targets,[1,2,3]]
    stability=top.drop_duplicates('target').set_index('target').loc[targets]
    fig,axes=plt.subplots(1,2,figsize=(7.1,9.4),gridspec_kw={'width_ratios':[1.05,1]},layout='constrained')
    im=axes[0].imshow(freq,cmap=SEQ,vmin=0,vmax=1,aspect='auto')
    axes[0].set_yticks(range(50),targets,fontsize=7.5);axes[0].set_xticks(range(3),['Top-1','Top-2','Top-3'])
    for i in range(50):
        for j in range(3):axes[0].text(j,i,f'{freq.iloc[i,j]:.2f}',ha='center',va='center',fontsize=7,color=contrast_text(im.cmap(freq.iloc[i,j])))
    axes[0].set_xlabel('1000次条件重采样入选频率')
    for col,marker,color,label in [('ridge_pls_jaccard','o',PRIMARY,'Ridge / PLS'),('bootstrap_pairwise_jaccard_1000','s',TEAL,'1000次两两集合')]:
        axes[1].scatter(stability[col],range(50),s=18,marker=marker,color=color,label=label)
    axes[1].set(ylim=(49.5,-.5),yticks=[],xlim=(-.04,1.04),xlabel='Top-3 Jaccard');axes[1].grid(axis='x')
    axes[1].legend(loc='lower center',bbox_to_anchor=(.5,1.005),fontsize=7.5)
    save(fig,'02_第二问','逐维候选稳定性','全部50维150候选；新版使用1000次统一交付，旧图200次口径不与新版混用；色值固定0—1。',150)
    shown=top[top.evidence_1000.eq('较充分')].sort_values(['frequency_1000','target','feature'])
    fig,ax=plt.subplots(figsize=(7.1,5.9),layout='constrained');ys=np.arange(len(shown))
    ax.errorbar(shown.frequency_1000,ys,xerr=np.vstack([shown.frequency_1000-shown.mc95_low,shown.mc95_high-shown.frequency_1000]),fmt='o',color=PRIMARY,markersize=4,capsize=2,elinewidth=1,label='1000次频率及95%模拟误差区间')
    ax.scatter(shown.frequency_200,ys,c=COLORS['accent'],marker='x',s=22,label='原200次频率');ax.axvline(.6,color=GRAY,linestyle='--',linewidth=.8)
    ax.set_yticks(ys,[f'{r.target} / {r.feature}' for r in shown.itertuples()],fontsize=7.5)
    ax.set(xlim=(.5,1.02),xlabel='条件重采样Top-3入选频率');ax.grid(axis='x');ax.legend(fontsize=7.5,loc='upper center',bbox_to_anchor=(.5,1.12))
    save(fig,'02_第二问','重点候选模拟误差','20条按预设规则较充分候选；区间是模拟频率误差，不是因果概率或总体置信区间。',len(shown))
    related=top[top.eligible_members.gt(1)].sort_values(['any_member_frequency','target','feature'])
    fig,ax=plt.subplots(figsize=(7.1,max(4.7,.23*len(related))),layout='constrained');ys=np.arange(len(related))
    ax.hlines(ys,related.frequency_1000,related.any_member_frequency,color=GRAY,linewidth=1.2)
    ax.scatter(related.frequency_1000,ys,c=PRIMARY,s=24,label='单体入选');ax.scatter(related.any_member_frequency,ys,c=TEAL,marker='D',s=21,label='组内至少一项入选')
    ax.set_yticks(ys,[f'{r.target} / {r.feature} ({r.eligible_members}项)' for r in related.itertuples()],fontsize=7.5)
    ax.set(xlim=(-.02,1.03),xlabel='1000次条件重采样频率');ax.grid(axis='x');ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,1.1))
    save(fig,'02_第二问','单体与相关组稳定性','保留全部多成员描述组候选；组频率天然不低于单体，不作为额外因果证据。',len(related))
    quality=read(AUDIT/'第一问逐目标使用提示.csv').merge(stability[['bootstrap_pairwise_jaccard_1000']],left_on='target',right_index=True,validate='one_to_one')
    fig,ax=plt.subplots(figsize=(7.1,4.3),layout='constrained')
    for flag,color,marker,label in [(False,PRIMARY,'o','两轮MAE均改善且平均R²>0'),(True,ORANGE,'^','存在预测使用限制')]:
        d=quality[quality.has_prediction_warning.eq(flag)]
        ax.scatter(d.relative_mae_gain*100,d.bootstrap_pairwise_jaccard_1000,c=color,marker=marker,s=31,alpha=.85,edgecolors='white',linewidths=.4,label=label)
    offsets={'alcohol':(5,-12),'bitternes':(-54,8),'clove':(4,8),'acetic':(5,8),'metallic':(12,-17)}
    for name,offset in offsets.items():
        r=quality.set_index('target').loc[name]
        ax.annotate(name,(100*r.relative_mae_gain,r.bootstrap_pairwise_jaccard_1000),xytext=offset,textcoords='offset points',fontsize=8)
    ax.axvline(0,color=GRAY,linestyle='--',linewidth=.8);ax.grid(alpha=.65)
    ax.set(xlabel='相对中位数基线的MAE降低（%，Z尺度）',ylabel='1000次两两Top-3 Jaccard均值',ylim=(-.01,1.02));ax.legend(fontsize=8,loc='upper left')
    save(fig,'00_综合','预测能力与集合稳定性','全部50目标，预测增益和集合稳定性分别判断；颜色/形状不代表显著性或高精度。',50)


def main():
    if Path(sys.prefix).resolve()!=(ROOT/'代码/.conda/envs/mathorcup2026').resolve():raise RuntimeError('请使用本仓库Conda')
    OUT.mkdir(parents=True,exist_ok=True);configure()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        first_question();second_question()
    bad=[str(w.message) for w in caught if any(k in str(w.message).lower() for k in ['glyph','layout','font','legend'])]
    assert not bad,bad
    write_csv(pd.DataFrame(FIGURES),OUT/'图表索引.csv')
    css='body{font-family:Arial,"Microsoft YaHei",sans-serif;color:#4B4453;background:#FBFAFC;margin:30px auto;max-width:1100px}section{background:white;padding:22px;margin:20px 0}img{max-width:100%;max-height:900px;object-fit:contain}p{line-height:1.7}a{color:#593796}'
    sections=[]
    for item in FIGURES:
        sections.append('<section><h2>'+html.escape(item['name'])+'</h2><p>'+html.escape(item['caption'])+'</p><a href="'+item['png']+'"><img src="'+item['png']+'"></a></section>')
    (OUT/'图表总览.html').write_text('<!doctype html><meta charset="utf-8"><style>'+css+'</style><h1>论文图表 · 学术配色 v2</h1><p>名称和图注位于图片外；图片可单独插入正文。三线表将在正式Word/LaTeX写作时直接排版。</p>'+''.join(sections),encoding='utf-8')
    checks=[]
    for f in FIGURES:
        p=OUT/f['png']
        with Image.open(p) as im:
            arr=np.asarray(im.convert('RGB'));checks.append({'file':f['png'],'width':im.width,'height':im.height,'dpi':im.info.get('dpi'), 'pixel_std':float(arr.std())})
            assert im.width>1000 and im.height>500 and arr.std()>5
        for ext in ['svg','pdf']:assert p.with_suffix('.'+ext).stat().st_size>1000
    for source,expected in SOURCES.items():assert sha256(ROOT/source)==expected,source
    dump_json(OUT/'运行记录.json',{'version':CONFIG['version'],'git_head':git_head(),'figure_count':len(FIGURES),'table_count':0,
              'source_hashes':SOURCES,'code_hashes':{str(p.relative_to(ROOT).as_posix()):sha256(p) for p in [Path(__file__),ROOT/'代码/A题/可视化/论文样式.py',ROOT/'代码/A题/配置/论文图表样式_v2.json']},
              'checks':checks,'font_layout_warnings':bad,'source_data_unchanged':True,'embedded_titles':False,
              'q2_frequency_source':'审查统一_v1的1000次结果，非旧200次图简单换色',
              'artifacts':{p.relative_to(OUT).as_posix():sha256(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['运行记录.json','独立核验.json','视觉核查.json']}})
    print(json.dumps({'figures':len(FIGURES),'tables':0,'output':str(OUT),'font_layout_warnings':bad},ensure_ascii=False))


if __name__=='__main__':main()
