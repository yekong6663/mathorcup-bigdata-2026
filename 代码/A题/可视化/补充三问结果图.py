"""读取既有折外预测与冻结生成结果，绘制四张正文插图；不重训、不生成核验预览。"""
from pathlib import Path
import os, sys, json, hashlib
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'代码/A题'))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'代码/.conda/cache/matplotlib'))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from 可视化.论文样式 import configure,save_figure,COLORS

OUT=ROOT/'结果/A题/04_论文图表/三问补充_v1'
Q1=ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1'
Q3=ROOT/'结果/A题/03_生成迁移'
STYLES=['Tripel','Kriek','Lambic']
METRICS={'marginal_wasserstein':'边缘距离', 'projection_wasserstein':'投影距离',
    'common_pair_spearman_mae':'相关误差','covariance_relative_frobenius':'协方差误差'}
TARGETS={'A_malt_all':'麦芽香','A_hops_all':'酒花香','A_esters_all':'酯香',
         'acidity':'酸味','bitternes':'苦味','alcohol':'酒精感','body':'醇厚感','co2':'碳酸感'}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(frame,name):frame.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')


def confusion():
    a=np.load(Q1/'折外预测.npz');ix=pd.read_csv(Q1/'折外索引.csv');pm=a['primary']
    matrices={};rows=[];counts=pd.read_csv(Q1/'逐等级指标.csv')
    for name in ['baseline','selected']:
        ids=ix.index[ix.scenario.eq('clean')&ix.model.eq(name)]
        t=np.floor(np.clip(a['truth'][ids][:,pm],0,6)+.5).astype(int).ravel()
        p=a['decision'][ids][:,pm].ravel();cm=np.bincount(t*7+p,minlength=49).reshape(7,7)
        assert len(ids)==500 and cm.sum()==22500
        check=counts[counts.model.eq(name)].set_index('grade').loc[range(7)]
        np.testing.assert_array_equal(cm.sum(axis=1),check.n)
        np.testing.assert_array_equal(cm.diagonal(),check.correct)
        rate=cm/cm.sum(axis=1,keepdims=True)*100;matrices[name]=(cm,rate)
        rows.extend(dict(model=name,true_grade=i,predicted_grade=j,count=int(cm[i,j]),
            row_total=int(cm[i].sum()),row_percent=float(rate[i,j])) for i in range(7) for j in range(7))
    write(pd.DataFrame(rows),'等级混淆绘图数据')
    fig,axes=plt.subplots(1,2,figsize=(6.5,3.2),layout='constrained',sharey=True)
    cmap=LinearSegmentedColormap.from_list('proportion',['#FFFFFF','#C7DDF0',COLORS['primary']])
    for ax,name,label in zip(axes,['baseline','selected'],['冻结PLS','改进流程']):
        cm,rate=matrices[name];im=ax.imshow(rate,vmin=0,vmax=100,cmap=cmap)
        ax.set_xticks(range(7));ax.set_yticks(range(7),[f'{j} ({cm[j].sum()})' for j in range(7)],fontsize=7.5)
        ax.set_xlabel(label+'：预测等级');ax.tick_params(length=0)
        for i in range(7):
            for j in range(7):
                ax.text(j,i,f'{rate[i,j]:.1f}',ha='center',va='center',fontsize=6.8,
                    color='white' if rate[i,j]>60 else COLORS['text'])
        ax.set_xticks(np.arange(-.5,7),minor=True);ax.set_yticks(np.arange(-.5,7),minor=True)
        ax.grid(which='minor',color='white',lw=.7);ax.tick_params(which='minor',length=0)
    axes[0].set_ylabel('真实均分等级（评价单元数）')
    cb=fig.colorbar(im,ax=axes,shrink=.85,fraction=.035,pad=.02);cb.set_label('行内比例/%',fontsize=8)
    save_figure(fig,OUT,'等级混淆图')
    return {name:{'tail_correct':int(m[0].diagonal()[4:].sum()),'tail_total':int(m[0][4:].sum())} for name,m in matrices.items()}


def importance(path):
    a=pd.read_csv(path).query("comparison=='fixed_Ridge1000'").copy()
    assert len(a)==50 and a.target.nunique()==50
    assert a[['spearman','top3_jaccard']].notna().all().all()
    write(a,'重要性一致绘图数据')
    rho=float(a.spearman.median());jac=float(a.top3_jaccard.median())
    # For equal-sized three-element sets, J = intersection/(6-intersection).
    overlap=np.rint(6*a.top3_jaccard/(1+a.top3_jaccard)).astype(int)
    np.testing.assert_allclose(a.top3_jaccard,overlap/(6-overlap),atol=1e-12)
    overlap_counts=np.bincount(overlap,minlength=4)
    bins=np.array([.3,.4,.5,.6,.7,.8]); rho_counts,_=np.histogram(a.spearman,bins=bins)
    assert overlap_counts.sum()==rho_counts.sum()==50
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.1),layout='constrained')
    labels=[f'{bins[i]:.1f}—{bins[i+1]:.1f}' for i in range(len(bins)-1)]
    for ax,counts,categories,ylabel in [
        (axes[0],overlap_counts,['0','1','2','3'],'两种排名的共同成分数'),
        (axes[1],rho_counts,labels,'Spearman排序相关区间')]:
        y=np.arange(len(counts))
        from matplotlib.colors import LinearSegmentedColormap
        cmap=LinearSegmentedColormap.from_list('bluegreen',['#285EA8','#159DA5'])
        for yi,value in zip(y,counts):
            if value:
                ax.imshow(np.linspace(0,1,256)[None,:],extent=(0,value,yi-.29,yi+.29),cmap=cmap,aspect='auto',zorder=3,interpolation='bilinear')
        for yi,value in zip(y,counts):ax.annotate(str(value),(value,yi),xytext=(6,0),textcoords='offset points',va='center',fontsize=8.5)
        ax.set_yticks(y,categories);ax.invert_yaxis();ax.set_xlabel('感官目标数');ax.set_ylabel(ylabel)
        ax.set_xlim(0,max(counts)*1.3+1);ax.grid(axis='x',alpha=.35);ax.tick_params(axis='y',length=0)
    save_figure(fig,OUT,'重要性一致图')
    return dict(targets=50,spearman_median=rho,jaccard_median=jac,no_intersection=int(overlap_counts[0]))


def split_generation():
    data=pd.read_csv(OUT/'生成质量种子绘图数据.csv')
    configure()
    for suffix,metrics in [('分布',['marginal_wasserstein','projection_wasserstein']),('结构',['common_pair_spearman_mae','covariance_relative_frobenius'])]:
        fig,axes=plt.subplots(1,2,figsize=(7.2,2.8),layout='constrained')
        for ax,metric in zip(axes,metrics):
            for y,style in enumerate(STYLES):
                for ref,color,offset,label in [('resample',COLORS['primary'],-.12,'相对训练重采样'),('acid_repaired',COLORS['accent'],.12,'相对强制投影')]:
                    x=data[data['style'].eq(style)&data.metric.eq(metric)&data.reference.eq(ref)].sort_values('replicate').relative_change_percent.to_numpy()
                    assert len(x)==20
                    ax.scatter(x,y+offset+(np.arange(20)%5-2)*.025,s=11,c=color,alpha=.65,linewidth=0,label=label if y==0 else None)
                    ax.scatter([x.mean()],[y+offset],s=26,marker='D',c=color,edgecolor='#222222',lw=.4,zorder=4)
            ax.axvline(0,color=COLORS['baseline'],ls='--',lw=.8)
            ax.set_yticks(range(3),STYLES,fontsize=8);ax.set_ylim(2.45,-.45)
            ax.set_xlabel(METRICS[metric]+'变化 / %（负值为改善）',fontsize=8)
            ax.grid(axis='x',alpha=.25);ax.margins(x=.13)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,fontsize=8)
        save_figure(fig,OUT,'生成质量对比图_'+suffix)

def generation(newpath,oldpath):
    new=pd.read_csv(newpath).query("method=='gated_segment'")
    old=pd.read_csv(oldpath)
    keys=['run','style','replicate','seed'];cols=list(METRICS)
    pairs=[];rows=[]
    for reference in ['resample','acid_repaired']:
        ref=old[old.method.eq(reference)]
        pair=new[keys+cols].merge(ref[keys+cols],on=keys,suffixes=('_new','_old'),validate='one_to_one')
        assert len(pair)==360
        pair['reference']=reference;pairs.append(pair)
        # First average the six matched folds within each replicate set of seeds.
        seed=pair.groupby(['style','replicate'])[[c+s for c in cols for s in ['_new','_old']]].mean()
        for (style,rep),v in seed.iterrows():
            for metric in cols:
                before,after=float(v[metric+'_old']),float(v[metric+'_new'])
                assert before>0
                rows.append(dict(style=style,replicate=int(rep),reference=reference,metric=metric,before=before,after=after,
                    difference=after-before,relative_change_percent=(after/before-1)*100))
    data=pd.DataFrame(rows);write(pd.concat(pairs,ignore_index=True),'生成质量逐折配对数据');write(data,'生成质量种子绘图数据')
    fig,axes=plt.subplots(2,2,figsize=(6.5,4.25),layout='constrained')
    results={}
    for ax,(metric,label) in zip(axes.ravel(),METRICS.items()):
        for y,style in enumerate(STYLES):
            for ref,color,offset,ref_label in [('resample',COLORS['primary'],-.12,'相对训练重采样'),
                    ('acid_repaired',COLORS['accent'],.12,'相对强制投影')]:
                sub=data[data['style'].eq(style)&data.metric.eq(metric)&data.reference.eq(ref)].sort_values('replicate')
                x=sub.relative_change_percent.to_numpy();assert len(x)==20
                jitter=(np.arange(20)%5-2)*.025
                ax.scatter(x,y+offset+jitter,s=11,c=color,alpha=.65,linewidth=0,label=ref_label if y==0 else None)
                ax.scatter([x.mean()],[y+offset],s=26,marker='D',c=color,edgecolor='#222222',lw=.4,zorder=4)
                improved=int((x<0).sum())
                results[ref+'_'+style+'_'+metric]=dict(improved_seeds=improved,mean_change_percent=float(x.mean()))
        ax.axvline(0,color=COLORS['baseline'],ls='--',lw=.8)
        ax.set_yticks(range(3),STYLES,fontsize=7.5);ax.set_ylim(2.45,-.45)
        ax.set_xlabel(label+'变化/%（负值为改善）',fontsize=8)
        ax.ticklabel_format(axis='x',style='plain',useOffset=False);ax.grid(axis='x',alpha=.25)
        ax.margins(x=.13)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=2,fontsize=7.5)
    save_figure(fig,OUT,'生成质量对比图')
    return results


def weighted_quantile(values,weights,q):
    order=np.argsort(values,kind='stable');cum=np.cumsum(weights[order])/weights.sum()
    return float(values[order][np.searchsorted(cum,q,side='left')])


def portrait(predpath,indexpath,truepath,decomppath):
    a=np.load(predpath);ts=a['targets'].tolist();P=a['predictions'];ix=pd.read_csv(indexpath)
    real=pd.read_csv(truepath,dtype={'beer':str});detail=pd.read_csv(decomppath)
    detail=detail[detail.method.eq('gated_segment')]
    assert len(detail)==6*3*50
    rows=[];by_style={}
    for style in STYLES:
        observed=real[real['style'].eq(style)];N=observed.beer.nunique();by_style[style]=N
        groups=ix[ix['style'].eq(style)&ix.run.ne('full')].copy();assert len(groups)==600
        weights=np.zeros(len(groups));positions=[]
        for run,part in groups.groupby('run'):
            truth=observed[observed.run.eq(run)];n=truth.beer.nunique()
            slots=np.flatnonzero(groups.run.eq(run).to_numpy())
            weights[slots]=n/(2*N*len(part))
            expected=detail[detail['style'].eq(style)&detail.run.eq(run)].set_index('target').loc[ts]
            np.testing.assert_allclose(P[part.prediction_row].mean(axis=0),expected.generated_mean,atol=1e-12)
        np.testing.assert_allclose(weights.sum(),1,atol=1e-12)
        G=P[groups.prediction_row];unique=observed.drop_duplicates(['beer','target'])
        for target in ts:
            j=ts.index(target);truth=unique.loc[unique.target.eq(target),'true_mean'].to_numpy()
            assert len(truth)==N
            d=detail[detail['style'].eq(style)&detail.target.eq(target)]
            trmean=float(np.average(d.training_label_mean,weights=d.n_valid))
            rows.append(dict(style=style,target=target,generated_mean=float(weights@G[:,j]),
                generated_q10=weighted_quantile(G[:,j],weights,.1),generated_q90=weighted_quantile(G[:,j],weights,.9),
                heldout_unique_true_mean=float(truth.mean()),training_reference_mean=trmean,
                real_unique_beers=N,generated_oof_rows=600,quantiles_are_confidence_intervals=False,
                aggregation='six_fold_mixture_weighted_by_heldout_style_count_divided_by_two_repeats'))
        positions.extend(dict(style=style,prediction_row=int(row.prediction_row),run=row.run,weight=float(w))
            for (_,row),w in zip(groups.iterrows(),weights))
        write(pd.DataFrame(positions),f'{style}_画像混合权重')
    data=pd.DataFrame(rows);write(data,'50维风格画像绘图数据')
    fig,axes=plt.subplots(1,3,figsize=(6.5,3.6),sharey=True,layout='constrained')
    for ax,style in zip(axes,STYLES):
        d=data[data['style'].eq(style)].set_index('target').loc[list(TARGETS)];y=np.arange(len(d))
        ax.hlines(y,d.generated_q10,d.generated_q90,color=COLORS['primary'],lw=2.2,alpha=.55,label='预测10%—90%分布')
        ax.scatter(d.generated_mean,y,c=COLORS['primary'],s=21,zorder=4,label='生成谱预测均值')
        ax.scatter(d.heldout_unique_true_mean,y+.13,c=COLORS['warning'],marker='D',s=19,zorder=5,label='真实风格均值')
        ax.scatter(d.training_reference_mean,y-.13,edgecolors=COLORS['accent'],facecolors='none',marker='s',s=21,zorder=5,label='训练均值参照')
        ax.set_yticks(y,list(TARGETS.values()),fontsize=8);ax.set_ylim(len(y)-.45,-.55)
        ax.set_xlim(-.05,6.05);ax.set_xticks([0,2,4,6]);ax.grid(axis='x',alpha=.3)
        ax.set_xlabel(f'{style}：评分/分',fontsize=8.5)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2,fontsize=7.5)
    save_figure(fig,OUT,'风格画像对照图')
    gaps={s:float(np.abs(data.loc[data['style'].eq(s),'generated_mean']-
        data.loc[data['style'].eq(s),'heldout_unique_true_mean']).mean()) for s in STYLES}
    return dict(unique_beers=by_style,displayed_targets=list(TARGETS),all_targets=50,
        mixture_mean_absolute_gap_all50=gaps,quantile_definition='left_inverse_of_weighted_empirical_CDF',
        quantiles_are_confidence_intervals=False)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[Q1/'折外预测.npz',Q1/'折外索引.csv',Q1/'逐等级指标.csv',
        ROOT/'结果/A题/02_化合物风味分析/双建议诊断_v1/两种重要性口径对照.csv',
        Q3/'最小改动酸类对照_v1/全部种子对照.csv',Q3/'多种子与局部多样性_v1/全部种子分布与多样性.csv',
        Q3/'最小改动酸类对照_v1/带外修正交付/修正谱原量表预测.npz',
        Q3/'最小改动酸类对照_v1/带外修正交付/谱与画像对应索引.csv',
        Q3/'画像误差分解_v1/真实留出预测.csv',Q3/'画像误差分解_v1/逐折逐目标分解.csv']
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    configure();plt.rcParams.update({'font.family':['Times New Roman','SimSun'],
        'font.size':8.5,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'mathtext.fontset':'stix'})
    result=dict(confusion=confusion(),importance=importance(paths[3]),
        generation=generation(paths[4],paths[5]),portrait=portrait(*paths[6:10]))
    for p in paths:assert sha(p)==hashes[p.relative_to(ROOT).as_posix()]
    result.update(source_sha256=hashes,source_files_unchanged=True,models_retrained=False,
        preview_images_generated=False,embedded_statistic_summary_boxes=False,
        figure_count=4,code_sha256=sha(Path(__file__)))
    (OUT/'绘图记录.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
