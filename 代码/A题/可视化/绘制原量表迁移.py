"""导出可直接使用的全量候选及无内嵌图名的第三问图像。"""
from pathlib import Path
import sys,os,json
ROOT=Path(__file__).resolve().parents[3]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'代码/.conda/cache/matplotlib'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from 数据处理.准备数据 import sha256,dump_json,write_csv
from 可视化.论文样式 import configure,save_figure,COLORS


def main():
    if Path(sys.prefix).resolve()!=(ROOT/'代码/.conda/envs/mathorcup2026').resolve():raise RuntimeError('必须使用专属Conda')
    p=ROOT/'结果/A题/03_生成迁移/原量表与迁移_v1'
    if not json.loads((p/'独立核验.json').read_text(encoding='utf-8'))['passed']:raise ValueError('独立核验未通过')
    paths=pd.read_csv(p/'迁移候选路径.csv',dtype={'source_beer':str})
    selected=pd.read_csv(p/'预设权重候选选择.csv',dtype={'source_beer':str})
    details=pd.read_csv(p/'迁移主对照明细.csv',dtype={'source_beer':str})
    checks=pd.read_csv(p/'缺陷逐项检查.csv')
    arr=np.load(p/'迁移谱与画像.npz');features=arr['features'].tolist();targets=arr['targets'].tolist()
    choose=selected[selected.run.eq('full')&selected.cost_weight.eq(1)].dropna(subset=['selected_row'])
    row=choose.selected_row.to_numpy(int);rr=paths.iloc[row].reset_index(drop=True)
    dest=p/'最终候选';dest.mkdir(exist_ok=True)
    export=pd.DataFrame(arr['spectra'][row],columns=features);export.insert(0,'source_beer',choose.source_beer.to_numpy())
    export.insert(1,'target_style','Tripel');export.insert(2,'physical_status','information_insufficient')
    write_csv(export,dest/'11款源啤酒迁移后化合物谱.csv')
    before=pd.DataFrame(arr['source_spectra'][rr.source_row],columns=features);before.insert(0,'source_beer',choose.source_beer.to_numpy())
    write_csv(before,dest/'11款源啤酒填补后起点.csv')
    pp=pd.DataFrame(arr['predictions'][row],columns=targets);pp.insert(0,'source_beer',choose.source_beer.to_numpy())
    write_csv(pp,dest/'11款迁移后50维原量表画像.csv')
    write_csv(rr,dest/'11款迁移选择与验收状态.csv')
    gpor=pd.read_csv(p/'生成谱原量表画像汇总.csv')
    full=gpor[gpor.run.eq('full')&gpor.method.eq('bounded_quantile')]
    write_csv(full,dest/'三种风格有界生成50维原量表画像.csv')
    # 当前画像预测器在生成外折的真实样本上评价，与第一问2×5折协议分开。
    hp=pd.read_csv(p/'真实留出感官预测.csv');hp['repeat']=hp.run.str[:2]
    hp['error']=hp.prediction_0_6-hp.true_mean_0_6
    main=hp[~hp.target.isin(['alcohol','aftertaste','body','co2','overall'])]
    real_mae=float(main.groupby(['repeat','target']).error.apply(lambda a:a.abs().mean()).mean())
    real_rmse=float(main.groupby(['repeat','target']).error.apply(lambda a:np.sqrt(np.mean(a**2))).mean())
    configure();fig,axs=plt.subplots(1,2,figsize=(10,4.1))
    methods=['no_transfer','center_step_1','locked_selected'];labels=['不迁移','中心位移','保守迁移']
    colors=[COLORS['baseline'],COLORS['warning'],COLORS['primary']]
    val=details[details.scope.eq('heldout')]
    for i,(m,l,c) in enumerate(zip(methods,labels,colors)):
        rows=val[val.method.eq(m)&val.available]
        axs[0].bar(i,100*rows.target_distance_reduction.mean(),color=c,width=.58)
        axs[0].text(i,100*rows.target_distance_reduction.mean()+1,f'{100*rows.target_distance_reduction.mean():.1f}%',ha='center',fontsize=10)
        failures=int(rows.known_threshold_failures.gt(0).sum())
        axs[1].bar(i,failures,color=c,width=.58)
        axs[1].text(i,failures+.35,f'{failures}/22',ha='center',fontsize=10)
    for ax in axs:ax.set_xticks(range(3),labels);ax.grid(axis='y',alpha=.5)
    axs[0].set_ylabel('训练目标距离平均降低（%）');axs[0].set_ylim(0,75)
    axs[1].set_ylabel('已可计算阈值中出现恶化的候选数');axs[1].set_ylim(0,22)
    fig.tight_layout();folder=p/'图表';save_figure(fig,folder,'迁移距离与已知缺陷对照')
    chosen_targets=['A_malt_all','A_hops_all','A_esters_all','F_malt_all','F_esters_all','acidity','bitternes','sweetness']
    ticklabels=['麦芽香气','酒花香气','酯类香气','麦芽风味','酯类风味','酸度','苦味','甜味']
    fig,ax=plt.subplots(figsize=(10,4.4))
    for j,(style,c) in enumerate(zip(['Tripel','Kriek','Lambic'],[COLORS['primary'],COLORS['secondary'],COLORS['warning']])):
        f=full[full['style'].eq(style)].set_index('target').loc[chosen_targets]
        pos=np.arange(len(f))+(j-1)*.18
        ax.errorbar(pos,f.mean_0_6,yerr=[f.mean_0_6-f.q10_0_6,f.q90_0_6-f.mean_0_6],fmt='o',ms=4,capsize=3,lw=1.2,color=c,label=style)
    ax.set_xticks(range(8),ticklabels);ax.set_ylim(0,6);ax.set_ylabel('预测品评均分（0–6）');ax.legend(ncol=3,loc='upper right');ax.grid(axis='y',alpha=.5)
    fig.tight_layout();save_figure(fig,folder,'三种风格原量表感官画像')
    fig,ax=plt.subplots(figsize=(7.5,4.6))
    for method,color,label in [('center_path',COLORS['warning'],'中心路径'),('locked_path',COLORS['primary'],'锁定字段路径')]:
        f=paths[paths.run.eq('full')&paths.method.eq(method)]
        for beer,g in f.groupby('source_beer'):
            base=g[g.step.eq(0)].target_mahalanobis_per_dim.iloc[0]
            ax.plot(g.change_cost_per_feature,100*(1-g.target_mahalanobis_per_dim/base),color=color,alpha=.35,lw=.9)
        ax.plot([],[],color=color,label=label)
    f=paths.iloc[row];base=paths[paths.run.eq('full')&paths.method.eq('center_path')&paths.step.eq(0)].set_index('source_beer')
    ax.scatter(f.change_cost_per_feature,[100*(1-r.target_mahalanobis_per_dim/base.loc[r.source_beer,'target_mahalanobis_per_dim']) for r in f.itertuples()],s=32,color=COLORS['accent'],edgecolor=COLORS['text'],linewidth=.5,label='预设主权重所选候选',zorder=5)
    ax.set_xlabel('平均标准化修改代价');ax.set_ylabel('训练目标距离降低（%）');ax.legend();ax.grid(alpha=.4)
    fig.tight_layout();save_figure(fig,folder,'全量迁移代价与目标接近程度')
    for svg in folder.glob('*.svg'):
        svg.write_text('\n'.join(s.rstrip() for s in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
    report={'generated_portrait_real_holdout_mae_45':real_mae,'generated_portrait_real_holdout_rmse_45':real_rmse,
            'validation_protocol':'2x3_generation_splits_fixed_pls_10_not_q1_nested_protocol',
            'full_source_candidates':len(choose),'full_candidates_physically_verified':0,
            'figure_count':3,'embedded_titles':False,'errorbar_semantics':'10th_to_90th_percentile_candidate_spread_not_CI',
            'code_sha256':sha256(Path(__file__)),
            'source_verification_sha256':sha256(p/'独立核验.json'),
            'artifacts':{f.relative_to(p).as_posix():sha256(f) for d in [folder,dest] for f in d.iterdir() if f.is_file()}}
    dump_json(p/'交付与绘图记录.json',report);print(json.dumps({k:v for k,v in report.items() if k!='artifacts'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
