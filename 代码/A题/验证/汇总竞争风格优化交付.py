"""汇总固定目标取舍、感官变化、版本清单与前两问基线；不重新选参。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,write_csv,dump_json,sha256


def main():
    base=ROOT/'结果/A题/03_生成迁移';out=base/'竞争风格收益预算_v1'
    verdict=json.loads((out/'独立核验与取舍.json').read_text(encoding='utf8'))
    fullcheck=json.loads((out/'全量11款交付/独立交付核验.json').read_text(encoding='utf8'))
    assert verdict['status']==fullcheck['status']=='passed' and verdict['selected_epsilon']==.01
    summary=pd.read_csv(out/'方法汇总.csv');zero=pd.read_csv(base/'竞争风格迁移_v1/方法汇总.csv')
    records=[]
    for variant,label in [('frozen_six_panel','旧主候选'),('competitive_centroid','竞争目标，零代价')]:
        r=zero[zero.variant.eq(variant)].iloc[0]
        records.append(dict(label=label,loss_percentage_points=0,latent_distance_reduction=r.distance_reduction,
            tripel_score=r.tripel_score_mean,diagnostic_margin=r.margin_mean,tripel_class=int(r.tripel_class)))
    for r in summary.itertuples():
        records.append(dict(label=f'竞争目标，{100*r.epsilon:g}个百分点',loss_percentage_points=100*r.epsilon,
            latent_distance_reduction=r.distance_reduction_mean,tripel_score=r.tripel_score_mean,
            diagnostic_margin=r.margin_mean,tripel_class=r.tripel_classes))
    table=pd.DataFrame(records);write_csv(table,out/'目标取舍绘图数据.csv')
    # Keep all per-source adverse diagnostic responses.
    d=pd.read_csv(out/'冻结判别与目标支持.csv',dtype={'beer':str});d=d[d.epsilon.eq(.01)].copy()
    grouped=d.groupby('beer').agg(evaluations=('row','size'),margin_improved=('margin_gain_vs_baseline',lambda a:int((a>1e-6).sum())),
        worst_margin_gain=('margin_gain_vs_baseline','min'),mean_score=('candidate_tripel_score','mean'),
        tripel_wins=('candidate_class',lambda a:int(a.eq('Tripel').sum()))).reset_index()
    write_csv(grouped,out/'11款重复评价一致性.csv')
    z=np.load(out/'候选与画像.npz');idx=pd.read_csv(out/'逐源结果.csv');ts=z['targets'].tolist();models=z['models'].tolist()
    primary=idx[idx.epsilon.eq(.01)];old=np.load(base/'双耦合与固定面板_v1/候选与响应.npz')
    defects=['dms','X4vg','diacetyl','t2n','stale_hops'];nondef=[j for j,t in enumerate(ts) if t not in defects+['overall']]
    change=[]
    for k,name in enumerate(models):
        pp=np.clip(z['raw_predictions'][primary.row.to_numpy(int),k,:],0,6)
        src=np.clip(z['origin_predictions'][primary.row.to_numpy(int),k,:],0,6)
        prior=np.clip(old['raw_predictions'][primary.old_row.to_numpy(int),k,:],0,6)
        diff=pp-src;ov=ts.index('overall')
        change.append(dict(model=name,units=22,other_intensity_items=int(diff[:,nondef].size),
            intensity_increase_ge1=int((diff[:,nondef]>=1).sum()),intensity_decrease_ge1=int((diff[:,nondef]<=-1).sum()),
            maximum_intensity_change=float(abs(diff[:,nondef]).max()),overall_mean_change=float(diff[:,ov].mean()),
            overall_mean_change_vs_old=float((pp[:,ov]-prior[:,ov]).mean()),
            measured=False))
    write_csv(pd.DataFrame(change),out/'采用方案其他感官变化.csv')
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'axes.linewidth':.8,'axes.unicode_minus':False,'svg.fonttype':'none','svg.hashsalt':'competitive-v1'})
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.4),dpi=150)
    colors=['#D85B55','#D6A62E','#377EBA','#42966B'];xx=np.arange(4)
    for ax,col,scale,ylabel in [(axes[0],'latent_distance_reduction',100,'潜空间距离下降（%）'),
        (axes[1],'tripel_score',1,'冻结判别器Tripel平均分数')]:
        ax.bar(xx,table[col]*scale,color=colors,width=.62)
        ax.set_xticks(xx,['旧主候选','零代价','1个百分点','3个百分点']);ax.set_ylabel(ylabel)
        ax.set_axisbelow(True);ax.grid(axis='y',color='#E5E7EB',linewidth=.6)
        ax.set_ylim(0,float((table[col]*scale).max())*1.19)
        for i,v in enumerate(table[col]*scale):ax.text(i,v+float((table[col]*scale).max())*.025,f'{v:.2f}' if scale==100 else f'{v:.4f}',ha='center',fontsize=9)
    fig.tight_layout(pad=1.2,w_pad=2)
    folder=out/'图像';folder.mkdir(exist_ok=True)
    fig.savefig(folder/'风格迁移取舍.png',dpi=320,bbox_inches='tight',facecolor='white')
    svg=folder/'风格迁移取舍.svg';fig.savefig(svg,bbox_inches='tight',metadata={'Date':None},facecolor='white')
    svg.write_text('\n'.join(s.rstrip() for s in svg.read_text(encoding='utf8').splitlines())+'\n',encoding='utf8');plt.close(fig)
    q1=ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1'
    q2=ROOT/'结果/A题/02_化合物风味分析'
    fixed=[q1/n for n in ['改进候选模型.joblib','全量训练选择.json','交付最终核验.json','折外预测.npz','逐等级指标.csv','场景汇总.csv']]
    fixed += [q2/'关联_v1/化合物共表达图.graphml',q2/'当前同规格证据视图_v1/当前固定Ridge证据_唯一口径.csv',
        q2/'稳定性深化_v1/逐维Top3千次复审.csv',q2/'稳定性深化_v1/全变量千次频率.csv',q2/'图正则固定对照_v1/独立核验.json']
    assert all(p.exists() for p in fixed)
    freeze=ROOT/'结果/A题/00_审查修正/前两问建模定稿基线_20261028.json'
    assert not freeze.exists()
    dump_json(freeze,dict(status='modeling_baseline_frozen_per_user',paper_finalized=False,date='2026-10-28',
        scope='Q1_Q2_no_more_tuning; preserve_missing_labels_high_grade_weakness_and_unstable_Top3',
        artifacts={p.relative_to(ROOT).as_posix():sha256(p) for p in fixed}))
    # This manifest is created only after CV and full-display checks, without modifying historical outputs.
    inputs=[out/'独立核验与取舍.json',out/'全量11款交付/独立交付核验.json',out/'采用方案110项条件账本.csv',
        out/'候选与画像.npz',out/'同谱50维画像.csv',out/'全量11款交付/候选与全模型画像.npz',
        out/'全量11款交付/11款化合物谱.csv',out/'全量11款交付/11款50维预测画像.csv',
        out/'全量11款交付/55项缺陷条件账本.csv']
    dump_json(out/'当前迁移交付.json',dict(status='accepted_after_cv_and_full_verification',primary_variant='competitive_centroid_epsilon001',
        epsilon=.01,cv_filter='epsilon == 0.01',cv_units=22,cv_unique_beers=11,full_display_beers=11,
        full_display_directory=(out/'全量11款交付').relative_to(ROOT).as_posix(),
        prior_primary_role='frozen_baseline_comparison',benefit_comparison='dual_empirical_unchanged',
        physical_unknown_heldout=44,physical_unknown_full=22,physical_joint_guarantee_lower_bound=0,
        artifacts={p.relative_to(ROOT).as_posix():sha256(p) for p in inputs}))
    dump_json(out/'汇总核验.json',dict(status='passed',code_sha256=sha256(Path(__file__)),embedded_title=False,
        records=table.to_dict('records'),artifacts={p.relative_to(out).as_posix():sha256(p) for p in
        [out/'目标取舍绘图数据.csv',out/'11款重复评价一致性.csv',out/'采用方案其他感官变化.csv',folder/'风格迁移取舍.png',svg]}))
    print(pd.DataFrame(change).to_string(index=False))


if __name__=='__main__':main()
