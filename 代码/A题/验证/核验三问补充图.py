"""独立核对四张插图的计数、参照方法和画像权重；不生成预览。"""
from pathlib import Path
import json,re,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'结果/A题/04_论文图表/三问补充_v1'
Q1=ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1'
Q3=ROOT/'结果/A题/03_生成迁移'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    info=json.loads((OUT/'绘图记录.json').read_text('utf8'))
    for name,h in info['source_sha256'].items():assert sha(ROOT/name)==h,name
    frozen=json.loads((ROOT/'结果/A题/00_审查修正/前两问建模定稿基线_20261028.json').read_text('utf8'))
    for name,h in frozen['artifacts'].items():assert sha(ROOT/name)==h,name
    a=np.load(Q1/'折外预测.npz');ix=pd.read_csv(Q1/'折外索引.csv');cmdata=pd.read_csv(OUT/'等级混淆绘图数据.csv')
    for model in ['baseline','selected']:
        ids=ix.index[ix.scenario.eq('clean')&ix.model.eq(model)]
        t=np.floor(a['truth'][ids][:,a['primary']]+.5).astype(int);p=a['decision'][ids][:,a['primary']]
        cm=np.zeros((7,7),int)
        for true,pred in zip(t.flat,p.flat):cm[true,pred]+=1
        saved=cmdata[cmdata.model.eq(model)].pivot(index='true_grade',columns='predicted_grade',values='count').to_numpy()
        np.testing.assert_array_equal(cm,saved)
        assert cm.sum()==22500 and cm[4:].sum()==728 and cm[6,6]==2
        assert cm.diagonal()[4:].sum()==(98 if model=='baseline' else 152)
    imp=pd.read_csv(OUT/'重要性一致绘图数据.csv')
    raw=pd.read_csv(ROOT/'结果/A题/02_化合物风味分析/双建议诊断_v1/两种重要性口径对照.csv')
    raw=raw[raw.comparison.eq('fixed_Ridge1000')].set_index('target').sort_index()
    pd.testing.assert_frame_equal(imp.set_index('target').sort_index(),raw)
    assert len(imp)==50 and imp.top3_jaccard.eq(0).sum()==1
    svg=(OUT/'重要性一致图.svg').read_text('utf8')
    assert not any(term in svg for term in ['50个感官目标','排序相关中位数','集合重合中位数'])
    srcnew=pd.read_csv(Q3/'最小改动酸类对照_v1/全部种子对照.csv')
    srcnew=srcnew[srcnew.method.eq('gated_segment')]
    srcold=pd.read_csv(Q3/'多种子与局部多样性_v1/全部种子分布与多样性.csv')
    seeddata=pd.read_csv(OUT/'生成质量种子绘图数据.csv')
    assert len(seeddata)==3*20*4*2
    maximum=0.
    for row in seeddata.itertuples():
        n=srcnew[srcnew['style'].eq(row.style)&srcnew.replicate.eq(row.replicate)].set_index(['run','seed'])
        o=srcold[srcold['style'].eq(row.style)&srcold.replicate.eq(row.replicate)&srcold.method.eq(row.reference)].set_index(['run','seed'])
        assert len(n)==len(o)==6 and set(n.index)==set(o.index)
        old=float(o[row.metric].sum()/6);new=float(n[row.metric].sum()/6)
        np.testing.assert_allclose([row.before,row.after],[old,new],atol=1e-12)
        difference=100*(new-old)/old
        maximum=max(maximum,abs(difference-row.relative_change_percent))
        assert abs(difference-row.relative_change_percent)<1e-11
    reference_counts=seeddata[seeddata.reference.eq('resample')].assign(improved=lambda a:a.after<a.before).groupby(['style','metric']).improved.sum()
    for style,edge in [('Tripel',13),('Kriek',19),('Lambic',7)]:
        for metric in ['projection_wasserstein','common_pair_spearman_mae','covariance_relative_frobenius']:
            assert reference_counts.loc[(style,metric)]==20
        assert reference_counts.loc[(style,'marginal_wasserstein')]==edge
    # The prior projection comparison is retained, including unfavorable changes.
    projection=seeddata[seeddata.reference.eq('acid_repaired')]
    assert (projection.relative_change_percent>0).any()
    portraits=pd.read_csv(OUT/'50维风格画像绘图数据.csv')
    P=np.load(Q3/'最小改动酸类对照_v1/带外修正交付/修正谱原量表预测.npz')
    truth=pd.read_csv(Q3/'画像误差分解_v1/真实留出预测.csv',dtype={'beer':str})
    detail=pd.read_csv(Q3/'画像误差分解_v1/逐折逐目标分解.csv')
    detail=detail[detail.method.eq('gated_segment')]
    for style,N in [('Tripel',28),('Kriek',10),('Lambic',11)]:
        weights=pd.read_csv(OUT/(style+'_画像混合权重.csv'))
        assert len(weights)==600 and not weights.run.eq('full').any()
        np.testing.assert_allclose(weights.weight.sum(),1,atol=1e-12)
        observed=truth[truth['style'].eq(style)]
        for run,group in weights.groupby('run'):
            n=observed[observed.run.eq(run)].beer.nunique()
            np.testing.assert_allclose(group.weight,n/(2*N*100),atol=1e-12)
        for row in portraits[portraits['style'].eq(style)].itertuples():
            j=P['targets'].tolist().index(row.target);v=P['predictions'][weights.prediction_row,j];w=weights.weight.to_numpy()
            assert abs(np.sum(v*w)-row.generated_mean)<1e-12
            for q,bound in [(.1,row.generated_q10),(.9,row.generated_q90)]:
                assert w[v<bound-1e-12].sum()<=q+1e-12
                assert w[v<=bound+1e-12].sum()>=q-1e-12
            real=observed[observed.target.eq(row.target)].drop_duplicates('beer')
            assert len(real)==N and abs(real.true_mean.mean()-row.heldout_unique_true_mean)<1e-12
            train=detail[detail['style'].eq(style)&detail.target.eq(row.target)]
            assert abs(np.sum(train.n_valid*train.training_label_mean)/train.n_valid.sum()-row.training_reference_mean)<1e-12
    assert len(portraits)==150 and not portraits.quantiles_are_confidence_intervals.any()
    md=(ROOT/'文档/04_写作与图表/论文排版内容_v4.md').read_text('utf8')
    numbers=list(map(int,re.findall(r'^\*\*图(\d+)\s+',md,re.M)));assert numbers==list(range(1,15))
    for num,name in [(8,'等级混淆图'),(11,'重要性一致图'),(12,'生成质量对比图'),(13,'风格画像对照图')]:
        paragraph=md.split(f'**图{num}　{name}**',1)[1].lstrip().split('\n\n',1)[0]
        assert 2<=paragraph.count('。')<=3
        for extension in ['png','svg','pdf']:assert (OUT/(name+'.'+extension)).stat().st_size>1000
    assert '新修正相对原强制投影在投影距离、相关误差和协方差误差上的改善均为20/20' not in md
    assert '相对同预算训练样本重采样' in md
    result=dict(passed=True,input_hashes_unchanged=len(info['source_sha256']),
        frozen_Q1_Q2_artifacts_unchanged=len(frozen['artifacts']),confusion_cells_checked=98,
        importance_targets_checked=50,seed_metric_comparisons_checked=len(seeddata),
        maximum_generation_recalculation_difference=maximum,portrait_dimensions_checked=150,
        real_beers_by_style={'Tripel':28,'Kriek':10,'Lambic':11},
        quantiles_are_confidence_intervals=False,reference_method_misstatement_corrected=True,
        models_retrained=False,preview_images_generated=False,paper_figures=14,
        figures_sha256={p.name:sha(p) for p in OUT.glob('*.png')})
    (OUT/'独立核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
