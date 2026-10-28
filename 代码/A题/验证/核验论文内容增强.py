"""独立复算新增图表统计、同折比较及原研究产物哈希；不训练模型。"""
from pathlib import Path
import sys, json, hashlib, re
import numpy as np
import pandas as pd
import joblib
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'代码/A题'))
OUT=ROOT/'结果/A题/04_论文图表/预处理与模型对照_v1'
Q1=ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1'


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    info=json.loads((OUT/'绘图与复算记录.json').read_text('utf8'))
    for name,value in info['source_sha256'].items(): assert sha(ROOT/name)==value,name
    manifest=json.loads((ROOT/'结果/A题/00_审查修正/前两问建模定稿基线_20261028.json').read_text('utf8'))
    for name,value in manifest['artifacts'].items():assert sha(ROOT/name)==value,name
    raw=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).sort_values('beer')
    model=joblib.load(Q1/'改进候选模型.joblib');cols=model['features'];X=raw[cols].to_numpy(float)
    a=np.load(OUT/'预处理展示数组.npz');st=pd.read_csv(OUT/'逐字段处理统计.csv').set_index('field').loc[cols]
    # Independently apply the frozen medians and quantile boundaries, without calling the plotting script.
    fill=np.where(np.isnan(X),model['model'].imputer.statistics_[None,:],X)
    lo,hi=np.quantile(fill,[.01,.99],axis=0);clip=np.minimum(hi,np.maximum(lo,fill))
    for key,value in [('raw',X),('filled',fill),('clipped',clip)]:np.testing.assert_allclose(a[key],value,equal_nan=True)
    np.testing.assert_allclose(st.mean_before,np.nanmean(X,axis=0))
    np.testing.assert_allclose(st.variance_before,np.nanvar(X,axis=0))
    np.testing.assert_allclose(st.mean_after,clip.mean(axis=0))
    np.testing.assert_allclose(st.variance_after,clip.var(axis=0))
    assert int(np.isnan(X).sum())==73 and int(st.missing_count.sum())==73
    assert np.array_equal(st.missing_count.to_numpy(),np.isnan(X).sum(axis=0))
    corr=np.load(OUT/'相关展示数组.npz');ids=[cols.index(f) for f in corr['fields']]
    for matrix,values in [('before',X[:,ids]),('after',clip[:,ids])]:
        # Average ranks followed by centered dot-products, rather than DataFrame.corr.
        result=np.empty((12,12))
        for j in range(12):
            for k in range(12):
                valid=np.isfinite(values[:,j])&np.isfinite(values[:,k])
                x=pd.Series(values[valid,j]).rank().to_numpy(copy=True);y=pd.Series(values[valid,k]).rank().to_numpy(copy=True)
                x-=x.mean();y-=y.mean();result[j,k]=np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
        np.testing.assert_allclose(result,corr[matrix],atol=1e-12)
    np.testing.assert_allclose(corr['difference'],corr['after']-corr['before'])
    arr=np.load(Q1/'折外预测.npz');ix=pd.read_csv(Q1/'折外索引.csv');pm=arr['primary']
    saved=pd.read_csv(OUT/'同折模型比较.csv').set_index('model');errors=[]
    for (name,scene),sub in ix.groupby(['model','scenario']):
        ids=sub.index.to_numpy();val=np.abs(arr['prediction'][ids][:,pm]-arr['truth'][ids][:,pm]).mean()
        assert abs(val-saved.loc[name,scene])<1e-12
        assert len(sub)==500 and len(sub[['repeat','fold']].drop_duplicates())==10
        errors.append(abs(val-saved.loc[name,scene]))
    for (repeat,fold,scene),sub in ix.groupby(['repeat','fold','scenario']):
        ref=sub[sub.model.eq('baseline')]
        for name,other in sub.groupby('model'):
            assert other.beer.tolist()==ref.beer.tolist()
            assert np.array_equal(arr['missing'][other.index],arr['missing'][ref.index])
    inner=json.loads((Q1/'全量训练选择.json').read_text('utf8'))
    eligible=[k for k,v in inner['losses'].items() if v['clean']<=inner['losses']['baseline']['clean']+.01]
    selected=min(eligible,key=lambda k:np.mean(list(inner['losses'][k].values())))
    assert selected=='aug_ridge100'
    md=(ROOT/'文档/04_写作与图表/论文排版内容_v4.md').read_text('utf8')
    figures=re.findall(r'^\*\*图(\d+)\s+([^\n]+)\*\*',md,re.M)
    assert len(figures)>=10 and [int(n) for n,_ in figures]==list(range(1,len(figures)+1)),figures
    for number,name in figures[1:4]:
        tail=md.split('**图'+number+'　'+name+'**',1)[1].lstrip()
        paragraph=tail.split('\n\n',1)[0]
        assert 2<=paragraph.count('。')<=3,(name,paragraph)
    assert len(re.findall(r'^\*\*表\s*\d+-\d+',md,re.M))==17 # symbols have no caption
    for stem in ['缺失分布图','处理前后分布图']:
        svg=(OUT/(stem+'.svg')).read_text('utf8')
        assert not any(term in svg for term in ['总缺失率','中位数填补；保留缺失指示','均值 ','方差 ','缺失率 '])
    assert '图中同时标出均值、方差和缺失率' not in md
    assert '处理前后的均值、方差及缺失率列于表 5-3' in md
    evidence=pd.read_csv(ROOT/'结果/A题/02_化合物风味分析/当前同规格证据视图_v1/当前固定Ridge证据_唯一口径.csv')
    counts=evidence.fixed_ridge_evidence.value_counts().to_dict()
    assert counts=={'探索性/低稳定':78,'有限':49,'较充分':23}
    assert '| 较充分 | 23 |' in md and '| 有限 | 49 |' in md and '| 探索性 | 78 |' in md
    tables=18;result=dict(passed=True,original_models_retrained=False,
        frozen_Q1_Q2_artifacts_unchanged=len(manifest['artifacts']),input_hashes_unchanged=len(info['source_sha256']),
        preprocessing_shape=list(X.shape),statistic_fields_checked=len(st),variance_ddof=0,
        correlation_pairs_independently_recomputed=66,same_protocol_comparisons=len(errors),
        maximum_mae_recalculation_difference=max(errors),full_training_selection=selected,
        added_figures=3,figures_before=7,figures_after=10,figure_increase_fraction=3/7,current_paper_figures=len(figures),
        tables_before=16,tables_after=tables,all_visuals_increase_fraction=(len(figures)+tables)/(7+16)-1,
        Q2_evidence_counts=counts,
        new_figure_explanations_sentences='2–3 each',
        statistic_summary_boxes_removed=True,statistics_in_body_and_native_table=True,
        figures={name:sha(OUT/(name+'.png')) for _,name in figures[1:4]})
    (OUT/'独立核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
