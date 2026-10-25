"""从原始实验评分重算配对差、精确检验，并复核所有候选的调整诊断。"""
from pathlib import Path
import sys
import json
import math
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json


def corr(a,b,C=None):
    v=np.stack([rankdata(a),rankdata(b)],axis=1)
    if C is None:
        v=v-v.mean(axis=0)
    else:
        # 独立用伪逆残差投影，主实现使用最小二乘。
        v=v-C@(np.linalg.pinv(C)@v)
    return float(np.corrcoef(v.T)[0,1])


def main():
    cfg=json.loads((ROOT/'代码/A题/配置/第二问因果证据补强.json').read_text(encoding='utf-8'))
    out=ROOT/cfg['output_dir']; run=json.loads((out/'运行记录.json').read_text(encoding='utf-8'))
    for p,h in run['source_sha256'].items(): assert sha256(ROOT/p)==h,p
    for p,h in run['artifacts'].items(): assert sha256(out/p)==h,p
    book=ROOT/'学习/A题原始数据核验/2024_原始补充数据.xlsx'
    meta=pd.read_excel(book,sheet_name='Validation Details',usecols=['Date','Code','SampleName'])
    meta['day']=pd.to_datetime(meta.Date).dt.strftime('%Y-%m-%d')
    outcomes=[cfg['primary_experimental_outcome']]+cfg['secondary_outcomes']
    results=pd.read_csv(out/'外部混合干预配对结果.csv')
    saved_units=pd.read_csv(out/'外部实验匿名配对差值.csv')
    rand=np.random.default_rng(cfg['seed']); ps=[]
    for ex in [1,2,3]:
        raw=pd.read_excel(book,sheet_name=f'Validation Results {ex}',usecols=['Time','Name','Beer']+outcomes)
        raw['day']=pd.to_datetime(raw.Time).dt.strftime('%Y-%m-%d')
        conditions=[]
        for day,code in raw[['day','Beer']].itertuples(index=False,name=None):
            hit=meta[meta.day.eq(day)&meta.Code.eq(code)]
            assert len(hit)==1
            conditions.append(hit.SampleName.iloc[0])
        raw['condition']=conditions
        raw['Name']=raw.Name.str.strip()
        table=raw.pivot_table(index=['Name','day'],columns='condition',values=outcomes,aggfunc='mean')
        dif=table.xs('Spiked',axis=1,level=1)-table.xs('Control',axis=1,level=1)
        dif=dif.groupby(level='Name').mean()[outcomes]
        assert len(dif)==[20,13,13][ex-1] and dif.notna().all().all()
        ss=saved_units[saved_units.experiment.eq(ex)].pivot(index='participant_unit',columns='outcome',values='paired_difference')[outcomes]
        np.testing.assert_allclose(dif.to_numpy(),ss.to_numpy(),atol=1e-12)
        draws=rand.integers(0,len(dif),(cfg['paired_bootstrap_repetitions'],len(dif)))
        for outcome in outcomes:
            a=dif[outcome].to_numpy(); r=results[results.experiment.eq(ex)&results.outcome.eq(outcome)].iloc[0]
            pos,neg,tie=(int((a>0).sum()),int((a<0).sum()),int((a==0).sum()))
            assert (pos,neg,tie)==(r.positive,r.negative,r.ties)
            n=pos+neg; p=min(1.,2*sum(math.comb(n,k) for k in range(min(pos,neg)+1))/2**n) if n else 1.
            ps.append(p)
            np.testing.assert_allclose([a.mean(),p],[r.mean_paired_difference,r.sign_p_two_sided],atol=1e-12)
            np.testing.assert_allclose(np.quantile(a[draws].mean(axis=1),[.025,.975]),[r.bootstrap_mean_low,r.bootstrap_mean_high],atol=1e-12)
    order=np.argsort(ps); adjusted=np.empty(24)
    for i,j in enumerate(order): adjusted[j]=min(1.,max((24-k)*ps[order[k]] for k in range(i+1)))
    np.testing.assert_allclose(adjusted,results.holm_p_24,atol=1e-12)
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer').sort_index()
    y=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',dtype={'beer':str}).set_index('beer').loc[x.index]
    raw_path=ROOT/'学习/A题原始数据核验/2026_v4原始品评/Raw sensory data anonymized.csv'
    rr=pd.read_csv(raw_path,encoding='cp1252',usecols=['beer_name','taster'])
    mapping=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始评分来源_v4/匿名样本身份映射.csv',dtype={'beer':str}).set_index('raw_beer_name').beer
    rr['beer']=rr.beer_name.map(mapping)
    props=pd.crosstab(rr.beer,rr.taster).loc[x.index]
    props=props.div(props.sum(axis=1),axis=0)
    style=pd.get_dummies(x.tasting_category_fine,dtype=float)
    C0=np.column_stack([np.ones(len(x)),style.to_numpy()]); C1=np.column_stack([C0,props.to_numpy()])
    saved_C=pd.read_csv(out/'敏感性调整设计矩阵.csv',dtype={'beer':str}).set_index('beer').loc[x.index]
    np.testing.assert_allclose(saved_C.to_numpy(),C1,atol=1e-14)
    d=pd.read_csv(out/'150项原量表调整敏感性.csv')
    bs=np.load(out/'调整敏感性bootstrap.npz')['correlations']; assert bs.shape==(150,300)
    rand=np.random.default_rng(cfg['seed']+1); point_error=0.; boot_error=0.; checked=0
    with threadpool_limits(limits=1):
        for row in d.itertuples():
            a,b=x[row.feature].to_numpy(float),y[row.target].to_numpy(float)
            keep=np.isfinite(a)&np.isfinite(b); a,b=a[keep],b[keep]; c0,c1=C0[keep],C1[keep]
            expected=[corr(a,b),corr(a,b,c0),corr(a,b,c1)]
            actual=[row.raw_scale_spearman,row.style_adjusted_rank_correlation,row.style_panel_adjusted_rank_correlation]
            point_error=max(point_error,float(np.max(np.abs(np.array(expected)-actual))))
            np.testing.assert_allclose(expected,actual,atol=1e-10)
            assert row.n_observed_pairs==len(a)
            assert row.sign_reversal_after_adjustment==(expected[0]*expected[2]<0)
            assert row.attenuation_below_half==(abs(expected[0])>=.05 and abs(expected[2])<.5*abs(expected[0]))
            values=bs[row.candidate_index]; valid=values[np.isfinite(values)]
            assert len(valid)==row.bootstrap_valid
            np.testing.assert_allclose(np.quantile(valid,[.025,.975]),[row.conditional_bootstrap_low,row.conditional_bootstrap_high],atol=1e-12)
            styles=x.tasting_category_fine.to_numpy()[keep]; groups=[np.flatnonzero(styles==s) for s in np.unique(styles)]
            for k in range(cfg['association_bootstrap_repetitions']):
                ix=np.concatenate([rand.choice(g,size=len(g),replace=True) for g in groups])
                if k in [0,149,299]:
                    v=corr(a[ix],b[ix],c1[ix]); err=abs(v-values[k]); boot_error=max(boot_error,err)
                    np.testing.assert_allclose(v,values[k],atol=1e-10); checked+=1
    pairs=pd.read_csv(out/'第二问Top3_含因果证据边界.csv')
    old=pd.read_csv(ROOT/cfg['candidate_path'])
    assert pairs[['target','rank','feature']].equals(old[['target','rank','feature']])
    mixture=pd.read_csv(out/'外部配方成分身份映射.csv')
    assert len(mixture)==7 and mixture.feature.is_unique
    assert 'phenethyl_acetate' in set(mixture.feature) and 'ethyl.phenylacetate' not in set(mixture.feature)
    np.testing.assert_array_equal(pairs.external_mixture_contains_feature,pairs.feature.isin(mixture.feature))
    assert not pairs.causal_effect_identified.any() and not pairs.external_mixture_individual_effect_identified.any()
    result={'passed':True,'experimental_contrasts_recomputed':24,'participant_difference_cells_recomputed':len(saved_units),
            'candidate_point_estimates_recomputed':150,'bootstrap_interval_rows_recomputed':150,
            'bootstrap_draws_independently_recomputed':checked,'max_point_error':point_error,'max_bootstrap_error':boot_error,
            'compound_mixture_identity_verified':7,'legacy_top3_unchanged':True,
            'individual_causal_proof_claimed':False,'code_sha256':sha256(Path(__file__))}
    dump_json(out/'独立核验.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
