"""补强证据链：原作者混合干预配对再分析 + 旧候选的原量表混杂敏感性。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata, binomtest
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256

CFG = ROOT/'代码/A题/配置/第二问因果证据补强.json'
EXCEL = ROOT/'学习/A题原始数据核验/2024_原始补充数据.xlsx'
RAW = ROOT/'学习/A题原始数据核验/2026_v4原始品评/Raw sensory data anonymized.csv'


def holm(p):
    order = np.argsort(p)
    v = np.maximum.accumulate(np.asarray(p)[order]*(len(p)-np.arange(len(p))))
    out = np.empty(len(p)); out[order] = np.minimum(v,1)
    return out


def experimental_analysis(out, cfg):
    meta = pd.read_excel(EXCEL, sheet_name='Validation Details', usecols=['Date','Code','BaseBeer','BeerStyle','SampleName','SetName','CompoundsConc'])
    meta['day'] = pd.to_datetime(meta.Date).dt.strftime('%Y-%m-%d')
    outcomes = [cfg['primary_experimental_outcome']] + cfg['secondary_outcomes']
    effects, units, crosswalk, manifest = [], [], [], []
    rng = np.random.default_rng(cfg['seed'])
    for number in [1,2,3]:
        sheet = f'Validation Results {number}'
        # 明确只读实验键和评分，不载入IP、位置、浏览器或评论。
        r = pd.read_excel(EXCEL,sheet_name=sheet,usecols=['Time','Name','Beer']+outcomes)
        r['day'] = pd.to_datetime(r.Time).dt.strftime('%Y-%m-%d')
        keys = r[['day','Beer']].drop_duplicates().rename(columns={'Beer':'Code'})
        relevant = meta.merge(keys,on=['day','Code'],validate='many_to_one')
        assert not relevant.duplicated(['day','Code']).any()
        r = r.merge(relevant.drop(columns='Date'),left_on=['day','Beer'],right_on=['day','Code'],validate='many_to_one',indicator=True)
        assert r._merge.eq('both').all() and set(r.SampleName)=={'Control','Spiked'}
        assert r.BaseBeer.nunique()==1 and r.SetName.nunique()==1
        r['Name'] = r.Name.str.strip()
        assert r[outcomes].notna().all().all() and r[outcomes].ge(0).all().all() and r[outcomes].le(6).all().all()
        group = r.groupby(['Name','day','SampleName'])[outcomes].mean()
        complete = group.reset_index().groupby(['Name','day']).SampleName.nunique()
        assert complete.eq(2).all()
        control = group.xs('Control',level='SampleName')
        spiked = group.xs('Spiked',level='SampleName').loc[control.index]
        delta = (spiked-control).groupby(level='Name').mean()
        # 同一参与者的重复试饮先聚合；只保留实验内部顺序匿名标识。
        for participant, (_, row) in enumerate(delta.iterrows(),1):
            units += [{'experiment':number,'participant_unit':participant,'outcome':o,'paired_difference':float(row[o])} for o in outcomes]
        draws = rng.integers(0,len(delta),(cfg['paired_bootstrap_repetitions'],len(delta)))
        for o in outcomes:
            v = delta[o].to_numpy(float)
            positive,negative,ties = int((v>0).sum()),int((v<0).sum()),int((v==0).sum())
            p = float(binomtest(positive,positive+negative,.5,alternative='two-sided').pvalue) if positive+negative else 1.
            low,high=np.quantile(v[draws].mean(axis=1),[.025,.975])
            effects.append({'experiment':number,'outcome':o,'base_style':r.BeerStyle.iloc[0],
                            'treatment':r.SetName.iloc[0],'n_participants':len(delta),'mean_paired_difference':float(v.mean()),
                            'bootstrap_mean_low':float(low),'bootstrap_mean_high':float(high),
                            'positive':positive,'negative':negative,'ties':ties,'sign_p_two_sided':p,
                            'estimand':'whole_mixture_in_studied_base_beer_not_individual_compound',
                            'source':'external_published_experiment_reanalysis_not_our_new_experiment'})
        cw = relevant[['day','Code','BaseBeer','BeerStyle','SampleName','SetName','CompoundsConc']].copy()
        cw.insert(0,'experiment',number); crosswalk.append(cw)
        manifest.append({'experiment':number,'rating_rows':len(r),'paired_day_units':len(complete),
                         'participants':len(delta),'extra_within_day_condition_rows':int(len(r)-len(group)),
                         'randomization_and_order_records_available':False,'single_compound_arm_available':False})
    effects = pd.DataFrame(effects)
    effects['holm_p_24'] = holm(effects.sign_p_two_sided.to_numpy())
    write_csv(effects,out/'外部混合干预配对结果.csv')
    write_csv(pd.DataFrame(units),out/'外部实验匿名配对差值.csv')
    write_csv(pd.concat(crosswalk),out/'外部实验日期与条件映射.csv')
    dump_json(out/'外部实验适用边界.json',manifest)
    return effects


def rank_corr(a,b,control=None):
    v = np.column_stack([rankdata(a),rankdata(b)]).astype(float)
    if control is None:
        v -= v.mean(axis=0)
    else:
        v -= control @ np.linalg.lstsq(control,v,rcond=None)[0]
    norm=np.linalg.norm(v,axis=0)
    if min(norm)<1e-10:
        return np.nan
    return float(np.clip(np.dot(v[:,0],v[:,1])/np.prod(norm),-1,1))


def association_analysis(out,cfg):
    candidates = pd.read_csv(ROOT/cfg['candidate_path'])
    x = pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer').sort_index()
    y = pd.read_csv(ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',dtype={'beer':str}).set_index('beer').loc[x.index]
    r = pd.read_csv(RAW,encoding='cp1252',usecols=['beer_name','taster'])
    mapping = pd.read_csv(ROOT/'结果/A题/01_感官评分/原始评分来源_v4/匿名样本身份映射.csv',dtype={'beer':str}).set_index('raw_beer_name').beer
    r['beer']=r.beer_name.map(mapping)
    counts=pd.crosstab(r.beer,r.taster).reindex(x.index)
    proportions=counts.div(counts.sum(axis=1),axis=0)
    style=pd.get_dummies(x.tasting_category_fine,dtype=float)
    C0=np.column_stack([np.ones(len(x)),style.to_numpy()])
    C1=np.column_stack([C0,proportions.to_numpy()])
    control_frame=pd.DataFrame(C1,columns=['intercept']+['style_'+c for c in style]+['rater_share_'+str(c) for c in proportions],index=x.index).reset_index()
    write_csv(control_frame,out/'敏感性调整设计矩阵.csv')
    rng=np.random.default_rng(cfg['seed']+1)
    boots=np.full((len(candidates),cfg['association_bootstrap_repetitions']),np.nan)
    rows=[]
    with threadpool_limits(limits=1):
        for pos,row in enumerate(candidates.itertuples(index=False)):
            a,b=x[row.feature].to_numpy(float),y[row.target].to_numpy(float)
            ok=np.isfinite(a)&np.isfinite(b)
            a,b=a[ok],b[ok]; c0,c1=C0[ok],C1[ok]; styles=x.tasting_category_fine.to_numpy()[ok]
            raw=rank_corr(a,b); adj0=rank_corr(a,b,c0); adj1=rank_corr(a,b,c1)
            groups=[np.flatnonzero(styles==s) for s in np.unique(styles)]
            for k in range(cfg['association_bootstrap_repetitions']):
                ix=np.concatenate([rng.choice(g,size=len(g),replace=True) for g in groups])
                boots[pos,k]=rank_corr(a[ix],b[ix],c1[ix])
            valid=boots[pos,np.isfinite(boots[pos])]
            low,high=np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
            reverse=bool(raw*adj1<0)
            attenuation=bool(abs(raw)>=.05 and abs(adj1)<.5*abs(raw))
            risk='调整敏感：优先检查背景共变' if reverse or attenuation else '未触发既定调整敏感规则；非因果成立'
            residual=rankdata(a)-c1@np.linalg.lstsq(c1,rankdata(a),rcond=None)[0]
            total=np.square(rankdata(a)-rankdata(a).mean()).sum()
            rows.append({'candidate_index':pos,'target':row.target,'legacy_rank':row.rank,'feature':row.feature,
                         'n_observed_pairs':len(a),'raw_scale_spearman':raw,'style_adjusted_rank_correlation':adj0,
                         'style_panel_adjusted_rank_correlation':adj1,'adjustment_design_rank':int(np.linalg.matrix_rank(c1)),
                         'remaining_exposure_rank_variance_fraction':float(np.square(residual).sum()/total) if total else np.nan,
                         'sign_reversal_after_adjustment':reverse,'attenuation_below_half':attenuation,
                         'bootstrap_valid':len(valid),'conditional_bootstrap_low':low,'conditional_bootstrap_high':high,
                         'conditional_sign_agreement':float((np.sign(valid)==np.sign(adj1)).mean()) if len(valid) else np.nan,
                         'diagnosis':risk,'causal_effect_identified':False,
                         'interpretation':'旧Z模型候选在真实均分尺度上的描述性复审；非新PLS重要性、非单体因果效应'})
            if (pos+1)%30==0:
                print(f'候选敏感性 {pos+1}/{len(candidates)}',flush=True)
    diag=pd.DataFrame(rows)
    write_csv(diag,out/'150项原量表调整敏感性.csv')
    np.savez_compressed(out/'调整敏感性bootstrap.npz',correlations=boots)
    enriched=candidates.merge(diag.drop(columns='interpretation'),left_on=['target','rank','feature'],
                              right_on=['target','legacy_rank','feature'],validate='one_to_one',suffixes=('_historical_Z','_raw_scale'))
    # 外部实验仅检验配方整体；只记录共同成分，不给单体候选升级为“已证实”。
    mixture_map = [
        ('ethanol', 'ethanol..v.v.', 'Ethanol'),
        ('ethyl acetate', 'ethyl_acetate', 'Ethyl acetate'),
        ('ethyl hexanoate', 'ethyl_hexanoate', 'Ethyl hexanoate'),
        ('isoamyl acetate', 'isopentyl_acetate', 'Isoamyl acetate'),
        ('phenylethyl acetate / phenethyl acetate', 'phenethyl_acetate', 'Phenethyl acetate'),
        ('glycerol', 'glycerol', 'Glycerol'),
        ('lactic acid', 'lactic_acid.mg.L.', 'Lactic acid'),
    ]
    nodes = pd.read_csv(ROOT/'结果/A题/02_化合物风味分析/关联_v1/节点身份与化学来源.csv').set_index('feature')
    for _, feature, label in mixture_map:
        assert feature in x and nodes.loc[feature, 'name_repaired'].casefold() == label.casefold()
    write_csv(pd.DataFrame(mixture_map,columns=['published_compound','feature','verified_label']),out/'外部配方成分身份映射.csv')
    mix={f for _,f,_ in mixture_map}
    assert 'ethyl.phenylacetate' not in mix, '苯乙酸乙酯不是乙酸苯乙酯'
    enriched['external_mixture_contains_feature']=enriched.feature.isin(mix)
    enriched['external_mixture_individual_effect_identified']=False
    enriched['evidence_usage']='统计候选及化学解释；任何浓度干预建议须另行验证'
    write_csv(enriched,out/'第二问Top3_含因果证据边界.csv')
    return diag


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cfg=json.loads(CFG.read_text(encoding='utf-8')); out=ROOT/cfg['output_dir']
    if out.exists(): raise FileExistsError('不覆盖实验版本')
    expected=json.loads((EXCEL.parent/'来源记录.json').read_text(encoding='utf-8'))
    assert sha256(EXCEL)==expected['sha256']
    assert sha256(RAW)==json.loads((RAW.parent/'来源记录.json').read_text(encoding='utf-8'))['sha256']
    out.mkdir(parents=True)
    effects=experimental_analysis(out,cfg)
    diag=association_analysis(out,cfg)
    summary={'external_experiments':3,'external_outcome_contrasts':len(effects),
             'observational_candidates_reviewed':len(diag),
             'sign_reversal_count':int(diag.sign_reversal_after_adjustment.sum()),
             'attenuation_count':int(diag.attenuation_below_half.sum()),
             'sensitive_union_count':int((diag.sign_reversal_after_adjustment|diag.attenuation_below_half).sum()),
             'individual_compound_causal_effects_identified':0,
             'new_physical_experiments_conducted':0}
    inputs=[EXCEL,RAW,ROOT/cfg['candidate_path'],ROOT/'赛题/A题/附件/1.csv',
            ROOT/'结果/A题/01_感官评分/原始评分来源_v4/匿名样本身份映射.csv',
            ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',
            ROOT/'结果/A题/02_化合物风味分析/关联_v1/节点身份与化学来源.csv']
    dump_json(out/'运行记录.json',{'summary':summary,'config_sha256':sha256(CFG),'code_sha256':sha256(Path(__file__)),
              'source_sha256':{p.relative_to(ROOT).as_posix():sha256(p) for p in inputs},
              'artifacts':{p.name:sha256(p) for p in out.iterdir() if p.is_file()}})
    print(effects[effects.outcome.eq('Overall appreciation')].to_string(index=False),flush=True)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__': main()
