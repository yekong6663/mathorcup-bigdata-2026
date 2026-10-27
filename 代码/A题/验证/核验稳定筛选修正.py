"""从集合、袋外逐行预测及原始重采样记录独立核验；不修改旧排名。"""
from pathlib import Path
import sys,json,itertools
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv
from 评分预测.基线流程 import make_model
from 图解释.关键因素 import coefficient_matrix,top_three


def main():
    out=ROOT/'结果/A题/02_化合物风味分析/稳定筛选修正_v1'
    log=json.loads((out/'运行记录.json').read_text(encoding='utf8'))
    for f,h in log['inputs'].items(): assert sha256(ROOT/f)==h,f
    for f,h in log['artifacts'].items(): assert sha256(out/f)==h,f
    with np.load(out/'两层筛选记录.npz') as saved:a={k:saved[k] for k in saved.files}
    with np.load(out/'袋外三字段预测.npz') as saved:p={k:saved[k] for k in saved.files}
    ix=pd.read_csv(out/'袋外预测索引.csv',dtype={'beer':str});stats=pd.read_csv(out/'逐维方法比较.csv')
    methods=['single_coefficient','bag_frequency','bag_mean_abs'];elig=np.flatnonzero(a['eligible'])
    assert a['top3'].shape==(3,200,50,3)
    assert np.isin(a['top3'],elig).all() and (np.diff(np.sort(a['top3'],axis=-1),axis=-1)>0).all()
    hist=np.load(ROOT/'结果/A题/02_化合物风味分析/稳定性深化_v1/千次重采样记录.npz')
    assert np.array_equal(a['top3'][0],hist['top3_indices'][:200])
    jac=[]
    for m,name in enumerate(methods):
        for t,target in enumerate(a['targets']):
            sets=[set(x) for x in a['top3'][m,:,t]]
            v=np.mean([len(s&r)/len(s|r) for s,r in itertools.combinations(sets,2)])
            ref=stats[stats.method.eq(name)&stats.target.eq(target)].iloc[0]
            assert np.isclose(v,ref.pairwise_jaccard,atol=1e-12);jac.append(v)
    for b in range(200):
        for t in range(50):
            fr=a['inner_frequency'][b,:,t];mg=a['inner_mean_abs'][b,:,t]
            assert np.array_equal(elig[np.lexsort((elig,-mg[elig],-fr[elig]))[:3]],a['top3'][1,b,t])
            assert np.array_equal(elig[np.argsort(-mg[elig],kind='stable')[:3]],a['top3'][2,b,t])
        rows=ix.index[ix.outer.eq(b)].to_numpy();sample=ix.loc[rows,'sample_index'].to_numpy()
        assert not set(sample)&set(a['outer_draws'][b])
        err=np.abs(p['prediction'][rows]-p['truth'][rows,None,:]).mean(axis=0)
        assert np.allclose(err,a['oob_mae'][:,b],atol=1e-12)
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).sort_values('beer',kind='stable')
    y=pd.read_csv(ROOT/'赛题/A题/附件/4.csv',dtype={'beer':str}).set_index('beer').loc[x.beer,a['targets']]
    assert np.allclose(p['truth'],y.to_numpy()[ix.sample_index])
    pack=joblib.load(ROOT/'结果/A题/01_感官评分/稳健_v2/感官预测模型.joblib')
    X=x[a['features']].to_numpy(float);Y=y.to_numpy(float)
    with threadpool_limits(limits=1):
        for b in [0,99,199]:
            counts=np.zeros((231,50));mag=np.zeros((231,50));draw=a['outer_draws'][b]
            for d in a['inner_draws'][b]:
                fit=make_model(pack['spec']).fit(X[draw[d]],Y[draw[d]])
                co=coefficient_matrix(fit,pack['features'],50);mag+=abs(co)
                tt=top_three(co,a['eligible'])
                for t in range(50):counts[tt[t],t]+=1
            assert np.allclose(counts/25,a['inner_frequency'][b])
            assert np.allclose(mag/25,a['inner_mean_abs'][b],atol=1e-10)
    ledger=pd.read_csv(out/'旧新候选逐条化学证据账本.csv')
    old=ledger[ledger.cohort.eq('historical_150')]
    original_ref=pd.read_csv(ROOT/'结果/A题/02_化合物风味分析/因果证据补强_v2/第二问Top3_含因果证据边界.csv')
    assert set(map(tuple,old[['target','rank','feature']].to_numpy()))==set(map(tuple,original_ref[['target','rank','feature']].to_numpy()))
    assert len(ledger)==300 and not ledger.duplicated(['cohort','target','feature']).any()
    assert old.original_level.eq('未获得该目标的直接描述支持').sum()==91
    assert not ledger.intervention_effect_identified.any()
    # 用原1000次记录交付“核心+替补”，避免将未通过的新筛选器冒充改进。
    freq=np.zeros((231,50))
    for t in range(50):freq[:,t]=np.bincount(hist['top3_indices'][:,t].ravel(),minlength=231)/1000
    original=pd.read_csv(out/'旧150条修订对照_不改排名.csv');rows=[];dim=[]
    for t,target in enumerate(a['targets']):
        ref=original[original.target.eq(target)].sort_values('rank');core=elig[freq[elig,t]>=.6]
        refset=set(ref.feature);candidates=elig[np.argsort(-freq[elig,t],kind='stable')[:10]]
        dim.append(dict(target=target,core_count=len(core),core_in_original_top3=sum(f in refset for f in a['features'][core]),
                        core_features=';'.join(a['features'][core]),top3_claim='three_stable_members_not_established' if len(core)<3 else 'conditional_frequency_core_only'))
        for j in candidates:
            rows.append(dict(target=target,feature=a['features'][j],frequency_1000=freq[j,t],core_ge060=bool(freq[j,t]>=.6),
                             in_original_top3=a['features'][j] in refset,scope='descriptive_not_confidence_set'))
    write_csv(pd.DataFrame(rows),out/'当前候选核心与替补.csv');write_csv(pd.DataFrame(dim),out/'逐维稳定核心覆盖.csv')
    s=pd.read_csv(out/'方法汇总.csv').set_index('method');decision=json.loads((out/'预设验收.json').read_text(encoding='utf8'))
    gain=s.loc['bag_frequency','mean_pairwise_jaccard']-s.loc['single_coefficient','mean_pairwise_jaccard']
    ratio=s.loc['bag_frequency','oob_macro_mae']/s.loc['single_coefficient','oob_macro_mae']
    assert decision['passed']==bool(gain>=.02 and ratio<=1.05)==False
    dump_json(out/'独立核验.json',dict(passed=True,paired_jaccard_cells=150,inner_refits_replayed=75,
        all_oob_predictions_recomputed_as_metrics=True,all_oob_rows_disjoint=True,
        stable_core_count=int((freq[elig]>=.6).sum()),targets_with_three_core=sum(r['core_count']>=3 for r in dim),
        selector_promoted=False,chemical_gaps_closed=False,
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in [Path(__file__),out/'运行记录.json',out/'证据修订核验.json']},
        artifacts={p.name:sha256(p) for p in out.glob('*') if p.is_file() and p.name!='独立核验.json'}))
    print('独立核验通过；候选核心及替补已输出。')


if __name__=='__main__':main()
