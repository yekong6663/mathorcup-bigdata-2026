"""独立复算千次频率、分级、分组误差，并抽查追加模型的重拟合。"""
from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json
from 评分预测.基线流程 import make_model
from 图解释.关键因素 import coefficient_matrix,top_three


def main():
    out=ROOT/'结果/A题/02_化合物风味分析/稳定性深化_v1'
    q1out=ROOT/'结果/A题/01_感官评分/质量深化_v1'
    for directory in [out,q1out]:
        record=json.loads((directory/'运行记录.json').read_text(encoding='utf-8'))
        for rel,digest in record['source_hashes'].items():assert sha256(ROOT/rel)==digest,rel
        for rel,digest in record['artifacts'].items():assert sha256(directory/rel)==digest,rel
    manifest=json.loads((out/'运行记录.json').read_text(encoding='utf-8'))
    features,targets=manifest['features'],manifest['targets']
    arrays=np.load(out/'千次重采样记录.npz')
    top,draws,signs=[arrays[k] for k in ['top3_indices','sample_indices','coefficient_signs']]
    assert top.shape==(1000,50,3) and draws.shape==(1000,250)
    base=ROOT/manifest['config']['base_dir']
    old=np.load(base/'bootstrap记录.npz')
    np.testing.assert_equal(top[:200],old['top3_indices'])
    np.testing.assert_equal(draws[:200],old['sample_indices'])
    np.testing.assert_equal(signs[:200],np.sign(old['coefficients']).astype(np.int8))
    rng=np.random.default_rng(manifest['config']['bootstrap_seed'])
    np.testing.assert_equal(draws,np.array([rng.integers(0,250,250) for _ in range(1000)]))
    nodes=pd.read_csv(base/'节点身份与化学来源.csv').set_index('feature').loc[features]
    eligible=nodes.eligible_compound.to_numpy(bool)
    assert eligible[top].all()
    assert np.all(np.diff(np.sort(top,axis=2),axis=2)>0)
    q1=ROOT/manifest['config']['q1_dir']
    ref=joblib.load(q1/'感官预测模型.joblib')
    ref_coef=coefficient_matrix(ref['pipeline'],features,50)
    counts=np.zeros((231,50),dtype=int)
    for k in range(50):
        for triplet in top[:,k]:counts[triplet,k]+=1
    actual=pd.read_csv(out/'全变量千次频率.csv').set_index(['feature','target'])
    expected_index=pd.MultiIndex.from_product([features,targets],names=['feature','target'])
    actual=actual.loc[expected_index]
    np.testing.assert_allclose(actual.frequency_1000,counts.reshape(-1)/1000,atol=1e-12)
    expected_sign=(signs==np.sign(ref_coef)[None,:,:]).mean(axis=0)
    np.testing.assert_allclose(actual.sign_consistency_1000,expected_sign.reshape(-1),atol=1e-12)
    # 用二项score不等式验证Wilson区间，而不复用生成函数。
    p=actual.frequency_1000.to_numpy();z=1.959963984540054
    for boundary in [actual.mc95_low.to_numpy(),actual.mc95_high.to_numpy()]:
        interior=(boundary>1e-12)&(boundary<1-1e-12)
        score=1000*np.square(p[interior]-boundary[interior])/(boundary[interior]*(1-boundary[interior]))
        np.testing.assert_allclose(score,z*z,rtol=1e-7,atol=1e-8)
    assert actual.mc95_low.le(actual.frequency_1000+1e-12).all()
    assert actual.mc95_high.ge(actual.frequency_1000-1e-12).all()
    groups=pd.read_csv(out/'相关组千次入选频率.csv')
    for row in groups.itertuples():
        member_indices={features.index(f) for f in json.loads(row.members)}
        k=targets.index(row.target)
        expected=sum(bool(set(map(int,s)) & member_indices) for s in top[:,k])/1000
        assert abs(expected-row.any_member_frequency)<1e-12
    cards=pd.read_csv(out/'逐维Top3千次复审.csv')
    original_cards=pd.read_csv(base/'逐维Top3与化学证据卡.csv')
    pd.testing.assert_frame_equal(cards[['target','rank','feature']],original_cards[['target','rank','feature']])
    for row in cards.itertuples():
        if row.q1_relative_mae_reduction>0 and row.q1_r2>0 and row.frequency_1000>=.6 and row.sign_consistency_1000>=.9 and row.oof_permutation_mae_increase>0 and row.oof_positive_fold_fraction>=.7:
            expected='较充分'
        elif row.q1_relative_mae_reduction>0 and row.frequency_1000>=.3 and row.oof_permutation_mae_increase>0:expected='有限'
        else:expected='探索性/低稳定'
        assert expected==row.evidence_1000
        assert row.any_member_frequency+1e-12>=row.frequency_1000
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).sort_values('beer',kind='stable')
    y=pd.read_csv(ROOT/'赛题/A题/附件/4.csv',dtype={'beer':str}).set_index('beer').loc[x.beer]
    X,Y=x[features].to_numpy(float),y[targets].to_numpy(float)
    with threadpool_limits(limits=1):
        for b in [200,500,999]:
            model=make_model(ref['spec']).fit(X[draws[b]],Y[draws[b]])
            coef=coefficient_matrix(model,features,50)
            np.testing.assert_equal(top_three(coef,eligible),top[b])
            np.testing.assert_equal(np.sign(coef).astype(np.int8),signs[b])
    style=pd.read_csv(q1out/'逐风格基线比较.csv')
    samples=pd.read_csv(q1out/'逐样本配对误差.csv',dtype={'beer':str})
    wide=pd.read_csv(q1/'各模型折外预测宽表.csv',dtype={'beer':str})
    target_meta=pd.read_csv(q1/'逐维验证.csv')
    scopes={'A_F_30':target_meta.loc[target_meta.primary_scope,'target'].tolist(),
            'Aroma_Taste_45':target_meta.loc[target_meta.category.isin(['Aroma','Taste']),'target'].tolist(),'all_50':targets}
    for repeat in [1,2]:
        for scope,cols in scopes.items():
            s=samples[samples.repeat.eq(repeat)&samples.scope.eq(scope)].set_index('beer').loc[y.index]
            for m,c in [('selected','selected_mae'),('median','median_mae')]:
                pred=wide[wide.repeat.eq(repeat)&wide.model.eq(m)].set_index('beer').loc[y.index,cols]
                error=(pred-y[cols]).abs().mean(axis=1)
                np.testing.assert_allclose(s[c],error,atol=1e-12)
    for row in style.itertuples():
        s=samples[samples.scope.eq(row.scope)&samples['style'].eq(row.style)]
        assert s.beer.nunique()==row.n_beers
        np.testing.assert_allclose(row.mae_difference,s.mae_difference.mean(),atol=1e-12)
    # 数学反例：合法0–6原始评分在整体平移后z相同、原始均值不同。
    a=np.array([1.,2.,3.]); b=a+1
    np.testing.assert_allclose((a-a.mean())/a.std(),(b-b.mean())/b.std())
    assert a.mean()!=b.mean() and min(a.min(),b.min())>=0 and max(a.max(),b.max())<=6
    report={'passed':True,'source_and_artifact_hashes_match':True,'draw_sequence_verified':True,
            'first200_exact_reuse':True,'all_frequencies_signs_and_groups_recomputed':True,
            'wilson_score_equation_verified':True,'evidence_rules_recomputed':True,'top3_unchanged':True,
            'added_fit_indices_reproduced':[200,500,999],'style_oof_errors_recomputed':True,
            'raw_score_nonidentifiability_counterexample':True,'checker_sha256':sha256(Path(__file__))}
    dump_json(out/'独立核验.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
