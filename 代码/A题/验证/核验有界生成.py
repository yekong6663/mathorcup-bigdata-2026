"""独立重算校准分数/秩阈值、统一指标、预测画像，不调用有界生成脚本。"""
from pathlib import Path
import sys,json,math
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance,rankdata
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json
from 评分预测.基线流程 import make_model


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    out=ROOT/'结果/A题/03_生成迁移/有界对照_v2';old=ROOT/'结果/A题/03_生成迁移/首轮生成_v1'
    m=json.loads((out/'运行记录.json').read_text(encoding='utf-8'))
    for kind,base in [('source_hashes',ROOT),('code_hashes',ROOT),('artifacts',out)]:
        for p,h in m[kind].items():assert sha256(base/p)==h,p
    assert sha256(ROOT/m['config_path'])==m['config_sha256']
    data=np.load(out/'候选谱.npz');C=data['spectra'];features=data['features'].tolist();proj=data['projections']
    np.testing.assert_array_equal(C[:4200],np.load(old/'候选谱.npz')['spectra'])
    assert C.shape==(6300,231) and np.isfinite(C).all()
    index=pd.read_csv(out/'候选谱索引.csv',dtype={'donor_beer':str})
    assert index.row.tolist()==list(range(6300)) and index.physical_status.eq('information_insufficient').all()
    splits=pd.read_csv(old/'样本划分.csv',dtype={'beer':str})
    support=pd.read_csv(out/'内部支持域划分.csv',dtype={'beer':str})
    cuts=pd.read_csv(out/'支持域阈值.csv').set_index('run')
    cal=pd.read_csv(out/'校准得分.csv',dtype={'beer':str})
    metrics=pd.read_csv(out/'统一留出评价.csv')
    portraits=pd.read_csv(out/'感官画像汇总.csv')
    assert len(metrics)==54 and len(portraits)==3150 and not portraits.raw_scale_verified.any()
    assert metrics.groupby(['run','style']).common_pair_count.nunique().eq(1).all()
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    y=pd.read_csv(ROOT/'赛题/A题/附件/4.csv',dtype={'beer':str}).set_index('beer')
    targets=[c for c in y if c not in ['beer_id','tasting_category_fine']]
    checked=0;portrait_checked=0
    with threadpool_limits(limits=1):
        for run,rr in index.groupby('run'):
            tr=sorted(x.index) if run=='full' else splits.loc[splits.run.eq(run)&splits.part.eq('train'),'beer'].tolist()
            va=[] if run=='full' else splits.loc[splits.run.eq(run)&splits.part.eq('valid'),'beer'].tolist()
            ref=support.loc[support.run.eq(run)&support.part.eq('reference'),'beer'].tolist()
            ca=support.loc[support.run.eq(run)&support.part.eq('calibration'),'beer'].tolist()
            assert set(ref).isdisjoint(ca) and set(ref)|set(ca)==set(tr) and set(tr).isdisjoint(va)
            im=SimpleImputer(strategy='median',keep_empty_features=True).fit(x.loc[ref,features]);base=im.transform(x.loc[ref,features])
            sc=StandardScaler().fit(base);U=sc.transform(base)
            def risk(raw):
                if isinstance(raw,np.ndarray):
                    raw=pd.DataFrame(raw,columns=features)
                a=im.transform(raw);distance=cdist(sc.transform(a),U).min(axis=1)/math.sqrt(231)
                outside=((a<base.min(axis=0)-1e-10)|(a>base.max(axis=0)+1e-10)).mean(axis=1)
                return np.log(1+distance)+outside
            actual=risk(x.loc[ca,features]);row=cuts.loc[run]
            np.testing.assert_allclose(actual,cal[cal.run.eq(run)].set_index('beer').loc[ca,'score'],atol=1e-12)
            k=math.ceil((len(ca)+1)*(1-row.alpha));threshold=sorted(actual)[k-1] if k<=len(ca) else float('inf')
            np.testing.assert_allclose(threshold,row.threshold,atol=1e-12);assert row['rank']==k
            fill=SimpleImputer(strategy='median',keep_empty_features=True).fit(x.loc[tr,features])
            filled=fill.transform(x.loc[tr,features]);scale=StandardScaler().fit(filled);T=scale.transform(filled)
            predictor=make_model(m['config']['q1_fixed_spec']).fit(x.loc[tr,features].to_numpy(),y.loc[tr,targets].to_numpy())
            for (style,method),rows in rr.groupby(['style','method']):
                c=C[rows.row];assert len(c)==100
                assert set(rows.donor_beer)<=set(tr)
                assert x.loc[rows.donor_beer,'tasting_category_fine'].eq(style).all()
                if method=='bounded_quantile':
                    assert (c>=filled.min(axis=0)-1e-10).all() and (c<=filled.max(axis=0)+1e-10).all()
                h=predictor.predict(c)
                card=portraits[portraits.run.eq(run)&portraits['style'].eq(style)&portraits.method.eq(method)].set_index('target').loc[targets]
                np.testing.assert_allclose(card[['mean_z','q10_z','q90_z']],np.array([h.mean(axis=0),np.quantile(h,.1,axis=0),np.quantile(h,.9,axis=0)]).T,atol=1e-10)
                portrait_checked+=len(card)
                if not va:continue
                val=[b for b in va if x.loc[b,'tasting_category_fine']==style]
                v=scale.transform(fill.transform(x.loc[val,features]));u=scale.transform(c)
                record=metrics[metrics.run.eq(run)&metrics['style'].eq(style)&metrics.method.eq(method)].iloc[0]
                np.testing.assert_allclose([(risk(c)>threshold).mean(),(risk(x.loc[val,features])>threshold).mean()],
                     record[['calibrated_candidate_reject_rate','calibrated_heldout_reject_rate']].to_numpy(float),atol=1e-12)
                up=u@proj;vp=v@proj
                expected=[np.mean([wasserstein_distance(up[:,j],vp[:,j]) for j in range(proj.shape[1])]),
                          np.mean([wasserstein_distance(u[:,j],v[:,j]) for j in range(231)])]
                np.testing.assert_allclose(expected,record[['projection_wasserstein','marginal_wasserstein']].to_numpy(float),atol=1e-9)
                # 独立手工秩相关，常数候选置零，固定训练/真实验证列对。
                def rank_matrix(a):
                    z=rankdata(a,axis=0);z-=z.mean(axis=0);norm=np.sqrt((z*z).sum(axis=0));good=norm>0
                    z[:,good]/=norm[good];return z.T@z,good
                rc,gc=rank_matrix(u);rv,gv=rank_matrix(v)
                good=(np.ptp(T,axis=0)>1e-12)&(np.ptp(v,axis=0)>1e-12)&gv
                mask=np.triu(np.outer(good,good),1)
                assert record.common_pair_count==mask.sum()
                np.testing.assert_allclose(np.abs(rc[mask]-rv[mask]).mean(),record.common_pair_spearman_mae,atol=1e-10)
                nn=cdist(u,T).min(axis=1)
                np.testing.assert_allclose((nn<=1e-8).mean(),record.near_copy_rate,atol=1e-12)
                checked+=1
    dump_json(out/'独立核验.json',{'passed':True,'candidate_rows_checked':len(C),'old_rows_preserved':4200,
        'new_bounded_rows_checked':2100,'metric_groups_recomputed':checked,'portrait_rows_recomputed':portrait_checked,
        'calibration_splits_and_order_statistics_verified':True,'common_correlation_pairs_verified':True,
        'physical_feasibility_verified':False,'code_sha256':sha256(Path(__file__))})
    print('有界生成独立核验通过：6300条候选、54组评价、3150行画像、7个支持域校准器。')


if __name__=='__main__':main()
