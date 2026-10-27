"""独立复算变化分母、训练目标参照、协方差与RBF联合指标。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json


def kernel(A,B,bw):
    squared=(A*A).sum(axis=1)[:,None]+(B*B).sum(axis=1)[None,:]-2*A@B.T
    return np.exp(-np.maximum(squared,0)/(2*bw))


def main():
    base=ROOT/'结果/A题/03_生成迁移';out=base/'感官变化与联合结构_v1'
    rec=json.loads((out/'运行核验.json').read_text(encoding='utf-8'))
    assert all(sha256(ROOT/k)==v for k,v in rec['inputs'].items())
    assert all(sha256(out/k)==v for k,v in rec['artifacts'].items())
    z=np.load(base/'双耦合与固定面板_v1/候选与响应.npz');ts=z['targets'].tolist();fs=z['features'].tolist()
    rows=pd.read_csv(base/'双耦合与固定面板_v1/逐源对照.csv',dtype={'beer':str})
    data=pd.read_csv(out/'全部感官逐项变化.csv',dtype={'beer':str})
    summary=pd.read_csv(out/'其余44强度指标汇总.csv')
    y=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',dtype={'beer':str}).set_index('beer')
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    aggregates=pd.read_csv(out/'聚合坐标实际变化.csv')
    assert len(aggregates)==88*4 and aggregates.coordinate_change.eq(0).all()
    metric=pd.read_csv(out/'联合结构逐折.csv');masks=pd.read_csv(out/'共同坐标与训练带宽.csv')
    archives={}
    for directory,methods in [('有界对照_v2',['resample','shared_pca','bounded_quantile']),
        ('条件边缘生成_v1',['style_empirical_copula']),('酸类联合生成修正_v1',['acid_block_segment_repair'])]:
        archive=np.load(base/directory/'候选谱.npz');index=pd.read_csv(base/directory/'候选谱索引.csv')
        for method in methods:archives[method]=(archive['spectra'],index[index.method.eq(method)])
    max_metric_error=0.;sensory_count=0
    with threadpool_limits(limits=1):
        for run,part in rows.groupby('run'):
            pack=joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib');g=pack['generator']
            tr,va=pack['train_beer'],pack['valid_beer'];assert not set(tr)&set(va)
            tr_ids=[b for b in tr if x.loc[b,'tasting_category_fine']=='Tripel']
            means=y.loc[tr_ids,ts].sum().to_numpy()/y.loc[tr_ids,ts].count().to_numpy()
            for r in part.itertuples():
                for k,model in enumerate(z['models'].tolist()):
                    saved=data[data.row.eq(r.row)&data.model.eq(model)].set_index('target').loc[ts]
                    before=np.minimum(np.maximum(z['origin_predictions'][int(r.row),k],0),6)
                    after=np.minimum(np.maximum(z['raw_predictions'][int(r.row),k],0),6)
                    np.testing.assert_allclose(saved.change,after-before,atol=1e-12,rtol=0)
                    np.testing.assert_allclose(saved.training_tripel_mean,means,atol=1e-12,rtol=0)
                    farther=abs(after-means)-abs(before-means)
                    np.testing.assert_allclose(saved.target_distance_change,farther,atol=1e-12,rtol=0)
                    np.testing.assert_array_equal(saved.decrease_ge_1point,after-before<=-1)
                    np.testing.assert_array_equal(saved.increase_ge_1point,after-before>=1)
                    assert saved.role.eq('other_intensity').sum()==44
                    assert saved.aroma_flavour.sum()==30;sensory_count+=len(saved)
            for style in ['Tripel','Kriek','Lambic']:
                valid_ids=[b for b in va if x.loc[b,'tasting_category_fine']==style]
                B=g['scaler'].transform(g['imputer'].transform(x.loc[valid_ids,fs].to_numpy(float)))
                train_ids=[b for b in tr if x.loc[b,'tasting_category_fine']==style]
                U=g['scaler'].transform(g['imputer'].transform(x.loc[train_ids,fs].to_numpy(float)))
                dd=pdist(U,'sqeuclidean');positive=dd[dd>1e-24];bw=float(np.median(positive)) if len(positive) else 1.
                mask=masks[masks.run.eq(run)&masks['style'].eq(style)].iloc[0]
                common=[fs.index(f) for f in json.loads(mask.feature_names)]
                Sreal=np.cov(B,rowvar=False,ddof=1);Srr=Sreal[np.ix_(common,common)]
                corr_real=Srr/np.sqrt(np.outer(np.diag(Srr),np.diag(Srr)))
                for method,(spec,index) in archives.items():
                    ii=index[index.run.eq(run)&index['style'].eq(style)].row.to_numpy(int)
                    A=g['scaler'].transform(spec[ii]);S=np.cov(A,rowvar=False,ddof=1)
                    Scc=S[np.ix_(common,common)];R=Scc/np.sqrt(np.outer(np.diag(Scc),np.diag(Scc)))
                    cov_error=float(np.linalg.norm(S-Sreal,'fro')/np.linalg.norm(Sreal,'fro'))
                    p=len(common);corr_error=float(np.linalg.norm(R-corr_real,'fro')/np.sqrt(p*(p-1)))
                    K,L,cross=kernel(A,A,bw),kernel(B,B,bw),kernel(A,B,bw)
                    estimate=float(K[np.triu_indices(len(A),1)].mean()+L[np.triu_indices(len(B),1)].mean()-2*cross.mean())
                    saved=metric[metric.run.eq(run)&metric['style'].eq(style)&metric.method.eq(method)].iloc[0]
                    expected=np.array([cov_error,corr_error,estimate]);actual=np.array([saved.covariance_relative_frobenius,saved.pearson_correlation_offdiag_rms,saved.rbf_mmd2_unbiased])
                    max_metric_error=max(max_metric_error,float(abs(expected-actual).max()))
                    np.testing.assert_allclose(expected,actual,atol=1e-10,rtol=0)
        for r in summary.itertuples():
            part=data[data.variant.eq(r.variant)&data.model.eq(r.model)&data.role.eq('other_intensity')]
            assert len(part)==r.intensity_items==968 and part.row.nunique()==22
            assert part.decrease_ge_1point.sum()==r.decreases_ge_1
            assert part.farther_from_target_ge_1point.sum()==r.farther_ge_1
    assert sensory_count==26400 and len(metric)==90
    assert all(sha256(ROOT/k)==v for k,v in rec['inputs'].items())
    result=dict(passed=True,sensory_items_recomputed=26400,joint_metrics_groups_recomputed=90,
        aggregate_coordinate_checks=352,aggregate_max_change=0,maximum_joint_metric_difference=max_metric_error,
        source_units_per_variant_model=22,intensity_denominator_per_variant_model=968,
        candidates_unchanged=True,quality_loss_is_not_identified_by_intensity_drop=True,
        verifier_sha256=sha256(Path(__file__)))
    dump_json(out/'独立核验.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
