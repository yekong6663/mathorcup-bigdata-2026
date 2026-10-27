"""冻结谱/预测的感官变化和联合结构诊断，不优化候选或改变前两问。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from scipy.spatial.distance import cdist,pdist
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv,git_head


def covariance(A):
    C=A-A.mean(axis=0)
    return C.T@C/(len(A)-1)


def mmd_u(A,B,squared_bandwidth):
    K=np.exp(-cdist(A,A,'sqeuclidean')/(2*squared_bandwidth))
    L=np.exp(-cdist(B,B,'sqeuclidean')/(2*squared_bandwidth))
    cross=np.exp(-cdist(A,B,'sqeuclidean')/(2*squared_bandwidth))
    return float((K.sum()-np.trace(K))/(len(A)*(len(A)-1))+
        (L.sum()-np.trace(L))/(len(B)*(len(B)-1))-2*cross.mean())


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cp=ROOT/'代码/A题/配置/第三问补充评价.json';cfg=json.loads(cp.read_text(encoding='utf-8'))
    out=ROOT/cfg['output_dir'];base=ROOT/'结果/A题/03_生成迁移'
    if out.exists():raise FileExistsError(out)
    xp=ROOT/'赛题/A题/附件/1.csv';yp=ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv'
    x=pd.read_csv(xp,dtype={'beer':str}).set_index('beer');y=pd.read_csv(yp,dtype={'beer':str}).set_index('beer')
    prior=base/'双耦合与固定面板_v1';a=np.load(prior/'候选与响应.npz')
    rows=pd.read_csv(prior/'逐源对照.csv',dtype={'beer':str});ts=a['targets'].tolist();fs=a['features'].tolist()
    assert len(ts)==50 and len(rows)==88
    datasets={}
    for folder,methods in [('有界对照_v2',['resample','shared_pca','bounded_quantile']),
                           ('条件边缘生成_v1',['style_empirical_copula']),
                           ('酸类联合生成修正_v1',['acid_block_segment_repair'])]:
        arc=np.load(base/folder/'候选谱.npz');index=pd.read_csv(base/folder/'候选谱索引.csv')
        np.testing.assert_array_equal(arc['features'],a['features'])
        for method in methods:datasets[method]=(arc['spectra'],index[index.method.eq(method)])
    paths=[Path(__file__),cp,xp,yp,prior/'候选与响应.npz',prior/'逐源对照.csv',
        ROOT/'文档/03_第三问/A题_新增建议核对与补充评价协议_20261028.md']
    for folder in ['有界对照_v2','条件边缘生成_v1','酸类联合生成修正_v1']:
        paths.extend([base/folder/'候选谱.npz',base/folder/'候选谱索引.csv'])
    paths.extend(base/'原量表与迁移_v1/折内模型'/f'{r}.joblib' for r in rows.run.unique())
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    sensory=[];joint=[];masks=[];locked=[]
    threshold=cfg['score_change_threshold']
    with threadpool_limits(limits=1):
        for run,group in rows.groupby('run'):
            pack=joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib');g=pack['generator']
            tr,va=pack['train_beer'],pack['valid_beer'];assert not set(tr)&set(va)
            train=x.loc[tr];train_tripel=train[train.tasting_category_fine.eq('Tripel')].index
            centroid=y.loc[train_tripel,ts].mean().to_numpy(float);assert np.isfinite(centroid).all()
            for r in group.itertuples():
                i=int(r.row);before=np.clip(a['origin_predictions'][i],0,6);after=np.clip(a['raw_predictions'][i],0,6)
                assert before.shape==(6,50)
                for feature in cfg['aggregate_features']:
                    j=fs.index(feature);change=float(a['spectra'][i,j]-a['origins'][i,j])
                    locked.append(dict(row=i,run=run,beer=r.beer,variant=r.variant,feature=feature,coordinate_change=change))
                    assert change==0
                for k,model in enumerate(a['models'].tolist()):
                    for j,target in enumerate(ts):
                        delta=float(after[k,j]-before[k,j]);farther=float(abs(after[k,j]-centroid[j])-abs(before[k,j]-centroid[j]))
                        role='designated_defect' if target in cfg['designated_defects'] else (
                            'appreciation' if target==cfg['appreciation_target'] else 'other_intensity')
                        sensory.append(dict(row=i,run=run,beer=r.beer,variant=r.variant,model=model,target=target,
                            role=role,aroma_flavour=target.startswith(('A_','F_')),before=float(before[k,j]),after=float(after[k,j]),
                            change=delta,training_tripel_mean=float(centroid[j]),target_distance_change=farther,
                            decrease_ge_1point=delta<=-threshold,increase_ge_1point=delta>=threshold,
                            farther_from_target_ge_1point=farther>=threshold,
                            is_measured_response=False))
            for style in ['Tripel','Kriek','Lambic']:
                raw_valid=x.loc[va];real=raw_valid[raw_valid.tasting_category_fine.eq(style)][fs].to_numpy(float)
                B=g['scaler'].transform(g['imputer'].transform(real));assert len(B)>=2
                train_style=train[train.tasting_category_fine.eq(style)][fs].to_numpy(float)
                U=g['scaler'].transform(g['imputer'].transform(train_style))
                dd=pdist(U,'sqeuclidean');positive=dd[dd>1e-24];band=float(np.median(positive)) if len(positive) else 1.
                generated={}
                common=(np.std(B,axis=0)>1e-12)&(np.std(g['u'],axis=0)>1e-12)
                for method,(spectra,index) in datasets.items():
                    selected=index[index.run.eq(run)&index['style'].eq(style)]
                    assert len(selected)==100
                    A=g['scaler'].transform(spectra[selected.row.to_numpy(int)])
                    generated[method]=A;common&=(np.std(A,axis=0)>1e-12)
                assert common.sum()>=2
                mask_names=np.array(fs)[common].tolist()
                masks.append(dict(run=run,style=style,n_real=len(B),n_training_style=len(U),
                    common_features=int(common.sum()),feature_names=json.dumps(mask_names,ensure_ascii=False),squared_bandwidth=band))
                Sreal=covariance(B);refnorm=float(np.linalg.norm(Sreal,'fro'));assert refnorm>0
                Rreal=np.corrcoef(B[:,common],rowvar=False)
                for method,A in generated.items():
                    R=np.corrcoef(A[:,common],rowvar=False);p=common.sum()
                    joint.append(dict(run=run,style=style,method=method,n_real=len(B),n_generated=len(A),
                        covariance_relative_frobenius=float(np.linalg.norm(covariance(A)-Sreal,'fro')/refnorm),
                        pearson_correlation_offdiag_rms=float(np.linalg.norm(R-Rreal,'fro')/np.sqrt(p*(p-1))),
                        rbf_mmd2_unbiased=mmd_u(A,B,band),common_features=int(p),squared_bandwidth=band))
            print(run,'感官变化和联合结构诊断完成',flush=True)
    frame=pd.DataFrame(sensory);jframe=pd.DataFrame(joint);assert len(frame)==26400 and len(jframe)==90
    intensity=frame[frame.role.eq('other_intensity')]
    summary=intensity.groupby(['variant','model']).agg(
        intensity_items=('target','size'),source_units=('row','nunique'),
        decreases_ge_1=('decrease_ge_1point','sum'),increases_ge_1=('increase_ge_1point','sum'),
        farther_ge_1=('farther_from_target_ge_1point','sum'),max_abs_change=('change',lambda v:abs(v).max())).reset_index()
    summary['decrease_fraction']=summary.decreases_ge_1/summary.intensity_items
    summary['farther_fraction']=summary.farther_ge_1/summary.intensity_items
    units=intensity.groupby(['variant','model','row']).agg(any_decrease=('decrease_ge_1point','any'),
        any_increase=('increase_ge_1point','any'),any_farther=('farther_from_target_ge_1point','any')).reset_index()
    unit_summary=units.groupby(['variant','model'])[['any_decrease','any_increase','any_farther']].sum().reset_index()
    summary=summary.merge(unit_summary,on=['variant','model'],validate='one_to_one')
    appreciation=frame[frame.role.eq('appreciation')].groupby(['variant','model']).agg(
        units=('row','size'),decrease_ge_1=('decrease_ge_1point','sum'),mean_change=('change','mean'),
        minimum_change=('change','min'),maximum_change=('change','max')).reset_index()
    af=frame[frame.aroma_flavour].groupby(['variant','model']).agg(items=('target','size'),
        decrease_ge_1=('decrease_ge_1point','sum'),increase_ge_1=('increase_ge_1point','sum'),
        farther_ge_1=('farther_from_target_ge_1point','sum')).reset_index()
    js=jframe.groupby(['style','method'])[['covariance_relative_frobenius','pearson_correlation_offdiag_rms','rbf_mmd2_unbiased']].mean().reset_index()
    out.mkdir(parents=True)
    for name,table in [('全部感官逐项变化.csv',frame),('其余44强度指标汇总.csv',summary),('整体评价变化.csv',appreciation),
        ('30个芳香风味描述变化.csv',af),('聚合坐标实际变化.csv',pd.DataFrame(locked)),('联合结构逐折.csv',jframe),
        ('联合结构汇总.csv',js),('共同坐标与训练带宽.csv',pd.DataFrame(masks))]:write_csv(table,out/name)
    assert hashes=={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    dump_json(out/'运行核验.json',dict(passed=True,config=cfg,inputs=hashes,git_baseline=git_head(),
        prediction_models_retrained=False,candidates_changed=False,physical_evidence_added=False,
        score_decline_is_not_automatically_quality_decline=True,mmd_negative_estimates_not_clipped=True,
        artifacts={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))
    print(summary[summary.model.eq('PLS10')].to_string(index=False));print(appreciation[appreciation.model.eq('PLS10')].to_string(index=False))
    print(js.to_string(index=False))


if __name__=='__main__':main()
