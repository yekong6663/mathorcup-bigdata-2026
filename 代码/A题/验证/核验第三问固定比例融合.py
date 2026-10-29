"""独立复算融合选样、投影及边缘距离，并核对汇总。"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'结果/A题/03_生成迁移'
OUT=BASE/'固定比例融合对照_v1'

def main():
    frames=pd.read_csv(OUT/'逐折逐重复指标.csv')
    choices=pd.read_csv(OUT/'融合抽样索引.csv')
    summary=pd.read_csv(OUT/'风格汇总.csv')
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    sources={}
    for name,folder,method in [('bounded','有界对照_v2','bounded_quantile'),('conditional','条件边缘生成_v1','style_empirical_copula')]:
        p=BASE/folder; z=np.load(p/'候选谱.npz'); ix=pd.read_csv(p/'候选谱索引.csv')
        sources[name]=(z['spectra'],ix[ix.method.eq(method)])
    z=np.load(BASE/'有界对照_v2/候选谱.npz'); features=z['features'].tolist(); P=z['projections']
    count=0
    with threadpool_limits(limits=1):
      for (run,style,rep),part in choices.groupby(['run','style','repeat']):
        pack=joblib.load(BASE/'原量表与迁移_v1/折内模型'/f'{run}.joblib');g=pack['generator']
        assert not set(pack['train_beer'])&set(pack['valid_beer'])
        chunks=[]
        for name in ('bounded','conditional'):
            selected=part.loc[part.source.eq(name),'sample'].to_numpy(int)
            assert len(selected)==len(set(selected))==50 and ((selected>=0)&(selected<100)).all()
            arr,ix=sources[name]; sub=ix[ix.run.eq(run)&ix['style'].eq(style)].set_index('sample')
            chunks.append(arr[sub.loc[selected,'row'].to_numpy(int)])
        A=g['scaler'].transform(np.vstack(chunks))
        valid=x.loc[pack['valid_beer']]; real=valid[valid.tasting_category_fine.eq(style)][features].to_numpy(float)
        B=g['scaler'].transform(g['imputer'].transform(real))
        u,v=A@P,B@P
        proj=np.mean([wasserstein_distance(u[:,j],v[:,j]) for j in range(P.shape[1])])
        margin=np.mean([wasserstein_distance(A[:,j],B[:,j]) for j in range(len(features))])
        row=frames[frames.run.eq(run)&frames['style'].eq(style)&frames['repeat'].eq(rep)&frames.method.eq('mix_50_50_raw')]
        assert len(row)==1
        np.testing.assert_allclose([proj,margin],row[['projection_wasserstein','marginal_wasserstein']].to_numpy()[0],rtol=1e-11,atol=1e-11)
        count+=1
    assert count==90
    for row in summary.itertuples():
        group=frames[frames['style'].eq(row.style)&frames.method.eq(row.method)]
        for col in ['projection_wasserstein','marginal_wasserstein','common_pair_spearman_mae','covariance_relative_frobenius','calibrated_candidate_reject_rate']:
            assert abs(group[col].mean()-getattr(row,col))<1e-12
    (OUT/'独立核验.json').write_text(json.dumps({'passed':True,'mixtures_checked':count,'selection_per_source':50,'metrics_independently_recomputed':['projection_wasserstein','marginal_wasserstein'],'six_fold_summary_checked':True,'external_validation':False,'physical_validation':False},ensure_ascii=False,indent=2),encoding='utf8')
    print('90组融合的选样与两项距离独立复算通过。')

if __name__=='__main__':main()
