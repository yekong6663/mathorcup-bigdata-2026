"""直接预测复算固定Ridge置换；独立核对共同距离、逻辑界与尾部诊断。"""
from pathlib import Path
import sys
import json
import ast
import numpy as np
import pandas as pd
import joblib
from scipy.spatial.distance import cosine
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,dump_json,sha256


def load_record(folder,name):
    record=json.loads((folder/name).read_text(encoding='utf8'))
    assert record['passed']
    for rel,h in record['inputs'].items():assert sha256(ROOT/rel)==h,rel
    for rel,h in record['artifacts'].items():assert sha256(folder/rel)==h,rel
    return record


def main():
    q2=ROOT/'结果/A题/02_化合物风味分析/双建议诊断_v1'
    q3=ROOT/'结果/A题/03_生成迁移/共同评价与识别界_v1'
    q1=ROOT/'结果/A题/01_感官评分/尾部区分诊断_v1'
    records=[load_record(q2,'验收.json'),load_record(q2,'同规格证据卡验收.json'),load_record(q3,'验收.json'),load_record(q1,'验收.json')]
    for path in [ROOT/'代码/A题/图解释/双建议排序与替代诊断.py',ROOT/'代码/A题/图解释/同规格Ridge证据卡.py',ROOT/'代码/A题/验证/迁移共同口径与条件识别界.py',ROOT/'代码/A题/评分预测/尾部区分能力诊断.py']:ast.parse(path.read_text(encoding='utf8'))
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    yz=pd.read_csv(ROOT/'赛题/A题/附件/4.csv',dtype={'beer':str}).set_index('beer')
    lookup=json.loads((q2/'训练划分与置换.json').read_text(encoding='utf8'))
    arrays=np.load(q2/'固定Ridge置换数组.npz');delta=arrays['deltas']
    fs=records[0]['inputs']
    ref=joblib.load(ROOT/'结果/A题/01_感官评分/稳健_v2/感官预测模型.joblib');features,targets=ref['features'],ref['targets']
    direct_count=0;maxerror=0
    with threadpool_limits(limits=1):
        for i,f in enumerate(lookup['folds']):
            m=joblib.load(q2/f"r{f['repeat']}f{f['fold']}_Ridge1000.joblib")
            xx=x.loc[f['valid_beer'],features].to_numpy(float);yy=yz.loc[f['valid_beer'],targets].to_numpy(float)
            base=abs(m.predict(xx)-yy).mean(axis=0)
            # 每折每字段直接重走全部pipeline；独立于生产代码的线性快捷路径。
            perm=np.asarray(lookup['permutations'][i*5]['indices'])
            for j in range(len(features)):
                modified=xx.copy();modified[:,j]=xx[perm,j]
                direct=abs(m.predict(modified)-yy).mean(axis=0)-base
                error=float(abs(direct-delta[i,0,j]).max());maxerror=max(error,maxerror)
                assert error<1e-10;direct_count+=1
        predictions=np.load(q2/'固定Ridge折外预测.npz');quality=pd.read_csv(q2/'同规格Ridge逐目标质量.csv').set_index('target').loc[targets]
        np.testing.assert_allclose(quality.fixed_ridge_mae,abs(predictions['prediction']-predictions['truth']).mean(axis=0),atol=1e-14)
        np.testing.assert_allclose(quality.fixed_ridge_r2,r2_score(predictions['truth'],predictions['prediction'],multioutput='raw_values'),atol=1e-14)
        cards=pd.read_csv(q2/'同规格Ridge证据卡_不改排名.csv')
        old=pd.read_csv(ROOT/'结果/A题/02_化合物风味分析/稳定性深化_v1/逐维Top3千次复审.csv')
        assert cards[['target','feature','rank']].equals(old[['target','feature','rank']])
        # 用集合循环复核部分组Jaccard，区别于生产的指示矩阵乘法。
        boot=np.load(ROOT/'结果/A题/02_化合物风味分析/稳定性深化_v1/千次重采样记录.npz')['top3_indices']
        nodes=pd.read_csv(ROOT/'结果/A题/02_化合物风味分析/关联_v1/节点身份与化学来源.csv').set_index('feature').loc[features]
        gc=nodes.redundancy_group.to_numpy(int)
        for k in [0,17,49]:
            sets=[set(gc[indices]) for indices in boot[:80,k]]
            brute=np.mean([len(a&b)/len(a|b) for i,a in enumerate(sets) for b in sets[i+1:]])
            mask=np.array([[g in s for g in np.unique(gc)] for s in sets],dtype=np.int16)
            inter=mask@mask.T;size=mask.sum(axis=1);tri=np.triu_indices(80,1)
            assert abs(brute-(inter/(size[:,None]+size[None,:]-inter))[tri].mean())<1e-14
        frame=pd.read_csv(q3/'两版逐源共同评价.csv',dtype={'beer':str})
        a=np.load(ROOT/'结果/A题/03_生成迁移/连续Ridge约束_v2/候选与预测.npz')
        b=np.load(ROOT/'结果/A题/03_生成迁移/跨结构局部约束_v1/候选.npz')
        oi=pd.read_csv(ROOT/'结果/A题/03_生成迁移/连续Ridge约束_v2/逐源对照.csv',dtype={'source_beer':str}).query("method=='continuous_ridge' and scope=='heldout'")
        ni=pd.read_csv(ROOT/'结果/A题/03_生成迁移/跨结构局部约束_v1/逐源对照.csv',dtype={'beer':str}).query("scope=='heldout'")
        distance_checks=0
        for run,part in frame.groupby('run'):
            pack=joblib.load(ROOT/f'结果/A题/03_生成迁移/原量表与迁移_v1/折内模型/{run}.joblib');g=pack['generator']
            train=x.loc[pack['train_beer']];valid=x.loc[pack['valid_beer']];hu=g['scaler'].transform(g['imputer'].transform(valid[valid.tasting_category_fine.eq('Tripel')][features].to_numpy(float)))
            tu=g['scaler'].transform(g['imputer'].transform(train[features].to_numpy(float)))
            direction=tu[train.tasting_category_fine.eq('Tripel')].mean(axis=0)-tu[train.tasting_category_fine.eq('Pils/Lager')].mean(axis=0)
            for r in part.itertuples():
                if r.version=='continuous':
                    index=int(oi[oi.run.eq(run)&oi.source_beer.eq(r.beer)].row.item());origin,candidate=a['origins'][index],a['spectra'][index]
                else:
                    index=int(ni[ni.run.eq(run)&ni.beer.eq(r.beer)].row.item());origin,candidate=b['origins'][index],b['spectra'][index]
                u0,u=g['scaler'].transform(np.array([origin,candidate]))
                assert abs(1-cosine(u-u0,direction)-r.cosine_full231)<1e-12
                for label,project in [('full231',lambda xx:xx),('latent5',g['pca'].transform)]:
                    nearest=NearestNeighbors(n_neighbors=1).fit(project(hu));before,after=nearest.kneighbors(project(np.array([u0,u])))[0].ravel()
                    assert abs(before-getattr(r,label+'_before'))<1e-10 and abs(after-getattr(r,label+'_after'))<1e-10;distance_checks+=2
    bounds=json.loads((q3/'物理条件识别界.json').read_text(encoding='utf8'))
    assert bounds['conditional_nonworsening']+bounds['unknown']==110 and bounds['worsening_max']==44
    qbase=ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1';q=np.load(qbase/'折外预测.npz');ix=pd.read_csv(qbase/'折外索引.csv')
    strata=pd.read_csv(q1/'逐真实等级连续偏差.csv')
    for r in strata.itertuples():
        ids=ix.index[ix.model.eq(r.model)&ix.scenario.eq('clean')]
        truth=q['truth'][ids][:,q['primary']];pred=q['prediction'][ids][:,q['primary']];mask=(truth+.5).astype(int)==r.grade
        assert mask.sum()==r.n and abs((pred-truth)[mask].mean()-r.continuous_bias)<1e-12
    out=ROOT/'结果/A题/00_审查修正/双建议推进_v1';out.mkdir(parents=True,exist_ok=True)
    dump_json(out/'独立核验.json',dict(passed=True,fixed_ridge_direct_feature_permutations=direct_count,max_permutation_error=maxerror,
        common_distance_checks=distance_checks,primary_ranking_unchanged=True,
        conditional_bound_not_complete_physical_verification=True,
        source_records=[{name:sha256(folder/name)} for folder,name in [(q2,'验收.json'),(q2,'同规格证据卡验收.json'),(q3,'验收.json'),(q1,'验收.json')]],
        code_sha256=sha256(Path(__file__))))
    print('同规格2310次直接置换、两版留出距离、证据榜不变、物理逻辑界及尾部偏差独立核验通过。')


if __name__=='__main__':main()
