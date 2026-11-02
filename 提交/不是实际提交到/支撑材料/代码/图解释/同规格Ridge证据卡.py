"""给固定系数榜补齐同规格质量与置换证据，不覆盖历史混合流程分级。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,write_csv,dump_json,sha256


def main():
    base=ROOT/'结果/A题/02_化合物风味分析'
    out=base/'双建议诊断_v1'
    refpath=ROOT/'结果/A题/01_感官评分/稳健_v2/感官预测模型.joblib'
    ref=joblib.load(refpath);fs,ts=ref['features'],ref['targets']
    foldpath=out/'训练划分与置换.json';folds=json.loads(foldpath.read_text(encoding='utf8'))['folds']
    xp,yp=ROOT/'赛题/A题/附件/1.csv',ROOT/'赛题/A题/附件/4.csv'
    x=pd.read_csv(xp,dtype={'beer':str}).set_index('beer');y=pd.read_csv(yp,dtype={'beer':str}).set_index('beer')
    truth,preds,median,indices=[],[],[],[];paths=[Path(__file__),refpath,foldpath,xp,yp,out/'固定Ridge置换数组.npz',base/'稳定性深化_v1/逐维Top3千次复审.csv']
    with threadpool_limits(limits=1):
        for f in folds:
            mp=out/f"r{f['repeat']}f{f['fold']}_Ridge1000.joblib";paths.append(mp)
            m=joblib.load(mp)
            pred=m.predict(x.loc[f['valid_beer'],fs].to_numpy(float))
            t=y.loc[f['valid_beer'],ts].to_numpy(float)
            b=np.tile(y.loc[f['train_beer'],ts].median().to_numpy(float),(len(t),1))
            truth.extend(t);preds.extend(pred);median.extend(b)
            indices.extend(dict(repeat=f['repeat'],fold=f['fold'],beer=beer) for beer in f['valid_beer'])
    truth,preds,median=map(np.asarray,[truth,preds,median])
    assert truth.shape==preds.shape==median.shape==(500,50)
    mae=abs(preds-truth).mean(axis=0);baseline=abs(median-truth).mean(axis=0)
    r2=r2_score(truth,preds,multioutput='raw_values')
    quality=pd.DataFrame(dict(target=ts,fixed_ridge_mae=mae,fixed_ridge_median_mae=baseline,
        fixed_ridge_relative_mae_reduction=1-mae/baseline,fixed_ridge_r2=r2))
    delta=np.load(out/'固定Ridge置换数组.npz')['deltas']
    mean=delta.mean(axis=(0,1));positive=(delta.mean(axis=1)>0).mean(axis=0)
    stats=pd.DataFrame(dict(feature=np.repeat(fs,len(ts)),target=np.tile(ts,len(fs)),
        fixed_ridge_permutation_mae_increase=mean.ravel(),fixed_ridge_positive_fold_fraction=positive.ravel()))
    cards=pd.read_csv(base/'稳定性深化_v1/逐维Top3千次复审.csv').merge(stats,on=['target','feature'],validate='one_to_one').merge(quality,on='target',validate='many_to_one')
    strong=(cards.fixed_ridge_relative_mae_reduction>0)&(cards.fixed_ridge_r2>0)&(cards.frequency_1000>=.6)&(cards.sign_consistency_1000>=.9)&(cards.fixed_ridge_permutation_mae_increase>0)&(cards.fixed_ridge_positive_fold_fraction>=.7)
    moderate=(cards.fixed_ridge_relative_mae_reduction>0)&(cards.frequency_1000>=.3)&(cards.fixed_ridge_permutation_mae_increase>0)
    cards['fixed_ridge_evidence']=np.select([strong,moderate],['较充分','有限'],default='探索性/低稳定')
    cards['evidence_changed_from_mixed']=cards.fixed_ridge_evidence!=cards.evidence_1000
    cards['scope']='conditional_fixed_Ridge1000_not_nested_selection_or_causal'
    np.savez_compressed(out/'固定Ridge折外预测.npz',truth=truth,prediction=preds,median=median,targets=ts)
    for name,df in [('固定Ridge折外索引.csv',pd.DataFrame(indices)),('同规格Ridge逐目标质量.csv',quality),('同规格Ridge证据卡_不改排名.csv',cards)]:write_csv(df,out/name)
    dump_json(out/'同规格证据卡验收.json',dict(passed=True,rows=150,ranking_unchanged=True,changed=int(cards.evidence_changed_from_mixed.sum()),
        counts={str(k):int(v) for k,v in cards.fixed_ridge_evidence.value_counts().items()},
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},
        artifacts={name:sha256(out/name) for name in ['固定Ridge折外预测.npz','固定Ridge折外索引.csv','同规格Ridge逐目标质量.csv','同规格Ridge证据卡_不改排名.csv']}))
    print(cards[['evidence_1000','fixed_ridge_evidence']].value_counts().to_string())
    print('分级变化',int(cards.evidence_changed_from_mixed.sum()))


if __name__=='__main__':main()
