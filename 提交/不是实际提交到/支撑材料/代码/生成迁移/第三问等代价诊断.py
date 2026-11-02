"""对已选 QP 方向回缩至旧路径扰动预算；不利用留出目标选择。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv
from 评分预测.基线流程 import TrainingQuantileClipper


def main():
    cfg=json.loads((ROOT/'代码/A题/配置/第三问延续创新.json').read_text(encoding='utf8'))
    out,base=ROOT/cfg['output_dir'],ROOT/cfg['baseline_dir']
    assert json.loads((out/'独立核验.json').read_text(encoding='utf8'))['passed']
    tab=pd.read_csv(out/'选择明细.csv',dtype={'source_beer':str})
    ar=np.load(out/'候选谱与预测.npz');oldar=np.load(base/'迁移谱与画像.npz')
    old=pd.read_csv(base/'迁移候选路径.csv',dtype={'source_beer':str})
    checks=pd.read_csv(base/'缺陷逐项检查.csv')
    data=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    features,targets=ar['features'].tolist(),ar['targets'].tolist();p=len(features)
    dp=[targets.index(t) for t in cfg['predicted_defects']]
    rows=[];spectra=[];predictions=[]
    with threadpool_limits(limits=1):
        for run,rr in tab.groupby('run'):
            b=joblib.load(base/'折内模型'/f'{run}.joblib');g=b['generator'];det=b['detector']
            pred=joblib.load(base/'预测器'/f'{run}.joblib')
            vv=data.loc[b['valid_beer']];tt=vv[vv.tasting_category_fine.eq('Tripel')]
            target=g['scaler'].transform(g['imputer'].transform(tt[features].to_numpy(float))) if len(tt) else None
            for q in rr[rr.method.eq('qp_sensory')].itertuples():
                ref=rr[rr.source_beer.eq(q.source_beer)&rr.method.eq('locked_path')&rr.cost_weight.eq(q.cost_weight)].iloc[0]
                x0=oldar['source_spectra'][q.source_row];xq=ar['spectra'][q.selected_row]
                u0=g['scaler'].transform(x0[None])[0];uq=g['scaler'].transform(xq[None])[0]
                t=min(1.,np.sqrt(ref.C/q.C)) if q.C>0 else 0.
                c=x0+t*(xq-x0);u=g['scaler'].transform(c[None])[0]
                z=g['pca'].transform(u[None])[0]-g['centers']['Tripel']
                z0=g['pca'].transform(u0[None])[0]-g['centers']['Tripel'];inv=np.linalg.inv(g['covariance'])
                D=float(z@inv@z/len(z));D0=float(z0@inv@z0/len(z));C=float(np.mean((u-u0)**2))
                f=np.clip(pred.predict(c[None])[0],0,6);f0=np.clip(pred.predict(x0[None])[0],0,6)
                # 独立公式复核回缩、预算与原量表预测，阈值和支持域逐点重算。
                assert np.max(np.abs(u-u0-t*(uq-u0)))<1e-10
                assert C<=ref.C+1e-10
                assert np.all(f[dp]-f0[dp]<=1e-7)
                filled=det['imputer'].transform(c[None]);s=det['scaler'].transform(filled)
                support=float(np.log1p(cdist(s,det['reference']).min()/np.sqrt(p))+
                              ((filled<det['minimum']-1e-10)|(filled>det['maximum']+1e-10)).mean())
                origin=old[(old.run==run)&old.source_row.eq(q.source_row)&old.step.eq(0)].iloc[0]
                dc=checks[checks.row.eq(origin.row)&checks.applicable];fail=0
                for v in dc.itertuples():
                    fail+=max(10**c[features.index(v.feature)]/v.threshold-1,0)>v.source_excess+1e-7
                assert fail==0
                nn=float(cdist(u[None],target).min()/np.sqrt(p)) if target is not None else np.nan
                rows.append(dict(row=len(rows),run=run,scope=q.scope,source_beer=q.source_beer,source_row=q.source_row,
                                 cost_weight=q.cost_weight,qp_row=q.selected_row,baseline_row=ref.selected_row,shrink=t,
                                 D=D,C=C,distance_reduction=1-D/D0,baseline_distance_reduction=ref.distance_reduction,
                                 distance_reduction_gain=1-D/D0-ref.distance_reduction,baseline_C=ref.C,
                                 support_pass=support<=det['threshold'],known_threshold_failures=int(fail),
                                 five_prediction_pass=bool((f[dp]-f0[dp]<=1e-7).all()),max_prediction_increase=float((f[dp]-f0[dp]).max()),
                                 heldout_nn=nn,baseline_heldout_nn=ref.target_heldout_nn_distance))
                spectra.append(c);predictions.append(f)
    df=pd.DataFrame(rows)
    write_csv(df,out/'等代价逐源对照.csv')
    summary=df.groupby(['scope','cost_weight']).agg(n=('row','size'),distance_reduction=('distance_reduction','mean'),
              baseline_distance_reduction=('baseline_distance_reduction','mean'),gain=('distance_reduction_gain','mean'),
              positive_gains=('distance_reduction_gain',lambda s:int((s>1e-10).sum())),cost=('C','mean'),
              support_pass=('support_pass','sum'),five_prediction_pass=('five_prediction_pass','sum'),
              heldout_nn=('heldout_nn','mean'),baseline_nn=('baseline_heldout_nn','mean')).reset_index()
    write_csv(summary,out/'等代价汇总.csv')
    np.savez_compressed(out/'等代价谱与预测.npz',spectra=np.array(spectra),predictions=np.array(predictions))
    dump_json(out/'等代价核验.json',dict(passed=True,n=len(df),all_support_pass=bool(df.support_pass.all()),
              all_five_prediction_pass=bool(df.five_prediction_pass.all()),known_threshold_failures=int(df.known_threshold_failures.sum()),
              max_budget_excess=float((df.C-df.baseline_C).max()),
              script_sha256=sha256(Path(__file__)),inputs={p.name:sha256(p) for p in [out/'独立核验.json',out/'选择明细.csv',out/'候选谱与预测.npz']},
              artifacts={p.name:sha256(p) for p in [out/'等代价逐源对照.csv',out/'等代价汇总.csv',out/'等代价谱与预测.npz']}))
    print(summary.to_string(index=False))


if __name__=='__main__':main()
