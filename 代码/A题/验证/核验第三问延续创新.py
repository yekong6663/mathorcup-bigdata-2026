"""直接重算预测、几何、约束和选择，并以线性规划核对凸 QP 最优性差距。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv
from 评分预测.基线流程 import TrainingQuantileClipper


def main():
    cfg=json.loads((ROOT/'代码/A题/配置/第三问延续创新.json').read_text(encoding='utf8'))
    out,base=ROOT/cfg['output_dir'],ROOT/cfg['baseline_dir']
    manifest=json.loads((out/'运行记录.json').read_text(encoding='utf8'))
    for path,h in manifest['source_hashes'].items(): assert sha256(ROOT/path)==h,path
    for path,h in manifest['artifacts'].items(): assert sha256(out/path)==h,path
    arr=np.load(out/'候选谱与预测.npz'); oldarr=np.load(base/'迁移谱与画像.npz')
    rows=pd.read_csv(out/'全部候选.csv',dtype={'source_beer':str})
    sel=pd.read_csv(out/'候选选择.csv',dtype={'source_beer':str})
    sol=pd.read_csv(out/'求解器记录.csv',dtype={'source_beer':str})
    old=pd.read_csv(base/'迁移候选路径.csv',dtype={'source_beer':str})
    checks=pd.read_csv(base/'缺陷逐项检查.csv')
    data=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    oc=json.loads((ROOT/'代码/A题/配置/第三问原量表与迁移.json').read_text(encoding='utf8'))
    features,targets=arr['features'].tolist(),arr['targets'].tolist();p=len(features)
    locks=[features.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']]
    defects=[targets.index(t) for t in cfg['predicted_defects']]
    residuals=[]; optimality=[]
    tol=1e-7
    with threadpool_limits(limits=1):
        for run,rr in rows.groupby('run'):
            b=joblib.load(base/'折内模型'/f'{run}.joblib');g=b['generator'];det=b['detector']
            predictor=joblib.load(base/'预测器'/f'{run}.joblib')
            assert not(set(b['train_beer'])&set(b['valid_beer']))
            P=g['pca'].components_;inv=np.linalg.inv(g['covariance']);mu=g['centers']['Tripel']
            vv=data.loc[b['valid_beer']];tv=vv[vv.tasting_category_fine.eq('Tripel')]
            tu=g['scaler'].transform(g['imputer'].transform(tv[features].to_numpy(float))) if len(tv) else None
            for source,sr in rr.groupby('source_row'):
                beer=sr.source_beer.iloc[0]
                assert data.loc[beer,'tasting_category_fine']=='Pils/Lager'
                if run!='full':assert beer in b['valid_beer'] and beer not in b['train_beer']
                x0=oldarr['source_spectra'][source];u0=g['scaler'].transform(x0[None])[0]
                assert np.allclose(x0,g['imputer'].transform(data.loc[[beer],features].to_numpy(float))[0],atol=1e-12)
                f0=predictor.predict(x0[None])[0];r0=P@(u0-g['pca'].mean_)-mu
                d0=r0@inv@r0/len(mu)
                indices=sr.row.to_numpy(int);c=arr['spectra'][indices]
                u=g['scaler'].transform(c);z=(u-g['pca'].mean_)@P.T-mu
                D=np.einsum('ij,jk,ik->i',z,inv,z)/len(mu);C=((u-u0)**2).mean(axis=1)
                f=predictor.predict(c);pc=np.clip(f,0,6);pdiff=pc-np.clip(f0,0,6)
                # 独立重写支持得分，不调用生产 support_scores。
                filled=det['imputer'].transform(c);scaled=det['scaler'].transform(filled)
                score=np.log1p(cdist(scaled,det['reference']).min(axis=1)/np.sqrt(p))
                score+=((filled<det['minimum']-1e-10)|(filled>det['maximum']+1e-10)).mean(axis=1)
                err=max(float(np.max(np.abs(D-sr.D))),float(np.max(np.abs(C-sr.C))),
                        float(np.max(np.abs(pc-arr['predictions'][indices]))),
                        float(np.max(np.abs(pdiff-arr['prediction_deltas'][indices]))),
                        float(np.max(np.abs(score-sr.support_score))))
                assert err<1e-9,(run,beer,err)
                assert np.array_equal(score<=det['threshold'],sr.support_pass)
                assert np.array_equal((pdiff[:,defects]<=tol).all(axis=1),sr.five_prediction_pass)
                assert np.max(np.abs(1-D/d0-sr.distance_reduction))<1e-10
                if tu is not None:
                    assert np.max(np.abs(cdist(u,tu).min(axis=1)/np.sqrt(p)-sr.target_heldout_nn_distance))<1e-9
                origin=old[(old.run==run)&(old.source_row==source)&(old.step==0)].iloc[0]
                dc=checks[checks.row.eq(origin.row)&checks.applicable]
                fails=np.zeros(len(c),int);cap={}
                for v in dc.itertuples():
                    j=features.index(v.feature)
                    fails+=np.maximum(10**c[:,j]/v.threshold-1,0)>v.source_excess+tol
                    bound=max(x0[j],np.log10(v.threshold));cap[j]=min(cap.get(j,np.inf),bound)
                assert np.array_equal(fails,sr.known_threshold_failures)
                for row,xx in zip(sr.itertuples(),c):
                    frozen=[j for j in locks if row.method!='adaptive_cap' or j not in cap]
                    assert np.max(np.abs(xx[frozen]-x0[frozen]))<1e-10
                    if row.method=='adaptive_cap':assert all(xx[j]<=bound+1e-10 for j,bound in cap.items())
                    if row.method=='locked_path':
                        oldrow=old[(old.run==run)&old.source_row.eq(source)&old.method.eq('locked_path')&old.step.eq(row.step)].iloc[0]
                        assert np.array_equal(xx,oldarr['spectra'][int(oldrow.row)])
                    elif row.method=='adaptive_cap':
                        direction=P.T@(mu-g['centers']['Pils/Lager'])
                        expected_u=np.clip(u0+row.step*direction,g['u'].min(axis=0),g['u'].max(axis=0))
                        expected=g['scaler'].inverse_transform(expected_u[None])[0] if row.step else x0.copy()
                        expected[frozen]=x0[frozen]
                        for j,bound in cap.items():expected[j]=min(expected[j],bound)
                        assert np.max(np.abs(xx-expected))<1e-10
                    else:
                        intended=u0+row.step*arr['solver_deltas'][row.solver_id]
                        assert np.max(np.abs(g['scaler'].transform(xx[None])[0]-intended))<1e-10
                # 以逐坐标预测探针构造仿射系数，不读取 PLS coef_。
                L,U=predictor['clipper'].lower_bounds_[:p],predictor['clipper'].upper_bounds_[:p]
                lower=np.minimum(g['u'].min(axis=0),u0);upper=np.maximum(g['u'].max(axis=0),u0)
                a=np.full(p,-np.inf);h=np.full(p,np.inf)
                inside=(x0>=L)&(x0<=U);a[inside]=L[inside];h[inside]=U[inside]
                h[x0<L]=L[x0<L];a[x0>U]=U[x0>U]
                lower=np.maximum(lower,(a-g['scaler'].mean_)/g['scaler'].scale_)
                upper=np.minimum(upper,(h-g['scaler'].mean_)/g['scaler'].scale_)
                lower[locks]=upper[locks]=u0[locks]
                free=np.flatnonzero(upper-lower>1e-12)
                probes=np.tile(u0,(len(free),1));step=[]
                for i,j in enumerate(free):
                    right,left=upper[j]-u0[j],u0[j]-lower[j]
                    s=min(.01,right/2) if right>=left else -min(.01,left/2)
                    assert abs(s)>1e-12
                    probes[i,j]+=s;step.append(s)
                fp=predictor.predict(g['scaler'].inverse_transform(probes))
                B=(fp-f0).T/np.array(step)[None,:]
                for q in sol[(sol.run==run)&(sol.source_row==source)].itertuples():
                    delta=arr['solver_deltas'][q.solver_id];A=B[defects]
                    bounds=list(zip(lower[free]-u0[free],upper[free]-u0[free]))
                    Q=P[:,free].T@inv@P[:,free]/len(mu)+q.cost_weight*np.eye(len(free))/p
                    linear=(2*P.T@inv@r0/len(mu))[free];v=delta[free]
                    gradient=linear+2*Q@v
                    lp=linprog(gradient,A_ub=A if q.method=='qp_sensory' else None,
                               b_ub=np.zeros(len(defects)) if q.method=='qp_sensory' else None,
                               bounds=bounds,method='highs')
                    assert lp.success
                    gap=max(0.,float(gradient@v-lp.fun))
                    selected=sr[sr.solver_id.eq(q.solver_id)]
                    ii=selected.row.to_numpy(int)
                    ud=g['scaler'].transform(arr['spectra'][ii])-u0
                    affine_error=float(np.max(np.abs(predictor.predict(arr['spectra'][ii])-f0-ud[:,free]@B.T)))
                    assert affine_error<1e-8
                    if q.accepted:
                        assert np.all(delta>=lower-u0-tol) and np.all(delta<=upper-u0+tol)
                        if q.method=='qp_sensory':assert (A@v<=tol).all()
                        assert gap<1e-4,(q.solver_id,gap)
                    optimality.append(dict(solver_id=q.solver_id,run=run,source_beer=beer,method=q.method,
                                           cost_weight=q.cost_weight,accepted=q.accepted,convex_objective_gap_upper_bound=gap,
                                           probe_affine_max_error=affine_error))
                residuals.append(dict(run=run,source_beer=beer,max_recalculation_error=err))
    for s in sel.itertuples():
        pool=rows[(rows.run==s.run)&(rows.source_beer==s.source_beer)&(rows.method==s.method)]
        if s.method.startswith('qp_'):pool=pool[pool.cost_weight_context.eq(s.cost_weight)]
        pool=pool[pool.support_pass & pool.known_threshold_failures.eq(0)]
        if s.method=='qp_sensory':pool=pool[pool.five_prediction_pass]
        pool=pool.assign(J=pool.D+s.cost_weight*pool.C).sort_values(['J','step'])
        assert s.selected_row==(int(pool.iloc[0].row) if len(pool) else -1)
    assert len(sel)==396 and len(sol)==198 and len(residuals)==33
    write_csv(pd.DataFrame(optimality),out/'凸优化独立核验.csv')
    write_csv(pd.DataFrame(residuals),out/'数据与指标独立核验.csv')
    dump_json(out/'独立核验.json',dict(passed=True,candidates=len(rows),selection_cases=len(sel),solver_cases=len(sol),
              heldout_units=22,unique_heldout_beers=11,full_display_units=11,
              max_recalculation_error=max(r['max_recalculation_error'] for r in residuals),
              max_affine_probe_error=max(r['probe_affine_max_error'] for r in optimality),
              max_convex_objective_gap_upper_bound=max(r['convex_objective_gap_upper_bound'] for r in optimality),
              qp_gap_tolerance=1e-4,physical_feasibility_verified=False,
              verifier_sha256=sha256(Path(__file__)),manifest_sha256=sha256(out/'运行记录.json')))
    print((out/'独立核验.json').read_text(encoding='utf8'))


if __name__=='__main__':main()
