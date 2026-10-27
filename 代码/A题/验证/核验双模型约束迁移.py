"""独立重算双模型迁移：逐坐标预测探针、几何、预算、支持域和物理证据。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from scipy.spatial.distance import cdist
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv
from 评分预测.基线流程 import make_model


def main():
    out=ROOT/'结果/A题/03_生成迁移/双模型约束_v1';log=json.loads((out/'运行记录.json').read_text(encoding='utf8'));cfg=log['config'];base=ROOT/cfg['baseline_dir']
    for f,h in log['inputs'].items():assert sha256(ROOT/f)==h,f
    for f,h in log['artifacts'].items():assert sha256(out/f)==h,f
    with np.load(out/'候选谱与双模型预测.npz') as z:a={k:z[k] for k in z.files}
    rows=pd.read_csv(out/'逐源同预算对照.csv',dtype={'source_beer':str});grid=pd.read_csv(out/'训练侧步长筛选.csv',dtype={'source_beer':str})
    sol=pd.read_csv(out/'求解器记录.csv');physical=pd.read_csv(out/'逐源物理条件账本.csv',dtype={'source_beer':str})
    paths=pd.read_csv(base/'迁移候选路径.csv',dtype={'source_beer':str});checks=pd.read_csv(base/'缺陷逐项检查.csv')
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer');y=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',dtype={'beer':str}).set_index('beer')
    features=a['features'].tolist();targets=a['targets'].tolist();dp=[targets.index(t) for t in cfg['predicted_defects']];p=len(features)
    oc=json.loads((ROOT/'代码/A题/配置/第三问原量表与迁移.json').read_text(encoding='utf8'));locks=[features.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']]
    primary=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始量表_v1/附件样本45维连续评分.csv',nrows=0).columns.drop('beer').tolist()
    primary_pos=[targets.index(t) for t in primary];assert len(primary_pos)==45
    valid=pd.read_csv(out/'评估器真实留出误差.csv');errs=[];gaps=[]
    with threadpool_limits(limits=1):
        for run,rr in rows.groupby('run'):
            b=joblib.load(base/'折内模型'/f'{run}.joblib');g=b['generator'];det=b['detector'];models=[joblib.load(base/'预测器'/f'{run}.joblib')]
            assert not set(b['train_beer'])&set(b['valid_beer'])
            for name,spec in [('Ridge1000',cfg['ridge_constraint']),('Ridge100_diagnostic',cfg['ridge_diagnostic'])]:
                m=joblib.load(out/'预测器'/f'{run}_{name}.joblib');models.append(m)
                ref=make_model(spec).fit(x.loc[b['train_beer'],features].to_numpy(float),y.loc[b['train_beer'],targets].to_numpy(float))
                assert np.allclose(m.predict(a['spectra'][rr.row]),ref.predict(a['spectra'][rr.row]),atol=1e-10)
            if b['valid_beer']:
                for name,m in zip(a['models'],models):
                    pred=np.clip(m.predict(x.loc[b['valid_beer'],features].to_numpy(float)),0,6)
                    truth=y.loc[b['valid_beer'],targets].to_numpy(float)
                    mae=np.abs(pred[:,primary_pos]-truth[:,primary_pos]).mean()
                    item=valid[valid.run.eq(run)&valid.model.eq(name)].iloc[0]
                    assert np.isclose(mae,item.mae_45,atol=1e-12) and item.n==len(b['valid_beer'])
            P=g['pca'].components_;mu=g['centers']['Tripel'];inv=np.linalg.inv(g['covariance'])
            for source,sr in rr.groupby('source_row'):
                beer=sr.source_beer.iloc[0];indices=sr.row.to_numpy(int);xx=a['spectra'][indices];x0=a['origins'][indices[0]]
                assert np.allclose(x0,g['imputer'].transform(x.loc[[beer],features].to_numpy(float))[0])
                if run!='full':assert beer in b['valid_beer'] and beer not in b['train_beer']
                u=g['scaler'].transform(xx);u0=g['scaler'].transform(x0[None])[0];v=u-u0
                z=(u-g['pca'].mean_)@P.T-mu;z0=P@(u0-g['pca'].mean_)-mu
                D=np.einsum('ij,jk,ik->i',z,inv,z)/len(mu);D0=float(z0@inv@z0/len(mu));C=np.mean(v*v,axis=1)
                assert np.allclose(D,sr.D,atol=1e-10) and np.allclose(C,sr.C,atol=1e-12)
                assert np.all(C<=sr.budget+1e-7) and np.allclose(1-D/D0,sr.distance_reduction)
                assert np.max(abs(xx[:,locks]-x0[locks]))<1e-10
                filled=det['imputer'].transform(xx);scaled=det['scaler'].transform(filled)
                score=np.log1p(cdist(scaled,det['reference']).min(axis=1)/np.sqrt(p))+((filled<det['minimum']-1e-10)|(filled>det['maximum']+1e-10)).mean(axis=1)
                assert np.allclose(score,sr.support_score) and np.array_equal(score<=det['threshold'],sr.support_pass)
                fp=[];f0=[]
                for k,(name,m) in enumerate(zip(a['models'],models)):
                    f=m.predict(xx);basepred=m.predict(x0[None])[0];fp.append(f);f0.append(basepred)
                    assert np.allclose(f,a['raw_predictions'][indices,k],atol=1e-10)
                    assert np.allclose(basepred,a['origin_raw_predictions'][indices,k],atol=1e-10)
                    delta=np.clip(f,0,6)-np.clip(basepred,0,6)
                    assert np.array_equal((delta[:,dp]<=1e-7).all(axis=1),sr[name+'_five_pass'])
                    assert np.allclose(delta[:,dp].max(axis=1),sr[name+'_max_increase'],atol=1e-12)
                # 独立重建共同截断区域，不调用生产affine_cell。
                lower=np.minimum(g['u'].min(axis=0),u0);upper=np.maximum(g['u'].max(axis=0),u0)
                for m in models[:2]:
                    L=m['clipper'].lower_bounds_[:p];U=m['clipper'].upper_bounds_[:p]
                    lo=np.where(x0<L,-np.inf,np.where(x0>U,U,L));hi=np.where(x0>U,np.inf,np.where(x0<L,L,U))
                    lower=np.maximum(lower,(lo-g['scaler'].mean_)/g['scaler'].scale_);upper=np.minimum(upper,(hi-g['scaler'].mean_)/g['scaler'].scale_)
                lower[locks]=upper[locks]=u0[locks];free=np.flatnonzero(upper-lower>1e-12)
                probe=np.tile(u0,(len(free),1));steps=[]
                for i,j in enumerate(free):
                    right,left=upper[j]-u0[j],u0[j]-lower[j]
                    step=min(.01,right/2) if right>=left else -min(.01,left/2);assert abs(step)>1e-12;probe[i,j]+=step;steps.append(step)
                B=[(m.predict(g['scaler'].inverse_transform(probe))-f0[k]).T/np.array(steps) for k,m in enumerate(models[:2])]
                for r in sr[sr.method.isin(['pls_same_region_budget','dual_same_region_budget'])].itertuples():
                    j=list(sr.row).index(r.row);d=v[j,free]
                    assert np.all(u[j]>=lower-1e-9) and np.all(u[j]<=upper+1e-9)
                    err=max(abs(fp[k][j]-f0[k]-B[k]@d).max() for k in range(2));assert err<1e-8;errs.append(err)
                    A=B[0][dp] if r.method.startswith('pls_') else np.vstack([bb[dp] for bb in B])
                    assert np.max(A@d)<1e-7
                    pool=grid[grid.run.eq(run)&grid.source_beer.eq(beer)&grid.method.eq(r.method)&grid.eligible].copy()
                    if len(pool):
                        chosen=pool.assign(J=pool.D+pool.C).sort_values(['J','step']).iloc[0]
                        assert r.step==chosen.step and np.isclose(r.D,chosen.D)
                    else:assert r.step==0
                    if r.step>0:
                        # 非负拉格朗日乘子给出凸二次目标的有效对偶下界。
                        vv=d/r.step;lb=lower[free]-u0[free];ub=upper[free]-u0[free];n=len(free)
                        Q=P[:,free].T@inv@P[:,free]/len(mu)+np.eye(n)/p;lin=(2*P.T@inv@z0/len(mu))[free]
                        Ai=np.vstack([A,-np.eye(n),np.eye(n)]);bi=np.r_[np.zeros(len(A)),-lb,ub]
                        active=np.flatnonzero(bi-Ai@vv<1e-5);H=Ai[active].T;budget_active=abs(vv@vv/p-r.budget)<1e-5
                        if budget_active:H=np.column_stack([H,2*vv/p])
                        mult=nnls(H,-lin-2*Q@vv,maxiter=10000)[0] if H.shape[1] else np.array([])
                        lm=mult[:-1] if budget_active else mult;eta=mult[-1] if budget_active else 0.
                        ll=lin+Ai[active].T@lm;qq=Q+eta*np.eye(n)/p
                        lowerbound=D0-lm@bi[active]-eta*r.budget-.25*ll@np.linalg.solve(qq,ll)
                        primal=D0+lin@vv+vv@Q@vv;gap=max(0.,float(primal-lowerbound));assert gap<1e-4,(run,beer,gap)
                        gaps.append(dict(run=run,beer=beer,method=r.method,duality_gap_upper_bound=gap))
                origin=paths[paths.run.eq(run)&paths.source_beer.eq(beer)&paths.method.eq('locked_path')&paths.step.eq(0)].iloc[0]
                cc=checks[checks.row.eq(origin.row)&checks.applicable];fail=np.zeros(len(xx),int)
                for k in cc.itertuples():fail+=np.maximum(10**xx[:,features.index(k.feature)]/k.threshold-1,0)>k.source_excess+1e-7
                assert np.array_equal(fail,sr.known_threshold_failures)
                for d,field in zip(cfg['predicted_defects'],['DMS','X4VG','X2.3.butanedione','X.E..2.nonenal','']):
                    item=physical[physical.run.eq(run)&physical.source_beer.eq(beer)&physical.defect.eq(d)].iloc[0]
                    known=cc[cc.feature.eq(field)]
                    status='conditional_threshold_nonworsening' if len(known)==2 and known.nonworsening.all() else 'information_insufficient'
                    assert item.status==status and item.verified_threshold_scenarios==len(known)
                    assert item.missing_source==bool(field and pd.isna(x.loc[beer,field]))
    assert len(rows)==132 and len(sol)==66 and sol.accepted.all() and len(physical)==165
    held=rows[rows.scope.eq('heldout')];dual=held[held.method.eq('dual_same_region_budget')];old=held[held.method.eq('previous_pls_equal_cost')]
    assert old.PLS_five_pass.sum()==22 and old.Ridge1000_five_pass.sum()==3
    assert len(dual)==22 and dual.source_beer.nunique()==11 and dual.both_constraint_models_pass.all() and dual.nonzero_move.all()
    assert not rows.implementable_recipe.any() and not physical.physical_complete.any()
    write_csv(pd.DataFrame(gaps),out/'凸优化对偶差距核验.csv')
    dump_json(out/'独立核验.json',dict(passed=True,candidates=132,solver_cases=66,heldout_units=22,unique_heldout_beers=11,
        max_affine_probe_error=max(errs),max_dual_gap_upper_bound=max(t['duality_gap_upper_bound'] for t in gaps),
        heldout_dual_model_pass=int(dual.both_constraint_models_pass.sum()),heldout_third_model_pass=int(dual.Ridge100_diagnostic_five_pass.sum()),
        physical_feasibility_verified=False,validation_scope='internal_reoptimization_not_independent_experiment',
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in [Path(__file__),out/'运行记录.json']},
        artifacts={p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='独立核验.json'}))
    print('双模型约束独立核验通过；第三预测器和完整物理约束仍未闭合。')


if __name__=='__main__':main()
