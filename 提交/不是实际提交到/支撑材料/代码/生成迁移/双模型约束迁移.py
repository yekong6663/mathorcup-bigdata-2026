"""同源代价预算下的PLS/Ridge联合预测约束；不将模型通过等同物理验证。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv
from 评分预测.基线流程 import make_model
from 生成迁移.第三问延续创新 import affine_cell
from 生成迁移.有界生成对照 import support_scores
CP=ROOT/'代码/A题/配置/第三问双模型约束.json'


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cfg=json.loads(CP.read_text(encoding='utf8'));out=ROOT/cfg['output_dir'];base=ROOT/cfg['baseline_dir'];old=ROOT/cfg['old_comparison_dir']
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);(out/'预测器').mkdir()
    sources=[CP,Path(__file__),ROOT/'代码/A题/生成迁移/第三问延续创新.py',ROOT/'代码/A题/评分预测/基线流程.py',
             ROOT/'代码/A题/生成迁移/有界生成对照.py',ROOT/'代码/A题/配置/第三问原量表与迁移.json',
             ROOT/'赛题/A题/附件/1.csv',ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',
             old/'等代价逐源对照.csv',old/'等代价谱与预测.npz',base/'迁移谱与画像.npz',base/'缺陷逐项检查.csv',base/'迁移候选路径.csv',
             ROOT/'结果/A题/01_感官评分/原始量表_v1/附件样本45维连续评分.csv']
    sources+=sorted((base/'折内模型').glob('*.joblib'))+sorted((base/'预测器').glob('*.joblib'))
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in sources}
    a=np.load(base/'迁移谱与画像.npz');features=a['features'].tolist();targets=a['targets'].tolist();dp=[targets.index(t) for t in cfg['predicted_defects']]
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    y=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',dtype={'beer':str}).set_index('beer')
    oc=json.loads((ROOT/'代码/A题/配置/第三问原量表与迁移.json').read_text(encoding='utf8'))
    locked=[features.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']]
    primary=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始量表_v1/附件样本45维连续评分.csv',nrows=0).columns.drop('beer').tolist()
    primary_pos=[targets.index(t) for t in primary];assert len(primary_pos)==45
    reference=pd.read_csv(old/'等代价逐源对照.csv',dtype={'source_beer':str});reference=reference[reference.cost_weight.eq(1)]
    prior=np.load(old/'等代价谱与预测.npz');paths=pd.read_csv(base/'迁移候选路径.csv',dtype={'source_beer':str});checks=pd.read_csv(base/'缺陷逐项检查.csv')
    rows=[];spectra=[];origins=[];rawpred=[];origpred=[];logs=[];physical=[];valid=[];grid=[]
    tol=cfg['solver']['tolerance'];names=['PLS','Ridge1000','Ridge100_diagnostic']
    with threadpool_limits(limits=1):
        for run,rr in reference.groupby('run',sort=True):
            bundle=joblib.load(base/'折内模型'/f'{run}.joblib');g=bundle['generator'];det=bundle['detector'];train=bundle['train_beer'];va=bundle['valid_beer']
            assert not set(train)&set(va)
            models=[joblib.load(base/'预测器'/f'{run}.joblib')]
            for name,spec in [('Ridge1000',cfg['ridge_constraint']),('Ridge100_diagnostic',cfg['ridge_diagnostic'])]:
                model=make_model(spec).fit(x.loc[train,features].to_numpy(float),y.loc[train,targets].to_numpy(float));models.append(model);joblib.dump(model,out/'预测器'/f'{run}_{name}.joblib')
            if va:
                for name,model in zip(names,models):
                    pp=np.clip(model.predict(x.loc[va,features].to_numpy(float)),0,6);yy=y.loc[va,targets].to_numpy(float)
                    valid.append(dict(run=run,model=name,mae_45=float(np.abs(pp[:,primary_pos]-yy[:,primary_pos]).mean()),n=len(va)))
            P=g['pca'].components_;mu=g['centers'][oc['target_style']];inv=np.linalg.inv(g['covariance']);p=len(features)
            for r in rr.itertuples():
                x0=a['source_spectra'][r.source_row];u0,lp,hp,Bp=affine_cell(models[0],g,x0,locked);_,lr,hr,Br=affine_cell(models[1],g,x0,locked)
                low=np.maximum(lp,lr);high=np.minimum(hp,hr);free=np.flatnonzero(high-low>1e-12)
                z0=g['pca'].transform(u0[None])[0]-mu;D0=float(z0@inv@z0/len(mu));budget=float(r.baseline_C)
                f0=np.array([m.predict(x0[None])[0] for m in models]);As=[Bp[dp],Br[dp]]
                first=paths[paths.run.eq(run)&paths.source_beer.eq(r.source_beer)&paths.method.eq('locked_path')&paths.step.eq(0)].iloc[0]
                dc=checks[checks.row.eq(first.row)]

                def assess(c,method,step=1.,sid=-1):
                    u=g['scaler'].transform(c[None])[0];delta=u-u0;z=g['pca'].transform(u[None])[0]-mu
                    D=float(z@inv@z/len(mu));C=float(np.mean(delta**2));pred=np.array([m.predict(c[None])[0] for m in models]);diff=np.clip(pred,0,6)-np.clip(f0,0,6)
                    score=float(support_scores(det,c[None])[0]);fail=0
                    for k in dc[dc.applicable].itertuples():fail+=max(10**c[features.index(k.feature)]/k.threshold-1,0)>k.source_excess+tol
                    row=dict(run=run,scope=r.scope,source_beer=r.source_beer,source_row=r.source_row,method=method,step=step,solver_id=sid,
                        D=D,C=C,budget=budget,budget_pass=C<=budget+tol,distance_reduction=1-D/D0,
                        nonzero_move=C>1e-12,support_score=score,support_pass=score<=det['threshold'],known_threshold_failures=int(fail),
                        locked_max_change=float(abs(c[locked]-x0[locked]).max()),source_missing_features=int(first.source_missing_features),
                        physical_status='information_insufficient',implementable_recipe=False)
                    for i,name in enumerate(names):row[name+'_five_pass']=bool((diff[i,dp]<=tol).all());row[name+'_max_increase']=float(diff[i,dp].max())
                    row['both_constraint_models_pass']=row['PLS_five_pass'] and row['Ridge1000_five_pass']
                    row['affine_error']=float(max(abs(pred[0]-f0[0]-Bp@delta).max(),abs(pred[1]-f0[1]-Br@delta).max()))
                    return row,pred

                candidates=[('source_zero',x0,0.,-1),('previous_pls_equal_cost',prior['spectra'][r.row],1.,-1)]
                for method,AA in [('pls_same_region_budget',As[0]),('dual_same_region_budget',np.vstack(As))]:
                    Q=(P.T@inv@P/len(mu))[np.ix_(free,free)]+np.eye(len(free))/p;linear=(2*P.T@inv@z0/len(mu))[free];A=AA[:,free]
                    fun=lambda v:float(D0+linear@v+v@Q@v)
                    jac=lambda v:linear+2*Q@v
                    con=[{'type':'ineq','fun':lambda v:-A@v,'jac':lambda v:-A},
                         {'type':'ineq','fun':lambda v:budget-float(v@v/p),'jac':lambda v:-2*v/p}]
                    result=minimize(fun,np.zeros(len(free)),jac=jac,bounds=list(zip(low[free]-u0[free],high[free]-u0[free])),constraints=con,
                        method='SLSQP',options={k:cfg['solver'][k] for k in ['ftol','maxiter']})
                    delta=np.zeros(p);delta[free]=result.x
                    violation=max(0.,float((low-u0-delta).max()),float((u0+delta-high).max()),float((AA@delta).max()),float(delta@delta/p-budget))
                    accepted=bool(result.success and np.isfinite(delta).all() and violation<=tol)
                    sid=len(logs);logs.append(dict(solver_id=sid,run=run,source_beer=r.source_beer,method=method,success=bool(result.success),accepted=accepted,
                        max_violation=violation,iterations=int(result.nit),message=str(result.message),free_dimensions=len(free),objective_origin=D0,objective_solution=float(result.fun)))
                    trials=[]
                    for step in (cfg['steps'] if accepted else [0.]):
                        c=g['scaler'].inverse_transform((u0+step*delta)[None])[0] if step else x0.copy();c[locked]=x0[locked]
                        row,_=assess(c,method,step,sid)
                        eligible=bool(row['support_pass'] and row['budget_pass'] and not row['known_threshold_failures'] and row['PLS_five_pass'] and (method!='dual_same_region_budget' or row['Ridge1000_five_pass']))
                        grid.append(dict(**row,eligible=eligible));
                        if eligible:trials.append((row['D']+row['C'],step,c))
                    chosen=min(trials,key=lambda z:(z[0],z[1])) if trials else (D0,0.,x0.copy())
                    candidates.append((method,chosen[2],chosen[1],sid))
                for method,c,step,sid in candidates:
                    row,pred=assess(c,method,step,sid);row['row']=len(rows);rows.append(row);spectra.append(c);origins.append(x0);rawpred.append(pred);origpred.append(f0)
                for d,field in zip(cfg['predicted_defects'],['DMS','X4VG','X2.3.butanedione','X.E..2.nonenal','']):
                    sub=dc[dc.feature.eq(field)];known=sub[sub.applicable]
                    physical.append(dict(run=run,scope=r.scope,source_beer=r.source_beer,defect=d,field=field,
                        status='conditional_threshold_nonworsening' if len(known)==2 and known.nonworsening.all() else 'information_insufficient',
                        verified_threshold_scenarios=len(known),thresholds=';'.join(str(v) for v in known.threshold),
                        locked_coordinate=bool(field in oc['defect_fields']),missing_source=bool(field and pd.isna(x.loc[r.source_beer,field])),
                        physical_complete=False,required_evidence='同批源样与候选实测浓度、单位、基质适用阈值及盲法复核；陈旧酒花需先确定可测指标'))
            print(run,'双模型约束求解完成',flush=True)
    table=pd.DataFrame(rows);write_csv(table,out/'逐源同预算对照.csv');write_csv(pd.DataFrame(logs),out/'求解器记录.csv');write_csv(pd.DataFrame(grid),out/'训练侧步长筛选.csv')
    write_csv(pd.DataFrame(physical),out/'逐源物理条件账本.csv');write_csv(pd.DataFrame(valid),out/'评估器真实留出误差.csv')
    np.savez_compressed(out/'候选谱与双模型预测.npz',spectra=spectra,origins=origins,raw_predictions=rawpred,origin_raw_predictions=origpred,features=features,targets=targets,models=names)
    summary=table.groupby(['scope','method']).agg(n=('row','size'),distance_reduction=('distance_reduction','mean'),cost=('C','mean'),
        nonzero=('nonzero_move','sum'),PLS_pass=('PLS_five_pass','sum'),Ridge1000_pass=('Ridge1000_five_pass','sum'),Ridge100_pass=('Ridge100_diagnostic_five_pass','sum'),both_pass=('both_constraint_models_pass','sum'),
        support_pass=('support_pass','sum'),known_fail=('known_threshold_failures','sum')).reset_index();write_csv(summary,out/'方法汇总.csv')
    full=table[table.scope.eq('full_display')&table.method.eq('dual_same_region_budget')]
    spec=pd.DataFrame(np.array(spectra)[full.row],columns=features);spec.insert(0,'beer',full.source_beer.to_numpy());spec.insert(1,'status','statistical_candidate_not_implementable_recipe');write_csv(spec,out/'11款双模型约束统计候选.csv')
    assert hashes=={p.relative_to(ROOT).as_posix():sha256(p) for p in sources}
    dump_json(out/'运行记录.json',dict(config=cfg,inputs=hashes,physical_feasibility_verified=False,
        ridge1000_is_now_optimization_constraint_not_independent_validation=True,
        artifacts={p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file()}))
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':main()
