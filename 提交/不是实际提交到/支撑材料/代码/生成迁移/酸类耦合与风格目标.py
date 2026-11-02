"""冻结响应模型下增加酸类经验耦合；固定两种风格目标，不按诊断选点。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import joblib
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv,git_head
from 生成迁移.第三问延续创新 import affine_cell
from 生成迁移.连续Ridge约束迁移 import local_map,certify
from 生成迁移.有界生成对照 import support_scores


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cp=ROOT/'代码/A题/配置/第三问酸类耦合与风格目标.json'
    cfg=json.loads(cp.read_text(encoding='utf-8'));out=ROOT/cfg['output_dir']
    if out.exists():
        raise FileExistsError(out)
    base=ROOT/'结果/A题/03_生成迁移';prior=ROOT/cfg['baseline_dir']
    xp=ROOT/'赛题/A题/附件/1.csv';proxy=ROOT/cfg['proxy_fit']
    proto=ROOT/'文档/03_第三问/A题_酸类耦合与风格目标对照协议_20261028.md'
    rows_old=pd.read_csv(prior/'逐源对照.csv',dtype={'source_beer':str}).query("scope=='heldout' and method=='continuous_ridge'")
    assert len(rows_old)==22 and rows_old.source_beer.nunique()==11
    x=pd.read_csv(xp,dtype={'beer':str}).set_index('beer')
    a=np.load(prior/'候选与预测.npz');fs=a['features'].tolist();ts=a['targets'].tolist()
    ocp=ROOT/'代码/A题/配置/第三问原量表与迁移.json';oc=json.loads(ocp.read_text(encoding='utf-8'))
    locks=[fs.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']]
    defects=['dms','X4vg','diacetyl','t2n','stale_hops'];dp=[ts.index(t) for t in defects]
    acid_j=fs.index(cfg['acid_aggregate']);acid_comp=[fs.index(f) for f in cfg['acid_features']]
    fits=pd.read_csv(proxy);systems=joblib.load(prior/'Ridge谱分解.joblib')
    paths=[Path(__file__),cp,xp,proxy,proto,ocp,prior/'候选与预测.npz',prior/'逐源对照.csv',prior/'Ridge谱分解.joblib',
        ROOT/'代码/A题/生成迁移/第三问延续创新.py',ROOT/'代码/A题/生成迁移/连续Ridge约束迁移.py',
        ROOT/'代码/A题/生成迁移/有界生成对照.py',ROOT/'代码/A题/评分预测/基线流程.py']
    for run in sorted(rows_old.run.unique()):
        paths.append(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib')
        paths.extend(prior/'模型'/f'{run}_{name}.joblib' for name in
            ['PLS10_constraint','Ridge1000_in_range','PLS8_diagnostic','ExtraTrees_diagnostic'])
        paths.extend(base/'跨结构局部约束_v1'/f'{run}_{name}.joblib' for name in ['PLS6','RandomForest'])
        paths.extend(base/'风格判别与改动谱_v1/模型'/f'{run}_C{C:g}.joblib' for C in [.1,1.,10.])
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    out.mkdir(parents=True)
    records,spectra,origins,predictions,before_predictions,logs,certificates,styles,responses,step_log=[],[],[],[],[],[],[],[],[],[]
    tol=cfg['solver']['tolerance'];p=len(fs)
    model_names=['PLS10','Ridge1000','PLS8','ExtraTrees','PLS6','RandomForest']
    with threadpool_limits(limits=1):
        for run, block in rows_old.groupby('run'):
            pack=joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib');g=pack['generator']
            assert not set(pack['train_beer'])&set(pack['valid_beer'])
            models=[joblib.load(prior/'模型'/f'{run}_{n}.joblib') for n in
                    ['PLS10_constraint','Ridge1000_in_range','PLS8_diagnostic','ExtraTrees_diagnostic']]
            models += [joblib.load(base/'跨结构局部约束_v1'/f'{run}_{n}.joblib') for n in ['PLS6','RandomForest']]
            judges={C:joblib.load(base/'风格判别与改动谱_v1/模型'/f'{run}_C{C:g}.joblib')['model'] for C in [.1,1.,10.]}
            fit=fits[fits.run.eq(run)&fits['aggregate'].eq(cfg['acid_aggregate'])].iloc[0]
            np.testing.assert_allclose([fit.target_center,fit.target_scale],[g['scaler'].mean_[acid_j],g['scaler'].scale_[acid_j]],atol=1e-12,rtol=0)
            grad=np.zeros(p);grad[acid_j]=1.;grad[acid_comp]=-fit.slope/np.sqrt(len(acid_comp))
            def acid(u):
                return float(u[acid_j]-fit.intercept-fit.slope*u[acid_comp].sum()/np.sqrt(len(acid_comp)))
            train=x.loc[pack['train_beer']];binary=train[train.tasting_category_fine.isin(['Pils/Lager','Tripel'])]
            U=g['scaler'].transform(g['imputer'].transform(binary[fs].to_numpy(float)))
            direction=U[binary.tasting_category_fine.eq('Tripel')].mean(axis=0)-U[binary.tasting_category_fine.eq('Pils/Lager')].mean(axis=0)
            direction[locks]=0.;direction/=np.linalg.norm(direction)
            valid=x.loc[pack['valid_beer']];valid=valid[valid.tasting_category_fine.eq('Tripel')]
            vtarget=g['scaler'].transform(g['imputer'].transform(valid[fs].to_numpy(float)))
            P=g['pca'].components_;inv=np.linalg.inv(g['covariance']);mu=g['centers']['Tripel']
            lam,V,H=[systems[run][k] for k in ['lam','V','H']]
            for r in block.itertuples():
                x0=a['origins'][int(r.row)];u0,lo,hi,Bp=affine_cell(models[0],g,x0,locks)
                _,lr,hr,Br=affine_cell(models[1],g,x0,locks);lo=np.maximum(lo,lr);hi=np.minimum(hi,hr)
                free=np.flatnonzero(hi-lo>1e-12);T=local_map(models[1],g,x0)
                z0=P@(u0-g['pca'].mean_)-mu;D0=float(z0@inv@z0/len(mu));e0=acid(u0)
                q=(P.T@inv@P/len(mu)+np.eye(p)/p)[np.ix_(free,free)]
                linear=(2*P.T@inv@z0/len(mu))[free]
                def BA(alpha):
                    return (V@(H/(lam[:,None]+alpha))).T@T
                np.testing.assert_allclose(BA(1000),Br,atol=1e-8,rtol=0)
                f0=np.array([m.predict(x0[None])[0] for m in models])
                variants=[('frozen_baseline',0.,a['spectra'][int(r.row)],False)]
                for eta in cfg['style_reward_weights']:
                    name=f'acid_eta{eta:g}';alphas=list(np.geomspace(cfg['alpha_min'],cfg['alpha_max'],cfg['initial_alpha_count']))
                    ll=linear-eta*direction[free]/np.sqrt(p);delta=np.zeros(p);ok=False
                    for round_id in range(cfg['max_cut_rounds']):
                        A=np.vstack([Bp[dp]]+[BA(alpha)[dp] for alpha in alphas])[:,free]
                        acid_g=grad[free]
                        cons=[{'type':'ineq','fun':lambda v:-A@v,'jac':lambda v:-A},
                              {'type':'ineq','fun':lambda v:r.budget-v@v/p,'jac':lambda v:-2*v/p},
                              {'type':'ineq','fun':lambda v:abs(e0)-e0-acid_g@v,'jac':lambda v:-acid_g},
                              {'type':'ineq','fun':lambda v:abs(e0)+e0+acid_g@v,'jac':lambda v:acid_g}]
                        res=minimize(lambda v:float(D0+ll@v+v@q@v),np.zeros(len(free)),jac=lambda v:ll+2*q@v,
                            bounds=list(zip(lo[free]-u0[free],hi[free]-u0[free])),constraints=cons,method='SLSQP',
                            options={k:cfg['solver'][k] for k in ['ftol','maxiter']})
                        delta[:]=0.;delta[free]=res.x
                        violation=max(0.,float((A@res.x).max()),float(delta@delta/p-r.budget),
                            abs(e0+grad@delta)-abs(e0),float((lo-u0-delta).max()),float((u0+delta-hi).max()))
                        feasible=bool(res.success and np.isfinite(delta).all() and violation<=tol)
                        ok,leaves,cuts,status=certify(lam,(V.T@T@delta)[:,None]*H[:,dp],cfg['alpha_min'],cfg['alpha_max'],
                            cfg['certificate_tolerance'],cfg['certificate_max_depth']) if feasible else (False,[],[],'solver_rejected')
                        logs.append(dict(run=run,beer=r.source_beer,variant=name,round=round_id,success=bool(res.success),
                            accepted=feasible,certificate_pass=ok,status=status,violation=violation,iterations=int(res.nit),
                            alpha_nodes=json.dumps(alphas),added_alpha=json.dumps(cuts)))
                        if ok or not cuts:
                            break
                        alphas=sorted(set(alphas+cuts))
                    choices=[]
                    for step in (cfg['steps'] if ok else [0.]):
                        c=g['scaler'].inverse_transform((u0+step*delta)[None])[0] if step else x0.copy();c[locks]=x0[locks]
                        u=g['scaler'].transform(c[None])[0];d=u-u0;z=P@(u-g['pca'].mean_)-mu
                        D=float(z@inv@z/len(mu));cost=float(d@d/p);support=float(support_scores(pack['detector'],c[None])[0])
                        eligible=bool(cost<=r.budget+tol and support<=pack['detector']['threshold'] and abs(acid(u))<=abs(e0)+tol)
                        J=D+cost-eta*direction@d/np.sqrt(p)
                        step_log.append(dict(run=run,beer=r.source_beer,variant=name,step=step,objective=J,D=D,cost=cost,eligible=eligible))
                        if eligible:
                            choices.append((J,step,c))
                    chosen=min(choices,key=lambda row:(row[0],row[1])) if choices else (D0,0.,x0.copy())
                    variants.append((name,eta,chosen[2],not ok))
                for name,eta,c,fallback in variants:
                    u=g['scaler'].transform(c[None])[0];d=u-u0;z=P@(u-g['pca'].mean_)-mu
                    D=float(z@inv@z/len(mu));cost=float(d@d/p);e1=acid(u)
                    cert,leaves,cuts,status=certify(lam,(V.T@T@d)[:,None]*H[:,dp],cfg['alpha_min'],cfg['alpha_max'],
                        cfg['certificate_tolerance'],cfg['certificate_max_depth'])
                    fp=np.array([m.predict(c[None])[0] for m in models]);change=np.clip(fp,0,6)-np.clip(f0,0,6)
                    row=dict(run=run,beer=r.source_beer,variant=name,eta=eta,row=len(records),baseline_row=int(r.row),
                        budget=r.budget,cost=cost,D=D,D0=D0,distance_reduction=1-D/D0,nonzero=cost>1e-12,
                        acid_before=e0,acid_after=e1,acid_abs_change=abs(e1)-abs(e0),acid_nonincrease=abs(e1)<=abs(e0)+tol,
                        continuous_certificate_pass=cert,certificate_status=status,fallback=fallback,
                        support_pass=bool(support_scores(pack['detector'],c[None])[0]<=pack['detector']['threshold']),
                        locked_max_change=float(abs(c[locks]-x0[locks]).max()),
                        full_neighbor_reduction=1-float(cdist(u[None],vtarget).min()/cdist(u0[None],vtarget).min()),
                        physical_verified=False,automatic_replacement=False)
                    for k,model_name in enumerate(model_names):
                        row[model_name+'_pass']=bool((change[k,dp]<=tol).all())
                        for j,target in zip(dp,defects):
                            responses.append(dict(row=len(records),run=run,beer=r.source_beer,variant=name,model=model_name,
                                target=target,before=float(f0[k,j]),after=float(fp[k,j]),clipped_change=float(change[k,j])))
                    row['diagnostic_joint']=row['PLS8_pass'] and row['ExtraTrees_pass']
                    row['design_pass']=cert and row['PLS10_pass'] and row['support_pass'] and cost<=r.budget+tol and row['locked_max_change']==0
                    for C,judge in judges.items():
                        score0,score=judge.predict_proba(np.array([u0,u]))[:,1]
                        styles.append(dict(row=len(records),run=run,beer=r.source_beer,variant=name,C=C,
                            source_score=float(score0),score=float(score),score_change=float(score-score0)))
                    for leaf in leaves:
                        certificates.append(dict(row=len(records),**leaf))
                    records.append(row);spectra.append(c);origins.append(x0);predictions.append(fp);before_predictions.append(f0)
                print(run,r.source_beer,'酸类耦合与固定风格目标完成',flush=True)
    tab=pd.DataFrame(records)
    assert len(tab)==66
    tables={'逐源对照.csv':tab,'求解日志.csv':pd.DataFrame(logs),'连续区间证书.csv':pd.DataFrame(certificates),
        '风格判别逐项.csv':pd.DataFrame(styles),'逐项响应.csv':pd.DataFrame(responses),'步长筛选.csv':pd.DataFrame(step_log)}
    summary=tab.groupby('variant').agg(units=('row','size'),unique_beers=('beer','nunique'),nonzero=('nonzero','sum'),
        design_pass=('design_pass','sum'),acid_nonincrease=('acid_nonincrease','sum'),
        acid_abs_change_mean=('acid_abs_change','mean'),distance_reduction_mean=('distance_reduction','mean'),
        full_neighbor_reduction_mean=('full_neighbor_reduction','mean'),cost_mean=('cost','mean'),
        diagnostic_joint=('diagnostic_joint','sum'),PLS8_pass=('PLS8_pass','sum'),ExtraTrees_pass=('ExtraTrees_pass','sum'),
        PLS6_pass=('PLS6_pass','sum'),RandomForest_pass=('RandomForest_pass','sum')).reset_index()
    tables['方法汇总.csv']=summary
    style_summary=pd.DataFrame(styles).groupby(['variant','C']).agg(score_mean=('score','mean'),
        score_change_mean=('score_change','mean'),improved=('score_change',lambda s:int((s>1e-12).sum()))).reset_index()
    tables['风格判别汇总.csv']=style_summary
    for name,table in tables.items():
        write_csv(table,out/name)
    np.savez_compressed(out/'候选与响应.npz',features=fs,targets=ts,models=model_names,
        spectra=spectra,origins=origins,raw_predictions=predictions,origin_predictions=before_predictions)
    assert hashes=={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    dump_json(out/'运行记录.json',dict(passed=True,config=cfg,inputs=hashes,git_baseline=git_head(),
        response_models_retrained=False,classifier_used_in_optimization=False,q1_q2_changed=False,
        physical_evidence_added=False,automatic_replacement=False,
        artifacts={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))
    print(summary.to_string(index=False));print(style_summary.to_string(index=False))


if __name__=='__main__':
    main()
