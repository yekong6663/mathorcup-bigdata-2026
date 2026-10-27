"""酸/硫经验带与固定六模型共同约束；不增设诊断器，不宣称外部泛化。"""
from pathlib import Path
import sys,json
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
from 生成迁移.跨结构局部约束 import leaf_box
from 生成迁移.有界生成对照 import support_scores


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cp=ROOT/'代码/A题/配置/第三问双耦合与固定面板.json';cfg=json.loads(cp.read_text(encoding='utf-8'))
    out=ROOT/cfg['output_dir'];base=ROOT/'结果/A题/03_生成迁移';prior=base/'连续Ridge约束_v2'
    if out.exists():raise FileExistsError(out)
    a=np.load(prior/'候选与预测.npz');fs=a['features'].tolist();ts=a['targets'].tolist();p=len(fs)
    ocp=ROOT/'代码/A题/配置/第三问原量表与迁移.json';oc=json.loads(ocp.read_text(encoding='utf-8'))
    locks=[fs.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']]
    dp=[ts.index(f) for f in ['dms','X4vg','diacetyl','t2n','stale_hops']]
    ref=pd.read_csv(prior/'逐源对照.csv',dtype={'source_beer':str}).query("scope=='heldout' and method=='continuous_ridge'")
    prev=base/'酸类耦合与风格目标_v1';prev_a=np.load(prev/'候选与响应.npz')
    prev_rows=pd.read_csv(prev/'逐源对照.csv',dtype={'beer':str}).query("variant=='acid_eta1'")
    xp=ROOT/'赛题/A题/附件/1.csv';x=pd.read_csv(xp,dtype={'beer':str}).set_index('beer')
    fitp=base/'专项意见补充诊断_v1/经验代理拟合.csv';memberp=base/'专项意见补充诊断_v1/聚合代理固定字段.csv'
    fits=pd.read_csv(fitp);members=pd.read_csv(memberp);systems=joblib.load(prior/'Ridge谱分解.joblib')
    paths=[Path(__file__),cp,ocp,xp,fitp,memberp,prior/'候选与预测.npz',prior/'逐源对照.csv',prior/'Ridge谱分解.joblib',
        prev/'候选与响应.npz',prev/'逐源对照.csv',ROOT/'文档/03_第三问/A题_四项遗留问题实际修正协议_20261028.md']
    paths.extend(ROOT/'代码/A题/生成迁移'/f for f in ['第三问延续创新.py','连续Ridge约束迁移.py','跨结构局部约束.py','有界生成对照.py'])
    for run in sorted(ref.run.unique()):
        paths.append(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib')
        paths.extend(prior/'模型'/f'{run}_{n}.joblib' for n in ['PLS10_constraint','Ridge1000_in_range','PLS8_diagnostic','ExtraTrees_diagnostic'])
        paths.extend(base/'跨结构局部约束_v1'/f'{run}_{n}.joblib' for n in ['PLS6','RandomForest'])
        paths.extend(base/'风格判别与改动谱_v1/模型'/f'{run}_C{C:g}.joblib' for C in [.1,1.,10.])
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    rows,spectra,origins,preds,origin_preds,logs,certs,style_rows,residual_rows=[],[],[],[],[],[],[],[],[]
    names=['PLS10','Ridge1000','PLS8','ExtraTrees','PLS6','RandomForest'];tol=cfg['solver']['tolerance']
    with threadpool_limits(limits=1):
        for run,rr in ref.groupby('run'):
            pack=joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib');g=pack['generator']
            assert not set(pack['train_beer'])&set(pack['valid_beer'])
            models=[joblib.load(prior/'模型'/f'{run}_{n}.joblib') for n in ['PLS10_constraint','Ridge1000_in_range','PLS8_diagnostic','ExtraTrees_diagnostic']]
            models += [joblib.load(base/'跨结构局部约束_v1'/f'{run}_{n}.joblib') for n in ['PLS6','RandomForest']]
            judges={C:joblib.load(base/'风格判别与改动谱_v1/模型'/f'{run}_C{C:g}.joblib')['model'] for C in [.1,1.,10.]}
            lam,V,H=[systems[run][k] for k in ['lam','V','H']]
            grad=[];intercepts=[]
            for target in cfg['coupled_aggregates']:
                fit=fits[fits.run.eq(run)&fits['aggregate'].eq(target)].iloc[0]
                selected=[fs.index(f) for f in members.loc[members['aggregate'].eq(target),'feature']]
                v=np.zeros(p);v[fs.index(target)]=1.;v[selected]=-fit.slope/np.sqrt(len(selected))
                grad.append(v);intercepts.append(fit.intercept)
            G=np.array(grad);intercepts=np.array(intercepts)
            train=x.loc[pack['train_beer']];binary=train[train.tasting_category_fine.isin(['Tripel','Pils/Lager'])]
            U=g['scaler'].transform(g['imputer'].transform(binary[fs].to_numpy(float)))
            direction=U[binary.tasting_category_fine.eq('Tripel')].mean(axis=0)-U[binary.tasting_category_fine.eq('Pils/Lager')].mean(axis=0)
            direction[locks]=0.;direction/=np.linalg.norm(direction)
            valid=x.loc[pack['valid_beer']].query("tasting_category_fine=='Tripel'")
            target_u=g['scaler'].transform(g['imputer'].transform(valid[fs].to_numpy(float)))
            P=g['pca'].components_;inv=np.linalg.inv(g['covariance']);mu=g['centers']['Tripel']
            for r in rr.itertuples():
                x0=a['origins'][int(r.row)];u0,low,high,Bp=affine_cell(models[0],g,x0,locks)
                _,lr,hr,Br=affine_cell(models[1],g,x0,locks);low=np.maximum(low,lr);high=np.minimum(high,hr)
                T=local_map(models[1],g,x0);e0=G@u0-intercepts
                def BA(alpha):return (V@(H/(lam[:,None]+alpha))).T@T
                np.testing.assert_allclose(BA(1000),Br,atol=1e-8,rtol=0)
                z0=P@(u0-g['pca'].mean_)-mu;D0=float(z0@inv@z0/len(mu))
                f0=np.array([m.predict(x0[None])[0] for m in models])
                previous=prev_rows[prev_rows.run.eq(run)&prev_rows.beer.eq(r.source_beer)].iloc[0]
                variants=[('frozen_baseline',a['spectra'][int(r.row)],False),('acid_only_eta1',prev_a['spectra'][int(previous.row)],False)]
                for variant in cfg['variants']:
                    lo,hi=low.copy(),high.copy();design=[Bp[dp]]
                    if variant=='fixed_six_panel':
                        for k in [2,4]:
                            _,ll,hh,bb=affine_cell(models[k],g,x0,locks);lo=np.maximum(lo,ll);hi=np.minimum(hi,hh);design.append(bb[dp])
                        for k in [3,5]:
                            np.testing.assert_allclose(models[k][:-1].transform(x0[None]),models[1][:-1].transform(x0[None]),atol=1e-12,rtol=0)
                            lo,hi=leaf_box(models[k],g,x0,T,lo,hi,u0)
                    free=np.flatnonzero(hi-lo>1e-12)
                    Q=(P.T@inv@P/len(mu)+np.eye(p)/p)[np.ix_(free,free)]
                    linear=(2*P.T@inv@z0/len(mu)-cfg['eta']*direction/np.sqrt(p))[free]
                    alphas=list(np.geomspace(10,1000,cfg['initial_alpha_count']));delta=np.zeros(p);ok=False
                    if len(free):
                        for round_id in range(cfg['max_cut_rounds']):
                            A=np.vstack(design+[BA(alpha)[dp] for alpha in alphas])[:,free];GG=G[:,free]
                            cons=[{'type':'ineq','fun':lambda v:-A@v,'jac':lambda v:-A},
                                {'type':'ineq','fun':lambda v:r.budget-v@v/p,'jac':lambda v:-2*v/p},
                                {'type':'ineq','fun':lambda v:abs(e0)-e0-GG@v,'jac':lambda v:-GG},
                                {'type':'ineq','fun':lambda v:abs(e0)+e0+GG@v,'jac':lambda v:GG}]
                            res=minimize(lambda v:float(D0+linear@v+v@Q@v),np.zeros(len(free)),jac=lambda v:linear+2*Q@v,
                                bounds=list(zip(lo[free]-u0[free],hi[free]-u0[free])),constraints=cons,method='SLSQP',
                                options={k:cfg['solver'][k] for k in ['ftol','maxiter']})
                            delta[:]=0.;delta[free]=res.x
                            violation=max(0.,float((A@res.x).max()),float(delta@delta/p-r.budget),
                                float((abs(e0+G@delta)-abs(e0)).max()),float((lo-u0-delta).max()),float((u0+delta-hi).max()))
                            feasible=bool(res.success and np.isfinite(delta).all() and violation<=tol)
                            ok,leaf,cuts,status=certify(lam,(V.T@T@delta)[:,None]*H[:,dp],10,1000,cfg['certificate_tolerance'],
                                cfg['certificate_max_depth']) if feasible else (False,[],[],'solver_rejected')
                            logs.append(dict(run=run,beer=r.source_beer,variant=variant,round=round_id,success=bool(res.success),
                                accepted=feasible,certificate_pass=ok,status=status,violation=violation,free_fields=len(free),
                                alpha_nodes=json.dumps(alphas),added_alpha=json.dumps(cuts)))
                            if ok or not cuts:break
                            alphas=sorted(set(alphas+cuts))
                    choices=[]
                    for step in (cfg['steps'] if ok else [0.]):
                        c=g['scaler'].inverse_transform((u0+step*delta)[None])[0] if step else x0.copy();c[locks]=x0[locks]
                        u=g['scaler'].transform(c[None])[0];d=u-u0;z=P@(u-g['pca'].mean_)-mu
                        D=float(z@inv@z/len(mu));cost=float(d@d/p);fp=np.array([m.predict(c[None])[0] for m in models])
                        panel=bool((np.clip(fp,0,6)[:,dp]-np.clip(f0,0,6)[:,dp]<=tol).all())
                        eligible=bool(cost<=r.budget+tol and (abs(G@u-intercepts)<=abs(e0)+tol).all()
                            and support_scores(pack['detector'],c[None])[0]<=pack['detector']['threshold'])
                        if variant=='fixed_six_panel':eligible=eligible and panel
                        if eligible:choices.append((D+cost-cfg['eta']*direction@d/np.sqrt(p),step,c))
                    choice=min(choices,key=lambda t:(t[0],t[1])) if choices else (D0,0.,x0.copy())
                    variants.append((variant,choice[2],not ok))
                for variant,c,fallback in variants:
                    u=g['scaler'].transform(c[None])[0];d=u-u0;z=P@(u-g['pca'].mean_)-mu
                    D=float(z@inv@z/len(mu));cost=float(d@d/p);e1=G@u-intercepts
                    fp=np.array([m.predict(c[None])[0] for m in models]);diff=np.clip(fp,0,6)-np.clip(f0,0,6)
                    passed,leaves,_,status=certify(lam,(V.T@T@d)[:,None]*H[:,dp],10,1000,cfg['certificate_tolerance'],cfg['certificate_max_depth'])
                    row=dict(row=len(rows),run=run,beer=r.source_beer,variant=variant,baseline_row=int(r.row),
                        cost=cost,budget=r.budget,D=D,D0=D0,distance_reduction=1-D/D0,nonzero=cost>1e-12,
                        continuous_pass=passed,certificate_status=status,fallback=fallback,
                        acid_nonincrease=bool(abs(e1[0])<=abs(e0[0])+tol),sulfur_nonincrease=bool(abs(e1[1])<=abs(e0[1])+tol),
                        locked_max_change=float(abs(c[locks]-x0[locks]).max()),
                        support_pass=bool(support_scores(pack['detector'],c[None])[0]<=pack['detector']['threshold']),
                        meaningful_target_gain=1-D/D0>=cfg['meaningful_target_reduction'],
                        substantial_step=cost>=cfg['minimum_budget_fraction']*r.budget,
                        full_neighbor_reduction=1-float(cdist(u[None],target_u).min()/cdist(u0[None],target_u).min()),
                        physical_verified=False,external_validation=False)
                    for k,name in enumerate(names):row[name+'_pass']=bool((diff[k,dp]<=tol).all())
                    row['six_model_joint']=bool((diff[:,dp]<=tol).all())
                    for target,before,after in zip(cfg['coupled_aggregates'],e0,e1):
                        residual_rows.append(dict(row=len(rows),run=run,beer=r.source_beer,variant=variant,aggregate=target,
                            before=float(before),after=float(after),absolute_change=float(abs(after)-abs(before))))
                    for C,judge in judges.items():
                        sc=judge.predict_proba(np.array([u0,u]))[:,1]
                        style_rows.append(dict(row=len(rows),run=run,beer=r.source_beer,variant=variant,C=C,
                            source_score=float(sc[0]),score=float(sc[1]),score_change=float(sc[1]-sc[0])))
                    for leaf in leaves:certs.append(dict(row=len(rows),**leaf))
                    rows.append(row);spectra.append(c);origins.append(x0);preds.append(fp);origin_preds.append(f0)
                print(run,r.source_beer,'双耦合与固定面板完成',flush=True)
    tab=pd.DataFrame(rows);assert len(tab)==88
    tab['meaningful_and_substantial']=tab.meaningful_target_gain&tab.substantial_step&tab.nonzero
    summary=tab.groupby('variant').agg(units=('row','size'),nonzero=('nonzero','sum'),acid_nonincrease=('acid_nonincrease','sum'),
        sulfur_nonincrease=('sulfur_nonincrease','sum'),six_model_joint=('six_model_joint','sum'),continuous_pass=('continuous_pass','sum'),
        support_pass=('support_pass','sum'),distance_reduction=('distance_reduction','mean'),cost_mean=('cost','mean'),
        meaningful_target=('meaningful_target_gain','sum'),substantial_step=('substantial_step','sum'),
        meaningful_and_substantial=('meaningful_and_substantial','sum'),full_neighbor_reduction=('full_neighbor_reduction','mean')).reset_index()
    style=pd.DataFrame(style_rows);style_summary=style.groupby(['variant','C']).agg(score_mean=('score','mean'),
        score_change=('score_change','mean'),improved=('score_change',lambda v:int((v>1e-12).sum()))).reset_index()
    out.mkdir(parents=True)
    for name,table in [('逐源对照.csv',tab),('方法汇总.csv',summary),('求解日志.csv',pd.DataFrame(logs)),
                      ('连续证书.csv',pd.DataFrame(certs)),('双经验残差.csv',pd.DataFrame(residual_rows)),
                      ('风格判别逐项.csv',style),('风格判别汇总.csv',style_summary)]:write_csv(table,out/name)
    np.savez_compressed(out/'候选与响应.npz',features=fs,targets=ts,models=names,spectra=spectra,
        origins=origins,raw_predictions=preds,origin_predictions=origin_preds)
    assert hashes=={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    dump_json(out/'运行记录.json',dict(passed=True,config=cfg,inputs=hashes,git_baseline=git_head(),models_refitted=False,
        all_six_are_design_in_panel_variant=True,classifier_used_in_optimization=False,physical_evidence_added=False,
        q1_q2_changed=False,artifacts={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))
    print(summary.to_string(index=False));print(style_summary.to_string(index=False))


if __name__=='__main__':main()
