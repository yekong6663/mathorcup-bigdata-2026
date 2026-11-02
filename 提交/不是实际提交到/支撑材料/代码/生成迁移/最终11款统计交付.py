"""用全量训练版生成11款保守主候选与收益对照，分别交付谱、画像和55项账本。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv,git_head
from 生成迁移.第三问延续创新 import affine_cell
from 生成迁移.连续Ridge约束迁移 import local_map,certify
from 生成迁移.跨结构局部约束 import leaf_box
from 生成迁移.有界生成对照 import support_scores


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cp=ROOT/'代码/A题/配置/第三问最终11款统计交付.json';delivery=json.loads(cp.read_text(encoding='utf-8'))
    out=ROOT/delivery['output_dir'];cv=ROOT/delivery['cross_validation_dir'];base=ROOT/'结果/A题/03_生成迁移'
    if out.exists():raise FileExistsError(out)
    previous=json.loads((cv/'运行记录.json').read_text(encoding='utf-8'));cfg=previous['config']
    assert json.loads((cv/'独立核验.json').read_text(encoding='utf-8'))['passed']
    xp=ROOT/'赛题/A题/附件/1.csv';x=pd.read_csv(xp,dtype={'beer':str}).set_index('beer')
    prior=base/'连续Ridge约束_v2';a=np.load(prior/'候选与预测.npz');fs=a['features'].tolist();ts=a['targets'].tolist();p=len(fs)
    ref=pd.read_csv(prior/'逐源对照.csv',dtype={'source_beer':str}).query("scope=='full_display' and method=='continuous_ridge'")
    assert len(ref)==ref.source_beer.nunique()==11
    ocp=ROOT/'代码/A题/配置/第三问原量表与迁移.json';oc=json.loads(ocp.read_text(encoding='utf-8'))
    locks=[fs.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']];dp=[ts.index(f) for f in delivery['defects']]
    packp=base/'原量表与迁移_v1/折内模型/full.joblib';pack=joblib.load(packp);g=pack['generator']
    tr=pack['train_beer'];assert len(tr)==250 and set(tr)==set(x.index) and not pack['valid_beer']
    model_paths=[prior/'模型'/f'full_{n}.joblib' for n in ['PLS10_constraint','Ridge1000_in_range','PLS8_diagnostic','ExtraTrees_diagnostic']]
    model_paths += [base/'跨结构局部约束_v1'/f'full_{n}.joblib' for n in ['PLS6','RandomForest']]
    models=[joblib.load(f) for f in model_paths];names=['PLS10','Ridge1000','PLS8','ExtraTrees','PLS6','RandomForest']
    assert all(np.all(np.asarray(m['scaler'].n_samples_seen_)==250) for m in models)
    memberp=base/'专项意见补充诊断_v1/聚合代理固定字段.csv';members=pd.read_csv(memberp)
    sysp=prior/'Ridge谱分解.joblib';system=joblib.load(sysp)['full'];lam,V,H=[system[k] for k in ['lam','V','H']]
    ledgerp=prior/'逐源物理不变量修订账本.csv';ledger=pd.read_csv(ledgerp,dtype={'beer':str}).query("scope=='full_display'")
    assert len(ledger)==55 and not ledger.duplicated(['beer','defect']).any()
    generated=ROOT/delivery['generated_spectra_dir'];gp=json.loads((generated/'画像核验.json').read_text(encoding='utf-8'))
    assert gp['passed'] and gp['predicted_spectra']==2100
    assert all(sha256(ROOT/k)==v for k,v in gp['inputs'].items())
    assert all(sha256(generated/k)==v for k,v in gp['artifacts'].items())
    paths=[Path(__file__),cp,ocp,xp,packp,memberp,sysp,ledgerp,prior/'逐源对照.csv',prior/'候选与预测.npz',
        cv/'运行记录.json',cv/'独立核验.json',cv/'方法汇总.csv',cv/'候选与响应.npz',
        ROOT/'文档/03_第三问/A题_最终11款统计交付执行约定_20261028.md']+model_paths
    paths += [generated/n for n in ['候选谱.npz','候选谱索引.csv','修正谱原量表预测.npz','修正后原量表感官画像.csv','画像核验.json']]
    paths += [ROOT/'代码/A题/生成迁移'/n for n in ['第三问延续创新.py','连续Ridge约束迁移.py','跨结构局部约束.py','有界生成对照.py']]
    hashes={f.relative_to(ROOT).as_posix():sha256(f) for f in paths}
    X=g['imputer'].transform(x.loc[tr,fs].to_numpy(float));U=g['scaler'].transform(X)
    grad=[];intercepts=[];fit_rows=[]
    for target in delivery['coupled_aggregates']:
        j=fs.index(target);jj=[fs.index(f) for f in members.loc[members['aggregate'].eq(target),'feature']]
        observed=x.loc[tr,target].notna().to_numpy();q=U[:,jj].sum(axis=1)/np.sqrt(len(jj))
        beta=np.linalg.lstsq(np.column_stack([np.ones(observed.sum()),q[observed]]),U[observed,j],rcond=None)[0]
        v=np.zeros(p);v[j]=1.;v[jj]=-beta[1]/np.sqrt(len(jj));grad.append(v);intercepts.append(beta[0])
        fit_rows.append(dict(run='full',aggregate=target,n_train=int(observed.sum()),proxy_count=len(jj),intercept=float(beta[0]),slope=float(beta[1]),
            target_center=float(g['scaler'].mean_[j]),target_scale=float(g['scaler'].scale_[j]),members=json.dumps([fs[k] for k in jj])))
    G=np.array(grad);intercepts=np.array(intercepts)
    labels=x.loc[tr,'tasting_category_fine'].to_numpy();direction=U[labels=='Tripel'].mean(axis=0)-U[labels=='Pils/Lager'].mean(axis=0)
    direction[locks]=0.;direction/=np.linalg.norm(direction)
    P=g['pca'].components_;inv=np.linalg.inv(g['covariance']);mu=g['centers']['Tripel'];tol=cfg['solver']['tolerance']
    records,spectra,origins,preds,origin_preds,logs,certs,residual_rows=[],[],[],[],[],[],[],[]
    with threadpool_limits(limits=1):
        for r in ref.itertuples():
            x0=a['origins'][int(r.row)]
            np.testing.assert_array_equal(x0,g['imputer'].transform(x.loc[[r.source_beer],fs].to_numpy(float))[0])
            u0,low,high,Bp=affine_cell(models[0],g,x0,locks);_,lr,hr,Br=affine_cell(models[1],g,x0,locks)
            low=np.maximum(low,lr);high=np.minimum(high,hr);T=local_map(models[1],g,x0);e0=G@u0-intercepts
            def BA(alpha):return (V@(H/(lam[:,None]+alpha))).T@T
            np.testing.assert_allclose(BA(1000),Br,atol=1e-8,rtol=0)
            z0=P@(u0-g['pca'].mean_)-mu;D0=float(z0@inv@z0/len(mu));f0=np.array([m.predict(x0[None])[0] for m in models])
            variants=[('historical_full_baseline',a['spectra'][int(r.row)],False)]
            for variant in [delivery['comparison_variant'],delivery['primary_variant']]:
                lo,hi=low.copy(),high.copy();design=[Bp[dp]]
                if variant==delivery['primary_variant']:
                    for k in [2,4]:
                        _,ll,hh,bb=affine_cell(models[k],g,x0,locks);lo=np.maximum(lo,ll);hi=np.minimum(hi,hh);design.append(bb[dp])
                    for k in [3,5]:
                        np.testing.assert_allclose(models[k][:-1].transform(x0[None]),models[1][:-1].transform(x0[None]),atol=1e-12,rtol=0)
                        lo,hi=leaf_box(models[k],g,x0,T,lo,hi,u0)
                free=np.flatnonzero(hi-lo>1e-12);Q=(P.T@inv@P/len(mu)+np.eye(p)/p)[np.ix_(free,free)]
                linear=(2*P.T@inv@z0/len(mu)-cfg['eta']*direction/np.sqrt(p))[free]
                alphas=list(np.geomspace(10,1000,cfg['initial_alpha_count']));delta=np.zeros(p);ok=False
                if len(free):
                    for iteration in range(cfg['max_cut_rounds']):
                        A=np.vstack(design+[BA(t)[dp] for t in alphas])[:,free];GG=G[:,free]
                        cons=[{'type':'ineq','fun':lambda v:-A@v,'jac':lambda v:-A},
                            {'type':'ineq','fun':lambda v:r.budget-v@v/p,'jac':lambda v:-2*v/p},
                            {'type':'ineq','fun':lambda v:abs(e0)-e0-GG@v,'jac':lambda v:-GG},
                            {'type':'ineq','fun':lambda v:abs(e0)+e0+GG@v,'jac':lambda v:GG}]
                        result=minimize(lambda v:float(D0+linear@v+v@Q@v),np.zeros(len(free)),jac=lambda v:linear+2*Q@v,
                            bounds=list(zip(lo[free]-u0[free],hi[free]-u0[free])),constraints=cons,method='SLSQP',options={k:cfg['solver'][k] for k in ['ftol','maxiter']})
                        delta[:]=0.;delta[free]=result.x
                        violation=max(0.,float((A@result.x).max()),float(delta@delta/p-r.budget),float((abs(e0+G@delta)-abs(e0)).max()),float((lo-u0-delta).max()),float((u0+delta-hi).max()))
                        feasible=bool(result.success and np.isfinite(delta).all() and violation<=tol)
                        ok,leaf,cuts,status=certify(lam,(V.T@T@delta)[:,None]*H[:,dp],10,1000,cfg['certificate_tolerance'],cfg['certificate_max_depth']) if feasible else (False,[],[],'solver_rejected')
                        logs.append(dict(beer=r.source_beer,variant=variant,iteration=iteration,success=bool(result.success),accepted=feasible,certificate_pass=ok,status=status,violation=violation,alpha_nodes=json.dumps(alphas),added_alpha=json.dumps(cuts)))
                        if ok or not cuts:break
                        alphas=sorted(set(alphas+cuts))
                choices=[]
                for step in (cfg['steps'] if ok else [0.]):
                    c=g['scaler'].inverse_transform((u0+step*delta)[None])[0] if step else x0.copy();c[locks]=x0[locks]
                    u=g['scaler'].transform(c[None])[0];d=u-u0;z=P@(u-g['pca'].mean_)-mu;D=float(z@inv@z/len(mu));C=float(d@d/p)
                    fp=np.array([m.predict(c[None])[0] for m in models]);panel=bool((np.clip(fp,0,6)[:,dp]-np.clip(f0,0,6)[:,dp]<=tol).all())
                    eligible=bool(C<=r.budget+tol and (abs(G@u-intercepts)<=abs(e0)+tol).all() and support_scores(pack['detector'],c[None])[0]<=pack['detector']['threshold'])
                    if variant==delivery['primary_variant']:eligible=eligible and panel
                    if eligible:choices.append((D+C-cfg['eta']*direction@d/np.sqrt(p),step,c))
                chosen=min(choices,key=lambda q:(q[0],q[1])) if choices else (D0,0.,x0.copy())
                variants.append((variant,chosen[2],not ok))
            for variant,c,fallback in variants:
                u=g['scaler'].transform(c[None])[0];d=u-u0;z=P@(u-g['pca'].mean_)-mu;D=float(z@inv@z/len(mu));C=float(d@d/p)
                fp=np.array([m.predict(c[None])[0] for m in models]);diff=np.clip(fp,0,6)-np.clip(f0,0,6);e1=G@u-intercepts
                passed,leaves,_,status=certify(lam,(V.T@T@d)[:,None]*H[:,dp],10,1000,cfg['certificate_tolerance'],cfg['certificate_max_depth'])
                row=dict(row=len(records),run='full',scope=delivery['scope'],beer=r.source_beer,variant=variant,source_prior_row=int(r.row),
                    cost=C,budget=r.budget,D=D,D0=D0,distance_reduction=1-D/D0,nonzero=C>1e-12,continuous_pass=passed,certificate_status=status,
                    support_pass=bool(support_scores(pack['detector'],c[None])[0]<=pack['detector']['threshold']),
                    acid_nonincrease=bool(abs(e1[0])<=abs(e0[0])+tol),sulfur_nonincrease=bool(abs(e1[1])<=abs(e0[1])+tol),
                    six_model_joint=bool((diff[:,dp]<=tol).all()),locked_max_change=float(abs(c[locks]-x0[locks]).max()),fallback=fallback,
                    meaningful_and_substantial=bool(1-D/D0>=.01 and C>=.1*r.budget),physical_verified=False,is_heldout_evaluation=False)
                for k,name in enumerate(names):row[name+'_pass']=bool((diff[k,dp]<=tol).all())
                for target,before,after in zip(delivery['coupled_aggregates'],e0,e1):residual_rows.append(dict(row=len(records),beer=r.source_beer,variant=variant,aggregate=target,before=float(before),after=float(after)))
                for leaf in leaves:certs.append(dict(row=len(records),**leaf))
                records.append(row);spectra.append(c);origins.append(x0);preds.append(fp);origin_preds.append(f0)
            print(r.source_beer,'全量展示主候选与收益对照完成',flush=True)
    tab=pd.DataFrame(records);spectra=np.array(spectra);origins=np.array(origins);preds=np.array(preds);origin_preds=np.array(origin_preds)
    assert len(tab)==33
    out.mkdir(parents=True)
    np.savez_compressed(out/'候选与全模型画像.npz',features=fs,targets=ts,models=names,spectra=spectra,origins=origins,raw_predictions=preds,predictions=np.clip(preds,0,6),origin_predictions=origin_preds)
    write_csv(tab,out/'候选索引与数值验收.csv');write_csv(pd.DataFrame(fit_rows),out/'全量酸硫代理参数.csv')
    write_csv(pd.DataFrame(logs),out/'求解日志.csv');write_csv(pd.DataFrame(certs),out/'连续区间证书.csv');write_csv(pd.DataFrame(residual_rows),out/'双经验残差.csv')
    summary=tab.groupby('variant').agg(n=('row','size'),nonzero=('nonzero','sum'),six_model_joint=('six_model_joint','sum'),continuous_pass=('continuous_pass','sum'),support_pass=('support_pass','sum'),acid_nonincrease=('acid_nonincrease','sum'),sulfur_nonincrease=('sulfur_nonincrease','sum'),distance_reduction=('distance_reduction','mean'),cost_mean=('cost','mean'),meaningful=('meaningful_and_substantial','sum')).reset_index()
    write_csv(summary,out/'全量展示汇总_非留出成绩.csv')
    for variant,folder in [(delivery['primary_variant'],'保守主候选'),(delivery['comparison_variant'],'收益对照')]:
        dest=out/folder;dest.mkdir();part=tab[tab.variant.eq(variant)].reset_index(drop=True);assert len(part)==11
        chemical=pd.DataFrame(spectra[part.row.to_numpy(int)],columns=fs);portrait=pd.DataFrame(np.clip(preds[part.row.to_numpy(int),0,:],0,6),columns=ts)
        for frame in [chemical,portrait]:frame.insert(0,'beer',part.beer.to_numpy());frame.insert(1,'scope','full_training_display')
        write_csv(chemical,dest/'11款化合物谱.csv');write_csv(portrait,dest/'11款50维预测画像.csv')
        link=part[['beer','row','variant','scope']].copy();link['csv_data_row_zero_based']=np.arange(11);link['chemical_file']='11款化合物谱.csv';link['portrait_file']='11款50维预测画像.csv';link['portrait_model']='full_PLS10';write_csv(link,dest/'谱与画像一一对应索引.csv')
        physical=[]
        for row in part.itertuples():
            for item in ledger[ledger.beer.eq(row.beer)].itertuples():
                j=fs.index(item.field) if isinstance(item.field,str) and item.field in fs else None
                same=bool(spectra[int(row.row),j]==origins[int(row.row),j]) if j is not None else False
                conditional=bool(item.source_mapping_verified and same)
                physical.append(dict(beer=row.beer,scope='full_display_11_beers_55_items',defect=item.defect,field=item.field,
                    source_mapping_verified=bool(item.source_mapping_verified),coordinate_preserved=same,conditional_nonworsening=conditional,
                    numeric_threshold_count=item.numeric_threshold_count,threshold_values=item.threshold_values,
                    original_source_value=item.observed_attachment_value,calibrated_source_concentration=item.calibrated_source_concentration,
                    source_evidence=item.evidence_location,reason=item.reason,candidate_measured=False,common_matrix_threshold_verified=False,physical_complete=False))
        physical=pd.DataFrame(physical);assert len(physical)==55;write_csv(physical,dest/'55项缺陷条件账本.csv')
    profiles=[]
    for r in tab.itertuples():
        for k,model in enumerate(names):
            for j,target in enumerate(ts):profiles.append(dict(row=r.row,beer=r.beer,variant=r.variant,scope='full_training_display',model=model,target=target,
                raw_prediction=float(preds[r.row,k,j]),prediction=float(np.clip(preds[r.row,k,j],0,6)),source_prediction=float(np.clip(origin_preds[r.row,k,j],0,6)),measured=False))
    write_csv(pd.DataFrame(profiles),out/'全模型逐项画像.csv')
    dump_json(out/'交付版本与分母.json',dict(primary_variant=delivery['primary_variant'],comparison_variant=delivery['comparison_variant'],
        full_training_beers=250,display_source_beers=11,physical_items_per_display_variant=55,cross_validation_source_units=22,
        unique_cross_validation_beers=11,cross_validation_physical_items=110,cross_validation_conditional=66,cross_validation_unknown=44,
        cross_validation_metrics_recomputed=False,full_display_is_independent_validation=False,
        generated_spectra_already_profiled=2100,generated_portrait_summary_rows=1050,generated_profile_evidence_sha256=sha256(generated/'画像核验.json')))
    assert hashes=={f.relative_to(ROOT).as_posix():sha256(f) for f in paths}
    dump_json(out/'运行记录.json',dict(passed=True,config=delivery,frozen_solver_config=cfg,inputs=hashes,git_baseline=git_head(),
        preprocessing_training_beers=250,response_model_sample_counts=[int(m['scaler'].n_samples_seen_) for m in models],
        full_proxy_refitted=True,response_models_refitted=False,q1_q2_changed=False,physical_evidence_added=False,
        artifacts={f.relative_to(out).as_posix():sha256(f) for f in out.rglob('*') if f.is_file()}))
    print(summary.to_string(index=False))


if __name__=='__main__':main()
