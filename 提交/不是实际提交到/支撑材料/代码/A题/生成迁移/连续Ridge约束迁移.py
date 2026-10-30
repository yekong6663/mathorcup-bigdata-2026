"""固定预处理的连续Ridge路径约束与未参与优化的模型诊断。"""
from pathlib import Path
import sys,json,copy
import numpy as np
import pandas as pd
import joblib
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv
from 评分预测.基线流程 import make_model
from 生成迁移.第三问延续创新 import affine_cell
from 生成迁移.有界生成对照 import support_scores
CP=ROOT/'代码/A题/配置/第三问连续Ridge约束.json'


def spectral_system(ridge,X,Y):
    Z=ridge[:-1].transform(X);Z=Z-Z.mean(axis=0);YY=Y-Y.mean(axis=0)
    lam,V=np.linalg.eigh(Z.T@Z);lam=np.maximum(lam,0.)
    return lam,V,V.T@Z.T@YY


def local_map(model,g,x0):
    p=len(x0);mask=model['constant_filter'].get_support();keep=np.flatnonzero(mask)
    T=np.zeros((len(keep),p));active=(x0>=model['clipper'].lower_bounds_[:p])&(x0<=model['clipper'].upper_bounds_[:p])
    for k,j in enumerate(keep):
        if j<p and active[j]:T[k,j]=g['scaler'].scale_[j]/model['scaler'].scale_[k]
    return T


def certify(lam,h,amin,amax,tol,max_depth):
    """返回可追溯区间上界，或可证伪点；拒绝把细分未结束当通过。"""
    def val(a):return (h/(lam[:,None]+a)).sum(axis=0)
    stack=[(amin,amax,0)];leaves=[];cuts=[];count=0
    while stack:
        a,b,depth=stack.pop();qa,qb=val(a),val(b);second=2*(abs(h)/(lam[:,None]+a)**3).sum(axis=0)
        upper=np.maximum(qa,qb)+second*(b-a)**2/8
        count+=1
        if (upper<=tol).all():
            for t in range(h.shape[1]):leaves.append(dict(alpha_left=a,alpha_right=b,target_index=t,left_delta=qa[t],right_delta=qb[t],second_derivative_bound=second[t],upper_bound=upper[t],depth=depth))
            continue
        mid=(a+b)/2;qm=val(mid)
        bad=[(float(qq.max()),alpha) for qq,alpha in [(qa,a),(qm,mid),(qb,b)] if qq.max()>tol]
        if bad:
            cuts.append(max(bad)[1]);return False,leaves,cuts,'violating_parameter'
        if depth>=max_depth or count>200000:return False,leaves,[],'certificate_unresolved'
        stack.extend([(mid,b,depth+1),(a,mid,depth+1)])
    return True,leaves,[],'certified_on_interval'


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cfg=json.loads(CP.read_text(encoding='utf8'));out=ROOT/cfg['output_dir'];base=ROOT/cfg['base_dir'];cmp=ROOT/cfg['comparison_dir']
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);(out/'模型').mkdir()
    files=[CP,Path(__file__),ROOT/'代码/A题/生成迁移/第三问延续创新.py',ROOT/'代码/A题/评分预测/基线流程.py',ROOT/'代码/A题/生成迁移/有界生成对照.py',
        ROOT/'代码/A题/配置/第三问原量表与迁移.json',ROOT/'赛题/A题/附件/1.csv',ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',
        ROOT/'结果/A题/01_感官评分/原始量表_v1/附件样本45维连续评分.csv',cmp/'逐源同预算对照.csv',cmp/'候选谱与双模型预测.npz']
    files+=sorted((base/'折内模型').glob('*.joblib'))+sorted((base/'预测器').glob('*.joblib'))
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in files}
    with np.load(cmp/'候选谱与双模型预测.npz') as z:old={k:z[k] for k in z.files}
    features=old['features'].tolist();targets=old['targets'].tolist();dp=[targets.index(t) for t in cfg['predicted_defects']]
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer');y=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',dtype={'beer':str}).set_index('beer')
    primary=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始量表_v1/附件样本45维连续评分.csv',nrows=0).columns.drop('beer').tolist();ip=[targets.index(t) for t in primary]
    oc=json.loads((ROOT/'代码/A题/配置/第三问原量表与迁移.json').read_text(encoding='utf8'));locks=[features.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']]
    ref=pd.read_csv(cmp/'逐源同预算对照.csv',dtype={'source_beer':str});ref=ref[ref.method.eq('dual_same_region_budget')]
    rows=[];spectra=[];origins=[];preds=[];p0s=[];logs=[];certs=[];systems={};grids=[];quality=[];paths=[];tol=cfg['solver']['tolerance'];p=len(features)
    names=['PLS10_constraint','Ridge1000_in_range','Ridge100_in_range','PLS8_diagnostic','ExtraTrees_diagnostic']
    with threadpool_limits(limits=1):
        for run,rr in ref.groupby('run'):
            bundle=joblib.load(base/'折内模型'/f'{run}.joblib');g=bundle['generator'];det=bundle['detector'];tr=bundle['train_beer'];va=bundle['valid_beer']
            assert not set(tr)&set(va)
            X=x.loc[tr,features].to_numpy(float);Y=y.loc[tr,targets].to_numpy(float)
            pls=joblib.load(base/'预测器'/f'{run}.joblib');ridge=make_model(cfg['ridge_spec']).fit(X,Y)
            r100=make_model(dict(cfg['ridge_spec'],alpha=100.)).fit(X,Y);p8=make_model(cfg['heldout_pls_spec']).fit(X,Y)
            tree=Pipeline(copy.deepcopy(ridge.steps[:-1])+[('regressor',ExtraTreesRegressor(**cfg['heldout_tree_spec']))]).fit(X,Y)
            models=[pls,ridge,r100,p8,tree]
            for name,m in zip(names,models):joblib.dump(m,out/'模型'/f'{run}_{name}.joblib')
            lam,V,H=spectral_system(ridge,X,Y);systems[run]=dict(lam=lam,V=V,H=H)
            if va:
                for name,m in zip(names,models):quality.append(dict(run=run,model=name,n=len(va),mae45=float(abs(np.clip(m.predict(x.loc[va,features].to_numpy(float)),0,6)[:,ip]-y.loc[va,targets].to_numpy(float)[:,ip]).mean())))
            P=g['pca'].components_;inv=np.linalg.inv(g['covariance']);mu=g['centers']['Tripel']
            for r in rr.itertuples():
                x0=old['origins'][r.row];u0,lo,hi,Bp=affine_cell(pls,g,x0,locks);_,lr,hr,Br=affine_cell(ridge,g,x0,locks);lo=np.maximum(lo,lr);hi=np.minimum(hi,hr)
                T=local_map(ridge,g,x0);free=np.flatnonzero(hi-lo>1e-12);D0=r.D/(1-r.distance_reduction);z0=P@(u0-g['pca'].mean_)-mu
                q=(P.T@inv@P/len(mu))[np.ix_(free,free)]+np.eye(len(free))/p;linear=(2*P.T@inv@z0/len(mu))[free]
                def Balpha(alpha):return (V@(H/(lam[:,None]+alpha))).T@T
                assert np.max(abs(Balpha(1000)-Br))<1e-8
                alphas=list(np.geomspace(cfg['alpha_min'],cfg['alpha_max'],cfg['initial_alpha_count']));delta=np.zeros(p);ok=False;status='not_solved';lastsid=-1
                for roundno in range(cfg['max_cut_rounds']):
                    A=np.vstack([Bp[dp]]+[Balpha(a)[dp] for a in alphas])[:,free]
                    con=[{'type':'ineq','fun':lambda v:-A@v,'jac':lambda v:-A},
                         {'type':'ineq','fun':lambda v:r.budget-v@v/p,'jac':lambda v:-2*v/p}]
                    result=minimize(lambda v:float(D0+linear@v+v@q@v),np.zeros(len(free)),jac=lambda v:linear+2*q@v,
                        bounds=list(zip(lo[free]-u0[free],hi[free]-u0[free])),constraints=con,method='SLSQP',options={k:cfg['solver'][k] for k in ['ftol','maxiter']})
                    delta=np.zeros(p);delta[free]=result.x
                    violation=max(0.,float((A@result.x).max()),float(delta@delta/p-r.budget),float((lo-u0-delta).max()),float((u0+delta-hi).max()))
                    accepted=bool(result.success and np.isfinite(delta).all() and violation<=tol)
                    h=(V.T@T@delta)[:,None]*H[:,dp]
                    ok,leaf,cuts,status=certify(lam,h,cfg['alpha_min'],cfg['alpha_max'],cfg['certificate_tolerance'],cfg['certificate_max_depth']) if accepted else (False,[],[],'solver_rejected')
                    lastsid=len(logs);logs.append(dict(solver_id=lastsid,run=run,beer=r.source_beer,round=roundno,success=bool(result.success),accepted=accepted,certificate_pass=ok,status=status,alpha_nodes=json.dumps(alphas),added_alpha=json.dumps(cuts),iterations=result.nit,violation=violation))
                    if ok or not cuts:break
                    alphas=sorted(set(alphas+cuts))
                f0=np.array([m.predict(x0[None])[0] for m in models])
                def assess(c,method,step):
                    u=g['scaler'].transform(c[None])[0];d=u-u0;z=P@(u-g['pca'].mean_)-mu;D=float(z@inv@z/len(mu));C=float(d@d/p)
                    fp=np.array([m.predict(c[None])[0] for m in models]);diff=np.clip(fp,0,6)-np.clip(f0,0,6);score=float(support_scores(det,c[None])[0])
                    row=dict(run=run,scope=r.scope,source_beer=r.source_beer,source_row=r.source_row,method=method,step=step,D=D,C=C,budget=r.budget,
                        distance_reduction=1-D/D0,support_score=score,support_pass=score<=det['threshold'],nonzero=C>1e-12,source_missing_features=r.source_missing_features,
                        physical_complete=False,implementable_recipe=False,locked_max_change=float(abs(c[locks]-x0[locks]).max()))
                    for k,name in enumerate(names):row[name+'_pass']=bool((diff[k,dp]<=tol).all());row[name+'_max_increase']=float(diff[k,dp].max())
                    return row,fp,d
                trials=[]
                for step in (cfg['steps'] if ok else [0.]):
                    c=g['scaler'].inverse_transform((u0+step*delta)[None])[0] if step else x0.copy();c[locks]=x0[locks]
                    row,_,_=assess(c,'continuous_ridge',step);eligible=bool(row['support_pass'] and row['C']<=r.budget+tol and row[names[0]+'_pass'])
                    grids.append(dict(**row,eligible=eligible,certificate_of_full_step=ok))
                    if eligible:trials.append((row['D']+row['C'],step,c))
                chosen=min(trials,key=lambda z:(z[0],z[1])) if trials else (D0,0.,x0.copy())
                for method,c,step in [('source_zero',x0,0.),('previous_dual',old['spectra'][r.row],1.),('continuous_ridge',chosen[2],chosen[1])]:
                    row,fp,d=assess(c,method,step);row['row']=len(rows);h=(V.T@T@d)[:,None]*H[:,dp]
                    passed,leaves,cuts,cs=certify(lam,h,cfg['alpha_min'],cfg['alpha_max'],cfg['certificate_tolerance'],cfg['certificate_max_depth'])
                    row['continuous_certificate_pass']=passed;row['certificate_status']=cs;row['fallback']=bool(method=='continuous_ridge' and not ok)
                    if method=='continuous_ridge':
                        for z in leaves:certs.append(dict(row=row['row'],**z))
                    # 固定密网格是证书的诊断旁证，不代替连续证书。
                    for alpha in np.geomspace(10,1000,41):
                        dlt=Balpha(alpha)@d
                        paths.append(dict(row=row['row'],alpha=alpha,all_five_pass=bool((dlt[dp]<=tol).all()),max_increase=float(dlt[dp].max())))
                    spectra.append(c);origins.append(x0);preds.append(fp);p0s.append(f0);rows.append(row)
            print(run,'连续参数求解与固定诊断完成',flush=True)
    tab=pd.DataFrame(rows);write_csv(tab,out/'逐源对照.csv');write_csv(pd.DataFrame(logs),out/'约束增补与求解记录.csv');write_csv(pd.DataFrame(certs),out/'连续区间上界证书.csv')
    write_csv(pd.DataFrame(grids),out/'训练侧步长筛选.csv');write_csv(pd.DataFrame(paths),out/'四十一点路径旁证.csv');write_csv(pd.DataFrame(quality),out/'固定诊断模型真实留出误差.csv')
    joblib.dump(systems,out/'Ridge谱分解.joblib')
    np.savez_compressed(out/'候选与预测.npz',spectra=spectra,origins=origins,raw_predictions=preds,origin_predictions=p0s,features=features,targets=targets,models=names)
    summary=tab.groupby(['scope','method']).agg(n=('row','size'),distance_reduction=('distance_reduction','mean'),cost=('C','mean'),nonzero=('nonzero','sum'),
        continuous_pass=('continuous_certificate_pass','sum'),PLS10_pass=(names[0]+'_pass','sum'),Ridge1000_pass=(names[1]+'_pass','sum'),Ridge100_pass=(names[2]+'_pass','sum'),
        PLS8_pass=(names[3]+'_pass','sum'),ExtraTrees_pass=(names[4]+'_pass','sum'),support_pass=('support_pass','sum')).reset_index();write_csv(summary,out/'方法汇总.csv')
    f=tab[tab.scope.eq('full_display')&tab.method.eq('continuous_ridge')];full=pd.DataFrame(np.array(spectra)[f.row],columns=features);full.insert(0,'beer',f.source_beer.to_numpy());full.insert(1,'status','statistical_candidate_not_implementable_recipe');write_csv(full,out/'11款连续参数约束统计候选.csv')
    assert hashes=={p.relative_to(ROOT).as_posix():sha256(p) for p in files}
    dump_json(out/'运行记录.json',dict(config=cfg,inputs=hashes,artifacts={p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file()},physical_feasibility_verified=False))
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':main()
