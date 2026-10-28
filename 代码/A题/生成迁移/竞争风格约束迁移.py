"""在旧六模型可行候选上最大化训练多风格中心余量；不使用判别器选点。"""
from pathlib import Path
import sys,json
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,write_csv,dump_json,git_head
from 生成迁移.第三问延续创新 import affine_cell
from 生成迁移.连续Ridge约束迁移 import local_map,certify
from 生成迁移.跨结构局部约束 import leaf_box
from 生成迁移.有界生成对照 import support_scores

BASE=ROOT/'结果/A题/03_生成迁移'
CP=ROOT/'代码/A题/配置/第三问竞争风格约束迁移.json'
NAMES=['PLS10','Ridge1000','PLS8','ExtraTrees','PLS6','RandomForest']


def read_problem(cfg):
    prior=ROOT/cfg['baseline_dir']
    arc=np.load(prior/'候选与响应.npz')
    fs,ts=arc['features'].tolist(),arc['targets'].tolist()
    ref=pd.read_csv(prior/'逐源对照.csv',dtype={'beer':str}).query("variant == 'fixed_six_panel'")
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    oc=json.loads((ROOT/'代码/A题/配置/第三问原量表与迁移.json').read_text(encoding='utf8'))
    locks=[fs.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']]
    return arc,fs,ts,ref,x,locks


def load_run(run,x,fs):
    pack=joblib.load(BASE/'原量表与迁移_v1/折内模型'/f'{run}.joblib');g=pack['generator']
    assert not set(pack['train_beer'])&set(pack['valid_beer'])
    modelpaths=[BASE/'连续Ridge约束_v2/模型'/f'{run}_{n}.joblib' for n in
        ['PLS10_constraint','Ridge1000_in_range','PLS8_diagnostic','ExtraTrees_diagnostic']]
    modelpaths += [BASE/'跨结构局部约束_v1'/f'{run}_{n}.joblib' for n in ['PLS6','RandomForest']]
    models=[joblib.load(p) for p in modelpaths]
    train=x.loc[pack['train_beer']]
    U=g['scaler'].transform(g['imputer'].transform(train[fs].to_numpy(float)))
    labels=train.tasting_category_fine.to_numpy();styles=sorted(set(labels));assert len(styles)==22
    centers=np.array([U[labels==s].mean(axis=0) for s in styles]);target=centers[styles.index('Tripel')]
    competitors=[s for s in styles if s!='Tripel'];other=centers[[styles.index(s) for s in competitors]]
    W=2*(target-other)/len(fs);b=(np.square(other).sum(axis=1)-target@target)/len(fs)
    fits=pd.read_csv(BASE/'专项意见补充诊断_v1/经验代理拟合.csv')
    members=pd.read_csv(BASE/'专项意见补充诊断_v1/聚合代理固定字段.csv')
    G=[];offset=[]
    for aggregate in ['acids_sum','sulfur_sum']:
        f=fits[fits.run.eq(run)&fits['aggregate'].eq(aggregate)].iloc[0]
        js=[fs.index(v) for v in members.loc[members['aggregate'].eq(aggregate),'feature']]
        v=np.zeros(len(fs));v[fs.index(aggregate)]=1.;v[js]=-f.slope/np.sqrt(len(js))
        G.append(v);offset.append(f.intercept)
    system=joblib.load(BASE/'连续Ridge约束_v2/Ridge谱分解.joblib')[run]
    return dict(pack=pack,g=g,models=models,W=W,b=b,competitors=competitors,centers=centers,styles=styles,
                counts=[int(sum(labels==s)) for s in styles],G=np.array(G),offset=np.array(offset),system=system)


def case_geometry(state,x0,old,locks,dp):
    g,models=state['g'],state['models'];u0,lo,hi,B=affine_cell(models[0],g,x0,locks);design=[B[dp]]
    for k in [1,2,4]:
        _,l,h,bb=affine_cell(models[k],g,x0,locks);lo=np.maximum(lo,l);hi=np.minimum(hi,h)
        if k!=1:design.append(bb[dp])
    T=local_map(models[1],g,x0)
    for k in [3,5]:lo,hi=leaf_box(models[k],g,x0,T,lo,hi,u0)
    free=np.flatnonzero(hi-lo>1e-12)
    ub=g['scaler'].transform(old[None])[0]
    assert ((ub>=lo-1e-7)&(ub<=hi+1e-7)).all()
    P=g['pca'].components_;inv=np.linalg.inv(g['covariance']);mu=g['centers']['Tripel']
    z0=P@(u0-g['pca'].mean_)-mu;Q=P.T@inv@P/len(mu);lin=2*P.T@inv@z0/len(mu)
    D0=float(z0@inv@z0/len(mu));dold=ub-u0;Dold=float(D0+lin@dold+dold@Q@dold)
    return dict(u0=u0,ub=ub,lo=lo,hi=hi,free=free,design=design,T=T,Q=Q,lin=lin,D0=D0,Dold=Dold,
        e0=state['G']@u0-state['offset'],old_margin=float((state['W']@ub+state['b']).min()))


def solve(state,geo,budget,cfg,run,beer):
    free=geo['free'];p=len(geo['u0']);k=len(free);logs=[]
    if not k:return geo['ub']-geo['u0'],logs,False
    lam,V,H=[state['system'][s] for s in ['lam','V','H']]
    dp=state['dp'];T=geo['T'];tol=cfg['constraint_tolerance']
    def BA(alpha):return (V@(H/(lam[:,None]+alpha))).T@T
    Q=geo['Q'][np.ix_(free,free)];lin=geo['lin'][free];GG=state['G'][:,free]
    W=state['W'][:,free];m0=state['W']@geo['u0']+state['b'];e0=geo['e0']
    oldd=(geo['ub']-geo['u0'])[free];init=np.r_[oldd,geo['old_margin']]
    bounds=list(zip(geo['lo'][free]-geo['u0'][free],geo['hi'][free]-geo['u0'][free]))+[(None,None)]
    alphas=list(np.geomspace(10,1000,cfg['initial_alpha_count']))
    chosen=None;tstar=None
    for stage in [1,2]:
        success=False
        for round_id in range(cfg['max_cut_rounds']):
            A=np.vstack(geo['design']+[BA(a)[dp] for a in alphas])[:,free]
            pad=lambda M:np.column_stack([M,np.zeros(len(M))])
            cons=[dict(type='ineq',fun=lambda v:-A@v[:k],jac=lambda v:pad(-A)),
                dict(type='ineq',fun=lambda v:budget-v[:k]@v[:k]/p,jac=lambda v:np.r_[-2*v[:k]/p,0]),
                dict(type='ineq',fun=lambda v:abs(e0)-e0-GG@v[:k],jac=lambda v:pad(-GG)),
                dict(type='ineq',fun=lambda v:abs(e0)+e0+GG@v[:k],jac=lambda v:pad(GG)),
                dict(type='ineq',fun=lambda v:geo['Dold']+cfg['baseline_distance_slack']-geo['D0']-lin@v[:k]-v[:k]@Q@v[:k],
                     jac=lambda v:np.r_[-lin-2*Q@v[:k],0]),
                dict(type='ineq',fun=lambda v:m0+W@v[:k]-v[-1],jac=lambda v:np.column_stack([W,-np.ones(len(W))]))]
            if stage==1:
                fun=lambda v:-v[-1];jac=lambda v:np.r_[np.zeros(k),-1.]
            else:
                cons.append(dict(type='ineq',fun=lambda v:v[-1]-tstar+cfg['stage2_margin_tolerance'],jac=lambda v:np.r_[np.zeros(k),1.]))
                fun=lambda v:geo['D0']+lin@v[:k]+v[:k]@Q@v[:k]+v[:k]@v[:k]/p
                jac=lambda v:np.r_[lin+2*Q@v[:k]+2*v[:k]/p,0]
            res=minimize(fun,init,jac=jac,bounds=bounds,constraints=cons,method='SLSQP',options=cfg['solver'])
            violation=max([0.]+[float(-np.min(c['fun'](res.x))) for c in cons]+
                [float(np.max(geo['lo'][free]-geo['u0'][free]-res.x[:k])),float(np.max(res.x[:k]-geo['hi'][free]+geo['u0'][free]))])
            delta=np.zeros(p);delta[free]=res.x[:k]
            feasible=bool(res.success and np.isfinite(res.x).all() and violation<=tol)
            ok,_,cuts,status=certify(lam,(V.T@T@delta)[:,None]*H[:,dp],10,1000,cfg['certificate_tolerance'],
                cfg['certificate_max_depth']) if feasible else (False,[],[],'solver_failed')
            logs.append(dict(run=run,beer=beer,stage=stage,round=round_id,solver_success=bool(res.success),
                iterations=int(res.nit),message=str(res.message),violation=violation,certificate=ok,status=status,
                worst_geometric_margin=float((m0+W@res.x[:k]).min()),alpha_nodes=json.dumps(alphas)))
            if ok:
                success=True;chosen=delta.copy();init=res.x.copy();tstar=float((m0+W@res.x[:k]).min()) if stage==1 else tstar
                break
            if not cuts:break
            alphas=sorted(set(alphas+cuts));init=res.x.copy()
        if not success:
            return geo['ub']-geo['u0'],logs,False
    return chosen,logs,True


def assess(state,geo,c,x0,locks,budget,cfg):
    g=state['g'];u=g['scaler'].transform(c[None])[0];d=u-geo['u0'];p=len(u)
    fp=np.array([m.predict(c[None])[0] for m in state['models']])
    f0=np.array([m.predict(x0[None])[0] for m in state['models']]);dp=state['dp']
    lam,V,H=[state['system'][s] for s in ['lam','V','H']]
    certified,leaves,_,status=certify(lam,(V.T@geo['T']@d)[:,None]*H[:,dp],10,1000,cfg['certificate_tolerance'],cfg['certificate_max_depth'])
    residual=state['G']@u-state['offset'];margin=state['W']@u+state['b']
    D=float(geo['D0']+geo['lin']@d+d@geo['Q']@d);cost=float(d@d/p);tol=cfg['constraint_tolerance']
    rec=dict(cost=cost,budget=budget,D=D,D0=geo['D0'],old_D=geo['Dold'],distance_reduction=1-D/geo['D0'],
        worst_geometric_margin=float(margin.min()),old_worst_margin=geo['old_margin'],geometric_gain=float(margin.min()-geo['old_margin']),
        worst_competitor=state['competitors'][int(margin.argmin())],nonzero=cost>1e-12,
        budget_pass=cost<=budget+tol,old_distance_preserved=D<=geo['Dold']+cfg['baseline_distance_slack']+tol,
        local_region_pass=bool(((u>=geo['lo']-tol)&(u<=geo['hi']+tol)).all()),
        locked_max_change=float(abs(c[locks]-x0[locks]).max()),
        acid_nonincrease=bool(abs(residual[0])<=abs(geo['e0'][0])+tol),
        sulfur_nonincrease=bool(abs(residual[1])<=abs(geo['e0'][1])+tol),
        six_model_joint=bool((np.clip(fp,0,6)[:,dp]-np.clip(f0,0,6)[:,dp]<=tol).all()),
        continuous_pass=certified,certificate_status=status,
        support_pass=bool(support_scores(state['pack']['detector'],c[None])[0]<=state['pack']['detector']['threshold']),
        physical_verified=False)
    rec['hard_pass']=bool(all(rec[s] for s in ['nonzero','budget_pass','old_distance_preserved','local_region_pass',
        'acid_nonincrease','sulfur_nonincrease','six_model_joint','continuous_pass','support_pass']) and rec['locked_max_change']==0 and rec['geometric_gain']>=-tol)
    return rec,fp,f0,leaves


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cfg=json.loads(CP.read_text(encoding='utf8'));out=ROOT/cfg['output_dir'];assert not out.exists()
    arc,fs,ts,ref,x,locks=read_problem(cfg)
    paths=[CP,Path(__file__),ROOT/cfg['baseline_dir']/'候选与响应.npz',ROOT/cfg['baseline_dir']/'逐源对照.csv',
        ROOT/'赛题/A题/附件/1.csv',ROOT/'代码/A题/配置/第三问原量表与迁移.json',
        BASE/'专项意见补充诊断_v1/经验代理拟合.csv',BASE/'专项意见补充诊断_v1/聚合代理固定字段.csv',BASE/'连续Ridge约束_v2/Ridge谱分解.joblib']
    for run in ref.run.unique():
        paths.append(BASE/'原量表与迁移_v1/折内模型'/f'{run}.joblib')
        paths.extend(BASE/'连续Ridge约束_v2/模型'/f'{run}_{n}.joblib' for n in ['PLS10_constraint','Ridge1000_in_range','PLS8_diagnostic','ExtraTrees_diagnostic'])
        paths.extend(BASE/'跨结构局部约束_v1'/f'{run}_{n}.joblib' for n in ['PLS6','RandomForest'])
    paths.extend(ROOT/'代码/A题/生成迁移'/n for n in ['第三问延续创新.py','连续Ridge约束迁移.py','跨结构局部约束.py','有界生成对照.py'])
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    rows=[];spectra=[];origins=[];preds=[];p0s=[];logs=[];certs=[];trials=[];centers=[];stage_deltas=[]
    for run,rr in ref.groupby('run'):
        state=load_run(run,x,fs);state['dp']=[ts.index(t) for t in ['dms','X4vg','diacetyl','t2n','stale_hops']]
        for s,n,mu in zip(state['styles'],state['counts'],state['centers']):
            centers.append(dict(run=run,style=s,n_train=n,**dict(zip(fs,mu))))
        for r in rr.itertuples():
            x0=arc['origins'][r.row];old=arc['spectra'][r.row];geo=case_geometry(state,x0,old,locks,state['dp'])
            oldrec,_,_,_=assess(state,geo,old,x0,locks,r.budget,cfg);assert oldrec['hard_pass'],(run,r.beer,oldrec)
            delta,log,solved=solve(state,geo,r.budget,cfg,run,r.beer);logs.extend(log);stage_deltas.append(delta)
            selected=old.copy();chosen_beta=0.
            for beta in cfg['backtracking'] if solved else [0.]:
                u=geo['ub']+beta*(geo['u0']+delta-geo['ub'])
                c=state['g']['scaler'].inverse_transform(u[None])[0] if beta else old.copy();c[locks]=x0[locks]
                rec,_,_,_=assess(state,geo,c,x0,locks,r.budget,cfg)
                trials.append(dict(run=run,beer=r.beer,beta=beta,**rec))
                if rec['hard_pass']:selected=c;chosen_beta=beta;break
            for variant,c in [('frozen_six_panel',old),('competitive_centroid',selected)]:
                rec,fp,f0,leaves=assess(state,geo,c,x0,locks,r.budget,cfg)
                row=len(rows);rows.append(dict(row=row,run=run,beer=r.beer,variant=variant,old_row=int(r.row),
                    solver_completed=solved,selected_beta=chosen_beta if variant=='competitive_centroid' else 0.,**rec))
                spectra.append(c);origins.append(x0);preds.append(fp);p0s.append(f0)
                certs.extend(dict(row=row,**leaf) for leaf in leaves)
            print(run,r.beer,'几何增益',round(rows[-1]['geometric_gain'],6),'beta',chosen_beta,flush=True)
    assert len(rows)==44 and all(sha256(ROOT/p)==h for p,h in hashes.items())
    out.mkdir(parents=True)
    for name,data in [('逐源结果',rows),('求解记录',logs),('回溯记录',trials),('连续证书',certs),('训练风格中心',centers)]:
        write_csv(pd.DataFrame(data),out/f'{name}.csv')
    np.savez_compressed(out/'候选与画像.npz',spectra=spectra,origins=origins,raw_predictions=preds,
        origin_predictions=p0s,features=fs,targets=ts,models=NAMES,solver_deltas=stage_deltas)
    dump_json(out/'求解记录.json',dict(status='frozen_before_multiclass_diagnosis',config=cfg,input_sha256=hashes,
        git_baseline=git_head(),classifiers_used_in_solver=False,model_refit=False,physical_evidence_added=False,
        artifacts={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
