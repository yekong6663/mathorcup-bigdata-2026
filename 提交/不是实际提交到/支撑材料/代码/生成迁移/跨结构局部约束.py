"""源树叶交集+PLS8+连续Ridge约束；新冻结诊断不选点。"""
from pathlib import Path
import sys,json,copy
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,write_csv,dump_json,sha256
from 生成迁移.第三问延续创新 import affine_cell
from 生成迁移.连续Ridge约束迁移 import local_map,certify
from 生成迁移.有界生成对照 import support_scores
from 评分预测.基线流程 import make_model


def leaf_box(model,g,x0,T,lo,hi,u0):
    z=model[:-1].transform(x0[None])[0];zf=z.astype(np.float32)
    for tree in model['regressor'].estimators_:
        node=0
        while tree.tree_.feature[node]>=0:
            k=tree.tree_.feature[node];threshold=tree.tree_.threshold[node]
            left=bool(zf[k]<=threshold);nz=np.flatnonzero(T[k])
            if len(nz):
                assert len(nz)==1;j=nz[0];s=T[k,j];assert s>0
                gap=abs(threshold-z[k]);margin=min(gap/2,2e-6*(1+abs(threshold)))
                bound=u0[j]+(threshold+(-margin if left else margin)-z[k])/s
                if left:hi[j]=min(hi[j],bound)
                else:lo[j]=max(lo[j],bound)
            node=tree.tree_.children_left[node] if left else tree.tree_.children_right[node]
    assert np.all(lo<=u0+1e-10) and np.all(hi>=u0-1e-10)
    return lo,hi


def main():
    out=ROOT/'结果/A题/03_生成迁移/跨结构局部约束_v1';assert not out.exists();out.mkdir(parents=True)
    base=ROOT/'结果/A题/03_生成迁移/原量表与迁移_v1';prior=ROOT/'结果/A题/03_生成迁移/连续Ridge约束_v2'
    cfg=json.loads((prior/'运行记录.json').read_text(encoding='utf8'))['config']
    a=np.load(prior/'候选与预测.npz');fs=a['features'].tolist();ts=a['targets'].tolist();dp=[ts.index(t) for t in cfg['predicted_defects']]
    old=pd.read_csv(prior/'逐源对照.csv',dtype={'source_beer':str}).query("method=='continuous_ridge'")
    oc=json.loads((ROOT/'代码/A题/配置/第三问原量表与迁移.json').read_text(encoding='utf8'));locks=[fs.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']]
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer');y=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',dtype={'beer':str}).set_index('beer')
    systems=joblib.load(prior/'Ridge谱分解.joblib');rows=[];spectra=[];predictions=[];origins=[];logs=[];certs=[]
    sources=[Path(__file__),ROOT/'文档/03_第三问/A题_跨结构局部约束与八项修正协议.md',prior/'运行记录.json',prior/'候选与预测.npz']
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in sources}
    with threadpool_limits(limits=1):
        for run,rr in old.groupby('run'):
            b=joblib.load(base/'折内模型'/f'{run}.joblib');g=b['generator'];det=b['detector']
            pls=joblib.load(prior/'模型'/f'{run}_PLS10_constraint.joblib');ridge=joblib.load(prior/'模型'/f'{run}_Ridge1000_in_range.joblib')
            p8=joblib.load(prior/'模型'/f'{run}_PLS8_diagnostic.joblib');et=joblib.load(prior/'模型'/f'{run}_ExtraTrees_diagnostic.joblib')
            X=x.loc[b['train_beer'],fs].to_numpy(float);Y=y.loc[b['train_beer'],ts].to_numpy(float)
            p6=make_model(dict(cfg['heldout_pls_spec'],components=6)).fit(X,Y)
            rf=Pipeline(copy.deepcopy(ridge.steps[:-1])+[('regressor',RandomForestRegressor(n_estimators=160,min_samples_leaf=5,max_features=.7,random_state=2026102716,n_jobs=1))]).fit(X,Y)
            joblib.dump(p6,out/f'{run}_PLS6.joblib',compress=3);joblib.dump(rf,out/f'{run}_RandomForest.joblib',compress=3)
            models=[pls,ridge,p8,et,p6,rf];names=['PLS10','Ridge1000','PLS8_design','ExtraTrees_design','PLS6_new','RandomForest_new']
            lam,V,H=[systems[run][k] for k in ['lam','V','H']];P=g['pca'].components_;mu=g['centers']['Tripel'];inv=np.linalg.inv(g['covariance']);p=len(fs)
            valid=x.loc[b['valid_beer']];target=valid[valid.tasting_category_fine.eq('Tripel')]
            tu=g['scaler'].transform(g['imputer'].transform(target[fs].to_numpy(float))) if len(target) else None
            for r in rr.itertuples():
                x0=a['origins'][r.row];u0,lo,hi,B=affine_cell(pls,g,x0,locks)
                _,lr,hr,_=affine_cell(ridge,g,x0,locks);_,l8,h8,B8=affine_cell(p8,g,x0,locks)
                lo=np.maximum.reduce([lo,lr,l8]);hi=np.minimum.reduce([hi,hr,h8]);T=local_map(ridge,g,x0)
                lo,hi=leaf_box(et,g,x0,T,lo,hi,u0);free=np.flatnonzero(hi-lo>1e-12)
                z0=P@(u0-g['pca'].mean_)-mu;D0=float(z0@inv@z0/len(mu));q=(P.T@inv@P/len(mu)+np.eye(p)/p)[np.ix_(free,free)];lin=(2*P.T@inv@z0/len(mu))[free]
                def BA(alpha):return (V@(H/(lam[:,None]+alpha))).T@T
                alphas=list(np.geomspace(10,1000,9));delta=np.zeros(p);ok=False
                for k in range(24):
                    A=np.vstack([B[dp],B8[dp]]+[BA(t)[dp] for t in alphas])[:,free]
                    res=minimize(lambda v:D0+lin@v+v@q@v,np.zeros(len(free)),jac=lambda v:lin+2*q@v,
                        bounds=list(zip(lo[free]-u0[free],hi[free]-u0[free])),constraints=[{'type':'ineq','fun':lambda v:-A@v,'jac':lambda v:-A},
                        {'type':'ineq','fun':lambda v:r.budget-v@v/p,'jac':lambda v:-2*v/p}],method='SLSQP',options={'maxiter':800,'ftol':1e-12})
                    delta[:]=0;delta[free]=res.x
                    feasible=res.success and (A@res.x<=1e-7).all() and delta@delta/p<=r.budget+1e-7
                    ok,leaves,cuts,status=certify(lam,(V.T@T@delta)[:,None]*H[:,dp],10,1000,1e-7,24) if feasible else (False,[],[],'solver_failed')
                    logs.append(dict(run=run,beer=r.source_beer,round=k,success=bool(res.success),certificate=ok,status=status))
                    if ok or not cuts:break
                    alphas=sorted(set(alphas+cuts))
                choices=[];f0=np.array([m.predict(x0[None])[0] for m in models])
                sourceleaf=et['regressor'].apply(et[:-1].transform(x0[None]))
                for step in ([1,.75,.5,.25,0] if ok else [0]):
                    c=g['scaler'].inverse_transform((u0+step*delta)[None])[0] if step else x0.copy();c[locks]=x0[locks]
                    u=g['scaler'].transform(c[None])[0];v=u-u0;z=P@(u-g['pca'].mean_)-mu;D=float(z@inv@z/len(mu));C=float(v@v/p)
                    leafok=np.array_equal(et['regressor'].apply(et[:-1].transform(c[None])),sourceleaf)
                    if leafok and support_scores(det,c[None])[0]<=det['threshold'] and C<=r.budget+1e-7:choices.append((D+C,step,c,D,C))
                J,step,c,D,C=min(choices,key=lambda t:(t[0],t[1])) if choices else (D0,0,x0,D0,0)
                v=g['scaler'].transform(c[None])[0]-u0;passed,leaves,_,status=certify(lam,(V.T@T@v)[:,None]*H[:,dp],10,1000,1e-7,24)
                fp=np.array([m.predict(c[None])[0] for m in models]);dif=np.clip(fp,0,6)-np.clip(f0,0,6)
                row=dict(run=run,scope=r.scope,beer=r.source_beer,row=len(rows),source_prior_row=r.row,step=step,D=D,C=C,budget=r.budget,
                         distance_reduction=1-D/D0,nonzero=C>1e-12,meaningful_gain=1-D/D0>=.01,continuous_pass=passed,
                         tree_leaf_preserved=np.array_equal(et['regressor'].apply(et[:-1].transform(c[None])),sourceleaf),physical_verified=False)
                for i,name in enumerate(names):row[name+'_pass']=bool((dif[i,dp]<=1e-7).all());row[name+'_max_increase']=float(dif[i,dp].max())
                row['new_diagnostics_joint']=row['PLS6_new_pass'] and row['RandomForest_new_pass']
                for prefix,transform in [('full231',lambda z:z),('latent5',lambda z:z@P.T)]:
                    if tu is not None:
                        before=float(cdist(transform(u0[None]),transform(tu)).min());after=float(cdist(transform((u0+v)[None]),transform(tu)).min())
                        row[prefix+'_heldout_neighbor_before']=before;row[prefix+'_heldout_neighbor_after']=after;row[prefix+'_heldout_neighbor_change']=after-before
                for leaf in leaves:certs.append(dict(row=len(rows),**leaf))
                rows.append(row);spectra.append(c);origins.append(x0);predictions.append(fp)
            print(run,'完成',flush=True)
    frame=pd.DataFrame(rows);write_csv(frame,out/'逐源对照.csv');write_csv(pd.DataFrame(logs),out/'求解记录.csv');write_csv(pd.DataFrame(certs),out/'连续证书.csv')
    np.savez_compressed(out/'候选.npz',spectra=spectra,origins=origins,predictions=predictions,features=fs,targets=ts,models=names)
    held=frame[frame.scope.eq('heldout')];design=held[['PLS10_pass','PLS8_design_pass','ExtraTrees_design_pass','continuous_pass','tree_leaf_preserved']].all(axis=1)
    acceptance=bool(design.all() and held.meaningful_gain.sum()>=18 and held.new_diagnostics_joint.sum()>=18)
    dump_json(out/'结果汇总.json',dict(heldout=22,design_pass=int(design.sum()),nonzero=int(held.nonzero.sum()),meaningful_gain=int(held.meaningful_gain.sum()),
        distance_reduction=float(held.distance_reduction.mean()),PLS6_pass=int(held.PLS6_new_pass.sum()),RF_pass=int(held.RandomForest_new_pass.sum()),
        new_joint=int(held.new_diagnostics_joint.sum()),accepted_as_replacement=acceptance,external_validation=False,
        inputs=hashes,artifacts={f.name:sha256(f) for f in out.iterdir() if f.is_file()}))
    print((out/'结果汇总.json').read_text(encoding='utf8')[:600],flush=True)


if __name__=='__main__':main()
