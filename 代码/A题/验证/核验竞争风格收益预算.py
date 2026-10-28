"""独立计算预算取舍候选的距离、响应、证书及冻结判别结果。"""
from pathlib import Path
import sys,json
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,write_csv,dump_json
from 生成迁移.竞争风格约束迁移 import BASE,read_problem,load_run,case_geometry
from 生成迁移.有界生成对照 import support_scores


def main():
    cp=ROOT/'代码/A题/配置/第三问竞争风格收益预算.json'
    cfg=json.loads(cp.read_text(encoding='utf8'));out=ROOT/cfg['output_dir']
    parent=json.loads((ROOT/cfg['parent_config']).read_text(encoding='utf8'))
    manifest=json.loads((out/'求解记录.json').read_text(encoding='utf8'))
    for p,h in manifest['input_sha256'].items():assert sha256(ROOT/p)==h,p
    for p,h in manifest['artifacts'].items():assert sha256(out/p)==h,p
    old,fs,ts,ref,x,locks=read_problem(parent);z=np.load(out/'候选与画像.npz')
    tab=pd.read_csv(out/'逐源结果.csv',dtype={'beer':str});cert=pd.read_csv(out/'连续证书.csv')
    assert len(tab)==44 and not tab.duplicated(['run','beer','epsilon']).any()
    dp=[ts.index(t) for t in ['dms','X4vg','diacetyl','t2n','stale_hops']]
    diagnostics=[];max_error=0.;cert_count=0;tree_checks=0;judge_hash={};verified=[]
    for run,rows in tab.groupby('run'):
        state=load_run(run,x,fs);g=state['g'];state['dp']=dp
        train=x.loc[state['pack']['train_beer']];U=g['scaler'].transform(g['imputer'].transform(train[fs].to_numpy(float)))
        labels=train.tasting_category_fine.to_numpy();styles=sorted(set(labels));ti=styles.index('Tripel');other=[i for i in range(22) if i!=ti]
        mus=np.vstack([U[labels==s].sum(axis=0)/sum(labels==s) for s in styles])
        jp=BASE/'多风格特异性_v1/模型'/f'{run}.joblib';judge_hash[jp.relative_to(ROOT).as_posix()]=sha256(jp)
        judge=joblib.load(jp);assert judge['model'].classes_.tolist()==styles and judge['features']==fs
        assert set(judge['train_beer'])==set(state['pack']['train_beer'])
        target=U[labels=='Tripel'];dd=cdist(target,target)/np.sqrt(len(fs));np.fill_diagonal(dd,np.inf);cutoff=np.quantile(dd.min(axis=1),.9)
        for r in rows.itertuples():
            x0=z['origins'][r.row];c=z['spectra'][r.row];baseline=old['spectra'][r.old_row]
            np.testing.assert_array_equal(x0,old['origins'][r.old_row]);np.testing.assert_array_equal(c[locks],x0[locks])
            assert r.beer in state['pack']['valid_beer']
            if r.selection_reason!='supported_geometric_improvement':np.testing.assert_array_equal(c,baseline)
            geo=case_geometry(state,x0,baseline,locks,dp)
            uv=g['scaler'].transform(np.vstack([x0,c,baseline]));u0,u,ub=uv;delta=u-u0
            geom=(np.square(mus[other]-u).sum(axis=1)-np.square(mus[ti]-u).sum())/len(fs)
            oldgeom=(np.square(mus[other]-ub).sum(axis=1)-np.square(mus[ti]-ub).sum())/len(fs)
            np.testing.assert_allclose([r.worst_geometric_margin,r.old_worst_margin,r.geometric_gain],
                [geom.min(),oldgeom.min(),geom.min()-oldgeom.min()],atol=1e-12,rtol=0)
            inv=np.linalg.inv(g['covariance']);latent=g['pca'].transform(uv)-g['centers']['Tripel']
            Ds=np.einsum('ij,jk,ik->i',latent,inv,latent)/latent.shape[1];cost=np.square(delta).mean();tol=parent['constraint_tolerance']
            np.testing.assert_allclose([r.cost,r.D0,r.D,r.old_D,r.distance_reduction,r.actual_distance_reduction_loss],
                [cost,Ds[0],Ds[1],Ds[2],1-Ds[1]/Ds[0],(Ds[1]-Ds[2])/Ds[0]],atol=1e-10,rtol=0)
            assert cost<=r.budget+tol and cost>1e-12
            assert Ds[1]<=Ds[2]+r.epsilon*Ds[0]+parent['baseline_distance_slack']+tol
            assert geom.min()>=oldgeom.min()-tol
            assert (u>=geo['lo']-tol).all() and (u<=geo['hi']+tol).all()
            assert (abs(state['G']@u-state['offset'])<=abs(state['G']@u0-state['offset'])+tol).all()
            assert support_scores(state['pack']['detector'],c[None])[0]<=state['pack']['detector']['threshold']
            fp=np.array([m.predict(c[None])[0] for m in state['models']]);f0=np.array([m.predict(x0[None])[0] for m in state['models']])
            max_error=max(max_error,float(abs(fp-z['raw_predictions'][r.row]).max()))
            np.testing.assert_allclose(fp,z['raw_predictions'][r.row],rtol=0,atol=1e-12)
            np.testing.assert_allclose(f0,z['origin_predictions'][r.row],rtol=0,atol=1e-12)
            assert (np.clip(fp,0,6)[:,dp]-np.clip(f0,0,6)[:,dp]<=tol).all()
            for k in [3,5]:
                m=state['models'][k];leaves=m['regressor'].apply(m[:-1].transform(np.vstack([x0,c])))
                np.testing.assert_array_equal(leaves[0],leaves[1]);tree_checks+=1
            lam,V,H=[state['system'][s] for s in ['lam','V','H']];h=(V.T@geo['T']@delta)[:,None]*H[:,dp]
            for j in range(5):
                cc=cert[cert.row.eq(r.row)&cert.target_index.eq(j)].sort_values('alpha_left')
                assert len(cc)>0 and abs(cc.alpha_left.iloc[0]-10)<1e-12 and abs(cc.alpha_right.iloc[-1]-1000)<1e-12
                np.testing.assert_allclose(cc.alpha_left.iloc[1:],cc.alpha_right.iloc[:-1],atol=1e-12,rtol=0)
                aa=cc.alpha_left.to_numpy();bb=cc.alpha_right.to_numpy()
                qa=(h[:,j,None]/(lam[:,None]+aa)).sum(axis=0);qb=(h[:,j,None]/(lam[:,None]+bb)).sum(axis=0)
                second=2*(abs(h[:,j,None])/(lam[:,None]+aa)**3).sum(axis=0)
                upper=np.maximum(qa,qb)+second*(bb-aa)**2/8
                np.testing.assert_allclose(upper,cc.upper_bound,atol=1e-12,rtol=0)
                assert (upper<=parent['certificate_tolerance']+1e-12).all();cert_count+=len(cc)
            ps,pc,pb=judge['model'].predict_proba(uv);margin=lambda a:float(a[ti]-a[other].max())
            nn=cdist(uv,target).min(axis=1)/np.sqrt(len(fs))
            diagnostics.append(dict(row=r.row,run=run,beer=r.beer,epsilon=r.epsilon,source_tripel_score=ps[ti],
                candidate_tripel_score=pc[ti],baseline_tripel_score=pb[ti],source_margin=margin(ps),
                candidate_margin=margin(pc),baseline_margin=margin(pb),margin_gain_vs_baseline=margin(pc)-margin(pb),
                candidate_class=styles[int(pc.argmax())],baseline_class=styles[int(pb.argmax())],
                target_nn=nn[1],baseline_target_nn=nn[2],target_nn_cutoff=cutoff,target_support=bool(nn[1]<=cutoff),
                source_target_nn=nn[0],candidate_score_gain_vs_source=pc[ti]-ps[ti]))
            verified.append(dict(row=r.row,hard_pass_independently_verified=True))
        print(run,'收益预算候选核验完成',flush=True)
    diag=pd.DataFrame(diagnostics);combined=tab.merge(diag,on=['row','run','beer','epsilon'],validate='one_to_one')
    summary=[];checks=[]
    for eps,d in combined.groupby('epsilon'):
        assert len(d)==22 and d.beer.nunique()==11
        m_tol=cfg['diagnostic_margin_tolerance'];acc=parent['acceptance']
        row=dict(epsilon=eps,units=22,unique_beers=11,hard_pass=22,geometric_improved=int(d.geometric_gain.ge(acc['minimum_training_margin_gain']).sum()),
            geometric_gain_mean=float(d.geometric_gain.mean()),distance_reduction_mean=float(d.distance_reduction.mean()),
            distance_loss_mean=float(d.actual_distance_reduction_loss.mean()),cost_mean=float(d.cost.mean()),
            tripel_score_mean=float(d.candidate_tripel_score.mean()),baseline_tripel_score_mean=float(d.baseline_tripel_score.mean()),
            margin_mean=float(d.candidate_margin.mean()),margin_improved=int(d.margin_gain_vs_baseline.gt(m_tol).sum()),
            margin_worse=int(d.margin_gain_vs_baseline.lt(-m_tol).sum()),tripel_classes=int(d.candidate_class.eq('Tripel').sum()),
            baseline_tripel_classes=int(d.baseline_class.eq('Tripel').sum()),target_support=int(d.target_support.sum()),
            solver_failed=int((~d.solver_completed).sum()))
        tests=dict(hard_conditions_all22=True,geometric_improved=row['geometric_improved']>=acc['minimum_geometrically_improved_units'],
            diagnostic_margin_improved=row['margin_improved']>=acc['minimum_diagnostic_margin_improved_units'],
            diagnostic_score_mean_not_decrease=row['tripel_score_mean']>=row['baseline_tripel_score_mean'],
            diagnostic_class_count_not_decrease=row['tripel_classes']>=row['baseline_tripel_classes'])
        row['accepted_for_full_display']=all(tests.values());summary.append(row)
        checks.extend(dict(epsilon=eps,criterion=k,passed=bool(v)) for k,v in tests.items())
    summary=pd.DataFrame(summary);accepted=summary.loc[summary.accepted_for_full_display,'epsilon'].tolist()
    write_csv(diag,out/'冻结判别与目标支持.csv');write_csv(summary,out/'方法汇总.csv');write_csv(pd.DataFrame(checks),out/'固定门槛验收.csv')
    profiles=tab[['row','run','beer','epsilon']].copy()
    profiles=pd.concat([profiles,pd.DataFrame(np.clip(z['raw_predictions'][:,0,:],0,6),columns=ts)],axis=1)
    write_csv(profiles,out/'同谱50维画像.csv')
    assert all(sha256(ROOT/p)==h for p,h in manifest['input_sha256'].items())
    dump_json(out/'独立核验与取舍.json',dict(status='passed',candidate_rows=44,prediction_values=int(z['raw_predictions'].size),
        prediction_max_error=max_error,tree_leaf_checks=tree_checks,certificate_intervals_checked=cert_count,
        selected_epsilon=min(accepted) if accepted else None,eligible_for_full_display=bool(accepted),
        diagnostic_used_only_after_candidate_freeze=True,diagnostic_model_sha256=judge_hash,
        input_hashes_unchanged=True,physical_unknowns_heldout=44,physical_joint_guarantee_lower_bound=0,
        verifier_sha256=sha256(Path(__file__)),artifacts={p.name:sha256(p) for p in
            [out/'方法汇总.csv',out/'冻结判别与目标支持.csv',out/'同谱50维画像.csv',out/'固定门槛验收.csv']}))
    print(summary.to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
