"""冻结新谱后独立复算几何、预测、证书，最后调用未进求解的风格诊断。"""
from pathlib import Path
import sys,json
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,write_csv,dump_json
from 生成迁移.竞争风格约束迁移 import BASE,CP,read_problem,load_run,case_geometry
from 生成迁移.有界生成对照 import support_scores


def main():
    cfg=json.loads(CP.read_text(encoding='utf8'));out=ROOT/cfg['output_dir']
    manifest=json.loads((out/'求解记录.json').read_text(encoding='utf8'))
    for p,h in manifest['input_sha256'].items():assert sha256(ROOT/p)==h,p
    for p,h in manifest['artifacts'].items():assert sha256(out/p)==h,p
    old,fs,ts,ref,x,locks=read_problem(cfg)
    z=np.load(out/'候选与画像.npz');tab=pd.read_csv(out/'逐源结果.csv',dtype={'beer':str})
    centers=pd.read_csv(out/'训练风格中心.csv');cert=pd.read_csv(out/'连续证书.csv')
    assert len(tab)==44 and tab.row.is_unique and z['spectra'].shape==(44,231)
    assert not tab.duplicated(['run','beer','variant']).any()
    dp=[ts.index(t) for t in ['dms','X4vg','diacetyl','t2n','stale_hops']]
    diagnostics=[];probs=[];max_error=0.;cert_count=0;tree_checks=0;judge_hash={}
    for run,rows in tab.groupby('run'):
        state=load_run(run,x,fs);g=state['g'];state['dp']=dp
        train=x.loc[state['pack']['train_beer']]
        U=g['scaler'].transform(g['imputer'].transform(train[fs].to_numpy(float)))
        styles=state['styles'];mus=np.vstack([U[train.tasting_category_fine.eq(s)].sum(axis=0)/sum(train.tasting_category_fine.eq(s)) for s in styles])
        np.testing.assert_allclose(centers[centers.run.eq(run)].set_index('style').loc[styles,fs],mus,atol=1e-12)
        ti=styles.index('Tripel');others=[i for i in range(len(styles)) if i!=ti]
        jp=BASE/'多风格特异性_v1/模型'/f'{run}.joblib';judge_hash[jp.relative_to(ROOT).as_posix()]=sha256(jp)
        judge=joblib.load(jp)
        assert judge['features']==fs and judge['model'].classes_.tolist()==styles
        assert set(judge['train_beer'])==set(state['pack']['train_beer'])
        realT=U[train.tasting_category_fine.eq('Tripel')];dist=cdist(realT,realT)/np.sqrt(len(fs));np.fill_diagonal(dist,np.inf)
        cutoff=np.quantile(dist.min(axis=1),.9)
        np.testing.assert_allclose(cutoff,judge['target_nn_cutoff'],atol=1e-12)
        for r in rows.itertuples():
            x0=z['origins'][r.row];c=z['spectra'][r.row];baseline=old['spectra'][r.old_row]
            np.testing.assert_array_equal(x0,old['origins'][r.old_row])
            if r.variant=='frozen_six_panel':np.testing.assert_array_equal(c,baseline)
            assert r.beer in state['pack']['valid_beer']
            np.testing.assert_array_equal(c[locks],x0[locks])
            geo=case_geometry(state,x0,baseline,locks,dp)
            uv=g['scaler'].transform(np.vstack([x0,c,baseline]));u0,u,ub=uv;delta=u-u0
            geom=(np.square(mus[others]-u).sum(axis=1)-np.square(mus[ti]-u).sum())/len(fs)
            oldgeom=(np.square(mus[others]-ub).sum(axis=1)-np.square(mus[ti]-ub).sum())/len(fs)
            np.testing.assert_allclose([r.worst_geometric_margin,r.old_worst_margin,r.geometric_gain],
                [geom.min(),oldgeom.min(),geom.min()-oldgeom.min()],atol=1e-12,rtol=0)
            inv=np.linalg.inv(g['covariance']);latent=g['pca'].transform(uv)-g['centers']['Tripel']
            Ds=np.einsum('ij,jk,ik->i',latent,inv,latent)/latent.shape[1]
            cost=np.square(delta).mean();tol=cfg['constraint_tolerance']
            np.testing.assert_allclose([r.cost,r.D0,r.D,r.old_D,r.distance_reduction],
                [cost,Ds[0],Ds[1],Ds[2],1-Ds[1]/Ds[0]],atol=1e-10,rtol=0)
            assert cost<=r.budget+tol and cost>1e-12 and Ds[1]<=Ds[2]+cfg['baseline_distance_slack']+tol
            assert (u>=geo['lo']-tol).all() and (u<=geo['hi']+tol).all()
            before=state['G']@u0-state['offset'];after=state['G']@u-state['offset']
            assert (abs(after)<=abs(before)+tol).all()
            assert support_scores(state['pack']['detector'],c[None])[0]<=state['pack']['detector']['threshold']
            fp=np.array([m.predict(c[None])[0] for m in state['models']]);f0=np.array([m.predict(x0[None])[0] for m in state['models']])
            max_error=max(max_error,float(abs(fp-z['raw_predictions'][r.row]).max()))
            np.testing.assert_allclose(fp,z['raw_predictions'][r.row],rtol=0,atol=1e-12)
            np.testing.assert_allclose(f0,z['origin_predictions'][r.row],rtol=0,atol=1e-12)
            assert (np.clip(fp,0,6)[:,dp]-np.clip(f0,0,6)[:,dp]<=tol).all()
            for k in [3,5]:
                m=state['models'][k];leaves=m['regressor'].apply(m[:-1].transform(np.vstack([x0,c])))
                np.testing.assert_array_equal(leaves[0],leaves[1]);tree_checks+=1
            lam,V,H=[state['system'][s] for s in ['lam','V','H']]
            h=(V.T@geo['T']@delta)[:,None]*H[:,dp]
            for j in range(5):
                cc=cert[cert.row.eq(r.row)&cert.target_index.eq(j)].sort_values('alpha_left')
                assert len(cc)>0 and abs(cc.alpha_left.iloc[0]-10)<1e-12 and abs(cc.alpha_right.iloc[-1]-1000)<1e-12
                np.testing.assert_allclose(cc.alpha_left.iloc[1:],cc.alpha_right.iloc[:-1],rtol=0,atol=1e-12)
                aa=cc.alpha_left.to_numpy();bb=cc.alpha_right.to_numpy()
                qa=(h[:,j,None]/(lam[:,None]+aa)).sum(axis=0);qb=(h[:,j,None]/(lam[:,None]+bb)).sum(axis=0)
                second=2*(abs(h[:,j,None])/(lam[:,None]+aa)**3).sum(axis=0)
                upper=np.maximum(qa,qb)+second*(bb-aa)**2/8
                np.testing.assert_allclose(upper,cc.upper_bound,atol=1e-12,rtol=0)
                assert (upper<=cfg['certificate_tolerance']+1e-12).all();cert_count+=len(cc)
            ps,pc,pb=judge['model'].predict_proba(uv);probs.append(pc)
            margin=lambda a:float(a[ti]-a[others].max())
            nearest=cdist(uv,realT).min(axis=1)/np.sqrt(len(fs))
            diagnostics.append(dict(row=r.row,run=run,beer=r.beer,variant=r.variant,
                source_tripel_score=ps[ti],candidate_tripel_score=pc[ti],baseline_tripel_score=pb[ti],
                score_gain_vs_baseline=pc[ti]-pb[ti],source_margin=margin(ps),candidate_margin=margin(pc),
                baseline_margin=margin(pb),margin_gain_vs_baseline=margin(pc)-margin(pb),
                candidate_class=styles[int(pc.argmax())],baseline_class=styles[int(pb.argmax())],
                target_nn=nearest[1],baseline_target_nn=nearest[2],target_nn_cutoff=cutoff,
                target_support=bool(nearest[1]<=cutoff),baseline_target_support=bool(nearest[2]<=cutoff)))
        print(run,'独立约束与判别核验完成',flush=True)
    diag=pd.DataFrame(diagnostics)
    summary=tab.groupby('variant').agg(units=('row','size'),hard_pass=('hard_pass','sum'),
        meaningful_geometry=('geometric_gain',lambda s:int((s>=cfg['acceptance']['minimum_training_margin_gain']).sum())),
        geometry_gain_mean=('geometric_gain','mean'),distance_reduction=('distance_reduction','mean'),cost_mean=('cost','mean')).reset_index()
    dd=diag.groupby('variant').agg(tripel_score_mean=('candidate_tripel_score','mean'),margin_mean=('candidate_margin','mean'),
        margin_improved_vs_baseline=('margin_gain_vs_baseline',lambda s:int((s>1e-12).sum())),
        tripel_class=('candidate_class',lambda s:int(s.eq('Tripel').sum())),target_support=('target_support','sum')).reset_index()
    summary=summary.merge(dd,on='variant',validate='one_to_one')
    nr=summary.set_index('variant').loc['competitive_centroid'];oldr=summary.set_index('variant').loc['frozen_six_panel']
    acc=cfg['acceptance'];checks=dict(hard_conditions_all22=bool(nr.hard_pass==22),
        sufficient_geometric_improvement=bool(nr.meaningful_geometry>=acc['minimum_geometrically_improved_units']),
        sufficient_diagnostic_margin_improvement=bool(nr.margin_improved_vs_baseline>=acc['minimum_diagnostic_margin_improved_units']),
        diagnostic_score_mean_not_decrease=bool(nr.tripel_score_mean>=oldr.tripel_score_mean),
        diagnostic_tripel_count_not_decrease=bool(nr.tripel_class>=oldr.tripel_class))
    write_csv(diag,out/'冻结判别与目标支持.csv');write_csv(summary,out/'方法汇总.csv')
    mainpred=np.clip(z['raw_predictions'][:,0,:],0,6)
    profiles=pd.DataFrame(mainpred,columns=ts);profiles.insert(0,'row',tab.row.to_numpy());profiles.insert(1,'variant',tab.variant.to_numpy())
    profiles.insert(2,'run',tab.run.to_numpy());profiles.insert(3,'beer',tab.beer.to_numpy());write_csv(profiles,out/'同谱50维画像.csv')
    assert all(sha256(ROOT/p)==h for p,h in manifest['input_sha256'].items())
    dump_json(out/'独立核验与取舍.json',dict(status='passed',candidate_rows=44,prediction_values=int(z['raw_predictions'].size),
        prediction_max_error=max_error,tree_leaf_checks=tree_checks,certificate_intervals_checked=cert_count,
        acceptance_checks=checks,eligible_for_full_display=all(checks.values()),
        decision='eligible_for_full_display' if all(checks.values()) else 'retain_as_comparison_do_not_replace_primary',
        diagnostic_used_only_after_candidate_freeze=True,diagnostic_model_sha256=judge_hash,
        input_hashes_unchanged=True,physical_unknowns_heldout=44,physical_joint_guarantee_lower_bound=0,
        verifier_sha256=sha256(Path(__file__)),artifacts={p.name:sha256(p) for p in
            [out/'方法汇总.csv',out/'冻结判别与目标支持.csv',out/'同谱50维画像.csv']}))
    print(summary.to_string(index=False));print(checks)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
