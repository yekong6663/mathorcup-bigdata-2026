"""直接复算双经验残差、六模型响应、树叶恒等与连续参数证书。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json
from 生成迁移.第三问延续创新 import affine_cell
from 生成迁移.连续Ridge约束迁移 import local_map
from 生成迁移.有界生成对照 import support_scores


def main():
    base=ROOT/'结果/A题/03_生成迁移';out=base/'双耦合与固定面板_v1';prior=base/'连续Ridge约束_v2'
    rec=json.loads((out/'运行记录.json').read_text(encoding='utf-8'));cfg=rec['config']
    assert all(sha256(ROOT/k)==v for k,v in rec['inputs'].items())
    assert all(sha256(out/k)==v for k,v in rec['artifacts'].items())
    tab=pd.read_csv(out/'逐源对照.csv',dtype={'beer':str});z=np.load(out/'候选与响应.npz')
    old=np.load(prior/'候选与预测.npz');fs=z['features'].tolist();ts=z['targets'].tolist()
    dp=[ts.index(t) for t in ['dms','X4vg','diacetyl','t2n','stale_hops']]
    oc=json.loads((ROOT/'代码/A题/配置/第三问原量表与迁移.json').read_text(encoding='utf-8'))
    locks=[fs.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']]
    fits=pd.read_csv(base/'专项意见补充诊断_v1/经验代理拟合.csv')
    members=pd.read_csv(base/'专项意见补充诊断_v1/聚合代理固定字段.csv')
    residuals=pd.read_csv(out/'双经验残差.csv');styles=pd.read_csv(out/'风格判别逐项.csv')
    certificates=pd.read_csv(out/'连续证书.csv');systems=joblib.load(prior/'Ridge谱分解.joblib')
    max_prediction=0.;max_upper=0.;leaf_count=0;tree_checks=0
    with threadpool_limits(limits=1):
        for run,part in tab.groupby('run'):
            pack=joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib');g=pack['generator']
            assert not set(pack['train_beer'])&set(pack['valid_beer']) and set(part.beer)<=set(pack['valid_beer'])
            models=[joblib.load(prior/'模型'/f'{run}_{n}.joblib') for n in ['PLS10_constraint','Ridge1000_in_range','PLS8_diagnostic','ExtraTrees_diagnostic']]
            models += [joblib.load(base/'跨结构局部约束_v1'/f'{run}_{n}.joblib') for n in ['PLS6','RandomForest']]
            lam,V,H=[systems[run][k] for k in ['lam','V','H']]
            P=g['pca'].components_;inv=np.linalg.inv(g['covariance']);mu=g['centers']['Tripel']
            for r in part.itertuples():
                i=int(r.row);c=z['spectra'][i];x0=z['origins'][i];np.testing.assert_array_equal(x0,old['origins'][int(r.baseline_row)])
                np.testing.assert_array_equal(c[locks],x0[locks]);u0=g['scaler'].transform(x0[None])[0]
                u=g['scaler'].transform(c[None])[0];d=(c-x0)/g['scaler'].scale_
                cost=float(d@d/231);latent=P@(u-g['pca'].mean_)-mu;sourcelatent=P@(u0-g['pca'].mean_)-mu
                D=float(latent@inv@latent/len(mu));D0=float(sourcelatent@inv@sourcelatent/len(mu))
                np.testing.assert_allclose([cost,D,D0],[r.cost,r.D,r.D0],atol=1e-10,rtol=0)
                assert cost<=r.budget+1e-7 and bool(cost>1e-12)==r.nonzero
                assert bool(1-D/D0>=.01)==r.meaningful_target_gain
                assert bool(cost>=.1*r.budget)==r.substantial_step
                assert support_scores(pack['detector'],c[None])[0]<=pack['detector']['threshold']
                for target in cfg['coupled_aggregates']:
                    fit=fits[fits.run.eq(run)&fits['aggregate'].eq(target)].iloc[0]
                    jj=[fs.index(f) for f in members.loc[members['aggregate'].eq(target),'feature']];j=fs.index(target)
                    e0=u0[j]-fit.intercept-fit.slope*u0[jj].sum()/np.sqrt(len(jj))
                    e1=u[j]-fit.intercept-fit.slope*u[jj].sum()/np.sqrt(len(jj))
                    saved=residuals[residuals.row.eq(i)&residuals['aggregate'].eq(target)].iloc[0]
                    np.testing.assert_allclose([e0,e1],[saved.before,saved.after],atol=1e-12,rtol=0)
                    if r.variant in cfg['variants']:assert abs(e1)<=abs(e0)+1e-7
                fp=np.array([m.predict(c[None])[0] for m in models]);f0=np.array([m.predict(x0[None])[0] for m in models])
                max_prediction=max(max_prediction,float(abs(fp-z['raw_predictions'][i]).max()))
                np.testing.assert_allclose(fp,z['raw_predictions'][i],atol=1e-12,rtol=0)
                np.testing.assert_allclose(f0,z['origin_predictions'][i],atol=1e-12,rtol=0)
                diff=np.clip(fp,0,6)-np.clip(f0,0,6)
                assert (diff[[0,1]][:,dp]<=1e-7).all()
                assert bool((diff[:,dp]<=1e-7).all())==r.six_model_joint
                for k,name in enumerate(z['models'].tolist()):assert bool((diff[k,dp]<=1e-7).all())==getattr(r,name+'_pass')
                if r.variant=='fixed_six_panel':
                    assert r.six_model_joint
                    for k in [3,5]:
                        np.testing.assert_array_equal(models[k]['regressor'].apply(models[k][:-1].transform(c[None])),
                            models[k]['regressor'].apply(models[k][:-1].transform(x0[None])))
                        tree_checks+=1
                for model in [models[0],models[1]]+([models[2],models[4]] if r.variant=='fixed_six_panel' else []):
                    _,lo,hi,_=affine_cell(model,g,x0,locks);assert (u>=lo-1e-7).all() and (u<=hi+1e-7).all()
                T=local_map(models[1],g,x0);h=(V.T@T@d)[:,None]*H[:,dp]
                for k in range(5):
                    ll=certificates[certificates.row.eq(i)&certificates.target_index.eq(k)].sort_values('alpha_left')
                    assert len(ll)>0 and ll.iloc[0].alpha_left==10 and ll.iloc[-1].alpha_right==1000
                    np.testing.assert_array_equal(ll.alpha_right.to_numpy()[:-1],ll.alpha_left.to_numpy()[1:])
                    aa=ll.alpha_left.to_numpy();bb=ll.alpha_right.to_numpy()
                    qa=(h[:,k,None]/(lam[:,None]+aa)).sum(axis=0);qb=(h[:,k,None]/(lam[:,None]+bb)).sum(axis=0)
                    second=(2*abs(h[:,k,None])/(lam[:,None]+aa)**3).sum(axis=0)
                    upper=np.maximum(qa,qb)+second*(bb-aa)**2/8
                    np.testing.assert_allclose(upper,ll.upper_bound,atol=1e-10,rtol=0)
                    assert (upper<=1e-7+1e-12).all();max_upper=max(max_upper,float(abs(upper-ll.upper_bound).max()));leaf_count+=len(ll)
                for C in [.1,1.,10.]:
                    bundle=joblib.load(base/'风格判别与改动谱_v1/模型'/f'{run}_C{C:g}.joblib')
                    assert r.beer not in bundle['train_beer'];score=bundle['model'].predict_proba(np.array([u0,u]))[:,1]
                    s=styles[styles.row.eq(i)&styles.C.eq(C)].iloc[0]
                    np.testing.assert_allclose([score[0],score[1]],[s.source_score,s.score],atol=1e-12,rtol=0)
    assert len(tab)==88 and tab.groupby('variant').size().eq(22).all()
    assert all(sha256(ROOT/k)==v for k,v in rec['inputs'].items())
    result=dict(passed=True,candidate_units=88,response_values_recomputed=88*6*50,
        continuous_interval_leaves=leaf_count,tree_leaf_equalities_checked=tree_checks,
        maximum_prediction_difference=max_prediction,maximum_interval_upper_difference=max_upper,
        finite_panel_is_design_not_independent_validation=True,physical_evidence_added=False,
        input_hashes_unchanged=True,verifier_sha256=sha256(Path(__file__)))
    dump_json(out/'独立核验.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
