"""从冻结响应模型独立复算新候选，并逐叶检查连续Ridge上界。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import joblib
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv
from 生成迁移.第三问延续创新 import affine_cell
from 生成迁移.连续Ridge约束迁移 import local_map
from 生成迁移.有界生成对照 import support_scores


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    base=ROOT/'结果/A题/03_生成迁移';out=base/'酸类耦合与风格目标_v1';prior=base/'连续Ridge约束_v2'
    record=json.loads((out/'运行记录.json').read_text(encoding='utf-8'));cfg=record['config']
    assert all(sha256(ROOT/k)==v for k,v in record['inputs'].items())
    assert all(sha256(out/k)==v for k,v in record['artifacts'].items())
    tab=pd.read_csv(out/'逐源对照.csv',dtype={'beer':str});sty=pd.read_csv(out/'风格判别逐项.csv',dtype={'beer':str})
    leaves=pd.read_csv(out/'连续区间证书.csv');response=pd.read_csv(out/'逐项响应.csv',dtype={'beer':str})
    fits=pd.read_csv(ROOT/cfg['proxy_fit']);z=np.load(out/'候选与响应.npz');old=np.load(prior/'候选与预测.npz')
    members_path=base/'专项意见补充诊断_v1/聚合代理固定字段.csv'
    members=pd.read_csv(members_path);members_hash=sha256(members_path)
    fs,ts=z['features'].tolist(),z['targets'].tolist();dp=[ts.index(t) for t in ['dms','X4vg','diacetyl','t2n','stale_hops']]
    oc=json.loads((ROOT/'代码/A题/配置/第三问原量表与迁移.json').read_text(encoding='utf-8'))
    locks=[fs.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']]
    systems=joblib.load(prior/'Ridge谱分解.joblib');x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    assert len(tab)==66 and len(sty)==198 and len(response)==1980
    assert not tab.duplicated(['run','beer','variant']).any()
    maxima={'prediction':0.,'residual':0.,'certificate_upper':0.};interval_checks=0
    all_new=[];aggregate_rows=[]
    with threadpool_limits(limits=1):
        for run,group in tab.groupby('run'):
            pack=joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib');g=pack['generator']
            assert not set(pack['train_beer'])&set(pack['valid_beer'])
            assert set(group.beer)<=set(pack['valid_beer'])
            models=[joblib.load(prior/'模型'/f'{run}_{n}.joblib') for n in
                ['PLS10_constraint','Ridge1000_in_range','PLS8_diagnostic','ExtraTrees_diagnostic']]
            models += [joblib.load(base/'跨结构局部约束_v1'/f'{run}_{n}.joblib') for n in ['PLS6','RandomForest']]
            judges={C:joblib.load(base/'风格判别与改动谱_v1/模型'/f'{run}_C{C:g}.joblib') for C in [.1,1.,10.]}
            fit=fits[fits.run.eq(run)&fits['aggregate'].eq('acids_sum')].iloc[0]
            j=fs.index('acids_sum');jj=[fs.index(f) for f in cfg['acid_features']]
            lam,V,H=[systems[run][k] for k in ['lam','V','H']]
            P=g['pca'].components_;inv=np.linalg.inv(g['covariance']);mu=g['centers']['Tripel']
            target=x.loc[pack['valid_beer']].query("tasting_category_fine=='Tripel'")
            target_u=g['scaler'].transform(g['imputer'].transform(target[fs].to_numpy(float)))
            for r in group.itertuples():
                i=int(r.row);c=z['spectra'][i];x0=z['origins'][i]
                np.testing.assert_array_equal(x0,old['origins'][int(r.baseline_row)])
                np.testing.assert_array_equal(c[locks],x0[locks])
                u0,lo,hi,_=affine_cell(models[0],g,x0,locks)
                _,lr,hr,_=affine_cell(models[1],g,x0,locks);lo=np.maximum(lo,lr);hi=np.minimum(hi,hr)
                u=g['scaler'].transform(c[None])[0];d=(c-x0)/g['scaler'].scale_
                assert (u>=lo-1e-7).all() and (u<=hi+1e-7).all()
                cost=float(d@d/231);latent=P@(u-g['pca'].mean_)-mu;source_latent=P@(u0-g['pca'].mean_)-mu
                D=float(latent@inv@latent/len(mu));D0=float(source_latent@inv@source_latent/len(mu))
                np.testing.assert_allclose([cost,D,D0],[r.cost,r.D,r.D0],atol=1e-10,rtol=0)
                assert cost<=r.budget+1e-7
                # 直接在原坐标展开经验方程，独立于构建程序中的acid函数。
                acid0=(x0[j]-fit.target_center)/fit.target_scale-fit.intercept-fit.slope*np.sum(
                    (x0[jj]-g['scaler'].mean_[jj])/g['scaler'].scale_[jj])/np.sqrt(len(jj))
                acid1=(c[j]-fit.target_center)/fit.target_scale-fit.intercept-fit.slope*np.sum(
                    (c[jj]-g['scaler'].mean_[jj])/g['scaler'].scale_[jj])/np.sqrt(len(jj))
                for fit4 in fits[fits.run.eq(run)].itertuples():
                    target_j=fs.index(fit4.aggregate)
                    selected=[fs.index(f) for f in members.loc[members['aggregate'].eq(fit4.aggregate),'feature']]
                    before=u0[target_j]-fit4.intercept-fit4.slope*u0[selected].sum()/np.sqrt(len(selected))
                    after=u[target_j]-fit4.intercept-fit4.slope*u[selected].sum()/np.sqrt(len(selected))
                    aggregate_rows.append(dict(run=run,beer=r.beer,variant=r.variant,aggregate=fit4.aggregate,
                        source_residual=float(before),candidate_residual=float(after),
                        absolute_change=float(abs(after)-abs(before)),nonincrease=bool(abs(after)<=abs(before)+1e-7)))
                maxima['residual']=max(maxima['residual'],abs(acid0-r.acid_before),abs(acid1-r.acid_after))
                np.testing.assert_allclose([acid0,acid1],[r.acid_before,r.acid_after],atol=1e-12,rtol=0)
                if r.variant!='frozen_baseline':
                    assert abs(acid1)<=abs(acid0)+1e-7
                    all_new.append((r.variant,r.nonzero))
                else:
                    np.testing.assert_array_equal(c,old['spectra'][int(r.baseline_row)])
                fp=np.array([m.predict(c[None])[0] for m in models]);f0=np.array([m.predict(x0[None])[0] for m in models])
                maxima['prediction']=max(maxima['prediction'],float(abs(fp-z['raw_predictions'][i]).max()))
                np.testing.assert_allclose(fp,z['raw_predictions'][i],atol=1e-12,rtol=0)
                np.testing.assert_allclose(f0,z['origin_predictions'][i],atol=1e-12,rtol=0)
                dif=np.clip(fp,0,6)-np.clip(f0,0,6)
                for k,name in enumerate(z['models'].tolist()):
                    expected=bool((dif[k,dp]<=1e-7).all())
                    assert expected==bool(getattr(r,name+'_pass'))
                    rr=response[response.row.eq(i)&response.model.eq(name)].set_index('target')
                    np.testing.assert_allclose(rr.loc[[ts[k] for k in dp],'clipped_change'],dif[k,dp],atol=1e-12,rtol=0)
                assert (dif[0,dp]<=1e-7).all() and (dif[1,dp]<=1e-7).all()
                support=support_scores(pack['detector'],c[None])[0]<=pack['detector']['threshold']
                assert bool(support)==bool(r.support_pass)==True
                for C,bundle in judges.items():
                    assert not set(bundle['train_beer'])&{r.beer}
                    score=bundle['model'].predict_proba(np.array([u0,u]))[:,1]
                    sr=sty[sty.row.eq(i)&sty.C.eq(C)].iloc[0]
                    np.testing.assert_allclose([score[0],score[1],score[1]-score[0]],
                        [sr.source_score,sr.score,sr.score_change],atol=1e-12,rtol=0)
                reduction=1-float(cdist(u[None],target_u).min()/cdist(u0[None],target_u).min())
                np.testing.assert_allclose(reduction,r.full_neighbor_reduction,atol=1e-12,rtol=0)
                T=local_map(models[1],g,x0);h=(V.T@T@d)[:,None]*H[:,dp]
                # 稠密点只作旁证；连续保证还要逐叶检查曲率上界和区间覆盖。
                for alpha in np.geomspace(10,1000,101):
                    assert ((h/(lam[:,None]+alpha)).sum(axis=0)<=1e-7+1e-12).all()
                for target_id in range(5):
                    ll=leaves[leaves.row.eq(i)&leaves.target_index.eq(target_id)].sort_values('alpha_left')
                    assert len(ll)>0 and ll.iloc[0].alpha_left==10 and ll.iloc[-1].alpha_right==1000
                    np.testing.assert_allclose(ll.alpha_right.to_numpy()[:-1],ll.alpha_left.to_numpy()[1:],atol=0,rtol=0)
                    for leaf in ll.itertuples():
                        a,b=leaf.alpha_left,leaf.alpha_right
                        qa=float((h[:,target_id]/(lam+a)).sum());qb=float((h[:,target_id]/(lam+b)).sum())
                        second=float((2*abs(h[:,target_id])/(lam+a)**3).sum())
                        upper=max(qa,qb)+second*(b-a)**2/8
                        np.testing.assert_allclose([qa,qb,second,upper],
                            [leaf.left_delta,leaf.right_delta,leaf.second_derivative_bound,leaf.upper_bound],atol=1e-10,rtol=0)
                        maxima['certificate_upper']=max(maxima['certificate_upper'],abs(upper-leaf.upper_bound))
                        assert upper<=1e-7+1e-12
                        interval_checks+=1
    assert all(sha256(ROOT/k)==v for k,v in record['inputs'].items())
    assert sha256(members_path)==members_hash
    assert tab.groupby('variant').size().eq(22).all()
    aggregates=pd.DataFrame(aggregate_rows)
    aggregate_summary=aggregates.groupby(['variant','aggregate']).agg(
        units=('beer','size'),nonincrease=('nonincrease','sum'),mean_absolute_change=('absolute_change','mean')).reset_index()
    write_csv(aggregates,out/'四聚合代理逐项复核.csv')
    write_csv(aggregate_summary,out/'四聚合代理复核汇总.csv')
    result=dict(passed=True,candidate_units=66,new_candidate_units=44,unique_source_beers=11,
        response_values_recomputed=66*6*50,style_comparisons_recomputed=198,
        continuous_interval_leaves_checked=interval_checks,maximum_differences=maxima,
        new_acid_nonincrease_units=44,old_spectra_unchanged=True,input_hashes_unchanged=True,
        response_models_refitted=False,physical_evidence_added=False,automatic_replacement=False,
        four_aggregate_residual_checks=len(aggregate_rows),proxy_member_input_sha256=members_hash,
        aggregate_diagnostic_sha256={name:sha256(out/name) for name in ['四聚合代理逐项复核.csv','四聚合代理复核汇总.csv']},
        verifier_sha256=sha256(Path(__file__)))
    dump_json(out/'独立核验.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
