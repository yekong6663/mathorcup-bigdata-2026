"""独立核验全量身份、33候选、谱画像一一对应、两组55项账本及连续证书。"""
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
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    base=ROOT/'结果/A题/03_生成迁移';out=base/'最终11款统计交付_v1';prior=base/'连续Ridge约束_v2'
    rec=json.loads((out/'运行记录.json').read_text(encoding='utf-8'));cfg=rec['config']
    assert all(sha256(ROOT/k)==v for k,v in rec['inputs'].items())
    assert all(sha256(out/k)==v for k,v in rec['artifacts'].items())
    z=np.load(out/'候选与全模型画像.npz');old=np.load(prior/'候选与预测.npz');fs=z['features'].tolist();ts=z['targets'].tolist()
    tab=pd.read_csv(out/'候选索引与数值验收.csv',dtype={'beer':str});fits=pd.read_csv(out/'全量酸硫代理参数.csv')
    certs=pd.read_csv(out/'连续区间证书.csv');residuals=pd.read_csv(out/'双经验残差.csv')
    profiles=pd.read_csv(out/'全模型逐项画像.csv',dtype={'beer':str})
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    assert set(tab.beer)==set(x.index[x.tasting_category_fine.eq('Pils/Lager')]) and tab.beer.nunique()==11
    cal=pd.read_excel(ROOT/'赛题/A题/附件/8.xlsx',sheet_name='Calibrated chemical dataset',dtype={'beer':str}).set_index('beer')
    pack=joblib.load(base/'原量表与迁移_v1/折内模型/full.joblib');g=pack['generator']
    assert len(pack['train_beer'])==250 and set(pack['train_beer'])==set(x.index) and not pack['valid_beer']
    models=[joblib.load(prior/'模型'/f'full_{n}.joblib') for n in ['PLS10_constraint','Ridge1000_in_range','PLS8_diagnostic','ExtraTrees_diagnostic']]
    models += [joblib.load(base/'跨结构局部约束_v1'/f'full_{n}.joblib') for n in ['PLS6','RandomForest']]
    assert all(np.all(np.asarray(m['scaler'].n_samples_seen_)==250) for m in models)
    members=pd.read_csv(base/'专项意见补充诊断_v1/聚合代理固定字段.csv')
    U=g['scaler'].transform(g['imputer'].transform(x.loc[pack['train_beer'],fs].to_numpy(float)))
    oc=json.loads((ROOT/'代码/A题/配置/第三问原量表与迁移.json').read_text(encoding='utf-8'))
    locks=[fs.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']];dp=[ts.index(t) for t in cfg['defects']]
    for r in fits.itertuples():
        jj=[fs.index(f) for f in json.loads(r.members)];j=fs.index(r.aggregate)
        expected=members.loc[members['aggregate'].eq(r.aggregate),'feature'].tolist();assert set(json.loads(r.members))==set(expected)
        mask=x.loc[pack['train_beer'],r.aggregate].notna().to_numpy();q=U[mask][:,jj].sum(axis=1)/np.sqrt(len(jj));y=U[mask,j]
        slope=float((q-q.mean())@(y-y.mean())/((q-q.mean())@(q-q.mean())));intercept=float(y.mean()-slope*q.mean())
        np.testing.assert_allclose([intercept,slope],[r.intercept,r.slope],atol=1e-12,rtol=0)
        assert r.n_train==mask.sum()==250
    systems=joblib.load(prior/'Ridge谱分解.joblib')['full'];lam,V,H=[systems[k] for k in ['lam','V','H']]
    P=g['pca'].components_;mu=g['centers']['Tripel'];inv=np.linalg.inv(g['covariance'])
    max_prediction_error=0.;max_certificate_error=0.;leaf_count=0
    with threadpool_limits(limits=1):
        for r in tab.itertuples():
            i=int(r.row);c=z['spectra'][i];x0=z['origins'][i]
            np.testing.assert_array_equal(x0,old['origins'][int(r.source_prior_row)])
            np.testing.assert_array_equal(x0,g['imputer'].transform(x.loc[[r.beer],fs].to_numpy(float))[0])
            np.testing.assert_array_equal(c[locks],x0[locks]);u0=g['scaler'].transform(x0[None])[0];u=g['scaler'].transform(c[None])[0]
            d=(c-x0)/g['scaler'].scale_;cost=float(d@d/231);v=P@(u-g['pca'].mean_)-mu;v0=P@(u0-g['pca'].mean_)-mu
            D=float(v@inv@v/len(mu));D0=float(v0@inv@v0/len(mu));np.testing.assert_allclose([cost,D,D0],[r.cost,r.D,r.D0],atol=1e-10,rtol=0)
            assert cost<=r.budget+1e-7 and not r.is_heldout_evaluation
            assert bool(cost>1e-12)==r.nonzero and support_scores(pack['detector'],c[None])[0]<=pack['detector']['threshold']
            assert bool(1-D/D0>=.01 and cost>=.1*r.budget)==r.meaningful_and_substantial
            for fit in fits.itertuples():
                j=fs.index(fit.aggregate);jj=[fs.index(f) for f in json.loads(fit.members)]
                e0=u0[j]-fit.intercept-fit.slope*u0[jj].sum()/np.sqrt(len(jj));e1=u[j]-fit.intercept-fit.slope*u[jj].sum()/np.sqrt(len(jj))
                saved=residuals[residuals.row.eq(i)&residuals['aggregate'].eq(fit.aggregate)].iloc[0]
                np.testing.assert_allclose([e0,e1],[saved.before,saved.after],atol=1e-12,rtol=0)
                if r.variant!='historical_full_baseline':assert abs(e1)<=abs(e0)+1e-7
            fp=np.array([m.predict(c[None])[0] for m in models]);f0=np.array([m.predict(x0[None])[0] for m in models])
            max_prediction_error=max(max_prediction_error,float(abs(fp-z['raw_predictions'][i]).max()))
            np.testing.assert_allclose(fp,z['raw_predictions'][i],atol=1e-12,rtol=0);np.testing.assert_allclose(f0,z['origin_predictions'][i],atol=1e-12,rtol=0)
            diff=np.clip(fp,0,6)-np.clip(f0,0,6);assert (diff[[0,1]][:,dp]<=1e-7).all()
            for k,name in enumerate(z['models'].tolist()):
                assert bool((diff[k,dp]<=1e-7).all())==getattr(r,name+'_pass')
                saved=profiles[profiles.row.eq(i)&profiles.model.eq(name)].set_index('target').loc[ts]
                np.testing.assert_allclose(saved.prediction,np.clip(fp[k],0,6),atol=1e-12,rtol=0)
            if r.variant==cfg['primary_variant']:
                assert (diff[:,dp]<=1e-7).all()
                for k in [3,5]:
                    np.testing.assert_array_equal(models[k]['regressor'].apply(models[k][:-1].transform(c[None])),models[k]['regressor'].apply(models[k][:-1].transform(x0[None])))
            for k in [0,1]+([2,4] if r.variant==cfg['primary_variant'] else []):
                _,lo,hi,_=affine_cell(models[k],g,x0,locks);assert (u>=lo-1e-7).all() and (u<=hi+1e-7).all()
            T=local_map(models[1],g,x0);h=(V.T@T@d)[:,None]*H[:,dp]
            for k in range(5):
                ll=certs[certs.row.eq(i)&certs.target_index.eq(k)].sort_values('alpha_left')
                assert len(ll)>0 and ll.iloc[0].alpha_left==10 and ll.iloc[-1].alpha_right==1000
                np.testing.assert_array_equal(ll.alpha_right.to_numpy()[:-1],ll.alpha_left.to_numpy()[1:])
                aa=ll.alpha_left.to_numpy();bb=ll.alpha_right.to_numpy()
                qa=(h[:,k,None]/(lam[:,None]+aa)).sum(axis=0);qb=(h[:,k,None]/(lam[:,None]+bb)).sum(axis=0)
                second=(2*abs(h[:,k,None])/(lam[:,None]+aa)**3).sum(axis=0);upper=np.maximum(qa,qb)+second*(bb-aa)**2/8
                np.testing.assert_allclose(upper,ll.upper_bound,atol=1e-10,rtol=0);assert (upper<=1e-7+1e-12).all()
                max_certificate_error=max(max_certificate_error,float(abs(upper-ll.upper_bound).max()));leaf_count+=len(ll)
    physical_counts={}
    map_fields={'dms':('DMS','log10'),'X4vg':('X4VG','log10'),'diacetyl':('X2.3.butanedione','identity'),'t2n':('X.E..2.nonenal','identity')}
    for variant,folder in [(cfg['primary_variant'],'保守主候选'),(cfg['comparison_variant'],'收益对照')]:
        dest=out/folder;link=pd.read_csv(dest/'谱与画像一一对应索引.csv',dtype={'beer':str})
        chemical=pd.read_csv(dest/'11款化合物谱.csv',dtype={'beer':str});portrait=pd.read_csv(dest/'11款50维预测画像.csv',dtype={'beer':str})
        physical=pd.read_csv(dest/'55项缺陷条件账本.csv',dtype={'beer':str})
        assert len(link)==len(chemical)==len(portrait)==11 and len(physical)==55
        assert not physical.duplicated(['beer','defect']).any()
        for r in link.itertuples():
            i=int(r.row);j=int(r.csv_data_row_zero_based);assert chemical.iloc[j].beer==portrait.iloc[j].beer==r.beer
            assert tab.iloc[i].variant==variant and r.portrait_model=='full_PLS10'
            np.testing.assert_allclose(chemical.iloc[j][fs].to_numpy(float),z['spectra'][i],atol=1e-10,rtol=0)
            np.testing.assert_allclose(portrait.iloc[j][ts].to_numpy(float),np.clip(z['raw_predictions'][i,0],0,6),atol=1e-12,rtol=0)
        for r in physical.itertuples():
            expected=False
            if r.defect in map_fields:
                field,mapping=map_fields[r.defect];raw=x.loc[r.beer,field];c=cal.loc[r.beer,field]
                mapped=np.log10(c) if mapping=='log10' and np.isfinite(c) and c>0 else c
                expected=bool(pd.notna(raw) and np.isfinite(c) and c>0 and abs(raw-mapped)<=1e-8)
            assert expected==r.conditional_nonworsening and not r.physical_complete and not r.candidate_measured
        physical_counts[variant]=dict(items=55,conditional=int(physical.conditional_nonworsening.sum()),unknown=int((~physical.conditional_nonworsening).sum()))
    assert len(tab)==33 and len(profiles)==9900 and tab.groupby('variant').size().eq(11).all()
    assert all(sha256(ROOT/k)==v for k,v in rec['inputs'].items())
    result=dict(passed=True,full_training_beers=250,source_beers=11,candidate_variants=3,response_values_recomputed=9900,
        chemical_portrait_mappings_checked=22,physical_ledgers=physical_counts,continuous_interval_leaves=leaf_count,
        maximum_prediction_difference=max_prediction_error,maximum_certificate_difference=max_certificate_error,
        display_not_heldout=True,physical_evidence_added=False,cross_validation_inputs_unchanged=True,
        verifier_sha256=sha256(Path(__file__)))
    dump_json(out/'独立核验.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
