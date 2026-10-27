"""不调用生产证书函数：复算谱分解、区间覆盖、解析上界及物理分类。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv
from 评分预测.基线流程 import make_model


def main():
    out=ROOT/'结果/A题/03_生成迁移/连续Ridge约束_v2';log=json.loads((out/'运行记录.json').read_text(encoding='utf8'));cfg=log['config'];base=ROOT/cfg['base_dir']
    physlog=json.loads((out/'物理核查记录.json').read_text(encoding='utf8'))
    for m in [log,physlog]:
        for f,h in m['inputs'].items():assert sha256(ROOT/f)==h,f
        for f,h in m['artifacts'].items():assert sha256(out/f)==h,f
    with np.load(out/'候选与预测.npz') as z:a={k:z[k] for k in z.files}
    features=a['features'].tolist();targets=a['targets'].tolist();dp=[targets.index(t) for t in cfg['predicted_defects']];p=len(features)
    tab=pd.read_csv(out/'逐源对照.csv',dtype={'source_beer':str});leaves=pd.read_csv(out/'连续区间上界证书.csv');grid=pd.read_csv(out/'训练侧步长筛选.csv',dtype={'source_beer':str})
    path=pd.read_csv(out/'四十一点路径旁证.csv');physics=pd.read_csv(out/'逐源物理不变量修订账本.csv',dtype={'beer':str})
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer');y=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',dtype={'beer':str}).set_index('beer')
    raw=pd.read_excel(ROOT/'赛题/A题/附件/8.xlsx',sheet_name='Calibrated chemical dataset',dtype={'beer':str}).set_index('beer');thr=pd.read_excel(ROOT/'赛题/A题/附件/8.xlsx',sheet_name='Sensory thresholds').set_index('field_name_R')
    spec=joblib.load(out/'Ridge谱分解.joblib');oc=json.loads((ROOT/'代码/A题/配置/第三问原量表与迁移.json').read_text(encoding='utf8'));locks=[features.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']]
    numerical=[];certificate_count=0;maxcert=0.;maxpatherr=0.
    with threadpool_limits(limits=1):
        for run,rr in tab.groupby('run'):
            bundle=joblib.load(base/'折内模型'/f'{run}.joblib');g=bundle['generator'];det=bundle['detector'];train=bundle['train_beer'];va=bundle['valid_beer']
            assert not set(train)&set(va)
            models=[joblib.load(out/'模型'/f'{run}_{name}.joblib') for name in a['models']];ridge=models[1]
            X=x.loc[train,features].to_numpy(float);Y=y.loc[train,targets].to_numpy(float)
            Z=ridge[:-1].transform(X);Z-=Z.mean(axis=0);YY=Y-Y.mean(axis=0);Gram=Z.T@Z;rhs=Z.T@YY
            lam,V,H=[spec[run][key] for key in ['lam','V','H']]
            assert np.max(abs(V@np.diag(lam)@V.T-Gram))<1e-8
            assert np.max(abs(V@H-rhs))<1e-8
            # 两个Ridge点和固定PLS8从训练集独立重拟合，核对模型来源。
            for idx,sp in [(1,cfg['ridge_spec']),(2,dict(cfg['ridge_spec'],alpha=100.)),(3,cfg['heldout_pls_spec'])]:
                replay=make_model(sp).fit(X,Y)
                assert np.allclose(replay.predict(a['spectra'][rr.row]),models[idx].predict(a['spectra'][rr.row]),atol=1e-9)
            P=g['pca'].components_;mu=g['centers']['Tripel'];inv=np.linalg.inv(g['covariance'])
            for r in rr.itertuples():
                c=a['spectra'][r.row];x0=a['origins'][r.row]
                assert np.allclose(x0,g['imputer'].transform(x.loc[[r.source_beer],features].to_numpy(float))[0])
                if run!='full':assert r.source_beer in va and r.source_beer not in train
                assert np.array_equal(c[locks],x0[locks])
                u,u0=g['scaler'].transform(np.array([c,x0]));z=P@(u-g['pca'].mean_)-mu;z0=P@(u0-g['pca'].mean_)-mu
                D=z@inv@z/len(mu);D0=z0@inv@z0/len(mu);C=np.mean((u-u0)**2)
                assert np.isclose(D,r.D,atol=1e-10) and abs(C-r.C)<1e-12 and C<=r.budget+1e-7
                assert abs(1-D/D0-r.distance_reduction)<1e-10
                transformed=det['imputer'].transform(c[None]);scaled=det['scaler'].transform(transformed)
                score=np.log1p(cdist(scaled,det['reference']).min()/np.sqrt(p))+((transformed<det['minimum']-1e-10)|(transformed>det['maximum']+1e-10)).mean()
                assert abs(score-r.support_score)<1e-10 and r.support_pass==(score<=det['threshold'])
                for k,m in enumerate(models):
                    fp=m.predict(c[None])[0];f0=m.predict(x0[None])[0];diff=np.clip(fp,0,6)-np.clip(f0,0,6)
                    assert np.allclose(fp,a['raw_predictions'][r.row,k],atol=1e-10) and np.allclose(f0,a['origin_predictions'][r.row,k],atol=1e-10)
                    assert getattr(r,a['models'][k]+'_pass')==bool((diff[dp]<=1e-7).all())
                dZ=(ridge[:-1].transform(c[None])-ridge[:-1].transform(x0[None]))[0]
                h=(dZ@V)[:,None]*H[:,dp]
                pp=path[path.row.eq(r.row)]
                for w in pp.itertuples():
                    # 使用原Gram线性方程求解作旁证，未使用保存的特征值解。
                    delta=dZ@np.linalg.solve(Gram+w.alpha*np.eye(len(Gram)),rhs[:,dp])
                    err=abs(delta.max()-w.max_increase);maxpatherr=max(maxpatherr,float(err));assert err<1e-9
                    assert bool((delta<=1e-7).all())==w.all_five_pass
                if r.method=='continuous_ridge':
                    assert r.continuous_certificate_pass
                    for t in range(5):
                        ll=leaves[leaves.row.eq(r.row)&leaves.target_index.eq(t)].sort_values('alpha_left');assert len(ll)>0
                        assert ll.alpha_left.iloc[0]==10. and ll.alpha_right.iloc[-1]==1000.
                        assert np.array_equal(ll.alpha_right.to_numpy()[:-1],ll.alpha_left.to_numpy()[1:])
                        for node in ll.itertuples():
                            qa=np.sum(h[:,t]/(lam+node.alpha_left));qb=np.sum(h[:,t]/(lam+node.alpha_right))
                            m2=2*np.sum(abs(h[:,t])/(lam+node.alpha_left)**3)
                            upper=max(qa,qb)+m2*(node.alpha_right-node.alpha_left)**2/8
                            assert abs(upper-node.upper_bound)<1e-10 and upper<=1e-7+1e-11
                            maxcert=max(maxcert,float(upper));certificate_count+=1
                    pool=grid[grid.run.eq(run)&grid.source_beer.eq(r.source_beer)&grid.eligible].assign(J=lambda f:f.D+f.C).sort_values(['J','step'])
                    assert r.step==(float(pool.iloc[0].step) if len(pool) else 0.)
                    numerical.append(dict(run=run,beer=r.source_beer,C=C,distance_reduction=1-D/D0,continuous_verified=True,nonzero=C>1e-12))
    for row in physics.itertuples():
        match=tab[tab.run.eq(row.run)&tab.source_beer.eq(row.beer)&tab.method.eq('continuous_ridge')].iloc[0]
        if row.defect=='stale_hops':assert row.new_status=='information_insufficient';continue
        f=row.field;xv=x.loc[row.beer,f];rv=raw.loc[row.beer,f];j=features.index(f)
        expected=np.log10(rv) if row.mapping=='log10' and rv>0 else rv
        valid=bool(pd.notna(xv) and pd.notna(rv) and rv>0 and abs(expected-xv)<=1e-8 and abs(a['origins'][match.row,j]-xv)<=1e-8)
        same=bool(abs(a['spectra'][match.row,j]-a['origins'][match.row,j])<=1e-10)
        assert row.source_mapping_verified==valid and row.coordinate_preserved==same
        assert row.conditional_nonworsening==(valid and same)
        if valid:
            ct=10**a['spectra'][match.row,j] if row.mapping=='log10' else a['spectra'][match.row,j]
            ts=[thr.loc[f,k] for k in ['threshold_mean','threshold_median'] if pd.notna(thr.loc[f,k])]
            if ts:
                assert row.new_status=='conditional_numeric_threshold_nonworsening'
                for threshold in ts:assert max(ct/threshold-1,0)<=max(rv/threshold-1,0)+1e-7
            else:assert row.new_status=='conditional_any_fixed_threshold_nonworsening'
    assert len(physics)==165 and not physics.physical_complete.any() and not physics.experimentally_validated.any()
    hp=physics[physics.scope.eq('heldout')];assert hp.conditional_nonworsening.sum()==66 and (~hp.conditional_nonworsening).sum()==44
    template=pd.read_csv(out/'未闭合项补测模板_不含虚构观测.csv');assert template.source_concentration.isna().all() and template.candidate_concentration.isna().all()
    write_csv(pd.DataFrame(numerical),out/'逐源独立复算.csv')
    dump_json(out/'独立核验.json',dict(passed=True,source_cases=len(numerical),candidate_cases=len(tab),certificate_interval_target_rows=certificate_count,
        max_certificate_upper_bound=maxcert,max_gram_vs_spectral_delta_error=maxpatherr,
        physical_conditionally_verified=66,physical_unknown=44,physical_complete=False,
        verification_scope='numerical_parameter_domain_and_conditional_invariants_not_external_experiment',
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in [Path(__file__),out/'运行记录.json',out/'物理核查记录.json']},
        artifacts={p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='独立核验.json'}))
    print('连续区间、固定诊断、物理不变量独立核验通过。')


if __name__=='__main__':main()
