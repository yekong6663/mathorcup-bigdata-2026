"""核验全量11款谱、画像、连续证书；为新留出版本重新链接110项条件账本。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,write_csv,dump_json
from 生成迁移.竞争风格约束迁移 import BASE,case_geometry
from 生成迁移.竞争风格全量交付 import full_state
from 生成迁移.有界生成对照 import support_scores


def main():
    cv=BASE/'竞争风格收益预算_v1';out=cv/'全量11款交付'
    cfg=json.loads((ROOT/'代码/A题/配置/第三问竞争风格收益预算.json').read_text(encoding='utf8'))
    parent=json.loads((ROOT/cfg['parent_config']).read_text(encoding='utf8'))
    manifest=json.loads((out/'导出记录.json').read_text(encoding='utf8'))
    for p,h in manifest['input_sha256'].items():assert sha256(ROOT/p)==h
    for p,h in manifest['artifacts'].items():assert sha256(out/p)==h
    z=np.load(out/'候选与全模型画像.npz');fs=z['features'].tolist();ts=z['targets'].tolist()
    idx=pd.read_csv(out/'候选索引与数值验收.csv',dtype={'beer':str})
    old=np.load(BASE/'最终11款统计交付_v1/候选与全模型画像.npz')
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    state,_=full_state(fs,x);g=state['g'];dp=[ts.index(t) for t in ['dms','X4vg','diacetyl','t2n','stale_hops']]
    oc=json.loads((ROOT/'代码/A题/配置/第三问原量表与迁移.json').read_text(encoding='utf8'))
    locks=[fs.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']]
    tr=x.loc[state['pack']['train_beer']];U=g['scaler'].transform(g['imputer'].transform(tr[fs].to_numpy(float)))
    centers=np.array([U[tr.tasting_category_fine.eq(s)].mean(axis=0) for s in state['styles']]);ti=state['styles'].index('Tripel')
    others=[i for i in range(len(centers)) if i!=ti]
    cert=pd.read_csv(out/'连续证书.csv');checked=0;maxerr=0.
    assert idx.beer.is_unique and len(idx)==11 and x.loc[idx.beer].tasting_category_fine.eq('Pils/Lager').all()
    for r in idx.itertuples():
        c=z['spectra'][r.row];x0=z['origins'][r.row];baseline=old['spectra'][r.old_row]
        np.testing.assert_array_equal(x0,old['origins'][r.old_row])
        np.testing.assert_array_equal(x0,g['imputer'].transform(x.loc[[r.beer],fs].to_numpy(float))[0])
        np.testing.assert_array_equal(c[locks],x0[locks]);geo=case_geometry(state,x0,baseline,locks,dp)
        uv=g['scaler'].transform(np.vstack([x0,c,baseline]));u0,u,ub=uv;delta=u-u0
        gm=(np.square(centers[others]-u).sum(axis=1)-np.square(centers[ti]-u).sum())/len(fs)
        gb=(np.square(centers[others]-ub).sum(axis=1)-np.square(centers[ti]-ub).sum())/len(fs)
        np.testing.assert_allclose([r.worst_geometric_margin,r.geometric_gain],[gm.min(),gm.min()-gb.min()],atol=1e-12)
        latent=g['pca'].transform(uv)-g['centers']['Tripel'];inv=np.linalg.inv(g['covariance'])
        D=np.einsum('ij,jk,ik->i',latent,inv,latent)/latent.shape[1];cost=np.square(delta).mean();tol=parent['constraint_tolerance']
        np.testing.assert_allclose([r.D0,r.D,r.old_D,r.cost],[D[0],D[1],D[2],cost],atol=1e-10,rtol=0)
        assert D[1]<=D[2]+r.epsilon*D[0]+tol and cost<=r.budget+tol and cost>1e-12 and r.geometric_gain>=-tol
        assert ((u>=geo['lo']-tol)&(u<=geo['hi']+tol)).all()
        assert (abs(state['G']@u-state['offset'])<=abs(state['G']@u0-state['offset'])+tol).all()
        assert support_scores(state['pack']['detector'],c[None])[0]<=state['pack']['detector']['threshold']
        fp=np.array([m.predict(c[None])[0] for m in state['models']]);f0=np.array([m.predict(x0[None])[0] for m in state['models']])
        maxerr=max(maxerr,float(abs(fp-z['raw_predictions'][r.row]).max()))
        np.testing.assert_allclose(fp,z['raw_predictions'][r.row],atol=1e-12,rtol=0)
        np.testing.assert_allclose(f0,z['origin_predictions'][r.row],atol=1e-12,rtol=0)
        assert (np.clip(fp,0,6)[:,dp]-np.clip(f0,0,6)[:,dp]<=tol).all()
        for k in [3,5]:
            m=state['models'][k];leaf=m['regressor'].apply(m[:-1].transform(np.vstack([x0,c])))
            np.testing.assert_array_equal(leaf[0],leaf[1])
        lam,V,H=[state['system'][s] for s in ['lam','V','H']];h=(V.T@geo['T']@delta)[:,None]*H[:,dp]
        for j in range(5):
            cc=cert[cert.row.eq(r.row)&cert.target_index.eq(j)].sort_values('alpha_left')
            assert cc.alpha_left.iloc[0]==10 and cc.alpha_right.iloc[-1]==1000
            np.testing.assert_allclose(cc.alpha_left.iloc[1:],cc.alpha_right.iloc[:-1],atol=1e-12,rtol=0)
            aa=cc.alpha_left.to_numpy();bb=cc.alpha_right.to_numpy()
            qa=(h[:,j,None]/(lam[:,None]+aa)).sum(axis=0);qb=(h[:,j,None]/(lam[:,None]+bb)).sum(axis=0)
            second=2*(abs(h[:,j,None])/(lam[:,None]+aa)**3).sum(axis=0);upper=np.maximum(qa,qb)+second*(bb-aa)**2/8
            np.testing.assert_allclose(upper,cc.upper_bound,atol=1e-12,rtol=0)
            assert (upper<=parent['certificate_tolerance']+1e-12).all();checked+=len(cc)
    for filename,values,fields in [('11款化合物谱.csv',z['spectra'],fs),('11款50维预测画像.csv',np.clip(z['raw_predictions'][:,0,:],0,6),ts)]:
        d=pd.read_csv(out/filename,dtype={'beer':str});assert d.beer.tolist()==idx.beer.tolist()
        np.testing.assert_allclose(d[fields],values,atol=1e-12,rtol=0)
    link=pd.read_csv(out/'谱与画像对应索引.csv',dtype={'beer':str})
    assert link.beer.tolist()==idx.beer.tolist() and link.row.tolist()==list(range(11)) and link.csv_data_row_zero_based.eq(link.row).all()
    ledger=pd.read_csv(out/'55项缺陷条件账本.csv',dtype={'beer':str})
    oldledger=pd.read_csv(BASE/'最终11款统计交付_v1/保守主候选/55项缺陷条件账本.csv',dtype={'beer':str})
    pd.testing.assert_frame_equal(ledger[oldledger.columns].reset_index(drop=True),oldledger.reset_index(drop=True))
    assert ledger.conditional_nonworsening.sum()==33 and len(ledger)==55 and not ledger.physical_complete.any()
    # Reattach only the selected epsilon to the preexisting source evidence, verifying each coordinate.
    lp=BASE/'连续Ridge约束_v2/逐源物理不变量修订账本.csv'
    reference=pd.read_csv(lp,dtype={'beer':str});reference=reference[reference.scope.eq('heldout')]
    cvz=np.load(cv/'候选与画像.npz');cvtab=pd.read_csv(cv/'逐源结果.csv',dtype={'beer':str});cvtab=cvtab[cvtab.epsilon.eq(.01)]
    physical=[]
    for r in cvtab.itertuples():
        items=reference[reference.run.eq(r.run)&reference.beer.eq(r.beer)];assert len(items)==5
        for a in items.to_dict('records'):
            field=a['field'];j=fs.index(field) if field in fs else None
            same=bool(cvz['spectra'][r.row,j]==cvz['origins'][r.row,j]) if j is not None else False
            conditional=bool(a['source_mapping_verified'] and same)
            assert conditional==a['conditional_nonworsening']
            a.update(candidate_row=r.row,candidate_version='competitive_centroid_epsilon001',coordinate_preserved=same,
                conditional_nonworsening=conditional,candidate_measured=False,physical_complete=False)
            physical.append(a)
    physical=pd.DataFrame(physical);assert len(physical)==110 and physical.conditional_nonworsening.sum()==66
    write_csv(physical,cv/'采用方案110项条件账本.csv')
    assert all(sha256(ROOT/p)==h for p,h in manifest['input_sha256'].items())
    verdict=dict(status='passed',full_training_beers=250,heldout_beers=0,candidates=11,prediction_values=3300,
        max_prediction_error=maxerr,certificate_intervals_checked=checked,
        hard_pass=11,full_distance_reduction_mean=float(idx.distance_reduction.mean()),
        full_old_distance_reduction_mean=float((1-idx.old_D/idx.D0).mean()),
        full_geometric_gain_mean=float(idx.geometric_gain.mean()),full_mean_cost=float(idx.cost.mean()),
        full_conditional=33,full_unknown=22,cv_conditional=66,cv_unknown=44,physical_joint_guarantee_lower_bound=0,
        input_hashes_unchanged=True,verifier_sha256=sha256(Path(__file__)),source_ledger_sha256=sha256(lp),
        cv_ledger_sha256=sha256(cv/'采用方案110项条件账本.csv'))
    dump_json(out/'独立交付核验.json',verdict);print(verdict)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
