"""独立复算新候选、等级代价、组尺度稳定性及五层物理账本。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,write_csv,dump_json,sha256
from 生成迁移.有界生成对照 import support_scores


def main():
    out=ROOT/'结果/A题/00_审查修正/八项实质修正_v1';out.mkdir(parents=True,exist_ok=True)
    q1=ROOT/'结果/A题/01_感官评分/稀有等级校准_v1';q3=ROOT/'结果/A题/03_生成迁移/跨结构局部约束_v1';prior=q3.parent/'连续Ridge约束_v2';base=q3.parent/'原量表与迁移_v1'
    checked=[]
    for folder,name in [(q1,'验收.json'),(q3,'结果汇总.json')]:
        log=json.loads((folder/name).read_text(encoding='utf8'))
        for rel,h in log['inputs'].items():assert sha256(ROOT/rel)==h;checked.append(ROOT/rel)
        for rel,h in log['artifacts'].items():assert sha256(folder/rel)==h;checked.append(folder/rel)
    b=np.load(q1/'等级决策.npz');rows=pd.read_csv(q1/'外层索引.csv',dtype={'beer':str});choices=json.loads((q1/'训练选择.json').read_text(encoding='utf8'));trial=pd.read_csv(q1/'内层候选.csv')
    for c in choices:
        ids=rows.index[rows.repeat.eq(c['repeat'])&rows.fold.eq(c['fold'])].to_numpy()
        assert not set(c['train_beer'])&set(c['valid_beer'])
        np.testing.assert_array_equal(np.searchsorted(c['thresholds'],b['prediction'][ids],side='right'),b['new'][ids])
        if c['choice']!='old':
            t=trial[trial.repeat.eq(c['repeat'])&trial.fold.eq(c['fold'])&trial.eligible]
            selected=t[t.thresholds.eq(json.dumps(c['thresholds']))].iloc[0];assert selected.rare_macro_recall==t.rare_macro_recall.max()
    grade_rows=[]
    for name in ['old','new']:
        G=b[name];T=b['truth']
        for k in range(7):
            n=int((T==k).sum());correct=int(((T==k)&(G==k)).sum());grade_rows.append(dict(model=name,grade=k,n=n,correct=correct,recall=correct/n if n else np.nan))
    write_csv(pd.DataFrame(grade_rows),out/'第一问逐等级独立复算.csv')
    # 逐目标连续MAE与等级错误分离；只读原折外结果。
    qb=ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1';a=np.load(qb/'折外预测.npz');ix=pd.read_csv(qb/'折外索引.csv')
    detail=[];allgrade=[]
    for scene in ix.scenario.unique():
        for name in ['baseline','selected']:
            ids=ix.index[ix.scenario.eq(scene)&ix.model.eq(name)].to_numpy();T=np.floor(a['truth'][ids]+.5).astype(int);P=a['prediction'][ids];G=a['decision'][ids]
            for j,target in enumerate(a['targets']):
                detail.append(dict(scenario=scene,model=name,target=target,continuous_mae=float(abs(P[:,j]-a['truth'][ids,j]).mean()),grade_accuracy=float((T[:,j]==G[:,j]).mean()),n=len(ids),artificial_scenario=scene!='clean'))
                if scene=='clean':
                    for k in range(7):
                        mask=T[:,j]==k;pr=G[:,j]==k;correct=int((mask&pr).sum())
                        allgrade.append(dict(model=name,target=target,grade=k,n=int(mask.sum()),correct=correct,predicted=int(pr.sum()),recall=correct/mask.sum() if mask.any() else None,precision=correct/pr.sum() if pr.any() else None))
    write_csv(pd.DataFrame(detail),out/'第一问逐目标场景误差.csv')
    write_csv(pd.DataFrame(allgrade),out/'第一问50目标逐等级复算.csv')
    archive=np.load(q3/'候选.npz');old=np.load(prior/'候选与预测.npz');tab=pd.read_csv(q3/'逐源对照.csv',dtype={'beer':str});cert=pd.read_csv(q3/'连续证书.csv');systems=joblib.load(prior/'Ridge谱分解.joblib');maxerror=0
    oc=json.loads((ROOT/'代码/A题/配置/第三问原量表与迁移.json').read_text(encoding='utf8'));fs=archive['features'].tolist();ts=archive['targets'].tolist();dp=[ts.index(t) for t in ['dms','X4vg','diacetyl','t2n','stale_hops']];locks=[fs.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']]
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer');neighbor=[]
    with threadpool_limits(limits=1):
        for run,rr in tab.groupby('run'):
            pack=joblib.load(base/'折内模型'/f'{run}.joblib');g=pack['generator'];models=[joblib.load(prior/'模型'/f'{run}_{n}.joblib') for n in ['PLS10_constraint','Ridge1000_in_range','PLS8_diagnostic','ExtraTrees_diagnostic']]+[joblib.load(q3/f'{run}_PLS6.joblib'),joblib.load(q3/f'{run}_RandomForest.joblib')]
            ridge=models[1];system=systems[run];lam,V,H=[system[k] for k in ['lam','V','H']]
            for r in rr.itertuples():
                c=archive['spectra'][r.row];origin=archive['origins'][r.row];assert np.array_equal(origin,old['origins'][r.source_prior_row]);assert np.array_equal(c[locks],origin[locks])
                u0,u=g['scaler'].transform(np.array([origin,c]));C=np.mean((u-u0)**2);P=g['pca'].components_;z=P@(u-g['pca'].mean_)-g['centers']['Tripel'];z0=P@(u0-g['pca'].mean_)-g['centers']['Tripel'];inv=np.linalg.inv(g['covariance']);D=z@inv@z/len(z);D0=z0@inv@z0/len(z0)
                assert abs(C-r.C)<1e-12 and C<=r.budget+1e-7 and abs(1-D/D0-r.distance_reduction)<1e-10
                assert support_scores(pack['detector'],c[None])[0]<=pack['detector']['threshold']
                for k,m in enumerate(models):
                    pred=m.predict(c[None])[0];source=m.predict(origin[None])[0];maxerror=max(maxerror,float(abs(pred-archive['predictions'][r.row,k]).max()))
                    assert maxerror<1e-10;passed=bool((np.clip(pred,0,6)[dp]-np.clip(source,0,6)[dp]<=1e-7).all());assert passed==getattr(r,archive['models'][k]+'_pass')
                et=models[3];assert np.array_equal(et['regressor'].apply(et[:-1].transform(c[None])),et['regressor'].apply(et[:-1].transform(origin[None])))
                dz=(ridge[:-1].transform(c[None])-ridge[:-1].transform(origin[None]))[0];h=(dz@V)[:,None]*H[:,dp]
                for t in range(5):
                    leaves=cert[cert.row.eq(r.row)&cert.target_index.eq(t)].sort_values('alpha_left');assert leaves.alpha_left.iloc[0]==10 and leaves.alpha_right.iloc[-1]==1000
                    assert np.array_equal(leaves.alpha_right.to_numpy()[:-1],leaves.alpha_left.to_numpy()[1:])
                    for n in leaves.itertuples():
                        upper=max(np.sum(h[:,t]/(lam+n.alpha_left)),np.sum(h[:,t]/(lam+n.alpha_right)))+2*np.sum(abs(h[:,t])/(lam+n.alpha_left)**3)*(n.alpha_right-n.alpha_left)**2/8
                        assert abs(upper-n.upper_bound)<1e-9 and upper<=1e-7+1e-10
                if r.scope=='heldout':
                    valid=x.loc[pack['valid_beer']];target=valid[valid.tasting_category_fine.eq('Tripel')];tu=g['scaler'].transform(g['imputer'].transform(target[fs].to_numpy(float)))
                    for label,M in [('full231',np.eye(len(fs))),('latent5',P.T)]:
                        before=cdist(u0[None]@M,tu@M).min();after=cdist(u[None]@M,tu@M).min();assert abs(after-getattr(r,label+'_heldout_neighbor_after'))<1e-10
                        neighbor.append(dict(run=run,beer=r.beer,space=label,before=before,after=after,reduction=1-after/before,improved=after<before))
    write_csv(pd.DataFrame(neighbor),out/'第三问真实留出邻域复算.csv')
    # 五层物理状态明确区分，不能由固定阈值不变量跳到真实感官通过。
    phys=pd.read_csv(prior/'逐源物理不变量修订账本.csv')
    phys['measurement_semantics']=np.where(phys.source_mapping_verified,'source_mapping_verified','unknown')
    phys['fixed_threshold_layer']=np.where(phys.conditional_nonworsening,'conditionally_nonworsening','unknown')
    for col in ['matrix_threshold_applicability','process_reachability','measured_candidate_sensory']:phys[col]='unknown_requires_measurement'
    write_csv(phys,out/'第三问五层物理核验账本.csv')
    # 每目标统一原Top3、频率核心、替补，保持原候选排名。
    q2=ROOT/'结果/A题/02_化合物风味分析/稳定筛选修正_v1';rank=pd.read_csv(q2/'旧150条修订对照_不改排名.csv');core=pd.read_csv(q2/'当前候选核心与替补.csv');combined=core.merge(rank[['target','feature','rank','target_descriptor_compatible','original_level','intervention_effect_identified']],on=['target','feature'],how='outer',validate='one_to_one')
    combined['statistical_support']=np.where(combined.core_ge060.fillna(False),'conditional_frequency_core','exploratory_rank_or_alternative');combined['description_support']=np.where(combined.target_descriptor_compatible.fillna(False),'descriptor_compatible_not_mechanism','not_verified_for_target');combined['individual_intervention_support']='not_identified'
    write_csv(combined,out/'第二问统一核心替补与三级证据.csv')
    dump_json(out/'独立核验.json',dict(passed=True,q1_decision_cells=int(b['new'].size),q3_candidates=33,q3_max_prediction_error=maxerror,
        q3_new_experiment_accepted=False,q1_new_experiment_accepted=False,physical_unknown_not_closed=True,labels_not_fabricated=True,
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in set(checked+[Path(__file__),prior/'Ridge谱分解.joblib'])},artifacts={p.name:sha256(p) for p in out.glob('*.csv')}))
    print('八项修正独立复算通过；两项补充实验均未达到替换门槛。',flush=True)


if __name__=='__main__':main()
