"""固定已拟合模型的事后诊断：分项对照、网格敏感性、逐款稳定性和秩口径生成评价。"""
from pathlib import Path
import sys,json
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv,git_head


def main():
    if Path(sys.prefix).resolve()!=(ROOT/'代码/.conda/envs/mathorcup2026').resolve():raise RuntimeError('必须使用仓库Conda')
    old=ROOT/'结果/A题/03_生成迁移/原量表与迁移_v1'
    out=ROOT/'结果/A题/03_生成迁移/补充分项复审_v1'
    if out.exists():raise FileExistsError(out)
    verification=json.loads((old/'独立核验.json').read_text(encoding='utf-8'))
    assert verification['passed']
    manifest=json.loads((old/'运行记录.json').read_text(encoding='utf-8'))
    for name,h in manifest['artifacts'].items():assert sha256(old/name)==h,name
    cfg=manifest['config'];out.mkdir(parents=True)
    arr=np.load(old/'迁移谱与画像.npz');C=arr['spectra'];S=arr['source_spectra'];features=arr['features'].tolist()
    paths=pd.read_csv(old/'迁移候选路径.csv',dtype={'source_beer':str})
    selection=pd.read_csv(old/'预设权重候选选择.csv',dtype={'source_beer':str})
    defects=pd.read_csv(old/'缺陷逐项检查.csv')
    details=pd.read_csv(old/'迁移主对照明细.csv',dtype={'source_beer':str})
    dp=[features.index(f) for f in cfg['defect_fields']]
    lock=dp+[features.index(f) for f in cfg['frozen_derived_fields']]
    free=[j for j in range(len(features)) if j not in lock]
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    genroot=ROOT/'结果/A题/03_生成迁移/有界对照_v2'
    gc=np.load(genroot/'候选谱.npz')['spectra'];gi=pd.read_csv(genroot/'候选谱索引.csv')
    ablations=[];grids=[];rankrows=[];mainrows=[];predrows=[];model_hashes={};max_old=0.
    with threadpool_limits(limits=1):
        for run,rr in paths[paths.run.ne('full')].groupby('run'):
            print(run,'分项及网格复审',flush=True)
            mp=old/'折内模型'/f'{run}.joblib';b=joblib.load(mp);model_hashes[mp.relative_to(ROOT).as_posix()]=sha256(mp)
            g=b['generator'];d=b['detector'];tr=b['train_beer'];va=b['valid_beer']
            delta=(g['centers'][cfg['target_style']]-g['centers'][cfg['source_style']])@g['pca'].components_
            target=[beer for beer in va if x.loc[beer,'tasting_category_fine']==cfg['target_style']]
            targetu=g['scaler'].transform(g['imputer'].transform(x.loc[target,features].to_numpy(float)))
            def assess(c,source,baseline_row):
                u=g['scaler'].transform(c[None,:])[0];u0=g['scaler'].transform(source[None,:])[0]
                z=g['pca'].transform(u[None,:])[0]-g['centers'][cfg['target_style']]
                dist=float(z@np.linalg.solve(g['covariance'],z)/len(z));cost=float(np.mean((u-u0)**2))
                df=d['imputer'].transform(c[None,:]);ds=d['scaler'].transform(df)
                score=float(np.log1p(cdist(ds,d['reference']).min()/np.sqrt(len(features)))+((df<d['minimum']-1e-10)|(df>d['maximum']+1e-10)).mean())
                dc=defects[defects.row.eq(baseline_row)&defects.applicable];fails=0
                for check in dc.itertuples():
                    after=max(10**c[features.index(check.feature)]/check.threshold-1,0)
                    fails+=after>check.source_excess+1e-7
                return {'target_distance':dist,'cost':cost,'objective':dist+cost,'support_pass':score<=d['threshold'],
                    'known_failures':int(fails),'known_checks':len(dc),'coordinate_nonincrease':bool((c[dp]<=source[dp]+1e-10).all()),
                    'heldout_nn':float(cdist(u[None,:],targetu).min()/np.sqrt(len(features))),
                    'heldout_nn_free222':float(cdist(u[None,free],targetu[:,free]).min()/np.sqrt(len(free)))}
            for beer,rows in rr.groupby('source_beer'):
                base=rows[rows.method.eq('center_path')&rows.step.eq(0)].iloc[0];source=S[int(base.source_row)]
                u0=g['scaler'].transform(source[None,:])[0]
                for name,clip,locked in [('center',False,[]),('range_only',True,[]),('range_defect4',True,dp),('range_lock9',True,lock)]:
                    u=u0+delta
                    if clip:u=np.clip(u,g['u'].min(axis=0),g['u'].max(axis=0))
                    u[locked]=u0[locked];c=g['scaler'].inverse_transform(u[None,:])[0];c[locked]=source[locked]
                    a=assess(c,source,base.row)
                    ablations.append({'run':run,'source_beer':beer,'variant':name,'step':1.,**a,
                                      'distance_reduction':1-a['target_distance']/base.target_mahalanobis_per_dim})
                    if name in ['center','range_lock9']:
                        prior=rows[rows.method.eq('center_path' if name=='center' else 'locked_path')&rows.step.eq(1)].iloc[0]
                        max_old=max(max_old,float(np.max(np.abs(c-C[int(prior.row)]))))
                        assert abs(a['target_distance']-prior.target_mahalanobis_per_dim)<1e-10
                pool=[]
                for step in np.linspace(0,1,21):
                    if step==0:c=source.copy()
                    else:
                        u=np.clip(u0+step*delta,g['u'].min(axis=0),g['u'].max(axis=0));u[lock]=u0[lock]
                        c=g['scaler'].inverse_transform(u[None,:])[0];c[lock]=source[lock]
                    a=assess(c,source,base.row);pool.append({'step':float(step),**a})
                feasible=[r for r in pool if r['support_pass'] and r['coordinate_nonincrease'] and r['known_failures']==0]
                winner=min(feasible,key=lambda r:(r['objective'],r['step'])) if feasible else None
                chosen=selection[selection.run.eq(run)&selection.source_beer.eq(beer)&selection.cost_weight.eq(1)].iloc[0]
                oldrow=paths.iloc[int(chosen.selected_row)];olda=assess(C[int(chosen.selected_row)],source,base.row)
                grids.append({'run':run,'source_beer':beer,'coarse_step':chosen.selected_step,
                              'coarse_objective':olda['objective'],'fine_step':winner['step'] if winner else np.nan,
                              'fine_objective':winner['objective'] if winner else np.nan,
                              'fine_available':winner is not None})
                assert winner is not None and winner['objective']<=olda['objective']+1e-10
                ba=assess(source,source,base.row)
                mainrows.append({'run':run,'source_beer':beer,'distance_reduction':1-olda['target_distance']/ba['target_distance'],
                    'heldout_nn_delta':olda['heldout_nn']-ba['heldout_nn'],
                    'free222_nn_delta':olda['heldout_nn_free222']-ba['heldout_nn_free222'],
                    'source_missing_features':int(oldrow.source_missing_features)})
                pos={t:j for j,t in enumerate(arr['targets'].tolist())}
                for t in ['dms','X4vg','diacetyl','t2n','stale_hops']:
                    delta_y=float(arr['predictions'][int(chosen.selected_row),pos[t]]-arr['predictions'][int(base.row),pos[t]])
                    predrows.append({'run':run,'source_beer':beer,'target':t,'predicted_change_0_6':delta_y,
                                     'observed_causal_effect':False})
            # 各字段以训练经验中秩作有界映射；此诊断会压缩外推尾部，不替代原尺度距离。
            train=g['imputer'].transform(x.loc[tr,features].to_numpy(float))
            tables=[]
            for j in range(len(features)):
                v,n=np.unique(train[:,j],return_counts=True);q=(np.cumsum(n)-n/2)/len(train);tables.append((v,q))
            def rank_transform(A):return np.column_stack([np.interp(A[:,j],v,q) for j,(v,q) in enumerate(tables)])
            for style in ['Tripel','Kriek','Lambic']:
                truth=x.loc[[beer for beer in va if x.loc[beer,'tasting_category_fine']==style],features].to_numpy(float)
                V=rank_transform(g['imputer'].transform(truth))
                for method in ['resample','shared_pca','bounded_quantile']:
                    ids=gi[gi.run.eq(run)&gi['style'].eq(style)&gi.method.eq(method)].row.to_numpy(int)
                    U=rank_transform(gc[ids]);score=float(np.mean([wasserstein_distance(U[:,j],V[:,j]) for j in range(len(features))]))
                    rankrows.append({'run':run,'style':style,'method':method,'train_rank_marginal_wasserstein':score})
    assert max_old<1e-10
    ab=pd.DataFrame(ablations);gr=pd.DataFrame(grids);main=pd.DataFrame(mainrows);pr=pd.DataFrame(predrows);rk=pd.DataFrame(rankrows)
    beer=main.groupby('source_beer').agg(distance_reduction=('distance_reduction','mean'),heldout_nn_delta=('heldout_nn_delta','mean'),
        free222_nn_delta=('free222_nn_delta','mean'),source_missing_features=('source_missing_features','max'),repeats=('run','size')).reset_index()
    assert len(beer)==11 and beer.repeats.eq(2).all()
    rng=np.random.default_rng(2026102609);draw=rng.integers(0,len(beer),(10000,len(beer)))
    stats=[]
    for col in ['distance_reduction','heldout_nn_delta','free222_nn_delta']:
        vals=beer[col].to_numpy();rep=vals[draw].mean(axis=1);loo=(vals.sum()-vals)/(len(vals)-1)
        stats.append({'metric':col,'mean':float(vals.mean()),'conditional_bootstrap_q025':float(np.quantile(rep,.025)),
                      'conditional_bootstrap_q975':float(np.quantile(rep,.975)),'leave_one_beer_out_min':float(loo.min()),
                      'leave_one_beer_out_max':float(loo.max()),'independent_test_claim':False})
    absummary=ab.groupby('variant').agg(n=('source_beer','size'),distance_reduction=('distance_reduction','mean'),cost=('cost','mean'),
        support_pass_count=('support_pass','sum'),known_failure_candidates=('known_failures',lambda a:a.gt(0).sum())).reset_index()
    psummary=pr.groupby('target').agg(mean_predicted_change=('predicted_change_0_6','mean'),positive_change_count=('predicted_change_0_6',lambda a:a.gt(1e-10).sum())).reset_index()
    for name,frame in [('分项对照',ab),('分项对照汇总',absummary),('步长网格敏感性',gr),('主候选逐折诊断',main),
                       ('按啤酒聚合稳定性',beer),('固定模型条件重采样',pd.DataFrame(stats)),('预测感官缺陷变化',pr),
                       ('预测感官缺陷变化汇总',psummary),('训练秩口径生成评价',rk),
                       ('训练秩口径生成评价汇总',rk.groupby(['style','method']).train_rank_marginal_wasserstein.mean().reset_index())]:write_csv(frame,out/f'{name}.csv')
    result={'passed':True,'analysis_type':'post_hoc_diagnostics_fixed_models_not_new_independent_experiment',
        'ablation_rows':len(ab),'dense_grid_candidates':22*21,'grid_refinements_with_changed_step':int((abs(gr.coarse_step-gr.fine_step)>1e-9).sum()),
        'max_objective_improvement':float((gr.coarse_objective-gr.fine_objective).max()),'unique_beers':len(beer),
        'rank_metric_groups':len(rk),'max_old_endpoint_spectrum_difference':max_old,'models_retrained':False,
        'git_head_at_run':git_head(),'code_sha256':sha256(Path(__file__)),
        'sources':{p.relative_to(ROOT).as_posix():sha256(p) for p in [old/'运行记录.json',old/'独立核验.json',old/'迁移谱与画像.npz',old/'迁移候选路径.csv',old/'缺陷逐项检查.csv',old/'预设权重候选选择.csv',genroot/'候选谱.npz',genroot/'候选谱索引.csv',ROOT/'赛题/A题/附件/1.csv']},
        'model_hashes':model_hashes,'artifacts':{p.name:sha256(p) for p in out.iterdir() if p.is_file()}}
    dump_json(out/'补充核验.json',result)
    print(absummary.to_string(index=False));print(pd.DataFrame(stats).to_string(index=False));print(psummary.to_string(index=False));print(json.dumps({k:v for k,v in result.items() if k not in ['sources','artifacts','model_hashes']},ensure_ascii=False))


if __name__=='__main__':main()
