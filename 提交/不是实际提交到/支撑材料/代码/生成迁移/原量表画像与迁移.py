"""复用已验证生成谱，更新同折原量表画像，并执行保守统计迁移。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv,git_head
from 评分预测.基线流程 import make_model
from 生成迁移.首轮生成 import fit_generator
from 生成迁移.有界生成对照 import fit_support,support_scores

CP=ROOT/'代码/A题/配置/第三问原量表与迁移.json'


def main():
    if Path(sys.prefix).resolve()!=(ROOT/'代码/.conda/envs/mathorcup2026').resolve():
        raise RuntimeError('必须使用仓库专属Conda')
    cfg=json.loads(CP.read_text(encoding='utf-8'))
    gc=json.loads((ROOT/'代码/A题/配置/第三问有界生成.json').read_text(encoding='utf-8'))
    out=ROOT/cfg['output_dir']; old=ROOT/cfg['generation_dir']
    if out.exists():raise FileExistsError('禁止覆盖已存在实验目录')
    for p in [old/'独立核验.json',ROOT/'结果/A题/01_感官评分/原始量表_v1/独立核验.json']:
        if not json.loads(p.read_text(encoding='utf-8'))['passed']:raise ValueError('前阶段核验未通过')
    manifest=json.loads((old/'运行记录.json').read_text(encoding='utf-8'))
    for name,h in manifest['artifacts'].items():
        if sha256(old/name)!=h:raise ValueError(f'生成产物变化：{name}')
    source=[CP,ROOT/'代码/A题/配置/第三问有界生成.json',ROOT/'赛题/A题/附件/1.csv',ROOT/'赛题/A题/附件/8.xlsx',
            ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',
            ROOT/'结果/A题/01_感官评分/原始量表_v1/原始量表逐目标使用提示.csv',ROOT/cfg['splits'],
            old/'候选谱.npz',old/'候选谱索引.csv',ROOT/'结果/A题/03_生成迁移/首轮生成_v1/字段合同.csv']
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in source}
    x=pd.read_csv(source[2],dtype={'beer':str}).sort_values('beer').reset_index(drop=True)
    raw=pd.read_csv(source[4],dtype={'beer':str}).set_index('beer').loc[x.beer]
    arr=np.load(old/'候选谱.npz'); features=arr['features'].tolist(); spectra=arr['spectra']
    X=x[features].to_numpy(float); Y=raw.to_numpy(float); targets=raw.columns.tolist(); styles=x.tasting_category_fine.to_numpy()
    idx=pd.read_csv(old/'候选谱索引.csv'); splits=pd.read_csv(ROOT/cfg['splits'],dtype={'beer':str})
    tips=pd.read_csv(source[5]).set_index('target').loc[targets]
    cal=pd.read_excel(source[3],sheet_name='Calibrated chemical dataset',dtype={'beer':str}).set_index('beer')
    fields=pd.read_csv(source[-1]).set_index('feature')
    byid={b:i for i,b in enumerate(x.beer)}
    locked=[features.index(f) for f in cfg['defect_fields']+cfg['frozen_derived_fields']]
    dpos=[features.index(f) for f in cfg['defect_fields']]
    out.mkdir(parents=True)
    (out/'折内模型').mkdir()
    (out/'预测器').mkdir()
    portraits=[]; holdout=[]; pathrows=[]; defectrows=[]; selections=[]; models=[]
    allpaths=[]; sources=[]; generated_predictions=np.full((len(spectra),len(targets)),np.nan)
    jobs=sorted(idx.run.unique())
    with threadpool_limits(limits=1):
        for run_id,run in enumerate(jobs):
            tr=np.arange(len(x)) if run=='full' else np.array([byid[b] for b in splits.loc[splits.run.eq(run)&splits.part.eq('train'),'beer']])
            va=np.array([],dtype=int) if run=='full' else np.array([byid[b] for b in splits.loc[splits.run.eq(run)&splits.part.eq('valid'),'beer']])
            if set(tr)&set(va):raise ValueError('训练验证重叠')
            print(run, '原量表画像与源款迁移',flush=True)
            predictor=make_model(cfg['q1_fixed_spec']).fit(X[tr],Y[tr])
            joblib.dump(predictor,out/'预测器'/f'{run}.joblib',compress=3)
            if len(va):
                hp=np.clip(predictor.predict(X[va]),0,6)
                for i,j in enumerate(va):
                    holdout.extend({'run':run,'beer':x.beer.iloc[j],'target':t,'true_mean_0_6':Y[j,k],
                                    'prediction_0_6':hp[i,k]} for k,t in enumerate(targets))
            here=idx[idx.run.eq(run)]
            for (style,method),ii in here.groupby(['style','method']):
                row=ii.row.to_numpy(int); pp=np.clip(predictor.predict(spectra[row]),0,6)
                generated_predictions[row]=pp
                for k,t in enumerate(targets):
                    portraits.append({'run':run,'style':style,'method':method,'target':t,
                        'mean_0_6':pp[:,k].mean(),'q10_0_6':np.quantile(pp[:,k],.1),'q90_0_6':np.quantile(pp[:,k],.9),
                        'q1_mae_improved':bool(tips.loc[t,'mae_improved']),
                        'q1_negative_r2':bool(tips.loc[t,'negative_r2']),
                        'scale':'predicted_panel_mean_0_6_not_observed_generated_sample',
                        'interval_semantics':'candidate_spread_not_confidence_interval'})
            g=fit_generator(X[tr],styles[tr],gc)
            detector,ref,calidx,_=fit_support(X[tr],gc['seed']+run_id*100,gc)
            ztarget=g['centers'][cfg['target_style']]; zsource=g['centers'][cfg['source_style']]
            delta=(ztarget-zsource)@g['pca'].components_
            inv=np.linalg.inv(g['covariance'])
            lo,hi=g['u'].min(axis=0),g['u'].max(axis=0)
            joblib.dump({'generator':g,'detector':detector,'train_beer':x.beer.iloc[tr].tolist(),
                         'valid_beer':x.beer.iloc[va].tolist()},out/'折内模型'/f'{run}.joblib',compress=3)
            pool=np.arange(len(x)) if run=='full' else va
            source_indices=pool[styles[pool]==cfg['source_style']]
            target_valid=va[styles[va]==cfg['target_style']] if len(va) else np.array([],dtype=int)
            target_real=g['scaler'].transform(g['imputer'].transform(X[target_valid])) if len(target_valid) else None
            for si in source_indices:
                beer=x.beer.iloc[si]
                filled=g['imputer'].transform(X[si:si+1])[0]
                u0=g['scaler'].transform(filled[None,:])[0]
                source_id=len(sources);sources.append(filled)
                source_rows=[]
                for method in ['center_path','locked_path']:
                    for step in cfg['steps']:
                        u=u0+step*delta
                        if method=='locked_path' and step>0:
                            u=np.clip(u,lo,hi);u[locked]=u0[locked]
                        c=filled.copy() if step==0 else g['scaler'].inverse_transform(u[None,:])[0]
                        if method=='locked_path':c[locked]=filled[locked]
                        u=g['scaler'].transform(c[None,:])[0]
                        z=g['pca'].transform(u[None,:])[0]-ztarget
                        dist=float(z@inv@z/len(z));cost=float(np.mean((u-u0)**2))
                        score=float(support_scores(detector,c[None,:])[0])
                        rid=len(pathrows);allpaths.append(c)
                        row={'row':rid,'source_row':source_id,'run':run,'source_beer':beer,'method':method,'step':step,
                             'target_mahalanobis_per_dim':dist,'change_cost_per_feature':cost,
                             'support_score':score,'support_threshold':detector['threshold'],
                             'statistical_support_pass':score<=detector['threshold'],
                             'defect_coordinate_nonincrease':bool((c[dpos]<=filled[dpos]+1e-10).all()),
                             'locked_coordinate_max_change':float(np.max(np.abs(c[locked]-filled[locked]))),
                             'source_missing_features':int(np.isnan(X[si]).sum()),
                             'target_heldout_nn_distance':float(cdist(u[None,:],target_real).min()/np.sqrt(len(u))) if target_real is not None else np.nan,
                             'physical_verification_status':'information_insufficient',
                             'derived_identity_verified':False,'stale_hops_verified':False}
                        local_defects=[]
                        for f in ['DMS','X4VG']:
                            j=features.index(f); base=float(cal.loc[beer,f])
                            applicable=bool(np.isfinite(X[si,j]) and base>0 and np.isclose(X[si,j],np.log10(base),atol=1e-7,rtol=1e-7))
                            for kind in ['mean','median']:
                                tau=float(fields.loc[f,f'threshold_{kind}_metadata'])
                                before=float(max(base/tau-1,0)) if applicable else np.nan
                                after=float(max(10**c[j]/tau-1,0)) if applicable else np.nan
                                passed=bool(after<=before+1e-7) if applicable else None
                                dr={'row':rid,'feature':f,'threshold_kind':kind,'threshold':tau,
                                    'unit':fields.loc[f,'unit_metadata'],'applicable':applicable,
                                    'source_excess':before,'candidate_excess':after,'nonworsening':passed,
                                    'status':'conditional_positive_log_domain' if applicable else 'unknown_zero_or_unmatched_source'}
                                defectrows.append(dr);local_defects.append(dr)
                        tested=[v for v in local_defects if v['applicable']]
                        row['known_threshold_checks']=len(tested)
                        row['known_threshold_failures']=sum(not v['nonworsening'] for v in tested)
                        row['known_defect_constraints_status']='fail' if row['known_threshold_failures'] else ('pass_partial' if tested else 'information_insufficient')
                        pathrows.append(row);source_rows.append(row)
                for weight in cfg['cost_weights']:
                    choices=[v for v in source_rows if v['method']=='locked_path' and v['statistical_support_pass'] and v['defect_coordinate_nonincrease'] and v['known_threshold_failures']==0]
                    chosen=min(choices,key=lambda v:(v['target_mahalanobis_per_dim']+weight*v['change_cost_per_feature'],v['step'])) if choices else None
                    selections.append({'run':run,'source_beer':beer,'cost_weight':weight,'selected_row':chosen['row'] if chosen else None,
                        'selected_step':chosen['step'] if chosen else None,'selection_status':'selected_partial_constraints_only' if chosen else 'no_statistically_supported_candidate',
                        'physical_verification_status':'information_insufficient'})
            models.append({'run':run,'train_count':len(tr),'heldout_count':len(va),'source_count':len(source_indices),
                           'target_training_count':int((styles[tr]==cfg['target_style']).sum()),
                           'target_heldout_count':len(target_valid),'source_role':'full_fit_display' if run=='full' else 'heldout_source'})
    paths=np.array(allpaths); path_table=pd.DataFrame(pathrows)
    if not np.isfinite(paths).all() or not np.isfinite(generated_predictions).all():raise ValueError('存在非有限输出')
    migration_predictions=np.empty((len(paths),len(targets)))
    with threadpool_limits(limits=1):
        for run,rr in path_table.groupby('run'):
            pred=joblib.load(out/'预测器'/f'{run}.joblib')
            migration_predictions[rr.row]=np.clip(pred.predict(paths[rr.row]),0,6)
    np.savez_compressed(out/'迁移谱与画像.npz',spectra=paths,source_spectra=np.array(sources),
                        predictions=migration_predictions,features=np.array(features),targets=np.array(targets))
    np.savez_compressed(out/'生成谱原量表画像.npz',predictions=generated_predictions,targets=np.array(targets))
    for name,rows in [('生成谱原量表画像汇总',portraits),('真实留出感官预测',holdout),('迁移候选路径',pathrows),
                      ('缺陷逐项检查',defectrows),('预设权重候选选择',selections),('运行分组',models)]:write_csv(pd.DataFrame(rows),out/f'{name}.csv')
    srcframe=x[x.tasting_category_fine.eq(cfg['source_style'])][['beer','tasting_category_fine']].copy()
    write_csv(srcframe,out/'源风格样本清单.csv')
    codes=[Path(__file__),ROOT/'代码/A题/生成迁移/首轮生成.py',ROOT/'代码/A题/生成迁移/有界生成对照.py',ROOT/'代码/A题/评分预测/基线流程.py']
    if hashes!={p.relative_to(ROOT).as_posix():sha256(p) for p in source}:raise ValueError('输入运行期间变化')
    dump_json(out/'运行记录.json',{'status':'completed_pending_independent_check','config':cfg,
        'git_head_at_run':git_head(),'source_hashes':hashes,'code_hashes':{p.relative_to(ROOT).as_posix():sha256(p) for p in codes},
        'generated_spectra_reused':len(spectra),'generated_portrait_rows':len(portraits),
        'migration_candidates':len(paths),'unique_source_beers':len(srcframe),'migration_executed':True,
        'physical_feasibility_verified':False,'individual_causal_effect_identified':False,
        'artifacts':{p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file()}})
    print(json.dumps({'out':str(out),'migration_candidates':len(paths),'source_beers':len(srcframe)},ensure_ascii=False))


if __name__=='__main__':main()
