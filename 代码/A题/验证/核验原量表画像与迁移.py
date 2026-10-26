"""独立复算原量表画像、全部迁移路径、支持域与逐项约束；不采用求解器成功标识。"""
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
    if Path(sys.prefix).resolve()!=(ROOT/'代码/.conda/envs/mathorcup2026').resolve():raise RuntimeError('必须使用专属Conda')
    cfg=json.loads((ROOT/'代码/A题/配置/第三问原量表与迁移.json').read_text(encoding='utf-8'))
    out=ROOT/cfg['output_dir']; record=json.loads((out/'运行记录.json').read_text(encoding='utf-8'))
    for key in ['source_hashes','code_hashes']:
        for name,h in record[key].items():assert sha256(ROOT/name)==h,name
    for name,h in record['artifacts'].items():assert sha256(out/name)==h,name
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    y=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',dtype={'beer':str}).set_index('beer')
    cal=pd.read_excel(ROOT/'赛题/A题/附件/8.xlsx',sheet_name='Calibrated chemical dataset',dtype={'beer':str}).set_index('beer')
    paths=pd.read_csv(out/'迁移候选路径.csv',dtype={'source_beer':str})
    checks=pd.read_csv(out/'缺陷逐项检查.csv')
    chosen=pd.read_csv(out/'预设权重候选选择.csv',dtype={'source_beer':str})
    arrays=np.load(out/'迁移谱与画像.npz');C=arrays['spectra'];S=arrays['source_spectra'];P=arrays['predictions']
    features=arrays['features'].tolist();targets=arrays['targets'].tolist()
    locked=[features.index(f) for f in cfg['defect_fields']+cfg['frozen_derived_fields']]
    old=ROOT/cfg['generation_dir']; gen=np.load(old/'候选谱.npz')['spectra'];gi=pd.read_csv(old/'候选谱索引.csv')
    gp=np.load(out/'生成谱原量表画像.npz')['predictions']
    portrait=pd.read_csv(out/'生成谱原量表画像汇总.csv')
    hold=pd.read_csv(out/'真实留出感官预测.csv',dtype={'beer':str})
    maxpred=0.; maxdistance=0.; maxsupport=0.;summaries=[];realmetrics=[]
    fold_members=[]
    with threadpool_limits(limits=1):
        for run,rows in paths.groupby('run'):
            print(run,'独立核验',flush=True)
            bundle=joblib.load(out/'折内模型'/f'{run}.joblib');g=bundle['generator'];d=bundle['detector']
            tr=bundle['train_beer'];va=bundle['valid_beer']
            assert not set(tr)&set(va)
            sources=set(rows.source_beer)
            assert sources<=set(va if run!='full' else tr)
            if run!='full':fold_members.extend((run[:2],b) for b in sources)
            refit=make_model(cfg['q1_fixed_spec']).fit(x.loc[tr,features].to_numpy(float),y.loc[tr,targets].to_numpy(float))
            rr=rows.row.to_numpy(int)
            pp=np.clip(refit.predict(C[rr]),0,6);maxpred=max(maxpred,float(np.max(np.abs(pp-P[rr]))))
            gr=gi[gi.run.eq(run)].row.to_numpy(int)
            pg=np.clip(refit.predict(gen[gr]),0,6);maxpred=max(maxpred,float(np.max(np.abs(pg-gp[gr]))))
            if va:
                vpred=np.clip(refit.predict(x.loc[va,features].to_numpy(float)),0,6)
                hv=hold[hold.run.eq(run)].pivot(index='beer',columns='target',values='prediction_0_6').loc[va,targets].to_numpy(float)
                np.testing.assert_allclose(vpred,hv,atol=1e-12,rtol=0)
                for j,t in enumerate(targets):
                    realmetrics.append({'run':run,'target':t,'n':len(va),'mae_0_6':float(np.abs(vpred[:,j]-y.loc[va,t].to_numpy()).mean())})
            U=g['scaler'].transform(C[rr]);zt=g['centers'][cfg['target_style']]
            Z=g['pca'].transform(U)-zt
            dist=np.sum(Z*np.linalg.solve(g['covariance'],Z.T).T,axis=1)/Z.shape[1]
            maxdistance=max(maxdistance,float(np.max(np.abs(dist-rows.target_mahalanobis_per_dim))))
            filled=d['imputer'].transform(C[rr]); ds=d['scaler'].transform(filled)
            scores=np.log1p(cdist(ds,d['reference']).min(axis=1)/np.sqrt(len(features)))+((filled<d['minimum']-1e-10)|(filled>d['maximum']+1e-10)).mean(axis=1)
            maxsupport=max(maxsupport,float(np.max(np.abs(scores-rows.support_score))))
            np.testing.assert_array_equal(scores<=d['threshold'],rows.statistical_support_pass)
            for r in rows.itertuples():
                source=S[r.source_row]; src=g['imputer'].transform(x.loc[[r.source_beer],features].to_numpy(float))[0]
                np.testing.assert_array_equal(source,src)
                u0=g['scaler'].transform(src[None,:])[0];c=C[r.row]
                if r.step==0:np.testing.assert_array_equal(c,src)
                delta=(g['centers'][cfg['target_style']]-g['centers'][cfg['source_style']])@g['pca'].components_
                u=u0+r.step*delta
                if r.method=='locked_path' and r.step>0:
                    u=np.clip(u,g['u'].min(axis=0),g['u'].max(axis=0));u[locked]=u0[locked]
                expected=src.copy() if r.step==0 else g['scaler'].inverse_transform(u[None,:])[0]
                if r.method=='locked_path':expected[locked]=src[locked];np.testing.assert_array_equal(c[locked],src[locked])
                np.testing.assert_allclose(c,expected,atol=1e-10,rtol=0)
                actualcost=np.mean((g['scaler'].transform(c[None,:])[0]-u0)**2)
                assert abs(actualcost-r.change_cost_per_feature)<1e-10
                if va:
                    tv=[b for b in va if x.loc[b,'tasting_category_fine']==cfg['target_style']]
                    real=g['scaler'].transform(g['imputer'].transform(x.loc[tv,features].to_numpy(float)))
                    nearest=cdist(g['scaler'].transform(c[None,:]),real).min()/np.sqrt(len(features))
                    assert abs(nearest-r.target_heldout_nn_distance)<1e-10
                else:assert pd.isna(r.target_heldout_nn_distance)
                assert r.physical_verification_status=='information_insufficient'
                for f in ['DMS','X4VG']:
                    j=features.index(f);b=float(cal.loc[r.source_beer,f]);rawx=x.loc[r.source_beer,f]
                    ok=bool(np.isfinite(rawx) and b>0 and np.isclose(rawx,np.log10(b),atol=1e-7,rtol=1e-7))
                    for drow in checks[checks.row.eq(r.row)&checks.feature.eq(f)].itertuples():
                        assert ok==drow.applicable
                        if ok:
                            b0=max(b/drow.threshold-1,0);b1=max(10**c[j]/drow.threshold-1,0)
                            assert abs(b0-drow.source_excess)<1e-7 and abs(b1-drow.candidate_excess)<1e-7
                            assert bool(b1<=b0+1e-7)==drow.nonworsening
                        else:assert pd.isna(drow.source_excess) and pd.isna(drow.candidate_excess)
                local=checks[checks.row.eq(r.row)]
                applicable=local[local.applicable]
                assert len(applicable)==r.known_threshold_checks
                assert int(applicable.nonworsening.eq(False).sum())==r.known_threshold_failures
            for (style,method),ids in gi[gi.run.eq(run)].groupby(['style','method']):
                vals=gp[ids.row]
                pr=portrait[portrait.run.eq(run)&portrait['style'].eq(style)&portrait.method.eq(method)].set_index('target').loc[targets]
                np.testing.assert_allclose(vals.mean(axis=0),pr.mean_0_6,atol=1e-12,rtol=0)
                np.testing.assert_allclose(np.quantile(vals,.1,axis=0),pr.q10_0_6,atol=1e-12,rtol=0)
                np.testing.assert_allclose(np.quantile(vals,.9,axis=0),pr.q90_0_6,atol=1e-12,rtol=0)
    assert len(fold_members)==22 and len(set(fold_members))==22
    for sel in chosen.itertuples():
        pool=paths[paths.run.eq(sel.run)&paths.source_beer.eq(sel.source_beer)&paths.method.eq('locked_path')&paths.statistical_support_pass&paths.defect_coordinate_nonincrease&paths.known_threshold_failures.eq(0)].copy()
        if pool.empty:assert pd.isna(sel.selected_row)
        else:
            pool['objective']=pool.target_mahalanobis_per_dim+sel.cost_weight*pool.change_cost_per_feature
            winner=pool.sort_values(['objective','step']).iloc[0]
            assert sel.selected_row==winner.row
    assert maxpred<1e-10 and maxdistance<1e-10 and maxsupport<1e-10
    # 仅汇总预设主权重；所有源款留在分母中，未选择时不填造谱。
    for scope,include in [('heldout',paths.run.ne('full')),('full_display',paths.run.eq('full'))]:
        pp=paths[include]
        for (run,beer),rows in pp.groupby(['run','source_beer']):
            baseline=rows[rows.method.eq('center_path')&rows.step.eq(0)].iloc[0]
            for label,row in [('no_transfer',baseline),('center_step_1',rows[rows.method.eq('center_path')&rows.step.eq(1)].iloc[0])]:
                summaries.append({'scope':scope,'run':run,'source_beer':beer,'method':label,'available':True,'row':int(row.row),
                    'selected_step':row.step,'target_distance_reduction':1-row.target_mahalanobis_per_dim/baseline.target_mahalanobis_per_dim,
                    'change_cost':row.change_cost_per_feature,'support_pass':bool(row.statistical_support_pass),
                    'known_threshold_failures':int(row.known_threshold_failures),'heldout_target_nn':row.target_heldout_nn_distance,
                    'baseline_heldout_target_nn':baseline.target_heldout_nn_distance,'physical_pass':False})
            sel=chosen[chosen.run.eq(run)&chosen.source_beer.eq(beer)&chosen.cost_weight.eq(cfg['primary_cost_weight'])].iloc[0]
            if pd.isna(sel.selected_row):
                summaries.append({'scope':scope,'run':run,'source_beer':beer,'method':'locked_selected','available':False,'physical_pass':False})
            else:
                row=paths.iloc[int(sel.selected_row)]
                summaries.append({'scope':scope,'run':run,'source_beer':beer,'method':'locked_selected','available':True,'row':int(row.row),
                    'selected_step':row.step,'target_distance_reduction':1-row.target_mahalanobis_per_dim/baseline.target_mahalanobis_per_dim,
                    'change_cost':row.change_cost_per_feature,'support_pass':bool(row.statistical_support_pass),
                    'known_threshold_failures':int(row.known_threshold_failures),'heldout_target_nn':row.target_heldout_nn_distance,
                    'baseline_heldout_target_nn':baseline.target_heldout_nn_distance,'physical_pass':False})
    details=pd.DataFrame(summaries);write_csv(details,out/'迁移主对照明细.csv')
    summary=[]
    for (scope,method),g in details.groupby(['scope','method']):
        valid=g[g.available]
        summary.append({'scope':scope,'method':method,'attempts':len(g),'available':len(valid),
                        'positive_step_count':int(valid.selected_step.gt(0).sum()),
                        'mean_target_distance_reduction':valid.target_distance_reduction.mean(),
                        'mean_change_cost':valid.change_cost.mean(),'support_pass_count':int(valid.support_pass.fillna(False).sum()),
                        'known_threshold_failure_candidates':int(valid.known_threshold_failures.gt(0).sum()),
                        'mean_heldout_target_nn':valid.heldout_target_nn.mean(),
                        'mean_baseline_nn_matched_available':valid.baseline_heldout_target_nn.mean(),
                        'physical_verified_count':0})
    write_csv(pd.DataFrame(summary),out/'迁移主对照汇总.csv')
    write_csv(pd.DataFrame(realmetrics),out/'同折原量表预测误差.csv')
    result={'passed':True,'generated_prediction_cells_checked':int(gp.size),'portrait_summary_rows_checked':len(portrait),
            'migration_candidates_checked':len(paths),'source_beer_fold_pairs':len(fold_members),
            'unique_source_beers':paths.source_beer.nunique(),'threshold_check_rows':len(checks),
            'max_refit_prediction_difference':maxpred,'max_distance_difference':maxdistance,'max_support_score_difference':maxsupport,
            'zero_step_identity_verified':True,'locked_nine_coordinates_verified':True,'selection_recomputed':True,
            'heldout_target_distance_recomputed':True,'threshold_counts_recomputed':True,
            'migration_executed':True,'physical_feasibility_verified':False,
            'source_manifest_sha256':sha256(out/'运行记录.json'),'code_sha256':sha256(Path(__file__)),
            'summary_artifacts':{p:sha256(out/p) for p in ['迁移主对照明细.csv','迁移主对照汇总.csv','同折原量表预测误差.csv']}}
    dump_json(out/'独立核验.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2));print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':main()
