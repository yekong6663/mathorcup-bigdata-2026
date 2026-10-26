"""原量表结构缺失与冻结迁移的未参与优化评估；历史产物只读。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv
from 评分预测.基线流程 import make_model
from 生成迁移.有界生成对照 import support_scores

CP=ROOT/'代码/A题/配置/联合审查落实.json'

def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cfg=json.loads(CP.read_text(encoding='utf8')); out=ROOT/cfg['output_dir']
    if (out/'运行记录.json').exists():
        raise FileExistsError('不覆盖成功运行；仅允许续跑尚未完成的本诊断')
    q1=ROOT/'结果/A题/01_感官评分/原始量表_v1'
    base=ROOT/'结果/A题/03_生成迁移/原量表与迁移_v1'
    qp=ROOT/'结果/A题/03_生成迁移/延续创新_v2'
    sources=[CP,Path(__file__),ROOT/'代码/A题/评分预测/基线流程.py',
             ROOT/'赛题/A题/附件/1.csv',ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',
             q1/'附件样本45维连续评分.csv',q1/'外层样本划分.csv',q1/'外层选择.csv',q1/'各模型原始量表折外预测.csv',
             ROOT/'结果/A题/00_数据审计/目标字段映射.csv',qp/'等代价逐源对照.csv',qp/'等代价谱与预测.npz',
             base/'迁移谱与画像.npz',base/'缺陷逐项检查.csv']
    sources+=[qp/'候选谱与预测.npz',base/'迁移候选路径.csv',ROOT/'代码/A题/生成迁移/有界生成对照.py']+sorted((base/'折内模型').glob('*.joblib'))+sorted((base/'预测器').glob('*.joblib'))
    hashes={str(p.relative_to(ROOT)):sha256(p) for p in sources}
    x=pd.read_csv(sources[3],dtype={'beer':str}).sort_values('beer').reset_index(drop=True)
    y=pd.read_csv(sources[4],dtype={'beer':str}).set_index('beer').loc[x.beer]
    features=x.columns[3:].tolist();targets=y.columns.tolist()
    primary=pd.read_csv(sources[5],nrows=0).columns.drop('beer').tolist()
    pos=[targets.index(t) for t in primary]
    X=x[features].to_numpy(float);Y=y.to_numpy(float);byid={b:i for i,b in enumerate(x.beer)}
    folds=pd.read_csv(sources[6],dtype={'beer':str});specs=pd.read_csv(sources[7])
    oof=pd.read_csv(sources[8],dtype={'beer':str});oof=oof[oof.model.eq('selected')]
    out.mkdir(parents=True,exist_ok=True);(out/'第一问').mkdir(exist_ok=True);(out/'第三问').mkdir(exist_ok=True)
    oldmap=pd.read_csv(sources[9]);mapping=[]
    for t in targets:
        old=oldmap[oldmap.target_column.eq(t)]
        mapping.append(dict(target=t,form_field=';'.join(old.form_field),in_scorecard=bool(len(old)),
            primary_45=t in primary,prefix_30=t.startswith(('A_','F_')),supervised=True,
            scale_status='verified_observed_panel_mean_0_6',source_version='raw_panel_v4',
            delivery_column=t,delivery_file='结果/A题/01_感官评分/原始量表_v1/附件样本真实量表评分长表.csv'))
    for t in ['A_acetaldehyde_unmapped','F_acetaldehyde_unmapped']:
        mapping.append(dict(target=t,form_field='Aroma乙醛' if t.startswith('A_') else 'Flavour乙醛',in_scorecard=True,primary_45=False,
            prefix_30=False,supervised=False,scale_status='missing_supervision_not_imputed',source_version='scorecard_only',
            delivery_column='',delivery_file=''))
    mapping=pd.DataFrame(mapping);assert len(mapping)==52 and mapping.supervised.sum()==50 and mapping.primary_45.sum()==45
    write_csv(mapping,out/'第一问/当前目标字段映射.csv')
    stats=[];indices=[];ps=[];truth=[];masks=[];oof_diff=[];protocols=[]
    with threadpool_limits(limits=1):
        for (rep,fold),sr in specs.groupby(['repeat','fold']):
            rr=folds[folds.repeat.eq(rep)];tr=[byid[b] for b in rr.loc[rr.outer_fold.ne(fold),'beer']]
            va=[byid[b] for b in rr.loc[rr.outer_fold.eq(fold),'beer']]
            assert not set(tr)&set(va)
            model=make_model(json.loads(sr.iloc[0].spec)).fit(X[tr],Y[tr])
            clean=np.clip(model.predict(X[va]),0,6)
            ref=oof[oof.repeat.eq(rep)&oof.fold.eq(fold)].pivot(index='beer',columns='target',values='prediction_0_6').loc[x.beer.iloc[va],targets].to_numpy()
            diff=float(np.max(np.abs(clean-ref)));assert diff<1e-8;oof_diff.append(diff)
            median=np.median(Y[tr],axis=0)
            corr=pd.DataFrame(X[tr]).corr(method='spearman').abs().fillna(0).to_numpy(copy=True);np.fill_diagonal(corr,0)
            anchor=int(corr.mean(axis=0).argmax())
            order=np.argsort(-corr[anchor],kind='stable');order=np.r_[anchor,order[order!=anchor]]
            scenarios=[('clean',0.,np.zeros_like(X[va],dtype=bool),'none')]
            for rate in cfg['rates']:
                cutoff=np.nanquantile(X[tr],rate,axis=0)
                low=np.isfinite(X[va])&(X[va]<=cutoff)
                block=np.zeros_like(low);block[:,order[:int(np.ceil(rate*len(features)))]]=True
                block &= np.isfinite(X[va])
                protocols.append(dict(repeat=int(rep),fold=int(fold),rate=rate,anchor=features[anchor],
                    block_fields=[features[j] for j in order[:int(np.ceil(rate*len(features)))]],train_low_cutoffs=cutoff.tolist()))
                for mech,mask in [('low_tail',low),('correlated_block',block)]:
                    scenarios.append((mech,rate,mask,'deterministic'))
                    for seedrep in range(3):
                        seed=cfg['seed']+int(rep)*10000+int(fold)*100+int(rate*100)+seedrep
                        rng=np.random.default_rng(seed);control=np.zeros_like(mask)
                        if mech=='low_tail':
                            for j in range(len(features)):
                                pool=np.flatnonzero(np.isfinite(X[va,j]));n=int(mask[:,j].sum())
                                control[rng.choice(pool,n,replace=False),j]=True
                            assert np.array_equal(mask.sum(axis=0),control.sum(axis=0))
                        else:
                            # 整列全遮蔽时逐列匹配必然复制原掩码，改为匹配总遮蔽数的分散缺失对照。
                            pool=np.flatnonzero(np.isfinite(X[va]).ravel())
                            control.flat[rng.choice(pool,int(mask.sum()),replace=False)]=True
                        assert mask.sum()==control.sum()
                        scenarios.append((mech+'_matched_random',rate,control,str(seed)))
            for mech,rate,mask,seed in scenarios:
                xx=X[va].copy();xx[mask]=np.nan
                pred=np.clip(model.predict(xx),0,6);err=np.abs(pred[:,pos]-Y[va][:,pos])
                start=len(indices)
                for k,i in enumerate(va):
                    indices.append(dict(row=len(indices),repeat=int(rep),fold=int(fold),beer=x.beer.iloc[i],mechanism=mech,rate=rate,seed=seed))
                ps.extend(pred);truth.extend(Y[va]);masks.extend(mask)
                stats.append(dict(repeat=int(rep),fold=int(fold),mechanism=mech,rate=rate,seed=seed,n=len(va),
                    masked_cells=int(mask.sum()),observed_cells=int(np.isfinite(X[va]).sum()),
                    mae=float(err.mean()),clean_mae=float(np.abs(clean[:,pos]-Y[va][:,pos]).mean()),
                    median_mae=float(np.abs(median[pos]-Y[va][:,pos]).mean()),start_row=start))
            print(f'原量表结构缺失核验 {rep}/{fold} 完成',flush=True)
    write_csv(pd.DataFrame(stats),out/'第一问/缺失逐折指标.csv');write_csv(pd.DataFrame(indices),out/'第一问/缺失预测索引.csv')
    np.savez_compressed(out/'第一问/缺失预测与掩码.npz',prediction=np.array(ps),truth=np.array(truth),mask=np.array(masks),targets=targets,features=features)
    dump_json(out/'第一问/训练侧掩码规则.json',protocols)
    summary=pd.DataFrame(stats).groupby(['mechanism','rate']).agg(mae=('mae','mean'),clean_mae=('clean_mae','mean'),median_mae=('median_mae','mean'),fold_evaluations=('n','size'),masked_cells=('masked_cells','sum'),observed_cells=('observed_cells','sum')).reset_index()
    summary['mae_increase']=summary.mae-summary.clean_mae;summary['actual_mask_rate']=summary.masked_cells/summary.observed_cells
    write_csv(summary,out/'第一问/缺失汇总.csv')
    primary_oof=oof[oof.target.isin(primary)].copy()
    confusion=pd.crosstab(primary_oof.observed_panel_grade_0_6,primary_oof.prediction_grade_0_6).reindex(index=range(7),columns=range(7),fill_value=0)
    confusion.index.name='true_grade';write_csv(confusion.reset_index(),out/'第一问/等级混淆计数.csv')
    targetstats=[]
    for t,g in primary_oof.groupby('target'):
        tail=g[g.observed_panel_grade_0_6.ge(4)]
        targetstats.append(dict(target=t,mae=float((g.prediction_0_6-g.observed_raw_mean_0_6).abs().mean()),
            tail_units=len(tail),tail_unique_beers=tail.beer.nunique(),tail_accuracy=float(tail.prediction_grade_0_6.eq(tail.observed_panel_grade_0_6).mean()) if len(tail) else np.nan))
    write_csv(pd.DataFrame(targetstats),out/'第一问/逐目标尾部诊断.csv')
    # 冻结 lambda=1 的等代价候选；Ridge不参与候选生成或选择。
    tab=pd.read_csv(qp/'等代价逐源对照.csv',dtype={'source_beer':str});tab=tab[tab.cost_weight.eq(1)]
    arr=np.load(qp/'等代价谱与预测.npz');oldarr=np.load(base/'迁移谱与画像.npz')
    candidates=np.load(qp/'候选谱与预测.npz')
    oldpaths=pd.read_csv(base/'迁移候选路径.csv',dtype={'source_beer':str})
    checks=pd.read_csv(base/'缺陷逐项检查.csv')
    defects=['dms','X4vg','diacetyl','t2n','stale_hops'];fields=['DMS','X4VG','X2.3.butanedione','X.E..2.nonenal','']
    dp=[targets.index(t) for t in defects];rows=[];valid=[];physical=[];spectra=[];predpack=[];origpack=[]
    with threadpool_limits(limits=1):
        for run,rr in tab.groupby('run'):
            bundle=joblib.load(base/'折内模型'/f'{run}.joblib');tr=[byid[b] for b in bundle['train_beer']];va=[byid[b] for b in bundle['valid_beer']]
            assert not set(tr)&set(va)
            ridge=make_model(cfg['q3_evaluator']).fit(X[tr],Y[tr]);pls=joblib.load(base/'预测器'/f'{run}.joblib')
            for name,model in [('Ridge1000',ridge),('PLS_optimizer',pls)]:
                if va:
                    p=np.clip(model.predict(X[va]),0,6)
                    for i,idx in enumerate(va):
                        for j,t in enumerate(targets):valid.append(dict(run=run,beer=x.beer.iloc[idx],model=name,target=t,truth=Y[idx,j],prediction=p[i,j]))
            for r in rr.itertuples():
                origin=oldarr['source_spectra'][r.source_row];original=X[byid[r.source_beer]]
                missing=';'.join(np.array(features)[np.isnan(original)])
                for method,c in [('locked_path',candidates['spectra'][r.baseline_row]),('equal_cost_qp',arr['spectra'][r.row])]:
                    source_check=oldpaths[oldpaths.run.eq(run)&oldpaths.source_beer.eq(r.source_beer)&oldpaths.method.eq('locked_path')&oldpaths.step.eq(0)].iloc[0]
                    dr=checks[checks.row.eq(source_check.row)]
                    # 两种方案同样冻结九字段，旧已知阈值状态才可沿用。
                    locked=['DMS','X4VG','X2.3.butanedione','X.E..2.nonenal','kcalperc','esters_sum','acids_sum','aroma_hops_sum','sulfur_sum']
                    assert np.max(np.abs(c[[features.index(f) for f in locked]]-origin[[features.index(f) for f in locked]]))<1e-9
                    support=float(support_scores(bundle['detector'],c[None])[0])
                    support_pass=support<=bundle['detector']['threshold']
                    assert support_pass
                    for d,f in zip(defects,fields):
                        dc=dr[dr.feature.eq(f)];known=dc[dc.applicable]
                        status='conditional_pass' if len(known)==2 and known.nonworsening.all() else 'unknown'
                        physical.append(dict(run=run,scope=r.scope,beer=r.source_beer,method=method,defect=d,field=f,
                            physical_status=status,known_threshold_checks=len(known),physical_complete=False,
                            reason='two_fixed_threshold_scenarios_and_verified_source_mapping' if status=='conditional_pass' else 'mapping_units_or_threshold_not_verified',
                            source_missing_fields=missing,support_pass=bool(support_pass),support_score=support,
                            support_threshold=float(bundle['detector']['threshold'])))
                    for name,model in [('Ridge1000',ridge),('PLS_optimizer',pls)]:
                        p=np.clip(model.predict(c[None])[0],0,6);p0=np.clip(model.predict(origin[None])[0],0,6)
                        delta=p[dp]-p0[dp]
                        rows.append(dict(row=len(rows),run=run,scope=r.scope,beer=r.source_beer,method=method,evaluator=name,
                            all_five_pass=bool((delta<=cfg['tolerance']).all()),max_increase=float(delta.max()),
                            source_missing_fields=missing,**{f'delta_{t}':float(delta[k]) for k,t in enumerate(defects)}))
                        spectra.append(c);predpack.append(p);origpack.append(p0)
            print(f'冻结候选额外评估 {run} 完成',flush=True)
    result=pd.DataFrame(rows);write_csv(result,out/'第三问/冻结候选双评估器.csv')
    write_csv(pd.DataFrame(valid),out/'第三问/评估器真实留出预测.csv')
    write_csv(pd.DataFrame(physical),out/'第三问/五类缺陷物理覆盖.csv')
    np.savez_compressed(out/'第三问/双评估器预测.npz',candidate_prediction=np.array(predpack),source_prediction=np.array(origpack),spectra=np.array(spectra),targets=targets,features=features)
    summary3=result.groupby(['scope','method','evaluator']).agg(n=('row','size'),all_five_pass=('all_five_pass','sum'),max_increase=('max_increase','max'),**{f'delta_{t}':(f'delta_{t}','mean') for t in defects}).reset_index()
    write_csv(summary3,out/'第三问/双评估器汇总.csv')
    assert hashes=={str(p.relative_to(ROOT)):sha256(p) for p in sources}
    dump_json(out/'运行记录.json',dict(status='completed',inputs=hashes,max_q1_saved_oof_difference=max(oof_diff),
        scope=cfg['scope'],no_candidate_reselection=True,artifacts={p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file()}))
    print(summary.to_string(index=False));print(summary3.to_string(index=False))

if __name__=='__main__':main()
