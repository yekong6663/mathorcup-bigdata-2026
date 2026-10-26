"""固定协议重训练：保存全部折外预测、选择依据及验收结果，不覆盖旧模型。"""
from pathlib import Path
import sys,json,time
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv
from 评分预测.缺失与尾部模型 import fit_nested,scenarios,grade,decide,grade_metrics,NAMES,SCENARIOS

CP=ROOT/'代码/A题/配置/第一问缺失与尾部改进.json'


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cfg=json.loads(CP.read_text(encoding='utf8'));out=ROOT/cfg['output_dir']
    if (out/'运行记录.json').exists():raise FileExistsError('禁止覆盖本轮成功实验')
    out.mkdir(parents=True,exist_ok=True);(out/'折内模型').mkdir(exist_ok=True)
    q1=ROOT/'结果/A题/01_感官评分/原始量表_v1'
    files=[ROOT/'赛题/A题/附件/1.csv',ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',q1/'外层样本划分.csv',q1/'附件样本45维连续评分.csv',CP,Path(__file__),ROOT/'代码/A题/评分预测/缺失与尾部模型.py']
    x=pd.read_csv(files[0],dtype={'beer':str}).sort_values('beer').reset_index(drop=True)
    y=pd.read_csv(files[1],dtype={'beer':str}).set_index('beer').loc[x.beer]
    folds=pd.read_csv(files[2],dtype={'beer':str});features=x.columns[3:].tolist();targets=y.columns.tolist()
    primary=np.array([t in pd.read_csv(files[3],nrows=0).columns for t in targets]);assert primary.sum()==45
    X=x[features].to_numpy(float);Y=y.to_numpy(float);byid={b:i for i,b in enumerate(x.beer)}
    # 本数据无相同特征酒款；若后续加入重复谱，必须改为分组内层划分。
    assert pd.util.hash_pandas_object(x[features],index=False).nunique()==len(x)
    predictions=[];truth=[];grades=[];indices=[];rows=[];logs=[];masks=[];started=time.time()
    with threadpool_limits(limits=1):
        for rep,rr in folds.groupby('repeat'):
            for f in sorted(rr.outer_fold.unique()):
                tr=np.array([byid[b] for b in rr.loc[rr.outer_fold.ne(f),'beer']]);va=np.array([byid[b] for b in rr.loc[rr.outer_fold.eq(f),'beer']])
                assert not set(tr)&set(va)
                models,sel,edges,log=fit_nested(X[tr],Y[tr],primary,cfg,cfg['seed']+100*int(rep)+int(f))
                log.update(repeat=int(rep),fold=int(f),train_beer=x.beer.iloc[tr].tolist(),valid_beer=x.beer.iloc[va].tolist(),
                    q10=models.rule['q10'].tolist(),q20=models.rule['q20'].tolist(),block_fields=np.array(features)[models.rule['block']].tolist())
                logs.append(log);joblib.dump(dict(model=models,selected=sel,thresholds=edges,features=features,targets=targets,train_beer=log['train_beer']),out/'折内模型'/f'r{rep}_f{f}.joblib',compress=3)
                median=np.tile(np.median(Y[tr],axis=0),(len(va),1))
                for scene,xx in scenarios(X[va],models.rule,cfg['seed']+10000*int(rep)+int(f)).items():
                    pp=models.predict_all(xx);pp['selected']=pp[sel];pp['median']=median
                    for name,P in pp.items():
                        G=decide(P,edges) if name=='selected' else grade(P)
                        start=len(indices)
                        for k,i in enumerate(va):indices.append(dict(row=len(indices),repeat=int(rep),fold=int(f),beer=x.beer.iloc[i],scenario=scene,model=name))
                        predictions.extend(P);truth.extend(Y[va]);grades.extend(G);masks.extend(np.isnan(xx))
                        rows.append(dict(repeat=int(rep),fold=int(f),scenario=scene,model=name,n=len(va),start=start,
                            mae=float(np.abs(P[:,primary]-Y[va][:,primary]).mean()),masked_fraction=float(np.isnan(xx).mean()),
                            **grade_metrics(grade(Y[va][:,primary]),G[:,primary])))
                print(f'外层 {rep}/{f}: {sel}; {log["ordinal_choice"]}; elapsed {time.time()-started:.1f}s',flush=True)
        models,sel,edges,finallog=fit_nested(X,Y,primary,cfg,cfg['seed']+99999)
        joblib.dump(dict(model=models,selected=sel,thresholds=edges,features=features,targets=targets,scope='exploratory_q1_only'),out/'改进候选模型.joblib',compress=3)
    P=np.asarray(predictions);T=np.asarray(truth);G=np.asarray(grades);ix=pd.DataFrame(indices)
    np.savez_compressed(out/'折外预测.npz',prediction=P,truth=T,decision=G,missing=np.asarray(masks),features=features,targets=targets,primary=primary)
    write_csv(ix,out/'折外索引.csv');write_csv(pd.DataFrame(rows),out/'逐折指标.csv');dump_json(out/'内层选择与训练规则.json',logs);dump_json(out/'全量训练选择.json',finallog)
    sums=[];graded=[]
    for (scene,name),group in ix.groupby(['scenario','model']):
        ids=group.index.to_numpy();tt=grade(T[ids][:,primary]);gg=G[ids][:,primary]
        sums.append(dict(scenario=scene,model=name,mae=float(np.abs(P[ids][:,primary]-T[ids][:,primary]).mean()),**grade_metrics(tt,gg)))
        if scene=='clean':
            for k in range(7):
                use=tt==k;pred=gg==k
                graded.append(dict(model=name,grade=k,n=int(use.sum()),correct=int((use&pred).sum()),
                    recall=float((use&pred).sum()/use.sum()) if use.any() else None,
                    precision=float((use&pred).sum()/pred.sum()) if pred.any() else None,predicted=int(pred.sum())))
    summary=pd.DataFrame(sums);write_csv(summary,out/'场景汇总.csv');write_csv(pd.DataFrame(graded),out/'逐等级指标.csv')
    # 每个酒款两轮合并，再按酒款重采样，区分连续误差与等级决策收益。
    bootstrap=[];rng=np.random.default_rng(cfg['seed']);sample=rng.integers(0,len(x),(2000,len(x)))
    for scene in SCENARIOS:
        per={}
        for m in ['baseline','selected']:
            use=ix[(ix.scenario==scene)&(ix.model==m)];ids=use.index.to_numpy()
            e=np.abs(P[ids][:,primary]-T[ids][:,primary]).mean(axis=1)
            per[m]=pd.DataFrame({'beer':use.beer.to_numpy(),'err':e}).groupby('beer').err.mean().reindex(x.beer).to_numpy()
        delta=per['baseline']-per['selected'];ci=np.quantile(delta[sample].mean(axis=1),[.025,.975])
        bootstrap.append(dict(scenario=scene,baseline_minus_selected_mae=float(delta.mean()),ci_lower=ci[0],ci_upper=ci[1],bootstrap_units=250))
    write_csv(pd.DataFrame(bootstrap),out/'逐酒款配对bootstrap.csv')
    s=summary.set_index(['scenario','model']);b=s.loc[('clean','baseline')];v=s.loc[('clean','selected')];a=cfg['acceptance']
    checks=dict(clean_mae=v.mae<=b.mae+a['clean_mae_increase_at_most'],
        low20_improves=s.loc[('low20','baseline'),'mae']-s.loc[('low20','selected'),'mae']>=a['low20_mae_improvement_at_least'],
        low20_beats_median=s.loc[('low20','median'),'mae']-s.loc[('low20','selected'),'mae']>=a['low20_mae_below_median_by'],
        other_scenarios=all(s.loc[(c,'selected'),'mae']<=s.loc[(c,'baseline'),'mae']+a['other_scenario_mae_increase_at_most'] for c in ['low10','random20','block20']),
        tail_exact=v.tail_exact>=b.tail_exact+a['tail_exact_accuracy_gain_at_least'],
        overall_accuracy=v.accuracy>=b.accuracy-a['overall_grade_accuracy_loss_at_most'],
        high_precision=v.high_precision>=b.high_precision-a['high_grade_precision_loss_at_most'])
    dump_json(out/'预设验收.json',dict(checks={k:bool(v) for k,v in checks.items()},all_passed=bool(all(checks.values())),
        missing_labels_resolved=False,external_validation=False,q3_model_changed=False))
    dump_json(out/'运行记录.json',dict(status='completed',seconds=time.time()-started,config=cfg,
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in files},
        artifacts={p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='运行记录.json'}))
    print(summary[summary.model.isin(['baseline','selected','median'])].to_string(index=False),flush=True)
    print(json.dumps(checks,default=bool),flush=True)


if __name__=='__main__':main()
