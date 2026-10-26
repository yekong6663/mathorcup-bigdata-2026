"""独立核对预测、训练隔离、验收及额外缺失压力；不重新选模型。"""
from pathlib import Path
import sys,json,itertools
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv
from 评分预测.缺失与尾部模型 import scenarios,grade,decide,ordinal_thresholds


def main():
    out=ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1'
    record=json.loads((out/'运行记录.json').read_text(encoding='utf8'));cfg=record['config']
    for name,h in record['inputs'].items():assert sha256(ROOT/name)==h,name
    for name,h in record['artifacts'].items():assert sha256(out/name)==h,name
    a=np.load(out/'折外预测.npz');ix=pd.read_csv(out/'折外索引.csv',dtype={'beer':str})
    X=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')[a['features'].tolist()]
    Y=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',dtype={'beer':str}).set_index('beer')[a['targets'].tolist()]
    primary=a['primary'];logs=json.loads((out/'内层选择与训练规则.json').read_text(encoding='utf8'))
    assert len(ix)==17500 and a['prediction'].shape==(17500,50)
    assert np.isfinite(a['prediction']).all() and ((a['prediction']>=0)&(a['prediction']<=6)).all()
    stress=[];maximum=0.;batcherror=0.
    with threadpool_limits(limits=1):
        for log in logs:
            rep,f=log['repeat'],log['fold'];tr,va=log['train_beer'],log['valid_beer']
            assert not set(tr)&set(va)
            for part in log['inner_parts']:
                assert not set(part['train'])&set(part['valid'])
                assert set(part['train'])|set(part['valid'])==set(range(len(tr)))
            bundle=joblib.load(out/'折内模型'/f'r{rep}_f{f}.joblib');m=bundle['model'];xx=X.loc[va].to_numpy(float);yy=Y.loc[va].to_numpy(float)
            assert np.allclose(m.imputer.statistics_,np.nanmedian(X.loc[tr],axis=0))
            assert np.allclose(m.rule['q20'],np.nanquantile(X.loc[tr],.2,axis=0))
            eligible=[k for k,v in log['losses'].items() if v['clean']<=log['losses']['baseline']['clean']+.01]
            winner=min(eligible,key=lambda k:np.mean(list(log['losses'][k].values())))
            assert winner==bundle['selected']==log['selected']
            for scene,xv in scenarios(xx,m.rule,cfg['seed']+10000*rep+f).items():
                pp=m.predict_all(xv);pp['selected']=pp[bundle['selected']];pp['median']=np.tile(np.median(Y.loc[tr],axis=0),(len(va),1))
                for name,p in pp.items():
                    sub=ix[(ix.repeat==rep)&(ix.fold==f)&(ix.scenario==scene)&(ix.model==name)];ids=sub.index
                    assert sub.beer.tolist()==va and np.allclose(a['truth'][ids],yy)
                    maximum=max(maximum,float(np.abs(p-a['prediction'][ids]).max()))
                    expected=decide(p,bundle['thresholds']) if name=='selected' else grade(p)
                    assert np.array_equal(expected,a['decision'][ids])
                    assert np.array_equal(np.isnan(xv),a['missing'][ids])
            one=m.predict_all(xx[:1])[bundle['selected']];whole=m.predict_all(xx)[bundle['selected']][:1]
            batcherror=max(batcherror,float(np.abs(one-whole).max()))
            # 新严重度不再用于调参；这仍是合成内部压力检查。
            for q in [.15,.3]:
                xv=xx.copy();cut=np.nanquantile(X.loc[tr],q,axis=0);xv[np.isfinite(xv)&(xv<=cut)]=np.nan
                pp=m.predict_all(xv)
                for name in ['baseline',bundle['selected']]:
                    stress.append(dict(repeat=rep,fold=f,q=q,model='baseline' if name=='baseline' else 'selected',
                        mae=float(np.abs(pp[name][:,primary]-yy[:,primary]).mean()),missing_fraction=float(np.isnan(xv).mean())))
    assert maximum<1e-11 and batcherror<1e-11
    independent=[];counts=[]
    for (scene,name),sub in ix.groupby(['scenario','model']):
        ids=sub.index;T=grade(a['truth'][ids][:,primary]);G=a['decision'][ids][:,primary];high=T>=4;predhigh=G>=4
        independent.append(dict(scenario=scene,model=name,mae=float(np.abs(a['prediction'][ids][:,primary]-a['truth'][ids][:,primary]).mean()),
            accuracy=float((T==G).mean()),tail_exact=float((T[high]==G[high]).mean()),high_precision=float(high[predhigh].mean()) if predhigh.any() else 0.,high_recall=float(predhigh[high].mean())))
        if scene=='clean':
            for k in range(7):counts.append(dict(model=name,grade=k,n=int((T==k).sum()),correct=int(((T==k)&(G==k)).sum())))
    recomputed=pd.DataFrame(independent);saved=pd.read_csv(out/'场景汇总.csv')
    keys=['scenario','model'];assert np.allclose(recomputed.set_index(keys).sort_index(),saved.set_index(keys).sort_index())
    c=pd.DataFrame(counts).set_index(['model','grade']).sort_index();savedc=pd.read_csv(out/'逐等级指标.csv').set_index(['model','grade']).sort_index();assert np.array_equal(c,savedc[c.columns])
    s=recomputed.set_index(keys);b=s.loc[('clean','baseline')];v=s.loc[('clean','selected')];limit=cfg['acceptance']
    conditions=[v.mae<=b.mae+limit['clean_mae_increase_at_most'],s.loc[('low20','baseline'),'mae']-s.loc[('low20','selected'),'mae']>=limit['low20_mae_improvement_at_least'],
        s.loc[('low20','median'),'mae']-s.loc[('low20','selected'),'mae']>=limit['low20_mae_below_median_by'],
        all(s.loc[(k,'selected'),'mae']<=s.loc[(k,'baseline'),'mae']+.02 for k in ['low10','random20','block20']),v.tail_exact-b.tail_exact>=.05,v.accuracy>=b.accuracy-.02,v.high_precision>=b.high_precision-.05]
    assert all(conditions)==json.loads((out/'预设验收.json').read_text(encoding='utf8'))['all_passed']
    # 小实例穷举所有单调阈值，核对动态规划的加权误判最优值。
    p=np.array([.1,1.2,1.8,2.1,3.2,4.2,5.2,5.7,6.]);t=np.array([0,1,2,3,4,5,5,6,6]);w=np.where(t>=4,4,1)
    e=ordinal_thresholds(p,t,4,step=1.);cost=float((w*(decide(p,e)!=t)).sum())
    best=min(float((w*(decide(p,np.array(edge))!=t)).sum()) for edge in itertools.combinations_with_replacement(range(8),6))
    assert cost==best
    write_csv(pd.DataFrame(stress),out/'额外低值严重度逐折.csv')
    write_csv(pd.DataFrame(stress).groupby(['q','model']).agg(mae=('mae','mean'),missing_fraction=('missing_fraction','mean')).reset_index(),out/'额外低值严重度汇总.csv')
    # 按酒款计算高等级率的配对区间，分母随抽样变化，不能平均酒款百分比。
    stat=[];beer=sorted(X.index);rng=np.random.default_rng(cfg['seed']+77);sample=rng.integers(0,len(beer),(2000,len(beer)))
    per={}
    for name in ['baseline','selected']:
        sub=ix[(ix.scenario=='clean')&(ix.model==name)];ids=sub.index;T=grade(a['truth'][ids][:,primary]);G=a['decision'][ids][:,primary]
        d=pd.DataFrame({'beer':sub.beer.to_numpy(),'correct':((G==T)&(T>=4)).sum(axis=1),'n':(T>=4).sum(axis=1)})
        arr=d.groupby('beer')[['correct','n']].sum().reindex(beer).to_numpy();per[name]=arr[sample].sum(axis=1)
    delta=per['selected'][:,0]/per['selected'][:,1]-per['baseline'][:,0]/per['baseline'][:,1]
    ci=np.quantile(delta,[.025,.975])
    dump_json(out/'独立核验.json',dict(passed=True,rows=len(ix),outer_folds=len(logs),maximum_prediction_difference=maximum,
        maximum_batch_difference=batcherror,ordinal_dp_bruteforce_passed=True,all_seven_acceptance_checks_passed=bool(all(conditions)),
        tail_exact_gain_ci95=ci.tolist(),bootstrap_unit='beer_with_both_repeats',missing_labels_recovered=False,
        manifest_sha256=sha256(out/'运行记录.json'),checker_sha256=sha256(Path(__file__)),
        scope='fixed_internal_experiment_not_independent_external_validation'))
    print('独立核验通过：17500预测行、10个外折、训练隔离、七项验收、动态规划穷举、按酒款区间。')


if __name__=='__main__':main()
