"""固定连续回归器，嵌套选择稀有5/6级专门权重；不使用外层标签选阈值。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,write_csv,dump_json,sha256
from 评分预测.缺失与尾部模型 import AugmentedModels,grade,decide,grade_metrics


def thresholds(P,T,weights):
    bins=121;b=np.minimum((np.clip(P,0,6)/.05).astype(int),120);counts=np.zeros((bins,7));np.add.at(counts,(b.ravel(),T.ravel()),1)
    cost=np.array([(counts*np.array(weights)*(np.arange(7)!=k)).sum(axis=1) for k in range(7)])
    prefix=np.c_[np.zeros(7),cost.cumsum(axis=1)];dp=np.full((7,bins+1),np.inf);back=np.zeros((7,bins+1),int);dp[0]=prefix[0]
    for k in range(1,7):
        for end in range(bins+1):
            v=dp[k-1,:end+1]-prefix[k,:end+1]+prefix[k,end];start=int(np.argmin(v));dp[k,end]=v[start];back[k,end]=start
    edges=[];end=bins
    for k in range(6,0,-1):end=int(back[k,end]);edges.append(end*.05)
    return np.array(edges[::-1])


def rare(T,G):
    return np.mean([np.mean(G[T==k]==k) if (T==k).any() else 0 for k in [5,6]])


def main():
    base=ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1';out=ROOT/'结果/A题/01_感官评分/稀有等级校准_v1';assert not out.exists();out.mkdir(parents=True)
    a=np.load(base/'折外预测.npz');ix=pd.read_csv(base/'折外索引.csv',dtype={'beer':str});primary=a['primary'];targets=a['targets']
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer');y=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',dtype={'beer':str}).set_index('beer')
    cfg=json.loads((ROOT/'代码/A题/配置/第一问缺失与尾部改进.json').read_text(encoding='utf8'));logs=json.loads((base/'内层选择与训练规则.json').read_text(encoding='utf8'))
    results=[];trials=[];preds=[];truths=[];oldgrades=[];newgrades=[];indices=[];chosen=[]
    with threadpool_limits(limits=1):
        for log in logs:
            rep,fold=log['repeat'],log['fold'];train=log['train_beer'];X=x.loc[train,a['features']].to_numpy(float);Y=y.loc[train,targets].to_numpy(float)
            seed=cfg['seed']+100*rep+fold;inner=np.full_like(Y,np.nan)
            for k,(tr,va) in enumerate(KFold(3,shuffle=True,random_state=seed).split(X),1):
                model=AugmentedModels().fit(X[tr],Y[tr],seed+k);inner[va]=model.predict_all(X[va])[log['selected']]
            P=inner[:,primary];T=grade(Y[:,primary]);old=decide(P,np.array(log['thresholds']));scores=grade_metrics(T,old);best=rare(T,old);edges=np.array(log['thresholds']);choice='old'
            for w5 in [4,8,16]:
                for w6 in [8,16,32]:
                    e=thresholds(P,T,[1,1,1,1,2,w5,w6]);G=decide(P,e);sc=grade_metrics(T,G)
                    eligible=sc['accuracy']>=scores['accuracy']-.01 and sc['high_precision']>=scores['high_precision']-.05
                    objective=rare(T,G);trials.append(dict(repeat=rep,fold=fold,w5=w5,w6=w6,eligible=eligible,rare_macro_recall=objective,thresholds=json.dumps(e.tolist()),**sc))
                    if eligible and objective>best+1e-12:best=objective;edges=e;choice=f'{w5}/{w6}'
            rows=ix[(ix.repeat.eq(rep))&(ix.fold.eq(fold))&ix.scenario.eq('clean')&ix.model.eq('selected')];ids=rows.index.to_numpy()
            pp=a['prediction'][ids][:,primary];tt=grade(a['truth'][ids][:,primary]);gg=decide(pp,edges);og=a['decision'][ids][:,primary]
            preds.extend(pp);truths.extend(tt);newgrades.extend(gg);oldgrades.extend(og);indices.extend(rows.to_dict('records'))
            chosen.append(dict(repeat=rep,fold=fold,choice=choice,thresholds=edges.tolist(),train_beer=train,valid_beer=rows.beer.tolist()))
            print(rep,fold,choice,flush=True)
    T=np.array(truths);old=np.array(oldgrades);new=np.array(newgrades)
    for name,G in [('old',old),('rare_calibration',new)]:
        for j,t in enumerate(targets[primary]):
            for k in range(7):
                mask=T[:,j]==k;pr=G[:,j]==k;correct=int((mask&pr).sum())
                results.append(dict(model=name,target=t,grade=k,n=int(mask.sum()),correct=correct,recall=correct/mask.sum() if mask.any() else None,predicted=int(pr.sum())))
    table=pd.DataFrame(results);write_csv(table,out/'逐目标逐等级.csv');aggregate=table.groupby(['model','grade'])[['n','correct','predicted']].sum().reset_index();aggregate['recall']=aggregate.correct/aggregate.n;write_csv(aggregate,out/'逐等级汇总.csv')
    b,v=grade_metrics(T,old),grade_metrics(T,new);r=aggregate.set_index(['model','grade'])
    checks=dict(grade5_gain=r.loc[('rare_calibration',5),'recall']>=r.loc[('old',5),'recall']+.03,grade6_nonworse=r.loc[('rare_calibration',6),'recall']>=r.loc[('old',6),'recall'],tail_gain=v['tail_exact']>=b['tail_exact']+.02,accuracy=v['accuracy']>=b['accuracy']-.01,high_precision=v['high_precision']>=b['high_precision']-.05)
    write_csv(pd.DataFrame(trials),out/'内层候选.csv');write_csv(pd.DataFrame(indices),out/'外层索引.csv');dump_json(out/'训练选择.json',chosen)
    np.savez_compressed(out/'等级决策.npz',prediction=preds,truth=T,old=old,new=new,targets=targets[primary])
    dump_json(out/'验收.json',dict(old=b,new=v,checks={k:bool(z) for k,z in checks.items()},accepted=bool(all(checks.values())),continuous_prediction_changed=False,external_validation=False,
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in [Path(__file__),ROOT/'文档/01_第一问/A题_稀有等级专项校准协议.md',base/'折外预测.npz',base/'内层选择与训练规则.json']},artifacts={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))
    print((out/'验收.json').read_text(encoding='utf8')[:1100],flush=True)


if __name__=='__main__':main()
