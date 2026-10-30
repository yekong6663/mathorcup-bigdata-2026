"""两层bootstrap审查筛选过程，比较稳定性与袋外三字段预测保留。"""
from pathlib import Path
import sys,json,time
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,write_csv,dump_json
from 评分预测.基线流程 import make_model
from 图解释.关键因素 import coefficient_matrix,top_three

CP=ROOT/'代码/A题/配置/第二问稳定筛选修正.json'
METHODS=['single_coefficient','bag_frequency','bag_mean_abs']


def aggregate(X,Y,spec,eligible,bags,seed):
    rng=np.random.default_rng(seed);n,p=X.shape;d=Y.shape[1]
    freq=np.zeros((p,d));magnitude=np.zeros((p,d));sign=np.zeros((p,d));draws=[]
    for b in range(bags):
        draw=rng.integers(0,n,n);draws.append(draw)
        fit=make_model(spec).fit(X[draw],Y[draw]);coef=coefficient_matrix(fit,FEATURES,d)
        magnitude+=np.abs(coef);sign+=np.sign(coef)
        top=top_three(coef,eligible)
        for t in range(d):freq[top[t],t]+=1
    freq/=bags;magnitude/=bags;sign/=bags
    inds=np.flatnonzero(eligible);picked=[]
    for t in range(d):picked.append(inds[np.lexsort((inds,-magnitude[inds,t],-freq[inds,t]))[:3]])
    return np.array(picked),top_three(magnitude,eligible),freq,magnitude,sign,np.array(draws)


def pairwise(top):
    B,D,_=top.shape;tri=np.triu_indices(B,1);out=[]
    for t in range(D):
        q=top[:,t];overlap=(q[:,None,:,None]==q[None,:,None,:]).sum(axis=(2,3))
        out.append(float((overlap/(6-overlap))[tri].mean()))
    return np.array(out)


def main():
    global FEATURES
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cfg=json.loads(CP.read_text(encoding='utf8'));out=ROOT/cfg['output_dir']
    if (out/'运行记录.json').exists():raise FileExistsError('不覆盖已完成实验')
    out.mkdir(parents=True,exist_ok=True)
    base=ROOT/'结果/A题/02_化合物风味分析/关联_v1';history=ROOT/'结果/A题/02_化合物风味分析/稳定性深化_v1'
    paths=[CP,Path(__file__),ROOT/'赛题/A题/附件/1.csv',ROOT/'赛题/A题/附件/4.csv',base/'节点身份与化学来源.csv',history/'千次重采样记录.npz',ROOT/'结果/A题/01_感官评分/稳健_v2/感官预测模型.joblib',ROOT/'代码/A题/评分预测/基线流程.py',ROOT/'代码/A题/图解释/关键因素.py']
    pack=joblib.load(paths[6]);FEATURES=pack['features'];targets=pack['targets'];spec=pack['spec']
    x=pd.read_csv(paths[2],dtype={'beer':str}).sort_values('beer',kind='stable');y=pd.read_csv(paths[3],dtype={'beer':str}).set_index('beer').loc[x.beer]
    X=x[FEATURES].to_numpy(float);Y=y[targets].to_numpy(float);nodes=pd.read_csv(paths[4]).set_index('feature').loc[FEATURES];eligible=nodes.eligible_compound.to_numpy(bool)
    assert eligible.sum()==216 and len(X)==250
    old=np.load(paths[5]);outer=old['sample_indices'][:cfg['outer_replicates']];B=len(outer);D=len(targets);P=len(FEATURES)
    tops=np.zeros((3,B,D,3),np.int16);oob_mae=np.full((3,B,D),np.nan);allfreq=[];allmag=[];draw_records=[];oob_rows=[];preds=[];truth=[];started=time.time()
    with threadpool_limits(limits=1):
        for b,draw in enumerate(outer):
            fit=make_model(spec).fit(X[draw],Y[draw]);co=coefficient_matrix(fit,FEATURES,D)
            tops[0,b]=top_three(co,eligible);assert np.array_equal(tops[0,b],old['top3_indices'][b])
            tf,tm,fr,mg,sign,inner=aggregate(X[draw],Y[draw],spec,eligible,cfg['inner_bags'],cfg['seed']+b)
            tops[1,b]=tf;tops[2,b]=tm;allfreq.append(fr);allmag.append(mg);draw_records.append(inner)
            va=np.setdiff1d(np.arange(len(X)),np.unique(draw));assert len(va)>0
            predictions=np.zeros((3,len(va),D))
            for m in range(3):
                for t in range(D):
                    cols=tops[m,b,t]
                    model=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),Ridge(alpha=cfg['oob_three_feature_ridge_alpha']))
                    predictions[m,:,t]=model.fit(X[draw][:,cols],Y[draw,t]).predict(X[va][:,cols])
                oob_mae[m,b]=np.abs(predictions[m]-Y[va]).mean(axis=0)
            for j,i in enumerate(va):
                oob_rows.append(dict(row=len(oob_rows),outer=b,beer=x.beer.iloc[i],sample_index=int(i)))
                preds.append(predictions[:,j,:]);truth.append(Y[i])
            if (b+1)%25==0:print(f'两层筛选 {b+1}/{B}; {time.time()-started:.1f}s',flush=True)
        full=coefficient_matrix(pack['pipeline'],FEATURES,D);finalbase=top_three(full,eligible)
        tf,tm,fr,mg,sign,inner=aggregate(X,Y,spec,eligible,cfg['final_bags'],cfg['seed']+10000)
    np.savez_compressed(out/'两层筛选记录.npz',top3=tops,outer_draws=outer,inner_draws=np.array(draw_records),inner_frequency=np.array(allfreq),inner_mean_abs=np.array(allmag),oob_mae=oob_mae,
        features=FEATURES,targets=targets,eligible=eligible,final_top3=np.array([finalbase,tf,tm]),final_frequency=fr,final_mean_abs=mg,final_sign_balance=sign,final_inner_draws=inner)
    np.savez_compressed(out/'袋外三字段预测.npz',prediction=np.array(preds),truth=np.array(truth));write_csv(pd.DataFrame(oob_rows),out/'袋外预测索引.csv')
    stats=[];cards=[];alternatives=[]
    for m,name in enumerate(METHODS):
        jac=pairwise(tops[m]);freq=np.array([np.bincount(tops[m,:,t,:].ravel(),minlength=P)/B for t in range(D)]).T
        for t,target in enumerate(targets):
            stats.append(dict(method=name,target=target,pairwise_jaccard=jac[t],oob_three_feature_mae=oob_mae[m,:,t].mean(),stable_core_count=int((freq[:,t]>=.6).sum())))
            for rank,j in enumerate([finalbase,tf,tm][m][t],1):
                cards.append(dict(method=name,target=target,rank=rank,feature=FEATURES[j],outer_selection_frequency=freq[j,t],
                    stable_core=bool(freq[j,t]>=.6),final_inner_frequency=fr[j,t],mean_abs_standardized_coefficient=mg[j,t],
                    conditional_sign_balance=sign[j,t],historical_rank=(np.where(finalbase[t]==j)[0]+1).tolist()))
            if name=='bag_frequency':
                inds=np.flatnonzero(eligible);order=inds[np.lexsort((inds,-mg[inds,t],-freq[inds,t]))[:10]]
                for rank,j in enumerate(order,1):alternatives.append(dict(target=target,outer_frequency_rank=rank,feature=FEATURES[j],outer_selection_frequency=freq[j,t],in_final_top3=bool(j in tf[t])))
    stats=pd.DataFrame(stats);write_csv(stats,out/'逐维方法比较.csv');write_csv(pd.DataFrame(cards).merge(nodes.reset_index(),on='feature',validate='many_to_one'),out/'三方案Top3及来源.csv');write_csv(pd.DataFrame(alternatives),out/'替补与不确定集合.csv')
    summary=stats.groupby('method').agg(mean_pairwise_jaccard=('pairwise_jaccard','mean'),oob_macro_mae=('oob_three_feature_mae','mean'),targets_with_three_core=('stable_core_count',lambda x:int((x>=3).sum())),total_core_members=('stable_core_count','sum')).reset_index()
    write_csv(summary,out/'方法汇总.csv');s=summary.set_index('method');gain=s.loc['bag_frequency','mean_pairwise_jaccard']-s.loc['single_coefficient','mean_pairwise_jaccard'];ratio=s.loc['bag_frequency','oob_macro_mae']/s.loc['single_coefficient','oob_macro_mae']
    passed=bool(gain>=cfg['acceptance']['pairwise_jaccard_gain_min'] and ratio<=cfg['acceptance']['oob_mae_ratio_max'])
    dump_json(out/'预设验收.json',dict(passed=passed,pairwise_jaccard_gain=gain,oob_mae_ratio=ratio,all_chemical_claims_proven=False,
        primary_method='bag_frequency',conditional_stability_only=True))
    dump_json(out/'运行记录.json',dict(config=cfg,model_spec=spec,seconds=time.time()-started,inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},
        artifacts={p.relative_to(out).as_posix():sha256(p) for p in out.iterdir() if p.is_file() and p.name!='运行记录.json'}))
    print(summary.to_string(index=False),flush=True);print(f'预设验收: {passed}, J增量={gain:.6f}, MAE比={ratio:.6f}',flush=True)


if __name__=='__main__':main()
