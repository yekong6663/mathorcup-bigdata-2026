"""复用折外预测区分尾部低估、排序与整数判定，不学习新阈值。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,write_csv,dump_json,sha256


def main():
    base=ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1'
    out=base.parent/'尾部区分诊断_v1';out.mkdir(parents=True,exist_ok=True)
    a=np.load(base/'折外预测.npz');ix=pd.read_csv(base/'折外索引.csv',dtype={'beer':str})
    primary=a['primary'].astype(bool);assert primary.sum()==45
    targets=a['targets'][primary]
    strata=[];confusion=[];discrimination=[];pooled=[]
    for model in ['baseline','selected']:
        ids=ix.index[ix.model.eq(model)&ix.scenario.eq('clean')].to_numpy()
        raw=a['truth'][ids][:,primary];T=np.floor(raw+.5).astype(int)
        P=a['prediction'][ids][:,primary];G=a['decision'][ids][:,primary]
        assert len(ids)==500 and ix.loc[ids,'beer'].nunique()==250
        for grade in range(7):
            mask=T==grade;pr=P[mask];truth=raw[mask]
            strata.append(dict(model=model,grade=grade,n=int(mask.sum()),
                mean_continuous_truth=float(truth.mean()),mean_continuous_prediction=float(pr.mean()),
                continuous_bias=float((pr-truth).mean()),continuous_mae=float(abs(pr-truth).mean()),
                continuous_prediction_q25=float(np.quantile(pr,.25)),continuous_prediction_median=float(np.median(pr)),
                continuous_prediction_q75=float(np.quantile(pr,.75)),
                decisions_below_true_grade=int((G[mask]<grade).sum()),
                decisions_equal_true_grade=int((G[mask]==grade).sum()),decisions_above_true_grade=int((G[mask]>grade).sum())))
            for predicted in range(7):
                confusion.append(dict(model=model,true_grade=grade,predicted_grade=predicted,n=int(((T==grade)&(G==predicted)).sum())))
        for boundary in [4,5,6]:
            event=T>=boundary
            for j,target in enumerate(targets):
                y=event[:,j];identifiable=y.any() and not y.all()
                discrimination.append(dict(model=model,target=target,event_ge_grade=boundary,n=len(y),positives=int(y.sum()),
                    prevalence=float(y.mean()),auc=float(roc_auc_score(y,P[:,j])) if identifiable else None,
                    average_precision=float(average_precision_score(y,P[:,j])) if identifiable else None,
                    decision_recall=float((G[y,j]>=boundary).mean()) if y.any() else None))
            y=event.ravel();score=P.ravel()
            pooled.append(dict(model=model,event_ge_grade=boundary,n=y.size,positives=int(y.sum()),
                prevalence=float(y.mean()),auc=float(roc_auc_score(y,score)),
                average_precision=float(average_precision_score(y,score)),
                note='pooled_across_targets_and_repeated_beers_not_independent_samples'))
    detail=pd.DataFrame(discrimination);macro=[]
    for (model,boundary),part in detail.groupby(['model','event_ge_grade']):
        macro.append(dict(model=model,event_ge_grade=int(boundary),targets_total=45,
            targets_with_both_classes=int(part.auc.notna().sum()),auc_macro=float(part.auc.mean()),
            average_precision_macro=float(part.average_precision.mean()),prevalence_macro=float(part.prevalence.mean())))
    for name,frame in [('逐真实等级连续偏差.csv',pd.DataFrame(strata)),('整数等级混淆.csv',pd.DataFrame(confusion)),
                       ('逐目标尾部排序.csv',detail),('混合目标排序_仅描述.csv',pd.DataFrame(pooled)),('宏平均区分能力.csv',pd.DataFrame(macro))]:write_csv(frame,out/name)
    s=pd.DataFrame(strata).query("model=='selected'").set_index('grade')
    assert int(s.loc[5,'decisions_equal_true_grade'])==9 and int(s.loc[6,'decisions_equal_true_grade'])==2
    dump_json(out/'验收.json',dict(passed=True,primary_targets=45,unique_beers=250,evaluation_rows_per_model=500,
        new_model_or_threshold_selected=False,no_confidence_claim_for_repeated_units=True,
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in [Path(__file__),base/'折外预测.npz',base/'折外索引.csv']},
        artifacts={p.name:sha256(p) for p in out.glob('*.csv')}))
    print(pd.DataFrame(strata).query('grade>=4').to_string(index=False))
    print(pd.DataFrame(macro).to_string(index=False))
    print(pd.DataFrame(pooled).to_string(index=False))


if __name__=='__main__':main()
