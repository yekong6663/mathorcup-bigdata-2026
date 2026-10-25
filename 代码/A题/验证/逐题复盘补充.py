"""补验解释对象、全量生成来源与画像数值，并定位首轮越界；不重写旧实验。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,write_csv,dump_json,sha256,align_samples
from 评分预测.基线流程 import make_model,metric_table
from 生成迁移.首轮生成 import fit_generator


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    out=ROOT/'结果/A题/00_审查修正/逐题复盘_v2'
    if out.exists(): raise FileExistsError(out)
    out.mkdir(parents=True)
    x,y=(pd.read_csv(ROOT/f'赛题/A题/附件/{f}',dtype={'beer':str,'beer_id':str}) for f in ['1.csv','4.csv'])
    x,y=align_samples(x,y,'beer');ids=['beer','beer_id','tasting_category_fine']
    features=[c for c in x if c not in ids]; targets=[c for c in y if c not in ids]
    X,Y=x[features].to_numpy(float),y[targets].to_numpy(float)
    ix={b:i for i,b in enumerate(x.beer)}
    q1=ROOT/'结果/A题/01_感官评分/稳健_v2'
    folds=pd.read_csv(q1/'外层样本划分.csv',dtype={'beer':str})
    cfg=json.loads((ROOT/'代码/A题/配置/第三问首轮生成.json').read_text(encoding='utf-8'))
    spec=cfg['q1_fixed_spec']; metrics=[]
    with threadpool_limits(limits=1):
        for rep,rows in folds.groupby('repeat'):
            pred=np.full_like(Y,np.nan)
            for fold in sorted(rows.outer_fold.unique()):
                tr=sorted(ix[b] for b in rows.loc[rows.outer_fold.ne(fold),'beer'])
                va=[ix[b] for b in rows.loc[rows.outer_fold.eq(fold),'beer']]
                pred[va]=make_model(spec).fit(X[tr],Y[tr]).predict(X[va])
            metrics.append(metric_table(Y,pred,targets,np.array([t.startswith(('A_','F_')) for t in targets]),rep,'fixed_ridge_1000'))
        write_csv(pd.concat(metrics,ignore_index=True),out/'固定解释模型逐维折外评价.csv')
        pilot=ROOT/'结果/A题/03_生成迁移/首轮生成_v1'
        idx=pd.read_csv(pilot/'候选谱索引.csv',dtype={'donor_beer':str})
        splits=pd.read_csv(pilot/'样本划分.csv',dtype={'beer':str})
        spectra=np.load(pilot/'候选谱.npz')['spectra']
        portraits=pd.read_csv(pilot/'感官画像汇总.csv')
        error=pd.read_csv(pilot/'同折预测器误差.csv')
        diagnostics=[]; portrait_checked=0; full_rows=0
        for run,rows in idx.groupby('run'):
            train=list(range(len(x))) if run=='full' else [ix[b] for b in splits.loc[splits.run.eq(run)&splits.part.eq('train'),'beer']]
            valid=[] if run=='full' else [ix[b] for b in splits.loc[splits.run.eq(run)&splits.part.eq('valid'),'beer']]
            model=make_model(spec).fit(X[train],Y[train])
            g=fit_generator(X[train],x.tasting_category_fine.to_numpy()[train],cfg)
            if valid:
                actual=np.abs(model.predict(X[valid])-Y[valid]).mean(axis=0)
                np.testing.assert_allclose(actual,error[error.run.eq(run)].set_index('target').loc[targets,'mae_z'],atol=1e-12)
            for (style,method), rr in rows.groupby(['style','method']):
                c=spectra[rr.row];h=model.predict(c)
                record=portraits[portraits.run.eq(run)&portraits['style'].eq(style)&portraits.method.eq(method)].set_index('target').loc[targets]
                np.testing.assert_allclose(record[['mean_z','q10_z','q90_z']],np.array([h.mean(axis=0),np.quantile(h,.1,axis=0),np.quantile(h,.9,axis=0)]).T,atol=1e-12)
                portrait_checked+=len(record)
                assert set(rr.donor_beer)<=set(x.beer.iloc[train])
                assert x.set_index('beer').loc[rr.donor_beer,'tasting_category_fine'].eq(style).all()
                if run=='full' and method=='resample':
                    expected=g['imputer'].transform(X[[ix[b] for b in rr.donor_beer]])
                    np.testing.assert_allclose(c,expected,atol=1e-10);full_rows+=len(c)
                u=g['scaler'].transform(c)
                for j,f in enumerate(features):
                    diagnostics.append({'run':run,'style':style,'method':method,'feature':f,
                      'out_of_range_count':int(((u[:,j]<g['u'][:,j].min()-1e-10)|(u[:,j]>g['u'][:,j].max()+1e-10)).sum()),
                      'candidate_negative_count':int((c[:,j]<0).sum()),'train_minimum':float(np.nanmin(X[train,j])),
                      'negative_is_physical_error':False,'note':'混合坐标，负值不能一概当负浓度'})
        write_csv(pd.DataFrame(diagnostics),out/'首轮逐字段越界诊断.csv')
    cards=pd.read_csv(ROOT/'结果/A题/00_审查修正/逐项修订_v1/第一问逐目标使用提示.csv').set_index('target')
    m=pd.concat(metrics).groupby('target')[['mae','rmse','r2']].mean()
    scope=[]
    for name,ts in [('A_F_30',[t for t in targets if t.startswith(('A_','F_'))]),('Aroma_Taste_45',cards[cards.category.isin(['Aroma','Taste'])].index.tolist()),('all_50',targets)]:
        for model,source in [('fixed_ridge_1000',m),('nested_selected',cards)]:
            v=source.loc[ts];base=cards.loc[ts,'baseline_mae'].mean()
            scope.append({'scope':name,'model':model,'mae':v.mae.mean(),'rmse':v.rmse.mean(),'r2':v.r2.mean(),
                          'baseline_mae':base,'relative_mae_gain':1-v.mae.mean()/base})
    write_csv(pd.DataFrame(scope),out/'解释对象与选模流程对照.csv')
    dump_json(out/'补充核验.json',{'passed':True,'q1_fixed_model_oof_predictions':25000,
       'q3_portrait_summary_rows_recomputed':portrait_checked,'q3_full_resample_rows_reconstructed':full_rows,
       'q3_heldout_predictor_metric_rows_recomputed':len(error),'q3_all_donor_sources_checked':True,
       'interpretation':'补充复算与同数据探索性对照，不新增独立样本，不改变Q1主模型或Q2排序',
       'code_sha256':sha256(Path(__file__))})
    print(pd.DataFrame(scope).to_string(index=False));print('补充复核通过。')


if __name__=='__main__': main()
