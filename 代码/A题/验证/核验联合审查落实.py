"""独立复算保存预测、训练掩码与物理状态，不使用汇总表作为真值。"""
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

def main():
    cfg=json.loads((ROOT/'代码/A题/配置/联合审查落实.json').read_text(encoding='utf8'))
    out=ROOT/cfg['output_dir'];manifest=json.loads((out/'运行记录.json').read_text(encoding='utf8'))
    for p,h in manifest['inputs'].items():assert sha256(ROOT/p)==h,p
    for p,h in manifest['artifacts'].items():assert sha256(out/p)==h,p
    a=np.load(out/'第一问/缺失预测与掩码.npz');ix=pd.read_csv(out/'第一问/缺失预测索引.csv',dtype={'beer':str,'seed':str})
    st=pd.read_csv(out/'第一问/缺失逐折指标.csv');targets=a['targets'].tolist();features=a['features'].tolist()
    pcols=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始量表_v1/附件样本45维连续评分.csv',nrows=0).columns[1:]
    pos=[targets.index(t) for t in pcols];assert len(ix)==8500 and len(st)==170
    data=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    folds=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始量表_v1/外层样本划分.csv',dtype={'beer':str})
    protocols=json.loads((out/'第一问/训练侧掩码规则.json').read_text(encoding='utf8'))
    for row in st.itertuples():
        ids=np.arange(row.start_row,row.start_row+row.n);g=ix.iloc[ids]
        assert g.repeat.eq(row.repeat).all() and g.fold.eq(row.fold).all() and g.mechanism.eq(row.mechanism).all()
        mask=a['mask'][ids];x=data.loc[g.beer,features].to_numpy(float)
        assert not (mask&~np.isfinite(x)).any()
        assert int(mask.sum())==row.masked_cells
        assert abs(np.abs(a['prediction'][ids][:,pos]-a['truth'][ids][:,pos]).mean()-row.mae)<1e-12
        if row.mechanism in ['low_tail','correlated_block']:
            rule=next(p for p in protocols if p['repeat']==row.repeat and p['fold']==row.fold and p['rate']==row.rate)
            rr=folds[folds.repeat.eq(row.repeat)];train=rr[rr.outer_fold.ne(row.fold)].beer
            tx=data.loc[train,features].to_numpy(float)
            if row.mechanism=='low_tail':
                cutoff=np.nanquantile(tx,row.rate,axis=0)
                assert np.allclose(cutoff,rule['train_low_cutoffs'])
                assert np.array_equal(mask,np.isfinite(x)&(x<=cutoff))
            else:
                expected=np.zeros_like(mask);expected[:,[features.index(f) for f in rule['block_fields']]]=True
                assert np.array_equal(mask,expected&np.isfinite(x))
            controls=st[st.repeat.eq(row.repeat)&st.fold.eq(row.fold)&st.rate.eq(row.rate)&st.mechanism.eq(row.mechanism+'_matched_random')]
            assert len(controls)==3
            for cr in controls.itertuples():
                cm=a['mask'][cr.start_row:cr.start_row+cr.n]
                assert cm.sum()==mask.sum()
                if row.mechanism=='low_tail':assert np.array_equal(cm.sum(axis=0),mask.sum(axis=0))
                else:assert not np.array_equal(cm,mask)
    assert np.isfinite(a['prediction']).all() and (a['prediction']>=0).all() and (a['prediction']<=6).all()
    conf=pd.read_csv(out/'第一问/等级混淆计数.csv').iloc[:,1:].to_numpy();assert conf.sum()==22500
    mapdf=pd.read_csv(out/'第一问/当前目标字段映射.csv')
    assert len(mapdf)==52 and mapdf.target.is_unique and mapdf.supervised.sum()==50 and mapdf.primary_45.sum()==45 and mapdf.prefix_30.sum()==30
    assert set(mapdf.loc[~mapdf.supervised,'target'])=={'A_acetaldehyde_unmapped','F_acetaldehyde_unmapped'}
    b=np.load(out/'第三问/双评估器预测.npz');rr=pd.read_csv(out/'第三问/冻结候选双评估器.csv',dtype={'beer':str})
    phys=pd.read_csv(out/'第三问/五类缺陷物理覆盖.csv',dtype={'beer':str})
    dp=[targets.index(t) for t in ['dms','X4vg','diacetyl','t2n','stale_hops']]
    delta=b['candidate_prediction'][:,dp]-b['source_prediction'][:,dp]
    assert np.allclose(delta,rr[['delta_'+targets[j] for j in dp]],atol=1e-12)
    assert np.array_equal((delta<=cfg['tolerance']).all(axis=1),rr.all_five_pass)
    assert len(rr)==132 and len(phys)==330 and not phys.physical_complete.any()
    base=ROOT/'结果/A题/03_生成迁移/原量表与迁移_v1';q3=ROOT/'结果/A题/03_生成迁移/延续创新_v2'
    qtab=pd.read_csv(q3/'等代价逐源对照.csv',dtype={'source_beer':str});qarr=np.load(q3/'等代价谱与预测.npz');carr=np.load(q3/'候选谱与预测.npz');old=np.load(base/'迁移谱与画像.npz')
    y=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv',dtype={'beer':str}).set_index('beer')
    maxdiff=0.;evalstats=[]
    with threadpool_limits(limits=1):
        for run,g in rr.groupby('run'):
            bundle=joblib.load(base/'折内模型'/f'{run}.joblib')
            assert not set(bundle['train_beer'])&set(bundle['valid_beer'])
            ridge=make_model(cfg['q3_evaluator']).fit(data.loc[bundle['train_beer'],features].to_numpy(float),y.loc[bundle['train_beer'],targets].to_numpy(float))
            pls=joblib.load(base/'预测器'/f'{run}.joblib')
            for r in g.itertuples():
                q=qtab[qtab.run.eq(run)&qtab.source_beer.eq(r.beer)&qtab.cost_weight.eq(1)].iloc[0]
                candidate=qarr['spectra'][q.row] if r.method=='equal_cost_qp' else carr['spectra'][q.baseline_row]
                assert np.array_equal(candidate,b['spectra'][r.row])
                model=ridge if r.evaluator=='Ridge1000' else pls
                pr=np.clip(model.predict(candidate[None])[0],0,6);sr=np.clip(model.predict(old['source_spectra'][q.source_row][None])[0],0,6)
                maxdiff=max(maxdiff,float(np.max(np.abs(pr-b['candidate_prediction'][r.row]))),float(np.max(np.abs(sr-b['source_prediction'][r.row]))))
                pp=phys[phys.run.eq(run)&phys.beer.eq(r.beer)&phys.method.eq(r.method)]
                score=float(support_scores(bundle['detector'],candidate[None])[0])
                assert np.allclose(pp.support_score,score) and pp.support_pass.all()
                assert pp.physical_status.isin(['conditional_pass','unknown']).all()
                assert pp.loc[pp.defect.eq('stale_hops'),'physical_status'].eq('unknown').all()
            if bundle['valid_beer']:
                for name,model in [('Ridge1000',ridge),('PLS_optimizer',pls)]:
                    pred=np.clip(model.predict(data.loc[bundle['valid_beer'],features].to_numpy(float)),0,6)
                    truth=y.loc[bundle['valid_beer'],targets].to_numpy(float)
                    evalstats.append(dict(run=run,model=name,n=len(truth),mae45=float(np.abs(pred[:,pos]-truth[:,pos]).mean()),
                        five_defect_mae=float(np.abs(pred[:,dp]-truth[:,dp]).mean())))
    assert maxdiff<1e-10
    write_csv(pd.DataFrame(evalstats),out/'第三问/评估器留出误差.csv')
    dump_json(out/'独立核验.json',dict(passed=True,prediction_rows=len(ix),fold_scenarios=len(st),q3_evaluations=len(rr),physical_rows=len(phys),
        max_prediction_difference=maxdiff,source_artifacts_unchanged=True,checker_sha256=sha256(Path(__file__)),
        q1_mask_controls_correct=True,physical_complete=False,no_candidate_reselection=True,
        references={'experiment_manifest':sha256(out/'运行记录.json'),'evaluator_metrics':sha256(out/'第三问/评估器留出误差.csv')}))
    print('独立核验通过：8500条缺失预测、170组情景、132条候选评估、330条物理覆盖。')

if __name__=='__main__':main()
