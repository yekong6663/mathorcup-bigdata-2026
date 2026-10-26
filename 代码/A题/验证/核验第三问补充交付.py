"""从冻结路径和预测数组独立核对新增汇总，并筛查附加预测缺陷约束。"""
from pathlib import Path
import sys, re, json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, dump_json, write_csv


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    old=ROOT/'结果/A题/03_生成迁移/原量表与迁移_v1'
    new=ROOT/'结果/A题/03_生成迁移/补充分项复审_v1'
    out=new/'交付复核';out.mkdir(exist_ok=True)
    manifest=json.loads((new/'补充核验.json').read_text(encoding='utf-8'))
    for group in ['sources','model_hashes']:
        for path,h in manifest[group].items():assert sha256(ROOT/path)==h,path
    for path,h in manifest['artifacts'].items():assert sha256(new/path)==h,path
    assert sha256(ROOT/'代码/A题/验证/第三问补充分项复审.py')==manifest['code_sha256']
    paths=pd.read_csv(old/'迁移候选路径.csv',dtype={'source_beer':str})
    chosen=pd.read_csv(old/'预设权重候选选择.csv',dtype={'source_beer':str})
    arr=np.load(old/'迁移谱与画像.npz');pred=arr['predictions']
    defects=['dms','X4vg','diacetyl','t2n','stale_hops'];pos=[arr['targets'].tolist().index(t) for t in defects]
    selected=chosen[chosen.run.ne('full')&chosen.cost_weight.eq(1)]
    checks=[];changes=[];main=[]
    for r in selected.itertuples():
        p=paths[paths.run.eq(r.run)&paths.source_beer.eq(r.source_beer)]
        baseline=p[p.method.eq('center_path')&p.step.eq(0)].iloc[0]
        candidate=paths.iloc[int(r.selected_row)]
        base_y=pred[int(baseline.row),pos]
        assert candidate.run==r.run and candidate.source_beer==r.source_beer
        main.append({'run':r.run,'source_beer':r.source_beer,
            'distance_reduction':1-candidate.target_mahalanobis_per_dim/baseline.target_mahalanobis_per_dim,
            'heldout_nn_delta':candidate.target_heldout_nn_distance-baseline.target_heldout_nn_distance})
        for t,dy in zip(defects,pred[int(candidate.row),pos]-base_y):
            changes.append({'run':r.run,'source_beer':r.source_beer,'target':t,'predicted_change_0_6':dy})
        for c in p[p.method.eq('locked_path')].itertuples():
            delta=pred[int(c.row),pos]-base_y
            usable=bool(c.statistical_support_pass and c.defect_coordinate_nonincrease and c.known_threshold_failures==0)
            checks.append({'run':r.run,'source_beer':r.source_beer,'row':c.row,'step':c.step,
                'original_partial_constraints_pass':usable,'predicted_defects_nonincrease':bool((delta<=1e-10).all()),
                'max_predicted_defect_increase':float(delta.max()),
                **{t+'_delta':float(v) for t,v in zip(defects,delta)},
                'full_physical_feasibility_verified':False})
    expected=pd.DataFrame(changes).sort_values(['run','source_beer','target']).reset_index(drop=True)
    found=pd.read_csv(new/'预测感官缺陷变化.csv',dtype={'source_beer':str}).sort_values(['run','source_beer','target']).reset_index(drop=True)
    assert expected[['run','source_beer','target']].equals(found[['run','source_beer','target']])
    max_prediction_diff=float(np.max(np.abs(expected.predicted_change_0_6-found.predicted_change_0_6)))
    assert max_prediction_diff<1e-12
    m=pd.DataFrame(main).sort_values(['run','source_beer']).reset_index(drop=True)
    f=pd.read_csv(new/'主候选逐折诊断.csv',dtype={'source_beer':str}).sort_values(['run','source_beer']).reset_index(drop=True)
    max_main_diff=float(np.max(np.abs(m[['distance_reduction','heldout_nn_delta']].to_numpy()-f[['distance_reduction','heldout_nn_delta']].to_numpy())))
    assert max_main_diff<1e-12
    cluster=f.groupby('source_beer')[['distance_reduction','heldout_nn_delta','free222_nn_delta']].mean()
    reported=pd.read_csv(new/'按啤酒聚合稳定性.csv',dtype={'source_beer':str}).set_index('source_beer').sort_index()
    np.testing.assert_allclose(cluster,reported[cluster.columns],atol=1e-12,rtol=0)
    # 重算同一随机协议，检查分位数与逐款剔除统计；不解释为独立样本推断。
    draw=np.random.default_rng(2026102609).integers(0,11,(10000,11))
    stats=pd.read_csv(new/'固定模型条件重采样.csv').set_index('metric')
    for col in cluster:
        v=cluster[col].to_numpy();boot=v[draw].mean(axis=1);loo=(v.sum()-v)/10
        computed=[v.mean(),*np.quantile(boot,[.025,.975]),loo.min(),loo.max()]
        cols=['mean','conditional_bootstrap_q025','conditional_bootstrap_q975','leave_one_beer_out_min','leave_one_beer_out_max']
        np.testing.assert_allclose(computed,stats.loc[col,cols].to_numpy(float),atol=1e-12,rtol=0)
    ab=pd.read_csv(new/'分项对照.csv');summ=pd.read_csv(new/'分项对照汇总.csv').set_index('variant')
    assert len(ab)==88
    for name,g in ab.groupby('variant'):
        assert len(g)==22 and g.step.eq(1).all()
        np.testing.assert_allclose([g.distance_reduction.mean(),g.cost.mean()],summ.loc[name,['distance_reduction','cost']].to_numpy(float),atol=1e-12)
        assert g.known_failures.gt(0).sum()==summ.loc[name,'known_failure_candidates']
    grids=pd.read_csv(new/'步长网格敏感性.csv')
    assert len(grids)==22 and grids.fine_available.all()
    assert ((grids.coarse_step-grids.fine_step).abs()>1e-9).sum()==2
    assert (grids.fine_objective<=grids.coarse_objective+1e-12).all()
    # 新增约束诊断：所有五项缺陷的预测均分不增加，不更改任何主候选。
    cc=pd.DataFrame(checks);write_csv(cc,out/'附加预测缺陷约束筛查.csv')
    valid=cc.original_partial_constraints_pass & cc.predicted_defects_nonincrease
    positive=cc.step.gt(0)
    screening={'candidate_count':len(cc),'positive_step_candidates':int(positive.sum()),
        'eligible_positive_candidates':int((valid&positive).sum()),
        'eligible_source_fold_groups':len(cc[valid&positive][['run','source_beer']].drop_duplicates()),
        'eligible_zero_step_groups':len(cc[valid&~positive][['run','source_beer']].drop_duplicates()),
        'tolerance':1e-10,'physical_success_claim':False,'primary_candidates_modified':False,
        'scope':'existing_5_step_grid_locked_path_fixed_models_only'}
    dump_json(out/'附加预测缺陷约束筛查.json',screening)
    docs=[ROOT/'文档/03_第三问/A题_第三问补充推导与分项复审.md',
          ROOT/'文档/03_第三问/A题_原量表画像与保守迁移结果.md',
          ROOT/'文档/04_写作与图表/论文正文_三问整合稿_v0.2.md',
          ROOT/'Deepseek 的建议/07_论文正文初稿v0.1.md',
          ROOT/'文档/00_综合规划与审查/A题_三问衔接复核与第三问推进交付_20261026.md']
    count=0
    for p in docs:
        content=p.read_text(encoding='utf-8')
        for link in re.findall(r'\]\(([^)\n]+)\)',content):
            if link.startswith(('http:','https:','#')):continue
            assert (p.parent/link).resolve().exists(),(p,link)
            count+=1
    canonical=docs[2].read_text(encoding='utf-8')
    for stale in ['故按组分重算','迁移相关图件尚无','原始 0–6 量表未恢复','0–6 只能','8 维投影','第 1 问只能交相对等级']:
        assert stale not in canonical,stale
    result={'passed':True,'main_metric_max_difference':max_main_diff,'prediction_delta_max_difference':max_prediction_diff,
        'ablation_rows_verified':88,'source_beers':11,'source_fold_groups':22,'local_links_checked':count,
        'source_hashes_verified':True,'screening':screening,
        'code_sha256':sha256(Path(__file__)),
        'document_sha256':{p.relative_to(ROOT).as_posix():sha256(p) for p in docs}}
    dump_json(out/'独立汇总与文档核验.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
