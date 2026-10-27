"""对冻结候选统一评价，计算方向诊断及物理未知的条件逻辑界。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import joblib
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,write_csv,dump_json,sha256
from 生成迁移.有界生成对照 import support_scores


def cosine(a,b):
    norm=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/norm) if norm>1e-14 else np.nan


def main():
    base=ROOT/'结果/A题/03_生成迁移'
    prior,new=base/'连续Ridge约束_v2',base/'跨结构局部约束_v1'
    out=base/'共同评价与识别界_v1';out.mkdir(parents=True,exist_ok=True)
    old=pd.read_csv(prior/'逐源对照.csv',dtype={'source_beer':str}).query("method=='continuous_ridge' and scope=='heldout'")
    latest=pd.read_csv(new/'逐源对照.csv',dtype={'beer':str}).query("scope=='heldout'")
    a,b=np.load(prior/'候选与预测.npz'),np.load(new/'候选.npz')
    fs=a['features'].tolist();assert fs==b['features'].tolist()
    xp=ROOT/'赛题/A题/附件/1.csv';x=pd.read_csv(xp,dtype={'beer':str}).set_index('beer')
    cp=ROOT/'代码/A题/配置/第三问原量表与迁移.json'
    cfg=json.loads(cp.read_text(encoding='utf8'))
    free=np.array([f not in cfg['defect_fields']+cfg['frozen_derived_fields'] for f in fs])
    paths=[Path(__file__),xp,cp,prior/'逐源对照.csv',new/'逐源对照.csv',prior/'候选与预测.npz',new/'候选.npz',prior/'逐源物理不变量修订账本.csv']
    rows=[]
    with threadpool_limits(limits=1):
        for run,grows in latest.groupby('run'):
            mp=base/'原量表与迁移_v1/折内模型'/f'{run}.joblib';paths.append(mp)
            pack=joblib.load(mp);g=pack['generator'];P=g['pca'].components_
            assert not set(pack['train_beer'])&set(pack['valid_beer'])
            train=x.loc[pack['train_beer']];valid=x.loc[pack['valid_beer']]
            tr_u=g['scaler'].transform(g['imputer'].transform(train[fs].to_numpy(float)))
            targetmask=train.tasting_category_fine.eq('Tripel').to_numpy()
            sourcemask=train.tasting_category_fine.eq('Pils/Lager').to_numpy()
            assert targetmask.any() and sourcemask.any()
            # 仅训练样本均值，不能把该方向诊断称为独立外部检验。
            direction=tr_u[targetmask].mean(axis=0)-tr_u[sourcemask].mean(axis=0)
            held=valid[valid.tasting_category_fine.eq('Tripel')]
            assert len(held)>0
            hu=g['scaler'].transform(g['imputer'].transform(held[fs].to_numpy(float)))
            for r in grows.itertuples():
                match=old[old.run.eq(run)&old.source_beer.eq(r.beer)];assert len(match)==1
                s=match.iloc[0];origin=b['origins'][r.row]
                np.testing.assert_array_equal(origin,a['origins'][int(s.row)])
                for version,candidate,reduction in [('continuous',a['spectra'][int(s.row)],float(s.distance_reduction)),
                                                     ('local_tree',b['spectra'][r.row],r.distance_reduction)]:
                    u0,u=g['scaler'].transform(np.array([origin,candidate]));delta=u-u0
                    nearest={}
                    for name,M in [('full231',np.eye(len(fs))),('latent5',P.T)]:
                        d0=float(cdist(u0[None]@M,hu@M).min());d1=float(cdist(u[None]@M,hu@M).min())
                        assert d0>0
                        nearest[name+'_before']=d0;nearest[name+'_after']=d1;nearest[name+'_relative_reduction']=1-d1/d0
                    rows.append(dict(version=version,run=run,beer=r.beer,
                        n_train_Pils=int(sourcemask.sum()),n_train_Tripel=int(targetmask.sum()),n_heldout_Tripel=len(held),
                        latent_center_quadratic_reduction=reduction,perturbation_cost=float(np.mean(delta**2)),
                        support_pass=bool(support_scores(pack['detector'],candidate[None])[0]<=pack['detector']['threshold']),
                        cosine_full231=cosine(delta,direction),cosine_free222=cosine(delta[free],direction[free]),
                        cosine_latent5=cosine(delta@P.T,direction@P.T),**nearest))
    frame=pd.DataFrame(rows);assert len(frame)==44 and frame.beer.nunique()==11
    summary=[]
    for version,part in frame.groupby('version'):
        row=dict(version=version,evaluation_units=len(part),unique_sources=part.beer.nunique(),
                 center_reduction_mean=float(part.latent_center_quadratic_reduction.mean()),cost_mean=float(part.perturbation_cost.mean()),
                 support_pass=int(part.support_pass.sum()))
        for space in ['full231','latent5']:
            row[space+'_mean_relative_reduction']=float(part[space+'_relative_reduction'].mean())
            row[space+'_ratio_of_means_reduction']=float(1-part[space+'_after'].mean()/part[space+'_before'].mean())
            row[space+'_improved']=int((part[space+'_after']<part[space+'_before']).sum())
        for space in ['full231','free222','latent5']:
            col=part['cosine_'+space]
            row['cosine_'+space+'_median']=float(col.median())
            row['cosine_'+space+'_q25']=float(col.quantile(.25));row['cosine_'+space+'_q75']=float(col.quantile(.75))
            row['cosine_'+space+'_positive']=int((col>0).sum())
        summary.append(row)
    physical=pd.read_csv(prior/'逐源物理不变量修订账本.csv',dtype={'beer':str}).query("scope=='heldout'")
    assert len(physical)==110 and physical.conditional_nonworsening.sum()==66
    assert physical.groupby(['run','beer']).size().eq(5).all()
    unit=physical.groupby(['run','beer']).agg(conditional=('conditional_nonworsening','sum')).reset_index()
    unit['unknown']=5-unit.conditional
    assert len(unit)==22 and (unit.unknown>0).all()
    bound=dict(scope='conditional_on_all_66_mapping_fixed_threshold_assumptions',total=110,conditional_nonworsening=66,
        unknown=44,nonworsening_min=66,nonworsening_max=110,worsening_min=0,worsening_max=44,
        worsening_fraction_min=0,worsening_fraction_max=44/110,
        five_defect_joint_nonworsening_min=0,five_defect_joint_nonworsening_max=22,
        not_a_confidence_interval=True,not_a_failure_estimate=True,unconditional_complete_physical_verification=0)
    for name,table in [('两版逐源共同评价.csv',frame),('两版共同评价汇总.csv',pd.DataFrame(summary)),('逐源物理未知覆盖.csv',unit)]:write_csv(table,out/name)
    dump_json(out/'物理条件识别界.json',bound)
    # 复核新对照以前发布的邻域平均值，旧主方案独立列出，不挪用。
    check=pd.DataFrame(summary).set_index('version')
    assert abs(check.loc['local_tree','full231_mean_relative_reduction']-.050598)<1e-6
    assert abs(check.loc['local_tree','latent5_mean_relative_reduction']-.292118)<1e-6
    dump_json(out/'验收.json',dict(passed=True,candidates_reselected=False,models_refitted=False,
        same_training_preprocessing_and_real_heldout_targets=True,external_validation=False,
        free_dimensions=int(free.sum()),inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},
        artifacts={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':main()
