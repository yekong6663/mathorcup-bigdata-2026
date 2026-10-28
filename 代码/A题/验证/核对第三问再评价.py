"""核对建议18的版本、分母与指标语义；只重汇总冻结结果。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, write_csv, dump_json, git_head


def main():
    base=ROOT/'结果/A题/03_生成迁移'
    out=base/'再评价事实核对_v1'
    paths={
        'new':base/'最小改动酸类对照_v1/全部种子对照.csv',
        'old':base/'多种子与局部多样性_v1/全部种子分布与多样性.csv',
        'style':base/'多风格特异性_v1/迁移多风格与目标支持核验.csv',
        'methods':base/'双耦合与固定面板_v1/方法汇总.csv',
        'prompt':ROOT/'赛题/A题/2026年MathorCup大数据挑战赛-赛道A初赛.pdf',
        'advice':ROOT/'建议——Deepseek/18_第三问再评价_方法学提升与要求满足的分离.md'}
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths.values()}
    new=pd.read_csv(paths['new']).query("method == 'gated_segment'")
    old=pd.read_csv(paths['old'])
    baseline=old.query("method == 'resample'")
    prior=old.query("method == 'acid_repaired'")
    metrics=['projection_wasserstein','marginal_wasserstein','common_pair_spearman_mae',
             'covariance_relative_frobenius','rbf_mmd2_unbiased']
    keys=['run','style','replicate']
    for frame in [new,baseline,prior]:
        assert len(frame)==360 and not frame.duplicated(keys).any()
        assert frame.groupby(['style','replicate']).size().eq(6).all()
    records=[];paired_records=[]
    for name,frame in [('gated_segment',new),('old_every_point_segment',prior)]:
        pair=frame[keys+metrics].merge(baseline[keys+metrics],on=keys,validate='one_to_one',suffixes=('_candidate','_resample'))
        for style,p in pair.groupby('style'):
            for metric in metrics:
                candidate=p.groupby('replicate')[metric+'_candidate'].mean().sort_index()
                ref=p.groupby('replicate')[metric+'_resample'].mean().sort_index()
                assert len(candidate)==len(ref)==20 and np.isfinite(candidate).all() and np.isfinite(ref).all()
                wins=int((candidate<ref).sum())
                # Independent count from explicit six-fold sums, avoiding groupby reduction reuse.
                check=0
                for rep in range(20):
                    block=p[p.replicate.eq(rep)]
                    a=sum(float(v) for v in block[metric+'_candidate'])/6
                    b=sum(float(v) for v in block[metric+'_resample'])/6
                    assert abs(a-candidate.loc[rep])<1e-12 and abs(b-ref.loc[rep])<1e-12
                    check+=a<b
                    paired_records.append(dict(method=name,style=style,metric=metric,replicate=rep,
                        six_fold_candidate_mean=a,six_fold_resample_mean=b,lower_than_resample=bool(a<b)))
                assert wins==check
                records.append(dict(method=name,style=style,metric=metric,lower_seed_means=wins,total_seeds=20,
                    fraction=wins/20,descriptive_80pct_line_met=wins>=16,
                    candidate_mean=float(candidate.mean()),resample_mean=float(ref.mean()),
                    criterion='strictly_lower_six_fold_mean_not_per_column_or_independent_success_rate'))
    style=pd.read_csv(paths['style'])
    rows=[]
    for method,g in style.groupby('variant'):
        assert len(g)==22 and g.beer.nunique()==11
        np.testing.assert_allclose(g.margin_change,g.candidate_margin-g.source_margin,atol=1e-12)
        np.testing.assert_allclose(g.score_change,g.candidate_tripel_score-g.source_tripel_score,atol=1e-12)
        rows.append(dict(variant=method,evaluation_units=len(g),unique_beers=g.beer.nunique(),
            score_increase=int(g.score_change.gt(0).sum()),margin_increase=int(g.margin_change.gt(0).sum()),
            margin_strictly_positive=int(g.candidate_margin.gt(0).sum()),
            candidate_tripel=int(g.candidate_class.eq('Tripel').sum()),
            unique_beers_classified_tripel=int(g.loc[g.candidate_class.eq('Tripel'),'beer'].nunique()),
            improved_margin_still_negative=int((g.margin_change.gt(0)&g.candidate_margin.lt(0)).sum())))
    assert hashes=={p:sha256(ROOT/p) for p in hashes}
    out.mkdir(parents=True,exist_ok=False)
    write_csv(pd.DataFrame(records),out/'新旧版本多种子与重采样对照.csv')
    write_csv(pd.DataFrame(paired_records),out/'逐种子六折均值复算.csv')
    write_csv(pd.DataFrame(rows),out/'余量提高与胜出类别区分.csv')
    dump_json(out/'事实核验.json',dict(status='passed',git_baseline=git_head(),input_sha256=hashes,
        code_sha256=sha256(Path(__file__)),new_experiments=False,candidates_changed=False,
        percentage_arithmetic=dict(old=sum(w*v for w,v in zip([.2,.2,.25,.35],[86,100,95,58])),
            current=sum(w*v for w,v in zip([.2,.2,.25,.35],[88,92,85,62])),
            validity='arithmetic_only_unvalidated_subjective_weights_and_ratings_not_contest_score'),
        seed_checks=600,artifacts={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))
    print(pd.DataFrame(records)[['method','style','metric','lower_seed_means']].to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':
    main()
