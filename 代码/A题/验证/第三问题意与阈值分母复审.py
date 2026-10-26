"""只读复审冻结实验：阈值分母、PCA几何、训练隔离及题目维度映射。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv,git_head


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    src=ROOT/'结果/A题/03_生成迁移/原量表与迁移_v1'
    out=ROOT/'结果/A题/03_生成迁移/题意与阈值复审_v1'
    if out.exists():raise FileExistsError(out)
    manifest=json.loads((src/'运行记录.json').read_text(encoding='utf-8'))
    assert json.loads((src/'独立核验.json').read_text(encoding='utf-8'))['passed']
    for p,h in manifest['artifacts'].items():assert sha256(src/p)==h,p
    p=pd.read_csv(src/'迁移候选路径.csv',dtype={'source_beer':str})
    d=pd.read_csv(src/'缺陷逐项检查.csv')
    s=pd.read_csv(src/'预设权重候选选择.csv',dtype={'source_beer':str})
    d=d.merge(p[['row','run','source_beer','method','step']],on='row',validate='many_to_one')
    d['pass_recomputed']=d.applicable & d.candidate_excess.le(d.source_excess+1e-7)
    d['failure_recomputed']=d.applicable & ~d.pass_recomputed
    assert d.loc[d.applicable,'nonworsening'].map(str).str.lower().eq(d.loc[d.applicable,'pass_recomputed'].map(str).str.lower()).all()
    assert d.loc[~d.applicable,['source_excess','candidate_excess','nonworsening']].isna().all().all()
    summaries=[]
    # 每个记录为候选×化合物×阈值情景；先分清集合，再计数。
    def add(label,frame):
        groups=[(('all','all'),frame),*list(frame.groupby(['feature','threshold_kind']))]
        for (feature,kind),g in groups:
            row={'scope':label,'feature':feature,'threshold_kind':kind,'rows':len(g),
                'applicable':int(g.applicable.sum()),'nonworsening':int(g.pass_recomputed.sum()),
                'worsening':int(g.failure_recomputed.sum()),'unknown':int((~g.applicable).sum()),
                'unique_beers':g.source_beer.nunique(),'source_fold_units':len(g[['run','source_beer']].drop_duplicates())}
            assert row['rows']==row['applicable']+row['unknown']
            assert row['applicable']==row['nonworsening']+row['worsening']
            summaries.append(row)
    add('all_330_candidates',d)
    for scope in ['heldout','full']:
        ids=s.loc[s.cost_weight.eq(1)&(s.run.eq('full') if scope=='full' else s.run.ne('full')),'selected_row'].astype(int)
        add(scope+'_selected_lambda1',d[d.row.isin(ids)])
        center=p[p.method.eq('center_path')&p.step.eq(1)&(p.run.eq('full') if scope=='full' else p.run.ne('full'))]
        add(scope+'_center_step1',d[d.row.isin(center.row)])
    arr=np.load(src/'迁移谱与画像.npz');models=[];errors=[]
    config=manifest['config'];f=arr['features'].tolist()
    lock=[f.index(x) for x in config['defect_fields']+config['frozen_derived_fields']]
    for run,group in p.groupby('run'):
        bundle=joblib.load(src/'折内模型'/f'{run}.joblib');g=bundle['generator']
        train=set(bundle['train_beer']);valid=set(bundle['valid_beer'])
        assert not train&valid
        if run!='full':assert set(group.source_beer)<=valid
        P=g['pca'].components_.T;m=g['pca'].mean_
        ortho=float(np.max(np.abs(P.T@P-np.eye(5))))
        mineig=float(np.linalg.eigvalsh(g['covariance']).min());assert mineig>0 and ortho<1e-10
        for row in group.itertuples():
            x0=arr['source_spectra'][row.source_row];c=arr['spectra'][row.row]
            u0=g['scaler'].transform(x0[None,:])[0];u=g['scaler'].transform(c[None,:])[0]
            residual=lambda a:a-m-P@(P.T@(a-m))
            residual_change=float(np.linalg.norm(residual(u)-residual(u0)))
            if row.method=='center_path':assert residual_change<1e-10
            if row.method=='locked_path':np.testing.assert_array_equal(c[lock],x0[lock])
            if row.step==0:np.testing.assert_array_equal(c,x0)
            z=P.T@(u-m)-g['centers']['Tripel']
            D=float(z@np.linalg.solve(g['covariance'],z)/5)
            errors.append(abs(D-row.target_mahalanobis_per_dim))
            models.append({'run':run,'row':row.row,'method':row.method,'step':row.step,
                'pca_orthogonality_error':ortho,'covariance_min_eigenvalue':mineig,
                'residual_change_l2':residual_change,'distance_recompute_error':errors[-1],
                'train_valid_disjoint':True})
    targetmap=pd.read_csv(ROOT/'结果/A题/00_数据审计/目标字段映射.csv')
    target_summary=targetmap.groupby('category').agg(card_dimensions=('form_field','size'),
        supervised_in_attachment=('present_in_4_csv','sum')).reset_index()
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv')
    assert len(x)==250 and x.beer.nunique()==250 and len(f)==231
    out.mkdir(parents=True)
    write_csv(pd.DataFrame(summaries),out/'阈值分母与未知项汇总.csv')
    write_csv(pd.DataFrame(models),out/'几何推导与逐路径复算.csv')
    write_csv(target_summary,out/'评分卡维度覆盖.csv')
    # 边界：对非负浓度与正阈值，超阈不恶化等价于 c' <= max(c0,tau)。
    examples=[]
    for c0 in [0.,.5,1.,2.]:
        for c1 in [0.,.5,1.,1.5,2.,3.]:
            tau=1.;lhs=max(c1/tau-1,0)<=max(c0/tau-1,0);rhs=c1<=max(c0,tau)
            assert lhs==rhs
            examples.append({'source_concentration':c0,'candidate_concentration':c1,'threshold':tau,
                'excess_nonincrease':lhs,'equivalent_cap':rhs,'coordinate_nonincrease':c1<=c0})
    write_csv(pd.DataFrame(examples),out/'超阈约束边界例检.csv')
    sources=[src/'运行记录.json',src/'独立核验.json',src/'缺陷逐项检查.csv',src/'迁移候选路径.csv',
        src/'迁移谱与画像.npz',ROOT/'赛题/A题/2026年MathorCup大数据挑战赛-赛道A初赛.pdf',
        ROOT/'Deepseek 的建议/02_现有方案改进建议.md',ROOT/'Deepseek 的建议/09_推进思路系统性复审.md',
        ROOT/'结果/A题/00_数据审计/目标字段映射.csv']
    dump_json(out/'复审核验.json',{'passed':True,'git_head_at_run':git_head(),'code_sha256':sha256(Path(__file__)),
        'rows_recomputed':len(d),'paths_recomputed':len(p),'maximum_distance_error':max(errors),
        'original_raw_artifacts_unchanged':True,'training_repeated':False,
        'all_threshold_cases':next(r for r in summaries if r['scope']=='all_330_candidates' and r['feature']=='all'),
        'heldout_selected_cases':next(r for r in summaries if r['scope']=='heldout_selected_lambda1' and r['feature']=='all'),
        'source_hashes':{v.relative_to(ROOT).as_posix():sha256(v) for v in sources},
        'artifacts':{v.name:sha256(v) for v in out.iterdir() if v.is_file()}})
    print(pd.DataFrame(summaries).query("feature=='all'").to_string(index=False))
    print(target_summary.to_string(index=False));print('最大距离差',max(errors))


if __name__=='__main__':main()
