"""经验分位有界生成与训练内部支持域校准；旧先导谱原样作为对照。"""
from pathlib import Path
import sys,json,argparse,math
import numpy as np
import pandas as pd
import joblib
from scipy.special import ndtr,ndtri
from scipy.spatial.distance import cdist
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv,align_samples,git_head
from 评分预测.基线流程 import make_model
from 生成迁移.首轮生成 import fit_generator,generate,evaluate


def empirical_tables(X):
    tables=[]
    for j in range(X.shape[1]):
        values,counts=np.unique(X[:,j],return_counts=True)
        q=(np.cumsum(counts)-counts/2)/len(X)
        tables.append((values,q))
    return tables


def to_normal(X,tables):
    return np.column_stack([ndtri(np.interp(X[:,j],v,q)) for j,(v,q) in enumerate(tables)])


def from_normal(Z,tables):
    return np.column_stack([np.interp(ndtr(Z[:,j]),q,v) for j,(v,q) in enumerate(tables)])


def fit_support(X,seed,cfg):
    order=np.random.default_rng(seed).permutation(len(X))
    n=math.ceil(len(X)*cfg['support_calibration_fraction'])
    cal,ref=order[:n],order[n:]
    im=SimpleImputer(strategy='median',keep_empty_features=True).fit(X[ref])
    base=im.transform(X[ref]);sc=StandardScaler().fit(base)
    detector={'imputer':im,'scaler':sc,'reference':sc.transform(base),
              'minimum':base.min(axis=0),'maximum':base.max(axis=0)}
    scores=support_scores(detector,X[cal])
    k=math.ceil((n+1)*(1-cfg['support_alpha']))
    detector['threshold']=float(np.sort(scores)[k-1]) if k<=n else float('inf')
    detector['rank']=k
    return detector,ref,cal,scores


def support_scores(detector,X):
    filled=detector['imputer'].transform(X)
    u=detector['scaler'].transform(filled)
    nn=cdist(u,detector['reference']).min(axis=1)/np.sqrt(X.shape[1])
    outside=((filled<detector['minimum']-1e-10)|(filled>detector['maximum']+1e-10)).mean(axis=1)
    return np.log1p(nn)+outside


def common_correlation(candidate,heldout,train):
    # 比较列对仅由训练/真实留出决定，不随候选方法改变。
    r=pd.DataFrame(heldout).corr(method='spearman').to_numpy()
    valid=(np.ptp(train,axis=0)>1e-12)&(np.ptp(heldout,axis=0)>1e-12)
    mask=np.triu(np.outer(valid,valid)&np.isfinite(r),1)
    c=pd.DataFrame(candidate).corr(method='spearman').to_numpy()
    undefined=~np.isfinite(c)
    c=np.nan_to_num(c,nan=0.)
    assert mask.any()
    return float(np.abs(c[mask]-r[mask]).mean()),int(mask.sum()),int((undefined&mask).sum())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='代码/A题/配置/第三问有界生成.json')
    args=parser.parse_args();cp=ROOT/args.config;cfg=json.loads(cp.read_text(encoding='utf-8'))
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    gate=ROOT/'结果/A题/00_审查修正/逐题复盘_v2/补充核验.json'
    assert json.loads(gate.read_text(encoding='utf-8'))['passed'], '须先完成前阶段复核'
    out=ROOT/cfg['output_dir'];old=ROOT/cfg['reference_dir']
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    old_manifest=json.loads((old/'运行记录.json').read_text(encoding='utf-8'))
    for name,h in old_manifest['artifacts'].items():assert sha256(old/name)==h,name
    for name,h in old_manifest['source_hashes'].items():assert sha256(ROOT/name)==h,name
    raw=np.load(old/'候选谱.npz');old_c=raw['spectra'];proj=raw['projections'];features=raw['features'].tolist()
    old_idx=pd.read_csv(old/'候选谱索引.csv',dtype={'donor_beer':str})
    splits=pd.read_csv(old/'样本划分.csv',dtype={'beer':str})
    x,y=(pd.read_csv(ROOT/f'赛题/A题/附件/{f}',dtype={'beer':str,'beer_id':str}) for f in ['1.csv','4.csv'])
    x,y=align_samples(x,y,'beer');X=x[features].to_numpy(float)
    targets=[c for c in y if c not in ['beer','beer_id','tasting_category_fine']]
    Y=y[targets].to_numpy(float);styles=x.tasting_category_fine.to_numpy();ix={b:i for i,b in enumerate(x.beer)}
    source_paths=[ROOT/name for name in old_manifest['source_hashes']]+[old/'候选谱.npz',old/'候选谱索引.csv',old/'样本划分.csv',gate]
    before={p.relative_to(ROOT).as_posix():sha256(p) for p in source_paths}
    all_c=[old_c];index=old_idx.to_dict('records');scores=[];split_rows=[];cut_rows=[];cal_rows=[];portrait=[];diag=[]
    warning=pd.read_csv(ROOT/'结果/A题/00_审查修正/逐项修订_v1/第一问逐目标使用提示.csv').set_index('target')
    with threadpool_limits(limits=1):
        for run_id,run in enumerate(sorted(old_idx.run.unique())):
            train=np.arange(len(x)) if run=='full' else np.array([ix[b] for b in splits.loc[splits.run.eq(run)&splits.part.eq('train'),'beer']])
            valid=np.array([],dtype=int) if run=='full' else np.array([ix[b] for b in splits.loc[splits.run.eq(run)&splits.part.eq('valid'),'beer']])
            print(f'{run}: 有界生成、内部校准和统一评价',flush=True)
            # 原尺度基准用于评价，所有方法使用相同坐标、投影、留出样本。
            base=fit_generator(X[train],styles[train],cfg)
            filled=base['imputer'].transform(X[train]);tables=empirical_tables(filled)
            bounded=fit_generator(to_normal(filled,tables),styles[train],cfg)
            detector,ref,cal,cal_scores=fit_support(X[train],cfg['seed']+run_id*100,cfg)
            split_rows.extend({'run':run,'beer':x.beer.iloc[train[i]],'part':part} for part,ii in [('reference',ref),('calibration',cal)] for i in ii)
            cal_rows.extend({'run':run,'beer':x.beer.iloc[train[i]],'score':v} for i,v in zip(cal,cal_scores))
            cut_rows.append({'run':run,'n_calibration':len(cal),'rank':detector['rank'],'threshold':detector['threshold'],'alpha':cfg['support_alpha']})
            predictor=make_model(cfg['q1_fixed_spec']).fit(X[train],Y[train])
            rng=np.random.default_rng(cfg['seed']+run_id*100+1)
            for style in cfg['styles']:
                norm,donor=generate(bounded,style,cfg['samples_per_style'],rng,'shared_pca')
                c=from_normal(norm,tables)
                assert np.isfinite(c).all()
                assert (c>=filled.min(axis=0)-1e-10).all() and (c<=filled.max(axis=0)+1e-10).all()
                offset=len(index);all_c.append(c)
                index.extend({'row':offset+i,'run':run,'style':style,'method':'bounded_quantile',
                              'sample':i,'donor_beer':x.beer.iloc[train[d]],'donor_role':'normal_space_residual_only',
                              'physical_status':'information_insufficient'} for i,d in enumerate(donor))
                for method in ['resample','shared_pca','bounded_quantile']:
                    if method=='bounded_quantile':candidate=c
                    else:
                        rr=old_idx[old_idx.run.eq(run)&old_idx['style'].eq(style)&old_idx.method.eq(method)]
                        candidate=old_c[rr.row]
                    risk=support_scores(detector,candidate)
                    if len(valid):
                        real=X[valid[styles[valid]==style]]
                        record=evaluate(base,candidate,real,proj)
                        common,n_pairs,undefined=common_correlation(base['scaler'].transform(candidate),
                            base['scaler'].transform(base['imputer'].transform(real)),base['u'])
                        record.update(common_pair_spearman_mae=common,common_pair_count=n_pairs,
                            candidate_undefined_pairs=undefined,
                            calibrated_candidate_reject_rate=float((risk>detector['threshold']).mean()),
                            calibrated_heldout_reject_rate=float((support_scores(detector,real)>detector['threshold']).mean()))
                        scores.append({'run':run,'style':style,'method':method,**record})
                        # 原尺度逐列误差用于定位Kriek大距离；不据此删除验证点。
                        u=base['scaler'].transform(candidate);v=base['scaler'].transform(base['imputer'].transform(real))
                        from scipy.stats import wasserstein_distance
                        diag.extend({'run':run,'style':style,'method':method,'feature':f,
                                     'marginal_wasserstein':wasserstein_distance(u[:,j],v[:,j]),
                                     'max_abs_heldout_standardized':float(np.abs(v[:,j]).max())} for j,f in enumerate(features))
                    h=predictor.predict(candidate)
                    portrait.extend({'run':run,'style':style,'method':method,'target':t,'mean_z':h[:,j].mean(),
                         'q10_z':np.quantile(h[:,j],.1),'q90_z':np.quantile(h[:,j],.9),
                         'q1_prediction_warning':bool(warning.loc[t,'has_prediction_warning']),
                         'raw_scale_verified':False,'score_scale':'predicted_Z_not_measured'} for j,t in enumerate(targets))
            if run=='full':
                joblib.dump({'generator':bounded,'empirical_tables':tables,'input_imputer':base['imputer'],
                             'predictor':predictor,'features':features,'targets':targets,'support_detector':detector},out/'全量有界模型.joblib')
    np.savez_compressed(out/'候选谱.npz',spectra=np.vstack(all_c),features=np.array(features),projections=proj)
    for name,rows in [('候选谱索引',index),('统一留出评价',scores),('内部支持域划分',split_rows),('校准得分',cal_rows),
                      ('支持域阈值',cut_rows),('感官画像汇总',portrait),('逐字段分布误差',diag)]:write_csv(pd.DataFrame(rows),out/f'{name}.csv')
    code_paths=[Path(__file__),ROOT/'代码/A题/生成迁移/首轮生成.py',ROOT/'代码/A题/评分预测/基线流程.py',ROOT/'代码/A题/数据处理/准备数据.py']
    assert before=={p.relative_to(ROOT).as_posix():sha256(p) for p in source_paths}
    dump_json(out/'运行记录.json',{'status':'completed_pending_independent_check','config':cfg,'config_path':cp.relative_to(ROOT).as_posix(),
           'config_sha256':sha256(cp),'source_hashes':before,'git_head_at_run':git_head(),
           'code_hashes':{p.relative_to(ROOT).as_posix():sha256(p) for p in code_paths},
           'spectra_count':len(index),'old_spectra_preserved':len(old_c),'physical_feasibility_claimed':False,
           'migration_executed':False,'evaluation_type':'adapted_after_v1_same_dataset_exploratory_only',
           'artifacts':{p.name:sha256(p) for p in out.iterdir() if p.is_file()}})
    print('有界对照完成。',flush=True)


if __name__=='__main__':main()
