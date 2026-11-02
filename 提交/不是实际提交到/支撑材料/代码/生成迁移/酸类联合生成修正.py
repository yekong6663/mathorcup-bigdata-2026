"""用同风格训练供体线段联合修正酸类三坐标，冻结其他228字段。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv,git_head
from 生成迁移.首轮生成 import evaluate
from 生成迁移.有界生成对照 import common_correlation,support_scores


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cp=ROOT/'代码/A题/配置/第三问酸类联合生成修正.json'
    cfg=json.loads(cp.read_text(encoding='utf-8'));out=ROOT/cfg['output_dir'];source=ROOT/cfg['source_dir']
    if out.exists():raise FileExistsError(out)
    xp=ROOT/'赛题/A题/附件/1.csv';base=ROOT/'结果/A题/03_生成迁移'
    x=pd.read_csv(xp,dtype={'beer':str}).set_index('beer')
    z=np.load(source/'候选谱.npz');fs=z['features'].tolist();P=z['projections']
    original=z['spectra'].copy();index=pd.read_csv(source/'候选谱索引.csv')
    # 延续既定风格取舍：Tripel原有界，Kriek/Lambic条件边缘。
    bounded=base/'有界对照_v2'
    bounded_z=np.load(bounded/'候选谱.npz');bounded_index=pd.read_csv(bounded/'候选谱索引.csv')
    np.testing.assert_array_equal(z['features'],bounded_z['features'])
    for run in index.run.unique():
        dest=index[index.run.eq(run)&index['style'].eq('Tripel')].sort_values('sample')
        src=bounded_index[bounded_index.run.eq(run)&bounded_index['style'].eq('Tripel')&bounded_index.method.eq('bounded_quantile')].sort_values('sample')
        assert len(dest)==len(src)==100
        original[dest.row.to_numpy(int)]=bounded_z['spectra'][src.row.to_numpy(int)]
    jj=[fs.index(f) for f in cfg['acid_features']];j=fs.index(cfg['aggregate']);block=jj+[j]
    others=[k for k in range(len(fs)) if k not in block]
    assert len(index)==len(original)==2100
    paths=[Path(__file__),cp,xp,source/'候选谱.npz',source/'候选谱索引.csv',source/'四方法留出评价.csv',
        ROOT/'文档/03_第三问/A题_四项遗留问题实际修正协议_20261028.md',
        ROOT/'代码/A题/生成迁移/首轮生成.py',ROOT/'代码/A题/生成迁移/有界生成对照.py',
        bounded/'候选谱.npz',bounded/'候选谱索引.csv']
    paths.extend(base/'原量表与迁移_v1/折内模型'/f'{r}.joblib' for r in sorted(index.run.unique()))
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    spectra=original.copy();donors=[];fits=[];metrics=[];residual_rows=[];bounds=[]
    with threadpool_limits(limits=1):
        for run,run_index in index.groupby('run'):
            pack=joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib');g=pack['generator']
            tr=pack['train_beer'];va=pack['valid_beer'];assert not set(tr)&set(va)
            raw=x.loc[tr,fs];X=g['imputer'].transform(raw.to_numpy(float));U=g['scaler'].transform(X)
            observed=raw.iloc[:,j].notna().to_numpy();q=U[:,jj].sum(axis=1)/np.sqrt(len(jj))
            beta=np.linalg.lstsq(np.column_stack([np.ones(observed.sum()),q[observed]]),U[observed,j],rcond=None)[0]
            def residual(u):return u[:,j]-beta[0]-beta[1]*u[:,jj].sum(axis=1)/np.sqrt(len(jj))
            rr=residual(U);cutoff=float(np.quantile(abs(rr[observed]),cfg['training_residual_quantile']))
            fits.append(dict(run=run,intercept=float(beta[0]),slope=float(beta[1]),cutoff=cutoff,n_train=len(tr)))
            for style,part in run_index.groupby('style'):
                same=x.loc[tr,'tasting_category_fine'].eq(style).to_numpy()
                complete=raw.iloc[:,block].notna().all(axis=1).to_numpy()
                eligible=np.flatnonzero(same&complete&(abs(rr)<=cutoff+1e-12))
                if not len(eligible):raise ValueError(f'{run}/{style}无合格训练供体，保留失败，不借用验证酒')
                rows=part.row.to_numpy(int);candidate=original[rows];V=g['scaler'].transform(candidate)
                distances=cdist(V[:,block],U[eligible][:,block])
                nearest=np.argsort(distances,axis=1,kind='stable')[:,:min(2,len(eligible))]
                for position,k in enumerate(rows):
                    ia=eligible[nearest[position,0]];ib=eligible[nearest[position,-1]]
                    aa,bb=U[ia,block],U[ib,block];direction=bb-aa;norm=float(direction@direction)
                    weight=float(np.clip((V[position,block]-aa)@direction/norm,0,1)) if norm>1e-24 else 0.
                    projected=aa+weight*direction
                    spectra[k,block]=projected*g['scaler'].scale_[block]+g['scaler'].mean_[block]
                    donors.append(dict(row=int(k),run=run,style=style,donor_a=str(tr[ia]),donor_b=str(tr[ib]),
                        weight=weight,eligible_donors=len(eligible),single_donor=len(eligible)==1,
                        standardized_block_squared_change=float(np.sum((projected-V[position,block])**2))))
                C=spectra[rows];Uc=g['scaler'].transform(C)
                np.testing.assert_array_equal(C[:,others],candidate[:,others])
                assert (abs(residual(Uc))<=cutoff+1e-10).all()
                style_x=X[same]
                assert (C[:,block]>=style_x[:,block].min(axis=0)-1e-10).all() and (C[:,block]<=style_x[:,block].max(axis=0)+1e-10).all()
                assert (C>=X.min(axis=0)-1e-10).all() and (C<=X.max(axis=0)+1e-10).all()
                for variant,values in [('selected_source_before',V),('joint_repaired',Uc)]:
                    for k,e in zip(rows,residual(values)):
                        residual_rows.append(dict(run=run,style=style,variant=variant,row=int(k),residual=float(e),
                            abs_residual=float(abs(e)),above_training_band=bool(abs(e)>cutoff+1e-10)))
                if va:
                    valid=x.loc[va];real=valid[valid.tasting_category_fine.eq(style)][fs].to_numpy(float)
                    rec=evaluate(g,C,real,P);common,pairs,undefined=common_correlation(Uc,
                        g['scaler'].transform(g['imputer'].transform(real)),g['u'])
                    rec.update(common_pair_spearman_mae=common,common_pair_count=pairs,candidate_undefined_pairs=undefined,
                        calibrated_candidate_reject_rate=float((support_scores(pack['detector'],C)>pack['detector']['threshold']).mean()))
                    metrics.append(dict(run=run,style=style,method=cfg['method'],**rec))
                nn=cdist(Uc,g['u']).min(axis=1)
                bounds.append(dict(run=run,style=style,eligible_donors=len(eligible),
                    near_copies=int((nn<=1e-8).sum()),empirical_band_violations=int((abs(residual(Uc))>cutoff+1e-10).sum())))
            print(run,'酸类三坐标联合修正完成',flush=True)
    out.mkdir(parents=True)
    np.savez_compressed(out/'候选谱.npz',spectra=spectra,features=fs,projections=P)
    np.savez_compressed(out/'修正前选定源谱.npz',spectra=original,features=fs)
    updated=index.copy();updated['method']=cfg['method']
    combined=pd.concat([pd.read_csv(source/'四方法留出评价.csv'),pd.DataFrame(metrics)],ignore_index=True)
    residual_frame=pd.DataFrame(residual_rows)
    rs=residual_frame[residual_frame.run.ne('full')].groupby(['style','variant']).agg(
        records=('row','size'),median=('abs_residual','median'),p90=('abs_residual',lambda s:s.quantile(.9)),
        outside_band=('above_training_band','sum')).reset_index()
    columns=['projection_wasserstein','marginal_wasserstein','common_pair_spearman_mae','calibrated_candidate_reject_rate']
    summary=combined.groupby(['style','method'])[columns].mean().reset_index()
    for name,table in [('候选谱索引.csv',updated),('供体与线段投影.csv',pd.DataFrame(donors)),('折内代理参数.csv',pd.DataFrame(fits)),
                      ('逐项酸类残差.csv',residual_frame),('酸类残差汇总.csv',rs),('新增留出评价.csv',pd.DataFrame(metrics)),
                      ('五方法对照.csv',summary),('边界核查.csv',pd.DataFrame(bounds))]:write_csv(table,out/name)
    assert hashes=={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    dump_json(out/'运行记录.json',dict(passed=True,config=cfg,git_baseline=git_head(),inputs=hashes,
        spectra=2100,unchanged_coordinates_per_spectrum=len(others),empirical_not_chemical_identity=True,
        q1_q2_changed=False,physical_evidence_added=False,
        artifacts={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))
    print(rs.to_string(index=False));print(summary.to_string(index=False))


if __name__=='__main__':main()
