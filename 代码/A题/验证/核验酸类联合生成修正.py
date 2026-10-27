"""从原始训练供体独立核验酸类联合投影及全部2100条修正谱。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from scipy.spatial.distance import cdist
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json
from 生成迁移.首轮生成 import evaluate
from 生成迁移.有界生成对照 import common_correlation,support_scores


def main():
    base=ROOT/'结果/A题/03_生成迁移';out=base/'酸类联合生成修正_v1'
    rec=json.loads((out/'运行记录.json').read_text(encoding='utf-8'))
    assert all(sha256(ROOT/k)==v for k,v in rec['inputs'].items())
    assert all(sha256(out/k)==v for k,v in rec['artifacts'].items())
    a=np.load(out/'候选谱.npz');b=np.load(out/'修正前选定源谱.npz');fs=a['features'].tolist()
    original=np.load(base/'条件边缘生成_v1/候选谱.npz')['spectra']
    bounded=np.load(base/'有界对照_v2/候选谱.npz')['spectra']
    bi=pd.read_csv(base/'有界对照_v2/候选谱索引.csv')
    index=pd.read_csv(out/'候选谱索引.csv');don=pd.read_csv(out/'供体与线段投影.csv',dtype={'donor_a':str,'donor_b':str})
    fits=pd.read_csv(out/'折内代理参数.csv');metrics=pd.read_csv(out/'新增留出评价.csv')
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    jj=[fs.index(f) for f in rec['config']['acid_features']];j=fs.index('acids_sum');block=jj+[j]
    others=[k for k in range(231) if k not in block];worst=0.;count=0
    assert a['spectra'].shape==(2100,231)
    for run,part in index.groupby('run'):
        pack=joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib');g=pack['generator']
        tr,va=pack['train_beer'],pack['valid_beer'];assert not set(tr)&set(va)
        raw=x.loc[tr,fs];U=g['scaler'].transform(g['imputer'].transform(raw.to_numpy(float)))
        observed=raw.iloc[:,j].notna().to_numpy();q=U[observed][:,jj].sum(axis=1)/np.sqrt(2);y=U[observed,j]
        slope=float((q-q.mean())@(y-y.mean())/((q-q.mean())@(q-q.mean())));intercept=float(y.mean()-slope*q.mean())
        f=fits[fits.run.eq(run)].iloc[0]
        np.testing.assert_allclose([intercept,slope],[f.intercept,f.slope],atol=1e-12,rtol=0)
        rr=U[:,j]-intercept-slope*U[:,jj].sum(axis=1)/np.sqrt(2)
        cutoff=float(np.quantile(abs(rr[observed]),.95));np.testing.assert_allclose(cutoff,f.cutoff,atol=1e-12,rtol=0)
        for style,sub in part.groupby('style'):
            rows=sub.row.to_numpy(int);C=a['spectra'][rows];X0=b['spectra'][rows]
            if style=='Tripel':
                old=bi[bi.run.eq(run)&bi['style'].eq(style)&bi.method.eq('bounded_quantile')].sort_values('sample')
                np.testing.assert_array_equal(X0,bounded[old.row.to_numpy(int)])
            else:np.testing.assert_array_equal(X0,original[rows])
            np.testing.assert_array_equal(C[:,others],X0[:,others])
            same=x.loc[tr,'tasting_category_fine'].eq(style).to_numpy()
            eligible=np.flatnonzero(same&raw.iloc[:,block].notna().all(axis=1).to_numpy()&(abs(rr)<=cutoff+1e-12))
            U0=g['scaler'].transform(X0);Uc=g['scaler'].transform(C)
            nearest=np.argsort(cdist(U0[:,block],U[eligible][:,block]),axis=1,kind='stable')[:,:min(2,len(eligible))]
            for n,k in enumerate(rows):
                d=don[don.row.eq(k)].iloc[0];ia=eligible[nearest[n,0]];ib=eligible[nearest[n,-1]]
                assert d.donor_a==str(tr[ia]) and d.donor_b==str(tr[ib])
                assert d.donor_a not in va and d.donor_b not in va and 0<=d.weight<=1
                aa,bb=U[ia,block],U[ib,block];v=bb-aa;norm=float(v@v)
                w=float(np.clip((U0[n,block]-aa)@v/norm,0,1)) if norm>1e-24 else 0.
                np.testing.assert_allclose(w,d.weight,atol=1e-12,rtol=0)
                expected=(1-w)*aa+w*bb;worst=max(worst,float(abs(expected-Uc[n,block]).max()))
                np.testing.assert_allclose(expected,Uc[n,block],atol=1e-12,rtol=0);count+=1
            assert (abs(Uc[:,j]-intercept-slope*Uc[:,jj].sum(axis=1)/np.sqrt(2))<=cutoff+1e-10).all()
            if va:
                valid=x.loc[va];real=valid[valid.tasting_category_fine.eq(style)][fs].to_numpy(float)
                r=evaluate(g,C,real,a['projections']);old=metrics[metrics.run.eq(run)&metrics['style'].eq(style)].iloc[0]
                common,_,_=common_correlation(Uc,g['scaler'].transform(g['imputer'].transform(real)),g['u'])
                for name in ['projection_wasserstein','marginal_wasserstein']:
                    np.testing.assert_allclose(r[name],old[name],atol=1e-10,rtol=0)
                np.testing.assert_allclose(common,old.common_pair_spearman_mae,atol=1e-12,rtol=0)
    assert all(sha256(ROOT/k)==v for k,v in rec['inputs'].items())
    result=dict(passed=True,spectra_checked=count,unchanged_coordinates=228,training_donors_only=True,
        donor_segment_maximum_error=worst,chemical_identity_verified=False,physical_evidence_added=False,
        verifier_sha256=sha256(Path(__file__)))
    dump_json(out/'独立核验.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
