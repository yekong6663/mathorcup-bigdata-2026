"""独立检查二问1000次稳定性、三问代价与仿射接口、当前建议版本。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv
from 生成迁移.第三问延续创新 import affine_cell

def main():
    out=ROOT/'结果/A题/00_审查修正/系统性自查_v3';out.mkdir(parents=True,exist_ok=True)
    stable=ROOT/'结果/A题/02_化合物风味分析/稳定性深化_v1'
    manifest=json.loads((stable/'运行记录.json').read_text(encoding='utf8'));features=manifest['features'];targets=manifest['targets']
    a=np.load(stable/'千次重采样记录.npz');top=a['top3_indices'];assert top.shape==(1000,50,3)
    table=pd.read_csv(stable/'逐维Top3千次复审.csv');freq=pd.read_csv(stable/'全变量千次频率.csv').set_index(['target','feature'])
    rows=[];tri=np.triu_indices(1000,1)
    for k,t in enumerate(targets):
        sets=top[:,k,:]
        assert np.all(np.diff(np.sort(sets,axis=1),axis=1)>0)
        counts=np.bincount(sets.ravel(),minlength=len(features))/1000
        np.testing.assert_allclose(freq.loc[t].loc[features,'frequency_1000'],counts,atol=1e-12)
        shared=(sets[:,None,:,None]==sets[None,:,None,:]).sum(axis=(2,3))
        pair=float((shared/(6-shared))[tri].mean())
        ref=[features.index(f) for f in table[table.target.eq(t)].sort_values('rank').feature]
        inter=np.isin(sets,ref).sum(axis=1);refj=float((inter/(6-inter)).mean())
        rows.append(dict(target=t,pairwise_jaccard=pair,reference_jaccard=refj))
    summary=pd.DataFrame(rows);write_csv(summary,out/'第二问千次稳定性独立复算.csv')
    assert abs(summary.pairwise_jaccard.mean()-.190774)<1e-6
    assert abs(summary.reference_jaccard.mean()-.2932)<1e-6
    base=ROOT/'结果/A题/03_生成迁移/原量表与迁移_v1';qp=ROOT/'结果/A题/03_生成迁移/延续创新_v2'
    old=np.load(base/'迁移谱与画像.npz');equal=np.load(qp/'等代价谱与预测.npz');choices=pd.read_csv(qp/'等代价逐源对照.csv')
    oc=json.loads((ROOT/'代码/A题/配置/第三问原量表与迁移.json').read_text(encoding='utf8'))
    fs=old['features'].tolist();locks=[fs.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']]
    proof=[]
    with threadpool_limits(limits=1):
        for run,rr in choices.groupby('run'):
            b=joblib.load(base/'折内模型'/f'{run}.joblib');g=b['generator'];pred=joblib.load(base/'预测器'/f'{run}.joblib')
            P=g['pca'].components_.T;assert P.shape==(231,5);np.testing.assert_allclose(P.T@P,np.eye(5),atol=1e-12)
            for r in rr[rr.cost_weight.eq(1)].itertuples():
                x0=old['source_spectra'][r.source_row];c=equal['spectra'][r.row]
                u0,lo,hi,B=affine_cell(pred,g,x0,locks);u=g['scaler'].transform(c[None])[0];d=u-u0
                assert B.shape==(50,231) and np.all(lo<=u0+1e-10) and np.all(hi>=u0-1e-10)
                error=float(np.abs(pred.predict(c[None])[0]-pred.predict(x0[None])[0]-B@d).max());assert error<1e-8
                H=2*(P@np.linalg.inv(g['covariance'])@P.T/5+np.eye(231)/231)
                eig=float(np.linalg.eigvalsh(H).min());assert eig>=2/231-1e-10
                cost=float(d@d/231);assert cost<=r.baseline_C+1e-10 and abs(cost-r.C)<1e-10
                proof.append(dict(run=run,source_row=r.source_row,hessian_min_eigenvalue=eig,affine_error=error,cost=cost,source_zero_feasible=True))
    write_csv(pd.DataFrame(proof),out/'第三问符号公式与代价复算.csv')
    advice=[ROOT/'建议——Deepseek/09_推进思路系统性复审.md',ROOT/'建议——Deepseek/10_整体完成度评价与收尾执行建议.md',ROOT/'建议——另一个codex/06_整体推进思路系统性复审_20261026.md',ROOT/'建议——另一个codex/07_A题整体完成度评价与收尾建议_20261026.md']
    dump_json(out/'数学与建议版本核验.json',dict(passed=True,q2_targets=50,q2_frequency_cells=11550,q2_pairwise_jaccard=float(summary.pairwise_jaccard.mean()),
        q2_reference_jaccard=float(summary.reference_jaccard.mean()),q3_sources=len(proof),max_affine_error=max(r['affine_error'] for r in proof),
        source_files={p.relative_to(ROOT).as_posix():sha256(p) for p in advice+[Path(__file__),stable/'千次重采样记录.npz',stable/'逐维Top3千次复审.csv',qp/'等代价逐源对照.csv',qp/'等代价谱与预测.npz']},
        limits='not_new_model_training_not_physical_validation'))
    print('数学复核通过：11550项频率、50维两种Jaccard、33个源点Hessian/仿射/预算。')

if __name__=='__main__':main()
