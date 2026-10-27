"""用已冻结的24个训练折代理核查新增条件边缘谱；不重新拟合或筛选。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    base=ROOT/'结果/A题/03_生成迁移'
    frozen=base/'专项意见补充诊断_v1'
    new=base/'条件边缘生成_v1'
    out=base/'新增边缘谱经验偏离_v1'
    if out.exists():
        raise FileExistsError(out)
    paths=[Path(__file__),frozen/'经验代理拟合.csv',frozen/'聚合代理固定字段.csv',
           frozen/'经验偏离按风格汇总.csv',new/'候选谱.npz',new/'候选谱索引.csv',new/'独立核验.json']
    paths.extend((base/'原量表与迁移_v1/折内模型').glob('r*.joblib'))
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    assert json.loads((new/'独立核验.json').read_text(encoding='utf-8'))['passed']
    fit=pd.read_csv(frozen/'经验代理拟合.csv')
    members=pd.read_csv(frozen/'聚合代理固定字段.csv')
    index=pd.read_csv(new/'候选谱索引.csv').query("run != 'full'")
    z=np.load(new/'候选谱.npz');fs=z['features'].tolist()
    rows=[]
    for run, ff in fit.groupby('run'):
        g=joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib')['generator']
        for r in ff.itertuples():
            jj=[fs.index(f) for f in members.loc[members['aggregate'].eq(r.aggregate),'feature']]
            j=fs.index(r.aggregate)
            for style, part in index[index.run.eq(run)].groupby('style'):
                assert len(part)==100
                u=g['scaler'].transform(z['spectra'][part.row.to_numpy()])
                q=u[:,jj].sum(axis=1)/np.sqrt(len(jj))
                residual=u[:,j]-r.intercept-r.slope*q
                for i,e in zip(part.row,residual):
                    rows.append(dict(run=run,style=style,aggregate=r.aggregate,group='conditional_marginal',
                        sample=int(i),residual=float(e),abs_residual=float(abs(e)),
                        exceeds_training_p95=bool(abs(e)>r.train_absolute_residual_p95)))
    f=pd.DataFrame(rows)
    assert len(f)==7200 and not f.duplicated(['run','aggregate','sample']).any()
    summary=f.groupby(['style','aggregate','group']).agg(observations=('residual','size'),
        median_absolute_residual=('abs_residual','median'),p90_absolute_residual=('abs_residual',lambda s:s.quantile(.9)),
        above_training_p95_fraction=('exceeds_training_p95','mean')).reset_index()
    combined=pd.concat([pd.read_csv(frozen/'经验偏离按风格汇总.csv'),summary],ignore_index=True)
    out.mkdir(parents=True)
    write_csv(f,out/'新增谱逐项经验残差.csv')
    write_csv(combined,out/'四方法与真实酒经验偏离.csv')
    assert hashes=={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    dump_json(out/'运行记录.json',dict(passed=True,inputs=hashes,residuals=7200,
        existing_24_proxies_refitted=False, candidate_spectra_changed=False,
        verified_chemical_identity=False, physical_evidence_added=False,
        artifacts={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))
    print(summary.to_string(index=False))


if __name__=='__main__':
    main()
