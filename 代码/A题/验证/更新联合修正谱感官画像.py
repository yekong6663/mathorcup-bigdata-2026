"""为已联合修正的2100条谱重算原量表预测画像，禁止沿用修改前画像。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    base=ROOT/'结果/A题/03_生成迁移';out=base/'酸类联合生成修正_v1'
    if (out/'画像核验.json').exists():raise FileExistsError('画像已存在')
    z=np.load(out/'候选谱.npz');idx=pd.read_csv(out/'候选谱索引.csv')
    tp=base/'原量表与迁移_v1/迁移谱与画像.npz';targets=np.load(tp)['targets'].tolist()
    paths=[Path(__file__),tp,out/'候选谱.npz',out/'候选谱索引.csv']
    paths += [base/'原量表与迁移_v1/预测器'/f'{run}.joblib' for run in idx.run.unique()]
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    raw=np.full((len(idx),len(targets)),np.nan);rows=[]
    with threadpool_limits(limits=1):
        for run,part in idx.groupby('run'):
            model=joblib.load(base/'原量表与迁移_v1/预测器'/f'{run}.joblib')
            raw[part.row.to_numpy(int)]=model.predict(z['spectra'][part.row.to_numpy(int)])
            for style,group in part.groupby('style'):
                rr=raw[group.row.to_numpy(int)];pp=np.clip(rr,0,6)
                for j,target in enumerate(targets):
                    rows.append(dict(run=run,style=style,target=target,predicted_mean=float(pp[:,j].mean()),
                        predicted_q10=float(np.quantile(pp[:,j],.1)),predicted_q90=float(np.quantile(pp[:,j],.9)),
                        raw_prediction_mean=float(rr[:,j].mean()),clipped_fraction=float(((rr[:,j]<0)|(rr[:,j]>6)).mean()),
                        measured=False,quantiles_are_generated_distribution_not_confidence_interval=True))
    assert raw.shape==(2100,50) and np.isfinite(raw).all() and len(rows)==1050
    write_csv(pd.DataFrame(rows),out/'修正后原量表感官画像.csv')
    np.savez_compressed(out/'修正谱原量表预测.npz',raw_predictions=raw,predictions=np.clip(raw,0,6),targets=targets)
    assert hashes=={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    dump_json(out/'画像核验.json',dict(passed=True,inputs=hashes,predicted_spectra=2100,summary_rows=1050,
        response_model_refitted=False,measured=False,
        artifacts={n:sha256(out/n) for n in ['修正后原量表感官画像.csv','修正谱原量表预测.npz']}))
    print('2100条修正谱的原量表预测与1050组画像已重新计算。')


if __name__=='__main__':main()
