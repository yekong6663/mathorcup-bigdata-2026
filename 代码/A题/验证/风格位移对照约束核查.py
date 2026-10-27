"""对风格判别中的同代价几何对照核查既有响应模型，不挑选新候选。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256


def main():
    base = ROOT/'结果/A题/03_生成迁移'
    prior, local = base/'连续Ridge约束_v2', base/'跨结构局部约束_v1'
    out = base/'风格位移对照约束_v1'
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    xp = ROOT/'赛题/A题/附件/1.csv'
    cp = ROOT/'代码/A题/配置/第三问原量表与迁移.json'
    x = pd.read_csv(xp, dtype={'beer': str}).set_index('beer')
    cfg = json.loads(cp.read_text(encoding='utf8'))
    a, b = np.load(prior/'候选与预测.npz'), np.load(local/'候选.npz')
    fs, targets = a['features'].tolist(), a['targets'].tolist()
    locks = [fs.index(f) for f in cfg['defect_fields']+cfg['frozen_derived_fields']]
    defects = ['dms', 'X4vg', 'diacetyl', 't2n', 'stale_hops']
    dp = [targets.index(t) for t in defects]
    ar = pd.read_csv(prior/'逐源对照.csv', dtype={'source_beer': str}).query("method=='continuous_ridge' and scope=='heldout'")
    br = pd.read_csv(local/'逐源对照.csv', dtype={'beer': str}).query("scope=='heldout'")
    paths = [Path(__file__), xp, cp, prior/'候选与预测.npz', local/'候选.npz', prior/'逐源对照.csv', local/'逐源对照.csv',
        base/'风格判别与改动谱_v1/逐源风格判别.csv']
    rows, geometry = [], []
    with threadpool_limits(limits=1):
        for run, rr in ar.groupby('run'):
            packpath = base/'原量表与迁移_v1/折内模型'/f'{run}.joblib'
            paths.append(packpath)
            pack = joblib.load(packpath)
            g = pack['generator']
            train = x.loc[pack['train_beer']]
            tt = train[train.tasting_category_fine.isin(['Pils/Lager', 'Tripel'])]
            U = g['scaler'].transform(g['imputer'].transform(tt[fs].to_numpy(float)))
            direction = U[tt.tasting_category_fine.eq('Tripel')].mean(axis=0)-U[tt.tasting_category_fine.eq('Pils/Lager')].mean(axis=0)
            direction[locks] = 0
            specs = [('PLS10', prior/'模型', 'PLS10_constraint'), ('Ridge1000', prior/'模型', 'Ridge1000_in_range'),
                ('PLS8', prior/'模型', 'PLS8_diagnostic'), ('ExtraTrees', prior/'模型', 'ExtraTrees_diagnostic'),
                ('PLS6', local, 'PLS6'), ('RandomForest', local, 'RandomForest')]
            models = {}
            for name, folder, suffix in specs:
                path = folder/f'{run}_{suffix}.joblib'
                paths.append(path)
                models[name] = joblib.load(path)
            for r in rr.itertuples():
                match = br[br.run.eq(run) & br.beer.eq(r.source_beer)].iloc[0]
                origin, main = a['origins'][r.row], a['spectra'][r.row]
                u0 = g['scaler'].transform(origin[None])[0]
                delta = g['scaler'].transform(main[None])[0]-u0
                center = g['scaler'].inverse_transform((u0+direction*np.linalg.norm(delta)/np.linalg.norm(direction))[None])[0]
                center[locks] = origin[locks]
                variants = dict(source=origin, continuous=main, local_tree=b['spectra'][int(match.row)], center_same_cost=center)
                P, inv = g['pca'].components_, np.linalg.inv(g['covariance'])
                z0 = P@(u0-g['pca'].mean_)-g['centers']['Tripel']
                D0 = z0@inv@z0/len(z0)
                for version, candidate in variants.items():
                    u = g['scaler'].transform(candidate[None])[0]
                    z = P@(u-g['pca'].mean_)-g['centers']['Tripel']
                    geometry.append(dict(run=run, beer=r.source_beer, version=version,
                        center_reduction=float(1-(z@inv@z/len(z))/D0)))
                    for name, model in models.items():
                        prediction = np.clip(model.predict(np.array([origin, candidate])), 0, 6)[:, dp]
                        for j, defect in enumerate(defects):
                            change = float(prediction[1, j]-prediction[0, j])
                            rows.append(dict(run=run, beer=r.source_beer, version=version, model=name, defect=defect,
                                change=change, nonincrease=change <= 1e-7))
    frame = pd.DataFrame(rows)
    assert len(frame) == 2640
    joint = frame.groupby(['version', 'model', 'run', 'beer']).nonincrease.all().reset_index()
    summary = joint.groupby(['version', 'model']).nonincrease.agg(['size', 'sum']).reset_index()
    for name, table in [('逐项响应.csv', frame), ('逐源五项联合.csv', joint),
                        ('模型联合汇总.csv', summary), ('中心接近.csv', pd.DataFrame(geometry))]:
        write_csv(table, out/name)
    # 直接复现旧主/对照诊断，核查模型和候选行没有混用。
    indexed = summary.set_index(['version', 'model'])
    assert indexed.loc[('continuous', 'PLS10'), 'sum'] == 22
    assert indexed.loc[('continuous', 'PLS8'), 'sum'] == 5
    assert indexed.loc[('continuous', 'ExtraTrees'), 'sum'] == 1
    assert indexed.loc[('local_tree', 'PLS6'), 'sum'] == 1
    assert indexed.loc[('local_tree', 'RandomForest'), 'sum'] == 0
    dump_json(out/'核查.json', dict(passed=True, all_2640_predictions_recomputed=True,
        models_refitted=False, candidates_reselected=False, tolerance=1e-7,
        same_cost_control_not_continuously_certified=True, physical_validation=False,
        inputs={p.relative_to(ROOT).as_posix(): sha256(p) for p in paths},
        artifacts={p.name: sha256(p) for p in out.iterdir() if p.is_file()}))
    print(summary.to_string(index=False))
    print(pd.DataFrame(geometry).groupby('version').center_reduction.mean().to_string())


if __name__ == '__main__':
    main()
