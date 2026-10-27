"""冻结两版候选后分解五缺陷响应；不拟合、不重选候选或变更验收阈值。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256


def main():
    parent = ROOT / '结果/A题/03_生成迁移'
    prior = parent / '连续Ridge约束_v2'
    new = parent / '跨结构局部约束_v1'
    out = parent / '缺陷分歧诊断_v1'
    out.mkdir(parents=True, exist_ok=True)
    a = np.load(prior / '候选与预测.npz')
    b = np.load(new / '候选.npz')
    frames = [pd.read_csv(prior / '逐源对照.csv', dtype={'source_beer': str}),
              pd.read_csv(new / '逐源对照.csv', dtype={'beer': str})]
    old = frames[0].query("method == 'continuous_ridge' and scope == 'heldout'")
    current = frames[1].query("scope == 'heldout'")
    features = b['features'].tolist()
    targets = b['targets'].tolist()
    defects = ['dms', 'X4vg', 'diacetyl', 't2n', 'stale_hops']
    idx = [targets.index(t) for t in defects]
    x = pd.read_csv(ROOT / '赛题/A题/附件/1.csv', dtype={'beer': str}).set_index('beer')
    ypath = ROOT / '结果/A题/01_感官评分/原始评分来源_v4/真实0至6评分均值宽表.csv'
    y = pd.read_csv(ypath, dtype={'beer': str}).set_index('beer')
    paths = [Path(__file__), prior / '候选与预测.npz', new / '候选.npz',
             prior / '逐源对照.csv', new / '逐源对照.csv', ypath]
    rows, residuals = [], []
    with threadpool_limits(limits=1):
        for run, group in current.groupby('run'):
            packpath = parent / '原量表与迁移_v1/折内模型' / f'{run}.joblib'
            pack = joblib.load(packpath)
            assert not set(pack['train_beer']) & set(pack['valid_beer'])
            paths.append(packpath)
            models = {}
            for name, folder, suffix in [
                ('PLS10', prior / '模型', 'PLS10_constraint'),
                ('Ridge1000', prior / '模型', 'Ridge1000_in_range'),
                ('PLS8', prior / '模型', 'PLS8_diagnostic'),
                ('ExtraTrees', prior / '模型', 'ExtraTrees_diagnostic'),
                ('PLS6', new, 'PLS6'), ('RandomForest', new, 'RandomForest')]:
                path = folder / f'{run}_{suffix}.joblib'
                models[name] = joblib.load(path)
                paths.append(path)
            # 用各模型相同留出集、相同缺陷目标的MAE作尺度参照，不作为容忍阈值。
            xx = x.loc[pack['valid_beer'], features].to_numpy(float)
            yy = y.loc[pack['valid_beer'], targets].to_numpy(float)
            for name, model in models.items():
                pred = np.clip(model.predict(xx), 0, 6)
                for i, beer in enumerate(pack['valid_beer']):
                    for t, j in zip(defects, idx):
                        residuals.append(dict(run=run, beer=str(beer), model=name,
                                              target=t, absolute_error=abs(pred[i, j]-yy[i, j])))
            for r in group.itertuples():
                previous = old[old.run.eq(run) & old.source_beer.eq(r.beer)]
                assert len(previous) == 1
                p = previous.iloc[0]
                origin = b['origins'][r.row]
                np.testing.assert_array_equal(origin, a['origins'][int(p.row)])
                for version, candidate in [('continuous', a['spectra'][int(p.row)]),
                                           ('local_tree', b['spectra'][r.row])]:
                    for name, model in models.items():
                        f0 = np.clip(model.predict(origin[None])[0], 0, 6)
                        steps = np.array([0, .25, .5, .75, 1.])
                        samples = origin + steps[:, None]*(candidate-origin)
                        response = np.clip(model.predict(samples), 0, 6)
                        np.testing.assert_allclose(response[0], f0, atol=1e-12, rtol=0)
                        for step, values in zip(steps, response):
                            for target, j in zip(defects, idx):
                                delta = float(values[j]-f0[j])
                                rows.append(dict(version=version, run=run, beer=r.beer,
                                    model=name, step=float(step), target=target,
                                    source_prediction=float(f0[j]), candidate_prediction=float(values[j]),
                                    change=delta, nonincrease=delta <= 1e-7))
    frame, err = pd.DataFrame(rows), pd.DataFrame(residuals)
    assert len(frame) == 2*22*6*5*5
    assert not frame.duplicated(['version','run','beer','model','step','target']).any()
    endpoint = frame[frame.step.eq(1)]
    summary = endpoint.groupby(['version','model','target']).agg(
        n=('change','size'), nonincrease=('nonincrease','sum'),
        mean_change=('change','mean'), max_increase=('change','max')).reset_index()
    means = err.groupby(['model','target']).absolute_error.mean().rename('heldout_target_mae').reset_index()
    summary = summary.merge(means, on=['model','target'], validate='many_to_one')
    tolerance = []
    for (version, model, step), part in frame.groupby(['version','model','step']):
        mat = part.pivot(index=['run','beer'], columns='target', values='change')
        assert mat.shape == (22,5)
        for limit in [1e-7, 1e-4, 1e-3, .01, .05]:
            tolerance.append(dict(version=version, model=model, step=step,
                diagnostic_tolerance=limit, all_five_nonincrease=int((mat <= limit).all(axis=1).sum())))
    tol = pd.DataFrame(tolerance)
    # 核对新旧已公布通过数，确保候选索引与各模型响应没有错位。
    expected = {'continuous': {'PLS8':5, 'ExtraTrees':1},
                'local_tree': {'PLS8':22, 'ExtraTrees':22, 'PLS6':1, 'RandomForest':0}}
    for version, checks in expected.items():
        for model, count in checks.items():
            row = tol[tol.version.eq(version) & tol.model.eq(model) & tol.step.eq(1)
                      & tol.diagnostic_tolerance.eq(1e-7)]
            assert row.all_five_nonincrease.item() == count
    for df, filename in [(frame,'逐源逐缺陷步长响应.csv'), (summary,'逐缺陷响应及误差尺度.csv'),
                         (err,'真实留出逐缺陷误差.csv'), (tol,'步长与容差诊断.csv')]:
        write_csv(df, out / filename)
    paths.append(ROOT / '赛题/A题/附件/1.csv')
    dump_json(out / '核验.json', dict(passed=True, response_rows=len(frame),
        candidates_reselected=False, models_refitted=False, acceptance_tolerance=1e-7,
        exploratory_not_external_validation=True,
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},
        artifacts={p.name:sha256(p) for p in out.glob('*.csv')}))
    print(summary[summary.target.isin(['X4vg','stale_hops'])].to_string(index=False))
    print(tol[tol.step.eq(1) & tol.model.isin(['PLS8','ExtraTrees','PLS6','RandomForest'])].to_string(index=False))


if __name__ == '__main__':
    main()
