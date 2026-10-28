"""从原记录、原谱、冻结判别器重算本轮结果；不重用报告汇总函数。"""
from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, ALIASES, sha256, dump_json, align_samples
from 评分预测.基线流程 import make_model


def main():
    cfg = json.loads((ROOT/'代码/A题/配置/三问不足定向修正.json').read_text(encoding='utf8'))
    records = []
    for name in ['q1', 'q2', 'q3']:
        d = ROOT/cfg[name]['output']
        rec = json.loads((d/'运行记录.json').read_text(encoding='utf8'))
        assert rec['code_sha256'] == sha256(ROOT/'代码/A题/验证/三问不足定向修正.py')
        assert rec['config_sha256'] == sha256(ROOT/'代码/A题/配置/三问不足定向修正.json')
        for path, h in rec['input_sha256'].items():
            assert sha256(ROOT/path) == h, path
        for path, h in rec['artifacts'].items():
            assert sha256(d/path) == h, path
        records.append(dict(module=name, inputs_unchanged=True, artifacts_match=True))
    q1 = ROOT/cfg['q1']['output']
    r = pd.read_csv(ROOT/'学习/A题原始数据核验/2026_v4原始品评/Raw sensory data anonymized.csv',
        encoding='cp1252').rename(columns=ALIASES)
    mp = pd.read_csv(ROOT/'结果/A题/01_感官评分/原始评分来源_v4/匿名样本身份映射.csv',
        dtype={'raw_beer_name': str, 'beer': str}).set_index('raw_beer_name').beer
    r['beer'] = r.beer_name.astype(str).map(mp)
    t = pd.read_csv(q1/'逐酒款目标品评精度.csv', dtype={'beer': str})
    se_max_error = 0.0
    # Complete 12500-unit scalar recheck, using grouped sum/sum-of-squares algebra.
    for target, tt in t.groupby('target', sort=False):
        observed = r.groupby('beer')[target].mean()
        cells = r.groupby(['beer', 'taster'])[target].agg(['sum', 'size'])
        cells['deviation_sum'] = cells['sum']-cells['size']*cells.index.get_level_values(0).map(observed)
        squared = cells.deviation_sum.pow(2).groupby('beer').sum()
        G = cells.groupby('beer').size()
        N = r.groupby('beer').size()
        se = np.sqrt(G/(G-1)*squared/N.pow(2))
        tt = tt.set_index('beer')
        np.testing.assert_allclose(observed.loc[tt.index], tt.observed_mean, atol=1e-12)
        hist = pd.crosstab(r.beer, r[target]).reindex(index=tt.index, columns=range(7), fill_value=0)
        np.testing.assert_array_equal(hist.to_numpy(), tt[[f'grade_{j}_count' for j in range(7)]].to_numpy())
        modes = hist.eq(hist.max(axis=1), axis=0).to_numpy()
        grades = np.floor(tt.observed_mean.to_numpy()+.5).astype(int)
        np.testing.assert_array_equal(modes[np.arange(len(tt)), grades], tt.mean_grade_is_any_mode)
        np.testing.assert_allclose(r.groupby('beer')[target].std().loc[tt.index], tt.individual_sd, atol=1e-12)
        delta = abs(se.loc[tt.index].to_numpy()-tt.cluster_se.to_numpy())
        se_max_error = max(se_max_error, float(delta.max()))
    assert se_max_error < 1e-12
    q2 = ROOT/cfg['q2']['output']
    b = np.load(q2/'固定对照数组.npz')
    L, draws = b['laplacian'], b['sample_indices']
    fs, ts = b['features'].tolist(), b['targets'].tolist()
    np.testing.assert_allclose(L, L.T, atol=1e-14)
    assert np.linalg.eigvalsh(L).min() > -1e-10
    tabs = pd.read_csv(q2/'逐目标稳定性对照.csv')
    for key, col in [('baseline_top3', 'baseline_jaccard'), ('graph_top3', 'graph_jaccard')]:
        tops = b[key]
        values = []
        for k in range(len(ts)):
            sets = [set(map(int, row)) for row in tops[:, k]]
            values.append(np.mean([len(a & bb)/len(a | bb) for i, a in enumerate(sets)
                for bb in sets[i+1:]]))
        np.testing.assert_allclose(values, tabs[col], atol=1e-12)
    xp, yp = ROOT/'赛题/A题/附件/1.csv', ROOT/'赛题/A题/附件/4.csv'
    x, y = align_samples(*[pd.read_csv(p, dtype={'beer': str, 'beer_id': str}) for p in [xp, yp]], 'beer')
    X, Y = x[fs].to_numpy(float), y[ts].to_numpy(float)
    ref = joblib.load(ROOT/'结果/A题/01_感官评分/稳健_v2/感官预测模型.joblib')
    lookup = {f: j for j, f in enumerate(fs)}
    for draw in [0, 37, 99, 159, 199]:
        m = make_model(ref['spec']).fit(X[draws[draw]], Y[draws[draw]])
        Z = m[:-1].transform(X[draws[draw]])
        names = m['imputer'].get_feature_names_out(fs)[m['constant_filter'].get_support()]
        loc = [(j, lookup[f]) for j, f in enumerate(names) if f in lookup]
        p, f = np.array(loc).T
        P = np.zeros((len(names), len(names)))
        P[np.ix_(p, p)] = L[np.ix_(f, f)]
        Z -= Z.mean(axis=0)
        yy = Y[draws[draw]]-Y[draws[draw]].mean(axis=0)
        c = cfg['q2']
        matrix = Z.T@Z+c['alpha']*np.eye(len(names))+c['gamma']*P
        B = np.linalg.solve(matrix, Z.T@yy)
        out = np.zeros((len(fs), len(ts)))
        out[f] = B[p]
        np.testing.assert_allclose(out, b['graph_coefficients'][draw], atol=2e-7, rtol=1e-5)
    loss = pd.read_csv(q2/'同索引袋外误差.csv')
    er0 = (loss.baseline_mae*loss.primary_cells).sum()/loss.primary_cells.sum()
    er1 = (loss.graph_mae*loss.primary_cells).sum()/loss.primary_cells.sum()
    rs = json.loads((q2/'运行记录.json').read_text(encoding='utf8'))['summary']
    np.testing.assert_allclose([er0, er1, er1/er0],
        [rs['baseline_oob_mae'], rs['graph_oob_mae'], rs['oob_mae_ratio']], atol=1e-12)
    expected = tabs.gain.mean() >= .02 and er1/er0 <= 1.05
    assert bool(expected) == rs['acceptance_passed'] and rs['promoted'] is False
    q3 = ROOT/cfg['q3']['output']
    base = ROOT/'结果/A题/03_生成迁移/双耦合与固定面板_v1'
    a = np.load(base/'候选与响应.npz')
    spectra, origins = a['spectra'], a['origins']
    idx = pd.read_csv(q3/'迁移多风格与目标支持核验.csv', dtype={'beer': str})
    real = pd.read_csv(q3/'真实酒折外多风格判别.csv', dtype={'beer': str})
    x = x.set_index('beer')
    errors = []
    for run, rr in idx.groupby('run'):
        pack = joblib.load(q3/'模型'/f'{run}.joblib')
        g, model = pack['generator'], pack['model']
        transform = lambda xx: g['scaler'].transform(g['imputer'].transform(xx))
        tr, va = pack['train_beer'], pack['valid_beer']
        assert not set(tr) & set(va)
        assert set(rr.beer) <= set(va)
        tripel = x.loc[tr].query("tasting_category_fine == 'Tripel'")
        T = transform(tripel[fs].to_numpy(float))
        distances = cdist(T, T)/np.sqrt(len(fs))
        np.fill_diagonal(distances, np.inf)
        threshold = np.quantile(distances.min(axis=1), .9)
        np.testing.assert_allclose(threshold, pack['target_nn_cutoff'], atol=1e-12)
        ci = model.classes_.tolist().index('Tripel')
        for rec in rr.itertuples():
            U = transform(np.array([origins[rec.row], spectra[rec.row]]))
            p = model.predict_proba(U)
            errors.extend(abs(p[:, ci]-np.array([rec.source_tripel_score, rec.candidate_tripel_score])))
            dist = np.min(cdist(U, T), axis=1)/np.sqrt(len(fs))
            np.testing.assert_allclose(dist, [rec.source_target_nn, rec.candidate_target_nn], atol=1e-12)
            assert bool(dist[1] <= threshold) == rec.candidate_in_target_empirical_support
        vr = real[real.run.eq(run)].set_index('beer').loc[va]
        pr = model.predict(transform(x.loc[va, fs].to_numpy(float)))
        assert (pr == vr.predicted).all()
    summary = pd.read_csv(q3/'候选特异性汇总.csv').set_index('variant')
    for variant, rr in idx.groupby('variant'):
        ss = summary.loc[variant]
        assert ss.units == 22 and ss.unique_beers == rr.beer.nunique() == 11
        assert ss.predicted_tripel == rr.candidate_class.eq('Tripel').sum()
        assert ss.target_support_pass == rr.candidate_in_target_empirical_support.sum()
    assert max(errors) < 1e-12
    result = dict(status='passed', modules=records, q1_units=len(t), q1_cluster_se_max_error=se_max_error,
        q2_bootstrap_draws=len(draws), q2_graph_solves_independently_checked=5,
        q2_promotion_thresholds_rechecked=True, q3_candidate_units=len(idx),
        q3_score_max_error=float(max(errors)), q3_real_oof_rows=len(real),
        note='numerical_verification_not_external_or_physical_validation')
    for name in ['q1', 'q2', 'q3']:
        dump_json(ROOT/cfg[name]['output']/'独立核验.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
