"""固定协议的三问定向修正；不覆盖既有模型、候选或历史结果。"""
from pathlib import Path
import sys
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, ALIASES, dump_json, write_csv, sha256, git_head, align_samples
from 图解释.关键因素 import coefficient_matrix, top_three
from 评分预测.基线流程 import make_model

CP = ROOT/'代码/A题/配置/三问不足定向修正.json'


def seal(out, inputs, summary):
    dump_json(out/'运行记录.json', dict(summary=summary, git_head=git_head(),
        environment=sys.prefix, config=json.loads(CP.read_text(encoding='utf8')),
        input_sha256={str(p.relative_to(ROOT)): sha256(p) for p in inputs},
        code_sha256=sha256(Path(__file__)), config_sha256=sha256(CP),
        artifacts={p.relative_to(out).as_posix(): sha256(p) for p in out.rglob('*') if p.is_file()}))


def q1(cfg):
    out = ROOT/cfg['q1']['output']
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT/'学习/A题原始数据核验/2026_v4原始品评/Raw sensory data anonymized.csv'
    base = ROOT/'结果/A题/01_感官评分/原始评分来源_v4'
    mp, lp = base/'匿名样本身份映射.csv', base/'真实0至6评分标签长表.csv'
    labels = pd.read_csv(lp, dtype={'beer': str})
    targets = labels.target.drop_duplicates().tolist()
    r = pd.read_csv(source, encoding='cp1252').rename(columns=ALIASES)
    mapping = pd.read_csv(mp, dtype={'raw_beer_name': str, 'beer': str}).set_index('raw_beer_name').beer
    r['beer'] = r.beer_name.astype(str).map(mapping)
    assert r.beer.notna().all() and len(r) == 2197 and len(targets) == 50
    np.testing.assert_equal(r[targets].to_numpy(), np.round(r[targets].to_numpy()))
    rows = []
    for beer, rr in r.groupby('beer', sort=False):
        a = rr[targets].to_numpy(float)
        n, mean = len(rr), a.mean(axis=0)
        groups = list(rr.groupby('taster', sort=False))
        G = len(groups)
        assert G >= 2
        # CR1 cluster sandwich for the observation-weighted intercept/mean.
        scores = np.array([(g[targets].to_numpy()-mean).sum(axis=0) for _, g in groups])
        se = np.sqrt(G/(G-1)*np.square(scores).sum(axis=0)/n**2)
        equal = np.array([g[targets].mean().to_numpy() for _, g in groups])
        hist = np.array([(a == grade).sum(axis=0) for grade in range(7)]).T
        probs = hist/n
        entropy = -(probs*np.log(np.maximum(probs, 1e-300))).sum(axis=1)
        for j, t in enumerate(targets):
            rows.append(dict(beer=beer, target=t, observed_mean=float(mean[j]), records=n,
                raters=G, repeat_extra=n-G, individual_sd=float(a[:, j].std(ddof=1)),
                cluster_se=float(se[j]), equal_rater_mean=float(equal[:, j].mean()),
                equal_rater_se=float(equal[:, j].std(ddof=1)/np.sqrt(G)),
                rating_entropy=float(entropy[j]), individual_mode=int(np.argmax(hist[j])),
                mode_tie_count=int((hist[j] == hist[j].max()).sum()),
                mean_grade_is_any_mode=bool(hist[j, int(np.floor(mean[j]+.5))] == hist[j].max()),
                mean_grade=int(np.floor(mean[j]+.5)),
                **{f'grade_{k}_count': int(hist[j, k]) for k in range(7)}))
    table = pd.DataFrame(rows).merge(labels[['beer', 'target', 'observed_raw_mean_0_6',
        'rating_count', 'rater_count']], on=['beer', 'target'], validate='one_to_one')
    np.testing.assert_allclose(table.observed_mean, table.observed_raw_mean_0_6, atol=1e-12)
    assert table.records.eq(table.rating_count).all() and table.raters.eq(table.rater_count).all()
    assert (table[[f'grade_{k}_count' for k in range(7)]].sum(axis=1) == table.records).all()
    table['grade_disagrees_with_individual_mode'] = table.mean_grade.ne(table.individual_mode)
    write_csv(table, out/'逐酒款目标品评精度.csv')
    prior = ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1'
    ip, ap = prior/'折外索引.csv', prior/'折外预测.npz'
    idx = pd.read_csv(ip, dtype={'beer': str})
    z = np.load(ap)
    tt = z['targets'].tolist()
    prediction, truth = z['prediction'], z['truth']
    assert tt == targets
    view = idx[idx.scenario.eq('clean')].copy()
    longs = []
    for rec in view.itertuples():
        for j, t in enumerate(tt):
            longs.append(dict(beer=rec.beer, target=t, repeat=rec.repeat, model=rec.model,
                prediction=float(prediction[rec.row, j]), truth=float(truth[rec.row, j])))
    oof = pd.DataFrame(longs).merge(table[['beer', 'target', 'cluster_se', 'individual_sd']],
        on=['beer', 'target'], validate='many_to_one')
    oof['absolute_error'] = abs(oof.prediction-oof.truth)
    write_csv(oof, out/'折外误差与品评精度.csv')
    tstats = table.groupby('target').agg(beers=('beer', 'size'),
        mean_individual_sd=('individual_sd', 'mean'), mean_cluster_se=('cluster_se', 'mean'),
        mode_disagreement_rate=('grade_disagrees_with_individual_mode', 'mean')).reset_index()
    write_csv(tstats, out/'逐目标精度摘要.csv')
    summary = dict(label_units=len(table), raw_records=len(r), unique_beers=r.beer.nunique(),
        min_raters=int(table.raters.min()), max_raters=int(table.raters.max()),
        mean_individual_sd=float(table.individual_sd.mean()),
        mean_cluster_se=float(table.cluster_se.mean()), median_cluster_se=float(table.cluster_se.median()),
        p90_cluster_se=float(table.cluster_se.quantile(.9)),
        mean_grade_differs_from_mode=int(table.grade_disagrees_with_individual_mode.sum()),
        mean_grade_is_not_any_mode=int((~table.mean_grade_is_any_mode).sum()),
        mode_ties=int(table.mode_tie_count.gt(1).sum()),
        predictor_changed=False, calibrated_prediction_intervals=False,
        missing_acetaldehyde_targets=2)
    seal(out, [source, mp, lp, ip, ap], summary)
    print('Q1', json.dumps(summary, ensure_ascii=False), flush=True)


def pairwise_jaccard(top):
    # For size-three sets, intersection k gives J=k/(6-k).
    a, b = np.triu_indices(len(top), 1)
    inter = (top[a, :, :, None] == top[b, :, None, :]).sum(axis=(2, 3))
    return (inter/(6-inter)).mean(axis=0)


def q2(cfg):
    c = cfg['q2']
    out = ROOT/c['output']
    out.mkdir(parents=True, exist_ok=False)
    base = ROOT/'结果/A题/02_化合物风味分析/关联_v1'
    bootpath, ep, npth = base/'bootstrap记录.npz', base/'共表达图边.csv', base/'节点身份与化学来源.csv'
    xp, yp = ROOT/'赛题/A题/附件/1.csv', ROOT/'赛题/A题/附件/4.csv'
    x, y = [pd.read_csv(p, dtype={'beer': str, 'beer_id': str}) for p in (xp, yp)]
    x, y = align_samples(x, y, 'beer')
    rp = ROOT/'结果/A题/01_感官评分/稳健_v2/感官预测模型.joblib'
    ref = joblib.load(rp)
    fs, ts = ref['features'], ref['targets']
    assert ref['spec']['alpha'] == c['alpha']
    X, Y = x[fs].to_numpy(float), y[ts].to_numpy(float)
    nodes = pd.read_csv(npth).set_index('feature').loc[fs]
    eligible = nodes.eligible_compound.to_numpy(bool)
    lookup = {f: i for i, f in enumerate(fs)}
    W = np.zeros((len(fs), len(fs)))
    for e in pd.read_csv(ep).itertuples():
        i, j = lookup[e.source], lookup[e.target]
        W[i, j] = W[j, i] = e.rho
    deg = abs(W).sum(axis=1)
    inv = np.divide(1, np.sqrt(deg), out=np.zeros_like(deg), where=deg > 0)
    L = np.diag((deg > 0).astype(float))-inv[:, None]*W*inv[None, :]
    mineig = float(np.linalg.eigvalsh(L).min())
    assert mineig >= -1e-10
    boot = np.load(bootpath)
    draws = boot['sample_indices'][:c['bootstrap_count']]
    stored_coef, stored_top = boot['coefficients'], boot['top3_indices']
    assert len(draws) == c['bootstrap_count']
    top0, top1, losses, fitted, errors = [], [], [], [], []
    for b, indices in enumerate(draws):
        m = make_model(ref['spec']).fit(X[indices], Y[indices])
        p = m[:-1]
        Z = p.transform(X[indices])
        names = m['imputer'].get_feature_names_out(fs)[m['constant_filter'].get_support()]
        rawpos = [(k, lookup[f]) for k, f in enumerate(names) if f in lookup]
        P = np.zeros((Z.shape[1], Z.shape[1]))
        k, f = np.array(rawpos).T
        P[np.ix_(k, k)] = L[np.ix_(f, f)]
        zmean, ymean = Z.mean(axis=0), Y[indices].mean(axis=0)
        Zc, Yc = Z-zmean, Y[indices]-ymean
        G = Zc.T@Zc+c['alpha']*np.eye(Z.shape[1])
        B = solve(G+c['gamma']*P, Zc.T@Yc, assume_a='pos')
        B0 = solve(G, Zc.T@Yc, assume_a='pos')
        np.testing.assert_allclose(B0.T, m['regressor'].coef_, atol=1e-10, rtol=1e-9)
        coef0 = coefficient_matrix(m, fs, len(ts))
        np.testing.assert_allclose(coef0, stored_coef[b], atol=2e-7, rtol=1e-5)
        coef1 = np.zeros_like(coef0)
        coef1[f] = B[k]
        t0, t1 = top_three(coef0, eligible), top_three(coef1, eligible)
        np.testing.assert_array_equal(t0, stored_top[b])
        top0.append(t0)
        top1.append(t1)
        oob = np.setdiff1d(np.arange(len(X)), indices)
        V = p.transform(X[oob])-zmean
        pred0, pred1 = V@B0+ymean, V@B+ymean
        e0, e1 = abs(pred0-Y[oob]), abs(pred1-Y[oob])
        primary = np.array([t.startswith(('A_', 'F_')) for t in ts])
        losses.append(dict(draw=b, oob_beers=len(oob), baseline_mae=float(e0[:, primary].mean()),
            graph_mae=float(e1[:, primary].mean()), primary_cells=int(e0[:, primary].size)))
        errors.append(np.array([e0[:, primary].sum(), e1[:, primary].sum(), e0[:, primary].size]))
        fitted.append(coef1.astype(np.float32))
        if (b+1) % 50 == 0:
            print(f'Q2 paired bootstrap {b+1}/{len(draws)}', flush=True)
    top0, top1 = np.array(top0), np.array(top1)
    j0, j1 = pairwise_jaccard(top0), pairwise_jaccard(top1)
    er = np.array(errors).sum(axis=0)
    ratio, gain = float(er[1]/er[0]), float((j1-j0).mean())
    accept = gain >= c['accept_min_jaccard_gain'] and ratio <= c['accept_max_oob_mae_ratio']
    write_csv(pd.DataFrame(dict(target=ts, baseline_jaccard=j0, graph_jaccard=j1,
        gain=j1-j0)), out/'逐目标稳定性对照.csv')
    write_csv(pd.DataFrame(losses), out/'同索引袋外误差.csv')
    np.savez_compressed(out/'固定对照数组.npz', features=fs, targets=ts, laplacian=L,
        sample_indices=draws, baseline_top3=top0, graph_top3=top1, graph_coefficients=np.array(fitted))
    summary = dict(bootstrap_draws=len(draws), graph_min_eigenvalue=mineig,
        mean_baseline_jaccard=float(j0.mean()), mean_graph_jaccard=float(j1.mean()),
        mean_jaccard_gain=gain, baseline_oob_mae=float(er[0]/er[2]), graph_oob_mae=float(er[1]/er[2]),
        oob_mae_ratio=ratio, acceptance_passed=bool(accept),
        promoted=False, promotion_status='eligible_for_review_not_automatic' if accept else 'rejected_keep_original',
        graph_contains_all_sample_covariates=True, causal_claim=False)
    seal(out, [bootpath, ep, npth, xp, yp, rp], summary)
    print('Q2', json.dumps(summary, ensure_ascii=False), flush=True)


def q3(cfg):
    c = cfg['q3']
    out = ROOT/c['output']
    out.mkdir(parents=True, exist_ok=False)
    (out/'模型').mkdir()
    base = ROOT/'结果/A题/03_生成迁移'
    prev = base/'双耦合与固定面板_v1'
    xp, ip, ap = ROOT/'赛题/A题/附件/1.csv', prev/'逐源对照.csv', prev/'候选与响应.npz'
    x = pd.read_csv(xp, dtype={'beer': str}).set_index('beer')
    assert x.index.is_unique
    idx = pd.read_csv(ip, dtype={'beer': str})
    z = np.load(ap)
    spectra, origins = z['spectra'], z['origins']
    fs = z['features'].tolist()
    classes = sorted(x.tasting_category_fine.unique())
    assert len(classes) == 22 and len(idx) == 88
    ti = classes.index('Tripel')
    realrows, candrows, folds, inputs = [], [], [], [xp, ip, ap]
    realprobs, candprobs, sourceprobs = [], [], []
    for run, rr in idx.groupby('run', sort=True):
        path = base/'原量表与迁移_v1/折内模型'/f'{run}.joblib'
        inputs.append(path)
        pack = joblib.load(path)
        tr, va = list(map(str, pack['train_beer'])), list(map(str, pack['valid_beer']))
        assert not set(tr)&set(va) and set(tr)|set(va) == set(x.index)
        g = pack['generator']
        transform = lambda a: g['scaler'].transform(g['imputer'].transform(a))
        U, V = [transform(x.loc[ids, fs].to_numpy(float)) for ids in (tr, va)]
        yt, yv = [x.loc[ids, 'tasting_category_fine'].to_numpy() for ids in (tr, va)]
        assert set(yt) == set(classes)
        model = LogisticRegression(C=c['C'], class_weight=c['class_weight'], solver='lbfgs',
            max_iter=c['max_iter'], random_state=cfg['seed'], tol=1e-7)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model.fit(U, yt)
        assert model.classes_.tolist() == classes
        rp = model.predict_proba(V)
        realprobs.extend(rp)
        for beer, truth, probs in zip(va, yv, rp):
            realrows.append(dict(run=run, repeat=run.split('f')[0], beer=beer, truth=truth,
                predicted=classes[int(probs.argmax())], tripel_score=float(probs[ti])))
        T = U[yt == 'Tripel']
        dist = cdist(T, T)/np.sqrt(len(fs))
        np.fill_diagonal(dist, np.inf)
        cutoff = float(np.quantile(dist.min(axis=1), c['target_support_quantile']))
        folds.append(dict(run=run, train_beers=len(tr), valid_beers=len(va),
            tripel_train_beers=len(T), target_nn_cutoff=cutoff,
            balanced_accuracy=float(balanced_accuracy_score(yv, model.predict(V))),
            macro_f1=float(f1_score(yv, model.predict(V), labels=classes, average='macro', zero_division=0))))
        joblib.dump(dict(model=model, generator=g, features=fs, train_beer=tr, valid_beer=va,
            target_nn_cutoff=cutoff, role='diagnostic_not_optimization'), out/'模型'/f'{run}.joblib')
        for rec in rr.itertuples():
            assert rec.beer in va
            origin, candidate = origins[rec.row], spectra[rec.row]
            original_imputed = g['imputer'].transform(x.loc[[rec.beer], fs].to_numpy(float))[0]
            np.testing.assert_allclose(origin, original_imputed, rtol=0, atol=1e-12)
            uv = transform(np.array([origin, candidate]))
            ps, pc = model.predict_proba(uv)
            sourceprobs.append(ps)
            candprobs.append(pc)
            other = [i for i in range(len(classes)) if i != ti]
            margin0, margin1 = ps[ti]-ps[other].max(), pc[ti]-pc[other].max()
            nearest = cdist(uv, T).min(axis=1)/np.sqrt(len(fs))
            candrows.append(dict(row=rec.row, run=run, beer=rec.beer, variant=rec.variant,
                source_tripel_score=float(ps[ti]), candidate_tripel_score=float(pc[ti]),
                score_change=float(pc[ti]-ps[ti]), source_margin=float(margin0),
                candidate_margin=float(margin1), margin_change=float(margin1-margin0),
                source_class=classes[int(ps.argmax())], candidate_class=classes[int(pc.argmax())],
                source_target_nn=float(nearest[0]), candidate_target_nn=float(nearest[1]),
                target_nn_cutoff=cutoff, source_in_target_empirical_support=bool(nearest[0] <= cutoff),
                candidate_in_target_empirical_support=bool(nearest[1] <= cutoff),
                target_nn_change=float(nearest[1]-nearest[0])))
        print(f'Q3 {run}: {len(tr)} train, {len(va)} heldout, {len(T)} Tripel', flush=True)
    real, cand = pd.DataFrame(realrows), pd.DataFrame(candrows)
    write_csv(real, out/'真实酒折外多风格判别.csv')
    write_csv(cand, out/'迁移多风格与目标支持核验.csv')
    write_csv(pd.DataFrame(folds), out/'逐折训练与判别质量.csv')
    metrics = []
    for repeat, rr in real.groupby('repeat'):
        assert len(rr) == rr.beer.nunique() == 250
        metrics.append(dict(repeat=repeat, beers=len(rr), classes=22,
            balanced_accuracy=float(balanced_accuracy_score(rr.truth, rr.predicted)),
            macro_f1=float(f1_score(rr.truth, rr.predicted, average='macro', zero_division=0)),
            accuracy=float(rr.truth.eq(rr.predicted).mean()), balanced_chance=1/22))
    write_csv(pd.DataFrame(metrics), out/'重复评价判别质量.csv')
    groups = []
    for variant, rr in cand.groupby('variant'):
        assert len(rr) == 22 and rr.beer.nunique() == 11
        groups.append(dict(variant=variant, units=len(rr), unique_beers=rr.beer.nunique(),
            source_tripel_score=float(rr.source_tripel_score.mean()),
            candidate_tripel_score=float(rr.candidate_tripel_score.mean()),
            improved_tripel_score=int(rr.score_change.gt(0).sum()),
            improved_margin=int(rr.margin_change.gt(0).sum()),
            predicted_tripel=int(rr.candidate_class.eq('Tripel').sum()),
            source_target_support_pass=int(rr.source_in_target_empirical_support.sum()),
            target_support_pass=int(rr.candidate_in_target_empirical_support.sum()),
            entered_target_support=int((~rr.source_in_target_empirical_support & rr.candidate_in_target_empirical_support).sum()),
            target_nn_improved=int(rr.target_nn_change.lt(0).sum()),
            mean_target_nn_change=float(rr.target_nn_change.mean())))
    write_csv(pd.DataFrame(groups), out/'候选特异性汇总.csv')
    main = cand[cand.variant.eq('fixed_six_panel')]
    per_beer = main.groupby('beer').agg(evaluations=('run', 'size'),
        score_increase_both=('score_change', lambda a: bool(a.gt(0).all())),
        margin_increase_both=('margin_change', lambda a: bool(a.gt(0).all())),
        tripel_winner_both=('candidate_class', lambda a: bool(a.eq('Tripel').all())),
        empirical_support_both=('candidate_in_target_empirical_support', 'all')).reset_index()
    per_beer['physical_verified'] = False
    per_beer['status'] = np.where(per_beer.margin_increase_both,
        'relative_style_approach_not_verified_conversion', 'diagnostic_disagreement_not_verified_conversion')
    write_csv(per_beer, out/'11款主候选诊断状态.csv')
    np.savez_compressed(out/'判别数组.npz', classes=classes, real_probabilities=np.array(realprobs),
        candidate_probabilities=np.array(candprobs), source_probabilities=np.array(sourceprobs),
        candidate_rows=cand.row.to_numpy())
    seal(out, inputs, dict(real_evaluations=len(real), unique_real_beers=real.beer.nunique(),
        candidate_units=len(cand), candidates_changed=False, independent_external_validation=False,
        metrics=metrics, candidates=groups))
    print('Q3', json.dumps(groups, ensure_ascii=False), flush=True)


def main():
    assert Path(sys.prefix).resolve() == (ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cfg = json.loads(CP.read_text(encoding='utf8'))
    chosen = sys.argv[1:] or ['q1', 'q2', 'q3']
    with threadpool_limits(limits=1):
        for name in chosen:
            {'q1': q1, 'q2': q2, 'q3': q3}[name](cfg)


if __name__ == '__main__':
    main()
