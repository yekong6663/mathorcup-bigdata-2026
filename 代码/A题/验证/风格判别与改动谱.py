"""冻结第三问候选的风格判别和改动谱诊断；不重新优化迁移候选。"""
from pathlib import Path
import sys
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256, git_head
from 生成迁移.有界生成对照 import support_scores


def fit_judge(X, y, C, cfg):
    model = LogisticRegression(C=C, class_weight=cfg['class_weight'],
        solver=cfg['solver'], max_iter=cfg['max_iter'], tol=cfg['tol'])
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(X, y)
    return model


def main():
    assert Path(sys.prefix).resolve() == (ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cp = ROOT/'代码/A题/配置/第三问风格与改动谱.json'
    cfg = json.loads(cp.read_text(encoding='utf8'))
    out = ROOT/cfg['output_dir']
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    (out/'模型').mkdir()
    base = ROOT/'结果/A题/03_生成迁移'
    prior, local = base/'连续Ridge约束_v2', base/'跨结构局部约束_v1'
    xp = ROOT/'赛题/A题/附件/1.csv'
    ocp = ROOT/'代码/A题/配置/第三问原量表与迁移.json'
    oc = json.loads(ocp.read_text(encoding='utf8'))
    x = pd.read_csv(xp, dtype={'beer': str}).set_index('beer', verify_integrity=True)
    a, b = np.load(prior/'候选与预测.npz'), np.load(local/'候选.npz')
    fs = a['features'].tolist()
    assert fs == b['features'].tolist() and len(fs) == 231
    locked = np.array([f in oc['defect_fields']+oc['frozen_derived_fields'] for f in fs])
    assert locked.sum() == 9
    mainrows = pd.read_csv(prior/'逐源对照.csv', dtype={'source_beer': str}).query(
        "method == 'continuous_ridge' and scope == 'heldout'")
    localrows = pd.read_csv(local/'逐源对照.csv', dtype={'beer': str}).query("scope == 'heldout'")
    assert len(mainrows) == len(localrows) == 22
    binary = x[x.tasting_category_fine.isin(['Pils/Lager', 'Tripel'])]
    ids = binary.index.tolist()
    labels = binary.tasting_category_fine.eq('Tripel').astype(int)
    assert len(ids) == 39 and labels.sum() == 28
    paths = [Path(__file__), cp, ocp, xp, prior/'候选与预测.npz', local/'候选.npz',
             prior/'逐源对照.csv', local/'逐源对照.csv']
    paths += [base/'原量表与迁移_v1/折内模型'/f'{r}.joblib' for r in sorted(mainrows.run.unique())]
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}
    realrows, candidate_rows, changes, fieldrows, fold_data = [], [], [], [], []
    with threadpool_limits(limits=1):
        for run, rr in mainrows.groupby('run'):
            pack = joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib')
            tr, va = pack['train_beer'], pack['valid_beer']
            assert not set(tr) & set(va)
            train = x.loc[tr]
            train = train[train.tasting_category_fine.isin(['Pils/Lager', 'Tripel'])]
            valid = x.loc[va]
            valid = valid[valid.tasting_category_fine.isin(['Pils/Lager', 'Tripel'])]
            g = pack['generator']
            transform = lambda xx: g['scaler'].transform(g['imputer'].transform(xx))
            U = transform(train[fs].to_numpy(float))
            V = transform(valid[fs].to_numpy(float))
            yt = labels.loc[train.index].to_numpy()
            fold_data.append((run, train.index.tolist(), valid.index.tolist(), U, V))
            direction = U[yt == 1].mean(axis=0)-U[yt == 0].mean(axis=0)
            direction[locked] = 0
            assert np.linalg.norm(direction) > 0
            print(f'{run}: 判别器与冻结候选', flush=True)
            models = {}
            for C in cfg['sensitivity_C']:
                model = fit_judge(U, yt, C, cfg)
                models[C] = model
                joblib.dump(dict(model=model, imputer=g['imputer'], scaler=g['scaler'],
                    features=fs, train_beer=train.index.tolist(), valid_beer=valid.index.tolist()),
                    out/'模型'/f'{run}_C{C:g}.joblib')
                scores = model.predict_proba(V)[:, 1]
                for beer, score in zip(valid.index, scores):
                    realrows.append(dict(run=run, repeat=run.split('f')[0], C=C, beer=beer,
                        style=x.loc[beer, 'tasting_category_fine'], truth=int(labels.loc[beer]), score=float(score)))
            for r in rr.itertuples():
                lm = localrows[localrows.run.eq(run) & localrows.beer.eq(r.source_beer)]
                assert len(lm) == 1
                lrow = int(lm.iloc[0]['row'])
                origin, main = a['origins'][r.row], a['spectra'][r.row]
                np.testing.assert_array_equal(origin, b['origins'][lrow])
                np.testing.assert_allclose(origin, g['imputer'].transform(x.loc[[r.source_beer], fs].to_numpy(float))[0], atol=1e-12, rtol=0)
                loc = b['spectra'][lrow]
                u0 = transform(origin[None])[0]
                delta = transform(main[None])[0]-u0
                center_u = u0+direction*np.linalg.norm(delta)/np.linalg.norm(direction)
                center = g['scaler'].inverse_transform(center_u[None])[0]
                center[locked] = origin[locked]
                variants = dict(source=origin, continuous=main, local_tree=loc, center_same_cost=center)
                for version, spectrum in variants.items():
                    u = transform(spectrum[None])[0]
                    du = u-u0
                    np.testing.assert_array_equal(spectrum[locked], origin[locked])
                    cost = float(np.mean(du**2))
                    if version == 'center_same_cost':
                        np.testing.assert_allclose(cost, np.mean(delta**2), atol=1e-12, rtol=0)
                    support = float(support_scores(pack['detector'], spectrum[None])[0])
                    for C, model in models.items():
                        score0, score = model.predict_proba(np.array([u0, u]))[:, 1]
                        logit0, logit = model.decision_function(np.array([u0, u]))
                        candidate_rows.append(dict(run=run, beer=r.source_beer, version=version, C=C,
                            source_score=float(score0), score=float(score), score_change=float(score-score0),
                            logit_change=float(logit-logit0), cost=cost, support_score=support,
                            support_pass=support <= pack['detector']['threshold']))
                    if version in ['continuous', 'local_tree']:
                        sq = du**2
                        part = dict(run=run, beer=r.source_beer, version=version, cost=cost,
                            locked_max_abs_change=float(abs(spectrum[locked]-origin[locked]).max()),
                            free_abs_median=float(np.median(abs(du[~locked]))),
                            free_abs_p90=float(np.quantile(abs(du[~locked]), .9)),
                            free_abs_max=float(abs(du[~locked]).max()),
                            top10_energy_share=float(np.sort(sq)[-10:].sum()/sq.sum()))
                        for cutoff in cfg['coordinate_change_cutoffs']:
                            part[f'changed_gt_{cutoff:g}'] = int((abs(du) > cutoff).sum())
                        changes.append(part)
                        for f, before, after, d, energy, lock in zip(fs, origin, spectrum, du, sq/sq.sum(), locked):
                            fieldrows.append(dict(run=run, beer=r.source_beer, version=version, feature=f,
                                source_coordinate=float(before), candidate_coordinate=float(after),
                                standardized_change=float(d), energy_share=float(energy), locked=bool(lock)))
        real = pd.DataFrame(realrows)
        # 每轮每酒仅一次留出预测；两轮为同一批39款酒。
        assert real.groupby(['C', 'beer']).size().eq(2).all()
        assert real.groupby(['C', 'run', 'beer']).size().eq(1).all()
        quality = []
        for (C, repeat), part in real.groupby(['C', 'repeat']):
            assert len(part) == 39
            quality.append(dict(C=C, aggregation=repeat, n=39,
                auc=float(roc_auc_score(part.truth, part.score)),
                balanced_accuracy=float(balanced_accuracy_score(part.truth, part.score >= .5))))
        for C, part in real.groupby('C'):
            agg = part.groupby('beer').agg(truth=('truth', 'first'), score=('score', 'mean'))
            quality.append(dict(C=C, aggregation='beer_mean_two_repeats', n=39,
                auc=float(roc_auc_score(agg.truth, agg.score)),
                balanced_accuracy=float(balanced_accuracy_score(agg.truth, agg.score >= .5))))
        rng = np.random.default_rng(cfg['seed'])
        permutations = []
        for k in range(cfg['permutations']):
            perm = pd.Series(rng.permutation(labels.to_numpy()), index=ids)
            predictions = []
            for run, ti, vi, U, V in fold_data:
                assert perm.loc[ti].nunique() == 2
                model = fit_judge(U, perm.loc[ti].to_numpy(), cfg['primary_C'], cfg)
                predictions.extend(dict(beer=beer, score=float(score)) for beer, score in
                    zip(vi, model.predict_proba(V)[:, 1]))
            agg = pd.DataFrame(predictions).groupby('beer').score.mean()
            permutations.append(dict(permutation=k, auc=float(roc_auc_score(perm.loc[agg.index], agg))))
            if (k+1) % 40 == 0:
                print(f'随机标签基线 {k+1}/{cfg["permutations"]}', flush=True)
    candidates = pd.DataFrame(candidate_rows)
    summary = candidates.groupby(['C', 'version']).agg(
        evaluation_units=('score', 'size'), unique_beers=('beer', 'nunique'),
        source_score_mean=('source_score', 'mean'), score_mean=('score', 'mean'),
        score_change_mean=('score_change', 'mean'), logit_change_mean=('logit_change', 'mean'),
        improved=('score_change', lambda v: int((v > 1e-12).sum())),
        support_pass=('support_pass', 'sum'), cost_mean=('cost', 'mean')).reset_index()
    field = pd.DataFrame(fieldrows)
    field_summary = field.groupby(['version', 'feature']).agg(
        mean_change=('standardized_change', 'mean'), mean_abs_change=('standardized_change', lambda v: abs(v).mean()),
        mean_energy_share=('energy_share', 'mean'), locked=('locked', 'first')).reset_index()
    field_summary = field_summary.sort_values(['version', 'mean_energy_share'], ascending=[True, False])
    tables = {'真实风格留出预测.csv': real, '真实风格判别质量.csv': pd.DataFrame(quality),
        '随机标签AUC基线.csv': pd.DataFrame(permutations), '逐源风格判别.csv': candidates,
        '风格判别汇总.csv': summary, '逐源改动谱摘要.csv': pd.DataFrame(changes),
        '逐字段改动明细.csv': field, '逐字段改动汇总.csv': field_summary}
    for name, frame in tables.items():
        write_csv(frame, out/name)
    assert hashes == {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}
    dump_json(out/'运行记录.json', dict(passed=True, config=cfg, inputs=hashes,
        git_head_at_run=git_head(), candidate_optimization=False, q1_q2_modified=False,
        physical_ledger_changed=False, external_validation=False, calibrated_probability=False,
        permutation_is_descriptive_not_exact_p_value=True,
        artifacts={p.relative_to(out).as_posix(): sha256(p) for p in out.rglob('*') if p.is_file()}))
    print(pd.DataFrame(quality).to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
