"""冻结模型下的结构化缺失压力及等缺失量随机对照，不改变主模型。"""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from 数据处理.准备数据 import ROOT, dump_json, write_csv, sha256, git_head
from 图解释.身份与图 import components
from 图解释.关键因素 import spec_from_row
from 评分预测.基线流程 import make_model


def main():
    if Path(sys.prefix).resolve() != (ROOT/'代码/.conda/envs/mathorcup2026').resolve():
        raise RuntimeError('必须使用本仓库专属Conda环境')
    cfgpath = ROOT/'代码/A题/配置/第一问结构化缺失审查.json'
    config = json.loads(cfgpath.read_text(encoding='utf-8'))
    ref, out = ROOT/config['reference_dir'], ROOT/config['output_dir']
    if (out/'运行记录.json').exists():
        raise FileExistsError('已完成版本不得覆盖')
    sources = [cfgpath, ref/'感官预测模型.joblib', ref/'外层样本划分.csv', ref/'外层训练侧选择.csv',
               ref/'各模型折外预测宽表.csv', ref/'逐维验证.csv', ROOT/'赛题/A题/附件/1.csv', ROOT/'赛题/A题/附件/4.csv']
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources}
    reference = joblib.load(sources[1])
    features, targets = reference['features'], reference['targets']
    x = pd.read_csv(sources[-2], dtype={'beer': str}).set_index('beer').sort_index()
    y = pd.read_csv(sources[-1], dtype={'beer': str}).set_index('beer').loc[x.index]
    folds = pd.read_csv(sources[2], dtype={'beer': str})
    choices = pd.read_csv(sources[3])
    previous = pd.read_csv(sources[4], dtype={'beer': str})
    meta = pd.read_csv(sources[5]).set_index('target').loc[targets]
    scopes = {'A_F_30': meta.primary_scope.to_numpy(bool),
              'Aroma_Taste_45': meta.category.isin(['Aroma', 'Taste']).to_numpy(), 'all_50': np.ones(50, bool)}
    archive, records, definitions = {}, [], []
    with threadpool_limits(limits=1):
        for f, row in choices.iterrows():
            repeat, fold = int(row['repeat']), int(row.outer_fold)
            tag = f'r{repeat}_f{fold}'
            table = folds[folds.repeat.eq(repeat)]
            train = sorted(table.loc[table.outer_fold.ne(fold), 'beer'])
            valid = table.loc[table.outer_fold.eq(fold), 'beer'].tolist()
            trainX, trainY = x.loc[train, features].to_numpy(float), y.loc[train, targets].to_numpy(float)
            X, Y = x.loc[valid, features].to_numpy(float), y.loc[valid, targets].to_numpy(float)
            model = make_model(spec_from_row(row)).fit(trainX, trainY)
            base = np.asarray(model.predict(X))
            old = previous[previous.model.eq('selected')&previous.repeat.eq(repeat)].set_index('beer').loc[valid, targets].to_numpy()
            np.testing.assert_allclose(base, old, rtol=1e-9, atol=1e-10)
            med = np.broadcast_to(np.median(trainY, axis=0), Y.shape)
            correlation = x.loc[train, features].corr(method='spearman').fillna(0).to_numpy()
            _, groups = components(correlation, config['group_threshold'])
            group = min(groups, key=lambda g: (-len(g), tuple(g)))
            cutoff = np.nanquantile(trainX, config['low_value_quantile'], axis=0)
            group_mask = np.zeros_like(X, dtype=bool)
            group_mask[:, group] = np.isfinite(X[:, group])
            low_mask = np.isfinite(X)&(X < cutoff)
            cases = [('reference', 0, np.zeros_like(X, dtype=bool), base),
                     ('median', 0, np.zeros_like(X, dtype=bool), med)]
            for s, (name, mask) in enumerate([('group', group_mask), ('low', low_mask)]):
                cases.append((name, 0, mask, None))
                for r in range(1, config['matched_random_repeats']+1):
                    rng = np.random.default_rng(config['seed']+1000*f+100*s+r)
                    indices = rng.choice(np.flatnonzero(np.isfinite(X)), size=int(mask.sum()), replace=False)
                    random_mask = np.zeros_like(X, dtype=bool)
                    random_mask.flat[indices] = True
                    cases.append((name+'_random', r, random_mask, None))
            archive[tag+'_beer'] = np.asarray(valid, dtype=str)
            archive[tag+'_cutoff'] = cutoff
            archive[tag+'_group_indices'] = np.asarray(group, dtype=np.int16)
            definitions.append({'repeat': repeat, 'outer_fold': fold, 'group_size': len(group),
                                'group_features': json.dumps([features[j] for j in group], ensure_ascii=False),
                                'selection': 'training_only_largest_component; ties_feature_order'})
            for name, r, mask, pred in cases:
                assert not (mask & ~np.isfinite(X)).any()
                modified = X.copy()
                modified[mask] = np.nan
                if pred is None:
                    pred = np.asarray(model.predict(modified))
                archive[f'{tag}_{name}_{r}_mask'] = mask
                archive[f'{tag}_{name}_{r}_pred'] = pred
                for scope, select in scopes.items():
                    records.append({'repeat': repeat, 'outer_fold': fold, 'scenario': name, 'random_repeat': r,
                                    'scope': scope, 'n_beers': len(valid), 'new_missing_cells': int(mask.sum()),
                                    'new_missing_fraction_of_observed': float(mask.sum()/np.isfinite(X).sum()),
                                    'mae': float(np.abs(pred[:, select]-Y[:, select]).mean()),
                                    'rmse_macro': float(np.sqrt(np.square(pred[:, select]-Y[:, select]).mean(axis=0)).mean())})
            print(f'结构化缺失对照{f+1}/10完成；最大相关组{len(group)}列。', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    write_csv(frame, out/'逐折压力与等量对照.csv')
    write_csv(pd.DataFrame(definitions), out/'训练侧相关组选择.csv')
    np.savez_compressed(out/'遮蔽与预测记录.npz', **archive)
    summary_rows = []
    for scope in scopes:
        for name in ['reference', 'median', 'group', 'group_random', 'low', 'low_random']:
            rows = frame[frame.scope.eq(scope)&frame.scenario.eq(name)]
            summary_rows.append({'scope': scope, 'scenario': name,
                                 'mae': float(np.average(rows.mae, weights=rows.n_beers)),
                                 'mean_new_missing_fraction': float(rows.new_missing_fraction_of_observed.mean())})
    summary = pd.DataFrame(summary_rows)
    write_csv(summary, out/'范围汇总.csv')
    differences = []
    for scope in scopes:
        for name in ['group', 'low']:
            rows = frame[frame.scope.eq(scope)]
            structured = rows[rows.scenario.eq(name)].set_index(['repeat', 'outer_fold'])
            random = rows[rows.scenario.eq(name+'_random')].groupby(['repeat', 'outer_fold']).mae.mean()
            delta = structured.mae-random
            for (repeat, fold), value in delta.items():
                differences.append({'scope': scope, 'scenario': name, 'repeat': repeat, 'outer_fold': fold,
                                    'mae_difference_vs_matched_random': value,
                                    'positive_means_structured_worse': True})
    write_csv(pd.DataFrame(differences), out/'逐折结构效应.csv')
    dump_json(out/'运行记录.json', {'config': config, 'git_head': git_head(), 'features': features, 'targets': targets,
                                   'source_hashes': hashes, 'fold_models': 10, 'n_independent_beers': 250,
                                   'code_sha256': sha256(Path(__file__)),
                                   'artifacts': {p.name: sha256(p) for p in out.iterdir() if p.is_file()}})
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
