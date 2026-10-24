"""独立检查最新交付口径，并从模型重算缺失压力、单变量及组联合置换损失。"""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from 数据处理.准备数据 import ROOT, sha256, dump_json
from 图解释.关键因素 import spec_from_row
from 评分预测.基线流程 import make_model


def main():
    q1 = ROOT/'结果/A题/01_感官评分/稳健_v2'
    q2 = ROOT/'结果/A题/02_化合物风味分析/关联_v1'
    deep = ROOT/'结果/A题/02_化合物风味分析/稳定性深化_v1'
    unified = ROOT/'结果/A题/02_化合物风味分析/审查统一_v1'
    manifest = json.loads((unified/'运行记录.json').read_text(encoding='utf-8'))
    for rel, digest in manifest['source_hashes'].items():
        assert sha256(ROOT/rel) == digest, rel
    for rel, digest in manifest['artifacts'].items():
        assert sha256(unified/rel) == digest, rel
    model = joblib.load(q1/'感官预测模型.joblib')
    features, targets = model['features'], model['targets']
    tops = np.load(deep/'千次重采样记录.npz')['top3_indices']
    current = pd.read_csv(unified/'逐维Top3_当前统一交付.csv')
    previous = pd.read_csv(deep/'逐维Top3千次复审.csv')
    assert current[['target', 'rank', 'feature']].equals(previous[['target', 'rank', 'feature']])
    assert current.evidence_1000.equals(previous.evidence_1000)
    np.testing.assert_allclose(current.frequency_200, previous.bootstrap_top3_frequency)
    np.testing.assert_allclose(current.frequency_1000, previous.frequency_1000)
    assert not {'bootstrap_reference_jaccard', 'bootstrap_pairwise_jaccard', 'statistical_evidence'} & set(current.columns)
    stable = pd.read_csv(unified/'逐维集合稳定性_明确次数.csv').set_index('target')
    for k, target in enumerate(targets):
        # 与生成器的组合计数公式不同：分块直接计算全部499500对集合交集。
        histogram = np.zeros(4, dtype=np.int64)
        for start in range(0, 1000, 100):
            indices = np.arange(start, min(start+100, 1000))
            overlap = (tops[indices, k, :, None, None] == tops[:, k].T[None, None, :, :]).sum(axis=(1, 2))
            mask = indices[:, None] < np.arange(1000)[None, :]
            histogram += np.bincount(overlap[mask], minlength=4)
        assert histogram.sum() == 499500
        row = stable.loc[target]
        np.testing.assert_array_equal(histogram, row[[f'pairs_intersection_{i}' for i in range(4)]].to_numpy(int))
        direct = np.average([0, .2, .5, 1], weights=histogram)
        assert abs(direct-row.bootstrap_pairwise_jaccard_1000) < 1e-12
        ref = {features.index(f) for f in current.loc[current.target.eq(target), 'feature']}
        direct_ref = np.mean([len(set(t)&ref)/len(set(t)|ref) for t in tops[:, k]])
        assert abs(direct_ref-row.bootstrap_reference_jaccard_1000) < 1e-12
    print('50维1000次集合Jaccard独立逐对核验通过。', flush=True)
    x = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer': str}).set_index('beer').sort_index()
    y = pd.read_csv(ROOT/'赛题/A题/附件/4.csv', dtype={'beer': str}).set_index('beer').loc[x.index]
    folds = pd.read_csv(q1/'外层样本划分.csv', dtype={'beer': str})
    choices = pd.read_csv(q1/'外层训练侧选择.csv')
    config = json.loads((q2/'第二问运行记录.json').read_text(encoding='utf-8'))['config']
    pi = np.load(q2/'折外置换数组.npz')
    pi_deltas, pi_keys = pi['deltas'], pi['fold_keys']
    definitions = pd.read_csv(q2/'训练折置换组定义.csv')
    joint = pd.read_csv(q2/'相关组置换诊断.csv').set_index(['group_id', 'target'])
    stress = pd.read_csv(q1/'缺失压力测试.csv')
    primary = np.array([t.startswith(('A_', 'F_')) for t in targets])
    errors = {'individual_permutation': 0., 'joint_permutation': 0., 'missing_stress': 0.}
    group_count = stress_count = 0
    with threadpool_limits(limits=1):
        for f, row in choices.iterrows():
            repeat, fold = int(row['repeat']), int(row.outer_fold)
            np.testing.assert_equal(pi_keys[f], [repeat, fold])
            table = folds[folds.repeat.eq(repeat)]
            valid_ids = table.loc[table.outer_fold.eq(fold), 'beer'].tolist()
            train_ids = sorted(table.loc[table.outer_fold.ne(fold), 'beer'].tolist())
            X, Y = x.loc[valid_ids, features].to_numpy(float), y.loc[valid_ids, targets].to_numpy(float)
            fitted = make_model(spec_from_row(row)).fit(x.loc[train_ids, features].to_numpy(float), y.loc[train_ids, targets].to_numpy(float))
            base = np.abs(fitted.predict(X)-Y).mean(axis=0)
            orders = [np.random.default_rng(config['permutation_seed']+1000*f+r).permutation(len(X)) for r in range(5)]
            for r, order in enumerate(orders):
                for j in range(len(features)):
                    modified = X.copy()
                    modified[:, j] = X[order, j]
                    delta = np.abs(fitted.predict(modified)-Y).mean(axis=0)-base
                    error = float(np.abs(delta-pi_deltas[f, r, j]).max())
                    errors['individual_permutation'] = max(errors['individual_permutation'], error)
                    assert error < 1e-7  # 旧置换数组为float32。
            groups = definitions[definitions.repeat.eq(repeat)&definitions.outer_fold.eq(fold)]
            for group in groups.itertuples():
                indices = [features.index(name) for name in json.loads(group.features)]
                values = []
                for order in orders:
                    modified = X.copy()
                    modified[:, indices] = X[order][:, indices]
                    values.append(np.abs(fitted.predict(modified)-Y).mean(axis=0)-base)
                error = float(np.abs(np.mean(values, axis=0)-joint.loc[group.group_id].loc[targets, 'mae_increase'].to_numpy()).max())
                errors['joint_permutation'] = max(errors['joint_permutation'], error)
                assert error < 1e-9
                group_count += 1
            for s in stress[stress.repeat.eq(repeat)&stress.outer_fold.eq(fold)].itertuples():
                flat_observed = np.flatnonzero(np.isfinite(X))
                chosen = np.random.default_rng(s.mask_seed).choice(flat_observed, size=round(len(flat_observed)*s.rate), replace=False)
                modified = X.copy()
                modified.flat[chosen] = np.nan
                assert len(chosen) == s.masked_observed_cells
                pred = fitted.predict(modified)
                select = primary if s.scope == 'A_F_prefix_30' else np.ones(50, bool)
                error = abs(float(np.abs(pred[:, select]-Y[:, select]).mean())-s.mae)
                errors['missing_stress'] = max(errors['missing_stress'], error)
                assert error < 1e-9 and abs(base[select].mean()-s.original_mae) < 1e-9
                stress_count += 1
            print(f'外层{f+1}/10：单变量、相关组置换及缺失压力复算通过。', flush=True)
    # 检查每条候选与训练折组的链接不遗漏、不串组。
    links = pd.read_csv(unified/'候选与训练折联合置换对应.csv')
    expected = set()
    for card in current.itertuples():
        for group in definitions.itertuples():
            if card.feature in json.loads(group.features):
                expected.add((card.target, card.feature, group.group_id))
    assert expected == set(zip(links.target, links.feature, links.group_id))
    for link in links.itertuples():
        assert abs(link.joint_permutation_mae_increase-joint.loc[(link.group_id, link.target), 'mae_increase']) < 1e-12
    result = {'passed': True, 'jaccard_pairs_per_target': 499500, 'targets_checked': 50,
              'individual_permutation_predictions_checked': 10*5*len(features),
              'joint_group_definitions_checked': group_count, 'missing_stress_records_checked': stress_count,
              'candidate_group_links_checked': len(links), 'max_abs_errors': errors,
              'source_and_new_artifact_hashes_match': True, 'reference_candidates_unchanged': True,
              'code_sha256': sha256(Path(__file__)),
              'meaning': '复算正确性，不是新增独立数据或因果验证'}
    dump_json(ROOT/'结果/A题/00_审查修正/深化交付核验.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
