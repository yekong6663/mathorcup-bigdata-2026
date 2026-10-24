"""补算1000次集合Jaccard；输出清楚标注版本的最新逐候选交付视图。"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import json
import math
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from 数据处理.准备数据 import ROOT, sha256, write_csv, dump_json


def exact_pairwise_jaccard(triplets):
    """用一元/二元/三元组合计数恢复两集合交集大小分布，避免成对巨矩阵。"""
    rows = [tuple(sorted(map(int, row))) for row in triplets]
    if len(rows) < 2 or any(len(t) != 3 or len(set(t)) != 3 for t in rows):
        raise ValueError('每次必须恰有3个不同候选，且至少2次重采样')
    counts = []
    for size in [1, 2, 3]:
        counter = Counter(c for row in rows for c in combinations(row, size))
        counts.append(sum(math.comb(n, 2) for n in counter.values()))
    n3 = counts[2]
    n2 = counts[1]-3*n3
    n1 = counts[0]-2*n2-3*n3
    total = math.comb(len(rows), 2)
    n0 = total-n1-n2-n3
    assert min(n0, n1, n2, n3) >= 0
    return (n1/5+n2/2+n3)/total, [n0, n1, n2, n3]


def main():
    base = ROOT/'结果/A题/02_化合物风味分析/关联_v1'
    deep = ROOT/'结果/A题/02_化合物风味分析/稳定性深化_v1'
    out = ROOT/'结果/A题/02_化合物风味分析/审查统一_v1'
    if (out/'运行记录.json').exists():
        raise FileExistsError('统一视图版本已完成，不覆盖')
    sources = [deep/'运行记录.json', deep/'千次重采样记录.npz', deep/'逐维Top3千次复审.csv',
               base/'逐维集合稳定性.csv', base/'相关组置换诊断.csv', base/'训练折置换组定义.csv']
    manifest = json.loads(sources[0].read_text(encoding='utf-8'))
    features, targets = manifest['features'], manifest['targets']
    samples = np.load(sources[1])['top3_indices']
    cards = pd.read_csv(sources[2])
    old = pd.read_csv(sources[3]).set_index('target')
    stable_rows = []
    for k, target in enumerate(targets):
        ranked = cards[cards.target.eq(target)].sort_values('rank')
        reference = {features.index(f) for f in ranked.feature}
        ref_j = np.mean([len(set(row)&reference)/len(set(row)|reference) for row in samples[:, k]])
        pair_j, hist = exact_pairwise_jaccard(samples[:, k])
        initial_j, _ = exact_pairwise_jaccard(samples[:200, k])
        assert abs(initial_j-old.loc[target, 'bootstrap_pairwise_jaccard']) < 1e-12
        stable_rows.append({'target': target, 'bootstrap_samples': len(samples),
                            'bootstrap_reference_jaccard_1000': ref_j, 'bootstrap_pairwise_jaccard_1000': pair_j,
                            'bootstrap_reference_jaccard_200': old.loc[target, 'bootstrap_reference_jaccard'],
                            'bootstrap_pairwise_jaccard_200': old.loc[target, 'bootstrap_pairwise_jaccard'],
                            'ridge_pls_jaccard': old.loc[target, 'ridge_pls_jaccard'],
                            **{f'pairs_intersection_{i}': hist[i] for i in range(4)}})
    stability = pd.DataFrame(stable_rows)
    view = cards.rename(columns={
        'bootstrap_top3_frequency': 'frequency_200',
        'bootstrap_sign_consistency': 'sign_consistency_200',
        'bootstrap_median_abs_coefficient': 'median_abs_coefficient_200',
        'bootstrap_reference_jaccard': 'bootstrap_reference_jaccard_200',
        'bootstrap_pairwise_jaccard': 'bootstrap_pairwise_jaccard_200',
        'statistical_evidence': 'evidence_200'})
    view = view.merge(stability[['target', 'bootstrap_reference_jaccard_1000', 'bootstrap_pairwise_jaccard_1000']], on='target', validate='many_to_one')
    view['reference_model'] = '稳健_v2（未切换保守预测）'
    view['bootstrap_scope'] = '固定家族及超参数；每次重新拟合预处理'
    view['coefficient_coordinate'] = '填补/截断/缩放后输入；非每mg/L效应'
    view['chemical_causality'] = 'not_established_by_prediction_or_stability'
    # 每条候选关联训练折联合置换结果；不与全样本描述组混为同一个组。
    definitions = pd.read_csv(sources[5])
    joint = pd.read_csv(sources[4]).set_index(['group_id', 'target'])
    group_rows = []
    for row in view.itertuples():
        for group in definitions.itertuples():
            members = json.loads(group.features)
            if row.feature in members:
                group_rows.append({'target': row.target, 'feature': row.feature, 'rank': row.rank,
                                   'repeat': group.repeat, 'outer_fold': group.outer_fold,
                                   'group_id': group.group_id, 'n_features': group.n_features,
                                   'members': group.features,
                                   'joint_permutation_mae_increase': joint.loc[(group.group_id, row.target), 'mae_increase'],
                                   'meaning': '整个训练折相关组的共同贡献，不分摊为某单体贡献'})
    out.mkdir(parents=True, exist_ok=True)
    write_csv(stability, out/'逐维集合稳定性_明确次数.csv')
    write_csv(view, out/'逐维Top3_当前统一交付.csv')
    write_csv(pd.DataFrame(group_rows), out/'候选与训练折联合置换对应.csv')
    summary = {'targets': len(stability), 'candidate_rows': len(view), 'bootstrap_samples': 1000,
               'mean_reference_jaccard_1000': float(stability.bootstrap_reference_jaccard_1000.mean()),
               'mean_pairwise_jaccard_1000': float(stability.bootstrap_pairwise_jaccard_1000.mean()),
               'maximum_pairwise_change_vs_200': float((stability.bootstrap_pairwise_jaccard_1000-stability.bootstrap_pairwise_jaccard_200).abs().max()),
               'training_group_link_rows': len(group_rows), 'reference_top3_changed': False}
    dump_json(out/'运行记录.json', {'summary': summary, 'source_hashes': {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources},
                                   'code_sha256': sha256(Path(__file__)),
                                   'artifacts': {p.name: sha256(p) for p in out.iterdir() if p.is_file()}})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
