"""原始整数评分、匿名身份匹配与聚合。不得按两个数据集的编号直接连接。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, write_csv, dump_json, ALIASES

SOURCE = ROOT / '学习/A题原始数据核验/2026_v4原始品评'
OUT = ROOT / '结果/A题/01_感官评分/原始评分来源_v4'


def main():
    assert Path(sys.prefix).resolve() == (ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    if OUT.exists():
        raise FileExistsError('来源审计不覆盖')
    raw_path = SOURCE/'Raw sensory data anonymized.csv'
    rec = json.loads((SOURCE/'来源记录.json').read_text(encoding='utf-8'))
    assert sha256(raw_path) == rec['sha256']
    r = pd.read_csv(raw_path, encoding='cp1252').rename(columns=ALIASES)
    y_path = ROOT/'赛题/A题/附件/4.csv'
    y = pd.read_csv(y_path, dtype={'beer': str, 'beer_id': str})
    targets = y.columns[3:].tolist()
    assert len(r) == 2197 and r.beer_name.nunique() == len(y) == 250
    assert not r.duplicated(['date', 'Beer', 'taster']).any()
    values = r[targets].to_numpy(float)
    assert np.isfinite(values).all() and np.equal(values, np.floor(values)).all()
    assert (values >= 0).all() and (values <= 6).all()
    grouped = r.groupby('taster')[targets]
    mu, sd = grouped.mean(), grouped.std(ddof=1)
    # 只用不存在常量品评者的维度建立身份指纹，避免为匹配而猜填零方差规则。
    anchors = sd.columns[sd.gt(0).all()].tolist()
    assert len(anchors) == 38
    z = (r[targets] - grouped.transform('mean')) / grouped.transform('std', ddof=1)
    zg = z.assign(raw_beer=r.beer_name).groupby('raw_beer')[targets].mean()
    distances = cdist(zg[anchors], y[anchors], metric='chebyshev')
    matches = distances <= 1e-7
    assert matches.sum(axis=1).tolist() == [1]*250 and matches.sum(axis=0).tolist() == [1]*250
    matched = matches.argmax(axis=1)
    # 两个不重叠的19维子集分别核实全部身份；无化学输入参与匹配。
    for subset in [anchors[::2], anchors[1::2]]:
        sub = cdist(zg[subset], y[subset], metric='chebyshev') <= 1e-7
        assert (sub.sum(axis=1) == 1).all() and np.array_equal(sub.argmax(axis=1), matched)
    link = pd.DataFrame({'raw_beer_name': zg.index, 'beer': y.beer.iloc[matched].to_numpy(),
                         'fingerprint_max_abs_error': distances[np.arange(250), matched],
                         'second_nearest_max_abs_distance': np.sort(distances, axis=1)[:, 1]})
    link['row_order_also_matches'] = matched == np.arange(250)
    # 行序吻合只是交叉证据，不作为连接算法。
    name_to_beer = link.set_index('raw_beer_name').beer
    r['beer'] = r.beer_name.map(name_to_beer)
    means = r.groupby('beer')[targets].mean().loc[y.beer]
    counts = r.groupby('beer').size().loc[y.beer]
    raters = r.groupby('beer').taster.nunique().loc[y.beer]
    equal_rater = r.groupby(['beer', 'taster'])[targets].mean().groupby('beer').mean().loc[y.beer]
    long = means.reset_index().melt(id_vars='beer', var_name='target', value_name='observed_raw_mean_0_6')
    long['rating_count'] = long.beer.map(counts)
    long['rater_count'] = long.beer.map(raters)
    er = equal_rater.reset_index().melt(id_vars='beer', var_name='target', value_name='equal_rater_mean_0_6')
    long = long.merge(er, on=['beer', 'target'], validate='one_to_one')
    long['observed_panel_grade_0_6'] = np.floor(long.observed_raw_mean_0_6 + 0.5).astype(int)
    long['aggregation'] = 'equal_observation_mean_including_distinct_repeat_trials'
    long['grade_rule'] = 'nearest_integer_half_up_of_panel_mean_not_individual_vote'
    long['raw_scale_verified'] = True
    diagnostics = []
    paired_y = y.iloc[matched].set_index(zg.index)
    for t in targets:
        err = np.abs(zg[t].to_numpy() - paired_y[t].to_numpy())
        diagnostics.append({'target': t, 'zero_sd_raters': int(sd[t].eq(0).sum()),
                            'identity_anchor': t in anchors, 'max_z_rebuild_error': float(err.max()),
                            'all_z_values_rebuilt': bool((err <= 1e-7).all()),
                            'raw_label_available': True})
    OUT.mkdir(parents=True)
    write_csv(link, OUT/'匿名样本身份映射.csv')
    write_csv(long, OUT/'真实0至6评分标签长表.csv')
    write_csv(means.reset_index(), OUT/'真实0至6评分均值宽表.csv')
    write_csv(pd.DataFrame(diagnostics), OUT/'标准化重建诊断.csv')
    params = mu.stack().rename('mu').to_frame().join(sd.stack().rename('sample_sd')).reset_index()
    params.columns = ['anonymous_taster', 'target', 'mu', 'sample_sd']
    write_csv(params, OUT/'逐品评者中心尺度.csv')
    summaries = {'source_version': 'Zenodo v4 23624915', 'ratings': len(r), 'tasters': r.taster.nunique(),
                 'beers': len(y), 'targets': len(targets), 'individual_score_cells': values.size,
                 'raw_integer_range': [int(values.min()), int(values.max())], 'raw_missing': 0,
                 'identity_fingerprint_targets': len(anchors), 'identity_matched_beers': len(link),
                 'max_identity_error': float(link.fingerprint_max_abs_error.max()),
                 'min_second_match_distance': float(link.second_nearest_max_abs_distance.min()),
                 'disjoint_19_dimension_identity_checks_passed': True,
                 'direct_id_join_correct_beers': int((link.raw_beer_name.astype(str) == link.beer).sum()),
                 'score_label_cells': len(long), 'minimum_ratings_per_beer': int(counts.min()),
                 'maximum_ratings_per_beer': int(counts.max()),
                 'distinct_repeated_trials_extra_rows': int(r.duplicated(['beer_name', 'taster', 'date']).sum()),
                 'constant_taster_target_pairs': int(sd.eq(0).sum().sum()),
                 'unresolved_z_constant_convention_targets': 12,
                 'record_vs_rater_mean_abs_difference': float(np.abs(means-equal_rater).to_numpy().mean()),
                 'record_vs_rater_max_abs_difference': float(np.abs(means-equal_rater).to_numpy().max()),
                 'raw_scale_verified': True, 'all_old_z_inverse_parameters_verified': False,
                 'missing_targets': ['A_acetaldehyde_unmapped', 'F_acetaldehyde_unmapped']}
    dump_json(OUT/'来源核验.json', {'summary': summaries, 'source_sha256': sha256(raw_path),
               'attachment_y_sha256': sha256(y_path), 'code_sha256': sha256(Path(__file__)),
               'artifacts': {p.name: sha256(p) for p in OUT.iterdir() if p.is_file()}})
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
