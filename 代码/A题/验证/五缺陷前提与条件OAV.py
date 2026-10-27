"""M1/M2前提与结论接口、M3参考阈值下条件OAV；不拟合或优化。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256, git_head

PARENT = ROOT / '结果/A题'
PHYS = PARENT / '03_生成迁移/五缺陷前提与结论_v1'
OAV = PARENT / '02_化合物风味分析/条件OAV_v1'
MAP = {'dms': ('DMS', 'log10'), 'X4vg': ('X4VG', 'log10'),
       'diacetyl': ('X2.3.butanedione', 'identity'),
       't2n': ('X.E..2.nonenal', 'identity'), 'stale_hops': ('', '')}
REASONS = {'X4vg': 'zero_coding_or_LOD_unknown', 'diacetyl': 'source_measurement_missing',
           'stale_hops': 'no_unique_chemical_mapping'}
CONCLUSION = ('在源值局部映射、坐标对应真实浓度且候选保持该浓度，以及源样与候选共用固定正阈值等前提成立时，'
              '110个源酒—划分—缺陷项中66项具有条件性非恶化依据，44项仍未知。'
              '五项联合非恶化单位数的条件逻辑范围为0至22，下界为0，不能声称22个单位均满足五项物理缺陷联合非恶化；'
              '指定预测模型族内22/22可行仅是模型内响应约束结果，不是候选实测或可实施配方证明。')


def physical(x, cal, thresholds, ledger, tab, spectra, origins, features):
    rows = []
    for row in ledger.itertuples():
        field, mapping = MAP[row.defect]
        case = tab[tab.run.eq(row.run) & tab.source_beer.eq(row.beer)].iloc[0]
        source_state = 'no_unique_chemical_mapping'
        scale_state = 'not_defined'
        unit_state = 'not_defined'
        threshold_state = 'no_defined_chemical_threshold'
        prerequisites = ['source_value_mapping', 'concentration_scale', 'unit', 'common_threshold']
        numeric_thresholds = []
        if field:
            value, c = x.loc[row.beer, field], cal.loc[row.beer, field]
            expected = np.log10(c) if mapping == 'log10' and c > 0 else c
            j = features.index(field)
            verified = bool(pd.notna(value) and np.isfinite(c) and c > 0
                            and abs(value - expected) <= 1e-8
                            and abs(origins[int(case.row), j] - value) <= 1e-8)
            same = bool(abs(spectra[int(case.row), j] - origins[int(case.row), j]) <= 1e-10)
            assert verified == row.source_mapping_verified and same == row.coordinate_preserved
            assert row.conditional_nonworsening == (verified and same)
            numeric_thresholds = [float(thresholds.loc[field, k]) for k in ['threshold_median', 'threshold_mean']
                                  if pd.notna(thresholds.loc[field, k]) and thresholds.loc[field, k] > 0]
            unit_state = f"attachment_metadata_{thresholds.loc[field, 'unit']}_conditional"
            threshold_state = ('numeric_reference_available_common_matrix_assumed' if numeric_thresholds
                               else 'any_common_fixed_positive_threshold_invariant_no_numeric_OAV')
            if verified:
                source_state = 'local_source_mapping_verified'
                scale_state = f'local_{mapping}_matches'
                prerequisites = []
            elif pd.isna(value):
                source_state = 'source_observation_missing_calibration_zero_not_measurement'
                scale_state = 'field_identity_rule_available_source_value_missing'
                prerequisites = ['source_value_mapping']
                assert row.defect == 'diacetyl' and row.beer in ['119', '28']
            else:
                source_state = 'source_zero_semantics_not_verified'
                scale_state = 'log10_positive_domain_supported_zero_domain_unknown'
                prerequisites = ['source_value_mapping', 'concentration_scale']
                assert row.defect == 'X4vg' and c <= 0
        else:
            assert not row.conditional_nonworsening
        conditional = bool(row.conditional_nonworsening)
        primary = 'conditional_invariant_available' if conditional else REASONS[row.defect]
        rows.append(dict(run=row.run, beer=row.beer, defect=row.defect, field=field,
                         source_mapping=source_state, concentration_scale=scale_state,
                         unit=unit_state, common_threshold=threshold_state,
                         positive_numeric_threshold_count=len(numeric_thresholds),
                         positive_numeric_threshold_values=';'.join(map(str, numeric_thresholds)),
                         conditional_nonworsening=conditional, primary_blocker=primary,
                         missing_prerequisites=';'.join(prerequisites),
                         common_threshold_matrix_experimentally_verified=False,
                         candidate_real_concentration_measured=False,
                         source_evidence=row.evidence_location, original_reason=row.reason))
    frame = pd.DataFrame(rows)
    assert len(frame) == 110 and frame.conditional_nonworsening.sum() == 66
    unknown = frame[~frame.conditional_nonworsening].copy()
    primary = unknown.groupby('primary_blocker').agg(
        evaluation_items=('beer', 'size'), unique_beers=('beer', 'nunique')).reset_index()
    primary['unique_beer_defect_pairs'] = primary.evaluation_items // 2
    assert dict(zip(primary.primary_blocker, primary.evaluation_items)) == {
        'zero_coding_or_LOD_unknown': 18, 'source_measurement_missing': 4, 'no_unique_chemical_mapping': 22}
    overlap = []
    for name in ['source_value_mapping', 'concentration_scale', 'unit', 'common_threshold']:
        mask = unknown.missing_prerequisites.str.split(';').map(lambda values: name in values)
        overlap.append(dict(prerequisite=name, overlapping_evaluation_items=int(mask.sum())))
    matrix = []
    for defect in MAP:
        group = frame[frame.defect.eq(defect)]
        result = {'defect': defect}
        for col in ['source_mapping', 'concentration_scale', 'unit', 'common_threshold']:
            result[col] = json.dumps({k: int(v) for k, v in group[col].value_counts().items()}, ensure_ascii=False)
        matrix.append(result)
    for name, table in [('110项前提状态.csv', frame), ('44项未知及缺失前提.csv', unknown),
                        ('未知互斥原因汇总.csv', primary), ('缺失前提重叠计数.csv', pd.DataFrame(overlap)),
                        ('五缺陷四前提矩阵.csv', pd.DataFrame(matrix))]:
        write_csv(table, PHYS / name)
    conclusion = dict(statement=CONCLUSION, evaluation_units=22, unique_source_beers=11,
                      defect_items=110, conditionally_nonworsening=66, unknown_items=44,
                      five_defect_joint_nonworsening_min=0, five_defect_joint_nonworsening_max=22,
                      conditional_worsening_fraction_min=0, conditional_worsening_fraction_max=.4,
                      bounds_require_all_66_mapping_and_common_threshold_assumptions=True,
                      model_family_feasibility_is_not_physical_validation=True,
                      complete_physical_verification=False, implementable_recipe_claim_allowed=False,
                      missing_prerequisites_counts_overlap=True,
                      all_candidate_measurement_and_matrix_applicability_still_unverified=True)
    dump_json(PHYS / '结论范围.json', conclusion)
    (PHYS / '统一结论.txt').write_text(CONCLUSION + '\n', encoding='utf-8')
    return primary


def conditional_oav(x, cal, thresholds, audit, cards):
    features = sorted(cards.feature.unique())
    pairs, eligibility = [], []
    for field in features:
        record = dict(feature=field, candidate_relations=int(cards.feature.eq(field).sum()),
                      total_beer_pairs=len(x), unit='', mapping='', exclusion_reason='',
                      valid_pairs=0, original_missing_pairs=0, nonpositive_or_missing_calibration_pairs=0,
                      mapping_mismatch_pairs=0, median_threshold=np.nan, mean_threshold=np.nan,
                      reference_threshold_present=False, reference_unit_only_not_independent_calibration=True)
        reason = ''
        if field not in thresholds.index:
            reason = 'no_exact_threshold_metadata_mapping'
        else:
            m = thresholds.loc[field]
            record.update(unit=str(m.unit), median_threshold=m.threshold_median, mean_threshold=m.threshold_mean)
            record['reference_threshold_present'] = bool(pd.notna(m.threshold_median) and m.threshold_median > 0)
            if not record['reference_threshold_present']:
                reason = 'no_positive_reference_threshold'
            elif field not in cal:
                reason = 'no_calibrated_concentration_column'
            elif str(m.unit) not in ['mg/L', 'ug/L', 'g/L']:
                reason = 'unit_not_admitted_without_extra_conversion_evidence'
            elif not str(m.calibrated).startswith('yes'):
                reason = 'metadata_not_calibrated'
            elif field not in audit.index or audit.loc[field, 'best_fixed_candidate'] not in ['log10', 'identity']:
                reason = 'no_preexisting_fixed_mapping'
        if reason:
            record['exclusion_reason'] = reason
            eligibility.append(record)
            continue
        mapping = audit.loc[field, 'best_fixed_candidate']
        record['mapping'] = mapping
        for beer in x.index:
            value, c = x.loc[beer, field], cal.loc[beer, field]
            if not np.isfinite(value):
                record['original_missing_pairs'] += 1
                continue
            if not np.isfinite(c) or c <= 0:
                record['nonpositive_or_missing_calibration_pairs'] += 1
                continue
            expected = np.log10(c) if mapping == 'log10' else c
            if abs(value - expected) > 1e-8:
                record['mapping_mismatch_pairs'] += 1
                continue
            tm, ta = float(m.threshold_median), float(m.threshold_mean)
            assert tm > 0 and np.isfinite(ta) and ta > 0
            pairs.append(dict(beer=beer, feature=field, reference_unit=str(m.unit), mapping=mapping,
                              original_value=float(value), calibrated_positive_concentration=float(c),
                              reference_threshold_median=tm, reference_threshold_mean=ta,
                              conditional_oav_median=float(c / tm), conditional_oav_mean=float(c / ta),
                              at_or_above_median_reference=bool(c / tm >= 1),
                              at_or_above_mean_reference=bool(c / ta >= 1),
                              same_unit_metadata_assumed=True, actual_matrix_applicability_verified=False))
            record['valid_pairs'] += 1
        assert (record['valid_pairs'] + record['original_missing_pairs']
                + record['nonpositive_or_missing_calibration_pairs'] + record['mapping_mismatch_pairs']) == len(x)
        eligibility.append(record)
    table, qualified = pd.DataFrame(pairs), pd.DataFrame(eligibility)
    assert not table.duplicated(['beer', 'feature']).any()
    assert len(table) == qualified.valid_pairs.sum() and len(table) > 0
    per_field = table.groupby('feature').agg(
        valid_positive_pairs=('beer', 'size'), above_median_reference=('at_or_above_median_reference', 'sum'),
        above_mean_reference=('at_or_above_mean_reference', 'sum')).reset_index()
    per_field['median_reference_ratio'] = per_field.above_median_reference / per_field.valid_positive_pairs
    per_field['mean_reference_ratio'] = per_field.above_mean_reference / per_field.valid_positive_pairs
    qualified_fields = set(table.feature)
    relationships = cards[['target', 'rank', 'feature']].merge(
        qualified[['feature', 'reference_threshold_present', 'exclusion_reason', 'valid_pairs']],
        on='feature', validate='many_to_one')
    relationships['has_conditional_oav_pair_evidence'] = relationships.feature.isin(qualified_fields)
    summary = dict(primary_denominator='unique_beer_compound_pairs_with_positive_matched_concentration',
                   primary_numerator='conditional_oav_using_reference_threshold_median_ge_1',
                   valid_pairs=len(table), median_reference_above=int(table.at_or_above_median_reference.sum()),
                   median_reference_ratio=float(table.at_or_above_median_reference.mean()),
                   mean_reference_above=int(table.at_or_above_mean_reference.sum()),
                   mean_reference_ratio=float(table.at_or_above_mean_reference.mean()),
                   reference_metadata_positive_threshold_rows=int(thresholds.threshold_median.gt(0).sum()),
                   top3_relationships=len(cards), top3_unique_compounds=len(features),
                   top3_relationships_with_reference_threshold=int(relationships.reference_threshold_present.sum()),
                   top3_unique_compounds_with_reference_threshold=int(qualified.reference_threshold_present.sum()),
                   top3_relationships_with_conditional_pair_evidence=int(relationships.has_conditional_oav_pair_evidence.sum()),
                   top3_unique_compounds_with_conditional_pair_evidence=len(qualified_fields),
                   possible_pairs_in_top3_unique_compounds=len(x) * len(features),
                   excluded_pairs=len(x) * len(features) - len(table),
                   positive_matching_subset_not_full_population=True,
                   reference_units_assumed_not_independently_calibrated=True,
                   actual_matrix_applicability_verified=False, causal_or_target_description_gaps_closed=False,
                   no_candidates_or_models_changed=True)
    for name, frame in [('去重酒款化合物条件OAV.csv', table), ('68个候选化合物资格与排除原因.csv', qualified),
                        ('逐化合物计数与比例.csv', per_field), ('150条关系覆盖.csv', relationships)]:
        write_csv(frame, OAV / name)
    dump_json(OAV / '主指标与覆盖分母.json', summary)
    return summary


def main():
    assert Path(sys.prefix).resolve() == (ROOT / '代码/.conda/envs/mathorcup2026').resolve()
    for folder in [PHYS, OAV]:
        if folder.exists():
            raise FileExistsError(f'拒绝覆盖：{folder}')
    xp = ROOT / '赛题/A题/附件/1.csv'
    bp = ROOT / '赛题/A题/附件/8.xlsx'
    ap = PARENT / '00_数据审计/变换候选诊断.csv'
    cardp = PARENT / '02_化合物风味分析/当前同规格证据视图_v1/当前固定Ridge证据_唯一口径.csv'
    base = PARENT / '03_生成迁移/连续Ridge约束_v2'
    ledgerp, tabp, npzp = base / '逐源物理不变量修订账本.csv', base / '逐源对照.csv', base / '候选与预测.npz'
    protocol = ROOT / '文档/00_综合规划与审查/A题_M1M2M3前提与OAV执行协议_20261027.md'
    paths = [Path(__file__), xp, bp, ap, cardp, ledgerp, tabp, npzp, protocol]
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}
    x = pd.read_csv(xp, dtype={'beer': str}).set_index('beer')
    cal = pd.read_excel(bp, sheet_name='Calibrated chemical dataset', dtype={'beer': str}).set_index('beer')
    thresholds = pd.read_excel(bp, sheet_name='Sensory thresholds').set_index('field_name_R')
    audit = pd.read_csv(ap).set_index('feature')
    cards = pd.read_csv(cardp)
    assert x.index.is_unique and cal.index.is_unique and set(x.index) == set(cal.index)
    assert thresholds.index.is_unique and audit.index.is_unique
    cal = cal.loc[x.index]
    ledger = pd.read_csv(ledgerp, dtype={'beer': str}).query("scope=='heldout'")
    tab = pd.read_csv(tabp, dtype={'source_beer': str}).query("scope=='heldout' and method=='continuous_ridge'")
    with np.load(npzp) as data:
        features, spectra, origins = data['features'].tolist(), data['spectra'], data['origins']
    assert len(tab) == 22 and len(ledger) == 110 and cards.feature.nunique() == 68
    assert not ledger.duplicated(['run', 'beer', 'defect']).any()
    PHYS.mkdir(parents=True)
    OAV.mkdir(parents=True)
    primary = physical(x, cal, thresholds, ledger, tab, spectra, origins, features)
    oav = conditional_oav(x, cal, thresholds, audit, cards)
    assert all(sha256(ROOT / p) == h for p, h in hashes.items())
    dump_json(PHYS / '运行核验.json', dict(
        passed=True, git_baseline=git_head(), models_refitted=False, candidates_reselected=False,
        input_sha256=hashes,
        physical_output_sha256={p.name: sha256(p) for p in PHYS.iterdir() if p.is_file()},
        oav_output_sha256={p.name: sha256(p) for p in OAV.iterdir() if p.is_file()}))
    print(primary.to_string(index=False))
    print(json.dumps(oav, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
