"""逐源重核M1，向量化独立重建M3资格与阈值比，不调用生产分析函数。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, dump_json


def main():
    phys = ROOT / '结果/A题/03_生成迁移/五缺陷前提与结论_v1'
    out = ROOT / '结果/A题/02_化合物风味分析/条件OAV_v1'
    stamp = phys / '独立核验.json'
    if stamp.exists():
        raise FileExistsError('拒绝覆盖已有独立核验')
    manifest = json.loads((phys / '运行核验.json').read_text(encoding='utf-8'))
    for name, value in manifest['input_sha256'].items():
        assert sha256(ROOT / name) == value, name
    for folder, key in [(phys, 'physical_output_sha256'), (out, 'oav_output_sha256')]:
        for name, value in manifest[key].items():
            assert sha256(folder / name) == value, name
    book = ROOT / '赛题/A题/附件/8.xlsx'
    x = pd.read_csv(ROOT / '赛题/A题/附件/1.csv', dtype={'beer': str}).set_index('beer')
    c = pd.read_excel(book, sheet_name='Calibrated chemical dataset', dtype={'beer': str}).set_index('beer').loc[x.index]
    th = pd.read_excel(book, sheet_name='Sensory thresholds').set_index('field_name_R')
    aud = pd.read_csv(ROOT / '结果/A题/00_数据审计/变换候选诊断.csv').set_index('feature')
    old = ROOT / '结果/A题/03_生成迁移/连续Ridge约束_v2'
    cases = pd.read_csv(old / '逐源对照.csv', dtype={'source_beer': str}).query(
        "method=='continuous_ridge' and scope=='heldout'")
    with np.load(old / '候选与预测.npz') as z:
        features, spectra, origins = z['features'].tolist(), z['spectra'], z['origins']
    frame = pd.read_csv(phys / '110项前提状态.csv', dtype={'beer': str})
    assert len(frame) == 110 and not frame.duplicated(['run', 'beer', 'defect']).any()
    assert frame.groupby(['run', 'beer']).size().eq(5).all()
    n_local = 0
    for row in frame.itertuples():
        if row.defect == 'stale_hops':
            assert row.primary_blocker == 'no_unique_chemical_mapping'
            assert set(row.missing_prerequisites.split(';')) == {
                'source_value_mapping','concentration_scale','unit','common_threshold'}
            assert not row.conditional_nonworsening
            continue
        raw_value, concentration = x.loc[row.beer, row.field], c.loc[row.beer, row.field]
        case = cases[cases.run.eq(row.run) & cases.source_beer.eq(row.beer)].iloc[0]
        i = features.index(row.field)
        use_log = row.defect in ['dms', 'X4vg']
        if np.isfinite(raw_value) and np.isfinite(concentration) and concentration > 0:
            inverse_source = np.log10(concentration) if use_log else concentration
            valid = abs(raw_value - inverse_source) <= 1e-8 and abs(origins[int(case.row), i] - raw_value) <= 1e-8
        else:
            valid = False
        same = abs(spectra[int(case.row), i] - origins[int(case.row), i]) <= 1e-10
        assert row.conditional_nonworsening == (valid and same)
        n_local += int(valid and same)
        numeric_thresholds = th.loc[row.field, ['threshold_mean', 'threshold_median']]
        assert row.positive_numeric_threshold_count == int(numeric_thresholds.gt(0).sum())
        assert row.unit == f"attachment_metadata_{th.loc[row.field,'unit']}_conditional"
        if not valid:
            if row.defect == 'X4vg':
                assert concentration == 0 and row.primary_blocker == 'zero_coding_or_LOD_unknown'
                assert row.source_mapping == 'source_zero_semantics_not_verified'
            else:
                assert row.defect == 'diacetyl' and row.beer in ['119','28'] and pd.isna(raw_value)
                assert row.primary_blocker == 'source_measurement_missing'
        elif row.defect == 't2n':
            assert row.positive_numeric_threshold_count == 0
            assert row.common_threshold == 'any_common_fixed_positive_threshold_invariant_no_numeric_OAV'
    unknown = frame[~frame.conditional_nonworsening]
    assert n_local == 66 and len(unknown) == 44
    assert unknown.groupby('defect').size().to_dict() == {'X4vg':18, 'diacetyl':4, 'stale_hops':22}
    assert len(unknown[['beer','defect']].drop_duplicates()) == 22
    assert not frame.common_threshold_matrix_experimentally_verified.any()
    assert not frame.candidate_real_concentration_measured.any()
    saved_unknown = pd.read_csv(phys / '44项未知及缺失前提.csv', dtype={'beer': str})
    pd.testing.assert_frame_equal(unknown.reset_index(drop=True), saved_unknown)
    conclusion = json.loads((phys / '结论范围.json').read_text(encoding='utf-8'))
    assert conclusion['five_defect_joint_nonworsening_min'] == 0
    assert conclusion['five_defect_joint_nonworsening_max'] == 22
    assert conclusion['conditional_worsening_fraction_max'] == 44 / 110
    assert conclusion['complete_physical_verification'] is False
    assert (phys / '统一结论.txt').read_text(encoding='utf-8').strip() == conclusion['statement']
    # 第二问独立按向量计算有效配对，不复用生产代码的逐行选择与统计。
    cards = pd.read_csv(ROOT / '结果/A题/02_化合物风味分析/当前同规格证据视图_v1/当前固定Ridge证据_唯一口径.csv')
    result = pd.read_csv(out / '去重酒款化合物条件OAV.csv', dtype={'beer': str}).set_index(['feature','beer'])
    audit_fields = pd.read_csv(out / '68个候选化合物资格与排除原因.csv').set_index('feature')
    expected_keys = set()
    values = []
    eligible_fields = []
    for f in sorted(cards.feature.unique()):
        eligible = (f in th.index and pd.notna(th.loc[f,'threshold_median']) and th.loc[f,'threshold_median'] > 0
                    and f in c and th.loc[f,'unit'] in ['mg/L','ug/L','g/L']
                    and str(th.loc[f,'calibrated']).startswith('yes')
                    and f in aud.index and aud.loc[f,'best_fixed_candidate'] in ['log10','identity'])
        if not eligible:
            assert audit_fields.loc[f,'valid_pairs'] == 0
            continue
        eligible_fields.append(f)
        raw, conc = x[f].to_numpy(float), c[f].to_numpy(float)
        finite_original = np.isfinite(raw)
        positive_c = np.isfinite(conc) & (conc > 0)
        transformed = conc.copy()
        if aud.loc[f,'best_fixed_candidate'] == 'log10':
            transformed = np.full_like(conc, np.nan)
            transformed[positive_c] = np.log10(conc[positive_c])
        valid = finite_original & positive_c & (np.abs(raw - transformed) <= 1e-8)
        assert int(valid.sum()) == audit_fields.loc[f,'valid_pairs']
        assert int((~finite_original).sum()) == audit_fields.loc[f,'original_missing_pairs']
        assert int((finite_original & ~positive_c).sum()) == audit_fields.loc[f,'nonpositive_or_missing_calibration_pairs']
        assert int((finite_original & positive_c & ~valid).sum()) == audit_fields.loc[f,'mapping_mismatch_pairs']
        beers = x.index[valid]
        keys = [(f, beer) for beer in beers]
        expected_keys.update(keys)
        current = result.loc[keys]
        med = conc[valid] / float(th.loc[f,'threshold_median'])
        mean = conc[valid] / float(th.loc[f,'threshold_mean'])
        np.testing.assert_allclose(current.conditional_oav_median, med, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(current.conditional_oav_mean, mean, rtol=1e-12, atol=1e-12)
        assert np.array_equal(current.at_or_above_median_reference, med >= 1)
        assert np.array_equal(current.at_or_above_mean_reference, mean >= 1)
        values.extend(zip(med, mean))
    assert set(result.index) == expected_keys and result.index.is_unique
    a = np.array(values)
    summary = json.loads((out / '主指标与覆盖分母.json').read_text(encoding='utf-8'))
    assert summary['valid_pairs'] == len(a) == 5420
    assert summary['median_reference_above'] == int((a[:,0] >= 1).sum()) == 1844
    assert summary['mean_reference_above'] == int((a[:,1] >= 1).sum()) == 1588
    np.testing.assert_allclose([summary['median_reference_ratio'],summary['mean_reference_ratio']],
                               [(a[:,0] >= 1).mean(),(a[:,1] >= 1).mean()], rtol=0, atol=1e-15)
    assert summary['top3_unique_compounds_with_conditional_pair_evidence'] == len(eligible_fields) == 24
    assert 'ethanol..v.v.' not in eligible_fields
    assert summary['top3_relationships_with_conditional_pair_evidence'] == int(cards.feature.isin(eligible_fields).sum()) == 67
    coverage = pd.read_csv(out / '150条关系覆盖.csv')
    pd.testing.assert_frame_equal(cards[['target','rank','feature']],coverage[['target','rank','feature']])
    assert not result.actual_matrix_applicability_verified.any()
    assert all(sha256(ROOT / name) == value for name,value in manifest['input_sha256'].items())
    dump_json(stamp, dict(passed=True, physical_items_rebuilt=110, conditional_items=66, unknown_items=44,
                         unknown_unique_beer_defect_pairs=22, oav_pairs_independently_rebuilt=len(a),
                         median_reference_above=1844, mean_reference_above=1588,
                         previous_candidates_models_and_inputs_unchanged=True,
                         units_metadata_conditional_not_independent_measurement=True,
                         source_manifest_sha256=sha256(phys / '运行核验.json'),
                         verification_code_sha256=sha256(Path(__file__))))
    print('M1前提、M2结论范围、M3全部5420配对与两阈值比例独立核验通过。')


if __name__ == '__main__':
    main()
