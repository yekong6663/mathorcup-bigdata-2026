"""以逆运算与逐样本差异集合复核校准来源审查。"""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from 数据处理.准备数据 import ROOT, sha256, dump_json


def main():
    out = ROOT/'结果/A题/00_审查修正/校准来源复审_v1'
    record = json.loads((out/'运行记录.json').read_text(encoding='utf-8'))
    source = ROOT/'学习/A题原始数据核验/2024_原始补充数据.xlsx'
    assert sha256(source) == record['source_sha256']
    for rel, digest in record['artifacts'].items():
        assert sha256(out/rel) == digest
    fields = pd.read_csv(out/'逐字段变换证据.csv')
    x = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer': str}).set_index('beer')
    c = pd.read_excel(source, sheet_name='Calibrated chemical dataset', dtype={'beer': str}).set_index('beer').loc[x.index]
    assert sha256(ROOT/'赛题/A题/附件/1.csv') == record['input_sha256']
    expected = set()
    log_count = 0
    for row in fields[fields.status.ne('not_in_calibrated_sheet')].itertuples():
        valid = x[row.feature].notna()&c[row.feature].gt(0)&c[row.feature].notna()
        assert valid.sum() == row.positive_pairs
        if row.status == 'positive_pairs_all_match_log10':
            np.testing.assert_allclose(np.power(10., x.loc[valid, row.feature]), c.loc[valid, row.feature], rtol=5e-7, atol=1e-7)
            log_count += 1
        else:
            assert row.best_empirical_transform == 'identity'
            matched = np.isclose(x.loc[valid, row.feature], c.loc[valid, row.feature], rtol=1e-7, atol=1e-7)
            assert matched.sum() == row.matched_positive_pairs
            expected.update((beer, row.feature) for beer in x.index[valid][~matched])
    exceptions = pd.read_csv(out/'正值样本映射例外.csv', dtype={'beer': str})
    assert expected == set(zip(exceptions.beer, exceptions.feature))
    for row in exceptions.itertuples():
        assert abs(row.difference_from_transform-(x.loc[row.beer, row.feature]-c.loc[row.beer, row.feature])) < 1e-10
    dump_json(out/'独立核验.json', {'passed': True, 'log10_inverse_fields_checked': log_count,
                                   'exception_pairs_checked': len(expected), 'source_unchanged': True,
                                   'code_sha256': sha256(Path(__file__)),
                                   'scope': '正值配对逆运算及全部例外集合复核，不证明零值可逆或感官评分可恢复'})
    print(f'校准来源复核通过：{log_count}个log10字段，{len(expected)}项映射例外。')


if __name__ == '__main__':
    main()
