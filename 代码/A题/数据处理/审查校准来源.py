"""只读审查作者校准化学表与验证评分的可用边界，不修改训练数据。"""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from 数据处理.准备数据 import ROOT, sha256, write_csv, dump_json


def main():
    source = ROOT/'学习/A题原始数据核验/2024_原始补充数据.xlsx'
    record = json.loads((source.parent/'来源记录.json').read_text(encoding='utf-8'))
    assert sha256(source) == record['sha256']
    out = ROOT/'结果/A题/00_审查修正/校准来源复审_v1'
    if (out/'运行记录.json').exists():
        raise FileExistsError('已完成记录不得覆盖')
    out.mkdir(parents=True, exist_ok=True)
    raw_path = ROOT/'赛题/A题/附件/1.csv'
    x = pd.read_csv(raw_path, dtype={'beer': str}).set_index('beer').sort_index()
    c = pd.read_excel(source, sheet_name='Calibrated chemical dataset', dtype={'beer': str}).set_index('beer')
    assert c.index.is_unique and set(c.index) == set(x.index)
    c = c.loc[x.index]
    assert x.tasting_category_fine.equals(c.tasting_category_fine)
    rows, alternatives, exceptions = [], [], []
    for feature in x.columns.difference(['beer_id', 'tasting_category_fine'], sort=False):
        if feature not in c:
            rows.append({'feature': feature, 'status': 'not_in_calibrated_sheet'})
            continue
        a, b = x[feature].to_numpy(float), c[feature].to_numpy(float)
        valid = np.isfinite(a)&np.isfinite(b)&(b > 0)
        funcs = {'identity': lambda v: v, 'log10': np.log10, 'ln': np.log}
        scores = {}
        for name, function in funcs.items():
            candidate = function(b[valid])
            matched = np.isclose(a[valid], candidate, rtol=1e-7, atol=1e-7)
            scores[name] = (int(matched.sum()), float(np.max(np.abs(a[valid]-candidate))))
            alternatives.append({'feature': feature, 'transform': name, 'positive_pairs': int(valid.sum()),
                                 'matched_pairs': int(matched.sum()), 'max_abs_error': scores[name][1]})
        best = min(scores, key=lambda name: (-scores[name][0], scores[name][1]))
        prediction = funcs[best](b[valid])
        matched = np.isclose(a[valid], prediction, rtol=1e-7, atol=1e-7)
        exact = bool(matched.all())
        status = 'positive_pairs_all_match_'+best if exact else 'positive_pair_exceptions_'+best
        rows.append({'feature': feature, 'status': status, 'best_empirical_transform': best,
                     'positive_pairs': int(valid.sum()), 'matched_positive_pairs': int(matched.sum()),
                     'max_positive_pair_error': scores[best][1],
                     'calibrated_zero_count': int((b == 0).sum()), 'calibrated_negative_count': int((b < 0).sum()),
                     'calibrated_missing_count': int(np.isnan(b).sum()), 'input_missing_count': int(np.isnan(a).sum()),
                     'scope': '仅匹配正值观测；零/负值/缺失处理和外推均不自动获证',
                     'physical_threshold_use': '还需单位、阈值、非正值及版本差异逐项核验'})
        for pos in np.flatnonzero(valid)[~matched]:
            exceptions.append({'beer': x.index[pos], 'feature': feature, 'input_value': a[pos],
                               'calibrated_value': b[pos], 'best_transform': best,
                               'difference_from_transform': a[pos]-funcs[best](np.array([b[pos]]))[0],
                               'handling': '保留冲突，不覆盖原附件或宣称全列通用'})
    fields = pd.DataFrame(rows)
    write_csv(fields, out/'逐字段变换证据.csv')
    write_csv(pd.DataFrame(alternatives), out/'恒等与两种对数对照.csv')
    write_csv(pd.DataFrame(exceptions), out/'正值样本映射例外.csv')
    details = pd.read_excel(source, sheet_name='Validation Details')
    details['_day'] = pd.to_datetime(details.Date, errors='coerce').dt.strftime('%Y-%m-%d')
    checks = []
    controls = set()
    for name in ['Validation Results 1', 'Validation Results 2', 'Validation Results 3']:
        frame = pd.read_excel(source, sheet_name=name)
        frame['_day'] = pd.to_datetime(frame.Time, errors='coerce').dt.strftime('%Y-%m-%d')
        codes = frame[['_day', 'Beer']].drop_duplicates()
        matched, ambiguous, unmatched, control_codes, spike_codes = 0, 0, 0, 0, 0
        for code in codes.itertuples(index=False, name=None):
            matches = details[details['_day'].eq(code[0])&details.Code.eq(code[1])]
            if len(matches) == 0:
                unmatched += 1
            elif len(matches) != 1:
                ambiguous += 1
            else:
                matched += 1
                row = matches.iloc[0]
                if str(row.SampleName).strip().lower() == 'control':
                    controls.add(str(int(row.BaseBeer)))
                    control_codes += 1
                if str(row.SampleName).strip().lower() == 'spiked':
                    spike_codes += 1
        checks.append({'sheet': name, 'rating_rows': len(frame), 'date_code_pairs': len(codes),
                       'unique_detail_matches': matched, 'ambiguous_detail_matches': ambiguous,
                       'unmatched_detail_pairs': unmatched, 'unspiked_control_codes': control_codes,
                       'spiked_codes': spike_codes,
                       'calibration_decision': '验证实验非250款50维完整原始标签；不能直接拼接训练'})
    write_csv(pd.DataFrame(checks), out/'验证实验校准适用性.csv')
    summary = {'n_input_fields': len(fields), 'n_calibrated_fields': len(c.columns)-2,
               'field_status_counts': fields.status.value_counts().to_dict(),
               'positive_pair_exceptions': len(exceptions), 'unspiked_control_base_beers': sorted(controls),
               'complete_raw_0_6_labels_found': False,
               'zero_or_negative_values_not_inverse_calibrated': True,
               'source_file_unchanged': sha256(source) == record['sha256']}
    dump_json(out/'运行记录.json', {'summary': summary, 'source_sha256': sha256(source),
                                   'input_sha256': sha256(raw_path), 'source_url': record['record'],
                                   'code_sha256': sha256(Path(__file__)),
                                   'artifacts': {p.name: sha256(p) for p in out.iterdir() if p.is_file()}})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
