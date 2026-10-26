"""安全入口真实模型回归与异常用例；测试样本不属于竞赛实测结果。"""
from pathlib import Path
import json
import sys
import tempfile
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, dump_json, sha256
from 评分预测.原始量表安全预测 import predict


def main():
    folder = ROOT/'结果/A题/00_审查修正/系统性复审_20261026'
    folder.mkdir(parents=True, exist_ok=True)
    checks = []
    with tempfile.TemporaryDirectory(prefix='接口用例_', dir=folder) as tmp:
        work = Path(tmp).resolve()
        if not work.is_relative_to(folder.resolve()):
            raise ValueError('测试目录越界')
        base = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer': str}).iloc[:3].copy()
        base.iloc[1, 3] = np.nan
        base.loc[base.index[2], 'beer'] = 'synthetic_audit_only'
        src, out = work/'输入.csv', work/'输出.csv'
        base.to_csv(src, index=False, encoding='utf-8-sig')
        predict(src, out)
        got = pd.read_csv(out)
        assert got.groupby('beer', sort=False).prediction_kind.first().tolist() == [
            'training_sample_fitted_not_oof', 'modified_known_sample_prediction', 'new_input_prediction']
        bundle = joblib.load(ROOT/'结果/A题/01_感官评分/原始量表_v1/真实量表感官预测模型.joblib')
        with threadpool_limits(limits=1):
            expected = np.clip(bundle['pipeline'].predict(base[bundle['features']].to_numpy(float)), 0, 6)
        np.testing.assert_allclose(got.prediction_0_6, expected.ravel(), atol=1e-12, rtol=0)
        checks.append('正常输入数值不变且三种样本身份正确')
        def reject(name, frame=None, text=None, pre_json=False):
            ip, op = work/f'{name}.csv', work/f'{name}_结果.csv'
            if text is not None:
                ip.write_text(text, encoding='utf-8-sig')
            else:
                frame.to_csv(ip, index=False, encoding='utf-8-sig')
            if pre_json:
                op.with_suffix('.json').write_text('保留原内容', encoding='utf-8')
            try:
                predict(ip, op)
            except (ValueError, FileExistsError):
                assert not op.exists()
                if pre_json:
                    assert op.with_suffix('.json').read_text(encoding='utf-8') == '保留原内容'
                checks.append(name)
            else:
                raise AssertionError(f'异常未拦截：{name}')
        reject('缺少身份列', base.drop(columns='beer'))
        reject('空表', base.iloc[:0])
        bad = base.copy(); bad['beer'] = 'same'; reject('重复身份', bad)
        bad = base.copy(); bad.iloc[0, 0] = ''; reject('空身份', bad)
        reject('重复列名', text='beer,pH,pH\na,1,2\n')
        reject('全缺失', pd.DataFrame({'beer':['a']}))
        bad = base.copy(); bad.iloc[0, 3] = np.inf; reject('无穷值', bad)
        bad = base.copy(); bad[base.columns[3]] = 'not_a_number'; reject('非数值', bad)
        reject('未知列名', base.assign(typo_feature=1))
        reject('保护附带JSON', base, pre_json=True)
        digest = sha256(out)
        try:
            predict(src, out)
        except FileExistsError:
            assert sha256(out) == digest; checks.append('保护已有CSV')
        else:
            raise AssertionError('覆盖保护失效')
        sparse = base[['beer', base.columns[3]]].copy()
        sparse[sparse.columns[1]] = 1e9
        sparse.to_csv(src, index=False, encoding='utf-8-sig')
        predict(src, work/'稀疏预测.csv')
        warned = pd.read_csv(work/'稀疏预测.csv')
        assert warned.input_quality_warning.all() and warned.beyond_random_missing_stress_rate.all()
        checks.append('部分缺列及越训练范围显式提示')
    record = {'passed': True, 'cases': checks, 'case_count':len(checks),
              'test_data_are_synthetic_not_competition_results':True,
              'code_sha256':sha256(Path(__file__)),
              'interface_sha256':sha256(ROOT/'代码/A题/评分预测/原始量表安全预测.py')}
    dump_json(folder/'预测异常分支核验.json', record)
    print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()
