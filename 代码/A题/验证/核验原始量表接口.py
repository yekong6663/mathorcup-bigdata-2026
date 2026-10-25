"""核验真实量表入口区分训练样本/修改样本/新样本，记录缺列且不覆盖。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, dump_json, write_csv, sha256
from 评分预测.原始量表建模 import predict, grade


def main():
    folder = ROOT/'结果/A题/01_感官评分/原始量表_v1/接口核验'
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir()
    frame = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer': str}).iloc[:3].copy()
    frame.iloc[1, 3] = np.nan
    frame.loc[frame.index[2], 'beer'] = 'synthetic_interface_test_only'
    write_csv(frame, folder/'测试输入.csv')
    predict(folder/'测试输入.csv', folder/'测试输出.csv')
    output = pd.read_csv(folder/'测试输出.csv', dtype={'beer': str})
    expected = dict(zip(frame.beer, ['training_sample_fitted_not_oof','modified_known_sample_prediction','new_input_prediction']))
    assert output.prediction_kind.eq(output.beer.map(expected)).all()
    assert len(output)==150 and output.prediction_0_6.between(0,6).all()
    np.testing.assert_array_equal(grade(np.array([-1.,0.,.5,1.5,5.5,6.,7.])), [0,0,1,2,6,6,6])
    missing = frame.drop(columns=frame.columns[3])
    write_csv(missing, folder/'缺列输入.csv')
    predict(folder/'缺列输入.csv', folder/'缺列输出.csv')
    record=json.loads((folder/'缺列输出.json').read_text(encoding='utf-8'))
    assert record['missing_columns']==[frame.columns[3]]
    try:
        predict(folder/'测试输入.csv',folder/'测试输出.csv')
    except ValueError:
        pass
    else:
        raise AssertionError('覆盖保护失效')
    result={'passed':True,'test_rows_are_not_competition_results':True,'prediction_kinds_checked':3,
            'missing_column_checked':frame.columns[3],'rounding_boundary_checks_passed':True,
            'overwrite_prevented':True,'code_sha256':sha256(Path(__file__))}
    dump_json(folder/'核验记录.json',result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    main()
