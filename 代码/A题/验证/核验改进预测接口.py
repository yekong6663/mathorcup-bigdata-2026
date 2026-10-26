"""检查输入异常、缺标签拒答及当前改进模型交付契约。"""
from pathlib import Path
import sys,json,tempfile
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,dump_json,sha256
from 评分预测.改进量表安全预测 import predict


def main():
    out=ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1';dest=out/'接口核验';dest.mkdir(exist_ok=True)
    # 只清理由本次调用产生的临时输入；已有结果不覆盖。
    with tempfile.TemporaryDirectory(dir=ROOT/'代码/.conda/cache',prefix='q1-interface-') as tmp:
        tmp=Path(tmp);x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).iloc[:2].copy();features=x.columns[3:];passed=[]
        cases={
            '正常':x,
            '部分缺失':x.drop(columns=features[:8]),
            '重复身份':pd.concat([x.iloc[:1],x.iloc[:1]]),
            '空身份':x.assign(beer=['',x.beer.iloc[1]]),
            '未知字段':x.assign(unrecognized=1),
            '全缺失':x.assign(**{c:np.nan for c in features}),
            '无穷':x.assign(**{features[0]:np.inf}),
            '非数值':x.assign(**{features[0]:'bad'}),
            '空数据':x.iloc[:0]}
        for name,frame in cases.items():
            src=tmp/f'{name}.csv';target=dest/f'{name}.csv';frame.to_csv(src,index=False,encoding='utf-8-sig')
            if name in ['正常','部分缺失']:
                predict(src,target);d=pd.read_csv(target)
                assert len(d)==104 and d.target.nunique()==52
                assert d.loc[d.status.eq('predicted'),'prediction_0_6'].between(0,6).all()
                gap=d[d.status.ne('predicted')];assert len(gap)==4 and gap.prediction_0_6.isna().all()
                if name=='正常':assert d[d.status.eq('predicted')].prediction_kind.eq('training_sample_fitted_not_oof').all()
                else:assert d[d.status.eq('predicted')].prediction_kind.eq('modified_known_sample_prediction').all()
                try:predict(src,target)
                except FileExistsError:pass
                else:raise AssertionError('覆盖未拒绝')
            else:
                try:predict(src,target)
                except (ValueError,TypeError):pass
                else:raise AssertionError(f'{name}未拒绝')
                assert not target.exists()
            passed.append(name)
        src=tmp/'重复列.csv';src.write_text('beer,beer\n1,2\n',encoding='utf8')
        try:predict(src,dest/'重复列.csv')
        except ValueError:passed.append('重复列')
        else:raise AssertionError('重复列未拒绝')
    dump_json(out/'接口独立核验.json',dict(passed=True,cases=passed,overwrite_rejected=True,
        missing_targets_abstained=True,script_sha256=sha256(Path(__file__)),entry_sha256=sha256(ROOT/'代码/A题/评分预测/改进量表安全预测.py')))
    print('接口核验通过：10种输入、禁止覆盖及52维含缺项契约。')


if __name__=='__main__':main()
