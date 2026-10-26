"""最终交付检查：当前正文/状态、缺项NA、折外表与模型证据一致。"""
from pathlib import Path
import sys,ast,json,re,os
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json


def main():
    out=ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1';label=ROOT/'结果/A题/01_感官评分/乙醛标签复核_v1'
    manifest=json.loads((out/'运行记录.json').read_text(encoding='utf8'))
    for name,h in manifest['inputs'].items():assert sha256(ROOT/name)==h,name
    for name,h in manifest['artifacts'].items():assert sha256(out/name)==h,name
    verify=json.loads((out/'独立核验.json').read_text(encoding='utf8'));api=json.loads((out/'接口独立核验.json').read_text(encoding='utf8'))
    assert verify['passed'] and api['passed']
    assert verify['checker_sha256']==sha256(ROOT/'代码/A题/验证/核验缺失与尾部改进.py')
    assert api['entry_sha256']==sha256(ROOT/'代码/A题/评分预测/改进量表安全预测.py')
    la=json.loads((label/'标签核查结论.json').read_text(encoding='utf8'))
    assert la['labels_recovered'] is False and la['local_raw_md5']==la['remote_md5_observed']
    for name,h in la['inputs'].items():assert sha256(ROOT/name)==h
    gaps=pd.read_csv(label/'两项乙醛缺项交付.csv');assert len(gaps)==500 and gaps.prediction_0_6.isna().all()
    template=pd.read_csv(label/'乙醛真实品评补采模板.csv');assert len(template)==500 and template.observed_score_0_6.isna().all()
    z=pd.read_csv(out/'附件样本改进折外预测长表.csv',dtype={'beer':str});assert len(z)==26000 and not z.duplicated(['repeat','beer','target']).any()
    assert z.prediction_0_6.isna().sum()==1000
    # 原始数组逐键核验主评价45维的值与决策，而非只检查汇总。
    a=np.load(out/'折外预测.npz');ix=pd.read_csv(out/'折外索引.csv',dtype={'beer':str});s=ix[ix.model.eq('selected')&ix.scenario.eq('clean')];rows=s.index
    good=z[z.status.eq('outer_oof_exploratory')];assert np.allclose(good.prediction_0_6.to_numpy().reshape(500,50),a['prediction'][rows])
    gg=good.decision_grade_0_6.to_numpy().reshape(500,50);assert np.array_equal(gg[:,a['primary']],a['decision'][rows][:,a['primary']])
    fitted=pd.read_csv(out/'250款改进模型预测_训练拟合非验证.csv');assert len(fitted)==13000
    assert fitted[fitted.status.eq('predicted')].prediction_kind.eq('training_sample_fitted_not_oof').all()
    state=json.loads((ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json').read_text(encoding='utf8'))
    assert state['q1_improvement']['missing_labels_recovered'] is False
    assert state['q1_improvement']['third_question_predictor_replaced'] is False and state['submission_ready'] is False
    assert state['stage_evidence']['q1']['sha256']==sha256(out/'独立核验.json')
    paper=ROOT/'文档/04_写作与图表/论文正文_三问整合稿_v0.2.md';report=ROOT/'文档/01_第一问/A题_乙醛缺项核查与缺失尾部改进结果.md'
    s=paper.read_text(encoding='utf8');assert s.count('## 5.6 缺失增强与高等级判定改进')==1
    for n in ['0.457346','0.459348','20.8791%','2/18','回退舍入']:assert n in s
    links=0
    for p in [paper,report]:
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
            if link.startswith(('http','#')):continue
            assert (p.parent/link).resolve().is_file(),link
            links+=1
    draft=ROOT/'建议——Deepseek/07_论文正文初稿v0.1.md'
    def relocate(m):
        link=m[1]
        return m[0] if link.startswith(('http','#')) else ']('+Path(os.path.relpath(paper.parent/link,draft.parent)).as_posix()+')'
    assert re.sub(r'\]\(([^)]+)\)',relocate,s)==draft.read_text(encoding='utf8')
    scripts=[ROOT/'代码/A题'/name for name in ['评分预测/缺失与尾部模型.py','评分预测/运行缺失与尾部改进.py','评分预测/改进量表安全预测.py',
        '数据处理/复核乙醛标签可获得性.py','验证/核验缺失与尾部改进.py','验证/核验改进预测接口.py','验证/同步第一问改进正文.py',
        '验证/核验第一问改进交付.py','可视化/绘制第一问改进与导出.py']]
    for p in scripts:ast.parse(p.read_text(encoding='utf8'))
    record=json.loads((out/'交付与图件记录.json').read_text(encoding='utf8'))
    for name,h in record['outputs'].items():assert sha256(out/name)==h,name
    dump_json(out/'交付最终核验.json',dict(passed=True,local_links=links,code_syntax=len(scripts),oof_rows=len(z),fitted_rows=len(fitted),
        missing_labels_still_unknown=True,all_seven_performance_checks_passed=True,grade6_improved=False,q3_model_unchanged=True,
        files={p.relative_to(ROOT).as_posix():sha256(p) for p in [paper,report,*scripts]},
        outcome='low_tail_internal_failure_repaired_tail_partial_improvement_labels_unresolved'))
    print('最终核验通过：交付表、缺项NA、来源哈希、正文状态与接口语义一致。')


if __name__=='__main__':main()
