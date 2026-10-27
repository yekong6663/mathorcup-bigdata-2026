"""检查双建议裁决文档引用和关键数值，保存建议来源哈希快照。"""
from pathlib import Path
import sys
import json
import re
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,dump_json,sha256


def main():
    out=ROOT/'结果/A题/00_审查修正/双建议推进_v1'
    sources=[ROOT/name for name in [
        '建议——Deepseek/12_建模思路与结果评估.md','建议——Deepseek/13_问题二三未达标项的原因与解决思路.md',
        '建议——另一个codex/10_三问建模思路与结果专项分析_20261027.md','建议——另一个codex/11_三问建模完成度表与解决方案_20261027.md',
        '赛题/A题/2026年MathorCup大数据挑战赛-赛道A初赛.pdf']]
    docs=[ROOT/name for name in [
        '文档/00_综合规划与审查/A题_双建议批判裁决与推进结果_20261027.md',
        '文档/00_综合规划与审查/A题_双建议批判采纳与补充分析协议_20261027.md',
        '文档/01_第一问/A题_尾部区分能力与双建议核对.md',
        '文档/02_第二问/A题_同规格排序核对与相关替代诊断.md',
        '文档/03_第三问/A题_共同尺度评价与物理条件识别界.md']]
    links=0
    for path in docs:
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf8')):
            if '://' in link or link.startswith('#'):continue
            assert (path.parent/link.split('#')[0]).resolve().exists(),(path,link)
            links+=1
    q2=ROOT/'结果/A题/02_化合物风味分析/双建议诊断_v1'
    records=[json.loads((q2/name).read_text(encoding='utf8')) for name in ['验收.json','同规格证据卡验收.json']]
    assert records[1]['changed']==7 and records[1]['counts']=={'探索性/低稳定':78,'有限':49,'较充分':23}
    comp=pd.read_csv(q2/'两种重要性口径对照.csv')
    assert np.isclose(comp[comp.comparison.eq('fixed_Ridge1000')].top3_jaccard.median(),.5)
    assert np.isclose(comp[comp.comparison.eq('original_mixed_pipeline')].top3_jaccard.median(),.2)
    q3=ROOT/'结果/A题/03_生成迁移/共同评价与识别界_v1'
    summary=pd.read_csv(q3/'两版共同评价汇总.csv').set_index('version')
    assert round(summary.loc['continuous','full231_mean_relative_reduction']*100,2)==6.25
    assert round(summary.loc['local_tree','full231_mean_relative_reduction']*100,2)==5.06
    bound=json.loads((q3/'物理条件识别界.json').read_text(encoding='utf8'))
    assert bound['worsening_fraction_max']==.4 and bound['five_defect_joint_nonworsening_min']==0
    state=json.loads((ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json').read_text(encoding='utf8'))
    assert state['two_advice_revision']['q2_evidence_changed']==7
    assert not state['two_advice_revision']['q3_main_candidate_replaced']
    assert json.loads((out/'独立核验.json').read_text(encoding='utf8'))['passed']
    dump_json(out/'建议来源快照.json',dict(scope='read_only_local_advice_not_authoritative_facts',
        sources=[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha256(p),
            last_modified_beijing=datetime.fromtimestamp(p.stat().st_mtime,tz=timezone(timedelta(hours=8))).isoformat()) for p in sources]))
    dump_json(out/'文档与裁决验收.json',dict(passed=True,local_links_checked=links,
        old_candidates_not_overwritten=True,independent_checks_passed=True,
        code_sha256=sha256(Path(__file__)),
        sources_snapshot_sha256=sha256(out/'建议来源快照.json'),
        documents={p.relative_to(ROOT).as_posix():sha256(p) for p in docs}))
    print('双建议来源、文档链接、数值口径与状态一致性核验通过。')


if __name__=='__main__':main()
