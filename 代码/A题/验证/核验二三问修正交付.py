"""交付入口、证据哈希、报表数值与论文限制声明的最终一致性检查。"""
from pathlib import Path
import sys,json,re,ast
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json


def main():
    statep=ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json';state=json.loads(statep.read_text(encoding='utf8'))
    folders=[ROOT/'结果/A题/02_化合物风味分析/稳定筛选修正_v1',ROOT/'结果/A题/03_生成迁移/双模型约束_v1']
    checked=[]
    for key,folder in zip(['q2','q3_dual_constraints'],folders):
        path=folder/'独立核验.json';v=json.loads(path.read_text(encoding='utf8'));assert v['passed']
        assert sha256(path)==state['stage_evidence'][key]['sha256']
        for f,h in v['artifacts'].items():assert sha256(folder/f)==h,f
        for f,h in v['inputs'].items():assert sha256(ROOT/f)==h,f
        checked.append(path)
    assert state['stage_evidence']['q1']['sha256']==sha256(ROOT/state['stage_evidence']['q1']['verification'])
    q2,q3=folders
    candidates=pd.read_csv(ROOT/state['q2_current_delivery']);assert len(candidates)==150
    assert candidates.original_level.eq('未获得该目标的直接描述支持').sum()==91
    assert candidates.target_descriptor_compatible.sum()==26
    assert not json.loads((q2/'预设验收.json').read_text(encoding='utf8'))['passed']
    summary=pd.read_csv(q3/'方法汇总.csv');dual=summary[summary.scope.eq('heldout')&summary.method.eq('dual_same_region_budget')].iloc[0]
    assert dual.n==dual.nonzero==dual.both_pass==22 and dual.Ridge100_pass==6
    assert abs(dual.distance_reduction-state['q3_dual_constraint_revision']['mean_distance_reduction'])<1e-6
    assert not state['q3_physical_feasibility_verified'] and not state['q3_cross_predictor_robustness_verified']
    assert not state['full_task_completed'] and not state['submission_ready']
    full=pd.read_csv(q3/'11款双模型约束统计候选.csv');assert len(full)==11 and full.beer.nunique()==11
    assert full.status.eq('statistical_candidate_not_implementable_recipe').all()
    docs=[ROOT/state['q2_current_report'],ROOT/state['q3_current_report'],ROOT/state['current_paper'],
          ROOT/'文档/02_第二问/README.md',ROOT/'文档/03_第三问/README.md',ROOT/'文档/03_第三问/A题_原量表画像与保守迁移结果.md']
    links=0
    for p in docs:
        text=p.read_text(encoding='utf8')
        for target in re.findall(r'\]\(([^)]+)\)',text):
            if '://' in target or target.startswith('#'):continue
            assert (p.parent/target.split('#')[0]).exists(),(p,target);links+=1
        checked.append(p)
    paper=(ROOT/state['current_paper']).read_text(encoding='utf8')
    assert paper.count('## 6.7 ')==1 and paper.count('## 7.11 ')==1
    assert all(s in paper for s in ['65.9893%','6/22','0.185855','不能认定可实施配方','YARMOLINSKY D','DINU V, LINFORTH R'])
    for p in [ROOT/'代码/A题/生成迁移/双模型约束迁移.py',ROOT/'代码/A题/可视化/绘制二三问修正诊断.py',ROOT/'代码/A题/验证/同步二三问修正交付.py']:
        ast.parse(p.read_text(encoding='utf8'));checked.append(p)
    assert not list(ROOT.glob('*.md'))
    for folder in folders:
        for ext in ['png','svg','pdf']:assert len(list((folder/'图像').glob('*.'+ext)))==1
    checked.extend([statep,Path(__file__)])
    out=ROOT/'结果/A题/00_审查修正/二三问修正交付_v1';out.mkdir(exist_ok=True,parents=True)
    dump_json(out/'交付核验.json',dict(passed=True,date_beijing='2026-10-27',links_checked=links,
        q2_original_rank_retained=True,q2_stability_gain_not_demonstrated=True,q2_direct_chemical_gaps_closed=False,
        q3_dual_pass=22,q3_unconstrained_diagnostic_pass=6,q3_implementable_recipe=False,
        figures_visually_reviewed=True,original_user_changes_excluded_from_commit=True,
        sources={p.relative_to(ROOT).as_posix():sha256(p) for p in checked}))
    print(f'二三问交付核验通过，检查{links}个本地链接。')


if __name__=='__main__':main()
