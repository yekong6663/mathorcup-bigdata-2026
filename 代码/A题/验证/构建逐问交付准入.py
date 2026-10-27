"""把统计输出与实际决策准入分开；不修改模型结果或伪造观测。"""
from pathlib import Path
import sys,json
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,write_csv,dump_json,sha256


def main():
    out=ROOT/'结果/A题/00_审查修正/逐项收尾_v1';out.mkdir(parents=True,exist_ok=True)
    q3=ROOT/'结果/A题/03_生成迁移/连续Ridge约束_v2'
    tab=pd.read_csv(q3/'逐源对照.csv',dtype={'source_beer':str}).query("method=='continuous_ridge'")
    phys=pd.read_csv(q3/'逐源物理不变量修订账本.csv',dtype={'beer':str})
    records=[]
    for r in tab.itertuples():
        pp=phys[phys.run.eq(r.run)&phys.beer.eq(r.source_beer)]
        agreement=bool(r.PLS8_diagnostic_pass and r.ExtraTrees_diagnostic_pass)
        reasons=[]
        if not agreement:reasons.append('未通过两冻结诊断同时非增')
        if not pp.conditional_nonworsening.all():reasons.append('部分物理映射或源测值未知')
        reasons.append('没有候选实测与完整工艺证据')
        records.append(dict(run=r.run,scope=r.scope,beer=r.source_beer,
            statistical_candidate_available=True,nonzero=r.nonzero,parameter_family_pass=r.continuous_certificate_pass,
            frozen_diagnostics_joint_pass=agreement,conditional_physical_items=int(pp.conditional_nonworsening.sum()),
            unknown_physical_items=int((~pp.conditional_nonworsening).sum()),
            recommend_for_implementation=False,decision='abstain_pending_validation',reason='；'.join(reasons)))
    gate=pd.DataFrame(records);assert len(gate)==33 and not gate.recommend_for_implementation.any()
    write_csv(gate,out/'第三问逐源交付准入.csv')
    # 明确不把拒绝推荐或零迁移视为成功方案，原11款谱仍是研究结果。
    grades=pd.read_csv(ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1/逐等级指标.csv')
    grades=grades[grades.model.eq('selected')].copy();assert len(grades)==7
    grades['interpretation']='训练选择流程折外成绩；不等同全量部署模型保证'
    grades['usage_warning']=grades.grade.map(lambda g:'稀少高等级，须人工或实测复核；不保证精确档位' if g>=4 else '仍须结合缺失模式与逐目标误差')
    write_csv(grades,out/'第一问逐等级使用边界.csv')
    missing=pd.DataFrame([dict(target=t,label_available=False,output_policy='NA_not_zero',required_data='同量表原始盲评，保留酒款ID、评分者ID、批次、重复、缺失原因') for t in ['A_acetaldehyde','F_acetaldehyde']])
    write_csv(missing,out/'第一问乙醛补采合同.csv')
    qp=ROOT/'结果/A题/02_化合物风味分析/稳定筛选修正_v1/旧150条修订对照_不改排名.csv'
    q2=pd.read_csv(qp)
    q2['delivery_tier']=q2.stable_by_060.map({True:'频率核心（非因果）',False:'题面参考排序（组合不稳定）'})
    q2['requires_direct_description']=~q2.target_descriptor_compatible
    q2['original_91_gap_member']=q2.original_level.eq('未获得该目标的直接描述支持')
    q2['eligible_for_causal_dosing']=False
    q2['next_evidence']=q2.has_compound_description.map({True:'核实目标描述匹配、浓度阈值及基质；不能推导加料效果',False:'需化合物身份、直接风味描述与可追溯出处；背景文献不能代替'})
    fields=['target','rank','feature','frequency_1000','delivery_tier','has_compound_description','target_descriptor_compatible','original_91_gap_member','requires_direct_description','eligible_for_causal_dosing','next_evidence']
    write_csv(q2[fields],out/'第二问逐候选证据待办.csv')
    check=dict(q3_research_candidates=len(gate),q3_implementation_recommendations=0,q3_zero_motion_count=int((~gate.nonzero).sum()),
        q1_grade6_improved=False,q1_missing_labels_recovered=False,q2_ranking_changed=False,
        q2_original_91_target_description_gaps=int(q2.original_91_gap_member.sum()),
        q2_all_target_descriptor_unmatched=int((~q2.target_descriptor_compatible).sum()),
        q2_no_compound_description_at_all=int((~q2.has_compound_description).sum()),
        q3_cross_family_robustness_solved=False,q3_physical_feasibility_solved=False,
        safety_of_delivery_improved=True,scientific_gaps_not_hidden=True,
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in [Path(__file__),qp,q3/'逐源对照.csv',q3/'逐源物理不变量修订账本.csv']},
        artifacts={p.name:sha256(p) for p in out.glob('*.csv')})
    dump_json(out/'准入核验.json',check)
    print(json.dumps({k:v for k,v in check.items() if k not in ['inputs','artifacts']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
