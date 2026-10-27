"""检查候选、诊断、物理证据、正文与当前版本一致，防止误报完成。"""
from pathlib import Path
import ast, json, re, sys
from urllib.parse import unquote
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, dump_json


def main():
    out=ROOT/'结果/A题/03_生成迁移/连续Ridge约束_v2'
    dest=ROOT/'结果/A题/00_审查修正/连续参数收尾_v1'
    checks=[]
    def check(condition, label):
        assert bool(condition),label
        checks.append(label)
    verified=json.loads((out/'独立核验.json').read_text(encoding='utf8'))
    check(verified['passed'],'独立数值核验通过')
    for folder,name in [(out,'独立核验.json'),(out,'运行记录.json'),(out,'物理核查记录.json'),
                        (dest,'诊断复核.json'),(out.parent/'连续Ridge约束_v1','运行记录.json'),
                        (out.parent/'连续Ridge约束_v1','物理核查记录.json')]:
        record=json.loads((folder/name).read_text(encoding='utf8'))
        for relative,expected in record['inputs'].items():
            check(sha256(ROOT/relative)==expected, '输入哈希:'+relative)
        for relative,expected in record['artifacts'].items():
            check(sha256(folder/relative)==expected,'产物哈希:'+folder.name+'/'+relative)
    tab=pd.read_csv(out/'逐源对照.csv',dtype={'source_beer':str})
    summary=pd.read_csv(out/'方法汇总.csv')
    for row in summary.itertuples():
        group=tab[tab.scope.eq(row.scope)&tab.method.eq(row.method)]
        check(len(group)==row.n,'汇总分母:'+row.scope+row.method)
        check(abs(group.distance_reduction.mean()-row.distance_reduction)<1e-12,'距离汇总:'+row.scope+row.method)
        for key,source in [('nonzero','nonzero'),('continuous_pass','continuous_certificate_pass'),
                           ('PLS8_pass','PLS8_diagnostic_pass'),('ExtraTrees_pass','ExtraTrees_diagnostic_pass')]:
            check(int(group[source].sum())==getattr(row,key),'计数:'+row.scope+row.method+key)
    held=tab[tab.scope.eq('heldout')&tab.method.eq('continuous_ridge')]
    check(len(held)==22 and held.source_beer.nunique()==11 and held.nonzero.all(),'22非零来自11源酒')
    check(held.continuous_certificate_pass.all() and held.support_pass.all(),'连续证书及训练支持域')
    check(int(held.PLS8_diagnostic_pass.sum())==5 and int(held.ExtraTrees_diagnostic_pass.sum())==1,'未约束诊断5与1')
    check(not (held.PLS8_diagnostic_pass&held.ExtraTrees_diagnostic_pass).any(),'两诊断联合0')
    check(not tab.physical_complete.any() and not tab.implementable_recipe.any(),'不升级物理结论')
    physics=pd.read_csv(out/'逐源物理不变量修订账本.csv').query("scope=='heldout'")
    check(len(physics)==110 and physics.conditional_nonworsening.sum()==66,'物理110分母与66条件项')
    check((~physics.conditional_nonworsening).sum()==44,'物理44未知')
    tpl=pd.read_csv(out/'未闭合项补测模板_不含虚构观测.csv')
    check(len(tpl)==22 and tpl.source_concentration.isna().all() and tpl.candidate_concentration.isna().all(),'22唯一待测项无伪造观测')
    detail=pd.read_csv(dest/'固定诊断逐源逐缺陷.csv')
    check(len(detail)==330,'逐项诊断330条含全量展示')
    h=detail[detail.scope.eq('heldout')]
    for (run,beer,model),g in h.groupby(['run','beer','model']):
        rec=held[held.run.eq(run)&held.source_beer.eq(str(beer))].iloc[0]
        check(bool(g.passes.all())==bool(rec[model+'_pass']),'逐缺陷与总通过一致:'+str((run,beer,model)))
        check(abs(g.change.max()-rec[model+'_max_increase'])<1e-12,'逐缺陷最大变化一致:'+str((run,beer,model)))
    check(int((h.query("model=='ExtraTrees_diagnostic' and defect=='X4vg'").passes).sum())==2,'树模型4VG仅2项非增')
    check(int((h.query("model=='PLS8_diagnostic' and defect=='stale_hops'").passes).sum())==9,'PLS8陈旧酒花9项非增')
    state_path=ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json'
    state=json.loads(state_path.read_text(encoding='utf8'))
    check(state['q3_experiment']==out.relative_to(ROOT).as_posix(),'当前路径v2')
    check(state['stage_evidence']['q3_continuous_range']['sha256']==sha256(out/'独立核验.json'),'当前核验摘要哈希')
    check(not state['q3_cross_predictor_robustness_verified'] and not state['full_task_completed'] and not state['submission_ready'],'仍不宣称整体完成')
    current=state['q3_continuous_parameter_revision']
    check(current['physical_unknown_units']==44 and current['both_diagnostics_pass']==0 and current['pending_real_measurement'],'待测及联合诊断状态')
    docs=[ROOT/state['q3_current_report'],ROOT/state['current_review'],ROOT/state['current_paper']]
    for p in docs:
        text=p.read_text(encoding='utf8')
        check('0/22' in text and '44' in text,p.name+'保留负结果')
        check('\t' not in text,p.name+'无损坏制表转义')
        for ref in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',text):
            ref=ref.strip('<>').split('#')[0]
            if not ref or '://' in ref:continue
            check((p.parent/unquote(ref)).exists(),p.name+'链接:'+ref)
    paper=docs[-1].read_text(encoding='utf8')
    check(paper.count('## 7.12 ')==1 and 'vle0' not in paper and 'B_{mathrm' not in paper,'数学节唯一且修复转义')
    check('冻结基线的真实均分等级4/5/6' in paper,'第一问基线口径标记')
    scripts=[ROOT/'代码/A题'/r for r in ['生成迁移/连续Ridge约束迁移.py','生成迁移/连续Ridge数值续算.py',
        '验证/核验连续Ridge与物理不变量.py','验证/物理不变量与校准源值核查.py',
        '验证/连续参数诊断与交付同步.py','验证/同步连续参数修订文稿.py',
        '可视化/绘制连续参数与物理分层.py','验证/核验连续参数收尾交付.py']]
    for script in scripts:
        ast.parse(script.read_text(encoding='utf8'));checks.append('语法:'+script.name)
    figures=list((dest/'图像').glob('*'))
    check(len(figures)==6,'两图PNG_SVG_PDF齐全')
    inputs=scripts+docs+[state_path,out/'独立核验.json',dest/'诊断复核.json',
        ROOT/'建议——Deepseek/10_整体完成度评价与收尾执行建议.md',
        ROOT/'建议——另一个codex/08_整体推进思路系统性复审_20261027.md']
    dump_json(dest/'交付核验.json',dict(passed=True,checks=checks,checks_count=len(checks),
        numeric_verification_passed=True,cross_family_robustness_verified=False,physical_feasibility_verified=False,
        formal_submission_ready=False,new_conda_recovery_verified=False,
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in inputs},
        figures={p.name:sha256(p) for p in figures}))
    print(f'收尾交付核验通过：{len(checks)}项；族外与物理限制保持未闭合。',flush=True)


if __name__=='__main__':main()
