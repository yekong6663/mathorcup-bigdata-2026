"""同步当前入口及状态，核对正文与交付文件，冻结本轮文档证据。"""
from pathlib import Path
import json,sys,re,os
from urllib.parse import unquote
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv

def write(p,s):p.write_text(s.rstrip()+'\n',encoding='utf8',newline='\n')

def main():
    out=ROOT/'结果/A题/00_审查修正/联合审查落实_v2'
    paper=ROOT/'文档/04_写作与图表/论文正文_三问整合稿_v0.2.md'
    s=paper.read_text(encoding='utf8')
    generation='''
有界生成在六次划分中的平均候选拒绝率，Tripel/Kriek/Lambic分别为2.50%/6.33%/0.33%；同检测器对真实留出样本为5.37%/15.28%/8.33%。Kriek不能由90%校准参数推定达到90%实际覆盖。原评价坐标中以距离≤10⁻⁸定义近复制，有界生成率为0、重采样为100%；该指标既非新颖性保证，也非物理可行证明。以上是已有筛前候选指标，不挪作筛后结果，来源见[有界生成验证](../03_第三问/A题_有界生成修正与留出验证_v2.md)。

'''
    if '有界生成在六次划分中的平均候选拒绝率' not in s:s=s.replace('## 7.3 原始量表画像',generation+'## 7.3 原始量表画像')
    write(paper,s)
    draft=ROOT/'建议——Deepseek/07_论文正文初稿v0.1.md'
    def relocate(m):
        d=m[1]
        if d.startswith(('http','#')):return m[0]
        return ']('+Path(os.path.relpath((paper.parent/d).resolve(),draft.parent)).as_posix()+')'
    write(draft,re.sub(r'\]\(([^)]+)\)',relocate,s))
    report=ROOT/'文档/00_综合规划与审查/A题_联合审查修改落实与自查_20261026.md'
    links={
        '文档/README.md':('## A题当前入口','\n\n- **[当前执行状态：联合审查修改落实与自查](00_综合规划与审查/A题_联合审查修改落实与自查_20261026.md)**：已落实正文纠错、原量表结构缺失及冻结候选Ridge诊断；低值缺失MAE 0.523288、额外评估仅3/22通过，保留风险。下方22项清单为审查时取舍，执行状态以本报告为准。'),
        '文档/00_综合规划与审查/README.md':('返回[文档总入口](../README.md)。','\n\n- **[当前执行状态与自查](A题_联合审查修改落实与自查_20261026.md)**：正文已修订，结构化缺失与双评估器已执行；历史采纳表不代表当前完成状态。'),
        '文档/01_第一问/README.md':(None,'\n\n- [最新：原量表结构化缺失与尾部诊断](A题_结构化缺失与尾部诊断.md)：低值机制可使MAE劣于中位数；含52行当前目标合同和等级混淆。'),
        '文档/03_第三问/README.md':(None,'\n\n- [最新：冻结候选双评估器与物理覆盖](A题_冻结候选双评估器与物理覆盖.md)：等代价候选PLS 22/22、Ridge 3/22通过；不改变冻结候选，逐类物理状态保留未知。'),
        '文档/03_第三问/A题_原量表画像与保守迁移结果.md':(None,'\n\n## 后续风险诊断（2026-10-26）\n\n本文件及其11款谱是冻结基线。后续PLS等代价优化与额外Ridge评估分别见[延续创新](A题_延续求解与两项建模创新结果.md)和[双评估器诊断](A题_冻结候选双评估器与物理覆盖.md)。新等代价候选PLS下22/22通过，Ridge下仅3/22；不能将本基线谱与新QP谱混称，也不能宣称跨模型或真实物理均已通过。'),
        '文档/03_第三问/A题_延续求解与两项建模创新结果.md':(None,'\n\n## 后续未参与优化评估（2026-10-26）\n\n冻结本实验后新增[双评估器诊断](A题_冻结候选双评估器与物理覆盖.md)：等代价候选在PLS为22/22五项非增，但原量表Ridge仅3/22。既有优化数字不变，跨预测器稳健性尚未成立；最新逐候选物理/预测/支持域合同见该报告。')}
    for rel,(anchor,extra) in links.items():
        p=ROOT/rel;t=p.read_text(encoding='utf8')
        if extra.strip() not in t:
            t=t.replace(anchor,anchor+extra,1) if anchor else t.rstrip()+extra
        if rel=='文档/README.md':t=t.replace('唯一建议采纳入口：','审查时建议取舍快照：').replace('实际采纳、拒绝、暂缓及验收状态以此表为准','审查时的采纳、拒绝与暂缓记录见此表；当前执行状态见上方落实报告')
        if rel.endswith('00_综合规划与审查/README.md'):t=t.replace('当前唯一建议采纳清单：','上轮建议采纳快照：')
        write(p,t)
    statep=ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json';state=json.loads(statep.read_text(encoding='utf8'))
    current=report.relative_to(ROOT).as_posix()
    state.update(latest_review=current,current_review=current,current_progress_report=current,
        latest_review_verification=(out/'独立核验.json').relative_to(ROOT).as_posix(),
        q1_structured_missing_diagnostic='completed_raw_scale_not_performance_repair',
        q1_low_tail_q020_mae=0.523288,q1_target_contract=(out/'第一问/当前目标字段交付合同.csv').relative_to(ROOT).as_posix(),
        q3_cross_predictor_robustness_verified=False,q3_extra_ridge_five_prediction_pass=3,q3_extra_ridge_evaluation_units=22,
        q3_frozen_candidate_diagnostic=(out/'第三问/候选分层验收合同.csv').relative_to(ROOT).as_posix(),
        q3_physical_feasibility_verified=False,submission_ready=False,full_task_completed=False)
    state['stage_evidence']['joint_review_diagnostics']={'execution_state':'verified','verification':(out/'独立核验.json').relative_to(ROOT).as_posix(),'sha256':sha256(out/'独立核验.json'),'meaning':'posthoc_diagnostics_reveal_missingness_and_predictor_dependence_not_external_validation'}
    dump_json(statep,state)
    # 机器可读的22项当前状态取自报告，避免再维护一个手写副本。
    rows=[]
    for line in report.read_text(encoding='utf8').splitlines():
        if re.match(r'^\| U\d{2} \|',line):
            items=[a.strip() for a in line.strip('|').split('|')];assert len(items)==3
            rows.append(dict(zip(['id','executed_state','remaining_boundary'],items)))
    assert [r['id'] for r in rows]==[f'U{i:02}' for i in range(1,23)]
    write_csv(pd.DataFrame(rows),out/'建议执行状态.csv')
    def normalize(p):
        return re.sub(r'\]\(([^)]+)\)',lambda m:']('+str((p.parent/unquote(m[1])).resolve())+')' if not m[1].startswith(('http','#')) else m[0],p.read_text(encoding='utf8'))
    assert normalize(paper)==normalize(draft)
    assert '零值、负值与缺失处不可做逆运算' not in s and '【待补' not in s
    assert '见附录A、附录B' not in s and '1000次历史频率' not in s
    assert all(v in s for v in ['0.523288','3/22','22/22','65.53%','19/22','0.036291','361'])
    # 六条著录与正文引用逐项对应，不把网络API版本当本地依赖版本。
    assert len(re.findall(r'^\[[1-6]\] ',s,re.M))==6
    docs=[paper,draft,report,ROOT/'文档/01_第一问/A题_结构化缺失与尾部诊断.md',ROOT/'文档/03_第三问/A题_冻结候选双评估器与物理覆盖.md']
    linkcount=0
    for p in docs:
        for d in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
            if d.startswith(('http','#')):continue
            assert (p.parent/unquote(d.split('#')[0])).resolve().exists(),(p,d)
            linkcount+=1
    mapping=pd.read_csv(out/'第一问/当前目标字段交付合同.csv').fillna('')
    delivery=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始量表_v1/附件样本真实量表评分长表.csv')
    for r in mapping[mapping.supervised].itertuples():
        assert (ROOT/r.delivery_file).is_file() and r.delivery_value_column in delivery.columns and r.delivery_target_value in set(delivery.target)
    assert not state['q3_cross_predictor_robustness_verified'] and not state['submission_ready']
    prior=ROOT/'结果/A题/00_审查修正/联合审查落实_v1/运行记录.json'
    v1=json.loads(prior.read_text(encoding='utf8'))
    assert sha256(ROOT/'代码/A题/验证/历史/落实联合审查诊断_v1.py')==v1['inputs']['代码\\A题\\验证\\落实联合审查诊断.py']
    for svg in (out/'图像').glob('*.svg'):
        write(svg,'\n'.join(line.rstrip() for line in svg.read_text(encoding='utf8').splitlines()))
    artifacts={p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='最终交付核验.json'}
    dump_json(out/'最终交付核验.json',dict(passed=True,local_links_checked=linkcount,advice_rows=22,numbered_references=6,
        current_draft_synced=True,document_hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in docs},
        state_sha256=sha256(statep),code_hashes={p.name:sha256(p) for p in [Path(__file__),ROOT/'代码/A题/验证/同步联合审查落实文档.py']},
        v1_archival_only='whole_column_matched_random_degenerate_corrected_in_v2',artifacts=artifacts,
        visual_inspection='two_figures_legible_no_embedded_titles',complete_submission=False))
    print(f'最终交付核验通过：{linkcount}个本地链接、22项状态、6条引用及正文同步。')

if __name__=='__main__':main()
