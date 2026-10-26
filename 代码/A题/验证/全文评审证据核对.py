"""针对既有产物的只读评审证据整理；不重训，不修改研究结果。"""
from pathlib import Path
import sys,json,re,subprocess
from urllib.parse import unquote
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv

OUT=ROOT/'结果/A题/00_审查修正/全文评审_20261026'

def main():
    OUT.mkdir(exist_ok=True)
    source_names=[
        '赛题/A题/2026年MathorCup大数据挑战赛-赛道A初赛.pdf',
        '赛题/A题/附件/数据说明.txt',
        '赛题/2026年MathorCup数学应用挑战赛—大数据挑战赛论文格式及提交规范.pdf',
        '文档/04_写作与图表/论文正文_三问整合稿_v0.2.md',
        'Deepseek 的建议/07_论文正文初稿v0.1.md',
        'Deepseek 的建议/02_现有方案改进建议.md',
        'Deepseek 的建议/09_推进思路系统性复审.md',
        'Deepseek 的建议/06_附录C_学习库评委审美提炼.md',
        '代码/A题/配置/前两问交付与第三问阶段状态.json',
        '结果/A题/01_感官评分/原始量表_v1/模型汇总.csv',
        '结果/A题/01_感官评分/原始量表_v1/主范围各真实等级表现.csv',
        '结果/A题/02_化合物风味分析/因果证据补强_v2/第二问Top3_含因果证据边界.csv',
        '结果/A题/03_生成迁移/有界对照_v2/统一留出评价.csv',
        '结果/A题/03_生成迁移/延续创新_v2/方法对照.csv',
        '结果/A题/03_生成迁移/延续创新_v2/等代价汇总.csv',
        '结果/A题/03_生成迁移/延续创新_v2/按源谱完整性敏感性.csv',
        '结果/A题/03_生成迁移/延续创新_v2/独立核验.json',
        '结果/A题/03_生成迁移/延续创新_v2/延续任务验收.json',
        '结果/A题/03_生成迁移/题意与阈值复审_v1/阈值分母与未知项汇总.csv',
        '代码/A题/README.md','文档/03_第三问/README.md','文档/00_综合规划与审查/README.md']
    sources=[]
    for name in source_names:
        p=ROOT/name
        assert p.is_file(),name
        sources.append(dict(path=name,size=p.stat().st_size,sha256=sha256(p)))
    state=json.loads((ROOT/source_names[8]).read_text(encoding='utf8'))
    evidence=[]
    for key,rec in state['stage_evidence'].items():
        p=ROOT/rec['verification'];j=json.loads(p.read_text(encoding='utf8'))
        evidence.append(dict(stage=key,hash_match=sha256(p)==rec['sha256'],verification_passed=j.get('passed'),path=rec['verification']))
    assert all(e['hash_match'] and e['verification_passed'] for e in evidence)
    main=ROOT/source_names[3];active=ROOT/source_names[4]
    def normalize(p):
        return re.sub(r'(?<=\]\()([^\)]+)(?=\))',lambda m:str((p.parent/m[1]).resolve()) if not m[1].startswith(('http','#')) else m[1],p.read_text(encoding='utf8'))
    assert normalize(main)==normalize(active)
    paper=main.read_text(encoding='utf8');abstract=paper.split('# 摘要')[1].split('# 1 ')[0]
    assert '65.53%' in abstract and '22/22' in abstract
    generation=pd.read_csv(ROOT/source_names[12])
    support=generation.groupby(['style','method']).agg(folds=('run','size'),
        candidate_reject_rate=('calibrated_candidate_reject_rate','mean'),
        real_heldout_reject_rate=('calibrated_heldout_reject_rate','mean'),near_copy_rate=('near_copy_rate','mean'),
        mean_n_heldout=('n_heldout','mean')).reset_index()
    write_csv(support,OUT/'生成合理性补充审查.csv')
    q2=pd.read_csv(ROOT/source_names[11]);assert len(q2)==150 and q2.target.nunique()==50
    assert q2.groupby('target')['rank'].apply(lambda s:sorted(s.tolist())==[1,2,3]).all()
    freqs=q2[q2.target.isin(['acidity','X4vg','bitternes','alcohol','dms'])][['target','rank','feature','frequency_200','frequency_1000']]
    write_csv(freqs,OUT/'正文代表性Top3频率对照.csv')
    metrics=pd.read_csv(ROOT/source_names[9]);q1=metrics[(metrics.scope=='Aroma_Taste_45')&(metrics.model=='selected')].iloc[0]
    eq=pd.read_csv(ROOT/source_names[14]);q3=eq[(eq.scope=='heldout')&(eq.cost_weight==1)].iloc[0]
    headings=[dict(line=i,text=line) for i,line in enumerate(paper.splitlines(),1) if line.startswith('#') or '【待补' in line]
    write_csv(pd.DataFrame(headings),OUT/'正文审查位置索引.csv')
    report=ROOT/'文档/00_综合规划与审查/A题_全文评审视角综合审查与题意对照_20261026.md'
    text=report.read_text(encoding='utf8')
    requirement_ids=re.findall(r'^\| (R\d{2}) \|',text,re.M)
    issue_ids=re.findall(r'^\| ([HML]\d{2}) \|',text,re.M)
    assert requirement_ids==[f'R{i:02}' for i in range(1,27)]
    assert issue_ids==[f'H{i:02}' for i in range(1,8)]+[f'M{i:02}' for i in range(1,11)]+[f'L{i:02}' for i in range(1,4)]
    link_count=0
    for dest in re.findall(r'\]\(([^)]+)\)',text):
        if dest.startswith(('http','#')):continue
        assert (report.parent/unquote(dest.split('#')[0])).resolve().exists(),dest
        link_count+=1
    dump_json(OUT/'审查依据.json',dict(review_type='evidence_inventory_and_reviewer_assessment_not_full_model_rerun',
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_files=sources,verified_stage_records=evidence,active_paper_synchronized=True,
        abstract_already_contains_qp_gain=True,
        q1_primary_mae=float(q1.mae_0_6),q1_primary_grade_accuracy=float(q1.grade_accuracy),
        q2_evidence_counts=q2.evidence_1000.value_counts().to_dict(),q2_chemical_support=q2.chemical_support.value_counts().to_dict(),
        q3_equal_cost_mean_reduction=float(q3.distance_reduction),q3_equal_cost_gain_percentage_points=float(q3.gain*100),
        physical_feasibility_verified=state['q3_physical_feasibility_verified'],submission_ready=state['submission_ready'],
        review_document=report.relative_to(ROOT).as_posix(),review_document_sha256=sha256(report),
        requirement_count=len(requirement_ids),issue_counts={'high':7,'medium':10,'low':3},review_local_links=link_count,
        source_checks_passed=True,does_not_mean_all_requirements_satisfied=True,
        script_sha256=sha256(Path(__file__))))
    print('证据核对通过；已记录原题、当前正文、Deepseek v4及阶段核验快照。')

if __name__=='__main__':main()
