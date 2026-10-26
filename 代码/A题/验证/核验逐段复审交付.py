"""核对本轮审查证据、分母恒等、文稿同步和链接；不改写历史核验。"""
from pathlib import Path
import sys,json,re,os,subprocess
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json

out=ROOT/'结果/A题/03_生成迁移/题意与阈值复审_v1'
manifest=json.loads((out/'复审核验.json').read_text(encoding='utf-8'))
assert manifest['passed']
assert sha256(ROOT/'代码/A题/验证/第三问题意与阈值分母复审.py')==manifest['code_sha256']
for p,h in manifest['source_hashes'].items():assert sha256(ROOT/p)==h,p
for p,h in manifest['artifacts'].items():assert sha256(out/p)==h,p
df=pd.read_csv(out/'阈值分母与未知项汇总.csv')
assert df.rows.eq(df.applicable+df.unknown).all()
assert df.applicable.eq(df.nonworsening+df.worsening).all()
main=df[df.scope.eq('heldout_selected_lambda1')&df.feature.eq('all')].iloc[0]
assert (main.rows,main.applicable,main.nonworsening,main.worsening,main.unknown)==(88,52,52,0,36)
source=df[df.scope.eq('heldout_center_step1')&df.feature.eq('all')].iloc[0]
assert source.worsening==28 and source.unknown==36
cp=ROOT/'文档/04_写作与图表/论文正文_三问整合稿_v0.2.md'
ap=ROOT/'Deepseek 的建议/07_论文正文初稿v0.1.md'
qp=ROOT/'文档/03_第三问/A题_原量表画像与保守迁移结果.md'
rp=ROOT/'文档/00_综合规划与审查/A题_第三问逐段审查与三问闭环复核_20261026.md'
canonical=cp.read_text(encoding='utf-8')
def replace(m):
    lead,target=m.groups()
    if re.match(r'https?://|#',target):return m.group(0)
    return lead+os.path.relpath((cp.parent/target).resolve(),ap.parent).replace('\\','/')+')'
assert re.sub(r'(\]\()([^\n)]+)\)',replace,canonical)==ap.read_text(encoding='utf-8')
count=0
for p in [cp,ap,qp,rp]:
    content=p.read_text(encoding='utf-8')
    for link in re.findall(r'\]\(([^)\n]+)\)',content):
        if link.startswith(('http:','https:','#')):continue
        assert (p.parent/link).resolve().exists(),(p,link)
        count+=1
    if p!=rp:
        sections=re.findall(r'^#{2,3} (7\.\d+) ',content,re.M)
        assert sections==[f'7.{i}' for i in range(1,9)],(p,sections)
        assert content.index('7.7 分项对照')<content.index('7.8 核验')
        for s in ['| 留出主选22条 | 88 | 52 | 52 | 0 | 36 |','c′≤max(c₀,τ)','\\widehat f_h(x)','并非原题化学超阈约束','(22+11)×2×5=330']:
            assert s in content,(p,s)
        assert '\\widehat f_k' not in content
for s in ['0.456458','0.452765','0.466779','旧Z','题面“约40”']:
    assert s in canonical,s
statepath=ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json'
state=json.loads(statepath.read_text(encoding='utf-8'))
assert not state['full_task_completed'] and not state['submission_ready']
assert state['latest_review']==rp.relative_to(ROOT).as_posix()
for entry in state['stage_evidence'].values():
    assert sha256(ROOT/entry['verification'])==entry['sha256']
    assert entry['execution_state']=='verified'
subprocess.run(['git','apply','--reverse','--check','--','文档/04_写作与图表/论文第三问逐段复审修订.patch'],cwd=ROOT,check=True)
record={'passed':True,'threshold_denominators_verified':True,'current_paper_and_active_draft_agree':True,
    'q3_sections_ordered':True,'q1_q2_q3_scale_boundary_present':True,'checked_local_links':count,
    'stages_with_verified_artifact_hashes':len(state['stage_evidence']),
    'full_physical_feasibility_verified':False,'submission_ready':False,
    'document_sha256':{p.relative_to(ROOT).as_posix():sha256(p) for p in [cp,ap,qp,rp]},
    'state_sha256':sha256(statepath),'code_sha256':sha256(Path(__file__))}
dump_json(out/'文稿与阶段衔接核验.json',record)
print(json.dumps(record,ensure_ascii=False,indent=2))
