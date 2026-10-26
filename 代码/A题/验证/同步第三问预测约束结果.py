"""将固定候选的预测约束失败结果同步到研究正文，不改变主实验数据。"""
from pathlib import Path
import re,os,json,difflib,subprocess

ROOT=Path(__file__).resolve().parents[3]
paragraph='进一步对现有5步网格的110条留出保守路径候选增加“五项预测缺陷均不升高”条件（数值容差10⁻¹⁰）：88条非零候选全部不满足，只有22条零步候选保留。因此，在当前路径和网格内，这一附加条件会使所有来源只能不迁移；它不能被报告为成功的缺陷受控转化。该结论仅针对已算候选和固定预测器，不是全空间不可行性证明，也不是实测感官恶化证明。下一步须在明确物理约束后重新设计搜索方向或用外部实验验证，不能通过放宽措辞消除这一失败结果。'
active=ROOT/'Deepseek 的建议/07_论文正文初稿v0.1.md'
canonical=ROOT/'文档/04_写作与图表/论文正文_三问整合稿_v0.2.md'
patchfile=ROOT/'文档/04_写作与图表/论文三问整合修订.patch'
if paragraph in canonical.read_text(encoding='utf-8'):raise RuntimeError('已经同步，不重复修改')
# 先以精确差分验证并恢复用户原稿，随后立即写入最终版，以保留一份完整前后差分。
subprocess.run(['git','apply','--reverse','--check','--',str(patchfile)],cwd=ROOT,check=True)
subprocess.run(['git','apply','--reverse','--',str(patchfile)],cwd=ROOT,check=True)
original=active.read_text(encoding='utf-8')
for p in [ROOT/'文档/03_第三问/A题_原量表画像与保守迁移结果.md',canonical]:
    text=p.read_text(encoding='utf-8')
    marker='本节属于固定已拟合模型的事后诊断。'
    assert text.count(marker)==1
    text=text.replace(marker,paragraph+'\n\n'+marker)
    p.write_text(text,encoding='utf-8')
sp=ROOT/'文档/03_第三问/A题_第三问补充推导与分项复审.md'
text=sp.read_text(encoding='utf-8').replace('### 4.4 训练秩尺度对照',paragraph+'\n\n[附加预测约束筛查结果](../../结果/A题/03_生成迁移/补充分项复审_v1/交付复核/附加预测缺陷约束筛查.json)。\n\n### 4.4 训练秩尺度对照')
sp.write_text(text,encoding='utf-8')
new=canonical.read_text(encoding='utf-8')
def link(m):
    prefix,target=m.groups()
    if re.match(r'https?://|#',target):return m.group(0)
    return prefix+os.path.relpath((canonical.parent/target).resolve(),active.parent).replace('\\','/')+')'
active_new=re.sub(r'(\]\()([^\n)]+)\)',link,new)
active.write_text(active_new,encoding='utf-8')
patchfile.write_text(''.join(difflib.unified_diff(original.splitlines(True),active_new.splitlines(True),
    fromfile='a/Deepseek 的建议/07_论文正文初稿v0.1.md',tofile='b/Deepseek 的建议/07_论文正文初稿v0.1.md')),encoding='utf-8')
subprocess.run(['git','apply','--reverse','--check','--',str(patchfile)],cwd=ROOT,check=True)
statep=ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json'
state=json.loads(statep.read_text(encoding='utf-8'))
state.update(q3_additional_predicted_defect_constraint_nonzero_feasible_candidates=0,
    q3_additional_constraint_scope='88_positive_candidates_existing_5_step_locked_paths_only',
    current_review='文档/00_综合规划与审查/A题_三问衔接复核与第三问推进交付_20261026.md')
statep.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('已同步88条非零候选全部未通过附加预测缺陷约束的结果；原主实验未改动。')
