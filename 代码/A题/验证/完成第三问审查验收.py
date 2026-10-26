"""收尾公式及零步解释，验收四项审查任务，不重训或覆盖历史实验。"""
from pathlib import Path
import sys,json,re,os,difflib,subprocess
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,git_head

assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
out=ROOT/'结果/A题/03_生成迁移/审查任务最终验收_v1'
if out.exists():raise FileExistsError(out)
source=ROOT/'结果/A题/03_生成迁移/题意与阈值复审_v1'
audit=json.loads((source/'复审核验.json').read_text(encoding='utf-8'))
assert audit['passed']
updated_advice={}
for p,h in audit['source_hashes'].items():
    current=sha256(ROOT/p)
    if p=='Deepseek 的建议/09_推进思路系统性复审.md' and current!=h:
        assert '整体推进思路系统性复审（v3' in (ROOT/p).read_text(encoding='utf-8')
        updated_advice[p]={'previous_sha256':h,'reviewed_v3_sha256':current,
            'disposition':'v3_reviewed_in_final_acceptance_document_not_an_experiment_input_change'}
    else:assert current==h,p
for p,h in audit['artifacts'].items():assert sha256(source/p)==h,p
assert sha256(ROOT/'代码/A题/验证/第三问题意与阈值分母复审.py')==audit['code_sha256']
cp=ROOT/'文档/04_写作与图表/论文正文_三问整合稿_v0.2.md'
ap=ROOT/'Deepseek 的建议/07_论文正文初稿v0.1.md'
qp=ROOT/'文档/03_第三问/A题_原量表画像与保守迁移结果.md'
rp=ROOT/'文档/00_综合规划与审查/A题_第三问逐段审查与三问闭环复核_20261026.md'
done=ROOT/'文档/00_综合规划与审查/A题_第三问审查任务完成验收.md'
canonical=cp.read_text(encoding='utf-8');before=ap.read_text(encoding='utf-8')
def to_active(text):
    def link(m):
        lead,target=m.groups()
        if re.match(r'https?://|#',target):return m.group(0)
        return lead+os.path.relpath((cp.parent/target).resolve(),ap.parent).replace('\\','/')+')'
    return re.sub(r'(\]\()([^\n)]+)\)',link,text)
assert to_active(canonical)==before,'出现用户额外修改，不直接覆盖'
replacements={
    r'W_1(a_l^\mathsf TU_Q,a_l^\mathsf TU_R)':r'W_1(U_Qa_l,U_Ra_l)',
    '评价统一使用原附件坐标的训练中位数填补与标准化，不在各生成器自身的潜空间分别评分。':
        '评价统一使用原附件坐标的训练中位数填补与标准化，不在各生成器自身的潜空间分别评分。U_Q、U_R分别为按样本行排列的生成和留出标准化矩阵，列数均为231；a_l为231维单位列向量。W₁以相应列向量所定义的经验分布为计算对象。',
    '训练风格内潜残差协方差向对角矩阵收缩，权重为0.5，并加微小正定项。':
        '其中n_s为该风格的训练样本数，μ̂_s为该风格训练潜坐标均值，μ̂为全部训练样本潜坐标均值。训练风格内潜残差协方差向对角矩阵收缩，权重为0.5，并加微小正定项。',
    '并以较小a打破并列。F为空时返回失败；若仅a=0通过，返回“无非零迁移候选”。':
        '并以较小a打破并列。F为空时返回无合格候选的失败状态；当a*=0时，现有实现通过selected_step=0标识未迁移。应再区分仅零步可行与非零候选可行但目标函数更偏好零步两种情况，不能仅凭选中零步断言没有可行非零解。'
}
for p in [cp,qp]:
    text=p.read_text(encoding='utf-8')
    for a,b in replacements.items():
        assert text.count(a)==1,(p,a)
        text=text.replace(a,b)
    alignment='''为避免主结果与分项对照混用，固定以下口径：

| 结果身份 | 锁定与裁剪 | 步长规则 | 来源评价单位 | 平均潜目标下降 |
|---|---|---|---|---:|
| 唯一主结果 | 范围裁剪、4项缺陷及5项派生锁定 | 五步网格，λ=1选优 | 22次，来自11款×2轮 | 57.4384% |
| 分项对照 | 同上 | 固定a=1 | 同上 | 57.5291% |
| 分项对照 | 范围裁剪、仅4项缺陷锁定 | 固定a=1 | 同上 | 61.2174% |

各行下降率均逐来源计算再平均；88项阈值情景、52项可判定等是约束覆盖计数，不是下降率的分母。所有主候选均未用五项预测缺陷不升条件进行选择，该条件只用于主结果冻结后的额外诊断。

'''
    marker='保守主策略与中心路径相差约4.55个百分点'
    assert text.count(marker)==1
    text=text.replace(marker,alignment+marker)
    text=text.replace('\n\n\n','\n\n')
    p.write_text(text,encoding='utf-8',newline='\n')
canonical=cp.read_text(encoding='utf-8');after=to_active(canonical)
ap.write_text(after,encoding='utf-8',newline='\n')
patchpath=ROOT/'文档/04_写作与图表/论文第三问最终验收修订.patch'
patchpath.write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),
    fromfile='a/Deepseek 的建议/07_论文正文初稿v0.1.md',tofile='b/Deepseek 的建议/07_论文正文初稿v0.1.md')),encoding='utf-8',newline='\n')
subprocess.run(['git','apply','--reverse','--check','--',str(patchpath)],cwd=ROOT,check=True)

# 实际保存的64方向与候选矩阵维数验证，不重新生成样本。
arr=np.load(ROOT/'结果/A题/03_生成迁移/有界对照_v2/候选谱.npz')
vectors=arr['projections'];spectra=arr['spectra']
assert vectors.shape==(231,64) and spectra.shape==(6300,231)
assert np.max(np.abs(np.linalg.norm(vectors,axis=0)-1))<1e-12
np.testing.assert_allclose(spectra[:3]@vectors[:,0],np.array([np.dot(row,vectors[:,0]) for row in spectra[:3]]),rtol=1e-12,atol=1e-12)
statepath=ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json'
state=json.loads(statepath.read_text(encoding='utf-8'))
for evidence in state['stage_evidence'].values():
    assert evidence['execution_state'] in {'not_started','executed_unverified','verified','blocked'}
    assert sha256(ROOT/evidence['verification'])==evidence['sha256']
state['requested_review_task']={
    'status':'completed','scope':['q3_paragraph_review_and_revision','q1_q2_q3_consistency_review',
        'execution_path_and_priorities','deepseek_advice_adoption_assessment'],
    'acceptance_document':done.relative_to(ROOT).as_posix(),
    'verification':(out/'最终验收.json').relative_to(ROOT).as_posix(),
    'does_not_imply_full_modeling_task_completed':True}
state['full_task_completed']=False;state['submission_ready']=False
statepath.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
links=0
for p in [cp,ap,qp,rp,done]:
    content=p.read_text(encoding='utf-8')
    for target in re.findall(r'\]\(([^)\n]+)\)',content):
        if target.startswith(('https:','http:','#')):continue
        assert (p.parent/target).resolve().exists(),(p,target)
        links+=1
    if p in [cp,ap,qp]:
        assert r'W_1(U_Qa_l,U_Ra_l)' in content
        assert 'selected_step=0' in content and '不能仅凭选中零步' in content
        assert re.findall(r'^#{2,3} (7\.\d+) ',content,re.M)==[f'7.{i}' for i in range(1,9)]
        assert '| 留出主选22条 | 88 | 52 | 52 | 0 | 36 |' in content
assert to_active(cp.read_text(encoding='utf-8'))==ap.read_text(encoding='utf-8')
out.mkdir(parents=True)
dump_json(out/'最终验收.json',{'passed':True,'review_task_completed':True,'full_modeling_task_completed':False,
    'experiment_source_and_calculation_hashes_unchanged':True,'reviewed_advice_version_updates':updated_advice,
    'projection_dimensions_verified':True,
    'zero_step_explanation_matches_saved_interface':True,'checked_local_links':links,
    'earlier_paths_recomputed':audit['paths_recomputed'],'earlier_threshold_rows_recomputed':audit['rows_recomputed'],
    'earlier_maximum_distance_error':audit['maximum_distance_error'],
    'git_head_before_acceptance':git_head(),'code_sha256':sha256(Path(__file__)),
    'evidence_manifest_sha256':sha256(source/'复审核验.json'),
    'document_sha256':{p.relative_to(ROOT).as_posix():sha256(p) for p in [cp,ap,qp,rp,done]},
    'state_sha256':sha256(statepath)})
print(json.dumps({'review_task_completed':True,'local_links_checked':links,'projection_shape':vectors.shape,
    'full_modeling_task_completed':False,'result':str(out/'最终验收.json')},ensure_ascii=False))
