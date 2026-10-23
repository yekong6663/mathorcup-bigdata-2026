"""验证新增原文、重点核读记录、学习笔记和方法推演之间的一致性。"""
from pathlib import Path
from collections import Counter
import ast
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'学习/11_扩展论文学习'
read_pages={
    'BD2020-A-02':[34,35,37], 'BD2020-B-02':[4,5,7,9,10],
    'MC2021-A-02':[7,9,12,14,15,16], 'MC2021-C-03':[6,7,8,9,24,25,26,27],
    'MC2022-B-01':[10,11,12,16,17,18], 'MC2022-D-02':[10,11,12,20],
    'MC2023-A-03':[7,8,16], 'MC2023-B-01':[6,7,10,11],
    'MC2024-A-01':[6,8,10,14,15], 'MC2024-C-01':[9,14,21,22,24,25],
    'MC2025-A-02':[9,10,13,14,15,16,17,20,26,27], 'MC2025-D-02':[20,26,32,33,34],
}
image_pages={'BD2020-A-02':[34],'MC2021-A-02':[9,14,15],'MC2021-C-03':[6,8,9],
    'MC2022-D-02':[11],'MC2023-A-03':[16],'MC2025-D-02':[26]}
papers=json.loads((OUT/'论文索引.json').read_text(encoding='utf-8'))
assert len(papers)==59
assert Counter(p['competition'] for p in papers)=={'大数据竞赛':9,'普通MathorCup':50}
assert len({p['sha256'] for p in papers})==59
evidence=[]
for p in papers:
    source=OUT/p['pdf']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==p['sha256'],p['id']
    assert source.read_bytes().startswith(b'%PDF-')
    assert (OUT/p['text']).is_file()
    if p['id'] in read_pages:
        note=OUT/'03_重点选读'/(p['id']+'.md')
        text=note.read_text(encoding='utf-8')
        assert len(text)>600 and '未' in text and '原文' in text,p['id']
        p['note']=note.relative_to(OUT).as_posix()
        p['read_pages']=read_pages[p['id']]
        p['image_checked_pages']=image_pages.get(p['id'],[])
        p['study']='关键章节与适用条件已核读，已完成对应自构造方法推演；未完成原论文真实数据复现'
        pages=dict(re.findall(r'--- PDF第(\d+)页 ---\n(.*?)(?=\n--- PDF第|\Z)',(OUT/p['text']).read_text(encoding='utf-8'),re.S))
        assert set(read_pages[p['id']])<=set(map(int,pages)),p['id']
        evidence.append({'id':p['id'],'sha256':p['sha256'],'reading_scope':'重点页与关键段落核读，非全篇逐字通读；公式缺失处回看原图。',
            'image_checked_pages':p['image_checked_pages'],'pages':[{'physical_page':n,'extracted_text':pages[str(n)]} for n in p['read_pages']]})
probes=json.loads((OUT/'方法推演结果.json').read_text(encoding='utf-8'))
assert probes['passed']==12 and all(c['通过'] for c in probes['checks'])
assert {c['论文'] for c in probes['checks']}==set(read_pages)
old=json.loads((ROOT/'学习/论文索引.json').read_text(encoding='utf-8'))+json.loads((ROOT/'学习/早年论文索引.json').read_text(encoding='utf-8'))
all_hashes={hashlib.sha256((ROOT/'学习'/p['pdf']).read_bytes()).hexdigest() for p in old}|{p['sha256'] for p in papers}
assert len(old)+len(papers)==99 and len(all_hashes)==99
for md in OUT.rglob('*.md'):
    for dest in re.findall(r'\]\(([^)]+)\)',md.read_text(encoding='utf-8')):
        if dest.startswith(('http://','https://','#')):continue
        # 这两项是本命令写出的产物；写出后另由全库链接检查核验。
        if dest in ['关键页核读记录.json','资料与学习校验报告.json']:continue
        assert (md.parent/dest.split('#')[0]).resolve().exists(),(md.name,dest)
for py in (ROOT/'代码').rglob('*.py'):
    ast.parse(py.read_text(encoding='utf-8'))
(OUT/'论文索引.json').write_text(json.dumps(papers,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(OUT/'关键页核读记录.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
report={'date':'2026-10-23','passed':True,'new_papers':59,'new_hashes_checked':59,
    'total_papers':99,'distinct_hashes':99,'new_papers_by_competition':dict(Counter(p['competition'] for p in papers)),
    'focused_notes':12,'formula_probes':12,'focused_papers_with_full_real_data_reproduction':0,
    'text_mapping_issue_papers':['MC2025-A-01'],
    'scope':'12篇关键页核读及自造性质推演；其他47篇完成题名/题型编目，不能标记为深读。'}
(OUT/'资料与学习校验报告.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
