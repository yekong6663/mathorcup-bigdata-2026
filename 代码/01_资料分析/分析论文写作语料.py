"""核对论文原件、检索40篇语料，并从12篇原PDF读取摘要/目录/正文作为写作证据。"""
from pathlib import Path
from urllib.parse import quote
from collections import Counter
import json,re,hashlib
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[2]
STUDY=ROOT/'学习';OUT=STUDY/'10_论文写作风格模型';OUT.mkdir(exist_ok=True)
papers=json.loads((STUDY/'论文索引.json').read_text(encoding='utf-8'))+json.loads((STUDY/'早年论文索引.json').read_text(encoding='utf-8'))
meta=json.loads((STUDY/'00_来源与官方资料'/'论文文件校验.json').read_text(encoding='utf-8'))+json.loads((STUDY/'00_来源与官方资料'/'早年论文文件校验.json').read_text(encoding='utf-8'))
hashes={m['file']:m['sha256'] for m in meta}
selected={(2021,1),(2021,2),(2022,2),(2022,4),(2022,8),(2023,1),(2023,5),(2023,8),(2024,2),(2024,6),(2025,3),(2025,7)}
patterns=['针对问题','首先','其次','最后','问题分析','模型假设','符号说明','数据预处理','模型评价','参考文献','交叉验证','消融','鲁棒','显著','创新']
counts=Counter();evidence=[];inventory=[]
for d in sorted(papers,key=lambda d:(d['year'],d['number'])):
    p=STUDY/d['pdf'];assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[p.name]
    t=(STUDY/'02_论文文本'/p.with_suffix('.txt').name).read_text(encoding='utf-8')
    # 这是全文检索命中，包含目录/附录/代码/引文，不当作写作质量或模型采用率。
    for term in patterns:counts[term]+=term in t
    inventory.append({'year':d['year'],'number':d['number'],'category':d['category'],'title':d['title'],'pdf':d['pdf'],'pages':d['pages'],'sha256':hashes[p.name]})
    if (d['year'],d['number']) not in selected:continue
    reader=PdfReader(p)
    chosen=[1,2]
    # 使用全文页码索引定位正文中的方法/验证/参考文献，排除前几页目录。
    pages=re.split(r'--- PDF第\d+页 ---',t)[1:]
    for term in ['数据预处理','模型的建立','模型建立','模型检验','消融','模型评价','参考文献']:
        candidates=[i+1 for i,page in enumerate(pages) if i>=3 and term in page and not re.search(r'\.{8,}',page)]
        if candidates:chosen.append(candidates[0])
    extracts=[]
    for num in sorted(set(chosen)):
        raw=(reader.pages[num-1].extract_text() or '').encode('utf-8','replace').decode('utf-8')
        extracts.append({'pdf_page':num,'text':raw[:2600]})
    evidence.append({**inventory[-1],'read_pages':extracts})
    print(f"核读 {d['year']}-{d['number']:02d}: PDF页 "+','.join(str(x['pdf_page']) for x in extracts),flush=True)
report={'date':'2026-10-22','root_pdf_count_at_start':sum(not p.is_relative_to(OUT) for p in ROOT.rglob('*.pdf')),'root_docx_count_at_start':sum(not p.is_relative_to(OUT) for p in ROOT.rglob('*.docx')),'paper_count':len(papers),'representative_pdf_count':len(evidence),'analysis_scope':'40篇全文检索与现有笔记；12篇从PDF重新读取摘要、目录及选定正文页。未重跑模型，不把检索命中作为风格质量评价。','keyword_document_hits':dict(counts),'inventory':inventory,'evidence':evidence}
(OUT/'语料分析记录.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
lines=['# 写作风格模型：语料与证据','','本次起始清点：59个PDF（40篇优秀论文+18份获奖名单+1份格式规范），2个Word文件（模板及承诺书），没有将名单或模板计为论文。','','分析范围：核对40篇原文哈希并全文检索；重新读取12篇原PDF的摘要、目录和指定正文页。PDF页码为文件物理页码，可能与正文页码不同；公式失真处以PDF为准。','','## 重新核读的12篇代表论文','','| 编号 | 类型 | 原文 | 本次读取PDF页码 |','|---|---|---|---|']
for d in evidence:
    lines.append(f"| {d['year']}-{d['number']:02d} | {d['category']} | [{d['title']}](../{quote(d['pdf'])}) | {','.join(str(x['pdf_page']) for x in d['read_pages'])} |")
lines+=['','## 全文检索命中篇数（分母40）','','统计包含目录、附录、代码和参考文献，只作检索线索，不代表模型实际采用率或写作规范遵循率。','','| 检索词 | 命中篇数 |','|---|---|']
for k,v in counts.items():lines.append(f'| {k} | {v}/40 |')
lines+=['','## 全部论文文件清单','','| 编号 | 分类 | 原文 | 页数 |','|---|---|---|---|']
for d in inventory:lines.append(f"| {d['year']}-{d['number']:02d} | {d['category']} | [{d['title']}](../{quote(d['pdf'])}) | {d['pages']} |")
(OUT/'语料与证据索引.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
print(json.dumps({'paper_count':len(papers),'representative_pdf_count':len(evidence),'keyword_document_hits':dict(counts)},ensure_ascii=False))
