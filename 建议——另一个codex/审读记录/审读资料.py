"""Codex（OpenAI）辅助编写，2026-10-26。
只读审读来源，刷新本文件夹内的覆盖记录；不重训或改写原有实验。
实际模型标识以本次会话界面和交互记录为准。
"""
from pathlib import Path
import hashlib, json, re, collections
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
LEARN = ROOT / '学习'

def read(p):
    return p.read_text(encoding='utf-8-sig')

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def rel(p):
    return p.relative_to(ROOT).as_posix()

def evidence(text, pattern, limit=3, width=170):
    matches = []
    for m in re.finditer(pattern, text, re.I):
        prefix = text[:m.start()]
        pages = re.findall(r'---\s*PDF第(\d+)页\s*---', prefix)
        matches.append({'pdf_page': int(pages[-1]) if pages else None,
                        'text': re.sub(r'\s+', ' ', text[max(0,m.start()-35):m.end()+width])})
        if len(matches) >= limit:
            break
    return matches

patterns = {
    '逐问组织': r'针对问题', '问题分析': r'问题分析', '模型假设': r'模型假设',
    '符号说明': r'符号说明', '数据预处理': r'数据预处理', '交叉验证': r'交叉验证',
    '消融': r'消融', '敏感性': r'敏感性', '稳定性': r'稳定性', '鲁棒': r'鲁棒',
    '模型评价': r'模型评价', '优缺点': r'优[、，,]?缺点', '参考文献': r'参考文献',
    '图': r'图\s*\d', '表': r'表\s*\d',
}
records=[]
for idx, base, group in [
    (LEARN/'论文索引.json',LEARN,'大数据'),
    (LEARN/'早年论文索引.json',LEARN,'大数据'),
    (LEARN/'11_扩展论文学习/论文索引.json',LEARN/'11_扩展论文学习',None),
]:
    for item in json.loads(read(idx)):
        pdf=base/item['pdf']
        txt=base/item.get('text', '02_论文文本/'+pdf.stem+'.txt')
        text=read(txt)
        paper_group=group or ('大数据' if item.get('competition')=='大数据竞赛' else '普通赛')
        ident=item.get('id',f"{item['year']}-{item['number']:02}")
        note=base/item['note'] if item.get('note') else None
        note_text=read(note) if note else ''
        reader=PdfReader(pdf)
        records.append({
            'id':ident,'group':paper_group,'year':item['year'],'title':item.get('title',pdf.stem),
            'pdf':rel(pdf),'pdf_sha256':digest(pdf),'pages':len(reader.pages),
            'text':rel(txt),'text_sha256':digest(txt),'text_chars':len(text),
            'note':rel(note) if note else None,'note_chars':len(note_text),
            'award':item.get('award','未核实'),
            'models':item.get('models',[]),'flow':item.get('flow',''),
            'existing_review':item.get('review',''),
            'keyword_hits':{k:bool(re.search(v,text,re.I)) for k,v in patterns.items()},
            'abstract_excerpt':re.sub(r'\s+',' ',text[:2100]),
            'method_evidence':evidence(text,r'交叉验证|敏感性|稳定性|消融|鲁棒|模型评价|数据预处理',5),
            'conclusion_evidence':evidence(text,r'模型的优|模型优|模型评价|模型推广|结论',3),
            'note_excerpt':note_text[:2100],
        })

assert len(records)==99 and sum(x['group']=='大数据' for x in records)==49
assert len({x['pdf_sha256'] for x in records})==99
all_pdf={rel(p) for d in [LEARN/'01_论文原文',LEARN/'11_扩展论文学习/01_论文原文'] for p in d.rglob('*.pdf')}
assert all_pdf=={x['pdf'] for x in records},'存在未纳入的论文PDF'

learning=[]
for p in sorted(LEARN.rglob('*.md')):
    text=read(p)
    learning.append({'path':rel(p),'sha256':digest(p),'chars':len(text),
                     'headings':re.findall(r'^#{1,3}\s+(.+)',text,re.M),
                     'excerpt':text[:1000]})
solutions=[]
for p in sorted((ROOT/'文档').rglob('*.md')):
    text=read(p)
    solutions.append({'path':rel(p),'sha256':digest(p),'chars':len(text),
                      'headings':re.findall(r'^#{1,3}\s+(.+)',text,re.M),
                      'evidence':evidence(text,r'核心结论|仍未|仍缺|未完成|不足|关键结论|建议|MAE|65.5318',8,130)})

summary={g:{'papers':sum(x['group']==g for x in records),
             'keyword_hits':{k:sum(x['group']==g and x['keyword_hits'][k] for x in records) for k in patterns}}
         for g in ['大数据','普通赛']}
result={'date':'2026-10-26','mode':'全部99篇既有全文文本扫描、PDF页数/哈希核对，重点论文关键页复核；非99篇逐页视觉精读或原实验复现',
        'summary':summary,'papers':records,'learning_records':learning,'solutions':solutions}
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'全文审读索引.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')

lines=['# 全文审读覆盖清单','',
       '日期：2026-10-26。目录实际为“学习”；现有解题材料实际为“文档／代码／结果”。',
       '',f'已逐一纳入99篇PDF及对应全文文本：2020—2025年大数据赛49篇、普通赛50篇；配套逐篇笔记52份。学习目录全部Markdown {len(learning)}份、现有方案Markdown {len(solutions)}份已读取建索引。',
       '', '全量覆盖指完整文本扫描与来源核对；重点章节另外审读。全文扫描不等于99篇逐页视觉精读，更不等于复现。普通赛只作方法迁移补充，不混入大数据赛偏好统计。',
       '', '## 大数据赛49篇逐篇清单','', '| 编号 | 年份/题型 | 原文 | 页数 | 配套笔记 |','|---|---|---|---:|---|']
for r in sorted(records,key=lambda x:x['id']):
    if r['group']!='大数据':continue
    link='[笔记](<../../'+r['note']+'>)' if r['note'] else '无独立逐篇笔记；仅索引/全文'
    lines.append(f"| {r['id']} | {r['year']} | [{r['title'].replace('|','／')}](<../../{r['pdf']}>) | {r['pages']} | {link} |")
lines+=['','## 全文关键词命中统计','','仅表示提取全文中出现，含目录/代码/参考文献；不代表真实采用率、质量评价或评委权重。','', '| 关键词 | 大数据赛（分母49） | 普通赛（分母50） |','|---|---:|---:|']
for k in patterns:lines.append(f"| {k} | {summary['大数据']['keyword_hits'][k]}/49 | {summary['普通赛']['keyword_hits'][k]}/50 |")
lines+=['','## 全部学习记录','','下列文件均完整读入索引，不将自动生成笔记当作独立评委意见。','']
for r in learning:lines.append(f"- [{Path(r['path']).name}](<../../{r['path']}>)（{r['chars']}字符）")
lines+=['','## 已有方案审读范围','','方案历史版本与最新实验分层处理；数据和代码的关键路径另行核对。','']
for r in solutions:lines.append(f"- [{Path(r['path']).name}](<../../{r['path']}>)（{r['chars']}字符）")
(OUT/'全文审读覆盖清单.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({'papers':len(records),'summary':summary,'learning_md':len(learning),'solution_md':len(solutions),'chars':sum(x['text_chars'] for x in records)},ensure_ascii=False))
