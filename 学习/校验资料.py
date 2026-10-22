"""Check the material collection, local Markdown links, hashes, and private-remote record."""
from pathlib import Path
from urllib.parse import unquote,urlparse
from collections import Counter
import hashlib,json,re,ast
R=Path(__file__).resolve().parent
recent=json.loads((R/'论文索引.json').read_text(encoding='utf-8'))
early=json.loads((R/'早年论文索引.json').read_text(encoding='utf-8'))
allpapers=recent+early;errors=[]
assert len(recent)==24 and len(early)==16
assert Counter(x['year'] for x in allpapers)=={2021:8,2022:8,2023:8,2024:8,2025:8}
for d in allpapers:
 for field in ['pdf','note']:
  if not (R/d[field]).is_file():errors.append('missing '+d[field])
 checks=['解题框架','写作结构','复核','任务']
 content=(R/d['note']).read_text(encoding='utf-8')
 for term in checks:
  if term not in content:errors.append(f"note section missing: {d['note']} {term}")
meta=json.loads((R/'00_来源与官方资料'/'论文文件校验.json').read_text(encoding='utf-8'))+json.loads((R/'00_来源与官方资料'/'早年论文文件校验.json').read_text(encoding='utf-8'))
pdfs={p.name:p for p in (R/'01_论文原文').rglob('*.pdf')}
for m in meta:
 p=pdfs.get(m['file'])
 if p is None or hashlib.sha256(p.read_bytes()).hexdigest()!=m['sha256']:errors.append('hash mismatch '+m['file'])
for md in [R.parent/'README.md']+list(R.rglob('*.md')):
 t=md.read_text(encoding='utf-8')
 for url in re.findall(r'\]\(([^)]+)\)',t):
  if url.startswith(('https://','http://','#','mailto:')):continue
  dest=unquote(url.split('#')[0]);p=(md.parent/dest).resolve()
  if not p.exists():errors.append(f'broken link {md.name}: {url}')
for py in R.glob('*.py'):
 try:ast.parse(py.read_text(encoding='utf-8'))
 except SyntaxError as e:errors.append(f'syntax {py.name}: {e}')
private=json.loads((R/'00_来源与官方资料'/'仓库状态.json').read_text(encoding='utf-8'))
assert private['private'] is True and private['visibility']=='private'
priority=sum(any(k in d['award'] for k in ['金奖','银奖','铜奖','一等奖']) for d in recent)
report={'date':'2026-10-22','papers':len(pdfs),'notes':len(list((R/'03_逐篇学习笔记').rglob('*.md'))),'recent':len(recent),'earlier':len(early),'priority_award_teams':priority,'hashes_checked':len(meta),'by_year':dict(sorted(Counter(x['year'] for x in allpapers).items())),'remote_private_record':private['private'],'errors':errors,'passed':not errors}
(R/'00_来源与官方资料'/'资料校验报告.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
raise SystemExit(1 if errors else 0)
