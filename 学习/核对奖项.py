from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse,parse_qs
from bs4 import BeautifulSoup
import requests,json,re
from pypdf import PdfReader
R=Path(__file__).resolve().parent; S=R/'00_来源与官方资料'; A=S/'获奖名单';A.mkdir(exist_ok=True)
pages=[(2023,'初赛',15623),(2023,'复赛',17918),(2024,'初赛',26661),(2024,'复赛',27559),(2025,'初赛',37160),(2025,'复赛',38734)]
def collect(item):
 y,stage,i=item;url=f'https://m.saikr.com/contest/notice_detail/{i}'
 r=requests.get(url,timeout=50);r.raise_for_status();r.encoding='utf-8'
 (A/f'{y}{stage}公告.html').write_text(r.text,encoding='utf-8');s=BeautifulSoup(r.text,'html.parser')
 (A/f'{y}{stage}公告.txt').write_text(s.get_text('\n',strip=True),encoding='utf-8')
 links=[]
 for a in s.select('a[href]'):
  u=a['href']
  if 'redirect_outside_page' in u:u=parse_qs(urlparse(u).query).get('url',[u])[0]
  if '.pdf' not in u.lower() or 'publicqn.saikr.com' not in u:continue
  fn=parse_qs(urlparse(u).query).get('attname',[str(y)+stage+Path(urlparse(u).path).name])[0]
  if not any(k in fn for k in ['成绩','获奖','名单']):continue
  p=A/fn
  try:
   if not p.exists():q=requests.get(u,timeout=90);q.raise_for_status();p.write_bytes(q.content)
   txt='\n'.join(x.extract_text() or '' for x in PdfReader(p).pages)
   (A/(p.stem+'.txt')).write_text(txt,encoding='utf-8',errors='replace')
   links.append({'year':y,'stage':stage,'notice':url,'url':u,'file':fn})
  except Exception as e: print('ERROR',fn,str(e),flush=True)
 return links
with ThreadPoolExecutor(max_workers=6) as ex: res=[x for group in ex.map(collect,pages) for x in group]
(A/'名单来源.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
ids={}
for p in (R/'02_论文文本').glob('*.txt'):
 t=p.read_text(encoding='utf-8');m=re.search(r'MCB\s*\d+',t)
 ids[p.name]=m.group(0).replace(' ','') if m else None
for fn,team in sorted(ids.items()):
 print('\nPAPER',fn,team,flush=True)
 if not team:continue
 for source in res:
  t=(A/(Path(source['file']).stem+'.txt')).read_text(encoding='utf-8')
  lines=t.splitlines()
  for j,line in enumerate(lines):
   if team in line:print(source['stage'],source['file'],' | '.join(lines[max(0,j-1):j+14]),flush=True)
