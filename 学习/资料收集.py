from pathlib import Path
import requests, zipfile, json
from bs4 import BeautifulSoup
from urllib.parse import urlparse, parse_qs
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parent
S=ROOT/'00_来源与官方资料'
S.mkdir(exist_ok=True)
pages={
 '2026赛事主页':'https://m.saikr.com/vse/bigdata2026',
 '2026优秀论文发布':'https://m.saikr.com/contest/notice_detail/47866',
 '2026历年赛题发布':'https://m.saikr.com/contest/notice_detail/47822',
 '2026论文格式及模板发布':'https://m.saikr.com/contest/notice_detail/49567',
 '2026AI使用规定':'https://m.saikr.com/contest/notice_detail/49194',
 '2026模拟题发布':'https://m.saikr.com/contest/notice_detail/48820',
}
def page(item):
 name,url=item
 r=requests.get(url,timeout=50);r.raise_for_status();r.encoding='utf-8'
 (S/(name+'.html')).write_text(r.text,encoding='utf-8')
 soup=BeautifulSoup(r.text,'html.parser')
 (S/(name+'.txt')).write_text(soup.get_text('\n',strip=True),encoding='utf-8')
 links=[]
 for a in soup.select('a[href]'):
  u=a['href']
  if 'redirect_outside_page' in u: u=parse_qs(urlparse(u).query).get('url',[u])[0]
  if 'publicqn.saikr.com' in u and any(x in u.lower() for x in ['.zip','.pdf','.docx']):links.append({'text':a.get_text(strip=True),'url':u})
 return name,{'url':url,'attachments':links}
with ThreadPoolExecutor(max_workers=5) as ex: manifest=dict(ex.map(page,pages.items()))
(S/'官方来源索引.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
for name,p in manifest.items():
 print(name,p['attachments'],flush=True)
 if name not in ['2026优秀论文发布','2026论文格式及模板发布']: continue
 for i,a in enumerate(p['attachments']):
  q=parse_qs(urlparse(a['url']).query)
  fn=q.get('attname',[name+'_'+str(i)+Path(urlparse(a['url']).path).suffix])[0]
  out=S/fn
  if not out.exists():
   print('Downloading',fn,flush=True)
   r=requests.get(a['url'],timeout=180);r.raise_for_status();out.write_bytes(r.content)
  print(fn,out.stat().st_size,flush=True)
  if out.suffix=='.zip':
   with zipfile.ZipFile(out) as z:
    info=[{'name':n.filename,'size':n.file_size} for n in z.infolist()]
    (S/'论文压缩包目录.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(info,ensure_ascii=False),flush=True)
