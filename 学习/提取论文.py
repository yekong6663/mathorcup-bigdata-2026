from pathlib import Path
import zipfile,json,hashlib
from pypdf import PdfReader
R=Path(__file__).resolve().parent
out=R/'01_论文原文'; out.mkdir(exist_ok=True)
txt=R/'02_论文文本'; txt.mkdir(exist_ok=True)
meta=[]
with zipfile.ZipFile(R/'00_来源与官方资料'/'MathorCup大数据竞赛历年优秀论文.zip') as z:
 for n in z.namelist():
  if n.endswith('.pdf') and n[:4] in ['2023','2024','2025']:
   f=out/Path(n).name; f.write_bytes(z.read(n))
   reader=PdfReader(f)
   texts=[(p.extract_text() or '').encode('utf-8','replace').decode('utf-8') for p in reader.pages]
   (txt/(f.stem+'.txt')).write_text('\n'.join(f'\n--- PDF第{i+1}页 ---\n{t}' for i,t in enumerate(texts)),encoding='utf-8')
   meta.append({'file':f.name,'pages':len(texts),'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'first':texts[0]})
(R/'00_来源与官方资料'/'论文文件校验.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
for m in meta:print(m['file'],m['pages'],m['first'][:2400],flush=True)
