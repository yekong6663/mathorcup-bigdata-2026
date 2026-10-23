"""下载官方公开论文包、列清单、按白名单提取PDF；不执行压缩包内程序。"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import re
import subprocess
import requests
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / '学习/11_扩展论文学习'
SOURCES = [
    {'id': 'bigdata2020A', 'competition': '大数据竞赛', 'year': 2020, 'track': 'A',
     'page': 'https://mathorcup.org/detail/2394',
     'url': 'https://files.mathorcup.org/uploads/files/20221124/1669255340770816.rar'},
    {'id': 'bigdata2020B', 'competition': '大数据竞赛', 'year': 2020, 'track': 'B',
     'page': 'https://mathorcup.org/detail/2394',
     'url': 'https://files.mathorcup.org/uploads/files/20221124/1669255342510947.rar'},
    {'id': 'regular', 'competition': '普通MathorCup',
     'page': 'https://m.saikr.com/contest/notice_detail/39400',
     'url': 'https://publicqn.saikr.com/2026/02/09/contest/a2314c164af9390e586c10b7b2e074051770637499572.rar'},
]

def download(source):
    folder = OUT / '00_来源'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (source['id']+'.rar')
    if not target.exists():
        temp = target.with_suffix('.tmp')
        with requests.get(source['url'], timeout=(20, 90), stream=True) as response:
            response.raise_for_status()
            with temp.open('wb') as stream:
                for chunk in response.iter_content(1024*1024):
                    stream.write(chunk)
            size = response.headers.get('Content-Length')
            if size is not None:
                assert temp.stat().st_size == int(size), '下载长度不符'
        assert temp.read_bytes()[:4] in [b'Rar!', b'PK\x03\x04'], '不是受支持的压缩包'
        temp.replace(target)
    record = dict(source, file=target.relative_to(OUT).as_posix(), bytes=target.stat().st_size,
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(), accessed='2026-10-23',
        rights='官方仅供赛题学习参考，禁止抄袭；论文权利归原权利人，不新增开源许可。')
    print('下载校验完成：'+source['id']+' '+str(record['bytes']), flush=True)
    return record

def members(source):
    path = OUT/'00_来源'/(source['id']+'.rar')
    result = subprocess.run(['tar', '-tf', str(path)], capture_output=True, check=True)
    try:
        names = result.stdout.decode('utf-8', errors='strict').splitlines()
    except UnicodeDecodeError:
        names = result.stdout.decode('gb18030', errors='strict').splitlines()
    return [dict(source_id=source['id'], competition=source['competition'], member=n)
        for n in names if n.lower().endswith('.pdf')]

parser = argparse.ArgumentParser()
parser.add_argument('action', choices=['download', 'inventory', 'extract'])
args = parser.parse_args()
if args.action == 'download':
    with ThreadPoolExecutor(max_workers=3) as executor:
        records = list(executor.map(download, SOURCES))
    (OUT/'00_来源/来源记录.json').write_text(json.dumps(records, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
elif args.action == 'inventory':
    records = [r for s in SOURCES for r in members(s)]
    (OUT/'00_来源/压缩包论文清单.json').write_text(json.dumps(records, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    for s in SOURCES:
        names = [r['member'] for r in records if r['source_id'] == s['id']]
        print(s['id'], len(names))
        print('\n'.join(names))
else:
    records = json.loads((OUT/'00_来源/压缩包论文清单.json').read_text(encoding='utf-8'))
    ordinal = {'第十一届': 2021, '第十二届': 2022, '第十三届': 2023, '第十四届': 2024, '第十五届': 2025}
    def extract(record):
        member = record['member']
        assert not member.startswith(('/', '\\')) and '..' not in Path(member).parts and ':' not in member
        if record['source_id'] == 'regular':
            year = ordinal[member.split('/')[0]]
            match = re.search(r'([A-D])题优秀论文[-]?(\d)', member)
            track, number = match.group(1), int(match.group(2))
            paper_id = f'MC{year}-{track}-{number:02}'
            rel = Path('01_论文原文/普通赛')/str(year)/(paper_id+'.pdf')
        else:
            year, track = 2020, record['source_id'][-1]
            number = int(re.search(r'(\d)\.pdf$', member).group(1))
            paper_id = f'BD2020-{track}-{number:02}'
            rel = Path('01_论文原文/大数据赛2020')/(paper_id+'.pdf')
        target = OUT/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        # 只读标准输出，不允许压缩包指定落盘路径或执行文件。
        if not target.exists():
            raw = OUT/'00_来源'/(record['source_id']+'.rar')
            data = subprocess.run(['tar','-xOf',str(raw),'--',member],check=True,capture_output=True).stdout
            assert data.startswith(b'%PDF-'), '成员不是PDF'
            target.write_bytes(data)
        pdf = PdfReader(target)
        text_file = OUT/'02_论文文本'/(paper_id+'.txt')
        text_file.parent.mkdir(exist_ok=True)
        if not text_file.exists():
            texts = [(p.extract_text() or '').encode('utf-8','replace').decode('utf-8') for p in pdf.pages]
            text_file.write_text('\n'.join(f'\n--- PDF第{i+1}页 ---\n{t}' for i,t in enumerate(texts)), encoding='utf-8')
        first = (pdf.pages[0].extract_text() or '').encode('utf-8','replace').decode('utf-8')
        meta = dict(record,id=paper_id,year=year,track=track,number=number,pages=len(pdf.pages),
            pdf=rel.as_posix(),text=text_file.relative_to(OUT).as_posix(),
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),first_page=first,
            award='官方优秀论文合集收录；具体奖项等级尚未逐队核实',study='已下载及提取全文，待逐篇深读')
        print('提取完成：'+paper_id+' '+str(len(pdf.pages))+'页',flush=True)
        return meta
    with ThreadPoolExecutor(max_workers=3) as executor:
        extracted = sorted(executor.map(extract, records), key=lambda r:r['id'])
    (OUT/'论文索引.json').write_text(json.dumps(extracted, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
