"""只读核对明确列入范围的赛题文件，不遍历读取其他说明文档。"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv
import hashlib
import io
import json
import math
import subprocess
import zipfile
import xml.etree.ElementTree as ET
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / '学习/12_赛题资料核对'
OUT.mkdir(parents=True, exist_ok=True)
BASE = ROOT / '赛题'
DENY = ('人工智能', 'AI使用', 'AI 使用')

def permitted(name):
    return not any(word.casefold() in str(name).casefold() for word in DENY)

def decode(raw):
    for enc in ('utf-8-sig', 'gb18030'):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            pass
    return raw.decode('utf-8', errors='replace'), 'utf-8-replace'

def docx_text(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        root = ET.fromstring(z.read('word/document.xml'))
        ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        return '\n'.join(
            ''.join(t.text or '' for t in p.findall('.//w:t', ns))
            for p in root.findall('.//w:p', ns))

records = []
for path in sorted(BASE.rglob('*')):
    if not path.is_file() or not permitted(path.relative_to(BASE)):
        continue
    raw = path.read_bytes()
    stat = path.stat()
    rec = {'path': path.relative_to(ROOT).as_posix(), 'bytes': len(raw),
           'mtime_local': datetime.fromtimestamp(stat.st_mtime, ZoneInfo('Asia/Shanghai')).isoformat(),
           'sha256': hashlib.sha256(raw).hexdigest()}
    ext = path.suffix.lower()
    if ext == '.pdf':
        reader = PdfReader(io.BytesIO(raw))
        rec['pages'] = len(reader.pages)
        rec['text'] = '\n\n'.join(f'--- PDF第{i+1}页 ---\n{p.extract_text() or ""}' for i, p in enumerate(reader.pages))
    elif ext == '.docx':
        rec['text'] = docx_text(raw)
    elif ext == '.txt':
        rec['text'], rec['encoding'] = decode(raw)
    elif ext == '.csv':
        text, enc = decode(raw)
        rows = list(csv.reader(io.StringIO(text)))
        rec.update(encoding=enc, rows_including_headers=len(rows),
                   row_width_counts={str(w): sum(len(r) == w for r in rows) for w in sorted({len(r) for r in rows})},
                   first_rows=rows[:5], last_rows=rows[-2:])
    elif ext == '.xlsx':
        reader_script = Path('C:/Users/PC/.codex/skills/minimax-xlsx/scripts/xlsx_reader.py')
        run = subprocess.run(['python', str(reader_script), str(path), '--json'], capture_output=True)
        text, _ = decode(run.stdout)
        rec['xlsx_structure'] = json.loads(text) if run.returncode == 0 else {'error': decode(run.stderr)[0]}
    elif ext == '.zip':
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            rec['crc_error_member'] = z.testzip()
            members = []
            for member in z.infolist():
                name = member.filename
                if not member.flag_bits & 0x800:
                    try:
                        name = name.encode('cp437').decode('gb18030')
                    except (UnicodeEncodeError, UnicodeDecodeError):
                        pass
                item = {'name': name, 'bytes': member.file_size, 'archive_mtime': list(member.date_time)}
                if permitted(name) and member.file_size < 2_000_000 and Path(name).suffix.lower() in ('.txt', '.md', '.docx', '.pdf'):
                    content = z.read(member)
                    if name.lower().endswith('.docx'):
                        item['text'] = docx_text(content)
                    elif name.lower().endswith('.pdf'):
                        p = PdfReader(io.BytesIO(content))
                        item['text'] = '\n'.join(page.extract_text() or '' for page in p.pages)
                    else:
                        item['text'], item['encoding'] = decode(content)
                members.append(item)
            rec['members'] = members
    elif ext == '.rar':
        run = subprocess.run(['tar', '-tf', str(path)], capture_output=True)
        rec['listing_returncode'] = run.returncode
        listing, enc = decode(run.stdout)
        rec['members'] = listing.splitlines()
        rec['listing_encoding'] = enc
    records.append(rec)

def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    return value

payload = {'checked_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
           'scope': '赛题正文、数据附件、论文格式、模板、承诺书；仅核对资料，不进行建模',
           'file_count': len(records), 'files': records}
(OUT / '本地文件核对记录.json').write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
for rec in records:
    print(rec['path'], rec['mtime_local'], rec.get('pages', ''), rec.get('rows_including_headers', ''))
print('核对记录已写入：', OUT / '本地文件核对记录.json')
