"""核查数据结构和官方格式附件版本；所有原文件只读，缓存位于单独目录。"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import struct
import subprocess
import zipfile
import xml.etree.ElementTree as ET
import pandas as pd
import requests
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / '学习/12_赛题资料核对'
CACHE = OUT / '核验缓存'
CACHE.mkdir(parents=True, exist_ok=True)
NS = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
stamp = lambda: datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def xml_docx(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        root = ET.fromstring(z.read('word/document.xml'))
    return '\n'.join(''.join(t.text or '' for t in p.findall('.//w:t', NS)) for p in root.findall('.//w:p', NS))

def decode(raw):
    for enc in ('utf-8-sig', 'gb18030'):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    raise ValueError('无法可靠识别文本编码')

def dbf_summary(raw, encoding='gb18030'):
    count = struct.unpack_from('<I', raw, 4)[0]
    header_len, record_len = struct.unpack_from('<HH', raw, 8)
    fields = []
    for off in range(32, header_len - 1, 32):
        if raw[off] == 13:
            break
        field = raw[off:off+32]
        fields.append({'name_raw': field[:11].split(b'\0')[0].decode(encoding, errors='replace'),
                       'type': chr(field[11]), 'width': field[16], 'decimals': field[17]})
    return {'records': count, 'record_bytes': record_len, 'field_name_encoding': encoding, 'fields': fields}

result = {'checked_at': stamp(), 'A_tables': {}, 'B_archives': [], 'official_versions': []}
a = ROOT / '赛题/A题/附件'
for number in (1, 2, 4, 5, 6, 7):
    df = pd.read_csv(a / f'{number}.csv')
    ids = [c for c in ('beer', 'beer_id', 'tasting_category_fine') if c in df]
    data = {'rows': len(df), 'columns': len(df.columns), 'id_columns': ids,
            'measurement_columns': len(df.columns) - (len(ids) if ids else 1),
            'missing_cells': int(df.isna().sum().sum())}
    if ids:
        data['beer_id_unique'] = int(df['beer_id'].nunique())
        data['beer_unique'] = int(df['beer'].nunique())
        data['beer_id_minmax'] = [int(df['beer_id'].min()), int(df['beer_id'].max())]
        data['numeric_minmax'] = [float(df.drop(columns=ids).min().min()), float(df.drop(columns=ids).max().max())]
    if number in (2, 5):
        values = df.iloc[:, 1:].to_numpy(dtype=float)
        data['max_symmetry_error'] = float(abs(values-values.T).max())
        data['row_column_labels_identical'] = list(df.iloc[:, 0]) == list(df.columns[1:])
    result['A_tables'][f'{number}.csv'] = data
frames = [pd.read_csv(a / f'{n}.csv', dtype={'beer_id': str}) for n in (1, 4, 7)]
result['A_join_check'] = {'beer_order_identical': list(frames[0]['beer']) == list(frames[1]['beer']) == list(frames[2]['beer']),
                         'beer_id_string_unique_counts': {f'{n}.csv': int(df['beer_id'].nunique()) for n,df in zip((1,4,7), frames)}}
book = pd.read_excel(a / '3.xlsx', sheet_name=None, header=None)
result['A_tables']['3.xlsx'] = {'sheets': {name: list(df.shape) for name, df in book.items()},
                                'beer_1_nonempty_cells': [[i+1,j+1,str(v)] for i,row in book['beer_1'].iterrows() for j,v in row.items() if pd.notna(v)],
                                'summary_first_rows': book['summary'].fillna('').astype(str).values.tolist()[:4]}
summary = pd.read_excel(a / '3.xlsx', sheet_name='summary')
result['A_tables']['3.xlsx']['summary_value_cells_all_zero'] = bool((summary.iloc[:, 1:] == 0).all().all())
with zipfile.ZipFile(a / '3.xlsx') as z:
    xml = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
    ns = {'x': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    result['A_tables']['3.xlsx']['sample_formulas'] = [
        {'cell': c.attrib['r'], 'formula': c.find('x:f', ns).text}
        for c in xml.findall('.//x:c', ns) if c.find('x:f', ns) is not None][:5]

for archive in sorted((ROOT / '赛题/B题/附件').glob('*')):
    item = {'archive': archive.name, 'details': []}
    if archive.suffix == '.zip':
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                name = info.filename
                try:
                    if not info.flag_bits & 0x800:
                        name = name.encode('cp437').decode('gb18030')
                except (UnicodeEncodeError, UnicodeDecodeError):
                    pass
                if info.is_dir():
                    continue
                suffix = Path(name).suffix.lower()
                detail = {'name': name, 'archive_mtime': list(info.date_time)}
                if suffix == '.csv':
                    rows = list(csv.reader(io.StringIO(decode(z.read(info)))))
                    detail.update(rows=len(rows), first_rows=rows[:3], last_row=rows[-1])
                    df = pd.DataFrame(rows[1:], columns=rows[0])
                    measures = [c for c in df if c != 'Timestamp' and not c.startswith('QC_')]
                    values = df[measures].apply(pd.to_numeric, errors='coerce')
                    usable = values.notna() & values.ne(9999.9)
                    active = usable.any(axis=1)
                    detail['nonplaceholder_time_range'] = [df.loc[active, 'Timestamp'].iloc[0], df.loc[active, 'Timestamp'].iloc[-1]] if active.any() else []
                    detail['placeholder_9999_9_cells'] = int(values.eq(9999.9).sum().sum())
                elif suffix == '.xlsx':
                    sheets = pd.read_excel(io.BytesIO(z.read(info)), sheet_name=None)
                    detail['sheets'] = {n: {'shape': list(df.shape), 'columns': [str(c) for c in df.columns],
                                            'first_row': df.fillna('').astype(str).iloc[0].tolist(),
                                            'last_row': df.fillna('').astype(str).iloc[-1].tolist()}
                                        for n,df in sheets.items() if len(df)}
                elif suffix == '.doc':
                    target = CACHE / 'B2_数据引用-数据来源.doc'
                    target.write_bytes(z.read(info))
                    import win32com.client
                    word = win32com.client.DispatchEx('Word.Application')
                    word.Visible = False
                    word.DisplayAlerts = 0
                    word.AutomationSecurity = 3
                    doc = None
                    try:
                        doc = word.Documents.Open(str(target), ReadOnly=True, AddToRecentFiles=False)
                        detail['text'] = doc.Content.Text
                    finally:
                        if doc is not None:
                            doc.Close(False)
                        word.Quit()
                elif suffix == '.dbf':
                    cpgs = [m for m in z.infolist() if m.filename.lower().endswith('.cpg')]
                    encoding = decode(z.read(cpgs[0])).strip() if cpgs else 'gb18030'
                    detail['dbf'] = dbf_summary(z.read(info), encoding)
                elif suffix in ('.prj', '.cpg', '.tfw', '.xml'):
                    detail['text'] = decode(z.read(info))
                elif suffix == '.nc':
                    raw = z.read(info)
                    detail['magic'] = raw[:8].hex()
                    if raw.startswith(b'CDF'):
                        from scipy.io import netcdf_file
                        with netcdf_file(io.BytesIO(raw), mmap=False) as nc:
                            detail['dimensions'] = nc.dimensions
                            detail['variables'] = {n: {'dimensions': v.dimensions, 'shape': list(v.shape),
                                                      'attributes': {k: str(x) for k,x in v._attributes.items()}}
                                                   for n,v in nc.variables.items()}
                            detail['attributes'] = {k: str(x) for k,x in nc._attributes.items()}
                    else:
                        try:
                            import h5py
                            with h5py.File(io.BytesIO(raw), 'r') as h5:
                                detail['variables'] = {n: {'shape': list(v.shape), 'attributes': {k: str(x) for k,x in v.attrs.items()}}
                                                       for n,v in h5.items() if isinstance(v, h5py.Dataset)}
                                detail['attributes'] = {k: str(x) for k,x in h5.attrs.items()}
                        except ImportError:
                            detail['inspection_limit'] = 'NetCDF4/HDF5文件；当前未安装HDF5解析库，仅确认文件魔数与ZIP完整性。'
                elif suffix == '.tif':
                    from PIL import Image
                    with Image.open(io.BytesIO(z.read(info))) as img:
                        detail.update(size=list(img.size), mode=img.mode,
                                      geotags={str(k):str(img.tag_v2.get(k)) for k in (33550,33922,34735,34737,42113)})
                item['details'].append(detail)
    else:
        listing = subprocess.run(['tar', '-tf', str(archive)], capture_output=True, check=True)
        names = decode(listing.stdout).splitlines()
        for name in names:
            if name.endswith('.docx'):
                run = subprocess.run(['tar', '-xOf', str(archive), '--', name], capture_output=True, check=True)
                detail = {'name': name, 'text': xml_docx(run.stdout)}
                verbose = subprocess.run(['tar', '-tvf', str(archive), '--', name], capture_output=True, check=True)
                detail['tar_metadata'] = decode(verbose.stdout).strip()
                item['details'].append(detail)
        # tar 输出到空设备，完整顺序解压校验，避免写出大体积数据。
        with open('NUL', 'wb') as sink:
            run = subprocess.run(['tar', '-xOf', str(archive)], stdout=sink, stderr=subprocess.PIPE)
        item['full_stream_read_returncode'] = run.returncode
        item['full_stream_read_stderr'] = decode(run.stderr) if run.stderr else ''
    result['B_archives'].append(item)

urls = {
 '2026年MathorCup数学应用挑战赛—大数据竞赛承诺书（手写或者电子签名后上传）.docx': 'https://publicqn.saikr.com/contest/1792656963042/2em8xM6JBzVhcLpn1mWyfXtdbe6h5ygo.docx',
 '2026年MathorCup数学应用挑战赛—大数据竞赛论文模板.docx': 'https://publicqn.saikr.com/contest/1792656968640/3DchzgMM8ijh5EqKHe37Q70rDVpaBuvw.docx',
 '2026年MathorCup数学应用挑战赛—大数据挑战赛论文格式及提交规范.pdf': 'https://publicqn.saikr.com/contest/1792656972832/RIf11pz4yZaZ3UxkYaFzgVpCRN5TOE6J.pdf',
}
def compare(pair):
    name,url = pair
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    remote = hashlib.sha256(response.content).hexdigest()
    local = hashlib.sha256((ROOT / '赛题' / name).read_bytes()).hexdigest()
    return {'name': name, 'url': url, 'checked_at': stamp(), 'local_sha256': local,
            'official_sha256': remote, 'match': local == remote,
            'http_last_modified': response.headers.get('Last-Modified'), 'bytes': len(response.content)}
with ThreadPoolExecutor(max_workers=3) as pool:
    result['official_versions'] = list(pool.map(compare, urls.items()))
url = 'https://publicqn.saikr.com/contest/1788430591423/RuoePinZVCR8frG4H0yh3oS0yb14arQQ.pdf'
response = requests.get(url, timeout=60)
response.raise_for_status()
target = OUT / '官方报名通知_当前章程页附件.pdf'
target.write_bytes(response.content)
reader = PdfReader(io.BytesIO(response.content))
result['charter_attachment'] = {'url': url, 'checked_at': stamp(), 'sha256': hashlib.sha256(response.content).hexdigest(),
                               'pages': len(reader.pages), 'text': '\n'.join(p.extract_text() or '' for p in reader.pages)}
(OUT / '附件内容与官方版本核验.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print('完成：A表格结构、B附件说明与数据结构、3份官方文件哈希核对及章程页附件。')
print(json.dumps(result['official_versions'], ensure_ascii=False, indent=2))
