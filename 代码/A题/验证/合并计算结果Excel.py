"""将支撑材料中的结果工作簿合并并逐格核验。"""
from pathlib import Path
import hashlib
import json
import math
import re
import unicodedata
from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / '提交/不是实际提交到/支撑材料/结果'
OUTPUT = ROOT / '提交/A2603529_计算结果.xlsx'
TEMP = OUTPUT.with_name('计算结果合并_临时.xlsx')

def update_digest(digest, row):
    # 忽略只由表格尺寸产生的尾部空单元格；保留所有内部空值。
    row = list(row)
    while row and row[-1] is None:
        row.pop()
    normalized = []
    for v in row:
        if isinstance(v, bool): normalized.append(['bool', v])
        elif isinstance(v, (int, float)):
            if isinstance(v,float) and not math.isfinite(v): raise ValueError(v)
            normalized.append(['number', format(v, '.14g')])
        elif v is None: normalized.append(None)
        else: normalized.append(['text', str(v)])
    digest.update(json.dumps(normalized,ensure_ascii=False,separators=(',',':')).encode('utf8')+b'\n')

files = sorted(SOURCE.rglob('*.xlsx'))
assert files, '未找到计算结果工作簿'
book = Workbook(write_only=True)
index = book.create_sheet('结果目录')
index.freeze_panes = 'B2'
head_fill = PatternFill('solid', fgColor='1F5E8C')
head_font = Font(name='宋体',bold=True,color='FFFFFF')
index.append(['序号','工作表','内容来源','原工作表','数据行数（含表头）','备注'])
records = []
for number, path in enumerate(files, 1):
    src = load_workbook(path,read_only=True,data_only=False)
    stem = re.sub(r'[\\/*?:\[\]]','_',path.stem)
    for sub, ws in enumerate(src.worksheets,1):
        suffix = '' if len(src.worksheets)==1 else f'_{sub}'
        title = f'{number:02d}_{stem[:24-len(suffix)]}{suffix}'
        title = unicodedata.normalize('NFC',title)[:31]
        assert title not in book.sheetnames, title
        dest = book.create_sheet(title)
        dest.freeze_panes = 'B2'
        digest=hashlib.sha256(); count=0
        for cells in ws.iter_rows():
            values = [cell.value for cell in cells]
            assert all(cell.data_type != 'f' for cell in cells), (path,ws.title)
            update_digest(digest,values);out=[]
            for cell in cells:
                v=cell.value
                if isinstance(v,str) and v.startswith(('=','+','-','@')):
                    c=WriteOnlyCell(dest,value=v);c.data_type='s'
                else: c=WriteOnlyCell(dest,value=v)
                if count==0:
                    c.font=head_font;c.fill=head_fill;c.alignment=Alignment(vertical='center')
                out.append(c)
            dest.append(out);count+=1
        assert count<=1048576 and (ws.max_column or 0)<=16384
        rel=path.relative_to(SOURCE).as_posix()
        note='数组形状及数据类型' if '形状' in ws.title else ('原数组按C顺序展开，形状见配套工作表' if len(src.worksheets)>1 else '')
        records.append(dict(sheet=title,source=rel,original=ws.title,rows=count,digest=digest.hexdigest()))
        index.append([len(records),title,rel,ws.title,count,note])
    src.close()
OUTPUT.parent.mkdir(parents=True,exist_ok=True)
book.save(TEMP)
check=load_workbook(TEMP,read_only=True,data_only=False)
assert len(check.sheetnames)==len(records)+1
for rec in records:
    ws=check[rec['sheet']]; digest=hashlib.sha256(); count=0
    for row in ws.iter_rows(values_only=True): update_digest(digest,row); count+=1
    assert count==rec['rows'] and digest.hexdigest()==rec['digest'],rec
check.close()
TEMP.replace(OUTPUT)
print(json.dumps({'文件':str(OUTPUT),'来源工作簿':len(files),'结果工作表':len(records),'逐格校验':'通过','大小字节':OUTPUT.stat().st_size},ensure_ascii=False))
