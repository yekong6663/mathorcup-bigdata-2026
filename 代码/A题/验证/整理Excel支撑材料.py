"""更新既有支撑材料：保留解题程序，将结果逐一转换为Excel。"""
from pathlib import Path
import csv
import hashlib
import json
import math
import re
import shutil
import numpy as np
from openpyxl import Workbook, load_workbook

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / '提交/不是实际提交到/支撑材料'
old_manifest = json.loads((DEST/'文件清单.json').read_text(encoding='utf8'))
for item in old_manifest:
    path = DEST / item['path']
    if path.exists():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], f'原支撑文件已修改：{path}'

def scalar(value):
    if isinstance(value, np.generic): value = value.item()
    if isinstance(value, str):
        # 保存原始缺失标记、前导零和身份字段；数值字符串转为可计算数值。
        if re.fullmatch(r'-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?', value):
            try:
                if not any(c in value for c in '.eE'):
                    n = int(value)
                    if abs(n) < 10**15: return n
                n = float(value)
                if math.isfinite(n): return n
            except ValueError: pass
        return value
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value

def write_row(ws, values):
    row = []
    for value in values:
        v = scalar(value)
        # 禁止把来源文本自动解释为 Excel 公式。
        if isinstance(v, str) and v.startswith(('=', '+', '-', '@')):
            from openpyxl.cell import WriteOnlyCell
            cell = WriteOnlyCell(ws, value=v); cell.data_type = 's'; row.append(cell)
        else: row.append(v)
    ws.append(row)

def convert(src, target):
    book = Workbook(write_only=True)
    expected = {}
    if src.suffix == '.csv':
        ws = book.create_sheet('数据'); count = 0
        with src.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.reader(f): write_row(ws, row); count += 1
        expected['数据'] = count
    elif src.suffix == '.json':
        ws = book.create_sheet('数据'); write_row(ws,['路径','值'])
        data = json.loads(src.read_text(encoding='utf8')); rows=[]
        def flatten(obj, path='$'):
            if isinstance(obj, dict):
                for k,v in obj.items(): flatten(v, path+'.'+str(k))
            elif isinstance(obj,list):
                for i,v in enumerate(obj): flatten(v, path+f'[{i}]')
            else: rows.append((path, json.dumps(obj,ensure_ascii=False) if obj is None or isinstance(obj,bool) else obj))
        flatten(data)
        for row in rows: write_row(ws,row)
        expected['数据'] = len(rows)+1
    elif src.suffix == '.npz':
        with np.load(src,allow_pickle=False) as arrays:
            for name in arrays.files:
                a=arrays[name]; assert a.ndim <= 3 and a.dtype.kind != 'O',(name,a.shape,a.dtype)
                ws=book.create_sheet(name[:31]); rows=0
                if a.ndim == 1:
                    write_row(ws,['index','value']); rows=1
                    for i,x in enumerate(a): write_row(ws,[i,x]); rows+=1
                else:
                    a=a.reshape((-1,a.shape[-1])); write_row(ws,['row_index']+[f'value_{i}' for i in range(a.shape[-1])]);rows=1
                    for i,row in enumerate(a): write_row(ws,[i,*row]);rows+=1
                expected[name[:31]]=rows
                meta=book.create_sheet((name[:25]+'_形状'))
                write_row(meta,['原数组名称','原数组形状','数据类型','展平顺序']);write_row(meta,[name,str(arrays[name].shape),str(arrays[name].dtype),'C'])
                expected[meta.title]=2
    target.parent.mkdir(parents=True,exist_ok=True);book.save(target)
    check=load_workbook(target,read_only=True,data_only=False)
    actual={ws.title:sum(1 for _ in ws.rows) for ws in check.worksheets};check.close()
    assert actual == expected,(str(src),actual,expected)

# 先完成全部转换，再清理上一版由脚本生成且哈希未改变的文件。
new_items=[]
for item in old_manifest:
    rel=Path(item['path']);src=ROOT/rel
    if rel.parts[0]=='结果':
        target=(DEST/rel).with_suffix('.xlsx');convert(src,target);new_items.append(target)
    elif rel.parts[0]=='代码' and (src.suffix=='.py' or '配置' in rel.parts or '环境' in rel.parts):
        target=DEST/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target);new_items.append(target)
kept=set(new_items)
for item in old_manifest:
    old=DEST/item['path']
    if old not in kept and old.exists(): old.unlink()
manifest=[dict(path=p.relative_to(DEST).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in new_items]
(DEST/'文件清单.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
(DEST/'使用说明.txt').write_text('支撑材料包含解题代码、配置、环境文件及Excel结果。结果工作簿保留原数据列；NPZ多维数组按C顺序展平，并附原始形状和数据类型。结果属于既有实验，留出评价和全量展示不可混用。原赛题数据未包含，必要的训练数据与中间产物需按代码路径提供；尚未完成干净环境复现。第三问为统计候选，实际风格和缺陷水平需实测。\n',encoding='utf8')
print('files',len(new_items),'excel',sum(p.suffix=='.xlsx' for p in new_items))
