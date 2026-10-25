"""检查新版图像、输入哈希、格式、字体嵌入和不提前制表的交付边界。"""
from pathlib import Path
import sys
import json
import re
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader
from 数据处理.准备数据 import ROOT,sha256,dump_json


def main():
    out=ROOT/'结果/A题/04_论文图表/学术配色_v2'
    record=json.loads((out/'运行记录.json').read_text(encoding='utf-8'))
    for key in ['source_hashes','code_hashes']:
        for name,expected in record[key].items():assert sha256(ROOT/name)==expected,name
    for name,expected in record['artifacts'].items():assert sha256(out/name)==expected,name
    index=pd.read_csv(out/'图表索引.csv')
    assert len(index)==12 and index.name.nunique()==12
    assert index.groupby('group').size().to_dict()=={'00_综合':1,'01_第一问':6,'02_第二问':5}
    assert record['table_count']==0 and not (out/'三线表').exists()
    assert not list(out.rglob('*.tex')) and not (out/'三线表索引.csv').exists()
    assert not index.title_embedded.any() and record['font_layout_warnings']==[]
    checks=[]
    for row in index.itertuples():
        png=out/row.png
        with Image.open(png) as im:
            assert abs(im.info['dpi'][0]-300)<1
            assert im.width>1000 and im.height>500
            assert np.asarray(im.convert('RGB')).std()>5
        svg=png.with_suffix('.svg');tree=ET.parse(svg)
        assert tree.getroot().tag.endswith('svg')
        content=svg.read_text(encoding='utf-8')
        assert 'Microsoft YaHei' in content,svg.name
        pdf=PdfReader(png.with_suffix('.pdf'));assert len(pdf.pages)==1
        fonts=pdf.pages[0]['/Resources']['/Font'].get_object()
        embedded=0
        for font in fonts.values():
            f=font.get_object()
            descendants=f.get('/DescendantFonts',[f])
            for child in descendants:
                desc=child.get_object().get('/FontDescriptor')
                if desc:
                    info=desc.get_object()
                    if any(k in info for k in ['/FontFile','/FontFile2','/FontFile3']):embedded+=1
        assert embedded>0,png.name
        checks.append({'figure':row.name,'png_300dpi':True,'svg_parsed':True,'pdf_embedded_font_count':embedded})
    gallery=(out/'图表总览.html').read_text(encoding='utf-8')
    for link in re.findall(r'(?:src|href)="([^"]+)"',gallery):
        if not re.match(r'^https?://',link):assert (out/link).exists(),link
    result={'passed':True,'figures_checked':len(checks),'image_files_checked':len(checks)*3,
            'source_files_checked':len(record['source_hashes']),'tables_generated':0,
            'font_layout_warning_count':0,'checks':checks,'verifier_sha256':sha256(Path(__file__))}
    dump_json(out/'独立核验.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='checks'},ensure_ascii=False))


if __name__=='__main__':main()
