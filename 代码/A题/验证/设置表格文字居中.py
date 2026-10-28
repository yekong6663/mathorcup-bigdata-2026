"""只修改现有Word表格的单元格与段落对齐，保持文字、公式及其余部件。"""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json,hashlib
from lxml import etree as E

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'结果/A题/05_论文交付/排版修订_v4'
NS={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
W='{'+NS['w']+'}'


def main():
    path=OUT/'A2603529_排版修订稿.docx'
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    with ZipFile(path) as z:parts={n:z.read(n) for n in z.namelist()}
    root=E.fromstring(parts['word/document.xml'])
    original_text=root.xpath('//w:t/text()',namespaces=NS)
    tables=root.findall('.//w:tbl',NS);cells=0;paragraphs=0
    for table in tables:
        for cell in table.findall('.//w:tc',NS):
            cells+=1
            pr=cell.find('w:tcPr',NS)
            if pr is None:pr=E.Element(W+'tcPr');cell.insert(0,pr)
            vertical=pr.find('w:vAlign',NS)
            if vertical is None:vertical=E.SubElement(pr,W+'vAlign')
            vertical.set(W+'val','center')
            for p in cell.findall('w:p',NS):
                paragraphs+=1
                pp=p.find('w:pPr',NS)
                if pp is None:pp=E.Element(W+'pPr');p.insert(0,pp)
                align=pp.find('w:jc',NS)
                if align is None:
                    align=E.Element(W+'jc')
                    # jc follows indentation and precedes textDirection/textAlignment/rPr.
                    late=[W+n for n in ['textDirection','textAlignment','textboxTightWrap','outlineLvl','divId','cnfStyle','rPr','sectPr','pPrChange']]
                    later=next((e for e in pp if e.tag in late),None)
                    if later is None:pp.append(align)
                    else:later.addprevious(align)
                align.set(W+'val','center')
    assert root.xpath('//w:t/text()',namespaces=NS)==original_text
    parts['word/document.xml']=E.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for name,data in parts.items():z.writestr(name,data)
    result=dict(tables=len(tables),cells=cells,paragraphs=paragraphs,text_unchanged=True,
        change='table_text_horizontal_and_vertical_center',source_sha256=before,
        target_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (OUT/'表格居中修订记录.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
