"""依据本地提交规范检查实际PDF和Word，不以字数估计页数。"""
from pathlib import Path
import json,hashlib,re,zipfile
import pymupdf as fitz
from docx import Document
from docx.oxml.ns import qn
ROOT=Path(__file__).resolve().parents[3]


def main():
    out=ROOT/'结果/A题/05_论文交付/排版_v1'
    path=out/'A题_论文排版稿_待队号.docx';pdf=path.with_suffix('.pdf')
    doc=Document(path);pages=fitz.open(pdf);texts=[p.get_text() for p in pages]
    assert '摘要' in texts[0] and '关键词' in texts[0] and '目录' not in texts[0]
    assert texts[1].startswith('目录') and '1 问题重述与研究目标' in texts[2]
    appendix=next(i for i,t in enumerate(texts) if '附录A 历史对照与失败诊断' in t and i>2)
    body_pages=appendix-2;assert body_pages<=30
    assert not doc.core_properties.author and not doc.core_properties.last_modified_by
    for section in doc.sections:
        assert not any(p.text.strip() for p in section.header.paragraphs)
    for i,t in enumerate(texts[2:],1):
        assert re.search(r'\n\s*'+str(i)+r'\s*\n',t),(i,t[:40])
    for table in doc.tables:
        edges=table._tbl.tblPr.find(qn('w:tblBorders'))
        assert edges is not None
        for e in ['top','bottom']:assert edges.find(qn('w:'+e)).get(qn('w:val'))=='single'
        for e in ['left','right','insideV','insideH']:assert edges.find(qn('w:'+e)).get(qn('w:val')) in ['nil','none']
        for i,row in enumerate(table.rows):
            for cell in row.cells:
                cb=cell._tc.tcPr.find(qn('w:tcBorders'))
                if cb is not None:
                    for e in cb:
                        if e.get(qn('w:val')) not in ['nil','none']:
                            assert i==0 and e.tag==qn('w:bottom')
    equations=len(doc._element.xpath('.//m:oMath'));assert equations>20
    image_boxes=[]
    for i,page in enumerate(pages):
        for image in page.get_images(full=True):
            for r in page.get_image_rects(image[0]):
                assert r.height>35 and r.width>100,(i+1,tuple(r))
                image_boxes.append(dict(page=i+1,box=list(r)))
        for bad in ['Error!','错误!','【目录插入位置】','\\frac','\\mathrm','MCB260XXXX']:
            assert bad not in texts[i],(i+1,bad)
    assert len(image_boxes)==len(doc.inline_shapes)==11
    # 渲染所有页面，另做紧凑预览便于逐页目视；不涉及原始数据图片编辑。
    previews=out/'页面预览';previews.mkdir(exist_ok=True)
    for i,page in enumerate(pages):page.get_pixmap(matrix=fitz.Matrix(.9,.9)).save(previews/f'page_{i+1:02d}.png')
    record=dict(passed=True,total_pages=len(pages),front_pages=2,body_pages=body_pages,appendix_pages=len(pages)-appendix,
        tables=len(doc.tables),native_equations=equations,images=len(image_boxes),image_boxes=image_boxes,
        three_line_tables=True,header_empty=True,body_page_number_starts_at_one=True,author_metadata_empty=True,
        official_team_id_set=False,submitted=False,all_source_code_appendix_complete=False,
        scope='layout_candidate_not_submission_ready',
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest())
    (out/'排版与PDF验收.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in record.items() if k!='image_boxes'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
