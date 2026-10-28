"""对照Word实际换行统计，验证内容、字号、版心宽度及换行改进。"""
from pathlib import Path
from zipfile import ZipFile
import json
from lxml import etree as E
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'结果/A题/05_论文交付/排版修订_v4'
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
NS={'w':W[1:-1],'m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}


def main():
    before=json.loads((OUT/'table_line_counts_before.json').read_text('utf8'))
    after=json.loads((OUT/'table_line_counts_after.json').read_text('utf8'))
    widths=json.loads((OUT/'列宽分配记录.json').read_text('utf8'))
    assert len(before['tables'])==len(after['tables'])==len(widths['tables'])==18
    all_before=[];all_after=[];rows=[];remaining=[]
    for b,a,w in zip(before['tables'],after['tables'],widths['tables']):
        assert (b['rows'],b['columns'])==(a['rows'],a['columns'])
        assert [(c['row'],c['column'],c['text']) for c in b['cells']]==[(c['row'],c['column'],c['text']) for c in a['cells']]
        assert all(c['lines']>=1 for c in a['cells'])
        before_wrap=sum(c['lines']>1 for c in b['cells']);after_wrap=sum(c['lines']>1 for c in a['cells'])
        before_height=sum(max(c['lines'] for c in b['cells'] if c['row']==r) for r in range(1,b['rows']+1))
        after_height=sum(max(c['lines'] for c in a['cells'] if c['row']==r) for r in range(1,a['rows']+1))
        assert after_height<=before_height,(a['table'],before_height,after_height)
        assert after_wrap<=before_wrap,(a['table'],before_wrap,after_wrap)
        if w['all_columns_single_line_fit_possible']:assert after_wrap==0,a['table']
        assert abs(sum(c['width_pt'] for c in a['cells'] if c['row']==1)-453.6)<.2
        rows.append(dict(table=a['table'],before_wrapped_cells=before_wrap,after_wrapped_cells=after_wrap,
            before_row_line_units=before_height,after_row_line_units=after_height))
        remaining.extend(dict(table=a['table'],row=c['row'],column=c['column'],text=c['text'],lines=c['lines'])
            for c in a['cells'] if c['lines']>1)
        all_before.extend(b['cells']);all_after.extend(a['cells'])
    path=OUT/'A2603529_排版修订稿.docx'
    with ZipFile(path) as z:root=E.fromstring(z.read('word/document.xml'))
    tables=root.findall('w:body/w:tbl',NS)
    for t in tables:
        for size in t.findall('.//w:sz',NS):assert size.get(W+'val')=='19'
        assert not t.findall('.//w:tcPr/w:noWrap',NS) and not t.findall('.//w:tcPr/w:tcFitText',NS)
    result=dict(passed=True,tables=18,cells=len(all_after),
        before_wrapped_cells=sum(c['lines']>1 for c in all_before),after_wrapped_cells=len(remaining),
        before_single_line_cells=sum(c['lines']==1 for c in all_before),
        after_single_line_cells=sum(c['lines']==1 for c in all_after),
        all_single_line_tables=sum(row['after_wrapped_cells']==0 for row in rows),
        single_line_fraction=sum(c['lines']==1 for c in all_after)/len(all_after),
        before_total_row_line_units=sum(row['before_row_line_units'] for row in rows),
        after_total_row_line_units=sum(row['after_row_line_units'] for row in rows),
        content_and_structure_unchanged=True,font_pt=9.5,total_width_cm=16,
        forced_nowrap_or_text_compression=False,tables_detail=rows,remaining_wrapped_cells=remaining,
        preview_images_generated=False)
    (OUT/'表格列宽优化核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['tables_detail','remaining_wrapped_cells']},ensure_ascii=False))


if __name__=='__main__':main()
