"""核对实际PDF分页、表格宽度、公式符号及前几章结构。"""
from pathlib import Path
from zipfile import ZipFile
import json,re,hashlib
from lxml import etree as E
import fitz

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'结果/A题/05_论文交付/排版修订_v4'
NS={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
    'm':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
W='{'+NS['w']+'}'


def text(e):return ''.join(e.xpath('.//w:t/text()',namespaces=NS))


def main():
    docx=OUT/'A2603529_引用修订稿.docx';pdf=OUT/'A2603529_引用修订稿.pdf'
    with ZipFile(docx) as z:
        root=E.fromstring(z.read('word/document.xml'))
        styles=E.fromstring(z.read('word/styles.xml'))
        headers=[E.fromstring(z.read(p)) for p in z.namelist() if re.match(r'word/header\d+\.xml$',p)]
    body=root.find('w:body',NS)
    expected=['一、问题重述','二、问题分析','三、模型假设','四、符号说明','五、数据预处理',
        '六、问题一的建模与求解','七、问题二的建模与求解','八、问题三的建模与求解',
        '九、结论与建议','十、模型的评价、改进与推广','参考文献','附件']
    heads=[];chapter='';table_count=0;captions=[];symbols=None;table_details=[];indented=0;analysis_drawings=0
    for e in body:
        if e.tag==W+'p':
            t=text(e)
            if t in expected:heads.append(t);chapter=t
            if chapter=='二、问题分析':analysis_drawings+=len(e.findall('.//w:drawing',NS))
            sty=e.find('w:pPr/w:pStyle',NS)
            style_id=sty.get(W+'val') if sty is not None else ''
            matched=styles.xpath('./w:style[@w:styleId=$value]/w:pPr/w:outlineLvl',namespaces=NS,value=style_id)
            heading=(style_id in ['1','2','3','Heading1','Heading2','Heading3','TOC1','TOC2'] or
                     bool(matched and int(matched[0].get(W+'val'))<=2))
            # Only ordinary prose paragraphs, excluding captions, fields and displayed mathematics.
            if chapter!='附件' and t.strip() and not heading and not re.match(r'^(图\s*\d+|表\s*\d+-\d+)',t) and t not in ['摘要','目录'] and not t.startswith(('关键词','基于多输出回归')) and not e.findall('.//w:instrText',NS) and not e.findall('.//m:oMathPara',NS):
                indent=e.find('w:pPr/w:ind',NS)
                assert indent is not None and indent.get(W+'firstLineChars')=='200',t[:80]
                indented+=1
            if re.match(r'^(图\s*\d+|表\s*\d+-\d+)',t):
                align=e.find('w:pPr/w:jc',NS);assert align is not None and align.get(W+'val')=='center',t
                sizes=[int(s.get(W+'val')) for s in e.findall('.//w:sz',NS)]
                assert sizes and max(sizes)<=19,t
                captions.append(t)
        elif e.tag==W+'tbl':
            if not chapter:
                rows=e.findall('w:tr',NS)
                assert [[text(c) for c in row.findall('w:tc',NS)] for row in rows]==[['队伍编号','2603529'],['赛道','A']]
                borders=e.find('w:tblPr/w:tblBorders',NS)
                for edge in ['top','bottom','left','right','insideH','insideV']:
                    assert borders.find('w:'+edge,NS).get(W+'val')=='single'
                continue
            assert chapter not in [expected[k] for k in [0,1,2,8,9,10]],chapter
            table_count+=1;pr=e.find('w:tblPr',NS);width=pr.find('w:tblW',NS)
            assert (width.get(W+'type')=='pct' and int(width.get(W+'w'))==5000) or (width.get(W+'type')=='dxa' and abs(int(width.get(W+'w'))-9072)<5)
            cols=e.findall('w:tblGrid/w:gridCol',NS)
            assert abs(sum(int(c.get(W+'w')) for c in cols)-9072)<12
            borders=pr.find('w:tblBorders',NS)
            for edge in ['left','right','insideV','insideH']:
                b=borders.find('w:'+edge,NS);assert b is None or b.get(W+'val') in ['nil','none']
            for edge in ['top','bottom']:
                assert borders.find('w:'+edge,NS).get(W+'val')=='single'
            for cell in e.findall('.//w:tc',NS):
                vertical=cell.find('w:tcPr/w:vAlign',NS)
                assert vertical is not None and vertical.get(W+'val')=='center'
                for p in cell.findall('w:p',NS):
                    align=p.find('w:pPr/w:jc',NS)
                    assert align is not None and align.get(W+'val')=='center'
            if chapter==expected[3]:symbols=e
            table_details.append(dict(chapter=chapter,columns=len(cols),width_twips=sum(int(c.get(W+'w')) for c in cols)))
    assert heads==expected,heads
    assert analysis_drawings==1,analysis_drawings
    assert symbols is not None
    symrows=symbols.findall('w:tr',NS)
    assert len(symrows)==18
    for row in symrows[1:]:
        cells=row.findall('w:tc',NS);assert len(cells)==2
        assert len(cells[0].findall('.//m:oMath',NS))==1
        assert not ''.join(cells[0].xpath('.//w:t/text()',namespaces=NS)).replace('\u200b','').strip()
        # OMML variables are italic unless explicitly marked plain.
        for sty in cells[0].findall('.//m:sty',NS):assert sty.get('{'+NS['m']+'}val')!='p'
    explanation_math=[]
    for row in symrows[1:]:
        cell=row.findall('w:tc',NS)[1]
        for formula in cell.findall('.//m:oMath',NS):
            explanation_math.append(''.join(formula.xpath('.//m:t/text()',namespaces=NS)))
            for sty in formula.findall('.//m:sty',NS):assert sty.get('{'+NS['m']+'}val')!='p'
        assert not re.search(r'第[ijk]|风格s',text(cell))
    assert explanation_math==['s','i','j','j'],explanation_math
    assert not root.findall('.//w:pBdr',NS) and not root.findall('.//w:pgBorders',NS)
    assert not any(h.findall('.//w:pBdr',NS) for h in headers)
    alltext=text(body)
    banned=['本文的处理对象限定为','本稿状态','假设的必要条件与例外处理','赛题要求','题面明文要求']
    assert not [s for s in banned if s in alltext]
    assert not re.search(r'(?:实现依据|根据文献|依据文献|参照文献)\s*[\[【]|依据\s*[\[【]\s*\d',alltext)
    phrases=json.loads((ROOT/'代码/A题/配置/摘要重点加粗.json').read_text(encoding='utf8'))['phrases']
    active=False;highlighted=0;abstract_chars=0;actual_hits=[]
    for p in body.findall('w:p',NS):
        value=text(p)
        if value=='摘要':active=True;continue
        if value.startswith('关键词'):break
        if not active:continue
        expected=[False]*len(value)
        for phrase in phrases:
            at=value.find(phrase)
            if at>=0:
                actual_hits.append(phrase)
                expected[at:at+len(phrase)]=[True]*len(phrase)
        actual=[]
        for run in p.findall('w:r',NS):
            bold=run.find('w:rPr/w:b',NS)
            is_bold=bold is not None and bold.get(W+'val','1') not in ['0','false','off']
            actual.extend([is_bold]*len(text(run)))
        assert actual==expected,('摘要加粗范围',value[:60])
        highlighted+=sum(actual);abstract_chars+=len(actual)
    assert sorted(actual_hits)==sorted(phrases)
    d=fitz.open(pdf);page0=d[0].get_text();page1=d[1].get_text()
    assert '关键词' in page0 and '摘要' in page0
    assert '目录' in page1 and '关键词' not in page1
    assert '一、问题重述' in d[2].get_text()
    assert '基于多输出回归' not in page1, '题名不应收进目录'
    blocks=d[0].get_text('blocks');last=max(b[3] for b in blocks if b[4].strip())
    assert 700<=last<=785,('首页内容占用',last)
    appendix_pages=[i for i,p in enumerate(d) if any(line.strip()=='附件' for line in p.get_text().splitlines()) and i>1]
    assert len(appendix_pages)==1,('附件位置',appendix_pages)
    body_pages=appendix_pages[0]-2
    assert body_pages<=30
    # Whole PDF geometry: all quantitative table rules should span the same text width.
    horizontal=[]
    first_page_lines=[item for draw in d[0].get_drawings() for item in draw['items']
                      if item[0]=='l' and abs(item[1].y-item[2].y)<.3 and 410<abs(item[1].x-item[2].x)<413]
    assert first_page_lines, '首页模板分隔线缺失'
    for page in list(d)[1:]:
        segments={}
        for draw in page.get_drawings():
            for item in draw['items']:
                if item[0]=='l':
                    a,b=item[1:]
                    if abs(a.y-b.y)<.3:
                        segments.setdefault(round(a.y,1),[]).append((min(a.x,b.x),max(a.x,b.x)))
                elif item[0]=='re':
                    r=item[1]
                    if r.height<1.5 and r.width>2:
                        segments.setdefault(round(r.y0,1),[]).append((r.x0,r.x1))
        for pieces in segments.values():
            pieces.sort();start,end=pieces[0]
            for a,b in pieces[1:]:
                if a<=end+2:end=max(end,b)
                else:
                    if end-start>250:horizontal.append(end-start)
                    start,end=a,b
            if end-start>250:horizontal.append(end-start)
    assert horizontal and min(horizontal)>440,('窄表线',min(horizontal) if horizontal else None)
    figure_captions=[t for t in captions if t.startswith('图')]
    assert len(figure_captions)==14 and table_count==20
    manuscript=(ROOT/'文档/04_写作与图表/论文排版内容_v4.md').read_text('utf8')
    dictionary=manuscript.split('## 5.1 数据字典',1)[1].split('## 5.2 缺失与异常',1)[0]
    records=[p for p in dictionary.split('\n\n') if p.strip()]
    assert len(records)==2 and '|' not in dictionary and '\t' not in dictionary
    assert all(f'{i}.{ext}' in dictionary for i,ext in [(1,'csv'),(2,'csv'),(3,'xlsx'),(4,'csv'),(5,'csv'),(6,'csv'),(7,'csv'),(8,'xlsx')])
    assert all(term in dictionary for term in ['73','750','261','101','beer_id','tasting_category_fine'])
    positions={}
    for i in range(2,len(d)):
        for label in ['六、问题一的建模与求解','七、问题二的建模与求解',
                      '八、问题三的建模与求解','九、结论与建议','十、模型的评价、改进与推广']:
            found=d[i].search_for(label)
            if found and label not in positions:positions[label]=(i,found[0].y0)
    chapter_spans={}
    labels=list(positions)
    for left,right in zip(labels,labels[1:]):
        start,y0=positions[left];stop,y1=positions[right]
        equivalent=(stop-start)+(y1-y0)/(d[start].rect.height-113.4)
        if left.startswith(('六、','七、','八、')):assert equivalent>=2,(left,equivalent)
        chapter_spans[left]={'physical_pages':[start+1,stop+1],
                            'equivalent_text_area_pages':equivalent}
    # 用户要求停止生成核验预览；保留上面的实际PDF与结构检查。
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [docx,pdf]}
    result=dict(status='passed',pages=len(d),body_pages=body_pages,abstract_and_keywords_only_page1=True,
        first_page_bottom_pt=last,first_page_usable_height_fill=(last-56.7)/(785.2-56.7),toc_page=2,
        chapters=heads,tables=table_count,table_details=table_details,native_symbol_rows=17,
        native_symbol_explanation_variables=explanation_math,data_dictionary_prose_records=len(records),
        captions_centered=len(captions),caption_font_pt=9.5,body_font_pt=10.5,
        prose_paragraphs_with_two_character_indent=indented,
        table_text_horizontal_and_vertical_center=True,
        analysis_mindmaps=analysis_drawings,
        figures=len(figure_captions),modeling_chapter_page_spans=chapter_spans,preview_images_generated=False,
        abstract_bold_phrases=len(actual_hits),abstract_bold_characters=highlighted,
        abstract_bold_fraction=highlighted/abstract_chars,
        official_cover_separator=1,forbidden_phrases=0,horizontal_table_rule_min_pt=min(horizontal),
        horizontal_table_rule_max_pt=max(horizontal),artifacts_sha256=hashes)
    (OUT/'实际PDF与结构核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    build=json.loads((OUT/'构建记录.json').read_text(encoding='utf8'))
    build.update(status='verified_after_actual_Word_render',pdf_pages=len(d),body_pages=body_pages,
        preview_images_generated=False,
        extension_sha256=hashlib.sha256((ROOT/'代码/A题/验证/补充论文图表与建模内容.py').read_bytes()).hexdigest(),
        results_extension_sha256=hashlib.sha256((ROOT/'代码/A题/验证/补充三问结果图正文.py').read_bytes()).hexdigest(),
        method_rationale_revision_sha256=hashlib.sha256((ROOT/'代码/A题/验证/润色论文方法依据.py').read_bytes()).hexdigest(),
        data_dictionary_prose_sha256=hashlib.sha256((ROOT/'代码/A题/验证/数据字典改为文字.py').read_bytes()).hexdigest(),
        table_width_allocator_sha256=hashlib.sha256((ROOT/'代码/A题/验证/按实际字宽分配表格列宽.py').read_bytes()).hexdigest(),
        final_artifacts_sha256=hashes)
    (OUT/'构建记录.json').write_text(json.dumps(build,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['table_details','chapters','artifacts_sha256']},ensure_ascii=False))


if __name__=='__main__':main()
