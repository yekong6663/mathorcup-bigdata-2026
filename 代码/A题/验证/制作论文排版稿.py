"""将研究主稿整理为可编辑Word：历史诊断移附录，原生公式与三线表。"""
from pathlib import Path
import re,sys,json,subprocess,hashlib
from docx import Document
from docx.shared import Pt,Cm
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION_START

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'结果/A题/05_论文交付/排版_v1'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    src=ROOT/'文档/04_写作与图表/论文正文_三问整合稿_v0.2.md'
    text=src.read_text(encoding='utf8')
    title=text.splitlines()[0].lstrip('# ')
    body=text[text.index('# 1 问题重述'):text.index('# 支撑材料整理入口')]
    # 历史发展链进入附录，主文保留任务、算法、当前证书与族外反例。
    m=re.search(r'^## 7\.6\b',body,re.M);n=body.index('## 7.12 ')
    historic=body[m.start():n];body=body[:m.start()]+body[n:]
    body=body.replace('## 7.12 ','## 7.6 ')
    body=body.replace('第7.12节','第7.6节')
    historic=re.sub(r'^## 7\.(\d+) ',lambda m:'## 附录A.'+m.group(1)+' ',historic,flags=re.M)
    # 历史小节位置明示，不把附录材料称成主文仍有的章节。
    for k in range(7,12):
        body=body.replace(f'第7.{k}节',f'附录A.{k}')
    body=body.replace('第7.6节的Ridge100仅6/22','附录A.11的Ridge100仅6/22')
    abstract='''针对250款啤酒、231个化学字段与感官评测任务，构建数据语义核查、原量表预测、统计解释和受约束风格迁移流程。

问题一通过2197条逐人品评与酒款身份匹配重建50维0–6监督目标，在嵌套验证中完成折内预处理与模型选择。缺失增强流程的干净MAE为0.459348分，低值缺失情景下MAE由0.523288降至0.457346；4–6级精确命中由13.46%增至20.88%，但5/6级仍弱，两项乙醛缺真实监督。

问题二核实Spearman相关矩阵并构建231节点、266边的化合物网络，给出150条Top-3候选及证据分级。1000次条件重采样的两两Jaccard为0.190774；新增筛选未达改进门槛，保留原排名。原91条目标描述缺口仍未闭合，关联及混合干预不能识别单体因果效应。

问题三完成三种风格的6300条生成谱与原量表预测画像。针对迁移中的预测缺陷，构建PLS与连续Ridge参数族联合约束，在相同逐源预算下取得22/22非零可行候选，潜目标距离平均下降65.7848%。解析区间上界覆盖α∈[10,1000]；未参与优化的PLS8和ExtraTrees仅5/22、1/22通过，二者联合0/22。物理核查得到66项条件证据、44项未知，因此结果限于统计候选，不认定可实施配方。

**关键词**：原始品评；缺失增强；统计关联；条件生成；受约束迁移
'''
    text='# '+title+'\n\n## 摘要\n\n'+abstract+'\n\n【目录插入位置】\n\n'+body+'\n\n# 附录A 历史对照与失败诊断\n\n'+historic
    # 图号按实际文中出现顺序重新编号；只改引用数字，不改任何结果。
    order=re.findall(r'!\[图(\d+)\]',text);mapping={old:str(i+1) for i,old in enumerate(order)}
    text=re.sub(r'图(\d+)',lambda m:'图'+mapping.get(m.group(1),m.group(1)),text)
    # 将本地研究导航移除超链接样式，保留说明文字；外部参考文献链接保留。
    def links(m):
        label,url=m.group(1),m.group(2)
        if url.startswith(('http://','https://')):return m.group(0)
        return label
    text=re.sub(r'(?<!!)\[([^\]]+)\]\(([^)]+)\)',links,text)
    text=re.sub(r'!\[([^\]]*)\]\(([^)]+)\)',lambda m:'!['+m.group(1)+']('+str((src.parent/m.group(2)).resolve()).replace('\\','/')+')',text)
    text=re.sub(r'\\rm\s+([A-Za-z]+)',r'\\mathrm{\1}',text)
    # 避免Pandoc把\(...\)当成字面括号，明确启用tex_math_single_backslash。
    md=ROOT/'文档/04_写作与图表/论文排版内容_v1.md';md.write_text(text,encoding='utf8')
    pandoc=ROOT/'代码/.conda/envs/mathorcup2026-docs/Library/bin/pandoc.exe'
    template=next((ROOT/'赛题').glob('*论文模板.docx'))
    target=OUT/'A题_论文排版稿_待队号.docx'
    subprocess.run([str(pandoc),str(md),'-f','markdown+tex_math_single_backslash-implicit_figures','--reference-doc',str(template),'-o',str(target)],check=True)
    doc=Document(target)
    for section in doc.sections:
        section.page_width=Cm(21);section.page_height=Cm(29.7)
        section.top_margin=Cm(2);section.bottom_margin=Cm(2);section.left_margin=Cm(2.5);section.right_margin=Cm(2.5)
        section.header_distance=Cm(.8);section.footer_distance=Cm(1.2)
        for h in [section.header,section.first_page_header,section.even_page_header]:
            for p in h.paragraphs:p.clear()
        for f in [section.footer,section.first_page_footer,section.even_page_footer]:
            for p in f.paragraphs:p.clear()
    for style in doc.styles:
        if style.type==1:
            style.font.name='Times New Roman';style.font.size=Pt(10.5)
            style.element.get_or_add_rPr().append(OxmlElement('w:rFonts')) if style.element.get_or_add_rPr().find(qn('w:rFonts')) is None else None
            style.element.get_or_add_rPr().find(qn('w:rFonts')).set(qn('w:eastAsia'),'宋体')
            style.paragraph_format.space_before=Pt(0);style.paragraph_format.space_after=Pt(3)
            style.paragraph_format.line_spacing=Pt(15)
    for name,size in [('Heading 1',14),('Heading 2',12),('Heading 3',11)]:
        if name not in doc.styles:
            from docx.enum.style import WD_STYLE_TYPE
            doc.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH)
        s=doc.styles[name];s.font.size=Pt(size);s.font.bold=True;s.paragraph_format.keep_with_next=True
        s.paragraph_format.space_before=Pt(8);s.paragraph_format.space_after=Pt(4)
        s.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'黑体')
    first=doc.paragraphs[0];first.style=doc.styles['Normal'];first.alignment=WD_ALIGN_PARAGRAPH.CENTER
    for r in first.runs:r.font.size=Pt(16);r.bold=True
    # 目录独占第2页；新节从正文1页开始，取消首页不同页脚。
    mark=next(p for p in doc.paragraphs if p.text=='【目录插入位置】')
    mark.clear();mark.paragraph_format.page_break_before=True;mark.alignment=WD_ALIGN_PARAGRAPH.CENTER
    mark.add_run('目录').bold=True
    toc=OxmlElement('w:p');run=OxmlElement('w:r');field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'TOC \\o "1-1" \\h \\z \\u')
    field.append(run);toc.append(field);mark._p.addnext(toc)
    sectionp=OxmlElement('w:p');pp=OxmlElement('w:pPr');sp=OxmlElement('w:sectPr')
    typ=OxmlElement('w:type');typ.set(qn('w:val'),'nextPage');sp.append(typ)
    # 前置节属性复制页面规格，页脚不继承正文页码。
    from copy import deepcopy
    finalsp=doc._element.body.sectPr
    for tag in ['pgSz','pgMar']:
        el=finalsp.find(qn('w:'+tag))
        if el is not None:sp.append(deepcopy(el))
    pp.append(sp);sectionp.append(pp);toc.addnext(sectionp)
    final=doc.sections[-1];final.footer.is_linked_to_previous=False;final.different_first_page_header_footer=False
    number=final._sectPr.find(qn('w:pgNumType'))
    if number is None:number=OxmlElement('w:pgNumType');final._sectPr.append(number)
    number.set(qn('w:start'),'1')
    footer=final.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
    for table in doc.tables:
        table.autofit=True
        pr=table._tbl.tblPr
        for el in list(pr):
            if el.tag in [qn('w:tblBorders'),qn('w:tblStyle'),qn('w:tblLook')]:pr.remove(el)
        borders=OxmlElement('w:tblBorders')
        for edge in ['top','left','bottom','right','insideH','insideV']:
            item=OxmlElement('w:'+edge);item.set(qn('w:val'),'single' if edge in ['top','bottom'] else 'nil');item.set(qn('w:sz'),'10');borders.append(item)
        pr.append(borders)
        for i,row in enumerate(table.rows):
            trpr=row._tr.get_or_add_trPr();no=OxmlElement('w:cantSplit');trpr.append(no)
            if i==0:trpr.append(OxmlElement('w:tblHeader'))
            for cell in row.cells:
                tcpr=cell._tc.get_or_add_tcPr()
                for el in list(tcpr):
                    if el.tag in [qn('w:tcBorders'),qn('w:shd')]:tcpr.remove(el)
                cb=OxmlElement('w:tcBorders')
                for edge in ['left','right','top','bottom']:
                    el=OxmlElement('w:'+edge);el.set(qn('w:val'),'single' if i==0 and edge=='bottom' else 'nil');el.set(qn('w:sz'),'5');cb.append(el)
                # 表级顶/底线不能被单元格nil覆盖，故不设置单元格外侧水平线。
                for el in list(cb):
                    if el.tag in [qn('w:top'),qn('w:bottom')] and not (i==0 and el.tag==qn('w:bottom')):cb.remove(el)
                tcpr.append(cb)
                for p in cell.paragraphs:
                    p.paragraph_format.line_spacing=Pt(12);p.paragraph_format.space_after=Pt(2)
                    for r in p.runs:r.font.size=Pt(9);r.bold=i==0
    for shape in doc.inline_shapes:
        if shape.width>Cm(14):
            ratio=Cm(14)/shape.width;shape.width=Cm(14);shape.height=int(shape.height*ratio)
    for p in doc.paragraphs:
        if p._p.xpath('.//w:drawing'):
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.keep_with_next=True
            p.paragraph_format.line_spacing=1.0
        if p._p.xpath('.//m:oMathPara'):
            p.paragraph_format.line_spacing=1.0
        if p.text.startswith('图'):
            p.paragraph_format.keep_with_next=False
            for r in p.runs:r.font.size=Pt(9)
        if p.text.startswith('附录A 历史'):p.paragraph_format.page_break_before=True
    cp=doc.core_properties;cp.author='';cp.last_modified_by='';cp.title=title;cp.subject='';cp.comments=''
    doc.save(target)
    (OUT/'排版构建记录.json').write_text(json.dumps(dict(source=src.relative_to(ROOT).as_posix(),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        template_sha256=hashlib.sha256(template.read_bytes()).hexdigest(),tables=len(doc.tables),images=len(doc.inline_shapes),
        stage='awaiting_Word_fields_update_and_PDF_render',official_team_id_provided=False),ensure_ascii=False,indent=2),encoding='utf8')
    print(str(target),flush=True)


if __name__=='__main__':main()
