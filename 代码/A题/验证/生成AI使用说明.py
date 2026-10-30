"""根据已核实的说明生成规范排版的 Word 文件。"""
from pathlib import Path
from html import escape
import re
import fitz
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / '文档/04_写作与图表/AI工具使用详情说明.md'
OUTPUT = ROOT / '结果/A题/05_论文交付/AI使用说明/A2603529_ai使用说明_排版v2.docx'
doc = Document()
section = doc.sections[0]
section.page_width, section.page_height = Cm(21), Cm(29.7)
section.top_margin = section.bottom_margin = Cm(2.3)
section.left_margin = section.right_margin = Cm(2.5)
normal = doc.styles['Normal']
normal.font.name, normal.font.size = 'Times New Roman', Pt(10.5)
normal._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
normal.paragraph_format.line_spacing = 1.3
normal.paragraph_format.space_after = Pt(5)
for raw in SOURCE.read_text(encoding='utf-8').splitlines():
    if not raw.strip():
        continue
    if raw.startswith('# '):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(14)
        r = p.add_run(raw[2:]); r.bold = True; r.font.size = Pt(16)
    elif raw.startswith('## '):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(raw[3:]); r.bold = True; r.font.size = Pt(12)
    elif raw.startswith('### '):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(5)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(raw[4:]); r.bold = True; r.font.size = Pt(10.5)
    else:
        p = doc.add_paragraph(raw.replace('**', ''))
        p.paragraph_format.first_line_indent = Pt(21)
        p.paragraph_format.widow_control = True
    for run in p.runs:
        run.font.name = 'Times New Roman'
        run._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), '宋体')
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUTPUT)
print(OUTPUT)

# 用 MuPDF 的排版引擎自动换行和分页，不按字符数截断。
pdf = ROOT / '提交/A2603529_ai使用说明_字体修订版.pdf'
def typeset(value):
    # 按字符类型选择字体，避免英文数字落入中文回退字体。
    chunks = re.findall(r'[\x00-\x7f]+|[^\x00-\x7f]+', value.replace('**', ''))
    return ''.join('<span class="%s">%s</span>' %
                   ('latin' if chunk.isascii() else 'chinese', escape(chunk)) for chunk in chunks)
parts = []
for raw in SOURCE.read_text(encoding='utf-8').splitlines():
    if not raw.strip():
        continue
    if raw.startswith('### '):
        parts.append('<h3>' + typeset(raw[4:]) + '</h3>')
    elif raw.startswith('## '):
        parts.append('<h2>' + typeset(raw[3:]) + '</h2>')
    elif raw.startswith('# '):
        parts.append('<h1>' + typeset(raw[2:]) + '</h1>')
    else:
        parts.append('<p>' + typeset(raw) + '</p>')
css = '''
@font-face { font-family: song; src: url(simsun.ttc); }
@font-face { font-family: times; src: url(times.ttf); }
@font-face { font-family: times; src: url(timesbd.ttf); font-weight: bold; }
body { font-family: song; font-size: 10.5pt; line-height: 1.4; color: #171717; }
.chinese { font-family: song; }
.latin { font-family: times; }
h1 { font-size: 16pt; text-align: center; margin: 0 0 18pt; }
h2 { font-size: 12pt; margin: 10pt 0 5pt; }
h3 { font-size: 10.5pt; margin: 7pt 0 3pt; }
p { text-indent: 21pt; margin: 0 0 5pt; }
'''
story = fitz.Story(html='<html><body>' + ''.join(parts) + '</body></html>', user_css=css,
                   archive=fitz.Archive('C:/Windows/Fonts'))
tmp = pdf.with_name('AI使用说明_排版临时.pdf')
writer = fitz.DocumentWriter(str(tmp))
page_rect = fitz.Rect(0, 0, 595, 842)
content_rect = fitz.Rect(71, 65, 524, 777)
more = True
while more:
    device = writer.begin_page(page_rect)
    more, _ = story.place(content_rect)
    story.draw(device)
    writer.end_page()
writer.close()
check = fitz.open(str(tmp))
extracted = ''.join(page.get_text() for page in check)
assert 'DeepSeek' in extracted and 'V4.1' in extracted and '0.523288' in extracted
assert '参赛队员实际完成' in extracted
fonts={font[3] for page in check for font in page.get_fonts()}
assert any('Song' in f or 'SimSun' in f for f in fonts), fonts
assert any('Times' in f for f in fonts), fonts
print('PDF pages:', len(check))
check.close()
tmp.replace(pdf)
