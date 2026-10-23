"""核查交付文档的正文保留、表格、PDF可读性和页面范围。"""
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
from collections import Counter
import ast
import json
import re
from pypdf import PdfReader
import pypdfium2 as pdfium

root = Path(__file__).resolve().parents[2]
folder = root / '学习/10_论文写作风格模型'
ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}

def canonical(text):
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'https?://[^\s）]+', '', text)
    return ''.join(c for c in text if c.isalnum())

reports = []
for source_name, doc_name in [('写作规范', 'MathorCup论文写作规范'), ('论文可填骨架', '论文可填骨架')]:
    source = (folder / (source_name+'.md')).read_text(encoding='utf-8')
    with ZipFile(folder / (doc_name+'.docx')) as package:
        xml = ET.fromstring(package.read('word/document.xml'))
        word_text = '\n'.join(''.join(t.text or '' for t in p.findall('.//w:t', ns)) for p in xml.findall('.//w:p', ns))
        word_normal = canonical(word_text)
        chunks = []
        for line in source.splitlines():
            if line.startswith('|'):
                chunks.extend(line.strip('|').split('|'))
            else:
                chunks.append(line)
        missing = [s for s in chunks if canonical(s) and canonical(s) not in word_normal]
        assert not missing, ('Word丢失正文', missing)
        expected_tables = sum(line.startswith('|') and (i == 0 or not source.splitlines()[i-1].startswith('|'))
            for i, line in enumerate(source.splitlines()))
        actual_tables = len(xml.findall('.//w:tbl', ns))
        assert actual_tables == expected_tables
        assert xml.find('w:body', ns)[-1].tag.endswith('sectPr')
        for cell in xml.findall('.//w:tc', ns):
            assert cell.find('w:p', ns) is not None
        for py in (root / '代码').rglob('*.py'):
            ast.parse(py.read_text(encoding='utf-8'))
    reader = PdfReader(folder / (doc_name+'.pdf'))
    page_texts = [p.extract_text() or '' for p in reader.pages]
    assert all(len(t.strip()) > 100 for t in page_texts), '存在空白或仅尾注的页面'
    # 比较字母数字字符计数，排除PDF字体空格与换行的差异；页码可能增加数字。
    # 这是字符覆盖检查，不冒充逐字排版同一性证明；另保留逐行Word检查与人工抽页。
    absent = Counter(canonical(word_text)) - Counter(canonical('\n'.join(page_texts)))
    assert not absent, ('PDF缺少可提取字符', absent)
    pdf = pdfium.PdfDocument(str(folder / (doc_name+'.pdf')))
    outside = []
    for i in range(len(pdf)):
        page = pdf[i]
        width, height = page.get_size()
        textpage = page.get_textpage()
        for j in range(textpage.count_chars()):
            left, bottom, right, top = textpage.get_charbox(j)
            if left < -1 or bottom < -1 or right > width+1 or top > height+1:
                outside.append([i+1, j])
        textpage.close()
        page.close()
    assert not outside, ('文字超出物理页边界', outside[:5])
    reports.append({'文件': doc_name, 'MD正文块': sum(bool(canonical(s)) for s in chunks),
        'Word缺失正文块': 0, '表格': actual_tables, 'PDF页数': len(pdf),
        'PDF缺失字符': dict(absent), '页面越界字符': len(outside), '最短页面字符数': min(map(len, page_texts))})
    pdf.close()
result = {'核查日期': '2026-10-23', '通过': True, '文档': reports,
    '限制': 'PDF字符计数不能证明顺序与排版完全一致；另人工查看首部、跨页表、语言对照、模型表和末页。OpenXML校验由生成器执行。'}
(folder / '文档校验报告.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
print(json.dumps(result, ensure_ascii=False, indent=2))
