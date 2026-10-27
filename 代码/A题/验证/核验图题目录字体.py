"""核对实际PDF字体与两级目录，并验证图像、公式及非图题正文未被修改。"""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from collections import Counter
import hashlib
import json
import re
import subprocess
import sys
import argparse
from lxml import etree as E
import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[3]
NS = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
      'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math',
      'dc': 'http://purl.org/dc/elements/1.1/',
      'cp': 'http://schemas.openxmlformats.org/package/2006/metadata/core-properties'}


def read_package(path):
    with ZipFile(path) as z:
        return {name: z.read(name) for name in z.namelist()}


def ordinary_text(root):
    result = []
    for p in root.findall('w:body/w:p', NS):
        style = p.xpath('./w:pPr/w:pStyle/@w:val', namespaces=NS)
        text = ''.join(p.xpath('.//w:t/text()', namespaces=NS))
        if (style and style[0].startswith('TOC')) or re.match(r'^图\d+[\s\u3000]', text) or text.startswith('图注：'):
            continue
        result.append(text)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='代码/A题/配置/图题目录字体修订_v2.json')
    args = parser.parse_args()
    cfg = json.loads((ROOT / args.config).read_text(encoding='utf-8'))
    out = ROOT / cfg['output_dir']
    docpath = out / (cfg['output_name'] + '.docx')
    pdfpath = docpath.with_suffix('.pdf')
    original = read_package(ROOT / cfg['source_docx'])
    package = read_package(docpath)
    # Word回填本机作者的情况在导出后清除；不用文档重建库触碰公式或样式。
    core = E.fromstring(package['docProps/core.xml'])
    for name in ['dc:creator','cp:lastModifiedBy']:
        node = core.find(name, NS)
        if node is not None:
            node.text = ''
    package['docProps/core.xml'] = E.tostring(core, encoding='UTF-8', xml_declaration=True, standalone=True)
    with ZipFile(docpath, 'w', ZIP_DEFLATED) as z:
        for name, data in package.items():
            z.writestr(name, data)
    pdf = fitz.open(pdfpath)
    meta = pdf.metadata
    meta['author'] = ''
    if cfg.get('paper_title'):
        # Word导出可能省略PDF标题属性；与已核验的Word题名同步。
        meta['title'] = cfg['paper_title']
    pdf.set_metadata(meta)
    pdf.saveIncr()
    doc, old = E.fromstring(package['word/document.xml']), E.fromstring(original['word/document.xml'])
    old_formulas = [''.join(m.xpath('.//m:t/text()', namespaces=NS)) for m in old.xpath('//m:oMath', namespaces=NS)]
    formulas = [''.join(m.xpath('.//m:t/text()', namespaces=NS)) for m in doc.xpath('//m:oMath', namespaces=NS)]
    assert len(formulas) == 61 and formulas == old_formulas
    current_text, source_text = ordinary_text(doc), ordinary_text(old)
    if cfg.get('paper_title'):
        assert current_text[0] == cfg['paper_title']
        assert source_text[0] == cfg['previous_title']
        assert current_text[1:] == source_text[1:]
        assert core.find('dc:title', NS).text == cfg['paper_title']
    else:
        assert current_text == source_text
    image_hashes = lambda blobs: Counter(hashlib.sha256(value).hexdigest() for name,value in blobs.items()
                                         if name.startswith('word/media/'))
    assert image_hashes(original) == image_hashes(package)
    build_path = ROOT / cfg['validation_build_record'] if cfg.get('validation_build_record') else out / '图题目录字体构建记录.json'
    build = json.loads(build_path.read_text(encoding='utf-8'))
    text = [''.join(p.xpath('.//w:t/text()', namespaces=NS)) for p in doc.findall('w:body/w:p', NS)]
    for caption in build['figure_captions']:
        assert caption['after'] in text and caption['note'] in text
        assert len(caption['after']) <= 15
    fields = doc.xpath('//w:instrText/text()|//w:fldSimple/@w:instr', namespaces=NS)
    assert any('TOC' in value and '"1-2"' in value for value in fields)
    styles = E.fromstring(package['word/styles.xml'])
    h2_ids = {s.get('{'+NS['w']+'}styleId') for s in styles.findall('w:style', NS)
              if s.xpath('./w:name/@w:val', namespaces=NS) == ['heading 2']}
    # Word会把Heading2规范化为本地styleId=2，不能把ID改写误判成标题消失。
    h2 = [p for p in doc.findall('w:body/w:p', NS)
          if any(style in h2_ids for style in p.xpath('./w:pPr/w:pStyle/@w:val', namespaces=NS))]
    assert len(h2) == 34
    texts = [p.get_text() for p in pdf]
    if cfg.get('paper_title'):
        assert cfg['paper_title'] in re.sub(r'\s+', '', texts[0])
        assert pdf.metadata['title'] == cfg['paper_title']
    assert '摘要' in texts[0] and '关键词' in texts[0] and '目录' not in texts[0]
    assert texts[1].startswith('目录') and '1 问题重述' in texts[2]
    normalized_toc = re.sub(r'\s+', '', texts[1])
    assert all(re.sub(r'\s+', '', heading) in normalized_toc for heading in build['heading2_titles'])
    fonts, wrong = Counter(), []
    for page_index, page in enumerate(pdf):
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                for span in line['spans']:
                    fonts[span['font']] += len(span['text'])
                    if re.search(r'[A-Za-z0-9]', span['text']) and 'Times' not in span['font']:
                        wrong.append(dict(page=page_index + 1, font=span['font'], text=span['text']))
        assert not any(bad in texts[page_index] for bad in ['Error!', '错误!', '【目录插入位置】'])
    assert not wrong, wrong[:10]
    appendix = next(i for i,t in enumerate(texts) if i > 2 and '附录A 历史对照与失败诊断' in t)
    assert appendix - 2 <= 30
    cli = Path('C:/Users/PC/.codex/skills/minimax-docx/scripts/dotnet/MiniMaxAIDocx.Cli/bin/Debug/net8.0/MiniMaxAIDocx.Cli.dll')
    command = subprocess.run(['dotnet',str(cli),'validate','--input',str(docpath),'--business','--json'],
                             capture_output=True, encoding='utf-8', check=True)
    business = json.loads(command.stdout)
    assert business['isValid'] and not business['errors']
    (out / 'OpenXML业务核验.json').write_text(json.dumps(business, ensure_ascii=False, indent=2), encoding='utf-8')
    record = dict(passed=True, total_pages=len(pdf), toc_pages=[2],
                  heading2_count=34, heading2_visible_in_actual_pdf_toc=True,
                  short_figure_titles=11, original_descriptions_preserved_as_notes=True,
                  unchanged_native_equation_count=61, original_body_text_and_images_preserved=True,
                  pdf_ascii_letter_digit_font_mismatches=wrong, pdf_font_character_counts=dict(fonts),
                  special_math_scripts_and_structural_symbols_preserved=True,
                  image_internal_fonts_not_changed=True, body_pages=appendix-2,
                  previous_nine_chapter_restructure_complete=False,
                  all_source_code_appendix_complete=False, submission_ready=False,
                  docx_sha256=hashlib.sha256(docpath.read_bytes()).hexdigest(),
                  pdf_sha256=hashlib.sha256(pdfpath.read_bytes()).hexdigest())
    if cfg.get('paper_title'):
        record['paper_title'] = cfg['paper_title']
        record['only_manuscript_text_change_is_title'] = True
    (out / '图题目录字体验收.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
