"""原包定点修订图题、二级标题目录与西文字体；模型正文、公式内容和图片保持。"""
from pathlib import Path
from copy import deepcopy
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import re
import sys
from lxml import etree as E

ROOT = Path(__file__).resolve().parents[3]
NS = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
      'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math'}
CONFIG = ROOT / '代码/A题/配置/图题目录字体修订_v2.json'


def q(name):
    prefix, local = name.split(':')
    return '{' + NS[prefix] + '}' + local


def child(parent, name, first=False):
    node = parent.find(name, NS)
    if node is None:
        node = E.Element(q(name))
        parent.insert(0, node) if first else parent.append(node)
    return node


def set_font(properties, face):
    font = child(properties, 'w:rFonts', first=True)
    for key in ['asciiTheme', 'hAnsiTheme', 'cstheme', 'csTheme']:
        font.attrib.pop(q('w:' + key), None)
    for key in ['ascii', 'hAnsi', 'cs']:
        font.set(q('w:' + key), face)
    font.set(q('w:hint'), 'default')


def plain_paragraph(text, style=None):
    p = E.Element(q('w:p'))
    props = child(p, 'w:pPr', first=True)
    if style:
        child(props, 'w:pStyle', first=True).set(q('w:val'), style)
    r = E.SubElement(p, q('w:r'))
    E.SubElement(r, q('w:t')).text = text
    return p


def set_outline(p, level):
    props = child(p, 'w:pPr', first=True)
    child(props, 'w:outlineLvl').set(q('w:val'), str(level))


def math_signature(root):
    values = []
    for math in root.xpath('//m:oMath', namespaces=NS):
        clone = deepcopy(math)
        for p in clone.xpath('.//w:rPr|.//m:rPr', namespaces=NS):
            p.getparent().remove(p)
        values.append(E.tostring(clone, method='c14n'))
    return hashlib.sha256(b''.join(values)).hexdigest()


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
    source = ROOT / cfg['source_docx']
    out = ROOT / cfg['output_dir']
    if (out / '图题目录字体构建记录.json').exists():
        raise FileExistsError(f'拒绝覆盖修订稿：{out}')
    with ZipFile(source) as package:
        blobs = {name: package.read(name) for name in package.namelist()}
    doc = E.fromstring(blobs['word/document.xml'])
    styles = E.fromstring(blobs['word/styles.xml'])
    settings = E.fromstring(blobs['word/settings.xml'])
    original_math = math_signature(doc)
    original_math_text = doc.xpath('//m:t/text()', namespaces=NS)
    body = doc.find('w:body', NS)
    style_map = {s.get(q('w:styleId')): s for s in styles.findall('w:style', NS)}
    # Word当前稿的二级标题是自定义“标题21”，既无Heading2身份也无大纲级别。
    normal_id = next(s.get(q('w:styleId')) for s in styles.findall('w:style', NS)
                     if s.get(q('w:default')) == '1' and s.get(q('w:type')) == 'paragraph')
    h2 = E.Element(q('w:style'), {q('w:type'): 'paragraph', q('w:styleId'): 'Heading2'})
    E.SubElement(h2, q('w:name'), {q('w:val'): 'heading 2'})
    E.SubElement(h2, q('w:basedOn'), {q('w:val'): normal_id})
    E.SubElement(h2, q('w:next'), {q('w:val'): normal_id})
    E.SubElement(h2, q('w:qFormat'))
    h2p = E.SubElement(h2, q('w:pPr'))
    E.SubElement(h2p, q('w:keepNext'))
    E.SubElement(h2p, q('w:spacing'), {q('w:before'): '160', q('w:after'): '80'})
    E.SubElement(h2p, q('w:outlineLvl'), {q('w:val'): '1'})
    h2r = E.SubElement(h2, q('w:rPr'))
    E.SubElement(h2r, q('w:rFonts'), {q('w:eastAsia'): '黑体'})
    E.SubElement(h2r, q('w:b'))
    E.SubElement(h2r, q('w:sz'), {q('w:val'): '24'})
    if 'Heading2' in style_map:
        styles.remove(style_map['Heading2'])
    styles.append(h2)
    captions, headings = [], []
    for p in list(body.findall('w:p', NS)):
        text = ''.join(p.xpath('.//w:t/text()', namespaces=NS))
        sid = p.xpath('./w:pPr/w:pStyle/@w:val', namespaces=NS)
        if sid == ['21']:
            style = child(child(p, 'w:pPr', first=True), 'w:pStyle', first=True)
            if text == '摘要':
                style.set(q('w:val'), normal_id)
                set_outline(p, 9)
                props = child(p, 'w:pPr', first=True)
                child(props, 'w:jc').set(q('w:val'), 'center')
                for run in p.findall('w:r', NS):
                    child(child(run, 'w:rPr', first=True), 'w:b')
            else:
                style.set(q('w:val'), 'Heading2')
                set_outline(p, 1)
                headings.append(text)
        match = re.match(r'^图(\d+)[\s\u3000]+(.+)$', text)
        if match:
            num, description = match.groups()
            assert num in cfg['captions']
            assert not p.xpath('.//m:oMath|.//w:drawing', namespaces=NS)
            old = text
            title = f"图{num}　{cfg['captions'][num]}"
            for element in list(p):
                if element.tag != q('w:pPr'):
                    p.remove(element)
            E.SubElement(E.SubElement(p, q('w:r')), q('w:t')).text = title
            props = child(p, 'w:pPr', first=True)
            child(props, 'w:keepNext').set(q('w:val'), '1')
            child(props, 'w:jc').set(q('w:val'), 'center')
            set_outline(p, 9)
            note = plain_paragraph('图注：' + description)
            note_props = child(note, 'w:pPr', first=True)
            child(note_props, 'w:keepLines')
            child(note_props, 'w:spacing').set(q('w:after'), '60')
            p.addnext(note)
            captions.append(dict(number=int(num), before=old, after=title, note='图注：' + description))
    assert len(captions) == 11 and len(headings) == 34
    for instruction in doc.xpath('//w:instrText', namespaces=NS):
        if instruction.text and instruction.text.lstrip().startswith('TOC '):
            instruction.text = re.sub(r'\\o\s+"1-1"', r'\\o "1-2"', instruction.text)
    for field in doc.xpath('//w:fldSimple', namespaces=NS):
        old = field.get(q('w:instr'), '')
        if old.startswith('TOC '):
            field.set(q('w:instr'), re.sub(r'\\o\s+"1-1"', r'\\o "1-2"', old))
    # 明确默认/样式/直接格式；清除西文字体主题槽，避免其覆盖新罗马。
    defaults = child(child(styles, 'w:docDefaults', first=True), 'w:rPrDefault')
    set_font(child(defaults, 'w:rPr'), cfg['western_font'])
    for style in styles.findall('w:style', NS):
        set_font(child(style, 'w:rPr'), cfg['western_font'])
        if style.get(q('w:styleId')) in ['TOC1', 'TOC2']:
            props = child(style, 'w:pPr')
            spacing = child(props, 'w:spacing')
            spacing.set(q('w:before'), '0'); spacing.set(q('w:after'), '0')
            spacing.set(q('w:line'), '230'); spacing.set(q('w:lineRule'), 'exact')
            child(style.find('w:rPr', NS), 'w:sz').set(q('w:val'), '19')
    for props in doc.xpath('//w:rPr', namespaces=NS):
        set_font(props, cfg['western_font'])
    for run in doc.xpath('//w:r', namespaces=NS):
        set_font(child(run, 'w:rPr', first=True), cfg['western_font'])
    math_normal, math_special = 0, 0
    for run in doc.xpath('//m:r', namespaces=NS):
        text = ''.join(run.xpath('./m:t/text()', namespaces=NS))
        if not any(ch.isalpha() or ch.isdigit() for ch in text):
            continue
        mprops = child(run, 'm:rPr', first=True)
        wprops = child(run, 'w:rPr')
        set_font(wprops, cfg['western_font'])
        if mprops.find('m:scr', NS) is not None:
            # 花体/双线体/数学无衬线是符号书体，保留数学语义及专用字形。
            math_special += 1
            continue
        style = mprops.find('m:sty', NS)
        val = style.get(q('m:val')) if style is not None else 'i'
        child(mprops, 'm:nor')
        child(wprops, 'w:i').set(q('w:val'), '1' if val in ['i', 'bi'] else '0')
        child(wprops, 'w:b').set(q('w:val'), '1' if val in ['b', 'bi'] else '0')
        math_normal += 1
    child(settings, 'w:updateFields').set(q('w:val'), 'true')
    assert math_signature(doc) == original_math
    assert doc.xpath('//m:t/text()', namespaces=NS) == original_math_text
    for name, root in [('word/document.xml', doc), ('word/styles.xml', styles), ('word/settings.xml', settings)]:
        blobs[name] = E.tostring(root, encoding='UTF-8', xml_declaration=True, standalone=True)
    # 页码等其他文本部件亦明确西文字体，不修改图片和关系。
    for name, data in list(blobs.items()):
        if re.fullmatch(r'word/(footer|header)\d+\.xml', name):
            root = E.fromstring(data)
            for run in root.xpath('//w:r', namespaces=NS):
                set_font(child(run, 'w:rPr', first=True), cfg['western_font'])
            blobs[name] = E.tostring(root, encoding='UTF-8', xml_declaration=True, standalone=True)
    out.mkdir(parents=True, exist_ok=True)
    target = out / (cfg['output_name'] + '.docx')
    with ZipFile(target, 'w', ZIP_DEFLATED) as package:
        for name, value in blobs.items():
            package.writestr(name, value)
    md = ROOT / cfg['source_markdown']
    md_text = md.read_text(encoding='utf-8')
    def short_line(match):
        n, description = match.groups()
        if description == cfg['captions'][n]:
            return match.group(0)
        return f"**图{n}　{cfg['captions'][n]}**\n\n图注：{description}"
    md_text, replacements = re.subn(r'^(?:\*\*)?图(\d+)[ \u3000]+(.+?)(?:\*\*)?$', short_line, md_text, flags=re.M)
    assert replacements == 11
    md.write_text(md_text, encoding='utf-8')
    record = dict(source=cfg['source_docx'], source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  output=target.relative_to(ROOT).as_posix(), figure_captions=captions,
                  heading2_count=len(headings), heading2_titles=headings, toc_levels='1-2',
                  western_font=cfg['western_font'], math_normal_text_runs=math_normal,
                  preserved_special_math_script_runs=math_special,
                  native_math_text_and_structure_unchanged=True,
                  equation_math_font_for_structural_symbols_preserved=True,
                  images_changed=False, stage='awaiting_Word_update_render_and_font_audit',
                  previous_nine_chapter_restructure_not_performed_in_this_targeted_revision=True)
    (out / '图题目录字体构建记录.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in record.items() if k not in ['figure_captions','heading2_titles']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
