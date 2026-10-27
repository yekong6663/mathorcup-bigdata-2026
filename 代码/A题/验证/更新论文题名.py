"""保留格式和研究正文，只更新稿件题名及文档属性。"""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
from lxml import etree as E

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / '代码/A题/配置/论文题名修订_v3.json'
NS = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
      'dc': 'http://purl.org/dc/elements/1.1/'}


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
    source = ROOT / cfg['source_docx']
    out = ROOT / cfg['output_dir']
    out.mkdir(parents=True, exist_ok=True)
    target = out / (cfg['output_name'] + '.docx')
    if target.exists():
        raise FileExistsError(f'已有稿件，禁止覆盖：{target}')
    with ZipFile(source) as z:
        package = {name: z.read(name) for name in z.namelist()}
    doc = E.fromstring(package['word/document.xml'])
    title = doc.find('w:body/w:p', NS)
    nodes = title.findall('.//w:t', NS)
    assert ''.join(node.text or '' for node in nodes) == cfg['previous_title']
    nodes[0].text = cfg['paper_title']
    for node in nodes[1:]:
        node.text = ''
    core = E.fromstring(package['docProps/core.xml'])
    field = core.find('dc:title', NS)
    if field is None:
        field = E.SubElement(core, '{' + NS['dc'] + '}title')
    field.text = cfg['paper_title']
    for name, root in [('word/document.xml', doc), ('docProps/core.xml', core)]:
        package[name] = E.tostring(root, encoding='UTF-8', xml_declaration=True, standalone=True)
    with ZipFile(target, 'w', ZIP_DEFLATED) as z:
        for name, data in package.items():
            z.writestr(name, data)
    changed = []
    for relative in cfg['markdown_sources']:
        path = ROOT / relative
        text = path.read_text(encoding='utf-8')
        old = '# ' + cfg['previous_title']
        new = '# ' + cfg['paper_title']
        assert text.startswith(old + '\n') or text.startswith(new + '\n')
        path.write_text(new + text[len(old):], encoding='utf-8')
        changed.append(relative)
    record = dict(previous_title=cfg['previous_title'], paper_title=cfg['paper_title'],
                  source_docx=cfg['source_docx'], source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  changed_markdown=changed, references=cfg['title_references'])
    (out / '题名修订记录.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
