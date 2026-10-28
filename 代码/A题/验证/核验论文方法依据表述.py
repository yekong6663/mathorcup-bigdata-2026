"""核对方法理由改写进入Markdown与Word，公式、表格和图片不受改写影响。"""
from pathlib import Path
from zipfile import ZipFile
import json,re,hashlib
from lxml import etree as E
from 润色论文方法依据 import REPLACEMENTS,revise
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'结果/A题/05_论文交付/排版修订_v4'
NS={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}


def main():
    md=(ROOT/'文档/04_写作与图表/论文排版内容_v4.md').read_text('utf8')
    with ZipFile(OUT/'A2603529_排版修订稿.docx') as z:
        doc=E.fromstring(z.read('word/document.xml'))
    word=''.join(doc.xpath('.//w:t/text()',namespaces=NS))
    for old,new in REPLACEMENTS:
        assert old not in md and md.count(new)==1,old[:70]
        # Math symbols are OMML and do not belong to w:t.
        plain=re.sub(r'\$[^$]*\$','',new)
        if '$' not in new:assert new in word,new[:70]
    original=md
    for old,new in REPLACEMENTS:original=original.replace(new,old,1)
    assert revise(original)==md
    def equations(s):return re.findall(r'\\\[.*?\\\]',s,re.S)
    def tables(s):return [line for line in s.splitlines() if line.startswith('|')]
    def images(s):return re.findall(r'^!\[.*$',s,re.M)
    assert equations(original)==equations(md) and tables(original)==tables(md) and images(original)==images(md)
    assert original[original.index('# 十、参考文献'):]==md[md.index('# 十、参考文献'):]
    for citation in ['[3]','[4]','[6]']:assert citation in md.split('# 十、参考文献')[0]
    bad=r'(?:实现依据|根据文献|依据文献|参照文献)\s*[\[【]|依据\s*[\[【]\s*\d'
    assert not re.search(bad,md) and not re.search(bad,word)
    result=dict(passed=True,revised_passages=len(REPLACEMENTS),
        equations_unchanged=True,tables_unchanged=True,images_unchanged=True,
        reference_list_unchanged=True,normal_citations_preserved=[3,4,6],
        source_only_rationale_phrases_found=0,preview_images_generated=False)
    (OUT/'方法依据表述核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
