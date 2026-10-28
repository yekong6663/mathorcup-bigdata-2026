"""只为摘要的指定方法、结构及结果加粗；逐字保留文本及其他部件。"""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from copy import deepcopy
import json,hashlib
from lxml import etree as E

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'结果/A题/05_论文交付/排版修订_v4'
CFG=ROOT/'代码/A题/配置/摘要重点加粗.json'
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
NS={'w':W[1:-1]}


def phrase_config():
    return json.loads(CFG.read_text(encoding='utf8'))['phrases']


def apply_emphasis(root):
    active=False;paragraphs=[];hits=[];bold_count=0;total=0
    for p in root.findall('w:body/w:p',NS):
        text=''.join(t.text or '' for t in p.iter(W+'t'))
        if text=='摘要':active=True;continue
        if text.startswith('关键词'):break
        if not active:continue
        assert not any(p.find('.//'+W+tag) is not None for tag in ['hyperlink','fldChar','drawing'])
        paragraphs.append(p);spans=[]
        for phrase in phrase_config():
            start=text.find(phrase)
            if start>=0:
                assert text.find(phrase,start+1)<0,phrase
                spans.append((start,start+len(phrase)));hits.append(phrase)
        spans.sort()
        assert all(spans[k][1]<=spans[k+1][0] for k in range(len(spans)-1))
        total+=len(text);bold_count+=sum(b-a for a,b in spans)
        offset=0
        for run in list(p.findall('w:r',NS)):
            value=''.join(t.text or '' for t in run.findall(W+'t'))
            if not value:continue
            assert all(child.tag in [W+'rPr',W+'t'] for child in run)
            cuts={0,len(value)}
            for a,b in spans:
                for pos in [a-offset,b-offset]:
                    if 0<pos<len(value):cuts.add(pos)
            cuts=sorted(cuts)
            for a,b in zip(cuts,cuts[1:]):
                selected=any(lo<=offset+a<hi for lo,hi in spans)
                new=E.Element(W+'r',dict(run.attrib));oldpr=run.find('w:rPr',NS)
                pr=deepcopy(oldpr) if oldpr is not None else E.Element(W+'rPr')
                # Both Western and complex-script bold are explicit to avoid inherited formatting.
                for tag in ['b','bCs']:
                    for old in list(pr.findall('w:'+tag,NS)):pr.remove(old)
                insertion=max([i+1 for i,child in enumerate(pr) if child.tag in [W+'rStyle',W+'rFonts']]+[0])
                for tag in ['b','bCs']:
                    el=E.Element(W+tag);el.set(W+'val','1' if selected else '0')
                    pr.insert(insertion,el);insertion+=1
                new.append(pr);t=E.SubElement(new,W+'t');t.set('{http://www.w3.org/XML/1998/namespace}space','preserve');t.text=value[a:b]
                run.addprevious(new)
            p.remove(run);offset+=len(value)
        assert ''.join(t.text or '' for t in p.iter(W+'t'))==text
    assert len(paragraphs)==5
    assert sorted(hits)==sorted(phrase_config())
    assert .08<bold_count/total<.30
    return dict(paragraphs=5,phrases=len(hits),bold_characters=bold_count,
        abstract_characters=total,bold_fraction=bold_count/total,text_unchanged=True)


def main():
    path=OUT/'A2603529_排版修订稿.docx'
    with ZipFile(path) as z:parts={n:z.read(n) for n in z.namelist()}
    root=E.fromstring(parts['word/document.xml'])
    before=root.xpath('//w:t/text()',namespaces=NS)
    result=apply_emphasis(root)
    assert ''.join(root.xpath('//w:t/text()',namespaces=NS))==''.join(before)
    parts['word/document.xml']=E.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for name,data in parts.items():z.writestr(name,data)
    md=ROOT/'文档/04_写作与图表/论文排版内容_v4.md'
    text=md.read_text(encoding='utf8');a=text.index('## 摘要');b=text.index('**关键词**',a);abstract=text[a:b]
    for phrase in phrase_config():
        if '**'+phrase+'**' not in abstract:abstract=abstract.replace(phrase,'**'+phrase+'**')
    md.write_text(text[:a]+abstract+text[b:],encoding='utf8')
    result['config_sha256']=hashlib.sha256(CFG.read_bytes()).hexdigest()
    (OUT/'摘要加粗修订记录.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
