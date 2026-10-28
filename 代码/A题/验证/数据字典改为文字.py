"""按原行顺序展开数据字典和连接规则，逐字段保留文字信息。"""
import re


def convert(text):
    start=text.index('## 5.1 数据字典');end=text.index('## 5.2 缺失与异常',start)
    source=text[start:end];output=['## 5.1 数据字典',''];headers=None;records=[]
    for line in source.splitlines()[1:]:
        if not line.startswith('|'):continue
        values=[re.sub(r'[`*]','',v.strip()) for v in line.strip().strip('|').split('|')]
        if all(re.fullmatch(r':?-+:?',v.replace(' ','')) for v in values):continue
        if values[0] in ['文件','检查项']:
            headers=values;continue
        assert headers is not None and len(values)==len(headers)
        fields=list(zip(headers,values))
        paragraph='；'.join(name+'：'+value for name,value in fields)+'。'
        output.extend([paragraph,'']);records.append(fields)
    assert len(records)==12 and all(len(r)==5 for r in records[:8]) and all(len(r)==3 for r in records[8:])
    converted='\n'.join(output)+'\n'
    assert '|' not in converted and '\t' not in converted
    for row in records:
        for name,value in row:assert name+'：'+value in converted
    text=text[:start]+converted+text[end:]
    # Two tables have been replaced; keep the remaining chapter-five captions consecutive.
    text=re.sub(r'表\s*5-([3-5])',lambda m:'表 5-'+str(int(m[1])-2),text)
    return text
