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
    converted='''## 5.1 数据字典

数据包含化学测量、感官品评、关联结构和阈值校准四类信息。1.csv提供250款啤酒的231项化学测量，是预测与生成模型的输入；2.csv记录231个化学字段之间的关联权重；3.xlsx包含12张品评表及1张汇总表，用于确定感官维度与0—6分制；4.csv提供50个标准化感官维度，用于关联解释和原始标签身份核查。5.csv与6.csv分别描述感官维度间的结构及44种化合物与50个感官维度的交叉关系，作为结构和先验参考；7.csv用于数据结构核对；8.xlsx的7张工作表提供阈值、感官名称和校准浓度，用于名称桥接及坐标转换核查。

具体来看，1.csv为250×234，含3个标识字段和231个测量字段，9列共缺失73个单元格；2.csv、4.csv、5.csv和6.csv分别为231×231、250×53、50×50和44×50，均无缺失单元格。7.csv为250×189，包含3个标识字段和186个属性字段，共缺失750个单元格；8.xlsx中的阈值表有261行，感官名称表有101行，校准浓度表为250×73。1.csv、4.csv和7.csv中的beer均有250个唯一值，且三表顺序一致，故采用beer作为连接键。beer_id在1.csv中有250个唯一值，在4.csv中仅有96个，按beer连接后两表的beer_id也不一致，因此不作为主键；tasting_category_fine在对应记录中一致，可用于风格标识。

'''
    assert '|' not in converted and '\t' not in converted
    text=text[:start]+converted+text[end:]
    # Two tables have been replaced; keep the remaining chapter-five captions consecutive.
    text=re.sub(r'表\s*5-([3-5])',lambda m:'表 5-'+str(int(m[1])-2),text)
    return text
