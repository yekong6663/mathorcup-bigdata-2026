"""接入四张结果插图并统一正文图号，保持原模型和实验产物不变。"""
from pathlib import Path
import re
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'结果/A题/04_论文图表/三问补充_v1'


def block(number,name,paragraph):
    return f'\n\n![{name}]({(OUT/(name+".png")).as_posix()})\n\n**图{number}　{name}**\n\n{paragraph}\n\n'


def enhance_results(text):
    assert len(re.findall(r'^!\[',text,re.M))==10
    mapping={8:9,9:10,10:14}
    text=re.sub(r'图\s*(10|9|8)(?!\d)',lambda m:'图'+str(mapping[int(m[1])]),text)
    q1=block(8,'等级混淆图',
        '两幅矩阵分别展示冻结PLS和改进流程在未附加遮蔽输入上的等级判定，按真实均分等级逐行归一化，括号为评价单元数。'
        '4—6级精确命中由98/728提高至152/728，改善主要来自4级和5级，6级仍为2/18。'
        '因此将连续误差降低与等级识别分别评价，并结合各等级数量理解比例变化；图中两轮记录来自同一批250款啤酒。')
    text=text.replace('## 6.7 同划分模型对比',q1+'## 6.7 同划分模型对比',1)
    q2=block(11,'重要性一致图',
        '每个点对应一个感官目标，横轴为固定Ridge系数与同规格置换重要性的字段排序相关，纵轴为两者Top-3集合的Jaccard，虚线表示各自中位数。'
        '50个目标的排序相关中位数为0.628，集合Jaccard中位数为0.50，其中1个目标的两组Top-3没有共同成分。'
        '该图刻画重要性解释对计算方法的敏感性，与重采样稳定性共同用于判断候选依据，不将两种一致性混为同一指标。')
    # Present the tall stability plot before its evidence grading, avoiding a sparse preceding page.
    start=text.index('**表 7-4　证据分级**');stop=text.index('评价结果见图10。',start)
    evidence=text[start:stop]
    text=text[:start]+text[stop:]
    text=text.replace('## 7.4 化学合理性的量化与反例',evidence+'\n'+q2+'## 7.4 化学合理性的量化与反例',1)
    # The old text attached the 20/20 resampling comparison to the wrong reference method.
    old='20个固定种子下，新修正相对原强制投影在投影距离、相关误差和协方差误差上的改善均为20/20；边缘距离改善次数分别为Tripel 13/20、Kriek 19/20、Lambic 7/20。'
    new='在20组固定随机重复中，当前生成谱相对同预算训练样本重采样的投影距离、相关误差和协方差误差改善均为20/20；边缘距离改善次数分别为Tripel 13/20、Kriek 19/20、Lambic 7/20。'
    assert old in text or new in text
    text=text.replace(old,new,1)
    q3=block(12,'生成质量对比图',
        '在相同划分与种子下配对后，先对每组随机重复的六折指标等权汇总，再分别计算当前谱相对训练样本重采样及原强制投影的误差变化，负值表示改善。'
        '相对重采样，三种风格的结构指标均在20组重复中改善，但边缘距离并非全部改善；相对强制投影，各指标均值的变化幅度小于0.021%，门控修正的主要收益在于减少不必要改动。'
        '图中散点为内部随机性检查，菱形为20组重复的均值，不将随机种子数量作为真实样本量。')
    text=text.replace('同一训练划分的原量表PLS预测器将每条谱映射为50维感官画像：',
        q3+'同一训练划分的原量表PLS预测器将每条谱映射为50维感官画像：',1)
    q4=block(13,'风格画像对照图',
        '统一选取麦芽香、酒花香、酯香及五项整体感官指标，展示生成谱预测均值、10%—90%分布区间、真实风格均值和训练均值参照。'
        '生成分布按各折真实留出酒款数加权混合，Tripel、Kriek、Lambic分别对应28、10、11款真实酒，部分维度仍与实测群体均值存在偏差。'
        '区间表示生成谱的预测分布而非置信区间，汇总均值也不能替代表8-1的逐折画像误差；全部50维画像保留在计算结果中。')
    text=text.replace('## 8.3 竞争风格目标与约束迁移',q4+'## 8.3 竞争风格目标与约束迁移',1)
    text=text.replace('| 边缘距离改善种子数 |','| 边缘距离优于重采样次数 |')
    figures=re.findall(r'^\*\*图(\d+)\s+',text,re.M)
    assert list(map(int,figures))==list(range(1,15)),figures
    assert len(re.findall(r'^!\[',text,re.M))==14
    return text
