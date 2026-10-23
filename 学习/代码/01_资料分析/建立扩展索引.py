"""编目新论文，不把关键词抽取或下载状态当作深读。"""
from pathlib import Path
from collections import Counter
import json
import re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'学习/11_扩展论文学习'
path = OUT/'论文索引.json'
papers = json.loads(path.read_text(encoding='utf-8'))
tasks = {
    (2020,'A'): '通信流量聚类与节能控制', (2020,'B'): '遥感图像分割',
    (2021,'A'): '车辆运动与路径规划', (2021,'B'): '团簇能量与结构优化',
    (2021,'C'): '传热机理与设计优化', (2021,'D'): '切割下料优化',
    (2022,'A'): '指纹快速检索', (2022,'B'): '多机器人协同调度',
    (2022,'C'): '车辆运动与路径规划', (2022,'D'): '基站选址与覆盖',
    (2023,'A'): '信用组合与QUBO', (2023,'B'): '多目标列车时刻表',
    (2023,'C'): '物流网络预测与应急调运', (2023,'D'): '飞行风险与评价',
    (2024,'A'): '通信网络PCI组合优化', (2024,'B'): '甲骨文分割与识别',
    (2024,'C'): '货量预测与人员排班', (2024,'D'): '矿山配置与QUBO',
    (2025,'A'): '神经算子与风阻代理模型', (2025,'B'): '搬迁补偿与空间优化',
    (2025,'C'): '音频处理与综合评价', (2025,'D'): '货量预测与车辆调度',
}
for paper in papers:
    if not paper.get('title'):
        prefix = re.split(r'摘\s*要',paper['first_page'])[0]
        lines = [s.strip() for s in prefix.splitlines() if s.strip()
            and not re.search(r'队伍编号|题号|赛道|第.*页.*共.*页',s)
            and not re.fullmatch(r'[0-9IVX]+',s.strip())]
        title = ''.join(lines)
        if len(lines)==2 and lines[0]==lines[1]: title=lines[0]
        if paper['id']=='MC2025-A-01':
            title='基于傅里叶神经算子的高雷诺数湍流下汽车风阻快速预测方法'
        paper['title']=title
    paper['category']=tasks[(paper['year'],paper['track'])]
    paper['text_quality']=('字体映射异常，题名已目视核对；正文需看PDF原图，不可直接用提取文本'
        if paper['id']=='MC2025-A-01' else '正文可检索，公式和图表仍需核对PDF原图')
    if paper['study']=='已下载及提取全文，待逐篇深读':
        paper['study']='已下载、提取全文并完成题名/题型编目；未标记为深读或复现'
path.write_text(json.dumps(papers,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
lines=['# 扩展论文索引与学习入口','',
    '核查日期：2026-10-23。本目录新增59篇官方公开论文：2020年大数据赛9篇，普通MathorCup 2021—2025年50篇。原有2021—2025年大数据赛40篇仍在原目录，合计99篇PDF原文。','',
    '大数据独立赛项自2020年开始执行，见[2020章程](https://www.mathorcup.org/detail/2309)；本次补到首届，不虚构2019年及更早的大数据赛论文。普通赛和大数据赛是不同赛事，不能混算届次或奖项。','',
    '来源：[2020年大数据赛官方发布](https://mathorcup.org/detail/2394)、[普通赛官方历年优秀论文发布](https://m.saikr.com/contest/notice_detail/39400)。仅供学习参考，禁止抄袭，论文权利归原权利人，不为其附加开源许可。','',
    '合集收录身份已确认，具体一等奖/金银铜等级未逐队核对，不将文件名中的“优秀论文”自动视为一等奖。原始大压缩包仅留本机、Git忽略；单篇PDF、提取文本、SHA-256及来源记录纳入私密仓库。','',
    '下载/编目与掌握程度分开记录，查看[机器可读索引](论文索引.json)的study字段。字体映射异常的MC2025-A-01已目视核对题名，正文暂不作为可直接引用的提取文本。','',
    '## 2020年大数据竞赛','', '| 编号 | 题型 | 原文题名 | 页数 |','|---|---|---|---|']
for p in papers:
    if p['year']==2020:lines.append(f"| {p['id']} | {p['category']} | [{p['title']}]({p['pdf']}) | {p['pages']} |")
for year in range(2021,2026):
    lines+=['',f'## {year}年普通MathorCup','', '| 编号 | 题型 | 原文题名 | 页数 |','|---|---|---|---|']
    for p in papers:
        if p['year']==year:lines.append(f"| {p['id']} | {p['category']} | [{p['title']}]({p['pdf']}) | {p['pages']} |")
lines+=['','## 可恢复的资料处理','',
    '运行命令：`python 代码/01_资料分析/扩充论文资料.py download`、`inventory`、`extract`，再运行`python 代码/01_资料分析/建立扩展索引.py`。提取只读取PDF成员到固定目标，拒绝路径穿越，不执行压缩包内程序。','',
    f"本次论文总页数：{sum(p['pages'] for p in papers)}页；页数是文件物理页，不等于已读页数。各PDF哈希与压缩包原始成员对应关系见[论文索引](论文索引.json)，下载地址和包哈希见[来源记录](00_来源/来源记录.json)。",'']
if (OUT/'03_重点选读').exists():
    lines+=['## 重点选读与方法掌握','',
        '本轮12篇完成关键章节核读，并以12组自造小例检验对应公式/失败条件，未进行原论文真实数据完整复现。其余47篇仍是编目状态。','',
        '[跨赛事迁移规则](04_跨赛事迁移与执行规则.md) · [推演结果](方法推演结果.json) · [核读页码与片段](关键页核读记录.json) · [校验报告](资料与学习校验报告.json)','',
        '| 论文 | 重点学习 | 核读物理页 |','|---|---|---|']
    for p in papers:
        if p.get('note'):
            lines.append(f"| {p['id']} | [{p['category']}]({p['note']}) | {','.join(map(str,p['read_pages']))} |")
    lines+=['','再次验证：先运行`python 代码/07_验证与可视化/普通赛方法推演.py`，再运行`python 代码/01_资料分析/核对扩展学习.py`；目录索引用`建立扩展索引.py`更新。','']
(OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps({'新增':len(papers),'按年份':dict(sorted(Counter(p['year'] for p in papers).items())),
    '按赛事':dict(Counter(p['competition'] for p in papers))},ensure_ascii=False))
