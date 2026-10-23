"""核对官方名单与论文队号；只产生证据记录，不拟合或虚构获奖概率。"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import Counter
import hashlib
import io
import json
import re
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / '学习'
OUT = STUDY / '13_选题获奖潜力分析'
OUT.mkdir(exist_ok=True)
papers = json.loads((STUDY / '论文索引.json').read_text(encoding='utf-8'))
sources = json.loads((STUDY / '00_来源与官方资料/获奖名单/名单来源.json').read_text(encoding='utf-8'))
wanted = {(2023,5),(2024,1),(2024,2),(2024,3),(2024,6),(2025,1),(2025,5),(2025,7)}
selected = [p for p in papers if (p['year'],p['number']) in wanted]
assert len(selected) == 8
used = {e['file'] for p in selected for e in p['award_evidence']}
source_map = {s['file']:s for s in sources if s['stage'] == '复赛' and s['file'] in used}
def fetch_source(s):
    response = requests.get(s['url'], timeout=60)
    response.raise_for_status()
    assert response.content.startswith(b'%PDF-')
    reader = PdfReader(io.BytesIO(response.content))
    local = STUDY / '00_来源与官方资料/获奖名单' / s['file']
    return s['file'], {'url': s['url'], 'notice': s['notice'],
                       'sha256': hashlib.sha256(response.content).hexdigest(),
                       'local_matches_official': hashlib.sha256(local.read_bytes()).hexdigest() == hashlib.sha256(response.content).hexdigest(),
                       'pages': [p.extract_text() or '' for p in reader.pages]}
with ThreadPoolExecutor(max_workers=4) as pool:
    official = dict(pool.map(fetch_source, source_map.values()))

cases = []
for p in selected:
    path = STUDY / p['pdf']
    first = PdfReader(path).pages[0].extract_text() or ''
    assert p['team'] in re.sub(r'\s+', '', first), p['team']
    evidence = []
    for e in p['award_evidence']:
        remote = official[e['file']]
        assert remote['local_matches_official'], e['file']
        hits = []
        for page_no,text in enumerate(remote['pages'], 1):
            for line in text.splitlines():
                if p['team'] in line:
                    assert e['grade'] in line, (p['team'],line)
                    hits.append({'physical_page':page_no,'line':line})
        assert len(hits) == 1, (p['team'],hits)
        evidence.append({**e,'verified_hits':hits,'official_file_sha256':remote['sha256'],
                         'local_matches_official':remote['local_matches_official']})
    cases.append({'id':f"{p['year']}-{p['number']:02}", 'year':p['year'], 'team':p['team'],
                  'title':p['title'], 'task':p['task'], 'track_in_that_year':p['track'],
                  'award_label':p['award'], 'models_reported_by_author':p['models'],
                  'flow':p['flow'], 'review_caveat':p['review'], 'paper':p['pdf'],
                  'paper_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                  'paper_read_pages_this_analysis':[1], 'abstract_read':first,
                  'evidence':evidence})

medals = []
for year,team,grade,url,filename,notice in [
 (2023,'MCB2302397','金奖','https://publicqn.saikr.com/2024/02/06/266_65c2034f2b15c.png','2023金银铜奖名单.png','https://m.saikr.com/contest/notice_detail/18152'),
 (2024,'MCB2400002','银奖','https://publicqn.saikr.com/2025/03/24/356_67e11704dd494.jpg','2024金银铜奖名单.jpg','https://m.saikr.com/contest/notice_detail/29332'),
]:
    r = requests.get(url,timeout=60)
    r.raise_for_status()
    local = STUDY / '00_来源与官方资料' / filename
    assert hashlib.sha256(local.read_bytes()).hexdigest() == hashlib.sha256(r.content).hexdigest()
    medals.append({'year':year,'team':team,'grade':grade,'notice':notice,'image_url':url,
                   'sha256':hashlib.sha256(r.content).hexdigest(),
                   'verification':'目视核对名单图片中的队号与奖项，并确认本地图片与当前官方图片哈希一致；不认定收录PDF为最终答辩版本'})

rules = []
for year in (2023,2024,2025,2026):
    url = f'https://m.saikr.com/vse/bigdata{year}'
    r = requests.get(url,timeout=60)
    r.raise_for_status()
    r.encoding = 'utf-8'
    text = BeautifulSoup(r.text,'html.parser').get_text('\n',strip=True)
    start = text.find('四、评测标准')
    if start < 0:
        start = text.find('四、\n评测标准')
    if start < 0:
        start = text.find('评测标准')
    end = text.find('大赛奖励', start)
    assert start >= 0 and end > start, year
    excerpt = re.sub(r'\n[五六七]、\s*$', '', text[start:end]).strip()
    dimensions = re.findall(r'（[1-4]）([^\n]+)', excerpt)
    assert dimensions == ['参赛论文', '项目完成度', '模型泛化性能', '创新性'], (year, dimensions)
    rules.append({'year':year,'url':url,'official_dimensions':dimensions,
                  'evaluation_summary':'考察论文中的方法说明和结果、代码与运行指引、面向实际任务的测试表现，以及解决方案的创新。',
                  'sha256_of_evaluation_section':hashlib.sha256(excerpt.encode('utf-8')).hexdigest()})

grades = Counter(e['grade'] for p in papers for e in p['award_evidence'] if e['stage'] == '复赛')
result = {'checked_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
          'scope':'2023–2025大数据独立赛事；不混入普通MathorCup奖项，不以赛道字母跨年匹配主题',
          'sample':{'official_selected_papers':len(papers),'verified_team_awards':sum(bool(p['award_evidence']) for p in papers),
                    'final_stage_grades_in_selected_sample':dict(grades),
                    'sampling_warning':'优秀论文为主办方选择性公开样本，不代表全体参赛队或全体获奖论文；不能用样本内占比估计获奖率'},
          'case_count':len(cases),'cases':cases,'medal_checks':medals,'rules':rules,
          'award_probability_estimate':None,
          'rating_basis':'用户要求由助手负责实现；依当前数据可得性、验证可识别性与一周赛期进行条件比较；未完成两道原题基线或终稿，不把当前评级写成实测概率'}
(OUT / '官方案例与评测要求核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('已核实8篇论文队号、4份官方名单PDF、2份金银奖图片、4届公开评测要求。')
print(json.dumps(result['sample'],ensure_ascii=False))
for item in rules:
    print(item['year'],item['official_dimensions'])
