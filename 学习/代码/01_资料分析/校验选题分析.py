"""验证报告所用队号、原文哈希与证据链接，防止选题分析引用失配。"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import ast
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / '学习/13_选题获奖潜力分析'
d = json.loads((OUT / '官方案例与评测要求核验.json').read_text(encoding='utf-8'))
report = OUT / '候选题获奖潜力与推荐排序.md'
text = report.read_text(encoding='utf-8')
assert len(d['cases']) == 8
assert len(d['medal_checks']) == 2
assert len(d['rules']) == 4
assert d['award_probability_estimate'] is None
sources = set()
for case in d['cases']:
    assert case['team'] in text
    assert hashlib.sha256((ROOT / '学习' / case['paper']).read_bytes()).hexdigest() == case['paper_sha256']
    for evidence in case['evidence']:
        sources.add(evidence['file'])
        assert evidence['local_matches_official']
        assert len(evidence['verified_hits']) == 1
for target in re.findall(r'\]\(([^)]+)\)', text):
    if not target.startswith('https://'):
        assert (OUT / target).resolve().exists(), target
for name in ('核对选题获奖证据.py', '校验选题分析.py'):
    ast.parse((Path(__file__).parent / name).read_text(encoding='utf-8'))
result = {'checked_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
          'case_teams_matched': len(d['cases']), 'official_pdf_versions_matched': len(sources),
          'medal_images_checked': len(d['medal_checks']), 'evaluation_years_compared': len(d['rules']),
          'selected_sample_size': d['sample']['official_selected_papers'],
          'award_probability_estimate': None, 'paper_hashes_unchanged': True,
          'local_report_links_exist': True, 'scripts_syntax_valid': 2,
          'report_sha256': hashlib.sha256(report.read_bytes()).hexdigest()}
(OUT / '分析校验记录.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(result, ensure_ascii=False, indent=2))
