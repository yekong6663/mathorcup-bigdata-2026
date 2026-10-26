"""核验本轮文稿、图件、数值证据与状态；不重训、不覆盖历史检查结果。"""
from pathlib import Path
import ast
import hashlib
import json
import os
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / '结果/A题/00_审查修正/系统性自查_v3'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    paper = ROOT / '文档/04_写作与图表/论文正文_三问整合稿_v0.2.md'
    report = ROOT / '文档/00_综合规划与审查/A题_全内容系统自查与建议逐项裁决_20261026.md'
    state_path = ROOT / '代码/A题/配置/前两问交付与第三问阶段状态.json'
    text = paper.read_text(encoding='utf8')
    review = report.read_text(encoding='utf8')
    checked = []
    for p in [paper, report]:
        for link in re.findall(r'\]\(([^)]+)\)', p.read_text(encoding='utf8')):
            if link.startswith(('http', '#')):
                continue
            target = (p.parent / link.split('#')[0]).resolve()
            assert target.is_file(), (p, link)
            checked.append(target)
    images = re.findall(r'!\[图(\d+)\]\(([^)]+)\)', text)
    assert [int(i) for i, _ in images] == list(range(1, 10))
    reg = pd.read_csv(OUT / '正文图件证据索引.csv', dtype={'section': str})
    for (_, link), r in zip(images, reg.itertuples()):
        assert (paper.parent / link).resolve() == (ROOT / r.image).resolve()
        assert digest(ROOT / r.image) == r.image_sha256
        assert digest(ROOT / r.source) == r.source_sha256
        assert f'**图{r.figure}　' in text and f'见图{r.figure}。' in text
    assert '全量250款训练模型' in text and '仅选8个代表维度' in text
    assert '图示11款源啤酒各自两轮留出结果的平均值' in text
    assert r'主阈值\|ρ\|≥0.6' in text
    # 参数表每行列数相同，避免数学绝对值符号破坏Markdown。
    table = text.split('## 8.1')[1].split('优势在于')[0]
    for line in table.splitlines():
        if line.startswith('|'):
            assert len(re.split(r'(?<!\\)\|', line)) == 5, line
    draft = ROOT / '建议——Deepseek/07_论文正文初稿v0.1.md'
    def relocate(m):
        link = m[1]
        if link.startswith(('http', '#')):
            return m[0]
        return '](' + Path(os.path.relpath(paper.parent / link, draft.parent)).as_posix() + ')'
    assert draft.read_text(encoding='utf8') == re.sub(r'\]\(([^)]+)\)', relocate, text)
    evidence = {}
    for name in ['隔离复核结果.json', '数学与建议版本核验.json', '绘图核验.json']:
        p = OUT / name
        data = json.loads(p.read_text(encoding='utf8'))
        assert data['passed'] is True
        evidence[name] = digest(p)
    math = json.loads((OUT / '数学与建议版本核验.json').read_text(encoding='utf8'))
    for name, expected in math['source_files'].items():
        assert digest(ROOT / name) == expected, name
    assert abs(math['q2_pairwise_jaccard'] - .1907738058058058) < 1e-12
    assert math['max_affine_error'] < 1e-12
    state = json.loads(state_path.read_text(encoding='utf8'))
    for key in ['full_task_completed', 'submission_ready', 'q3_physical_feasibility_verified', 'q3_cross_predictor_robustness_verified']:
        assert state[key] is False, key
    assert state['latest_review'] == report.relative_to(ROOT).as_posix()
    for i in range(1, 13):
        assert f'R{i:02d}' in review and f'S{i:02d}' in review
    sources = [ROOT / '代码/A题/可视化/系统自查正文图件.py']
    sources += [ROOT / '代码/A题/验证' / name for name in [
        '全链路隔离目录复核.py', '系统自查数学与第二问复算.py',
        '落实系统自查正文.py', '核验系统自查修订.py']]
    for p in sources:
        ast.parse(p.read_text(encoding='utf8'))
    record = json.loads((OUT / '正文修订记录.json').read_text(encoding='utf8'))
    assert record['after_sha256'] == digest(paper)
    result = dict(passed=True, scope='current_revision_and_prior_numeric_evidence_not_clean_environment',
        local_links_checked=len(checked), figures_checked=len(images), advice_versions_checked=4,
        code_syntax_checked=len(sources), draft_synced=True, research_gaps_retained=True,
        evidence=evidence, final_files={p.relative_to(ROOT).as_posix(): digest(p)
        for p in [paper, report, state_path, OUT / '正文图件证据索引.csv', *sources]})
    (OUT / '修订最终核验.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(json.dumps({k: v for k, v in result.items() if k not in ['evidence', 'final_files']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
