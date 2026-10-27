"""核对本轮修订主稿链接、数值口径和新诊断分母。"""
from pathlib import Path
import json
import re
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, dump_json, sha256


def main():
    docs = [ROOT / name for name in [
        '文档/04_写作与图表/论文正文_三问整合稿_v0.2.md',
        '文档/03_第三问/A题_缺陷响应分歧定位与未闭合事项.md',
        '文档/00_综合规划与审查/A题_八项问题逐项行动与验收_20261027.md']]
    checked = 0
    for path in docs:
        text = path.read_text(encoding='utf-8')
        for link in re.findall(r'\]\(([^)]+)\)', text):
            if '://' in link or link.startswith('#'):
                continue
            assert (path.parent / link.split('#')[0]).resolve().exists(), (path, link)
            checked += 1
    main_text = docs[0].read_text(encoding='utf8')
    for heading in ['## 5.7 ', '## 6.8 ', '## 7.13 ', '## 7.14 ']:
        assert main_text.count(heading) == 1
    folder = ROOT / '结果/A题/03_生成迁移/缺陷分歧诊断_v1'
    record = json.loads((folder / '核验.json').read_text(encoding='utf8'))
    for rel, digest in record['inputs'].items():
        assert sha256(ROOT / rel) == digest, rel
    for rel, digest in record['artifacts'].items():
        assert sha256(folder / rel) == digest, rel
    frame = pd.read_csv(folder / '逐源逐缺陷步长响应.csv', dtype={'beer':str})
    assert len(frame) == 6600 and frame.beer.nunique() == 11
    summary = pd.read_csv(folder / '逐缺陷响应及误差尺度.csv')
    grouped = frame[frame.step.eq(1)].groupby(['version','model','target'])
    for row in summary.itertuples():
        block = grouped.get_group((row.version,row.model,row.target))
        assert len(block) == row.n == 22
        assert int((block.change <= 1e-7).sum()) == row.nonincrease
        assert np.isclose(block.change.mean(), row.mean_change, atol=1e-14)
        assert np.isclose(block.change.max(), row.max_increase, atol=1e-14)
    for version, model, target, count, mean, maximum in [
        ('continuous','ExtraTrees','X4vg',2,.149120,.296248),
        ('continuous','PLS8','stale_hops',9,-.002266,.011468),
        ('local_tree','RandomForest','X4vg',1,.060671,.117345),
        ('local_tree','PLS6','stale_hops',7,.003717,.019506)]:
        r = summary[summary.version.eq(version)&summary.model.eq(model)&summary.target.eq(target)].iloc[0]
        assert r.nonincrease == count
        assert abs(r.mean_change-mean) < .00000051
        assert abs(r.max_increase-maximum) < .00000051
        normalized_text = main_text.replace('−', '-')
        assert f'{mean:+.6f}' in normalized_text and f'{maximum:+.6f}' in normalized_text
    state = json.loads((ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json').read_text(encoding='utf8'))
    revision = state['eight_issue_revision']
    assert not any(revision[k] for k in ['q1_adopted','q3_adopted','main_results_replaced','physical_unknown_closed','word_pdf_contains_latest_experiments'])
    dump_json(folder/'主稿同步核验.json', dict(passed=True,local_links_checked=checked,
        verified_rows=len(frame),independent_source_beers=11,heldout_evaluation_units=22,
        q1_replacement=False,q3_replacement=False,physical_verified=False,
        documents={p.relative_to(ROOT).as_posix():sha256(p) for p in docs}))
    print('修订主稿链接、逐缺陷数值、6600条响应及未采纳状态核对通过。')


if __name__ == '__main__':
    main()
