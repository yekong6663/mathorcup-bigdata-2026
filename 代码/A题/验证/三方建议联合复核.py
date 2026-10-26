"""核对建议来源版本、尾部计数、当前正文和采纳表；不训练模型。"""
from pathlib import Path
from datetime import datetime
from urllib.parse import unquote
import json,re,sys,subprocess
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv


def main():
    out=ROOT/'结果/A题/00_审查修正/三方建议联合复审_20261026'
    out.mkdir(exist_ok=True)
    report=ROOT/'文档/00_综合规划与审查/A题_三方建议联合复审与唯一采纳清单_20261026.md'
    paper=ROOT/'文档/04_写作与图表/论文正文_三问整合稿_v0.2.md'
    suggestions=sorted((ROOT/'建议——另一个codex').glob('*.md'))
    sources=suggestions+[
        ROOT/'建议——另一个codex/审读记录/指标与文档核验说明.md',
        ROOT/'建议——Deepseek/09_推进思路系统性复审.md',
        ROOT/'文档/00_综合规划与审查/A题_全文评审视角综合审查与题意对照_20261026.md',
        paper,ROOT/'建议——Deepseek/07_论文正文初稿v0.1.md',
        ROOT/'结果/A题/01_感官评分/原始量表_v1/各模型原始量表折外预测.csv',
        ROOT/'结果/A题/01_感官评分/原始量表_v1/附件样本45维连续评分.csv',
        ROOT/'结果/A题/00_数据审计/目标字段映射.csv',
        ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json',
        ROOT/'文档/README.md',ROOT/'文档/00_综合规划与审查/README.md',report,Path(__file__)]
    before={p.relative_to(ROOT).as_posix():sha256(p) for p in sources}
    base=ROOT/'结果/A题/01_感官评分/原始量表_v1'
    targets=pd.read_csv(base/'附件样本45维连续评分.csv',nrows=0).columns.drop('beer').tolist()
    assert len(targets)==45
    data=pd.read_csv(base/'各模型原始量表折外预测.csv',dtype={'beer':str})
    data=data[data.model.eq('selected')&data.target.isin(targets)]
    assert len(data)==22500 and not data.duplicated(['repeat','beer','target']).any()
    rows=[]
    for grade,expected_n,expected_beers in [(4,552,135),(5,158,51),(6,18,5)]:
        g=data[data.observed_panel_grade_0_6.eq(grade)]
        assert len(g)==expected_n and g.beer.nunique()==expected_beers
        rows.append(dict(true_grade=grade,evaluation_units=len(g),unique_beer_target_pairs=len(g[['beer','target']].drop_duplicates()),
                         unique_beers=g.beer.nunique(),correct_units=int(g.prediction_grade_0_6.eq(grade).sum()),
                         grade_accuracy=float(g.prediction_grade_0_6.eq(grade).mean()),scope='45_targets_selected_two_repeats_not_independent_counts'))
    write_csv(pd.DataFrame(rows),out/'高等级评价单位独立核对.csv')
    text=report.read_text(encoding='utf8')
    ids=re.findall(r'^\| (U\d{2}) \|',text,re.M)
    assert ids==[f'U{i:02}' for i in range(1,23)]
    decisions=[]
    for line in text.splitlines():
        if re.match(r'^\| U\d{2} \|',line):
            parts=[v.strip() for v in line.strip('|').split('|')]
            assert len(parts)==5
            decisions.append(dict(zip(['id','source_location','proposal','decision_reason','execution_status'],parts)))
    write_csv(pd.DataFrame(decisions),out/'建议采纳清单.csv')
    def normalize(p):
        return re.sub(r'(?<=\]\()([^\)]+)(?=\))',lambda m:str((p.parent/m[1]).resolve()) if not m[1].startswith(('http','#')) else m[1],p.read_text(encoding='utf8'))
    assert normalize(paper)==normalize(ROOT/'建议——Deepseek/07_论文正文初稿v0.1.md')
    abstract=paper.read_text(encoding='utf8').split('# 摘要')[1].split('# 1 ')[0]
    assert all(s in abstract for s in ['65.53%','22/22','19/22'])
    deep=(ROOT/'建议——Deepseek/09_推进思路系统性复审.md').read_text(encoding='utf8')
    assert '# v5 增量' in deep and '撤回 v4 的 O1' in deep
    state=json.loads((ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json').read_text(encoding='utf8'))
    assert not state['submission_ready'] and not state['q3_physical_feasibility_verified']
    links=0
    for dest in re.findall(r'\]\(([^)]+)\)',text):
        if dest.startswith(('http','#')):continue
        target=(report.parent/unquote(dest.split('#')[0])).resolve()
        if target != (out/'联合复审依据.json').resolve():
            assert target.exists(),dest
        links+=1
    old=pd.read_csv(ROOT/'结果/A题/00_数据审计/目标字段映射.csv')
    assert 'standardized_only_raw_0_6_unverified' in old.scale_status.values
    assert before=={p.relative_to(ROOT).as_posix():sha256(p) for p in sources},'复核期间输入变化'
    dump_json(out/'联合复审依据.json',dict(source_checks_passed=True,review_scope='advice_review_and_saved_prediction_recalculation_not_model_retraining',
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_files=[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha256(p),bytes=p.stat().st_size,
                           local_modified_time=datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec='seconds')) for p in sources],
        deepseek_version='v5_baseline_2026-10-26_16:01',codex_package='2026-10-26_15:49_to_15:58',
        decision_rows=len(decisions),report_local_links_checked=links,active_draft_synchronized=True,
        historical_mapping_has_outdated_scale_status=True,physical_feasibility_verified=False,submission_ready=False,
        official_deadline=dict(value='2026-10-30 20:00',url='https://m.saikr.com/contest/notice_detail/49598',
                               verified_date='2026-10-26',verification='official_release_notice_directly_opened_via_web_tool',
                               suggested_team_upload_time='2026-10-30 19:00'),
        artifacts={p.name:sha256(p) for p in [out/'高等级评价单位独立核对.csv',out/'建议采纳清单.csv']}))
    assert (out/'联合复审依据.json').is_file()
    print('联合复审通过：22项取舍、三档唯一啤酒计数、来源快照及当前稿同步已核对。')


if __name__=='__main__':main()
