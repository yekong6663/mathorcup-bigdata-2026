"""核对新增报告、状态、导出候选、图件及活动稿同步；不重跑模型。"""
from pathlib import Path
import sys,json,re
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json


def main():
    out=ROOT/'结果/A题/03_生成迁移/延续创新_v2'
    for name in ['独立核验.json','等代价核验.json','图表与候选导出核验.json']:
        rec=json.loads((out/name).read_text(encoding='utf8'));assert rec['passed']
        for path,h in rec.get('artifacts',{}).items():assert sha256(out/path)==h,path
        for path,h in rec.get('inputs',{}).items():assert sha256(out/path)==h,path
    verifier=json.loads((out/'独立核验.json').read_text(encoding='utf8'))
    assert verifier['verifier_sha256']==sha256(ROOT/'代码/A题/验证/核验第三问延续创新.py')
    assert verifier['manifest_sha256']==sha256(out/'运行记录.json')
    statepath=ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json'
    state=json.loads(statepath.read_text(encoding='utf8'))
    assert not state['q3_physical_feasibility_verified'] and not state['full_task_completed'] and not state['submission_ready']
    assert state['q3_predicted_defect_nonincrease_verified']
    for ev in state['stage_evidence'].values(): assert sha256(ROOT/ev['verification'])==ev['sha256']
    d=pd.read_csv(out/'方法对照.csv');eq=pd.read_csv(out/'等代价逐源对照.csv',dtype={'source_beer':str})
    base=d[d.scope.eq('heldout')&d.method.eq('locked_path')&d.cost_weight.eq(1)].iloc[0]
    main=eq[eq.scope.eq('heldout')&eq.cost_weight.eq(1)]
    assert len(main)==22 and main.source_beer.nunique()==11
    assert main.five_prediction_pass.all() and main.support_pass.all() and main.known_threshold_failures.sum()==0
    assert (main.C-main.baseline_C).abs().max()<1e-10
    assert ((main.distance_reduction-main.baseline_distance_reduction)>1e-10).sum()==19
    assert abs(base.distance_reduction-0.574384)<1e-6
    assert abs(main.distance_reduction.mean()-0.655318)<1e-6
    full=eq[eq.scope.eq('full_display')&eq.cost_weight.eq(1)].sort_values('source_beer')
    arr=np.load(out/'等代价谱与预测.npz');allarr=np.load(out/'候选谱与预测.npz')
    for name,key,columns in [('11款等代价迁移建模坐标谱','spectra',allarr['features'].tolist()),
                             ('11款等代价迁移原量表预测','predictions',allarr['targets'].tolist())]:
        table=pd.read_csv(out/'候选交付'/f'{name}.csv',dtype={'beer':str})
        assert table.beer.tolist()==full.source_beer.tolist()
        assert table.columns[1:].tolist()==columns
        assert np.allclose(table[columns].to_numpy(float),arr[key][full.row.to_numpy(int)],atol=1e-12,rtol=1e-12)
    reports=[ROOT/'文档/03_第三问/A题_延续求解创新实验约定.md',ROOT/'文档/03_第三问/A题_延续求解与两项建模创新结果.md',
             ROOT/'文档/03_第三问/A题_原量表画像与保守迁移结果.md',ROOT/'文档/04_写作与图表/论文正文_三问整合稿_v0.2.md',
             ROOT/'Deepseek 的建议/07_论文正文初稿v0.1.md']
    links=0
    for p in reports:
        for dest in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
            if dest.startswith(('http','#')):continue
            assert (p.parent/dest.split('#')[0]).resolve().exists(),(p,dest)
            links+=1
    def normalize(p):
        return re.sub(r'(?<=\]\()([^\)]+)(?=\))',lambda m:str((p.parent/m[1]).resolve()) if not m[1].startswith(('http','#')) else m[1],p.read_text(encoding='utf8'))
    assert normalize(reports[-2])==normalize(reports[-1])
    for p in [reports[1],reports[-2],reports[-1]]:
        text=p.read_text(encoding='utf8')
        assert '65.5318%' in text and '19/22' in text and '4.2905' in text
    for figure in (out/'图表').glob('*.svg'):
        text=figure.read_text(encoding='utf8')
        assert 'Figure ' not in text
    dump_json(out/'延续任务验收.json',dict(passed=True,local_links_checked=links,
              active_paper_synchronized=True,full_candidates_exported=11,heldout_units=22,
              main_gain_percentage_points=float(100*main.distance_reduction_gain.mean()),
              incomplete_physical_status_preserved=True,scientific_limitations_preserved=True,
              documents={p.relative_to(ROOT).as_posix():sha256(p) for p in reports},state_sha256=sha256(statepath),
              artifacts={p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='延续任务验收.json'},
              script_sha256=sha256(Path(__file__))))
    print('交付核验通过：正文同步、候选、指标、链接、阶段状态与证据哈希一致。')


if __name__=='__main__':main()
