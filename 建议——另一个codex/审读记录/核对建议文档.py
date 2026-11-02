"""Codex（OpenAI）辅助编写，2026-10-26；仅复核保存结果及建议链接，不训练模型。"""
from pathlib import Path
import hashlib, json, re
from urllib.parse import unquote
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ADVICE = OUT.parent

def read(p):
    return p.read_text(encoding='utf-8-sig')

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

index=json.loads(read(OUT/'全文审读索引.json'))
assert len(index['papers'])==99
for r in index['papers']:
    assert sha(ROOT/r['pdf'])==r['pdf_sha256']
    assert sha(ROOT/r['text'])==r['text_sha256']
for r in index['learning_records']+index['solutions']:
    assert sha(ROOT/r['path'])==r['sha256'], r['path']

q1=ROOT/'结果/A题/01_感官评分/原始量表_v1'
pred=pd.read_csv(q1/'各模型原始量表折外预测.csv',dtype={'beer':str})
metrics=pd.read_csv(q1/'逐轮逐维指标.csv')
targets=metrics.loc[metrics.category.isin(['Aroma','Taste']),'target'].unique()
assert len(targets)==45 and len(pred)==75000
assert not pred.duplicated(['repeat','model','beer','target']).any()
sub=pred[pred.target.isin(targets)].copy()
sub['absolute_error']=(sub.prediction_0_6-sub.observed_raw_mean_0_6).abs()
sub['square_error']=(sub.prediction_0_6-sub.observed_raw_mean_0_6)**2
sub['grade_correct']=sub.prediction_grade_0_6.eq(sub.observed_panel_grade_0_6)
sub['within_one']=(sub.prediction_grade_0_6-sub.observed_panel_grade_0_6).abs().le(1)
assert np.array_equal(np.floor(np.clip(sub.prediction_0_6,0,6)+.5).astype(int),sub.prediction_grade_0_6)
agg=sub.groupby(['model','repeat','target']).agg(mae=('absolute_error','mean'),
    mse=('square_error','mean'),accuracy=('grade_correct','mean'),within_one=('within_one','mean'))
agg['rmse']=np.sqrt(agg['mse'])
macro=agg.groupby('model').mean()
published=pd.read_csv(q1/'模型汇总.csv').query("scope == 'Aroma_Taste_45'").set_index('model')
for name in ['mean','median','selected']:
    assert np.isclose(macro.loc[name,'mae'],published.loc[name,'mae_0_6'],atol=1e-12)
    assert np.isclose(macro.loc[name,'rmse'],published.loc[name,'rmse_0_6'],atol=1e-12)
selected=sub[sub.model.eq('selected')]
tail=selected.groupby('observed_panel_grade_0_6').agg(cells=('beer','size'),
    unique_beers=('beer','nunique'),accuracy=('grade_correct','mean'))

q2=ROOT/'结果/A题/02_化合物风味分析/审查统一_v1/逐维Top3_当前统一交付.csv'
top=pd.read_csv(q2)
assert len(top)==150 and top.groupby('target').size().eq(3).all()
jaccard=float(top.drop_duplicates('target').bootstrap_pairwise_jaccard_1000.mean())
assert abs(jaccard-.190774)<.000001

q3=ROOT/'结果/A题/03_生成迁移/延续创新_v2'
rows=pd.read_csv(q3/'等代价逐源对照.csv',dtype={'source_beer':str})
main=rows[rows.scope.eq('heldout') & rows.cost_weight.eq(1)]
assert len(main)==22 and main.source_beer.nunique()==11
assert main.five_prediction_pass.all() and main.support_pass.all()
assert main.known_threshold_failures.eq(0).all()
assert np.all(main.C<=main.baseline_C+1e-12)
assert np.allclose(main.C,main.baseline_C,atol=1e-12)
assert np.allclose(main.distance_reduction-main.baseline_distance_reduction,main.distance_reduction_gain,atol=1e-12)
summary=pd.read_csv(q3/'等代价汇总.csv')
s=summary[summary.scope.eq('heldout') & summary.cost_weight.eq(1)].iloc[0]
assert np.isclose(main.distance_reduction.mean(),s.distance_reduction)
assert np.isclose(main.distance_reduction_gain.mean(),s.gain)
bybeer=main.groupby('source_beer').distance_reduction_gain.mean()
assert main.distance_reduction_gain.gt(0).sum()==19
assert bybeer.gt(0).sum()==10

links=[]
bad=[]
for p in ADVICE.rglob('*.md'):
    text=read(p)
    assert '\ufffd' not in text, str(p)
    for raw in re.findall(r'\]\(([^\n]+?)\)',text):
        target=raw.strip().strip('<>')
        if target.startswith(('https://','http://','#','mailto:')):
            continue
        target=unquote(target.split('#')[0])
        destination=(p.parent/target).resolve()
        links.append({'document':str(p.relative_to(ROOT)),'target':target,'exists':destination.exists()})
        if not destination.exists():bad.append(links[-1])
assert not bad,bad

json_records=[]
for p in sorted((ROOT/'学习').rglob('*.json')):
    obj=json.loads(read(p))
    json_records.append({'path':p.relative_to(ROOT).as_posix(),'sha256':sha(p),
        'type':type(obj).__name__,'items':len(obj) if isinstance(obj,(dict,list)) else None,
        'top_keys':list(obj)[:15] if isinstance(obj,dict) else None})

sources=[q1/'各模型原始量表折外预测.csv',q1/'模型汇总.csv',q1/'主范围各真实等级表现.csv',q2,
         q3/'等代价逐源对照.csv',q3/'等代价汇总.csv',q3/'方法对照.csv']
facts={
    'date':'2026-10-26','passed':True,'scope':'只复算已保存结果、来源哈希及文档链接；未重新训练、未重跑全部原独立检查器',
    'q1_primary_targets':len(targets),'q1_prediction_rows_checked':len(pred),
    'q1_primary_mae':float(macro.loc['selected','mae']),
    'q1_baseline_mae':float(macro.loc['median','mae']),
    'q1_relative_mae_reduction':float(1-macro.loc['selected','mae']/macro.loc['median','mae']),
    'q1_grade_accuracy':float(macro.loc['selected','accuracy']),
    'q1_within_one':float(macro.loc['selected','within_one']),
    'q1_grade_table':tail.reset_index().to_dict(orient='records'),
    'q2_rows':len(top),'q2_pairwise_jaccard_1000':jaccard,
    'q3_heldout_units':len(main),'q3_unique_beers':int(main.source_beer.nunique()),
    'q3_baseline_reduction':float(main.baseline_distance_reduction.mean()),
    'q3_equal_cost_reduction':float(main.distance_reduction.mean()),
    'q3_gain_percentage_points':float(main.distance_reduction_gain.mean()*100),
    'q3_improved_units':int(main.distance_reduction_gain.gt(0).sum()),
    'q3_improved_beers':int(bybeer.gt(0).sum()),
    'source_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in sources},
    'learning_json_full_read':json_records,'local_links_checked':len(links),'broken_links':bad,
}
(OUT/'建议文档核验.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in facts.items() if k not in ['source_sha256','learning_json_full_read','q1_grade_table']},ensure_ascii=False))
