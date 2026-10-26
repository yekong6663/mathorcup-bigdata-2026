"""第一问改进模型预测入口；连续均分、传统舍入和有序决策分别交付。"""
from pathlib import Path
import sys,json,csv,argparse
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256
from 评分预测.缺失与尾部模型 import grade,decide


def predict(input_path,output_path):
    if Path(sys.prefix).resolve()!=(ROOT/'代码/.conda/envs/mathorcup2026').resolve():raise RuntimeError('须使用仓库专属Conda环境')
    src,dest=Path(input_path).resolve(),Path(output_path).resolve();side=dest.with_suffix('.json')
    if not dest.is_relative_to((ROOT/'结果/A题').resolve()) or dest.suffix.lower()!='.csv':raise ValueError('输出须为结果/A题下CSV')
    if src in [dest,side] or dest.exists() or side.exists():raise FileExistsError('拒绝覆盖')
    out=ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1'
    manifest=json.loads((out/'运行记录.json').read_text(encoding='utf8'));verified=json.loads((out/'独立核验.json').read_text(encoding='utf8'))
    if not verified['passed'] or not verified['all_seven_acceptance_checks_passed']:raise ValueError('改进模型未通过验收')
    if verified['manifest_sha256']!=sha256(out/'运行记录.json'):raise ValueError('运行记录变化')
    for name,h in manifest['inputs'].items():
        if sha256(ROOT/name)!=h:raise ValueError(f'来源或实现变化：{name}')
    model_path=out/'改进候选模型.joblib'
    if sha256(model_path)!=manifest['artifacts'][model_path.name]:raise ValueError('模型哈希不符')
    with src.open(encoding='utf-8-sig',newline='') as f:header=next(csv.reader(f),[])
    if not header or len(header)!=len(set(header)) or any(not h or h!=h.strip() for h in header):raise ValueError('列名重复或为空或有首尾空白')
    before=sha256(src);frame=pd.read_csv(src,dtype={'beer':str})
    if frame.empty or 'beer' not in frame or frame.beer.isna().any() or frame.beer.str.strip().eq('').any() or not frame.beer.is_unique:raise ValueError('beer须非空且唯一')
    bundle=joblib.load(model_path);features,targets=bundle['features'],bundle['targets']
    extra=set(frame)-set(features)-{'beer','beer_id','tasting_category_fine'}
    if extra:raise ValueError(f'未知字段：{sorted(extra)}')
    X=frame.reindex(columns=features).apply(pd.to_numeric,errors='raise').to_numpy(float)
    if np.isinf(X).any() or np.isnan(X).all(axis=1).any():raise ValueError('拒绝无穷或全缺失样本')
    source=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    kinds=[]
    for i,b in enumerate(frame.beer):
        kinds.append('new_input_prediction' if b not in source.index else 'training_sample_fitted_not_oof' if np.array_equal(X[i],source.loc[b,features].to_numpy(float),equal_nan=True) else 'modified_known_sample_prediction')
    primary=pd.read_csv(ROOT/'结果/A题/01_感官评分/原始量表_v1/附件样本45维连续评分.csv',nrows=0).columns[1:]
    pos=np.array([t in primary for t in targets]);assert pos.sum()==45
    with threadpool_limits(limits=1):P=bundle['model'].predict_all(X)[bundle['selected']]
    learned_thresholds=not np.allclose(bundle['thresholds'],np.arange(.5,6,1.))
    G=grade(P);G[:,pos]=decide(P[:,pos],bundle['thresholds'])
    if not np.isfinite(P).all() or P.shape!=(len(frame),len(targets)):raise ValueError('预测非有限或维度异常')
    data=pd.DataFrame({'beer':np.repeat(frame.beer.to_numpy(),len(targets)),'target':np.tile(targets,len(frame)),
        'prediction_0_6':P.ravel(),'rounded_mean_grade_0_6':grade(P).ravel(),'ordinal_decision_grade_0_6':G.ravel(),
        'status':'predicted','prediction_kind':np.repeat(kinds,len(targets)),
        'ordinal_policy_applied':np.tile(pos & learned_thresholds,len(frame)),'missing_feature_fraction':np.repeat(np.isnan(X).mean(axis=1),len(targets))})
    gaps=pd.DataFrame({'beer':np.repeat(frame.beer.to_numpy(),2),'target':['A_acetaldehyde_unmapped','F_acetaldehyde_unmapped']*len(frame),
        'status':'abstain_no_observed_sensory_label','prediction_kind':'not_predicted','ordinal_policy_applied':False})
    data=pd.concat([data,gaps],ignore_index=True)
    if sha256(src)!=before:raise ValueError('输入处理期间变化')
    record=dict(model_sha256=sha256(model_path),input_sha256=before,selected_family=bundle['selected'],thresholds=bundle['thresholds'].tolist(),
        missing_targets=['A_acetaldehyde_unmapped','F_acetaldehyde_unmapped'],
        score_meaning='predicted_panel_mean_0_6',grade_meaning='cost_sensitive_ordinal_decision_not_rounding' if learned_thresholds else 'inner_selected_rounding_fallback',
        scope='exploratory_internal_validation_no_q3_predictor_replacement',missing_columns=[c for c in features if c not in frame],
        warning='稀有5/6级仍弱；未覆盖任意缺失机制或任意缺失率；乙醛缺项不是零分。')
    dest.parent.mkdir(parents=True,exist_ok=True)
    created=[]
    try:
        with dest.open('x',encoding='utf-8-sig',newline='') as f:
            created.append(dest);data.to_csv(f,index=False)
        record['output_sha256']=sha256(dest)
        with side.open('x',encoding='utf8') as f:
            created.append(side);json.dump(record,f,ensure_ascii=False,indent=2)
    except Exception:
        for path in created:path.unlink()
        raise
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();print(json.dumps(predict(args.input,args.output),ensure_ascii=False,indent=2))
