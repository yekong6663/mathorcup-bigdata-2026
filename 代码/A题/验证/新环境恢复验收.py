"""在独立Conda前缀验证模型加载、预测与重采样重拟合；不覆盖历史结果。"""
from pathlib import Path
import sys,json,site,importlib
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv
from 评分预测.基线流程 import make_model
from 图解释.关键因素 import coefficient_matrix,top_three


def main():
    prefix=ROOT/'代码/.conda/envs/mathorcup2026-recovery'
    assert Path(sys.prefix).resolve()==prefix.resolve() and not site.ENABLE_USER_SITE
    mainenv=ROOT/'代码/.conda/envs/mathorcup2026'
    def package_index(path):
        return {p['name']:(p['version'],p['build']) for f in (path/'conda-meta').glob('*.json') if (p:=json.loads(f.read_text(encoding='utf8')))}
    original,recovered=package_index(mainenv),package_index(prefix)
    assert original==recovered
    module_paths={}
    for name in ['numpy','pandas','scipy','sklearn','joblib']:
        mod=importlib.import_module(name);file=Path(mod.__file__).resolve()
        assert file.is_relative_to(prefix.resolve());module_paths[name]=str(file)
    dest=ROOT/'结果/A题/00_审查修正/逐项收尾_v1';dest.mkdir(parents=True,exist_ok=True)
    q1=ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1'
    bundle=joblib.load(q1/'改进候选模型.joblib')
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer')
    ref=pd.read_csv(q1/'250款改进模型预测_训练拟合非验证.csv',dtype={'beer':str})
    ref=ref[ref.status.eq('predicted')].pivot(index='beer',columns='target',values='prediction_0_6').loc[x.index,bundle['targets']]
    with threadpool_limits(limits=1):
        pred=bundle['model'].predict_all(x[bundle['features']].to_numpy(float))[bundle['selected']]
        q1error=float(np.max(abs(pred-ref.to_numpy())));assert q1error<1e-10
        out=ROOT/'结果/A题/02_化合物风味分析/稳定筛选修正_v1'
        a=np.load(out/'两层筛选记录.npz');xx=x.sort_index()
        y=pd.read_csv(ROOT/'赛题/A题/附件/4.csv',dtype={'beer':str}).set_index('beer').loc[xx.index,a['targets']]
        pack=joblib.load(ROOT/'结果/A题/01_感官评分/稳健_v2/感官预测模型.joblib')
        X=xx[a['features']].to_numpy(float);Y=y.to_numpy(float)
        counts=np.zeros((231,50));mag=np.zeros((231,50));draw=a['outer_draws'][0]
        for d in a['inner_draws'][0]:
            fit=make_model(pack['spec']).fit(X[draw[d]],Y[draw[d]])
            co=coefficient_matrix(fit,pack['features'],50);mag+=abs(co);tt=top_three(co,a['eligible'])
            for t in range(50):counts[tt[t],t]+=1
        assert np.array_equal(counts/25,a['inner_frequency'][0])
        q2error=float(np.max(abs(mag/25-a['inner_mean_abs'][0])));assert q2error<1e-10
        q3=ROOT/'结果/A题/03_生成迁移/连续Ridge约束_v2'
        saved=np.load(q3/'候选与预测.npz');tab=pd.read_csv(q3/'逐源对照.csv');q3error=0.;models=0
        for run,rr in tab.groupby('run'):
            rows=rr.row.to_numpy()
            for k,name in enumerate(saved['models']):
                model=joblib.load(q3/'模型'/f'{run}_{name}.joblib');models+=1
                pp=model.predict(saved['spectra'][rows]);oo=model.predict(saved['origins'][rows])
                error=max(float(np.max(abs(pp-saved['raw_predictions'][rows,k]))),float(np.max(abs(oo-saved['origin_predictions'][rows,k]))))
                q3error=max(q3error,error);assert error<1e-10
    dump_json(dest/'新环境恢复验收.json',dict(passed=True,prefix=str(prefix),package_count=len(recovered),
        exact_package_versions_and_builds_match=True,module_paths=module_paths,user_site_enabled=site.ENABLE_USER_SITE,
        q1_prediction_cells=int(pred.size),q1_max_error=q1error,q2_refits=25,q2_coefficient_max_error=q2error,
        q3_model_loads=models,q3_candidate_cases=99,q3_prediction_max_error=q3error,
        scope='fresh_prefix_from_explicit_packages_not_environment_clone; selected_inference_and_refit_acceptance_not_full_pipeline_retraining',
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in [Path(__file__),ROOT/'代码/A题/环境/explicit-交付恢复-win-64.txt',q1/'改进候选模型.joblib',q3/'候选与预测.npz']}))
    print(f'新环境验收通过：{len(recovered)}包精确一致，Q1 {pred.size}个预测，Q2 25次重拟合，Q3 {models}个模型99比较点。',flush=True)


if __name__=='__main__':main()
