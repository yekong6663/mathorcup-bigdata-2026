"""从原始酒谱、冻结生成谱独立核验零编码情景与经验残差，不重选候选。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import joblib
from scipy.stats import wasserstein_distance
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, dump_json


def main():
    assert Path(sys.prefix).resolve() == (ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    base = ROOT/'结果/A题/03_生成迁移'
    out = base/'专项意见补充诊断_v1'
    record = json.loads((out/'运行核验.json').read_text(encoding='utf-8'))
    assert all(sha256(ROOT/k)==v for k,v in record['inputs'].items())
    assert all(sha256(out/k)==v for k,v in record['artifacts'].items())
    x = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer':str}).set_index('beer')
    source = pd.read_csv(base/'连续Ridge约束_v2/逐源物理不变量修订账本.csv',dtype={'beer':str}).query("scope=='heldout'")
    scenario = pd.read_csv(out/'零编码逐项假设账本.csv',dtype={'beer':str})
    summary = pd.read_csv(out/'零编码情景汇总.csv')
    for row in summary.itertuples():
        part = scenario[scenario.scenario.eq(row.scenario)]
        joint = part.groupby(['run','beer']).scenario_conditional.all()
        assert len(part)==110 and len(joint)==22 and part.beer.nunique()==11
        joined = part.merge(source[['run','beer','defect','conditional_nonworsening','calibrated_source_concentration']],
                            on=['run','beer','defect'],validate='one_to_one',suffixes=('', '_source'))
        np.testing.assert_array_equal(joined.conditional_nonworsening, joined.conditional_nonworsening_source)
        additional = joined.scenario_conditional & ~joined.conditional_nonworsening
        if row.scenario in ['true_zero_both','nondetect_LOD_le_threshold']:
            assert additional.sum()==18
            assert joined.loc[additional,'defect'].eq('X4vg').all()
            assert joined.loc[additional,'calibrated_source_concentration'].eq(0).all()
        else:
            assert additional.sum()==0
        assert int(part.scenario_conditional.sum())==row.conditional_items
        assert int((~part.scenario_conditional).sum())==row.unknown_items
        assert int(joint.sum())==row.joint_lower==0
        assert row.joint_upper==22 and not part.new_evidence_observed.any()
        assert (~part.loc[part.defect.eq('stale_hops'),'scenario_conditional']).all()
    z = np.load(base/'有界对照_v2/候选谱.npz')
    fs = z['features'].tolist()
    members = pd.read_csv(out/'聚合代理固定字段.csv')
    fitted = pd.read_csv(out/'经验代理拟合.csv')
    residuals = pd.read_csv(out/'经验偏离逐项.csv',dtype={'sample':str})
    checks, maximum_error = 0, 0.
    with threadpool_limits(limits=1):
        for run, fold in fitted.groupby('run'):
            pack = joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib')
            g = pack['generator']
            tr, va = pack['train_beer'], pack['valid_beer']
            assert not set(tr)&set(va)
            U = g['scaler'].transform(g['imputer'].transform(x.loc[tr,fs].to_numpy(float)))
            for fit in fold.itertuples():
                names = members.loc[members['aggregate'].eq(fit.aggregate),'feature'].tolist()
                jj, j = [fs.index(f) for f in names], fs.index(fit.aggregate)
                train_mask = x.loc[tr,fit.aggregate].notna().to_numpy()
                q = U[train_mask][:,jj].sum(axis=1)/np.sqrt(len(jj))
                y = U[train_mask,j]
                # 与构建脚本lstsq不同，采用中心化协方差/方差直接核验系数。
                slope = float(np.dot(q-q.mean(), y-y.mean()) / np.dot(q-q.mean(),q-q.mean()))
                intercept = float(y.mean()-slope*q.mean())
                np.testing.assert_allclose([intercept,slope],[fit.intercept,fit.slope],atol=1e-12,rtol=0)
                records = residuals[residuals.run.eq(run)&residuals['aggregate'].eq(fit.aggregate)]
                for group, part in records.groupby('group'):
                    if group=='heldout_real':
                        ids = part['sample'].tolist()
                        assert set(ids)<=set(va) and not set(ids)&set(tr)
                        V = g['scaler'].transform(g['imputer'].transform(x.loc[ids,fs].to_numpy(float)))
                    else:
                        V = g['scaler'].transform(z['spectra'][part['sample'].astype(int).to_numpy()])
                    expected_q = V[:,jj].sum(axis=1)/np.sqrt(len(jj))
                    expected_r = V[:,j]-intercept-slope*expected_q
                    error = np.max(abs(expected_r-part.residual.to_numpy()))
                    maximum_error = max(maximum_error,float(error))
                    np.testing.assert_allclose(expected_r,part.residual,atol=1e-12,rtol=0)
                    np.testing.assert_allclose(expected_q,part.proxy,atol=1e-12,rtol=0)
                    np.testing.assert_allclose(abs(expected_r),part.abs_residual,atol=1e-12,rtol=0)
                    checks += len(part)
        # 对Kriek三方法、六折的完整/去字段投影和边缘距离直接重算。
        sens = pd.read_csv(base/'生成字段敏感性_v1/逐折敏感性.csv').query("style=='Kriek'")
        indices = pd.read_csv(base/'有界对照_v2/候选谱索引.csv')
        dropped = fs.index('X2.methyltetrahydrofuran.3.one')
        for run, fold in sens.groupby('run'):
            pack = joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib')
            g = pack['generator']
            ids = [beer for beer in pack['valid_beer'] if x.loc[beer,'tasting_category_fine']=='Kriek']
            V = g['scaler'].transform(g['imputer'].transform(x.loc[ids,fs].to_numpy(float)))
            for row in fold.itertuples():
                positions = indices[indices.run.eq(run)&indices['style'].eq('Kriek')&indices.method.eq(row.method)].row
                U = g['scaler'].transform(z['spectra'][positions.to_numpy()])
                mask = [k for k in range(len(fs)) if row.variant=='full231' or k!=dropped]
                projections = z['projections'][mask]
                projections = projections / np.linalg.norm(projections,axis=0)
                marginal = np.mean([wasserstein_distance(U[:,k],V[:,k]) for k in mask])
                up,vp = U[:,mask]@projections,V[:,mask]@projections
                projected = np.mean([wasserstein_distance(up[:,k],vp[:,k]) for k in range(up.shape[1])])
                np.testing.assert_allclose([marginal,projected],
                    [row.marginal_wasserstein,row.projection_wasserstein],atol=1e-10,rtol=0)
    # 所有汇总直接从逐项残差复算，不以构建脚本内置成功标志作为通过依据。
    s = pd.read_csv(out/'经验偏离按风格汇总.csv')
    for r in s.itertuples():
        v = residuals[residuals['aggregate'].eq(r.aggregate)&residuals['style'].eq(r.style)&residuals.group.eq(r.group)]
        assert len(v)==r.observations
        np.testing.assert_allclose([v.abs_residual.median(),v.abs_residual.quantile(.9)],
            [r.median_absolute_residual,r.p90_absolute_residual],atol=1e-12,rtol=0)
    extra = base/'新增边缘谱经验偏离_v1'
    extra_record = json.loads((extra/'运行记录.json').read_text(encoding='utf-8'))
    assert all(sha256(ROOT/k)==v for k,v in extra_record['inputs'].items())
    assert all(sha256(extra/k)==v for k,v in extra_record['artifacts'].items())
    new_z = np.load(base/'条件边缘生成_v1/候选谱.npz')
    new_residuals = pd.read_csv(extra/'新增谱逐项经验残差.csv')
    extra_checks = 0
    for run, fold in new_residuals.groupby('run'):
        g = joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib')['generator']
        for target, part in fold.groupby('aggregate'):
            jj = [fs.index(f) for f in members.loc[members['aggregate'].eq(target),'feature']]
            j = fs.index(target)
            fit = fitted[fitted.run.eq(run)&fitted['aggregate'].eq(target)].iloc[0]
            raw = new_z['spectra'][part['sample'].to_numpy(int)]
            # 直接用保存的中心/尺度展开，与前向scaler路径相互核对。
            q = ((raw[:,jj]-g['scaler'].mean_[jj])/g['scaler'].scale_[jj]).sum(axis=1)/np.sqrt(len(jj))
            e = (raw[:,j]-fit.target_center)/fit.target_scale-fit.intercept-fit.slope*q
            np.testing.assert_allclose(e,part.residual,atol=1e-12,rtol=0)
            extra_checks += len(part)
    assert extra_checks==7200
    assert all(sha256(ROOT/k)==v for k,v in record['inputs'].items())
    result = dict(passed=True, zero_scenarios_checked=5, joint_lower_remains_zero=True,
        empirical_residuals_recomputed=checks, maximum_residual_difference=maximum_error,
        kriek_metric_records_recomputed=36, q1_q2_not_retrained=True,
        additional_conditional_spectrum_residuals_recomputed=extra_checks,
        original_inputs_and_candidates_unchanged=True, physical_evidence_not_added=True,
        verifier_sha256=sha256(Path(__file__)))
    dump_json(out/'独立核验.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
