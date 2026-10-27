"""Q3专项：零编码条件界、组分代理经验残差和冻结改动谱分组；不重解候选。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256, git_head

BASE = ROOT / '结果/A题/03_生成迁移'
OUT = BASE / '专项意见补充诊断_v1'
AGGREGATES = ['esters_sum', 'acids_sum', 'aroma_hops_sum', 'sulfur_sum']


def zero_scenarios(ledger, a, index):
    """只改变18个4VG未知项的假设标签，不更改事实账本。"""
    source = ledger.query("scope == 'heldout'").copy()
    assert len(source) == 110 and source.conditional_nonworsening.sum() == 66
    uncertain = source.defect.eq('X4vg') & ~source.conditional_nonworsening
    assert uncertain.sum() == 18
    # 零来自校准浓度表；1.csv中的输入实际是重复负编码，不是零。
    assert source.loc[uncertain, 'observed_attachment_value'].notna().all()
    assert source.loc[uncertain, 'calibrated_source_concentration'].eq(0).all()
    scenarios = {
        'current_unknown': (False, '零编码语义未知；采用当前证据账本'),
        'nondetect_LOD_unknown': (False, '两者零均解释为未检出，但LOD与感知阈值关系未知'),
        'true_zero_both': (True, '额外假设源样与候选真实浓度均为零；数值锁定本身不证明此前提'),
        'nondetect_LOD_le_threshold': (True, '额外假设两者真实浓度均低于同一LOD，且LOD不大于所用共同正阈值'),
        'nondetect_LOD_may_exceed_threshold': (False, '两者未检出但LOD可高于阈值；超阈程度仍可能增加'),
    }
    fs = a['features'].tolist()
    j = fs.index('X4VG')
    for row in source.loc[uncertain].itertuples():
        match = index[index.run.eq(row.run) & index.source_beer.eq(row.beer)]
        assert len(match) == 1
        k = int(match.iloc[0]['row'])
        assert a['origins'][k, j] == a['spectra'][k, j]
        np.testing.assert_allclose(a['origins'][k, j], row.observed_attachment_value, atol=1e-12, rtol=0)
    allrows, counts, perdefect, units = [], [], [], []
    for name, (promote, assumption) in scenarios.items():
        f = source[['run', 'beer', 'defect', 'conditional_nonworsening']].copy()
        f['scenario_conditional'] = f.conditional_nonworsening | (uncertain & promote)
        f['scenario'] = name
        f['additional_assumption'] = assumption
        f['new_evidence_observed'] = False
        grouped = f.groupby(['run', 'beer']).scenario_conditional
        guaranteed = grouped.all()
        unknown = (~f.scenario_conditional).groupby([f.run, f.beer]).sum()
        lower, upper = int(guaranteed.sum()), len(guaranteed)
        counts.append(dict(scenario=name, conditional_items=int(f.scenario_conditional.sum()),
            unknown_items=int((~f.scenario_conditional).sum()), joint_lower=lower, joint_upper=upper,
            evaluation_units=22, unique_beers=11, assumption=assumption, new_evidence_observed=False))
        for defect, part in f.groupby('defect'):
            perdefect.append(dict(scenario=name, defect=defect, conditional_items=int(part.scenario_conditional.sum()),
                unknown_items=int((~part.scenario_conditional).sum()), items=len(part)))
        for (run, beer), value in unknown.items():
            units.append(dict(scenario=name, run=run, beer=beer, unknown_defects=int(value),
                all_five_conditionally_guaranteed=bool(guaranteed.loc[(run, beer)])))
        assert lower == 0 and upper == 22  # 全部22项陈旧酒花仍无映射。
        assert f.scenario_conditional.sum() == (84 if promote else 66)
        allrows.extend(f.to_dict('records'))
    for name, table in [('零编码情景汇总.csv', pd.DataFrame(counts)),
                        ('零编码逐缺陷状态.csv', pd.DataFrame(perdefect)),
                        ('零编码逐项假设账本.csv', pd.DataFrame(allrows)),
                        ('零编码逐源联合界.csv', pd.DataFrame(units))]:
        write_csv(table, OUT / name)
    # 同一未检出编码不保证真实浓度相同；共同阈值不能被省略。
    excess = lambda c, theta: max(c / theta - 1, 0)
    assert .1 < 1 and .9 < 1 and excess(.9, .2) > excess(.1, .2)
    assert excess(2, 1) > excess(2, 2)
    premises = [
        dict(defect='t2n', items=22, source_mapping='逐源正浓度与附件identity映射匹配',
             condition='候选真实浓度保持且同尺度/单位；源样与候选共用任意固定正阈值theta',
             conclusion='E(c_after,theta)=E(c_before,theta)，E(c,theta)=max(c/theta-1,0)',
             not_implied='不证明低于阈值；无数值theta不计算数值OAV；不证明基质或候选实测'),
        dict(defect='diacetyl', items=18, source_mapping='9款源酒×2划分局部identity映射匹配；119与28号除外',
             condition='附件单位口径成立、候选真实浓度保持、源样与候选共用固定正阈值',
             conclusion='上述18项E不变；另外4项保持未知',
             not_implied='不能将校准表零或折内填补当作119/28号实测；不证明新基质适用'),
    ]
    write_csv(pd.DataFrame(premises), OUT / '两项不变量前提与结论.csv')
    return counts


def proxy_groups(identity, features):
    cls = identity.chemical_class.fillna('').str.strip()
    groups = {
        'esters_sum': identity.index[cls.eq('Ester')].tolist(),
        'acids_sum': ['acetic_acid.g.L.', 'lactic_acid.mg.L.'],
        'aroma_hops_sum': identity.index[identity.origin.eq('Hops')].tolist(),
        'sulfur_sum': identity.index[cls.eq('Sulfur compound')].tolist(),
    }
    for target, names in groups.items():
        groups[target] = [f for f in features if f in names and f not in AGGREGATES]
        assert groups[target] and target not in groups[target]
    return groups


def proxy_residuals(x, identity, a, index):
    genpath = BASE / '有界对照_v2'
    with np.load(genpath / '候选谱.npz') as z:
        fs, spectra = z['features'].tolist(), z['spectra']
    groups = proxy_groups(identity, fs)
    members = [dict(aggregate=t, feature=f, origin=identity.loc[f, 'origin'],
                    chemical_class=identity.loc[f, 'chemical_class'],
                    role='predefined_statistical_proxy_not_verified_total_components')
               for t, names in groups.items() for f in names]
    write_csv(pd.DataFrame(members), OUT / '聚合代理固定字段.csv')
    gi = pd.read_csv(genpath / '候选谱索引.csv')
    records, fits, migration = [], [], []
    imputed_benchmarks = 0
    with threadpool_limits(limits=1):
        for run in sorted(index.run.unique()):
            pack = joblib.load(BASE / '原量表与迁移_v1/折内模型' / f'{run}.joblib')
            tr, va = pack['train_beer'], pack['valid_beer']
            assert not set(tr) & set(va)
            g = pack['generator']
            u = g['scaler'].transform(g['imputer'].transform(x.loc[tr, fs].to_numpy(float)))
            v = g['scaler'].transform(g['imputer'].transform(x.loc[va, fs].to_numpy(float)))
            for target, names in groups.items():
                j, jj = fs.index(target), [fs.index(f) for f in names]
                q = u[:, jj].sum(axis=1) / np.sqrt(len(jj))
                target_observed = x.loc[tr, target].notna().to_numpy()
                assert target_observed.sum() > 10
                design = np.column_stack([np.ones(target_observed.sum()), q[target_observed]])
                beta = np.linalg.lstsq(design, u[target_observed, j], rcond=None)[0]
                train_resid = u[target_observed, j] - design @ beta
                y = u[target_observed, j]
                cutoff = float(np.quantile(abs(train_resid), .95))
                fits.append(dict(run=run, aggregate=target, proxy_count=len(jj), n_train=len(y),
                    intercept=float(beta[0]), slope=float(beta[1]),
                    train_r2=float(1 - np.sum(train_resid**2) / np.sum((y-y.mean())**2)),
                    train_absolute_residual_p95=cutoff, target_center=float(g['scaler'].mean_[j]),
                    target_scale=float(g['scaler'].scale_[j]), unit='training_target_standard_deviation',
                    formula='y_z = intercept + slope * sum(component_z)/sqrt(component_count)',
                    physical_component_sum=False))
                for style in ['Tripel', 'Lambic', 'Kriek']:
                    m = x.loc[va, 'tasting_category_fine'].eq(style).to_numpy()
                    observed = x.loc[va, target].notna().to_numpy()
                    imputed_benchmarks += int((m & ~observed).sum())
                    for beer, yy, qq in zip(np.array(va)[m & observed], v[m & observed, j],
                                           v[m & observed][:, jj].sum(axis=1)/np.sqrt(len(jj))):
                        residual = float(yy-beta[0]-beta[1]*qq)
                        records.append(dict(run=run, style=style, aggregate=target, group='heldout_real',
                            sample=str(beer), residual=residual, abs_residual=abs(residual),
                            proxy=float(qq), target_z=float(yy), exceeds_training_p95=abs(residual)>cutoff))
                    for method in ['resample', 'shared_pca', 'bounded_quantile']:
                        subset = gi[gi.run.eq(run) & gi['style'].eq(style) & gi.method.eq(method)]
                        assert len(subset) == 100
                        candidate_u = g['scaler'].transform(spectra[subset.row.to_numpy()])
                        cq = candidate_u[:, jj].sum(axis=1)/np.sqrt(len(jj))
                        rr = candidate_u[:, j]-beta[0]-beta[1]*cq
                        for sample, residual, qq, yy in zip(subset.row, rr, cq, candidate_u[:, j]):
                            records.append(dict(run=run, style=style, aggregate=target, group=method,
                                sample=str(sample), residual=float(residual), abs_residual=float(abs(residual)),
                                proxy=float(qq), target_z=float(yy), exceeds_training_p95=bool(abs(residual)>cutoff)))
                for source in index[index.run.eq(run)].itertuples():
                    k = int(source.row)
                    c0, c1 = a['origins'][k], a['spectra'][k]
                    assert c0[j] == c1[j]
                    uc = g['scaler'].transform(np.array([c0, c1]))
                    qc = uc[:, jj].sum(axis=1)/np.sqrt(len(jj))
                    residual = uc[:, j]-beta[0]-beta[1]*qc
                    migration.append(dict(run=run, beer=source.source_beer, aggregate=target,
                        source_residual=float(residual[0]), candidate_residual=float(residual[1]),
                        absolute_residual_change=float(abs(residual[1])-abs(residual[0])),
                        source_proxy=float(qc[0]), candidate_proxy=float(qc[1]), aggregate_locked=True))
    frame, fitted = pd.DataFrame(records), pd.DataFrame(fits)
    assert len(fitted) == 24 and len(migration) == 88
    assert len(frame[~frame.group.eq('heldout_real')]) == 21600
    summary = frame.groupby(['style', 'aggregate', 'group']).agg(
        observations=('residual', 'size'), median_absolute_residual=('abs_residual', 'median'),
        p90_absolute_residual=('abs_residual', lambda a: a.quantile(.9)),
        above_training_p95_fraction=('exceeds_training_p95', 'mean')).reset_index()
    validation = []
    for target, part in frame[frame.group.eq('heldout_real')].groupby('aggregate'):
        # 留出酒每轮出现一次；两轮残差为重复评价，不能当成新的独立酒。
        ss = float(part.residual.pow(2).sum())
        denom = 0.
        for run, r in part.groupby('run'):
            scale = fitted[fitted.run.eq(run) & fitted['aggregate'].eq(target)].iloc[0]
            train_target = x.loc[joblib.load(BASE/'原量表与迁移_v1/折内模型'/f'{run}.joblib')['train_beer'],target].dropna()
            target_z_mean = (train_target.mean()-scale.target_center)/scale.target_scale
            denom += float(((r.target_z-target_z_mean)**2).sum())
        validation.append(dict(aggregate=target, heldout_records=len(part), unique_beers=part['sample'].nunique(),
            heldout_rmse_standardized=float(np.sqrt(ss/len(part))),
            heldout_q2_against_training_target_mean=float(1-ss/denom),
            formal_chemical_identity_verified=False))
    for name, table in [('经验代理拟合.csv', fitted), ('经验偏离逐项.csv', frame),
                        ('经验偏离按风格汇总.csv', summary), ('经验代理留出质量.csv', pd.DataFrame(validation)),
                        ('迁移聚合代理偏离.csv', pd.DataFrame(migration))]:
        write_csv(table, OUT/name)
    return dict(proxy_members={t: len(v) for t,v in groups.items()}, training_models=24,
        generated_residuals=21600, excluded_missing_real_targets=imputed_benchmarks,
        migration_source_units=22, migration_aggregate_checks=88, verified_component_identity=False)


def summarize_existing(identity):
    part = BASE/'风格判别与改动谱_v1'
    field = pd.read_csv(part/'逐字段改动明细.csv', dtype={'beer': str})
    label = identity[['redundancy_group','chemical_class','origin']].copy()
    merged = field.merge(label, left_on='feature', right_index=True, how='left', validate='many_to_one')
    assert merged.redundancy_group.notna().all()
    for col in ['chemical_class','origin']:
        merged[col] = merged[col].fillna('unknown_or_aggregate').str.strip()
    tables = {}
    for group in ['redundancy_group', 'chemical_class', 'origin']:
        per = merged.groupby(['version','run','beer',group]).agg(
            energy_share=('energy_share','sum'), fields=('feature','size'),
            above_01=('standardized_change',lambda a:int((abs(a)>.1).sum()))).reset_index()
        total = per.groupby(['version',group]).agg(mean_energy_share=('energy_share','mean'),
            mean_fields=('fields','mean'), mean_changed_above_01=('above_01','mean')).reset_index()
        total = total.sort_values(['version','mean_energy_share'], ascending=[True,False])
        tables[f'改动按{group}分解.csv'] = total
    pred = pd.read_csv(part/'逐源风格判别.csv', dtype={'beer':str})
    real = pd.read_csv(part/'真实风格留出预测.csv', dtype={'beer':str})
    primary = pred[pred.C.eq(1)]
    by_beer = primary.groupby(['beer','version']).agg(repeats=('run','size'),
        score_mean=('score','mean'), score_change_mean=('score_change','mean'),
        logit_change_mean=('logit_change','mean')).reset_index()
    assert by_beer.repeats.eq(2).all()
    tables['风格分数按11款源酒聚合.csv'] = by_beer
    real_summary = real[real.C.eq(1)].groupby(['beer','style']).score.mean().reset_index()
    tables['真实酒风格分数去重.csv'] = real_summary
    for name, table in tables.items():
        write_csv(table, OUT/name)
    sensitivity = pd.read_csv(BASE/'生成字段敏感性_v1/敏感性汇总.csv')
    ratio = []
    for (variant, style), block in sensitivity.groupby(['variant','style']):
        ref = block[block.method.eq('resample')].iloc[0]
        for r in block.itertuples():
            ratio.append(dict(variant=variant, style=style, method=r.method,
                projection_relative_to_resample=float(r.projection_wasserstein/ref.projection_wasserstein-1),
                marginal_relative_to_resample=float(r.marginal_wasserstein/ref.marginal_wasserstein-1),
                correlation_relative_to_resample=float(r.common_pair_spearman_mae/ref.common_pair_spearman_mae-1)))
    write_csv(pd.DataFrame(ratio), OUT/'生成误差相对重采样变化.csv')
    return dict(main_11beer_all_scores_improved=bool(by_beer[by_beer.version.eq('continuous')].score_change_mean.gt(0).all()),
        primary_source_mean=float(real_summary[real_summary['style'].eq('Pils/Lager')].score.mean()),
        primary_real_tripel_mean=float(real_summary[real_summary['style'].eq('Tripel')].score.mean()),
        module_source='关联_v1/节点身份与化学来源.csv 固定redundancy_group；仅描述、不作图创新或显著性检验')


def main():
    assert Path(sys.prefix).resolve() == (ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    if OUT.exists():
        raise FileExistsError(OUT)
    xp = ROOT/'赛题/A题/附件/1.csv'
    ip = ROOT/'结果/A题/02_化合物风味分析/关联_v1/节点身份与化学来源.csv'
    prior = BASE/'连续Ridge约束_v2'
    watched = [Path(__file__), xp, ip, ROOT/'建议——Deepseek/17_第三问专项攻坚方案.md',
        ROOT/'文档/03_第三问/A题_专项攻坚批判采纳与补算协议_20261027.md',
        prior/'候选与预测.npz', prior/'逐源对照.csv', prior/'逐源物理不变量修订账本.csv',
        BASE/'有界对照_v2/候选谱.npz', BASE/'有界对照_v2/候选谱索引.csv']
    for directory in ['风格判别与改动谱_v1','生成字段敏感性_v1']:
        watched.extend(p for p in (BASE/directory).iterdir() if p.is_file())
    watched.extend((BASE/'原量表与迁移_v1/折内模型').glob('r*.joblib'))
    hashes = {p.relative_to(ROOT).as_posix():sha256(p) for p in watched}
    OUT.mkdir(parents=True)
    x = pd.read_csv(xp,dtype={'beer':str}).set_index('beer')
    identity = pd.read_csv(ip).set_index('feature')
    assert x.index.is_unique and identity.index.is_unique
    ledger = pd.read_csv(prior/'逐源物理不变量修订账本.csv',dtype={'beer':str})
    index = pd.read_csv(prior/'逐源对照.csv',dtype={'source_beer':str}).query("scope == 'heldout' and method == 'continuous_ridge'")
    a = np.load(prior/'候选与预测.npz')
    assert len(index)==22 and index.source_beer.nunique()==11
    print('计算零编码假设界与不变量前提',flush=True)
    scenarios = zero_scenarios(ledger,a,index)
    print('计算24个折内经验代理及冻结谱残差',flush=True)
    proxy = proxy_residuals(x,identity,a,index)
    existing = summarize_existing(identity)
    assert hashes == {p.relative_to(ROOT).as_posix():sha256(p) for p in watched}
    record = dict(passed=True, git_baseline=git_head(), inputs=hashes,
        zero_scenarios=scenarios, empirical_proxy=proxy, reused_diagnostics=existing,
        q1_q2_changed=False, optimized_candidates_changed=False, physical_evidence_changed=False,
        calibrated_flavor_success_probability=False, official_score_estimated=False,
        artifacts={p.name:sha256(p) for p in OUT.iterdir() if p.is_file()})
    dump_json(OUT/'运行核验.json',record)
    print(json.dumps({k:v for k,v in record.items() if k not in ['inputs','artifacts']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
