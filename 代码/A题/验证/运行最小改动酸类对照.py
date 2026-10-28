"""固定20种子与旧修正规则配对比较；按预设全部风格条件决定是否可升格。"""
from pathlib import Path
import argparse
import json
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, dump_json, write_csv, git_head
from 验证.生成多种子与局部多样性 import generate_before, metrics, cross_correlation, digest, covariance
from 生成迁移.最小改动酸类修正 import minimally_repair


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='代码/A题/配置/第三问最小改动酸类修正.json')
    args = parser.parse_args()
    cp = ROOT/args.config
    cfg = json.loads(cp.read_text(encoding='utf8'))
    assert Path(sys.prefix).resolve() == (ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    out, source = ROOT/cfg['output_dir'], ROOT/cfg['reference_dir']
    out.mkdir(parents=True, exist_ok=False)
    study = json.loads((source/'运行记录.json').read_text(encoding='utf8'))['config']
    old = pd.read_csv(source/'全部种子分布与多样性.csv')
    ix = pd.read_csv(source/'酸类块索引.csv').set_index(['run', 'style', 'replicate', 'method'])
    archive = np.load(source/'全部酸类块.npz')['blocks']
    ref_index = old.set_index(['run', 'style', 'replicate', 'method'])
    xp = ROOT/'赛题/A题/附件/1.csv'
    x = pd.read_csv(xp, dtype={'beer': str}).set_index('beer')
    fp = ROOT/'结果/A题/03_生成迁移/酸类联合生成修正_v1/候选谱.npz'
    projections = np.load(fp)['projections']
    inputs = [cp, xp, fp, source/'运行记录.json', source/'独立核验.json',
        source/'全部种子分布与多样性.csv', source/'酸类块索引.csv', source/'全部酸类块.npz',
        ROOT/'代码/A题/生成迁移/最小改动酸类修正.py', ROOT/'代码/A题/验证/生成多种子与局部多样性.py',
        ROOT/'文档/03_第三问/A题_最小改动酸类修正执行协议_20261028.md']
    inputs += [source/'固定生成参数'/f'{r}.joblib' for r in study['runs']]
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in inputs}
    rows, pointrows, blocks, block_index = [], [], [], []
    for ri, run in enumerate(study['runs']):
        state = joblib.load(source/'固定生成参数'/f'{run}.joblib')
        g, js = state['pack']['generator'], state['block']
        for si, style in enumerate(study['styles']):
            T = state['U'][state['styles'] == style]
            valid = x.loc[state['pack']['valid_beer']]
            real = valid[valid.tasting_category_fine.eq(style)][state['features']].to_numpy(float)
            B = g['scaler'].transform(g['imputer'].transform(real))
            other = [j for j in range(len(state['features'])) if j not in js]
            cross, mask = cross_correlation(T[:, js], T[:, other])
            pos = pdist(T, 'sqeuclidean')
            pos = pos[pos > 1e-24]
            train_variance = float(np.var(T[:, js], axis=0, ddof=1).sum())
            reference = dict(training=T, heldout=B, others=other, heldout_covariance=covariance(B),
                heldout_covariance_norm=float(np.linalg.norm(covariance(B), 'fro')),
                squared_bandwidth=float(np.median(pos)) if len(pos) else 1., cross_correlation=cross,
                cross_mask=mask, tail_low=np.quantile(T[:, js], .1, axis=0), tail_high=np.quantile(T[:, js], .9, axis=0))
            for rep in range(study['seed_replicates']):
                seed = study['seed_base']+rep*10000+ri*100+si*10
                before = generate_before(state, style, seed, study)
                assert digest(before) == ref_index.loc[(run, style, rep, 'selected_before')].candidate_sha256
                v = g['scaler'].transform(before)[:, js]
                old_block = archive[int(ix.loc[(run, style, rep, 'acid_repaired')].block_id)]
                old_movement = np.square(old_block-v).sum(axis=1)
                for variant in cfg['variants']:
                    candidate, info = minimally_repair(state, before, style, variant, cfg)
                    u = g['scaler'].transform(candidate)[:, js]
                    assert (info['squared_block_movement'] <= old_movement+1e-9).all()
                    record = metrics(state, candidate, reference, real, projections, study)
                    record.update(run=run, style=style, replicate=rep, seed=seed, method=variant,
                        train_block_variance=train_variance,
                        variance_calibration_error=float(abs(np.log(record['block_variance_trace']/train_variance))),
                        source_feasible_fraction=float(info['initial_feasible'].mean()),
                        mean_squared_block_movement=float(info['squared_block_movement'].mean()),
                        old_mean_squared_block_movement=float(old_movement.mean()),
                        mean_movement_saved=float((old_movement-info['squared_block_movement']).mean()))
                    rows.append(record)
                    blocks.append(u)
                    block_index.append(dict(block_id=len(block_index), run=run, style=style,
                        replicate=rep, method=variant))
                    for sample in range(len(before)):
                        pointrows.append(dict(run=run, style=style, replicate=rep, method=variant, sample=sample,
                            initially_feasible=bool(info['initial_feasible'][sample]),
                            dual=float(info['dual'][sample]), squared_movement=float(info['squared_block_movement'][sample]),
                            old_squared_movement=float(old_movement[sample])))
            print(run, style, '两个固定方案完成', flush=True)
        write_csv(pd.DataFrame(rows), out/'全部种子对照.csv')
    frame = pd.DataFrame(rows)
    assert len(frame) == 720
    np.savez_compressed(out/'全部酸类块.npz', blocks=np.array(blocks), features=study['acid_block'])
    write_csv(pd.DataFrame(block_index), out/'酸类块索引.csv')
    write_csv(pd.DataFrame(pointrows), out/'逐点最小性证据.csv')
    reference_variance = frame[['run', 'style', 'train_block_variance']].drop_duplicates()
    previous = old[old.method.eq('acid_repaired')].merge(reference_variance, on=['run', 'style'], validate='many_to_one')
    previous['variance_calibration_error'] = abs(np.log(previous.block_variance_trace/previous.train_block_variance))
    acc = cfg['acceptance']
    gates, summary = [], []
    for variant in cfg['variants']:
        for style in study['styles']:
            new = frame[frame.method.eq(variant)&frame['style'].eq(style)]
            ref = previous[previous['style'].eq(style)]
            checks = []
            for metric in study['primary_distribution_metrics']:
                ratio = new[metric].mean()/ref[metric].mean()
                checks.append((metric+'_ratio', ratio, acc['max_primary_distribution_mean_ratio'], ratio <= acc['max_primary_distribution_mean_ratio']))
            ratio = new.covariance_relative_frobenius.mean()/ref.covariance_relative_frobenius.mean()
            checks.append(('covariance_ratio', ratio, acc['max_covariance_mean_ratio'], ratio <= acc['max_covariance_mean_ratio']))
            for metric, limit in [('rbf_mmd2_unbiased', 'max_mmd_mean_increase'),
                ('calibrated_support_reject_rate', 'max_support_reject_mean_increase'),
                ('block_training_near_copy_rate', 'max_block_copy_mean_increase'),
                ('acid_crossblock_corr_mae_train', 'max_crossblock_corr_error_mean_increase'),
                ('variance_calibration_error', 'max_mean_absolute_log_variance_calibration_increase')]:
                delta = new[metric].mean()-ref[metric].mean()
                checks.append((metric+'_increase', delta, acc[limit], delta <= acc[limit]))
            decrease = ref.block_unique_fraction.mean()-new.block_unique_fraction.mean()
            checks.append(('block_unique_fraction_decrease', decrease, acc['max_unique_fraction_mean_decrease'],
                decrease <= acc['max_unique_fraction_mean_decrease']))
            for name, value, threshold, passed in checks:
                gates.append(dict(method=variant, style=style, criterion=name, value=float(value),
                    limit=float(threshold), passed=bool(passed)))
            summary.append(dict(method=variant, style=style,
                all_style_gates_passed=all(c[3] for c in checks),
                source_feasible_fraction=float(new.source_feasible_fraction.mean()),
                mean_movement=float(new.mean_squared_block_movement.mean()),
                old_mean_movement=float(new.old_mean_squared_block_movement.mean()),
                variance_calibration_error=float(new.variance_calibration_error.mean()),
                old_variance_calibration_error=float(ref.variance_calibration_error.mean()),
                block_unique_fraction=float(new.block_unique_fraction.mean()),
                old_block_unique_fraction=float(ref.block_unique_fraction.mean()),
                block_near_copy_fraction=float(new.block_training_near_copy_rate.mean()),
                old_block_near_copy_fraction=float(ref.block_training_near_copy_rate.mean())))
    gate = pd.DataFrame(gates)
    accepted = [v for v in cfg['variants'] if gate[gate.method.eq(v)].passed.all()]
    selected = cfg['if_both_pass_priority'] if cfg['if_both_pass_priority'] in accepted else (accepted[0] if accepted else None)
    write_csv(gate, out/'预设逐项验收.csv')
    write_csv(pd.DataFrame(summary), out/'按风格取舍摘要.csv')
    assert hashes == {p: sha256(ROOT/p) for p in hashes}
    dump_json(out/'运行记录.json', dict(status='completed', config=cfg, code_sha256=sha256(Path(__file__)),
        input_sha256=hashes, git_baseline=git_head(), metric_groups=len(frame), point_records=len(pointrows),
        hard_checks_passed=True, accepted_variants=accepted, provisionally_selected=selected,
        promotion_completed=False, physical_evidence_added=False,
        artifacts={p.relative_to(out).as_posix(): sha256(p) for p in out.rglob('*') if p.is_file()}))
    print(pd.DataFrame(summary).to_string(index=False))
    print('未通过项：', gate[~gate.passed].to_string(index=False), flush=True)
    print('预选方案', selected, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
