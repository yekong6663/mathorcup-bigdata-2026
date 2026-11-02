"""接续固定随机序列的1000次条件bootstrap；保持原参照Top-3。"""
from pathlib import Path
import json
import math
import sys
import time
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, write_csv, dump_json, git_head
from 图解释.关键因素 import coefficient_matrix, top_three
from 评分预测.基线流程 import make_model


def wilson(count, n):
    p = np.asarray(count, dtype=float) / n
    z = 1.959963984540054
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return np.maximum(0, center-half), np.minimum(1, center+half)


def main():
    if Path(sys.prefix).resolve() != (ROOT / '代码/.conda/envs/mathorcup2026').resolve():
        raise RuntimeError('必须使用仓库专属Conda环境')
    start = time.perf_counter()
    cfgpath = ROOT / '代码/A题/配置/第二问稳定性深化.json'
    cfg = json.loads(cfgpath.read_text(encoding='utf-8'))
    base, q1, out = [ROOT / cfg[k] for k in ['base_dir', 'q1_dir', 'output_dir']]
    if (out / '运行记录.json').exists():
        raise FileExistsError('已完成版本不能覆盖')
    out.mkdir(parents=True, exist_ok=True)
    base_run = json.loads((base / '第二问运行记录.json').read_text(encoding='utf-8'))
    for rel, digest in base_run['source_hashes'].items():
        assert sha256(ROOT / rel) == digest, rel
    for rel, digest in base_run['artifacts'].items():
        assert sha256(base / rel) == digest, rel
    files = [cfgpath, base/'bootstrap记录.npz', base/'逐维Top3与化学证据卡.csv', base/'节点身份与化学来源.csv',
             q1/'感官预测模型.joblib', ROOT/'赛题/A题/附件/1.csv', ROOT/'赛题/A题/附件/4.csv']
    source_hashes = {p.relative_to(ROOT).as_posix():sha256(p) for p in files}
    model = joblib.load(q1/'感官预测模型.joblib')
    features, targets = model['features'], model['targets']
    x = pd.read_csv(ROOT/'赛题/A题/附件/1.csv', dtype={'beer':str}).sort_values('beer', kind='stable')
    y = pd.read_csv(ROOT/'赛题/A题/附件/4.csv', dtype={'beer':str}).set_index('beer').loc[x.beer]
    X, Y = x[features].to_numpy(float), y[targets].to_numpy(float)
    nodes = pd.read_csv(base/'节点身份与化学来源.csv').set_index('feature').loc[features]
    eligible = nodes.eligible_compound.to_numpy(bool)
    ref = coefficient_matrix(model['pipeline'], features, len(targets))
    original = np.load(base/'bootstrap记录.npz')
    old_coef, old_top, old_draws = [original[k] for k in ['coefficients','top3_indices','sample_indices']]
    B, first, n, p, d = cfg['bootstrap_samples'], cfg['reuse_first_samples'], len(X), len(features), len(targets)
    assert first == len(old_top) == 200 and B == 1000
    top = np.zeros((B,d,3), dtype=np.int16)
    draws = np.zeros((B,n), dtype=np.int16)
    signs = np.zeros((B,p,d), dtype=np.int8)
    top[:first], draws[:first], signs[:first] = old_top, old_draws, np.sign(old_coef).astype(np.int8)
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    with threadpool_limits(limits=1):
        for b in range(B):
            selected = rng.integers(0,n,n)
            if b < first:
                np.testing.assert_equal(selected, old_draws[b])
                continue
            fitted = make_model(model['spec']).fit(X[selected],Y[selected])
            coef = coefficient_matrix(fitted,features,d)
            top[b], draws[b], signs[b] = top_three(coef,eligible), selected, np.sign(coef).astype(np.int8)
            if (b+1)%200 == 0:
                print(f'条件bootstrap已完成{b+1}/{B}',flush=True)
    np.savez_compressed(out/'千次重采样记录.npz', top3_indices=top, sample_indices=draws, coefficient_signs=signs)
    frequencies = np.zeros((p,d))
    for k in range(d):
        frequencies[:,k] = np.bincount(top[:,k].reshape(-1),minlength=p)/B
    sign_match = (signs == np.sign(ref)[None,:,:]).mean(axis=0)
    low, high = wilson(np.rint(frequencies*B),B)
    stats = pd.DataFrame({'feature':np.repeat(features,d),'target':np.tile(targets,p),
                          'frequency_1000':frequencies.reshape(-1),'sign_consistency_1000':sign_match.reshape(-1),
                          'mc95_low':low.reshape(-1),'mc95_high':high.reshape(-1)})
    write_csv(stats,out/'全变量千次频率.csv')
    cards = pd.read_csv(base/'逐维Top3与化学证据卡.csv').merge(stats,on=['feature','target'],validate='one_to_one')
    cards['frequency_change'] = cards.frequency_1000 - cards.bootstrap_top3_frequency
    strong = (cards.q1_relative_mae_reduction.gt(0) & cards.q1_r2.gt(0) & cards.frequency_1000.ge(.6) &
              cards.sign_consistency_1000.ge(.9) & cards.oof_permutation_mae_increase.gt(0) & cards.oof_positive_fold_fraction.ge(.7))
    moderate = cards.q1_relative_mae_reduction.gt(0) & cards.frequency_1000.ge(.3) & cards.oof_permutation_mae_increase.gt(0)
    cards['evidence_1000'] = np.select([strong,moderate],['较充分','有限'],default='探索性/低稳定')
    cards['evidence_changed'] = cards.evidence_1000.ne(cards.statistical_evidence)
    cards['mc_interval_crosses_060'] = cards.mc95_low.lt(.6) & cards.mc95_high.ge(.6)
    cards['mc_interval_crosses_030'] = cards.mc95_low.lt(.3) & cards.mc95_high.ge(.3)
    # 固定全样本描述组，统计至少一个合格成员入选的频率。组大小参照非检验p值。
    group_rows=[]
    node_groups=nodes.redundancy_group.to_numpy(int)
    group_top = node_groups[top]
    for group_id in np.unique(node_groups[eligible]):
        members=np.flatnonzero(eligible & (node_groups == group_id))
        size=len(members)
        uniform=1-math.comb(int(eligible.sum())-size,3)/math.comb(int(eligible.sum()),3) if eligible.sum()-size>=3 else 1.
        for k,target in enumerate(targets):
            frequency=float(np.any(group_top[:,k]==group_id,axis=1).mean())
            group_rows.append({'group':int(group_id),'target':target,'eligible_members':size,
                               'members':json.dumps([features[j] for j in members],ensure_ascii=False),
                               'any_member_frequency':frequency,'uniform_three_draw_reference':uniform,
                               'note':'固定描述图组；均匀抽3项仅为组大小参照，不是显著性检验'})
    groups=pd.DataFrame(group_rows)
    write_csv(groups,out/'相关组千次入选频率.csv')
    cards=cards.merge(groups.drop(columns=['members','note']).rename(columns={'group':'redundancy_group'}),on=['redundancy_group','target'],validate='many_to_one')
    write_csv(cards,out/'逐维Top3千次复审.csv')
    write_csv(cards[cards.evidence_changed],out/'证据分级变化.csv')
    summary={'bootstrap_samples':B,'additional_fits':B-first,'first_200_samples_exactly_reused':True,
             'old_evidence_counts':cards.statistical_evidence.value_counts().to_dict(),
             'new_evidence_counts':cards.evidence_1000.value_counts().to_dict(),
             'changed_candidates':int(cards.evidence_changed.sum()),
             'frequency_change_max_abs':float(cards.frequency_change.abs().max()),
             'mc_crosses_060':int(cards.mc_interval_crosses_060.sum()),
             'mc_crosses_030':int(cards.mc_interval_crosses_030.sum()),
             'reference_top3_unchanged':True,'seconds':time.perf_counter()-start}
    for rel,digest in source_hashes.items():assert sha256(ROOT/rel)==digest,rel
    dump_json(out/'运行记录.json',{'config':cfg,'summary':summary,'features':features,'targets':targets,
                                 'source_hashes':source_hashes,'git_head':git_head(),'code_sha256':sha256(Path(__file__)),
                                 'artifacts':{p.relative_to(out).as_posix():sha256(p) for p in out.iterdir() if p.is_file()}})
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
