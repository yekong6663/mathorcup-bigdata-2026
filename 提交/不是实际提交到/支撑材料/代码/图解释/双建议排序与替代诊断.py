"""固定Ridge折外置换与相关组替代诊断；不改主Top-3。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import joblib
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256
from 评分预测.基线流程 import make_model


def set_jaccard(left, right):
    a, b = set(left), set(right)
    return len(a & b)/len(a | b)


def pairwise(values):
    # 去重后的集合指示，避免一个Top-3中两个同组成员被重复计数。
    groups = np.unique(values)
    hot = np.stack([(values == g).any(axis=1) for g in groups], axis=1).astype(np.int16)
    inter = hot @ hot.T
    size = hot.sum(axis=1)
    union = size[:, None]+size[None, :]-inter
    triangle = np.triu_indices(len(values), 1)
    return float((inter/union)[triangle].mean())


def main():
    base = ROOT/'结果/A题/02_化合物风味分析/关联_v1'
    deep = base.parent/'稳定性深化_v1'
    q1 = ROOT/'结果/A题/01_感官评分/稳健_v2'
    out = base.parent/'双建议诊断_v1'
    if (out/'验收.json').exists():
        raise FileExistsError('完整版本不可覆盖')
    out.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), ROOT/'文档/00_综合规划与审查/A题_双建议批判采纳与补充分析协议_20261027.md',
             base/'全变量统计证据.csv', base/'节点身份与化学来源.csv',base/'折外置换数组.npz',
             deep/'千次重采样记录.npz',deep/'逐维Top3千次复审.csv',q1/'感官预测模型.joblib',
             q1/'外层样本划分.csv',q1/'外层训练侧选择.csv',q1/'第二问预测质量接口.csv',
             ROOT/'赛题/A题/附件/1.csv',ROOT/'赛题/A题/附件/4.csv']
    ref = joblib.load(q1/'感官预测模型.joblib')
    fs, ts = ref['features'], ref['targets']
    assert ref['spec']['family'] == 'ridge' and ref['spec']['alpha'] == 1000
    x = pd.read_csv(paths[-2], dtype={'beer':str}).set_index('beer')
    y = pd.read_csv(paths[-1], dtype={'beer':str}).set_index('beer')
    folds = pd.read_csv(q1/'外层样本划分.csv', dtype={'beer':str})
    choices = pd.read_csv(q1/'外层训练侧选择.csv')
    nodes = pd.read_csv(base/'节点身份与化学来源.csv').set_index('feature').loc[fs]
    eligible = np.flatnonzero(nodes.eligible_compound.to_numpy(bool))
    stats = pd.read_csv(base/'全变量统计证据.csv').set_index(['feature','target'])
    keys = pd.MultiIndex.from_product([fs,ts])
    coefs = stats.reference_coefficient.reindex(keys).to_numpy().reshape(len(fs),len(ts))
    original = np.load(base/'折外置换数组.npz')
    old_mean = original['deltas'].mean(axis=(0,1),dtype=np.float64)
    np.testing.assert_allclose(old_mean,stats.oof_permutation_mae_increase.reindex(keys).to_numpy().reshape(old_mean.shape),atol=1e-14)
    new_deltas = np.zeros_like(original['deltas'], dtype=np.float64)
    baseline_rows, probes, permutations, modelspecs = [], [], [], []
    with threadpool_limits(limits=1):
        for f, choice in enumerate(choices.itertuples()):
            repeat, fold = int(choice.repeat), int(choice.outer_fold)
            assert [repeat,fold] == original['fold_keys'][f].tolist()
            selection = folds[folds.repeat.eq(repeat)]
            train = sorted(selection.loc[selection.outer_fold.ne(fold),'beer'])
            valid = selection.loc[selection.outer_fold.eq(fold),'beer'].tolist()
            assert not set(train)&set(valid)
            trainX, validX = x.loc[train,fs].to_numpy(float), x.loc[valid,fs].to_numpy(float)
            trainY, validY = y.loc[train,ts].to_numpy(float), y.loc[valid,ts].to_numpy(float)
            model = make_model(ref['spec']).fit(trainX,trainY)
            joblib.dump(model,out/f'r{repeat}f{fold}_Ridge1000.joblib',compress=3)
            baseline = model.predict(validX)
            Z = model[:-1].transform(validX)
            names = model['imputer'].get_feature_names_out(fs)[model['constant_filter'].get_support()]
            coef = model['regressor'].coef_
            error = abs(baseline-validY).mean(axis=0)
            baseline_rows.extend(dict(repeat=repeat,fold=fold,target=t,mae=float(error[j]),n=len(valid)) for j,t in enumerate(ts))
            for r in range(5):
                perm = np.random.default_rng(2026102403+1000*f+r).permutation(len(validX))
                permutations.append(dict(repeat=repeat,fold=fold,permutation=r,valid_beer=valid,indices=perm.tolist()))
                for j, feature in enumerate(fs):
                    cols = np.flatnonzero((names==feature)|(names=='missingindicator_'+feature))
                    pred = baseline+(Z[perm][:,cols]-Z[:,cols])@coef[:,cols].T
                    # 每个字段至少一次直接重算，另抽3列覆盖每次置换。
                    if r==0 or j in [0,len(fs)//2,len(fs)-1]:
                        modified=validX.copy(); modified[:,j]=validX[perm,j]
                        direct=model.predict(modified)
                        difference=float(abs(pred-direct).max())
                        assert difference<1e-10
                        probes.append(dict(repeat=repeat,fold=fold,permutation=r,feature=feature,max_difference=difference))
                    new_deltas[f,r,j]=abs(pred-validY).mean(axis=0)-error
            modelspecs.append(dict(repeat=repeat,fold=fold,train_beer=train,valid_beer=valid,spec=ref['spec']))
            print(f'同规格Ridge置换 {f+1}/10',flush=True)
        mean = new_deltas.mean(axis=(0,1))
        boot = np.load(deep/'千次重采样记录.npz')['top3_indices']
        group_codes = nodes.redundancy_group.to_numpy(int)
        null = np.array([np.random.default_rng(2026102720+b).choice(eligible,3,replace=False) for b in range(1000)])
        null_single, null_group = pairwise(null), pairwise(group_codes[null])
        comparison, group_rows, rank_rows = [], [], []
        for k,target in enumerate(ts):
            c = np.abs(coefs[eligible,k])
            ci = eligible[np.argsort(-c,kind='stable')]
            for label, importance in [('original_mixed_pipeline',old_mean[:,k]),('fixed_Ridge1000',mean[:,k])]:
                pi = eligible[np.argsort(-importance[eligible],kind='stable')]
                rho = float(spearmanr(c,importance[eligible]).statistic)
                comparison.append(dict(target=target,comparison=label,spearman=rho,
                    top3_jaccard=set_jaccard(ci[:3],pi[:3]),coefficient_top3=json.dumps([fs[j] for j in ci[:3]]),
                    permutation_top3=json.dumps([fs[j] for j in pi[:3]])))
                for rank,j in enumerate(pi,1):
                    rank_rows.append(dict(target=target,procedure=label,rank=rank,feature=fs[j],permutation_mae_increase=float(importance[j]),
                        reference_abs_coefficient=float(abs(coefs[j,k])),primary_top3_changed=False))
            single = pairwise(boot[:,k]); grouped = pairwise(group_codes[boot[:,k]])
            group_rows.append(dict(target=target,single_pairwise_jaccard=single,group_pairwise_jaccard=grouped,
                uniform_single_reference=null_single,uniform_group_reference=null_group,
                group_gain=grouped-single,not_evidence_of_improved_single_identity=True))
    cards = pd.read_csv(deep/'逐维Top3千次复审.csv')
    cards['target_signal_weak']=(cards.q1_relative_mae_reduction<=0)|(cards.q1_r2<=0)
    cards['substitution_pattern']=(cards.eligible_members>1)&(cards.frequency_1000<.6)&(cards.any_member_frequency>=.6)
    cards['group_positive_diagnostic']=(cards.training_folds_in_correlated_group>=3)&(cards.related_group_mean_mae_increase>0)
    cards['pattern_interpretation']=np.select(
        [cards.target_signal_weak,cards.substitution_pattern&cards.group_positive_diagnostic],
        ['weak_target_signal_do_not_identify_cause','possible_correlated_substitution_not_proven'],
        default='insufficient_to_separate_causes')
    output = [('两种重要性口径对照.csv',pd.DataFrame(comparison)),('置换全排序_仅对照.csv',pd.DataFrame(rank_rows)),
              ('单体与相关组稳定性.csv',pd.DataFrame(group_rows)),('原150条不稳定来源分层.csv',cards),
              ('固定Ridge逐折误差.csv',pd.DataFrame(baseline_rows)),('直接预测探针.csv',pd.DataFrame(probes))]
    for name,frame in output:write_csv(frame,out/name)
    np.savez_compressed(out/'固定Ridge置换数组.npz',deltas=new_deltas,fold_keys=original['fold_keys'])
    dump_json(out/'训练划分与置换.json',dict(folds=modelspecs,permutations=permutations))
    comp=pd.DataFrame(comparison); grp=pd.DataFrame(group_rows)
    summary={label:dict(spearman_median=float(g.spearman.median()),jaccard_median=float(g.top3_jaccard.median()),
        jaccard_mean=float(g.top3_jaccard.mean()),zero_overlap_targets=int(g.top3_jaccard.eq(0).sum())) for label,g in comp.groupby('comparison')}
    dump_json(out/'验收.json',dict(passed=True,refits=10,direct_probe_max_error=float(pd.DataFrame(probes).max_difference.max()),
        old_permutation_models={str(k):int(v) for k,v in choices.family.value_counts().items()},fixed_spec=ref['spec'],ranking_summary=summary,
        mean_single_jaccard=float(grp.single_pairwise_jaccard.mean()),mean_group_jaccard=float(grp.group_pairwise_jaccard.mean()),
        uniform_single_reference=null_single,uniform_group_reference=null_group,
        candidate_pattern_counts={str(k):int(v) for k,v in cards.pattern_interpretation.value_counts().items()},
        substitution_pattern_candidates=int(cards.substitution_pattern.sum()),primary_ranking_changed=False,
        causal_claim=False,group_definition='fixed_full_data_abs_Spearman_ge_0.85_connected_components_descriptive_only',
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},artifacts={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
