"""当前版本的非破坏性复审：哈希链、折隔离、指标复算和跨问交付契约。"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, dump_json, git_head


def main():
    if Path(sys.prefix).resolve() != (ROOT/'代码/.conda/envs/mathorcup2026').resolve():
        raise RuntimeError('必须使用仓库专属Conda')
    out = ROOT/'结果/A题/00_审查修正/系统性复审_20261026'
    out.mkdir(parents=True, exist_ok=True)
    records = []
    def check(name, ok, evidence):
        records.append({'check':name, 'passed':bool(ok), 'evidence':evidence})
    manifests = [
        '01_感官评分/原始评分来源_v4/来源核验.json',
        '01_感官评分/原始量表_v1/运行记录.json',
        '01_感官评分/原始量表_v1/交付导出核验.json',
        '02_化合物风味分析/因果证据补强_v2/运行记录.json',
        '03_生成迁移/有界对照_v2/运行记录.json',
    ]
    evidence = {}
    for rel in manifests:
        path = ROOT/'结果/A题'/rel
        data = json.loads(path.read_text(encoding='utf-8'))
        evidence[path.relative_to(ROOT).as_posix()] = sha256(path)
        for name, digest in data.get('artifacts', {}).items():
            file = path.parent/name
            check('冻结产物哈希', file.is_file() and sha256(file)==digest, file.relative_to(ROOT).as_posix())
        for field in ['source_hashes', 'source_sha256', 'code_hashes', 'code_sha256']:
            if isinstance(data.get(field), dict):
                for name, digest in data[field].items():
                    file = ROOT/name
                    check('来源或训练代码哈希', file.is_file() and sha256(file)==digest, name)
    q1 = ROOT/'结果/A题/01_感官评分/原始量表_v1'
    q2 = ROOT/'结果/A题/02_化合物风味分析/因果证据补强_v2'
    q3 = ROOT/'结果/A题/03_生成迁移/有界对照_v2'
    for folder in [q1,q2,q3]:
        path = folder/'独立核验.json'
        check('已有独立核验通过', json.loads(path.read_text(encoding='utf-8'))['passed'], path.relative_to(ROOT).as_posix())
        evidence[path.relative_to(ROOT).as_posix()] = sha256(path)
    pred = pd.read_csv(q1/'各模型原始量表折外预测.csv', dtype={'beer':str})
    metric = pd.read_csv(q1/'逐轮逐维指标.csv').set_index(['repeat','model','target'])
    errors = []
    for key,g in pred.groupby(['repeat','model','target']):
        err = g.prediction_0_6.to_numpy()-g.observed_raw_mean_0_6.to_numpy()
        errors.extend([abs(np.abs(err).mean()-metric.loc[key,'mae_0_6']),
                       abs(np.sqrt((err**2).mean())-metric.loc[key,'rmse_0_6'])])
    check('300行MAE与RMSE独立复算', max(errors)<1e-12, '各模型原始量表折外预测.csv → 逐轮逐维指标.csv')
    outer = pd.read_csv(q1/'外层样本划分.csv', dtype={'beer':str})
    inner = pd.read_csv(q1/'内层样本划分.csv', dtype={'beer':str})
    split_ok = True
    for rep,g in outer.groupby('repeat'):
        split_ok &= len(g)==250 and g.beer.nunique()==250 and g.outer_fold.nunique()==5
        for fold in g.outer_fold.unique():
            hold = set(g.loc[g.outer_fold.eq(fold),'beer'])
            train = set(g.beer)-hold
            for _,inside in inner[inner['repeat'].eq(rep)&inner.fold.eq(fold)].groupby('inner_fold'):
                it = set(inside.loc[inside.part.eq('train'),'beer'])
                iv = set(inside.loc[inside.part.eq('valid'),'beer'])
                split_ok &= not bool(it&iv) and (it|iv)==train and not bool((it|iv)&hold)
    check('第一问内外折隔离及覆盖', split_ok, '外层样本划分.csv + 内层样本划分.csv')
    summary = pd.read_csv(q1/'模型汇总.csv')
    main = summary[summary.scope.eq('Aroma_Taste_45')].set_index('model')
    delivery = pd.read_csv(q1/'附件样本真实量表评分长表.csv')
    check('交付50项监督加2项缺监督', len(delivery)==13000 and delivery.prediction_0_6.isna().sum()==500,
          '附件样本真实量表评分长表.csv')
    tips = pd.read_csv(q1/'原始量表逐目标使用提示.csv')
    top = pd.read_csv(q2/'第二问Top3_含因果证据边界.csv')
    check('第二问每目标3条且不声明单体因果', len(top)==150 and top.groupby('target').size().eq(3).all()
          and not top.causal_effect_identified.any(), '第二问Top3_含因果证据边界.csv')
    external = pd.read_csv(q2/'外部混合干预配对结果.csv')
    overall = external[external.outcome.eq('Overall appreciation')]
    check('外部混合干预边界', len(external)==24 and overall.holm_p_24.ge(.05).all(), '外部混合干预配对结果.csv')
    idx = pd.read_csv(q3/'候选谱索引.csv')
    portrait = pd.read_csv(q3/'感官画像汇总.csv')
    check('第三问谱数量与物理未判定标识', len(idx)==6300 and idx.physical_status.eq('information_insufficient').all(), '候选谱索引.csv')
    check('第三问画像仍显式标为Z', portrait.score_scale.eq('predicted_Z_not_measured').all() and not portrait.raw_scale_verified.any(), '感官画像汇总.csv')
    metrics = pd.read_csv(q3/'统一留出评价.csv')
    check('第三问54组完整比较', len(metrics)==54 and metrics.groupby(['style','method']).size().eq(6).all(), '统一留出评价.csv')
    averages = metrics.groupby(['style','method'])[['projection_wasserstein','marginal_wasserstein','common_pair_spearman_mae']].mean().reset_index()
    state_path = ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json'
    state = json.loads(state_path.read_text(encoding='utf-8'))
    for key in ['prediction_model','q1_current_delivery','q1_current_verification','q2_current_delivery','q2_causal_evidence_verification','q3_experiment','q3_verification']:
        check('当前入口存在', (ROOT/state[key]).exists(), key+': '+state[key])
    exception_path = out/'预测异常分支核验.json'
    exception = json.loads(exception_path.read_text(encoding='utf-8'))
    check('当前预测入口异常用例', exception['passed'], exception_path.relative_to(ROOT).as_posix())
    evidence[exception_path.relative_to(ROOT).as_posix()] = sha256(exception_path)
    evidence[state_path.relative_to(ROOT).as_posix()] = sha256(state_path)
    # Deepseek文件只记录指定来源哈希；不读取未列入范围的其他要求文件。
    for name in ['02_现有方案改进建议.md','03_执行优先级与交稿自检清单.md','07_论文正文初稿v0.1.md']:
        p = ROOT/'Deepseek 的建议'/name
        evidence[p.relative_to(ROOT).as_posix()] = sha256(p)
    result = {'audit_date_beijing':'2026-10-26','git_head_at_review':git_head(),
        'passed':all(r['passed'] for r in records), 'check_count':len(records), 'checks':records,
        'scope':'artifact_integrity_contracts_and_selected_independent_recomputations_not_full_retraining',
        'full_task_completed':False, 'q3_migration_executed':False,
        'q1':{'primary_scope':45,'scale':'real_panel_mean_0_6','mae':float(main.loc['selected','mae_0_6']),
              'baseline_mae':float(main.loc['median','mae_0_6']), 'rmse':float(main.loc['selected','rmse_0_6']),
              'r2':float(main.loc['selected','r2']), 'improved_targets_out_of_50':int(tips.mae_improved.sum()),
              'missing_targets':2,'max_recomputed_metric_error':max(errors)},
        'q2':{'candidates':len(top),'individual_causal_identification':False,'ranking_scale':'historical_Z',
              'holm_significant_contrasts_out_of_24':int(external.holm_p_24.lt(.05).sum())},
        'q3':{'spectra':len(idx),'bounded_spectra':int(idx.method.eq('bounded_quantile').sum()),
              'portrait_scale':'historical_Z','averages':averages.to_dict('records'),'physical_feasibility_verified':False},
        'remaining_gaps':['两项乙醛标签缺监督','原量表高等级与真实缺失模式验证不足','第二问未形成新原量表模型重要性',
            '第三问画像尚未更新原量表','跨风格迁移未执行','单位阈值和派生恒等式未闭合','论文主体及图表尚未全面同步'],
        'evidence_sha256':evidence, 'code_sha256':sha256(Path(__file__))}
    dump_json(out/'执行路径核验.json', result)
    print(json.dumps({k:result[k] for k in ['passed','check_count','q1','q2','full_task_completed']},ensure_ascii=False,indent=2))
    if not result['passed']:
        raise RuntimeError('部分核验未通过，详见执行路径核验.json')


if __name__ == '__main__':
    main()
