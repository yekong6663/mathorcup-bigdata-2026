"""从冻结交付表生成正反案例及跨问接口，不重新筛选Top-3。"""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256


def main():
    source = ROOT/'结果/A题/02_化合物风味分析/审查统一_v1/逐维Top3_当前统一交付.csv'
    data = pd.read_csv(source)
    targets = ['alcohol', 'bitternes', 'clove', 'acetic', 'metallic']
    names = {'alcohol': '酒精温热感：描述相符与共同来源代理并存',
             'bitternes': '苦味：组层稳定不等于酯类直接致苦',
             'clove': '丁香：较高入选频率不能弥补预测失效',
             'acetic': '醋酸感：统计排序与化学直觉不同',
             'metallic': '金属味：弱预测与负系数不能支持去味干预'}
    cases = pd.concat([data[data.target.eq(t)].sort_values('rank') for t in targets], ignore_index=True)
    assert len(cases) == 15 and cases.groupby('target').size().eq(3).all()
    out = ROOT/'结果/A题/02_化合物风味分析/分层案例_v1'
    if (out/'运行记录.json').exists():
        raise FileExistsError('案例版本已完成，不覆盖')
    out.mkdir(parents=True, exist_ok=True)
    write_csv(cases, out/'五类正反案例原始证据.csv')
    lookup = cases.set_index(['target', 'feature'])
    a = lookup.loc[('alcohol', 'ethanol..v.v.')]
    b = lookup.loc[('bitternes', 'ethyl_octanoate')]
    c = lookup.loc[('clove', 'linalool')]
    d = lookup.loc[('acetic', 'lactic_acid.mg.L.')]
    e = lookup.loc[('metallic', 'ethyl_isovalerate')]
    texts = {
        'alcohol': f'酒精温热感相对中位数的MAE降低{a.q1_relative_mae_reduction:.2%}，两轮平均R²为{a.q1_r2:.3f}。乙醇入选频率为{a.frequency_1000:.3f}，方向一致性为{a.sign_consistency_1000:.3f}，10个外折置换损失均为正，其作者表风味描述与温热感相符。乙醛仍按实际模型排在首位，不能为符合直觉将乙醇移至首位。合理结论是模型利用了发酵相关信息；不能由乙醛排名推导添加乙醛会增强酒精感。',
        'bitternes': f'苦味目标预测MAE相对中位数降低{b.q1_relative_mae_reduction:.2%}。辛酸乙酯和癸酸乙酯入选频率分别为0.846和0.726，所在两成员描述组至少一项入选的频率为0.934。该现象与相关变量间信息替代相容，但不能单独证明替代机制；组频率本就不低于成员频率。两物质的作者表主要为果香描述，因此保留风格或共同发酵过程的代理解释，不能写成酯类直接产生苦味。',
        'clove': f'丁香目标的MAE相对中位数增加{-c.q1_relative_mae_reduction:.2%}。尽管芳樟醇入选频率达到{c.frequency_1000:.3f}，且局部置换损失为正，目标预测仍未超过简单基线，三条候选均按既定规则列为探索性。较高的选择频率可能只是一个弱模型反复利用某种信息。保守对照退回中位数，也只能称减少损失，不能称已识别可靠丁香机制。',
        'acetic': f'醋酸感的乳酸候选入选频率为{d.frequency_1000:.3f}，但目标MAE相对中位数仅改善{d.q1_relative_mae_reduction:.2%}。醋酸本身排第2，频率0.704，但正置换损失只覆盖4/10外折。需要同时保留真实排序、预测增益幅度和化学描述：乳酸的一般酸味不能等同于醋酸气味；可讨论共同发酵来源，不能将目标改名为总酸来消除矛盾。',
        'metallic': f'金属味目标MAE仅相对中位数改善{e.q1_relative_mae_reduction:.2%}，R²为{e.q1_r2:.3f}。异戊酸乙酯入选频率{e.frequency_1000:.3f}，达到本队预设的较充分统计证据规则，但这是一条启发式规则，不能把弱目标表述成高可信预测。其负系数仅为处理后坐标下的条件关联，不证明添加该物质能消除金属味。'
    }
    lines = ['# 第二问分层解释：五类正反案例', '',
             '2026-10-24。基于稳健_v2与1000次统一交付表整理，不重排Top-3。以下案例用于解释现象，不是另一个验证集，也未估计因果效应。优先选取论证用途不同的案例，完整150条仍见原交付表。', '',
             '## 1. 可直接用于正文的案例', '']
    for t in targets:
        rows = cases[cases.target.eq(t)]
        lines += ['### '+names[t], '', texts[t], '',
                  '| 原排名 | 化合物字段 | 入选频率 | 折外置换MAE增加 | 正损失外折占比 | 证据等级 |',
                  '|---:|---|---:|---:|---:|---|']
        for r in rows.itertuples():
            lines.append(f'| {r.rank} | {r.feature} | {r.frequency_1000:.3f} | {r.oof_permutation_mae_increase:.6f} | {r.oof_positive_fold_fraction:.1%} | {r.evidence_1000} |')
        lines += ['', '表名与说明放在论文正文；指标为既有结果，不将重复划分次数视为独立样本量。', '']
    lines += ['## 2. 统一论证顺序与交付边界', '',
              '每个目标按“预测是否优于基线→增益有多大→单体选择是否稳定→相关组是否提供共同信息→化学描述是否对应目标→还缺什么证据”展开。证据等级不是官方评级、显著性检验或因果概率。', '',
              '不能使用的表述：预测准确所以机制成立；组联合置换损失等于某单体贡献；负系数说明加料可去味；频率高所以无论预测好坏都是关键致因物。', '',
              '原始证据：[15条案例数据](../../结果/A题/02_化合物风味分析/分层案例_v1/五类正反案例原始证据.csv)。完整表：[150条统一候选](../../结果/A题/02_化合物风味分析/审查统一_v1/逐维Top3_当前统一交付.csv)。化学描述来源：[原作者补充数据](https://zenodo.org/records/10653704)，描述匹配并非本队独立化学实验。', '',
              '第三问只能将这些结果用于解释生成/迁移画像，不能把Top-3或系数符号直接转换成加料配方或物理缺陷约束。']
    report = ROOT/'文档/02_第二问/A题_第二问五类正反案例与论文表述.md'
    report.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    model = ROOT/'结果/A题/01_感官评分/稳健_v2/感官预测模型.joblib'
    unit = ROOT/'结果/A题/00_审查修正/校准来源复审_v1/逐字段变换证据.csv'
    contract = {'model_version': '稳健_v2', 'model_path': model.relative_to(ROOT).as_posix(), 'model_sha256': sha256(model),
                'input_key': 'beer', 'input_semantics': '与附件1.csv相同的字段和已提供变换，不擅自用原始浓度替代',
                'output_scale': 'provided_standardized_Z', 'raw_score_0_6_verified': False,
                'primary_task_scope': '45个已监督香气/味觉；50个全部标签；另2个缺监督项',
                'grade_policy': '相对等级候选即使制作，也不覆盖原量表预测字段，不自动部署',
                'explanation_source': source.relative_to(ROOT).as_posix(), 'explanation_source_sha256': sha256(source),
                'chemical_scale_evidence': unit.relative_to(ROOT).as_posix(), 'chemical_scale_evidence_sha256': sha256(unit),
                'inverse_transform_rule': '37列仅正值配对证据，不自动推广到零/负值/新样本；32列例外必须保留',
                'q3_implementation_status': 'awaiting_user_confirmation_of_plan',
                'forbidden_conclusions': ['Top3直接作为因果控制律', 'Z画像当作已还原原始分', '缺失阈值视为约束通过', '模型高分等于实际酿造成功']}
    dump_json(out/'跨问接口状态.json', contract)
    dump_json(out/'运行记录.json', {'source_sha256': sha256(source), 'code_sha256': sha256(Path(__file__)),
                                   'targets': targets, 'candidate_rows': 15,
                                   'artifact_sha256': {p.name: sha256(p) for p in out.iterdir() if p.is_file()}})
    print('已生成5类正反案例、15条原始证据与跨问接口状态。')


if __name__ == '__main__':
    main()
