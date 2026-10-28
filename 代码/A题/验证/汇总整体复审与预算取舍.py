"""汇总本轮已核验结果及可复用的题意核查清单；不修改主方案。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, sha256, write_csv, dump_json


def main():
    base = ROOT / '结果/A题/03_生成迁移'
    out = base / '可达性与酒款复审_v1'
    a = json.loads((out/'独立核验.json').read_text(encoding='utf8'))
    bdir = base / '固定预算放宽对照_v1'
    b = json.loads((bdir/'独立核验与取舍.json').read_text(encoding='utf8'))
    assert a['status'] == b['status'] == 'passed'
    assert a['excluded_box_ball'] == 16 and a['excluded_ball_only'] == 8
    assert not b['effect_gate_passed'] and b['original_budget_pass'] == 0
    frozen = []
    for p in [ROOT/'结果/A题/00_审查修正/前两问建模定稿基线_20261028.json',
              base/'竞争风格收益预算_v1/当前迁移交付.json']:
        obj = json.loads(p.read_text(encoding='utf8'))
        for path, h in obj['artifacts'].items():
            assert sha256(ROOT/path) == h, path
            frozen.append(dict(path=path, sha256=h, unchanged=True))
    write_csv(pd.DataFrame(frozen), out/'固定版本复核.csv')
    audit = [
        ('Q1','1.csv输入、真实0—6监督与缺失流程','已交付但有缺项','冻结模型及OOF产物保持；两乙醛无真实标签','保留NA，取得同量表标签后方可闭合'),
        ('Q1','连续评分和整数等级','分开交付，能力有限','高等级识别仍弱，舍入等级不是多数投票','保留逐等级结果，不以均值误差代替等级准确'),
        ('Q1','缺失机制与验证身份','内部验证完成','增强仅覆盖预设缺失机制，不能代表新酒厂','固定基线，未来独立批次确认'),
        ('Q2','2.csv共表达图并结合1.csv','已交付，口径差异已披露','题面Pearson与附件既有Spearman口径须明确','保留孤立点及实际矩阵身份'),
        ('Q2','逐维Top3及稳定性','交付完成，名单不稳定','1000次重采样Jaccard约0.191','参考名单、频率核心、替补分别交付'),
        ('Q2','化学合理性','证据不齐','描述证据不等于因果，直接支持缺口保留','统计、描述、阈值和干预分层'),
        ('Q3生成','风格条件合理谱','统计交付完整，物理未证明','2100条带外修正谱及多指标核验','结构改善不泛化为逐列或完整化学合理'),
        ('Q3画像','同谱感官画像','交付完整，精度有限','冻结PLS10；Kriek未胜真实均值参照','画像及分位数标为模型预测'),
        ('Q3迁移','向Tripel风格迁移','统计接近成立，身份未证实','当前2/22分类胜出；本轮16/22局部上界排除','保留主方案，预算对照因身份门槛未过不采用'),
        ('Q3缺陷','缺陷化合物超阈项不恶化','未闭合','66/110条件、44未知，联合保证下界0','单列浓度/单位/阈值/基质/工艺与实测'),
        ('贯通','符号、尺度、模型及重复样本身份','已校对','Q1原量表增强Ridge，Q2旧Z尺度Ridge，Q3冻结PLS与设计面板','不得跨问混用系数或拼接最佳数字'),
        ('贯通','公式、代码、异常回退与版本','本轮数值核验通过','可达上界462条；新预算6600预测及7190证书区间','按协议回退并保持源谱/画像/账本一一对应'),
    ]
    frame = pd.DataFrame(audit, columns=['题目','原题或流程要求','状态','依据','后续条件'])
    write_csv(frame, out/'三问题意与执行链核查.csv')
    table = pd.DataFrame([
        dict(variant='当前主候选', cost=b['baseline_cost_mean'], score=b['baseline_tripel_score_mean'],
             tripel_units=b['baseline_tripel_units'], latent_reduction=b['baseline_distance_reduction_mean']),
        dict(variant='预算1.5倍对照', cost=b['cost_mean'], score=b['tripel_score_mean'],
             tripel_units=b['tripel_units'], latent_reduction=b['distance_reduction_mean'])])
    write_csv(table, out/'预算取舍绘图数据.csv')
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,
        'axes.unicode_minus':False,'svg.fonttype':'none','svg.hashsalt':'reachability-v1'})
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.3), dpi=150, gridspec_kw={'width_ratios':[1,1.2]})
    ax = axes[0]
    ax.plot(table.cost, table.score, color='#D3A32A', linewidth=1.5, zorder=1)
    for i, color in enumerate(['#377EBA','#D85B55']):
        r = table.iloc[i]
        ax.scatter(r.cost, r.score, s=85, color=color, edgecolor='white', linewidth=.8, zorder=2)
        offset = (10,-25) if i==0 else (-112,10)
        ax.annotate(f'{r.variant}\n判为Tripel：{r.tripel_units}/22', (r.cost,r.score),
            xytext=offset,textcoords='offset points',fontsize=9)
    ax.set_xlabel('平均均方扰动成本'); ax.set_ylabel('Tripel平均判别分数')
    ax.set_xlim(table.cost.min()*.78,table.cost.max()*1.15)
    ax.set_ylim(.04,.165);ax.grid(color='#E5E7EB',linewidth=.6);ax.set_axisbelow(True)
    ax = axes[1]
    d = pd.read_csv(out/'22单元可达性.csv',dtype={'beer':str})
    beers = sorted(d.beer.unique(),key=int)
    for run_prefix, marker, off in [('r1','o',-.12),('r2','s',.12)]:
        for k, beer in enumerate(beers):
            rr = d[d.beer.eq(beer)&d.run.str.startswith(run_prefix)].iloc[0]
            ax.scatter(rr.tightest_margin_upper,k+off,s=35,marker=marker,
                color='#D85B55' if rr.excluded_in_box_ball else '#42966B',edgecolor='white',linewidth=.4)
    ax.axvline(0,color='#377EBA',linewidth=1,linestyle='--')
    ax.set_yticks(range(11),beers);ax.set_ylabel('源酒编号');ax.set_xlabel('原预算与局部盒内的判别余量上界')
    ax.invert_yaxis();ax.grid(axis='x',color='#E5E7EB',linewidth=.6);ax.set_axisbelow(True)
    fig.tight_layout(pad=1.3,w_pad=2.5)
    fig.savefig(out/'预算取舍图.png',dpi=320,bbox_inches='tight',facecolor='white')
    p=out/'预算取舍图.svg';fig.savefig(p,bbox_inches='tight',facecolor='white',metadata={'Date':None})
    p.write_text('\n'.join(s.rstrip() for s in p.read_text(encoding='utf8').splitlines())+'\n',encoding='utf8');plt.close(fig)
    paths=[out/n for n in ['固定版本复核.csv','三问题意与执行链核查.csv','预算取舍绘图数据.csv','预算取舍图.png','预算取舍图.svg']]
    dump_json(out/'整体复审汇总核验.json',dict(status='passed',q1_q2_frozen_files=11,
        current_primary_artifacts=9,primary_replaced=False,budget_comparison_effect_gate=False,
        embedded_figure_title=False,code_sha256=sha256(Path(__file__)),
        artifacts={p.name:sha256(p) for p in paths}))
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
