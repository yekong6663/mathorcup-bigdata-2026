"""给当前150个展示画像目标附加留出证据；不校正预测值。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT, write_csv, dump_json, sha256


def main():
    cfg = json.loads((ROOT/'代码/A题/配置/第三问画像误差分解.json').read_text(encoding='utf8'))
    out = ROOT/cfg['output_dir']
    assert json.loads((out/'独立核验.json').read_text(encoding='utf8'))['status']=='passed'
    fullpath=ROOT/cfg['generation_dir']/'修正后原量表感官画像.csv'
    full=pd.read_csv(fullpath).query("run == 'full'")
    fold=pd.read_csv(out/'逐折逐目标分解.csv').query("method == 'gated_segment'")
    repeat=pd.read_csv(out/'按轮去重加权分解.csv').query("method == 'gated_segment'")
    fs=pd.read_csv(out/'逐折画像误差.csv')
    rows=[]
    for row in full.itertuples(index=False):
        p=fold[fold['style'].eq(row.style)&fold.target.eq(row.target)]
        r=repeat[repeat['style'].eq(row.style)&repeat.target.eq(row.target)]
        assert len(p)==6 and len(r)==2
        rows.append(dict(style=row.style,target=row.target,full_predicted_mean=row.predicted_mean,
            full_predicted_q10=row.predicted_q10,full_predicted_q90=row.predicted_q90,
            real_unique_beers=int(r.n_valid.iloc[0]),fold_valid_min=int(p.n_valid.min()),fold_valid_max=int(p.n_valid.max()),
            fold_mean_absolute_portrait_gap=float(abs(p.total_portrait_gap).mean()),
            fold_max_absolute_portrait_gap=float(abs(p.total_portrait_gap).max()),
            fold_mean_absolute_predictor_bias=float(abs(p.heldout_predictor_bias).mean()),
            fold_mean_absolute_generation_prediction_gap=float(abs(p.generation_prediction_gap).mean()),
            repeat1_signed_portrait_gap=float(r[r.repeat.eq('r1')].total_portrait_gap.iloc[0]),
            repeat2_signed_portrait_gap=float(r[r.repeat.eq('r2')].total_portrait_gap.iloc[0]),
            repeat1_signed_predictor_bias=float(r[r.repeat.eq('r1')].heldout_predictor_bias.iloc[0]),
            repeat2_signed_predictor_bias=float(r[r.repeat.eq('r2')].heldout_predictor_bias.iloc[0]),
            measured_generated_sample=False,quantiles_are_confidence_interval=False,bias_correction_applied=False))
    use=pd.DataFrame(rows)
    assert len(use)==150 and not use.duplicated(['style','target']).any()
    # Evidence join preserves every current full-display prediction, not just selected targets.
    joined=use.merge(full,on=['style','target'],validate='one_to_one')
    for a,b in [('full_predicted_mean','predicted_mean'),('full_predicted_q10','predicted_q10'),('full_predicted_q90','predicted_q90')]:
        np.testing.assert_array_equal(joined[a],joined[b])
    write_csv(use,out/'150项当前画像及留出使用依据.csv')
    all50=fs[fs.scope.eq('all50')]
    grouped=all50.groupby(['style','method'],as_index=False).agg(
        fold_mean_portrait_mae=('total_portrait_gap_mae','mean'),
        fold_mean_predictor_bias_mae=('heldout_predictor_bias_mae','mean'),
        fold_mean_generation_prediction_gap_mae=('generation_prediction_gap_mae','mean'),
        fold_mean_label_reference_mae=('label_reference_gap_mae','mean'),
        fold_mean_cancellation=('mean_cancellation','mean'))
    write_csv(grouped,out/'逐风格六折描述汇总.csv')
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10.5,
        'axes.linewidth':.8,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,
        'svg.fonttype':'none','svg.hashsalt':'portrait-error-v1'})
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),dpi=150)
    xx=np.arange(3); ss=cfg['styles']; w=.25
    current=grouped[grouped.method.eq('gated_segment')].set_index('style').loc[ss]
    empirical=grouped[grouped.method.eq('empirical_training_predictions')].set_index('style').loc[ss]
    for off,values,label,color in [(-w,current.fold_mean_portrait_mae,'生成预测画像','#377EBA'),
        (0,empirical.fold_mean_portrait_mae,'训练酒预测均值','#D85B55'),
        (w,current.fold_mean_label_reference_mae,'训练酒真实均值','#42966B')]:
        axes[0].bar(xx+off,values,w,label=label,color=color)
    axes[0].set_ylabel('逐折画像均值绝对差（分）')
    axes[1].bar(xx-.16,current.fold_mean_generation_prediction_gap_mae,.32,color='#377EBA',label='生成—留出预测差')
    axes[1].bar(xx+.16,current.fold_mean_predictor_bias_mae,.32,color='#D85B55',label='真实留出预测偏差')
    axes[1].set_ylabel('分解项绝对值均值（分）')
    for ax in axes:
        ax.set_xticks(xx,ss);ax.grid(axis='y',linewidth=.6,color='#E5E7EB');ax.set_axisbelow(True)
        ax.legend(loc='upper left',frameon=False,fontsize=9)
        ax.set_ylim(0,.42)
    fig.tight_layout(pad=1.5,w_pad=2)
    d=out/'图像';d.mkdir(exist_ok=True)
    fig.savefig(d/'画像误差对照.png',dpi=320,bbox_inches='tight',facecolor='white')
    svg=d/'画像误差对照.svg'
    fig.savefig(svg,bbox_inches='tight',metadata={'Date':None},facecolor='white')
    svg.write_text('\n'.join(s.rstrip() for s in svg.read_text(encoding='utf8').splitlines())+'\n',encoding='utf8')
    plt.close(fig)
    dump_json(out/'画像证据附注核验.json',dict(status='passed',code_sha256=sha256(Path(__file__)),
        source_portrait_sha256=sha256(fullpath),joined_targets=150,predicted_values_unchanged=True,
        all_fold_results_included=True,absolute_components_are_not_additive=True,embedded_title=False,
        artifacts={p.relative_to(out).as_posix():sha256(p) for p in [out/'150项当前画像及留出使用依据.csv',
            out/'逐风格六折描述汇总.csv',d/'画像误差对照.png',svg]}))
    print(grouped.to_string(index=False))


if __name__=='__main__':
    main()
