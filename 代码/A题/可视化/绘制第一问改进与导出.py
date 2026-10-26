"""从已核验折外结果绘图和交付；图名留在正文中。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,write_csv,dump_json,sha256
from 可视化.论文样式 import configure,save_figure,COLORS
import matplotlib.pyplot as plt


def main():
    out=ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1'
    assert json.loads((out/'独立核验.json').read_text(encoding='utf8'))['passed']
    a=np.load(out/'折外预测.npz');ix=pd.read_csv(out/'折外索引.csv',dtype={'beer':str})
    sub=ix[ix.model.eq('selected')&ix.scenario.eq('clean')];ids=sub.index;nt=len(a['targets'])
    long=pd.DataFrame({'repeat':np.repeat(sub.repeat.to_numpy(),nt),'fold':np.repeat(sub.fold.to_numpy(),nt),
        'beer':np.repeat(sub.beer.to_numpy(),nt),'target':np.tile(a['targets'],len(sub)),
        'observed_raw_mean_0_6':a['truth'][ids].ravel(),'prediction_0_6':a['prediction'][ids].ravel(),
        'rounded_mean_grade_0_6':np.floor(a['prediction'][ids]+.5).astype(int).ravel(),
        'decision_grade_0_6':a['decision'][ids].ravel(),'status':'outer_oof_exploratory'})
    # 非主评价5维不使用未评估的公共阈值。
    mask=~long.target.isin(a['targets'][a['primary']]);long.loc[mask,'decision_grade_0_6']=long.loc[mask,'rounded_mean_grade_0_6']
    gaps=[]
    for r in sub.itertuples():
        for target in ['A_acetaldehyde_unmapped','F_acetaldehyde_unmapped']:
            gaps.append(dict(repeat=r.repeat,fold=r.fold,beer=r.beer,target=target,status='abstain_no_observed_sensory_label'))
    write_csv(pd.concat([long,pd.DataFrame(gaps)],ignore_index=True),out/'附件样本改进折外预测长表.csv')
    s=pd.read_csv(out/'场景汇总.csv').set_index(['scenario','model']);g=pd.read_csv(out/'逐等级指标.csv')
    configure();fig,axes=plt.subplots(1,2,figsize=(7.6,3.3),layout='constrained')
    labels=['干净输入','低值 q=0.10','低值 q=0.20'];xs=np.arange(3)
    for model,color,marker,label in [('baseline',COLORS['warning'],'s','冻结PLS'),('selected',COLORS['primary'],'o','改进选择流程'),('median',COLORS['baseline'],'^','训练中位数')]:
        yy=[s.loc[(sc,model),'mae'] for sc in ['clean','low10','low20']]
        axes[0].plot(xs,yy,color=color,marker=marker,lw=1.5,label=label)
    axes[0].set(xticks=xs,xticklabels=labels,ylabel='45维原量表 MAE / 分',ylim=(.43,.55));axes[0].grid(axis='y');axes[0].legend(fontsize=7,loc='upper left')
    for i,(model,color,label) in enumerate([('baseline',COLORS['warning'],'冻结PLS'),('selected',COLORS['primary'],'改进选择流程')]):
        z=g[g.model.eq(model)&g.grade.ge(4)].sort_values('grade');bars=axes[1].bar(np.arange(3)+(i-.5)*.34,z.recall*100,width=.34,color=color,label=label)
        axes[1].bar_label(bars,fmt='%.1f',padding=2,fontsize=8)
    axes[1].set(xticks=np.arange(3),xticklabels=['4级','5级','6级'],ylabel='逐等级精确命中率 / %',ylim=(0,32));axes[1].grid(axis='y')
    save_figure(fig,out/'图像','缺失鲁棒性与高等级改善')
    for p in (out/'图像').glob('*.svg'):p.write_text('\n'.join(s.rstrip() for s in p.read_text(encoding='utf8').splitlines())+'\n',encoding='utf8',newline='\n')
    dump_json(out/'交付与图件记录.json',dict(oof_rows=len(long)+len(gaps),missing_label_rows=len(gaps),
        figures_have_no_embedded_titles=True,source_prediction_sha256=sha256(out/'折外预测.npz'),
        outputs={p.relative_to(out).as_posix():sha256(p) for p in [out/'附件样本改进折外预测长表.csv',*(out/'图像').glob('*')]}))


if __name__=='__main__':main()
