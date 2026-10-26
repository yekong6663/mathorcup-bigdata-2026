"""读取核验后结果，导出可读候选及无内嵌标题的论文图。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,write_csv,dump_json,sha256
from 可视化.论文样式 import configure,save_figure,COLORS,plt


def main():
    cfg=json.loads((ROOT/'代码/A题/配置/第三问延续创新.json').read_text(encoding='utf8'))
    out=ROOT/cfg['output_dir'];figdir=out/'图表';delivery=out/'候选交付'
    assert json.loads((out/'独立核验.json').read_text(encoding='utf8'))['passed']
    assert json.loads((out/'等代价核验.json').read_text(encoding='utf8'))['passed']
    d=pd.read_csv(out/'选择明细.csv',dtype={'source_beer':str})
    equal=pd.read_csv(out/'等代价逐源对照.csv',dtype={'source_beer':str})
    arr=np.load(out/'等代价谱与预测.npz');allarr=np.load(out/'候选谱与预测.npz')
    missing=d[d.method.eq('qp_sensory')][['run','source_beer','cost_weight','source_missing_features']]
    equal=equal.merge(missing,on=['run','source_beer','cost_weight'],validate='one_to_one')
    diagnostics=[]
    for (scope,w),g in equal.groupby(['scope','cost_weight']):
        for label,sub in [('all_sources',g),('no_missing_source',g[g.source_missing_features.eq(0)])]:
            diagnostics.append(dict(scope=scope,cost_weight=w,source_group=label,n=len(sub),
                                    baseline_reduction=sub.baseline_distance_reduction.mean(),new_reduction=sub.distance_reduction.mean(),
                                    gain=sub.distance_reduction_gain.mean(),positive_gains=int((sub.distance_reduction_gain>1e-10).sum()),
                                    all_five_prediction_pass=bool(sub.five_prediction_pass.all())))
    write_csv(pd.DataFrame(diagnostics),out/'按源谱完整性敏感性.csv')
    delivery.mkdir(exist_ok=True)
    full=equal[equal.scope.eq('full_display')&equal.cost_weight.eq(1)].sort_values('source_beer')
    row=full.row.to_numpy(int)
    for name,values,columns in [('11款等代价迁移建模坐标谱',arr['spectra'][row],allarr['features']),
                               ('11款等代价迁移原量表预测',arr['predictions'][row],allarr['targets'])]:
        frame=pd.DataFrame(values,columns=columns);frame.insert(0,'beer',full.source_beer.to_numpy())
        write_csv(frame,delivery/f'{name}.csv')
    meta=full.copy();meta['physical_feasibility_verified']=False;meta['use']='statistical_candidate_not_brewing_recipe'
    write_csv(meta,delivery/'11款等代价候选状态.csv')
    targets=allarr['targets'].tolist();pred_changes=[]
    basearr=np.load(ROOT/cfg['baseline_dir']/'迁移谱与画像.npz')
    for method,g in d[d.scope.eq('heldout')&d.cost_weight.eq(1)].groupby('method'):
        diff=allarr['prediction_deltas'][g.selected_row.to_numpy(int)]
        for t in cfg['predicted_defects']:
            v=diff[:,targets.index(t)]
            pred_changes.append(dict(method=method,target=t,mean_change=v.mean(),max_change=v.max(),increase_count=int((v>1e-7).sum())))
    # 回缩点的起点预测由同源 QP 记录恢复，不重训。
    held=equal[equal.scope.eq('heldout')&equal.cost_weight.eq(1)]
    for t in cfg['predicted_defects']:
        k=targets.index(t);v=[]
        for q in held.itertuples():
            origin=allarr['predictions'][q.qp_row,k]-allarr['prediction_deltas'][q.qp_row,k]
            v.append(arr['predictions'][q.row,k]-origin)
        pred_changes.append(dict(method='qp_equal_cost',target=t,mean_change=np.mean(v),max_change=np.max(v),increase_count=int((np.array(v)>1e-7).sum())))
    write_csv(pd.DataFrame(pred_changes),out/'五项预测缺陷变化.csv')
    configure()
    main=d[d.scope.eq('heldout')&d.cost_weight.eq(1)]
    groups=[main[main.method.eq(m)] for m in ['locked_path','adaptive_cap']]
    qp=main[main.method.eq('qp_sensory')]
    labels=['原九字段锁定','超阈自适应','感官约束·等代价','感官约束·完整步幅']
    reduction=[g.distance_reduction.mean()*100 for g in groups]+[held.distance_reduction.mean()*100,qp.distance_reduction.mean()*100]
    costs=[g.C.mean() for g in groups]+[held.C.mean(),qp.C.mean()]
    passes=[int(g.five_prediction_pass.sum()) for g in groups]+[int(held.five_prediction_pass.sum()),int(qp.five_prediction_pass.sum())]
    colors=[COLORS['warning'],COLORS['primary'],COLORS['secondary'],COLORS['accent']]
    fig,axes=plt.subplots(1,3,figsize=(10.2,3.3),sharey=True,gridspec_kw={'width_ratios':[1.25,1.1,1]})
    y=np.arange(4)
    for ax,values,xlabel,fmt,lim in zip(axes,[reduction,costs,passes],
        ['平均潜空间目标距离下降（%）','平均标准化扰动代价','五项预测不升通过数 / 22'],['.2f','.4f','d'],[112,.22,27]):
        ax.barh(y,values,color=colors,height=.52)
        for yy,value in zip(y,values): ax.text(value+lim*.018,yy,format(value,fmt),va='center',fontsize=9)
        ax.set_xlim(0,lim);ax.set_xlabel(xlabel);ax.grid(axis='x',alpha=.6)
        ax.set_yticks(y,labels);ax.tick_params(axis='y',length=0)
    axes[0].invert_yaxis();axes[2].set_xticks([0,11,22]);fig.tight_layout(w_pad=2.2)
    save_figure(fig,figdir,'延续方案目标代价与预测约束对照')
    by=held.groupby('source_beer').agg(old=('baseline_distance_reduction','mean'),new=('distance_reduction','mean'),missing=('source_missing_features','max')).sort_values('old')
    fig,ax=plt.subplots(figsize=(6.6,4.9));yy=np.arange(len(by))
    ax.hlines(yy,by.old*100,by.new*100,color=COLORS['baseline'],lw=1.2)
    ax.scatter(by.old*100,yy,color=COLORS['warning'],label='原九字段锁定',s=35,zorder=3)
    ax.scatter(by.new*100,yy,color=COLORS['secondary'],label='感官约束·等代价',s=40,zorder=4)
    ax.set_yticks(yy,[str(b)+('*' if r.missing else '') for b,r in by.iterrows()]);ax.set_ylabel('源啤酒编号')
    ax.set_xlabel('两轮平均潜空间目标距离下降（%）');ax.grid(axis='x',alpha=.6)
    ax.legend(loc='lower right');fig.tight_layout()
    save_figure(fig,figdir,'等代价逐源改善与负例')
    # Matplotlib 的 SVG 路径字符串含行末空格；规范化后再计算交付哈希。
    for svg in figdir.glob('*.svg'):
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf8').splitlines())+'\n',
                       encoding='utf8',newline='\n')
    dump_json(out/'图表与候选导出核验.json',dict(passed=True,full_candidates=len(full),unique_heldout_beers=len(by),
              no_embedded_titles=True,script_sha256=sha256(Path(__file__)),
              artifacts={p.relative_to(out).as_posix():sha256(p) for folder in [delivery,figdir] for p in folder.iterdir() if p.is_file()}))
    print(pd.DataFrame(diagnostics).to_string(index=False))


if __name__=='__main__':main()
