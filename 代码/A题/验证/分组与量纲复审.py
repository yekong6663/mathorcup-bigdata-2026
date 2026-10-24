"""复用既有折外预测补齐逐风格基线比较及输入单位状态。"""
from pathlib import Path
import json
import os
import sys
ROOT=Path(__file__).resolve().parents[3]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'代码/.conda/cache/matplotlib'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from 数据处理.准备数据 import write_csv,dump_json,sha256
from 可视化.论文样式 import configure,save_figure,BLUE,ORANGE
import matplotlib.pyplot as plt


def main():
    q1=ROOT/'结果/A题/01_感官评分/稳健_v2'
    q2=ROOT/'结果/A题/02_化合物风味分析/关联_v1'
    out=ROOT/'结果/A题/01_感官评分/质量深化_v1'
    if (out/'运行记录.json').exists():raise FileExistsError('已完成版本不得覆盖')
    out.mkdir(parents=True,exist_ok=True)
    sources=[q1/'各模型折外预测宽表.csv',q1/'逐维验证.csv',q2/'节点身份与化学来源.csv',
             ROOT/'赛题/A题/附件/1.csv',ROOT/'赛题/A题/附件/4.csv']
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in sources}
    truth=pd.read_csv(sources[-1],dtype={'beer':str}).set_index('beer')
    raw=pd.read_csv(sources[-2],dtype={'beer':str}).set_index('beer')
    wide=pd.read_csv(sources[0],dtype={'beer':str})
    metrics=pd.read_csv(sources[1])
    scopes={'A_F_30':metrics.loc[metrics.primary_scope,'target'].tolist(),
            'Aroma_Taste_45':metrics.loc[metrics.category.isin(['Aroma','Taste']),'target'].tolist(),
            'all_50':metrics.target.tolist()}
    records=[]
    for repeat in sorted(wide.repeat.unique()):
        pred={m:wide[wide.model.eq(m)&wide.repeat.eq(repeat)].set_index('beer').loc[truth.index] for m in ['selected','median']}
        assert all(v.index.is_unique and len(v)==250 for v in pred.values())
        for scope,targets in scopes.items():
            errors={m:np.abs(pred[m][targets].to_numpy()-truth[targets].to_numpy()).mean(axis=1) for m in pred}
            for i,beer in enumerate(truth.index):
                records.append({'beer':beer,'style':truth.loc[beer,'tasting_category_fine'],'repeat':int(repeat),'scope':scope,
                                'selected_mae':errors['selected'][i],'median_mae':errors['median'][i],
                                'mae_difference':errors['selected'][i]-errors['median'][i]})
    sample=pd.DataFrame(records)
    write_csv(sample,out/'逐样本配对误差.csv')
    by_repeat=sample.groupby(['scope','style','repeat'],as_index=False).agg(n=('beer','size'),selected_mae=('selected_mae','mean'),median_mae=('median_mae','mean'),mae_difference=('mae_difference','mean'))
    write_csv(by_repeat,out/'逐风格逐轮误差.csv')
    by_beer=sample.groupby(['scope','style','beer'],as_index=False)[['selected_mae','median_mae','mae_difference']].mean()
    style=by_beer.groupby(['scope','style'],as_index=False).agg(n_beers=('beer','size'),selected_mae=('selected_mae','mean'),median_mae=('median_mae','mean'),mae_difference=('mae_difference','mean'))
    style['relative_mae_reduction']=1-style.selected_mae/style.median_mae
    style['small_group']=style.n_beers.lt(10)
    write_csv(style,out/'逐风格基线比较.csv')
    checks={}
    for scope,targets in scopes.items():
        rows=style[style.scope.eq(scope)]
        assert rows.n_beers.sum()==250
        for metric,column in [('mae','selected_mae'),('baseline_median_mae','median_mae')]:
            difference=abs(float(np.average(rows[column],weights=rows.n_beers))-float(metrics.set_index('target').loc[targets,metric].mean()))
            assert difference<1e-12
            checks[f'{scope}_{column}_recomposition_error']=difference
    metadata=pd.read_csv(sources[2]).set_index('feature')
    unit_rows=[]
    for feature,row in metadata.iterrows():
        values=raw[feature]
        unit_rows.append({'feature':feature,'unit_in_metadata':row.unit,'observed_min':values.min(),'observed_max':values.max(),
                          'negative_cells':int(values.lt(0).sum()),'missing_cells':int(values.isna().sum()),
                          'physical_scale_verified':False,
                          'status':'数值含负值；需核对变换或校准，不能按浓度直读' if values.lt(0).any() else '无负值不代表已核实物理尺度',
                          'required_evidence':'逐字段原始测量、变换公式/底数及单位；不可仅凭名称自动求逆'})
    units=pd.DataFrame(unit_rows)
    write_csv(units,out/'化学输入量纲状态.csv')
    # 按成对平均误差的零线展示结果，轮次点只表示重复划分变化。
    configure()
    selected=style[style.scope.eq('Aroma_Taste_45')].sort_values('mae_difference')
    fig,ax=plt.subplots(figsize=(9,8),layout='constrained')
    ax.barh(range(len(selected)),selected.mae_difference,height=.55,color=np.where(selected.mae_difference.lt(0),BLUE,ORANGE),alpha=.8)
    for repeat,marker in [(1,'o'),(2,'x')]:
        r=by_repeat[by_repeat.scope.eq('Aroma_Taste_45')&by_repeat.repeat.eq(repeat)].set_index('style').loc[selected['style']]
        ax.scatter(r.mae_difference,np.arange(len(selected)),s=24,color='#283340',marker=marker,label=f'第{repeat}轮划分',zorder=3)
    ax.set_yticks(range(len(selected)),[f'{r.style}  (n={r.n_beers})' for r in selected.itertuples()],fontsize=9)
    ax.axvline(0,color='#46525E',linewidth=.9)
    ax.set_xlabel('稳健流程MAE − 中位数MAE（附件标准化尺度）')
    ax.grid(axis='x');ax.legend(loc='lower right')
    save_figure(fig,out/'图表','逐风格配对误差')
    summary={'styles':len(selected),'improved_styles_45':int(selected.mae_difference.lt(0).sum()),
             'worse_styles_45':selected.loc[selected.mae_difference.ge(0),'style'].tolist(),
             'small_styles_n_lt_10':int(selected.small_group.sum()),'negative_input_columns':int(units.negative_cells.gt(0).sum()),
             'n_independent_beers':250,'rounds':2,'checks':checks}
    dump_json(out/'运行记录.json',{'summary':summary,'source_hashes':hashes,'code_sha256':sha256(Path(__file__)),
                                 'artifacts':{p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file()}})
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
