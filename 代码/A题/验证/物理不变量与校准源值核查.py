"""逐源复核校准值；将阈值数值判定与任意固定阈值非恶化证明分开。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,write_csv,dump_json,sha256


def main():
    out=ROOT/(sys.argv[1] if len(sys.argv)>1 else '结果/A题/03_生成迁移/连续Ridge约束_v1');base=ROOT/'结果/A题/03_生成迁移/双模型约束_v1'
    rawp=ROOT/'赛题/A题/附件/8.xlsx';xp=ROOT/'赛题/A题/附件/1.csv'
    x=pd.read_csv(xp,dtype={'beer':str}).set_index('beer');raw=pd.read_excel(rawp,sheet_name='Calibrated chemical dataset',dtype={'beer':str}).set_index('beer')
    th=pd.read_excel(rawp,sheet_name='Sensory thresholds').set_index('field_name_R')
    cols={'dms':('DMS','log10'),'X4vg':('X4VG','log10'),'diacetyl':('X2.3.butanedione','identity'),'t2n':('X.E..2.nonenal','identity'),'stale_hops':('',None)}
    tab=pd.read_csv(out/'逐源对照.csv',dtype={'source_beer':str});tab=tab[tab.method.eq('continuous_ridge')]
    with np.load(out/'候选与预测.npz') as a:features=a['features'].tolist();spectra=a['spectra'];origins=a['origins']
    old=pd.read_csv(base/'逐源物理条件账本.csv',dtype={'source_beer':str}).set_index(['run','source_beer','defect'])
    diagnostics=[];pairs=[];rows=[];template=[]
    # 全样本检查会明确保留反例，不据局部相等宣称整列均已转换正确。
    for d,(f,transform) in cols.items():
        if not f:continue
        for beer in x.index:
            xv=x.loc[beer,f];rv=raw.loc[beer,f];pos=bool(pd.notna(xv) and pd.notna(rv) and rv>0)
            expected=np.log10(rv) if pos and transform=='log10' else rv
            err=abs(xv-expected) if pos else np.nan
            pairs.append(dict(beer=beer,feature=f,raw_calibrated=rv,attachment_value=xv,expected_mapping=transform,
                positive_pair=pos,mapping_error=err,pair_matches=bool(pos and err<=1e-8)))
        pp=pd.DataFrame(pairs);pp=pp[pp.feature.eq(f)]
        diagnostics.append(dict(feature=f,unit=th.loc[f,'unit'],mapping=transform,positive_pairs=int(pp.positive_pair.sum()),
            matching_pairs=int(pp.pair_matches.sum()),mismatching_positive_pairs=int((pp.positive_pair&~pp.pair_matches).sum()),
            max_error=pp.mapping_error.max(),all_column_mapping_verified=bool(pp.positive_pair.sum()==pp.pair_matches.sum())))
    for r in tab.itertuples():
        c=spectra[r.row];x0=origins[r.row]
        for d,(f,transform) in cols.items():
            prev=old.loc[(r.run,r.source_beer,d),'status'];status='information_insufficient';reason='感官复合目标未建立单一浓度映射';unit='';rv=xv=cv=np.nan;thresholds=[];same=False;verified=False
            if f:
                unit=th.loc[f,'unit'];xv=x.loc[r.source_beer,f];rv=raw.loc[r.source_beer,f];j=features.index(f)
                same=bool(abs(c[j]-x0[j])<=1e-10)
                expected=np.log10(rv) if pd.notna(rv) and rv>0 and transform=='log10' else rv
                verified=bool(pd.notna(xv) and pd.notna(rv) and rv>0 and abs(xv-expected)<=1e-8 and abs(x0[j]-xv)<=1e-8)
                if pd.isna(xv):reason='附件源字段缺失；校准表零值不能证明真实为零；不以训练中位数作实测源浓度'
                elif pd.isna(rv) or rv<=0:reason='校准源值为零或缺失；可能存在检出限/零编码，不能对真实浓度套恒等不变量'
                elif not verified:reason='本源点附件与校准源值映射不一致，拒绝全列自动转换'
                elif not same:reason='候选未保持源坐标，不能使用恒等证明'
                else:
                    cv=10**c[j] if transform=='log10' else c[j]
                    thresholds=[float(th.loc[f,k]) for k in ['threshold_mean','threshold_median'] if pd.notna(th.loc[f,k]) and th.loc[f,k]>0]
                    if thresholds:
                        # log逆变换浮点残差不冒充真实增量。
                        assert all(max(cv/t-1,0)<=max(rv/t-1,0)+1e-7 for t in thresholds)
                        status='conditional_numeric_threshold_nonworsening';reason='源值逐点核实、对应浓度保持；按附件两阈值情景复算'
                    else:
                        status='conditional_any_fixed_threshold_nonworsening';reason='候选浓度恒等于已核实源浓度；对任意共同固定正阈值超阈程度相同，不能推断低于阈值'
            conditional=status!='information_insufficient'
            rows.append(dict(run=r.run,scope=r.scope,beer=r.source_beer,defect=d,field=f,unit=unit,mapping=transform,
                previous_status=prev,new_status=status,observed_attachment_value=xv,calibrated_source_concentration=rv,
                candidate_concentration=cv,source_mapping_verified=verified,coordinate_preserved=same,
                numeric_threshold_count=len(thresholds),threshold_values=';'.join(str(v) for v in thresholds),
                conditional_nonworsening=conditional,below_threshold_verified=False,experimentally_validated=False,
                physical_complete=False,reason=reason,evidence_location=f'附件8.xlsx/Calibrated chemical dataset beer={r.source_beer}; Sensory thresholds field={f}' if f else '附件感官字段stale_hops，非单体浓度'))
            if not conditional:template.append(dict(beer=r.source_beer,defect=d,field=f,missing_evidence=reason,source_concentration=np.nan,candidate_concentration=np.nan,
                concentration_unit='',detection_limit=np.nan,quantification_limit=np.nan,threshold=np.nan,threshold_unit='',threshold_matrix='',measurement_method='',evidence_file='',review_status='pending_real_measurement_or_mapping'))
    frame=pd.DataFrame(rows);write_csv(frame,out/'逐源物理不变量修订账本.csv');write_csv(pd.DataFrame(pairs),out/'全样本四字段校准对照.csv');write_csv(pd.DataFrame(diagnostics),out/'四字段映射反例汇总.csv')
    write_csv(pd.DataFrame(template).drop_duplicates(['beer','defect']),out/'未闭合项补测模板_不含虚构观测.csv')
    count=frame.groupby(['scope','defect','previous_status','new_status']).size().rename('n').reset_index();write_csv(count,out/'物理证据状态变更汇总.csv')
    held=frame[frame.scope.eq('heldout')]
    dump_json(out/'物理核查记录.json',dict(heldout_units=len(held),conditionally_nonworsening=int(held.conditional_nonworsening.sum()),
        unknown=int((~held.conditional_nonworsening).sum()),physical_feasibility_verified=False,unknown_does_not_mean_worsening=True,
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in [Path(__file__),xp,rawp,base/'逐源物理条件账本.csv',out/'逐源对照.csv',out/'候选与预测.npz']},
        artifacts={name:sha256(out/name) for name in ['逐源物理不变量修订账本.csv','全样本四字段校准对照.csv','四字段映射反例汇总.csv','未闭合项补测模板_不含虚构观测.csv','物理证据状态变更汇总.csv']}))
    print(count.to_string(index=False),flush=True)


if __name__=='__main__':main()
