"""只读官方附件，复核新候选的条件账本并导出去重补测任务；不虚构测值。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv,git_head


def main():
    base=ROOT/'结果/A题/03_生成迁移';out=base/'物理未知识别界_v2'
    if out.exists():raise FileExistsError(out)
    xp=ROOT/'赛题/A题/附件/1.csv';bp=ROOT/'赛题/A题/附件/8.xlsx'
    lp=base/'连续Ridge约束_v2/逐源物理不变量修订账本.csv'
    cp=base/'双耦合与固定面板_v1/候选与响应.npz';tp=base/'双耦合与固定面板_v1/逐源对照.csv'
    paths=[Path(__file__),xp,bp,lp,cp,tp,ROOT/'赛题/A题/附件/数据说明.txt',
        ROOT/'赛题/A题/2026年MathorCup大数据挑战赛-赛道A初赛.pdf']
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    x=pd.read_csv(xp,dtype={'beer':str}).set_index('beer')
    cal=pd.read_excel(bp,sheet_name='Calibrated chemical dataset',dtype={'beer':str}).set_index('beer')
    th=pd.read_excel(bp,sheet_name='Sensory thresholds').set_index('field_name_R')
    ledger=pd.read_csv(lp,dtype={'beer':str}).query("scope=='heldout'")
    candidates=pd.read_csv(tp,dtype={'beer':str}).query("variant=='fixed_six_panel'")
    z=np.load(cp);fs=z['features'].tolist()
    assert len(ledger)==110 and len(candidates)==22
    rows=[]
    for r in ledger.itertuples():
        c=candidates[candidates.run.eq(r.run)&candidates.beer.eq(r.beer)].iloc[0]
        has_field=isinstance(r.field,str) and r.field in fs
        preserved=bool(z['spectra'][int(c.row),fs.index(r.field)]==z['origins'][int(c.row),fs.index(r.field)]) if has_field else False
        assert not r.conditional_nonworsening or (r.source_mapping_verified and preserved)
        rows.append(dict(run=r.run,beer=r.beer,defect=r.defect,field=r.field,
            observed_attachment_value=r.observed_attachment_value,calibrated_source_concentration=r.calibrated_source_concentration,
            source_mapping_verified=r.source_mapping_verified,new_candidate_coordinate_preserved=preserved,
            conditional_nonworsening=bool(r.conditional_nonworsening and preserved),
            new_observed_concentration_available=False,new_candidate_measured=False,
            threshold_matrix_experimentally_verified=False,physical_complete=False,original_reason=r.reason))
    frame=pd.DataFrame(rows);unknown=frame[~frame.conditional_nonworsening]
    assert frame.conditional_nonworsening.sum()==66 and len(unknown)==44
    assert unknown.groupby('defect').size().to_dict()=={'X4vg':18,'diacetyl':4,'stale_hops':22}
    assert not frame.groupby(['run','beer']).conditional_nonworsening.all().any()
    todo=[]
    for (beer,defect),part in unknown.groupby(['beer','defect']):
        r=part.iloc[0];unit='';threshold='';field=r['field']
        if isinstance(field,str) and field in th.index:
            unit=str(th.loc[field,'unit']);threshold=str(th.loc[field,'threshold_median'])
        if defect=='X4vg':
            assert cal.loc[beer,'X4VG']==0 and np.isfinite(x.loc[beer,'X4VG'])
            need='核实零编码规则、该基质LOD/LOQ及与阈值关系；最终候选定量与基质适用证据'
        elif defect=='diacetyl':
            assert beer in ['119','28'] and pd.isna(x.loc[beer,'X2.3.butanedione'])
            need='补源酒双乙酰实测；核对单位口径；最终候选定量与共同阈值适用证据'
        else:
            assert defect=='stale_hops' and 'stale_hops' not in cal.columns and 'stale_hops' not in th.index
            need='建立陈旧酒花的化学指标/组合映射及感知阈值；源酒和最终候选检测/盲评'
        todo.append(dict(beer=beer,defect=defect,field=field,repeated_evaluation_items=len(part),
            raw_source_value=r.observed_attachment_value,calibrated_table_value=r.calibrated_source_concentration,
            reference_metadata_unit=unit,reference_metadata_threshold=threshold,
            required_evidence=need,source_evidence_file='附件8.xlsx/Calibrated chemical dataset',
            source_excel_row=int(cal.index.get_loc(beer))+2,review_status='pending_external_evidence',
            source_repeat_measurements_not_required_for_each_cv_fold=True,
            final_candidate_must_be_defined_before_candidate_measurement=True))
    assert len(todo)==22
    # 下列均为无量纲合成反例，绝不写入观测值、标签或候选浓度。
    E=lambda ratio:max(ratio-1,0)
    examples=[dict(defect='X4vg',is_synthetic_counterexample=True,not_observed_data=True,
        safe_world={'source_ratio':.5,'candidate_ratio':.5,'LOD_over_threshold':2.},
        worsening_world={'source_ratio':.5,'candidate_ratio':1.5,'LOD_over_threshold':2.},
        explanation='只假设两者未检出但无已核实共同LOD时，两种世界均可能；不声称LOD实际等于例值'),
        dict(defect='diacetyl',is_synthetic_counterexample=True,not_observed_data=True,
        safe_world={'missing_source_ratio':2.,'unmeasured_candidate_ratio':1.5},
        worsening_world={'missing_source_ratio':.5,'unmeasured_candidate_ratio':1.5},
        explanation='源观测缺失时校准表零和填补值不能排除这两类源浓度关系'),
        dict(defect='stale_hops',is_synthetic_counterexample=True,not_observed_data=True,
        safe_world={'latent_source_exceedance':0.,'latent_candidate_exceedance':0.},
        worsening_world={'latent_source_exceedance':0.,'latent_candidate_exceedance':1.},
        explanation='未给出候选物理指标与阈值映射，观测数据不限制候选该潜在超阈量；不是新定义一个已知单体')]
    assert E(.5)==0 and E(1.5)>.0 and E(1.5)<=E(2.)
    out.mkdir(parents=True)
    write_csv(frame,out/'新面板候选110项条件复核.csv');write_csv(unknown,out/'44项未知保持.csv')
    write_csv(pd.DataFrame(todo),out/'22项去重证据补齐任务.csv')
    dump_json(out/'不可识别反例_明确非观测.json',examples)
    result=dict(passed=True,git_baseline=git_head(),inputs=hashes,
        conditional_items=66,unknown_items=44,unique_beer_defect_tasks=22,
        five_defect_joint_min=0,five_defect_joint_max=22,
        physical_unknowns_resolved_by_new_data=0,new_candidate_measurement=False,
        finite_model_panel_pass_does_not_close_physical_evidence=True,
        statement='现有材料无法识别44项真实非恶化状态；反例与补测任务不能冒充新证据。')
    assert hashes=={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    result['artifacts']={p.name:sha256(p) for p in out.iterdir() if p.is_file()}
    dump_json(out/'核验与识别界.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['inputs','artifacts']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
