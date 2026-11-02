"""给旧/新候选分别建立证据账本，化学依据不反向修改统计排名。"""
from pathlib import Path
from types import SimpleNamespace
import sys,json
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,write_csv,dump_json,sha256
from 验证.汇总第二问 import chemical_note


def main():
    out=ROOT/'结果/A题/02_化合物风味分析/稳定筛选修正_v1'
    cfgp=ROOT/'代码/A题/配置/第二问化学证据补充.json';cfg=json.loads(cfgp.read_text(encoding='utf8'))
    source={r['id']:r for r in cfg['primary_sources']};over={(r['target'],r['feature']):r for r in cfg['pair_annotations']}
    oldpath=ROOT/'结果/A题/02_化合物风味分析/因果证据补强_v2/第二问Top3_含因果证据边界.csv'
    old=pd.read_csv(oldpath);new=pd.read_csv(out/'三方案Top3及来源.csv');new=new[new.method.eq('bag_frequency')].copy()
    rows=[]
    for cohort,df in [('historical_150',old),('bag_frequency_150',new)]:
        for r in df.to_dict('records'):
            key=(r['target'],r['feature']);historical=cohort=='historical_150'
            r.update(reference_direction=r.get('reference_direction','positive' if r.get('conditional_sign_balance',0)>0 else 'negative'),
                style_sign_reversal=r.get('style_sign_reversal',False),style_association_attenuation=r.get('style_association_attenuation',False),statistical_evidence=r.get('statistical_evidence','未沿用旧候选分级'))
            status,reason,caution=chemical_note(SimpleNamespace(**r))
            if historical:assert status==r['chemical_support'],(key,status,r['chemical_support'])
            revised=status;compatible=status=='风味描述词相符（非机理验证）';extra='';url='';note=reason
            # sweet气味词不能直接证明口腔甜味；化学类别或共同原料不能证明该感官目标。
            if r['target']=='sweetness' and compatible and r['feature'] not in ['glycerol','ethanol..v.v.']:
                revised='甜香描述_口腔甜味跨模态待核实';compatible=False;note='sweet气味描述不是口腔甜味效应；未经鼻夹/基质控制试验不升格。'
            if key in over:
                item=over[key];revised=item['revised_level'];note=item['note'];extra=item['source_id'];url=source[extra]['url']
                # 新增上下文不把旧无直接描述候选变成已证明关系。
            freq=r.get('frequency_1000') if historical else r['outer_selection_frequency']
            stable=bool(freq>=.6)
            usage='描述相符的统计候选（非加料规则）' if compatible else '稳定统计候选（目标机理未核实）' if stable else '探索性统计候选（不作机理解释）'
            text=str(r.get('reported_flavor',''))
            descriptor=bool(pd.notna(r.get('reported_flavor')) and text.strip())
            rows.append(dict(cohort=cohort,target=r['target'],rank=r['rank'],feature=r['feature'],name=r['graph_label'],
                reference_top3_frequency=freq,frequency_scope='single_fit_1000' if historical else 'nested_selector_200',stable_by_060=stable,
                original_level=status,revised_level=revised,has_compound_description=descriptor,target_descriptor_compatible=compatible,
                additional_source_id=extra,additional_source_url=url,evidence_note=note,source_descriptor=r.get('reported_flavor',''),
                original_source_location=f'Supplementary Table S1 row {r.get("evidence_row")}',
                source_origin=r.get('origin',''),recommended_wording=usage,
                intervention_effect_identified=False,coefficient_direction_is_causal=False,
                background_sensitivity=r.get('diagnosis','新候选未沿用旧150条调整诊断'),
                missing_evidence_action='需要匹配基质、浓度、目标感官的实验或原始研究；无证据不升级' if not compatible else '描述一致仍需浓度/阈值与基质核验'))
    ledger=pd.DataFrame(rows);write_csv(ledger,out/'旧新候选逐条化学证据账本.csv')
    historical=ledger[ledger.cohort.eq('historical_150')];fresh=ledger[ledger.cohort.eq('bag_frequency_150')]
    revised=old.merge(historical.drop(columns=['rank','name','reference_top3_frequency','frequency_scope']),on=['target','feature'],validate='one_to_one')
    write_csv(revised,out/'旧150条修订对照_不改排名.csv')
    final=new.merge(fresh.drop(columns=['rank','name','reference_top3_frequency','frequency_scope']),on=['target','feature'],validate='one_to_one')
    decision=json.loads((out/'预设验收.json').read_text(encoding='utf8'))
    final['selector_acceptance_passed']=decision['passed'];final['output_status']='current_statistical_top3' if decision['passed'] else 'comparison_only_not_promoted'
    write_csv(final,out/'稳定Top3_统计与化学双证据.csv')
    write_csv(pd.DataFrame(cfg['primary_sources']),out/'新增原始研究来源表.csv')
    counts=ledger.groupby(['cohort','original_level','revised_level']).size().rename('count').reset_index();write_csv(counts,out/'化学证据分层计数.csv')
    dump_json(out/'证据修订核验.json',dict(passed=True,old_candidates=len(historical),new_candidates=len(fresh),
        old_unsupported_exactly_91=int((historical.original_level=='未获得该目标的直接描述支持').sum()),
        old_descriptor_compatible=int(historical.target_descriptor_compatible.sum()),new_descriptor_compatible=int(fresh.target_descriptor_compatible.sum()),
        old_rows_with_external_context=int(historical.additional_source_id.ne('').sum()),
        newly_proven_individual_causal_relations=0,all_91_direct_gaps_closed=False,
        evidence_never_used_to_change_statistical_rank=True,inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in [cfgp,oldpath,Path(__file__)]}))
    print(counts.to_string(index=False),flush=True)


if __name__=='__main__':main()
