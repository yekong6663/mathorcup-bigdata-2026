"""只读核查标签与别名；浓度、文本评论和感官数值标签严格分开。"""
from pathlib import Path
import sys,re,json,hashlib
import pandas as pd
from openpyxl import load_workbook
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,dump_json,write_csv


def main():
    out=ROOT/'结果/A题/01_感官评分/乙醛标签复核_v1';out.mkdir(exist_ok=True)
    raw=ROOT/'学习/A题原始数据核验/2026_v4原始品评/Raw sensory data anonymized.csv'
    r=pd.read_csv(raw,encoding='cp1252')
    pat=re.compile(r'acetaldehyde|ethanal|乙醛|green[ _-]?apple',re.I)
    hits=[];inventory=[];paths=[raw]
    for field in r:
        inventory.append(dict(source=raw.relative_to(ROOT).as_posix(),sheet='csv',field=field,kind='raw_panel_column'))
        if pat.search(field):hits.append(dict(source=raw.relative_to(ROOT).as_posix(),sheet='csv',cell='header',text=field))
    # 评论即便提及青苹果也不是0–6品评标签。
    if 'comments' in r:
        for i,v in r.comments.dropna().items():
            if pat.search(str(v)):hits.append(dict(source=raw.relative_to(ROOT).as_posix(),sheet='csv',cell=f'comments row {i+2}',text=str(v)))
    for name in ['赛题/A题/附件/8.xlsx','学习/A题原始数据核验/2024_原始补充数据.xlsx']:
        p=ROOT/name;paths.append(p);wb=load_workbook(p,read_only=True,data_only=True)
        for ws in wb:
            for row in ws.iter_rows():
                for cell in row:
                    if isinstance(cell.value,str) and pat.search(cell.value):
                        hits.append(dict(source=name,sheet=ws.title,cell=cell.coordinate,text=cell.value))
            inventory.append(dict(source=name,sheet=ws.title,field=f'{ws.max_row}x{ws.max_column}',kind='all_cells_scanned'))
        wb.close()
    for name in ['赛题/A题/附件/1.csv','赛题/A题/附件/4.csv']:
        p=ROOT/name;paths.append(p);frame=pd.read_csv(p,nrows=0)
        for field in frame:
            inventory.append(dict(source=name,sheet='csv',field=field,kind='chemical_input' if name.endswith('1.csv') else 'standardized_panel_target'))
            if pat.search(field):hits.append(dict(source=name,sheet='csv',cell='header',text=field))
    write_csv(pd.DataFrame(hits,columns=['source','sheet','cell','text']),out/'乙醛及别名逐项命中.csv')
    write_csv(pd.DataFrame(inventory),out/'检查范围与原始字段.csv')
    panel=pd.read_excel(ROOT/'赛题/A题/附件/8.xlsx',sheet_name='Sensory names')
    trained=panel[panel.dataset.eq('Trained panel')]
    trained_hits=trained.astype(str).apply(lambda col:col.str.contains(pat)).any(axis=1)
    assert not trained_hits.any(), '发现潜在感官字段，须人工审查，不再自动判缺失'
    assert not any(pat.search(c) for c in r.columns)
    proxy=panel[panel.R_name.eq('taste_apple')]
    assert proxy.dataset.eq('Ratebeer').all()
    write_csv(proxy,out/'不可直接替代的RateBeer字典行.csv')
    s7=pd.read_excel(ROOT/'学习/A题原始数据核验/2024_原始补充数据.xlsx',sheet_name='Supplementary File S7')
    write_csv(pd.DataFrame([dict(field=c,rows=len(s7),minimum=float(s7[c].min()),maximum=float(s7[c].max()),
        status='RateBeer_feature_not_calibrated_panel_score') for c in ['aroma_apple','taste_apple']]),out/'RateBeer苹果特征尺度核查.csv')
    beer=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).beer
    missing=pd.DataFrame({'beer':beer.repeat(2).to_numpy(),'target':['A_acetaldehyde_unmapped','F_acetaldehyde_unmapped']*len(beer),
        'prediction_0_6':float('nan'),'status':'abstain_no_observed_sensory_label','label_required':True})
    write_csv(missing,out/'两项乙醛缺项交付.csv')
    # 一行是一次待采集品评，不预填分数、品评者或实验日期。
    template=missing[['beer','target']].assign(taster_id='',session_id='',date='',observed_score_0_6='',sample_identity_verified='',source_evidence='')
    write_csv(template,out/'乙醛真实品评补采模板.csv')
    dump_json(out/'标签核查结论.json',dict(checked_date='2026-10-27',labels_recovered=False,raw_rows=len(r),
        raw_header_matches=0,trained_panel_dictionary_matches=0,all_cell_matches=len(hits),
        remote_record='https://zenodo.org/records/23624915',
        remote_md5_observed='a8f911d8c0061e096abf3b087678e164',local_raw_md5=hashlib.md5(raw.read_bytes()).hexdigest(),
        conclusion='在所核查原始评分及品评字典中没有乙醛两项监督；命中浓度、相关矩阵或描述不构成标签。',
        label_generation_policy='abstain_not_zero_not_concentration_proxy',
        rejected_proxy='RateBeer aroma_apple/taste_apple: different_raters_construct_scale_and_no_paired_0_6_calibration',
        no_global_claim='不推断所有外部来源都不存在；当前不能识别两项感官响应。',
        inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}))
    print(f'标签检查完成：原始评分字段无命中，训练品评字典无命中；其他位置命中{len(hits)}项，已保存逐条证据。')


if __name__=='__main__':main()
