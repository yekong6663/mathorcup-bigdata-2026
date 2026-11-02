"""仅采用已通过留出门槛的最小收益预算，生成全量11款展示，不冒充留出。"""
from pathlib import Path
import sys,json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,write_csv,dump_json,git_head
from 生成迁移.竞争风格约束迁移 import BASE,case_geometry,solve,assess,NAMES


def full_state(fs,x):
    pack=joblib.load(BASE/'原量表与迁移_v1/折内模型/full.joblib');g=pack['generator']
    assert set(pack['train_beer'])==set(x.index) and len(pack['train_beer'])==250 and not pack['valid_beer']
    paths=[BASE/'连续Ridge约束_v2/模型'/f'full_{n}.joblib' for n in ['PLS10_constraint','Ridge1000_in_range','PLS8_diagnostic','ExtraTrees_diagnostic']]
    paths += [BASE/'跨结构局部约束_v1'/f'full_{n}.joblib' for n in ['PLS6','RandomForest']]
    models=[joblib.load(p) for p in paths]
    assert all(np.all(np.asarray(m['scaler'].n_samples_seen_)==250) for m in models)
    train=x.loc[pack['train_beer']];U=g['scaler'].transform(g['imputer'].transform(train[fs].to_numpy(float)))
    labels=train.tasting_category_fine.to_numpy();styles=sorted(set(labels));centers=np.array([U[labels==s].mean(axis=0) for s in styles])
    target=centers[styles.index('Tripel')];competitors=[s for s in styles if s!='Tripel'];other=centers[[styles.index(s) for s in competitors]]
    W=2*(target-other)/len(fs);b=(np.square(other).sum(axis=1)-target@target)/len(fs)
    fits=pd.read_csv(BASE/'最终11款统计交付_v1/全量酸硫代理参数.csv');G=[];offset=[]
    for f in fits.itertuples():
        js=[fs.index(s) for s in json.loads(f.members)];j=fs.index(f.aggregate)
        observed=train[f.aggregate].notna().to_numpy();q=U[:,js].sum(axis=1)/np.sqrt(len(js))
        beta=np.linalg.lstsq(np.column_stack([np.ones(observed.sum()),q[observed]]),U[observed,j],rcond=None)[0]
        np.testing.assert_allclose(beta,[f.intercept,f.slope],atol=1e-12,rtol=0)
        v=np.zeros(len(fs));v[j]=1;v[js]=-f.slope/np.sqrt(len(js));G.append(v);offset.append(f.intercept)
    return dict(pack=pack,g=g,models=models,W=W,b=b,competitors=competitors,centers=centers,styles=styles,
        G=np.array(G),offset=np.array(offset),system=joblib.load(BASE/'连续Ridge约束_v2/Ridge谱分解.joblib')['full']),paths


def main():
    cp=ROOT/'代码/A题/配置/第三问竞争风格收益预算.json';cfg=json.loads(cp.read_text(encoding='utf8'))
    parent=json.loads((ROOT/cfg['parent_config']).read_text(encoding='utf8'));cv=ROOT/cfg['output_dir']
    verdict=json.loads((cv/'独立核验与取舍.json').read_text(encoding='utf8'))
    assert verdict['status']=='passed' and verdict['eligible_for_full_display']
    eps=verdict['selected_epsilon'];assert eps==.01
    out=cv/'全量11款交付';assert not out.exists()
    prior=BASE/'最终11款统计交付_v1';arc=np.load(prior/'候选与全模型画像.npz');fs=arc['features'].tolist();ts=arc['targets'].tolist()
    ref=pd.read_csv(prior/'候选索引与数值验收.csv',dtype={'beer':str}).query("variant == 'fixed_six_panel'")
    xp=ROOT/'赛题/A题/附件/1.csv';x=pd.read_csv(xp,dtype={'beer':str}).set_index('beer')
    state,modelpaths=full_state(fs,x);state['dp']=[ts.index(t) for t in ['dms','X4vg','diacetyl','t2n','stale_hops']]
    ocp=ROOT/'代码/A题/配置/第三问原量表与迁移.json';oc=json.loads(ocp.read_text(encoding='utf8'))
    locks=[fs.index(f) for f in oc['defect_fields']+oc['frozen_derived_fields']]
    ledgerp=prior/'保守主候选/55项缺陷条件账本.csv';ledger=pd.read_csv(ledgerp,dtype={'beer':str})
    paths=[Path(__file__),cp,ROOT/cfg['parent_config'],cv/'独立核验与取舍.json',xp,ocp,ledgerp,
        prior/'候选与全模型画像.npz',prior/'候选索引与数值验收.csv',prior/'全量酸硫代理参数.csv',
        BASE/'原量表与迁移_v1/折内模型/full.joblib',BASE/'连续Ridge约束_v2/Ridge谱分解.joblib',
        ROOT/'代码/A题/生成迁移/竞争风格约束迁移.py']+modelpaths
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    rows=[];logs=[];trials=[];certs=[];spectra=[];origins=[];preds=[];p0s=[];physical=[]
    for r in ref.itertuples():
        x0=arc['origins'][r.row];old=arc['spectra'][r.row];geo=case_geometry(state,x0,old,locks,state['dp'])
        local=dict(parent,baseline_distance_slack=parent['baseline_distance_slack']+eps*geo['D0'])
        delta,log,solved=solve(state,geo,r.budget,local,'full',r.beer);logs.extend(log)
        chosen=old.copy();chosen_beta=0.;reason='retained_old'
        for beta in local['backtracking'] if solved else [0.]:
            u=geo['ub']+beta*(geo['u0']+delta-geo['ub'])
            c=state['g']['scaler'].inverse_transform(u[None])[0] if beta else old.copy();c[locks]=x0[locks]
            rec,_,_,_=assess(state,geo,c,x0,locks,r.budget,local)
            trials.append(dict(beer=r.beer,beta=beta,**rec))
            if rec['hard_pass']:
                if rec['geometric_gain']>cfg['numerical_preserve_gain']:chosen=c;chosen_beta=beta;reason='supported_geometric_improvement'
                break
        rec,fp,f0,leaves=assess(state,geo,chosen,x0,locks,r.budget,local);assert rec['hard_pass']
        row=len(rows);rows.append(dict(row=row,beer=r.beer,run='full',scope='full_training_display_not_heldout',
            old_row=int(r.row),epsilon=eps,solver_completed=solved,selected_beta=chosen_beta,selection_reason=reason,**rec))
        spectra.append(chosen);origins.append(x0);preds.append(fp);p0s.append(f0);certs.extend(dict(row=row,**l) for l in leaves)
        for item in ledger[ledger.beer.eq(r.beer)].to_dict('records'):
            field=item['field'];same=bool(chosen[fs.index(field)]==x0[fs.index(field)]) if field in fs else False
            item.update(row=row,candidate_version='competitive_centroid_epsilon001',coordinate_preserved=same,
                conditional_nonworsening=bool(item['source_mapping_verified'] and same),candidate_measured=False,physical_complete=False)
            physical.append(item)
        print(r.beer,'全量竞争候选完成',round(rec['geometric_gain'],6),flush=True)
    assert len(rows)==11 and len(physical)==55 and all(sha256(ROOT/p)==h for p,h in hashes.items())
    out.mkdir(parents=True);tab=pd.DataFrame(rows)
    for n,v in [('候选索引与数值验收',rows),('求解日志',logs),('回溯记录',trials),('连续证书',certs),('55项缺陷条件账本',physical)]:
        write_csv(pd.DataFrame(v),out/f'{n}.csv')
    np.savez_compressed(out/'候选与全模型画像.npz',features=fs,targets=ts,models=NAMES,spectra=spectra,origins=origins,
        raw_predictions=preds,origin_predictions=p0s)
    for n,values,columns in [('11款化合物谱',spectra,fs),('11款50维预测画像',np.clip(np.array(preds)[:,0,:],0,6),ts)]:
        frame=pd.DataFrame(values,columns=columns);frame.insert(0,'beer',tab.beer.to_numpy());frame.insert(1,'scope','full_training_display')
        write_csv(frame,out/f'{n}.csv')
    link=tab[['row','beer','scope','epsilon']].copy();link['csv_data_row_zero_based']=link.row;link['portrait_model']='full_PLS10'
    write_csv(link,out/'谱与画像对应索引.csv')
    dump_json(out/'导出记录.json',dict(status='pending_independent_verification',epsilon=eps,source_beers=11,
        training_beers=250,heldout_beers=0,input_sha256=hashes,git_baseline=git_head(),physical_evidence_added=False,
        artifacts={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
