"""同硬约束下，固定1/3个百分点距离收益代价的竞争风格迁移。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT,sha256,write_csv,dump_json,git_head
from 生成迁移.竞争风格约束迁移 import read_problem,load_run,case_geometry,solve,assess,NAMES

CP=ROOT/'代码/A题/配置/第三问竞争风格收益预算.json'


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    cfg=json.loads(CP.read_text(encoding='utf8'));parent=json.loads((ROOT/cfg['parent_config']).read_text(encoding='utf8'))
    out=ROOT/cfg['output_dir'];assert not out.exists()
    original=ROOT/parent['output_dir']
    check=json.loads((original/'独立核验与取舍.json').read_text(encoding='utf8'));assert check['status']=='passed'
    manifest=json.loads((original/'求解记录.json').read_text(encoding='utf8'))
    hashes=manifest['input_sha256'].copy()
    for p in [CP,Path(__file__),original/'求解记录.json',original/'独立核验与取舍.json']:
        hashes[p.relative_to(ROOT).as_posix()]=sha256(p)
    assert all(sha256(ROOT/p)==h for p,h in hashes.items())
    arc,fs,ts,ref,x,locks=read_problem(parent)
    rows=[];logs=[];trials=[];spectra=[];origins=[];pred=[];p0=[];certs=[]
    for run,rr in ref.groupby('run'):
        state=load_run(run,x,fs);state['dp']=[ts.index(t) for t in ['dms','X4vg','diacetyl','t2n','stale_hops']]
        for r in rr.itertuples():
            x0=arc['origins'][r.row];old=arc['spectra'][r.row]
            geo=case_geometry(state,x0,old,locks,state['dp'])
            for eps in cfg['epsilons']:
                local=dict(parent,baseline_distance_slack=parent['baseline_distance_slack']+eps*geo['D0'])
                delta,log,solved=solve(state,geo,r.budget,local,run,r.beer)
                logs.extend(dict(epsilon=eps,**l) for l in log)
                chosen=old.copy();beta_chosen=0.;reason='solver_failed_retain_old' if not solved else 'no_supported_trial'
                for beta in local['backtracking'] if solved else [0.]:
                    u=geo['ub']+beta*(geo['u0']+delta-geo['ub'])
                    c=state['g']['scaler'].inverse_transform(u[None])[0] if beta else old.copy();c[locks]=x0[locks]
                    rec,_,_,_=assess(state,geo,c,x0,locks,r.budget,local)
                    trials.append(dict(run=run,beer=r.beer,epsilon=eps,beta=beta,**rec))
                    if rec['hard_pass']:
                        if rec['geometric_gain']<=cfg['numerical_preserve_gain']:
                            reason='numerically_small_gain_preserve_old'
                        else:
                            chosen=c;beta_chosen=beta;reason='supported_geometric_improvement'
                        break
                rec,fp,f0,leaves=assess(state,geo,chosen,x0,locks,r.budget,local)
                row=len(rows);rows.append(dict(row=row,run=run,beer=r.beer,epsilon=eps,old_row=int(r.row),
                    solver_completed=solved,selected_beta=beta_chosen,selection_reason=reason,
                    actual_distance_reduction_loss=(rec['D']-rec['old_D'])/rec['D0'],**rec))
                spectra.append(chosen);origins.append(x0);pred.append(fp);p0.append(f0)
                certs.extend(dict(row=row,**l) for l in leaves)
                print(run,r.beer,'eps',eps,'增益',round(rec['geometric_gain'],6),'状态',reason,flush=True)
    assert len(rows)==44 and all(sha256(ROOT/p)==h for p,h in hashes.items())
    out.mkdir(parents=True)
    for n,v in [('逐源结果',rows),('求解记录',logs),('回溯记录',trials),('连续证书',certs)]:write_csv(pd.DataFrame(v),out/f'{n}.csv')
    np.savez_compressed(out/'候选与画像.npz',spectra=spectra,origins=origins,raw_predictions=pred,
        origin_predictions=p0,features=fs,targets=ts,models=NAMES)
    dump_json(out/'求解记录.json',dict(status='frozen_before_diagnosis',config=cfg,parent_config=parent,
        input_sha256=hashes,git_baseline=git_head(),classifiers_used_in_solver=False,physical_evidence_added=False,
        artifacts={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
