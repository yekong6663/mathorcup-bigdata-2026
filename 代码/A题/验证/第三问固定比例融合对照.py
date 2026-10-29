"""固定一半有界谱、一半条件边缘谱；按原训练划分作探索性留出对照。"""
from pathlib import Path
import json, sys, hashlib
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'代码/A题'))
from 生成迁移.首轮生成 import evaluate
from 生成迁移.有界生成对照 import common_correlation, support_scores

def cov(x):
    a=x-x.mean(axis=0)
    return a.T@a/(len(a)-1)

def main():
    assert Path(sys.prefix).resolve()==(ROOT/'代码/.conda/envs/mathorcup2026').resolve()
    base=ROOT/'结果/A题/03_生成迁移'
    folders={'bounded':base/'有界对照_v2', 'conditional':base/'条件边缘生成_v1',
             'current':base/'最小改动酸类对照_v1/带外修正交付'}
    for name,p in folders.items():
        if not p.is_dir():
            raise FileNotFoundError(f'{name}: {p}')
    idxnames={'bounded':'候选谱索引.csv','conditional':'候选谱索引.csv','current':'谱与画像对应索引.csv'}
    methods={'bounded':'bounded_quantile','conditional':'style_empirical_copula'}
    data={}; idx={}
    for name,p in folders.items():
        data[name]=np.load(p/'候选谱.npz')
        idx[name]=pd.read_csv(p/idxnames[name])
        if name in methods: idx[name]=idx[name][idx[name].method.eq(methods[name])]
    features=data['bounded']['features'].tolist()
    for z in data.values(): assert z['features'].tolist()==features
    projections=data['bounded']['projections']
    x=pd.read_csv(ROOT/'赛题/A题/附件/1.csv',dtype={'beer':str}).set_index('beer',verify_integrity=True)
    runs=sorted(set(idx['conditional'].run)-{'full'})
    assert len(runs)==6
    records=[]; selection=[]
    with threadpool_limits(limits=1):
      for ir,run in enumerate(runs):
        pack=joblib.load(base/'原量表与迁移_v1/折内模型'/f'{run}.joblib')
        assert not set(pack['train_beer'])&set(pack['valid_beer'])
        g=pack['generator']; valid=x.loc[pack['valid_beer']]
        for istyle,style in enumerate(['Tripel','Kriek','Lambic']):
          real=valid[valid.tasting_category_fine.eq(style)][features].to_numpy(float)
          V=g['scaler'].transform(g['imputer'].transform(real)); denom=np.linalg.norm(cov(V),'fro')
          assert len(real)>=2 and denom>0
          samples={}
          for name in folders:
            part=idx[name][idx[name].run.eq(run)&idx[name]['style'].eq(style)].sort_values('sample')
            assert len(part)==100
            samples[name]=data[name]['spectra'][part.row.to_numpy(int)]
          for rep in range(5):
            # Independent of held-out measurements and outcomes; whole rows preserve within-spectrum structure.
            rng=np.random.default_rng(2603529+100*ir+10*istyle+rep)
            a=rng.choice(100,50,replace=False); b=rng.choice(100,50,replace=False)
            selection.extend([dict(run=run,style=style,repeat=rep,source='bounded',sample=int(i)) for i in a])
            selection.extend([dict(run=run,style=style,repeat=rep,source='conditional',sample=int(i)) for i in b])
            mixture=np.vstack([samples['bounded'][a],samples['conditional'][b]])
            assert len(mixture)==100 and np.isfinite(mixture).all()
            for method,candidate in [('bounded',samples['bounded']),('conditional',samples['conditional']),
                                     ('current_gated',samples['current']),('mix_50_50_raw',mixture)]:
              u=g['scaler'].transform(candidate)
              m=evaluate(g,candidate,real,projections)
              common,n,undefined=common_correlation(u,V,g['u'])
              m.update(common_pair_spearman_mae=common,common_pair_count=n,
                covariance_relative_frobenius=float(np.linalg.norm(cov(u)-cov(V),'fro')/denom),
                calibrated_candidate_reject_rate=float((support_scores(pack['detector'],candidate)>pack['detector']['threshold']).mean()))
              records.append(dict(run=run,style=style,repeat=rep,method=method,**m))
        print(run+' 完成',flush=True)
    out=base/'固定比例融合对照_v1';out.mkdir(exist_ok=False)
    frame=pd.DataFrame(records); assert len(frame)==6*3*5*4
    frame.to_csv(out/'逐折逐重复指标.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(selection).to_csv(out/'融合抽样索引.csv',index=False,encoding='utf-8-sig')
    metrics=['projection_wasserstein','marginal_wasserstein','common_pair_spearman_mae','covariance_relative_frobenius','calibrated_candidate_reject_rate']
    fold=frame.groupby(['style','run','method'],as_index=False)[metrics].mean()
    fold.to_csv(out/'逐折均值.csv',index=False,encoding='utf-8-sig')
    summary=fold.groupby(['style','method'],as_index=False)[metrics].mean()
    summary.to_csv(out/'风格汇总.csv',index=False,encoding='utf-8-sig')
    paired=[]
    for style,g in fold.groupby('style'):
      test=g[g.method.eq('mix_50_50_raw')].set_index('run')
      for reference in ['bounded','conditional','current_gated']:
        ref=g[g.method.eq(reference)].set_index('run').loc[test.index]
        for metric in metrics:
          diff=test[metric]-ref[metric]
          paired.append(dict(style=style,reference=reference,metric=metric,mean_difference=diff.mean(),better_folds=int((diff<-1e-12).sum()),folds=len(diff)))
    pd.DataFrame(paired).to_csv(out/'配对比较.csv',index=False,encoding='utf-8-sig')
    files=[ROOT/'赛题/A题/附件/1.csv']+[p/f for name,p in folders.items() for f in ['候选谱.npz',idxnames[name]]]
    files += [base/'原量表与迁移_v1/折内模型'/f'{r}.joblib' for r in runs]
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    meta={'status':'exploratory','predefined_weight':0.5,'repetitions':5,'evaluation_units':'6 folds × 3 styles; repeated draws are not independent beers',
          'candidate':'whole-spectrum mixture without acid correction','full_model_not_retrained':True,'selection_using_heldout':False,
          'selection_bias_limit':'datasets and method choices previously developed on these folds; not an independent external test',
          'physical_validation':False,'inputs':{str(p.relative_to(ROOT)):sha(p) for p in files},'script_sha256':sha(Path(__file__))}
    (out/'实验记录.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(summary.to_string(index=False),flush=True)

if __name__=='__main__': main()
