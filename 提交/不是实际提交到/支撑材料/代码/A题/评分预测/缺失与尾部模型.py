"""训练折内混合缺失增强与有序决策；原评分模型保持冻结。"""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from 评分预测.基线流程 import make_model

BASE = dict(family='pls', components=10, indicator=True, clip_quantiles=[.01,.99])
SCENARIOS = ['clean','low10','low20','random20','block20']
NAMES = ['baseline','aug_pls','aug_ridge100','aug_ridge1000','blend_pls']


def rules(X):
    z=SimpleImputer(strategy='median',keep_empty_features=True).fit_transform(X)
    c=np.nan_to_num(np.corrcoef(z,rowvar=False),nan=0.)
    np.fill_diagonal(c,0.)
    anchor=np.abs(c).sum(axis=0).argmax()
    order=np.argsort(-np.abs(c[anchor]),kind='stable')
    order=np.r_[anchor,order[order!=anchor]]
    return {'q10':np.nanquantile(X,.1,axis=0),'q20':np.nanquantile(X,.2,axis=0),
            'block':order[:int(np.ceil(.2*X.shape[1]))]}


def scenarios(X, rule, seed):
    out={'clean':X.copy()}
    for name,key in [('low10','q10'),('low20','q20')]:
        a=X.copy();a[np.isfinite(a)&(a<=rule[key])]=np.nan;out[name]=a
    a=X.copy();rng=np.random.default_rng(seed);pool=np.flatnonzero(np.isfinite(a))
    a.flat[rng.choice(pool,round(.2*len(pool)),replace=False)]=np.nan;out['random20']=a
    a=X.copy();a[:,rule['block']]=np.nan;out['block20']=a
    return out


class AugmentedModels:
    def fit(self,X,Y,seed):
        self.rule=rules(X)
        self.base=make_model(BASE).fit(X,Y)
        self.imputer=SimpleImputer(strategy='median',keep_empty_features=True).fit(X)
        vals=self.imputer.transform(X)
        self.lo,self.hi=np.quantile(vals,[.01,.99],axis=0)
        self.scaler=StandardScaler().fit(np.clip(vals,self.lo,self.hi))
        aug=np.concatenate(list(scenarios(X,self.rule,seed).values()))
        yy=np.tile(Y,(len(SCENARIOS),1));a=self.features(aug)
        self.pls=PLSRegression(n_components=10,scale=False,max_iter=1000,tol=1e-7).fit(a,yy)
        # 增强样本不是独立观测；alpha乘增强倍数使惩罚对应原酒款总权重。
        self.r100=Ridge(alpha=100*len(SCENARIOS)).fit(a,yy)
        self.r1000=Ridge(alpha=1000*len(SCENARIOS)).fit(a,yy)
        return self

    def features(self,X):
        z=self.scaler.transform(np.clip(self.imputer.transform(X),self.lo,self.hi))
        return np.c_[z,np.isnan(X).astype(float)]

    def predict_all(self,X):
        a=self.features(X);b=np.clip(self.base.predict(X),0,6)
        p=np.clip(self.pls.predict(a),0,6)
        return {'baseline':b,'aug_pls':p,'aug_ridge100':np.clip(self.r100.predict(a),0,6),
                'aug_ridge1000':np.clip(self.r1000.predict(a),0,6),'blend_pls':(b+p)/2}


def grade(P):return np.floor(np.clip(P,0,6)+.5).astype(int)


def grade_metrics(T,G):
    tail=T>=4;predhigh=G>=4
    return dict(accuracy=float((T==G).mean()),tail_exact=float((T[tail]==G[tail]).mean()) if tail.any() else 0.,
                high_precision=float(tail[predhigh].mean()) if predhigh.any() else 0.,
                high_recall=float(predhigh[tail].mean()) if tail.any() else 0.)


def ordinal_thresholds(P,T,weight,step=.05):
    """七段有序动态规划：可有空等级，保留其可审计阈值；不调用外层标签。"""
    bins=int(round(6/step))+1;b=np.minimum((np.clip(P,0,6)/step).astype(int),bins-1)
    counts=np.zeros((bins,7));np.add.at(counts,(b.ravel(),T.ravel()),1)
    weights=np.array([1,1,1,1,weight,weight,weight])
    cost=np.array([(counts*weights*(np.arange(7)!=k)).sum(axis=1) for k in range(7)])
    prefix=np.c_[np.zeros(7),cost.cumsum(axis=1)]
    dp=np.full((7,bins+1),np.inf);back=np.zeros((7,bins+1),int);dp[0]=prefix[0]
    for k in range(1,7):
        for end in range(bins+1):
            candidates=dp[k-1,:end+1]-prefix[k,:end+1]+prefix[k,end]
            start=int(np.argmin(candidates));dp[k,end]=candidates[start];back[k,end]=start
    edges=[];end=bins
    for k in range(6,0,-1):end=int(back[k,end]);edges.append(end*step)
    return np.array(edges[::-1])


def decide(P,edges):return np.searchsorted(edges,np.clip(P,0,6),side='right')


def fit_nested(X,Y,primary,cfg,seed):
    n=len(X);inner={m:{s:np.full_like(Y,np.nan) for s in SCENARIOS} for m in NAMES}
    parts=[]
    for fold,(tr,va) in enumerate(KFold(cfg['inner_folds'],shuffle=True,random_state=seed).split(X),1):
        models=AugmentedModels().fit(X[tr],Y[tr],seed+fold)
        parts.append({'train':tr.tolist(),'valid':va.tolist()})
        for s,xx in scenarios(X[va],models.rule,seed+100+fold).items():
            for m,p in models.predict_all(xx).items():inner[m][s][va]=p
    losses={m:{s:float(np.abs(p[:,primary]-Y[:,primary]).mean()) for s,p in sc.items()} for m,sc in inner.items()}
    eligible=[m for m in NAMES if losses[m]['clean']<=losses['baseline']['clean']+cfg['inner_clean_mae_tolerance']]
    selected=min(eligible,key=lambda m:np.mean(list(losses[m].values())))
    # 等级映射只用内层折外预测；整体性能约束对应原PLS的四舍五入。
    P=inner[selected]['clean'][:,primary];T=grade(Y[:,primary]);base=grade_metrics(T,grade(inner['baseline']['clean'][:,primary]))
    edges=np.arange(.5,6,1.);chosen='rounding';cal=[]
    round_metrics=grade_metrics(T,grade(P));best=round_metrics['tail_exact']
    for w in cfg['ordinal_tail_weights']:
        e=ordinal_thresholds(P,T,w,cfg['ordinal_grid_step']);scores=grade_metrics(T,decide(P,e))
        eligible=(scores['accuracy']>=base['accuracy']-cfg['ordinal_inner_accuracy_tolerance'] and scores['high_precision']>=base['high_precision']-cfg['ordinal_inner_precision_tolerance'])
        cal.append({'weight':w,'thresholds':e.tolist(),'eligible':eligible,**scores})
        if eligible and scores['tail_exact']>best:
            best=scores['tail_exact'];edges=e;chosen=f'ordinal_weight_{w}'
    model=AugmentedModels().fit(X,Y,seed+1000)
    return model,selected,edges,dict(losses=losses,selected=selected,ordinal_choice=chosen,
        ordinal_trials=cal,thresholds=edges.tolist(),inner_parts=parts)
