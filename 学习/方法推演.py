"""Small constructed examples to check specific modeling concepts, not paper reproduction."""
from pathlib import Path
from itertools import product
from math import radians, sin, cos, sqrt, atan2, isclose, inf
import json

results=[]
def record(name,observed,conclusion):
    results.append(dict(name=name,observed=observed,conclusion=conclusion))

# 1. Top-down allocation conserves the group total, including the all-zero case.
def allocate(total,history,alpha=1):
    denominator=sum(history)+alpha*len(history)
    return [total*(v+alpha)/denominator for v in history]
a=allocate(100,[3,1],alpha=0);b=allocate(100,[0,0])
assert a==[75,25] and isclose(sum(b),100)
record('分层总量守恒',{'normal':a,'zero_history':b},'占比归一化；零历史需平滑或先验回退。')

# 2. Monthly inventory snapshots are not quantities present simultaneously.
snapshots=[6,4];capacity=6
assert all(s<=capacity for s in snapshots) and sum(snapshots)>capacity
record('容量时点',{'snapshots':snapshots,'capacity':capacity,'sum':sum(snapshots)},'逐时点可行，不应把跨月存量相加判断瞬时占用；均值仍不保证峰值。')

# 3. Enumerate assignments; allow multiple categories at one warehouse.
sizes=[4,3,2];caps=[6,5];rents=[5,8];feasible=[]
for assignment in product(range(2),repeat=3):
    loads=[sum(v for v,j in zip(sizes,assignment) if j==w) for w in range(2)]
    if all(l<=c for l,c in zip(loads,caps)):
        fixed=sum(rents[j] for j in set(assignment))
        per_category=sum(rents[j] for j in assignment)
        feasible.append((fixed,assignment,loads,per_category))
best=min(feasible)
assert best[0]==13 and best[3]>best[0]
record('固定仓租及分配约束',{'best_fixed_cost':best[0],'assignment':best[1],'loads':best[2],'incorrect_per_category_cost':best[3]},'一品一仓允许同仓多品类；按仓启用收费，不按品类重复收固定租金。')

# 4. Check the provenance condition, not a claimed model performance score.
folds=[{0,1},{2,3},{4,5}];universe=set(range(6));provenance={}
for validation in folds:
    trained=universe-validation
    for sample in validation:provenance[sample]=trained.copy()
assert all(sample not in trained for sample,trained in provenance.items())
meta_training_ids=universe.copy();evaluation_ids=universe.copy()
assert not meta_training_ids.isdisjoint(evaluation_ids)
record('OOF与元模型评估',{'base_predictions_exclude_own_label':True,'meta_training_overlap_with_evaluation':sorted(meta_training_ids&evaluation_ids)},'基模型OOF满足来源隔离，元模型在同一批标签上训练和评分仍非独立验证。')

# 5. Weighted least-squares isotonic projection via pool-adjacent-violators.
def pava(values,weights):
    blocks=[]
    for value,weight in zip(values,weights):
        assert weight>0
        blocks.append([value*weight,weight,1])
        while len(blocks)>1 and blocks[-2][0]/blocks[-2][1]>blocks[-1][0]/blocks[-1][1]:
            right=blocks.pop();left=blocks.pop()
            blocks.append([left[i]+right[i] for i in range(3)])
    return [s/w for s,w,n in blocks for _ in range(n)]
iso=pava([2,1,4],[1,1,1]);weighted=pava([2,1,4],[3,1,1])
assert iso==[1.5,1.5,4] and weighted==[1.75,1.75,4]
record('保序回归',{'equal_weights':iso,'unequal_weights':weighted},'相邻违序块合并为加权均值，保留原横轴对应关系；不是排序。')

# 6. Future orders cannot affect the current online decision information set.
orders=[{'id':'arrived','arrival':0},{'id':'future','arrival':5}]
visible=[o['id'] for o in orders if o['arrival']<=3]
assert visible==['arrived']
earliest,latest,duration,now,travel=4,5,2,3,3
start=max(earliest,now+travel)
assert start>latest
record('在线可见性与可服务时间窗',{'visible_at_3':visible,'earliest_feasible_start':start,'latest_start':latest},'未到达订单不可见；即使当前空闲，行程后超过最晚开始时刻也不能接单。')

# 7. Random crop-level splitting can share an original image between sets.
random_train={'image_A:crop1','image_B:crop1'};random_valid={'image_A:crop2'}
parents=lambda group:{x.split(':')[0] for x in group}
overlap=parents(random_train)&parents(random_valid)
group_train={'image_A:crop1','image_A:crop2'};group_valid={'image_B:crop1'}
assert overlap=={'image_A'} and not(parents(group_train)&parents(group_valid))
record('裁剪样本分组',{'bad_split_shared_originals':sorted(overlap),'grouped_split_shared_originals':[]},'先划分原图组再裁剪，防止共享原图/背景造成验证污染。')

# 8. Circular directions and time-warping metrics preserve different meanings.
direction_distance=min(abs(359-1),360-abs(359-1))
def haversine(lat1,lon1,lat2,lon2):
    p,q=radians(lat1),radians(lat2);dl=radians(lon2-lon1)
    a=sin((q-p)/2)**2+cos(p)*cos(q)*sin(dl/2)**2
    return 6371*2*atan2(sqrt(a),sqrt(max(0,1-a)))
km=haversine(0,0,0,1)
def dtw(a,b):
    mat=[[inf]*(len(b)+1) for _ in range(len(a)+1)];mat[0][0]=0
    for i,x in enumerate(a,1):
        for j,y in enumerate(b,1):mat[i][j]=abs(x-y)+min(mat[i-1][j],mat[i][j-1],mat[i-1][j-1])
    return mat[-1][-1]
actual=[0,1,1,2];predicted=[0,0,1,2]
time_aligned_mae=sum(abs(a-b) for a,b in zip(actual,predicted))/len(actual)
assert direction_distance==2 and 111<km<112 and dtw(actual,predicted)==0 and time_aligned_mae>0
record('周期及轨迹指标',{'circular_degrees':direction_distance,'equator_1_degree_km':km,'dtw':dtw(actual,predicted),'same_time_mae':time_aligned_mae},'周期变量需周期距离；DTW为零仍可能有同一时刻位置误差。')

report={'scope':'8个自造小例的性质检查；非原论文复现，不报告竞赛分数','passed':len(results),'results':results}
Path(__file__).with_name('方法推演结果.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'passed':len(results),'scope':report['scope']},ensure_ascii=False))
