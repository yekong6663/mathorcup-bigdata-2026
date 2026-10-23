"""12组可复跑的小例，核对公式与失败条件；非原论文真实数据复现。"""
from pathlib import Path
from itertools import product
from statistics import NormalDist
import json
import math

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'学习/11_扩展论文学习'
results = []
def record(paper, name, details):
    results.append({'论文':paper,'检查':name,'结果':details,'通过':True})

# 1 CF在正态极限应退化为标准正态分位数，强修正不保证单调。
def cf(z, skew=0., excess=0.):
    return z + skew*(z*z-1)/6 + excess*(z**3-3*z)/24 - skew**2*(2*z**3-5*z)/36
z = NormalDist().inv_cdf(.95)
assert cf(z) == z
correct, extra_one = 10+3*cf(z), 10+3*(1+cf(z))
assert abs(extra_one-correct-3) < 1e-12
assert cf(-.1,excess=12) > cf(.1,excess=12)
record('BD2020-A-02','CF正态极限、量纲与单调性',{'正确95%阈值':correct,'多加常数1的阈值':extra_one,
    '多出的流量单位':3,'强峰度修正出现分位交叉':[cf(-.1,excess=12),cf(.1,excess=12)]})

# 2 概率平均与阈值化后硬投票不同；平滑标签的BCE最小值不是0。
probs, threshold = [.74,.74,.99], .75
average_label = int(sum(probs)/len(probs)>threshold)
vote_label = int(sum(p>threshold for p in probs)>len(probs)/2)
y = .9
bce = -y*math.log(y)-(1-y)*math.log(1-y)
assert average_label == 1 and vote_label == 0 and bce > 0
record('BD2020-B-02','集成顺序与平滑标签BCE',{'概率平均标签':average_label,'硬投票标签':vote_label,
    '标签与预测同为0.9时BCE':bce})

# 3 矩形车身的角点范围，不能用控制点安全代替整车安全。
length,width,angle,half_lane = 4.,2.,math.pi/4,2.
half_extent = abs(length/2*math.sin(angle))+abs(width/2*math.cos(angle))
assert 0 < half_lane and half_extent > half_lane
record('MC2021-A-02','中心线可行不代表车身无碰撞',{'车道半宽':half_lane,'车身投影半宽':half_extent,'中心位于车道内':True,'车身越界':True})

# 4 -u''=pi²sin(pi*x)，u(0)=u(1)=0。GS是代数迭代，不是物理时间推进。
def poisson(n, source=True, scale=1.):
    h=1/n
    values=[0.]*(n+1)
    rhs=[scale*math.pi**2*math.sin(math.pi*i*h) if source else 0. for i in range(n+1)]
    for iteration in range(100000):
        change=0.
        for i in range(1,n):
            new=(values[i-1]+values[i+1]+h*h*rhs[i])/2
            change=max(change,abs(new-values[i]))
            values[i]=new
        if change < 1e-13: break
    else: raise AssertionError('GS未收敛')
    error=max(abs(v-scale*math.sin(math.pi*i*h)) for i,v in enumerate(values))
    residual=max(abs((2*values[i]-values[i-1]-values[i+1])/h**2-rhs[i]) for i in range(1,n))
    return values,error,residual
u10,e10,r10=poisson(10)
u20,e20,r20=poisson(20)
_,omitted,_=poisson(10,False)
assert 3.9 < e10/e20 < 4.1 and omitted > .99 and r20 < 1e-9
# 固定域、常系数和线性边界时，温升可叠加；绝对温度须扣除基准。
baseline=40.
u2,_,_=poisson(10,scale=2.)
u3,_,_=poisson(10,scale=3.)
superposition=max(abs(x+y-z) for x,y,z in zip(u10,u2,u3))
assert superposition < 1e-10
assert all(abs((baseline+x)+(baseline+y)-baseline-(baseline+z))<1e-10 for x,y,z in zip(u10,u2,u3))
record('MC2021-C-03','Poisson热源、网格收敛与温升叠加',{'n10误差':e10,'n20误差':e20,'误差比':e10/e20,
    'n20残差':r20,'省略热源时最大误差':omitted,'独立三次求解的温升叠加残差':superposition})

# 5 两机器人交换相邻节点：顶点冲突检查会漏掉对向边冲突。
a,b=[0,1],[1,0]
vertex=any(x==y for x,y in zip(a,b))
edge=a[0]==b[1] and a[1]==b[0]
assert not vertex and edge
record('MC2022-B-01','节点与对向边冲突分开检查',{'同刻节点冲突':vertex,'对向交换冲突':edge})

# 6 点数覆盖与业务量覆盖不同；多站覆盖同点时按并集统计。
weights=[100,1,1,1]
covered={1,2,3}
count_ratio=len(covered)/len(weights)
traffic_ratio=sum(weights[i] for i in covered)/sum(weights)
assert count_ratio == .75 and traffic_ratio < .03
coverage_sets=[{0,1},{0,2}]
unique_total=sum(weights[i] for i in set.union(*coverage_sets))
duplicate_total=sum(sum(weights[i] for i in s) for s in coverage_sets)
assert unique_total == 102 and duplicate_total == 202
record('MC2022-D-02','业务量覆盖与去重',{'点数覆盖率':count_ratio,'业务量覆盖率':traffic_ratio,
    '并集业务量':unique_total,'错误重复相加':duplicate_total})

# 7 用辅助位y=x1*x2，将三次目标降为二次；检验惩罚强度和方向。
def penalty(x1,x2,y):return x1*x2-2*x1*y-2*x2*y+3*y
assert all((penalty(x1,x2,y)==0)==(y==x1*x2) for x1,x2,y in product([0,1],repeat=3))
def original(x1,x2,x3):return -10*x1*x2*x3+3*(x1+x2+x3)
def qubo(x1,x2,x3,y,m):return -10*y*x3+3*(x1+x2+x3)+m*penalty(x1,x2,y)
for x in product([0,1],repeat=3):
    assert min(qubo(*x,y,11) for y in [0,1]) == original(*x)
states=list(product([0,1],repeat=4))
weak=min(states,key=lambda s:qubo(*s,1))
strong=min(states,key=lambda s:qubo(*s,11))
assert weak[3] != weak[0]*weak[1] and strong[3] == strong[0]*strong[1]
record('MC2023-A-03','QUBO降次及惩罚强度',{'弱惩罚最优编码':weak,'弱惩罚能量':qubo(*weak,1),
    '充分惩罚最优编码':strong,'原目标最优值':min(original(*x) for x in product([0,1],repeat=3)),
    '全部8种原变量的消元等价':True})

# 8 非凸离散Pareto集中的非支撑解不能通过正加权和找到。
points=[(0,4),(2,3),(4,0)]
def dominates(a,b):return all(x<=y for x,y in zip(a,b)) and any(x<y for x,y in zip(a,b))
assert all(not any(dominates(q,p) for q in points) for p in points)
lower,upper=3/5,1/3  # 中间点同时优于两端点需w>=3/5且w<=1/3。
assert lower > upper
record('MC2023-B-01','加权和不能穷尽离散Pareto前沿',{'三个非支配点':points,'中间点所需权重下界':lower,'中间点所需权重上界':upper})

# 9 优先级与加权总和不是一回事；完整PCI不同仍可有mod3干扰。
plans=[(0,1000,1000),(1,0,0)]
lex=min(plans)
plain=min(plans,key=sum)
assert lex != plain and 0 != 3 and 0%3 == 3%3
record('MC2024-A-01','字典序、冲突与模3',{'字典序方案':lex,'不加区分求和方案':plain,
    'PCI0与3不同但模3相同':True})

# 10 在小时需求需当小时处理的情景，班次平均量不能替代逐小时覆盖。
demand=[100]+[0]*7
rate=25
aggregate=math.ceil(sum(demand)/(rate*8))
peak=max(math.ceil(q/rate) for q in demand)
assert aggregate == 1 and peak == 4
record('MC2024-C-01','班次总量与小时覆盖',{'按8小时总量人数':aggregate,'按小时截止需求人数':peak,
    '一人首小时未覆盖量':max(0,demand[0]-rate)})

# 11 指定标量目标严格凸；log目标不等于log梯度。非均匀点云需明确积分测度。
left,right=.1,1.
for _ in range(100):
    mid=(left+right)/2
    if mid*math.exp(mid)>1:right=mid
    else:left=mid
theta=(left+right)/2
gradient=math.exp(theta)-1/theta
assert abs(gradient)<1e-12 and math.exp(.1)-1/.1 < 0
uniform=(0+1)/2
duplicated=(0+0+1)/3
weighted=.25*0+.25*0+.5*1
assert uniform != duplicated and uniform == weighted
record('MC2025-A-02','凸性基准与注意力积分测度',{'严格凸标量目标最优theta':theta,
    '最小目标值':math.exp(theta)-math.log(theta),'最优梯度残差':gradient,
    '两点等权平均':uniform,'重复一个节点后的裸平均':duplicated,'按原测度分配权重':weighted})

# 12 固定计划的压力测试与每个情景重新优化回答不同问题。
volumes,capacity=[799,801],800
mean_volume=sum(volumes)/2
fixed=math.ceil(mean_volume/capacity)
scenario_trips=[math.ceil(v/capacity) for v in volumes]
failure=sum(v>fixed*capacity for v in volumes)/2
assert fixed == 1 and sum(scenario_trips)/2 == 1.5 and failure == .5
record('MC2025-D-02','整车跳变与固定方案压力测试',{'均值货量':mean_volume,'按均值发车数':fixed,
    '逐情景最少车次':scenario_trips,'逐情景最少车次均值':1.5,'固定一车超容量概率':failure})

report={'date':'2026-10-23','scope':'12组助手自构造公式与反例推演；非原论文数据复现，未训练FNO/LSTM/UNet。',
    'passed':len(results),'checks':results}
(OUT/'方法推演结果.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
