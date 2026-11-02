"""A题共用数据与三问分析合为一图；纯黑白方框，无内嵌图名。"""
from pathlib import Path
import json
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'结果/A题/05_论文交付/排版修订_v4/思维导图/论文对应版'


def main():
    if OUT.exists():
        raise FileExistsError(f'输出目录已存在，避免覆盖：{OUT}')
    OUT.mkdir(parents=True)
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'], 'font.size':14,
        'text.color':'black','svg.fonttype':'none','svg.hashsalt':'mathorcup-overview-bw'})
    fig,ax=plt.subplots(figsize=(10.6,8.3))
    ax.set_xlim(-.05,10.65);ax.set_ylim(-2.05,9.9);ax.axis('off')
    nodes=[]
    def box(x,y,w,h,label,size=14):
        ax.add_patch(Rectangle((x,y),w,h,facecolor='white',edgecolor='black',linewidth=1.05))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=size,linespacing=1.55,color='black')
        nodes.append(dict(label=label,x=x,y=y,width=w,height=h))
    def arrow(a,b):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,linewidth=1.05,color='black',shrinkA=2,shrinkB=2))
    box(2.7,8.95,5.2,.7,'化学测量与感官品评数据',16)
    box(1.55,7.65,7.5,.8,'酒款身份匹配 · 字段对齐与数据语义核验',15)
    arrow((5.3,8.95),(5.3,8.45))
    centers=[1.85,5.3,8.75]
    ax.plot([5.3,5.3],[7.65,7.18],color='black',linewidth=1.05)
    ax.plot([centers[0],centers[-1]],[7.18,7.18],color='black',linewidth=1.05)
    branches=[
        ('问题一：感官评分',[
            '原始评分重建\n逐人记录按酒款汇总',
            '缺失增强与多输出回归\n连续均分与整数等级',
            '嵌套交叉验证\n预测误差及分级表现']),
        ('问题二：化合物关联',[
            '秩相关共表达网络\n固定Ridge筛选Top-3',
            '重采样稳定性\n系数与置换排序对照',
            '候选证据分级\n风味描述与化学解释']),
        ('问题三：风格生成与迁移',[
            '风格条件生成\n酸类经验关系修正',
            '感官画像与约束迁移\n竞争风格目标及改动预算',
            '生成分布与画像检验\n模型响应及缺陷条件核查'])]
    for cx,(head,steps) in zip(centers,branches):
        x=cx-1.55
        box(x,6.1,3.1,.7,head,14)
        arrow((cx,7.18),(cx,6.8))
        previous=6.1
        for y,label in zip([4.4,2.7,1.0],steps):
            box(x,y,3.1,1.05,label,14)
            arrow((cx,previous),(cx,y+1.05));previous=y
    # Q1 contributes the prediction-method specification; Q3 refits on its own folds.
    # Route outside the three branches so the relation does not cross any node.
    ax.plot([.3,.08,.08,10.52,10.52],[3.225,3.225,-1.8,-1.8,3.225],
        color='black',linewidth=1.05,linestyle=(0,(5,3)))
    ax.add_patch(FancyArrowPatch((10.52,3.225),(10.3,3.225),arrowstyle='-|>',
        mutation_scale=12,linewidth=1.05,color='black'))
    ax.text(5.3,-1.53,'PLS评分方法复用 → 第三问同折重拟合 → 感官画像',ha='center',va='center',fontsize=13)
    # Q2 and Q3 meet at interpretation, rather than feeding Top-3 into the optimizer.
    box(3.25,-.95,5.2,.75,'关联证据与风格候选的综合解释',14)
    arrow((5.3,1.0),(5.3,-.2))
    ax.text(4.62,.42,'关联证据',ha='right',va='center',fontsize=12)
    ax.plot([8.75,8.75,6.75],[1.0,.48,.48],color='black',linewidth=1.05)
    arrow((6.75,.48),(6.75,-.2))
    ax.text(8.15,.73,'候选谱与画像',ha='center',va='center',fontsize=12)
    fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01)
    png=OUT/'A题整体思维导图.png';svg=png.with_suffix('.svg')
    fig.savefig(png,dpi=360,facecolor='white')
    fig.savefig(svg,facecolor='white',metadata={'Date':None})
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf8').splitlines())+'\n',encoding='utf8')
    plt.close(fig)
    (OUT/'整体导图绘制记录.json').write_text(json.dumps(dict(date='2026-10-30',
        diagram_count=1,style='black_white_rectangular_boxes',embedded_title=False,nodes=nodes,
        figsize_inches=[10.6,8.3],png_dpi=360,png_pixels=[3816,2988],
        relationships=['shared_data_preprocessing','Q1_method_refitted_for_Q3_portraits',
            'Q2_association_evidence_and_Q3_candidates_joint_interpretation'],
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [png,svg]}),ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':main()
