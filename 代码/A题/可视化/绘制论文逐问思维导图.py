"""三问分析导图；图内无图号、图名。"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'结果/A题/05_论文交付/排版修订_v4/思维导图'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10,'svg.fonttype':'none','svg.hashsalt':'paper-v4'})
    specs=[
        ('问题一思维导图','缺失输入下的感官评分',[
            ('评分重建','酒款身份匹配\n逐人评分汇总'),('输入处理','训练折填补与标准化\n缺失指示与遮蔽增强'),
            ('评分预测','Ridge与PLS比较\n连续预测与整数分级'),('效果检验','嵌套交叉验证\n缺失情景与逐级命中')]),
        ('问题二思维导图','化合物与感官关联',[
            ('网络构建','化合物名称对齐\n秩相关与阈值筛边'),('因素提取','固定Ridge系数\n逐维Top-3排序'),
            ('稳定性检验','Bootstrap入选频率\n置换重要性对照'),('化学解释','气味描述与来源\n浓度及阈值证据')]),
        ('问题三思维导图','风格生成与受约束迁移',[
            ('条件生成','风格分布与低维结构\n酸类经验关系修正'),('感官画像','同谱50维预测\n真实留出误差检验'),
            ('风格迁移','目标与竞争风格中心\n预算及缺陷响应约束'),('结果检验','支持域与跨模型响应\n逐源对照及物理账本')])]
    colors=['#377EBA','#D85B55','#42966B','#D4A72C']
    for name,center,branches in specs:
        fig,ax=plt.subplots(figsize=(9.2,3.1));ax.set_xlim(-.05,10.05);ax.set_ylim(-.15,3.05);ax.axis('off')
        root=FancyBboxPatch((3.45,1.15),3.1,.7,boxstyle='round,pad=0.10,rounding_size=.12',facecolor='#EEF3F8',edgecolor='#49677F',linewidth=1.1)
        ax.add_patch(root);ax.text(5,1.5,center,ha='center',va='center',fontsize=14,fontweight='bold')
        positions=[(.1,1.8),(6.95,1.8),(.1,.05),(6.95,.05)]
        for k,((title,detail),(x,y),color) in enumerate(zip(branches,positions,colors)):
            box=FancyBboxPatch((x,y),2.95,1.05,boxstyle='round,pad=.08,rounding_size=.10',facecolor='white',edgecolor=color,linewidth=1.2)
            ax.add_patch(box);ax.text(x+1.475,y+.79,title,ha='center',va='center',color=color,fontweight='bold',fontsize=13)
            ax.text(x+1.475,y+.34,detail,ha='center',va='center',linespacing=1.45,fontsize=12)
            start=(3.35 if k%2==0 else 6.65,1.5);end=(x+3.05 if k%2==0 else x-.1,y+.52)
            ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-',connectionstyle='arc3,rad=.12',color=color,linewidth=1.2))
        fig.subplots_adjust(left=.02,right=.98,top=.98,bottom=.03)
        fig.savefig(OUT/(name+'.png'),dpi=320,facecolor='white')
        svg=OUT/(name+'.svg');fig.savefig(svg,facecolor='white',metadata={'Date':None})
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf8').splitlines())+'\n',encoding='utf8');plt.close(fig)


if __name__=='__main__':main()
