"""按已核验阶段状态绘制A题进度，不将状态折算为主观百分比。"""
from pathlib import Path
import sys
import os
import json
ROOT=Path(__file__).resolve().parents[3]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'代码/.conda/cache/matplotlib'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image
from 数据处理.准备数据 import dump_json,sha256
from 可视化.论文样式 import configure,save_figure,COLORS


def main():
    if Path(sys.prefix).resolve()!=(ROOT/'代码/.conda/envs/mathorcup2026').resolve():
        raise RuntimeError('必须使用仓库专属Conda')
    statepath=ROOT/'代码/A题/配置/前两问交付与第三问阶段状态.json'
    chartpath=ROOT/'结果/A题/04_论文图表/学术配色_v2/独立核验.json'
    state=json.loads(statepath.read_text(encoding='utf-8'))
    chart=json.loads(chartpath.read_text(encoding='utf-8'))
    assert not state['raw_score_0_6_verified'] and state['q3_model_experiments_status']=='not_started'
    assert chart['passed'] and chart['figures_checked']==12
    out=ROOT/'结果/A题/00_审查修正/整体完成情况_20261025'
    configure()
    fig,ax=plt.subplots(figsize=(11.8,8.1))
    fig.subplots_adjust(left=.02,right=.98,bottom=.025,top=.98)
    ax.set(xlim=(0,12),ylim=(0,8));ax.set_axis_off()
    def box(x,y,w,h,color,fill='white'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.09',
                                   linewidth=1,edgecolor=color,facecolor=fill))
    def text(x,y,s,size=11,color=None,weight='normal'):
        return ax.text(x,y,s,ha='left',va='top',fontsize=size,color=color or COLORS['text'],weight=weight,linespacing=1.65)
    def label(x,y,s,color):
        ax.add_patch(Rectangle((x,y-.15),.07,.13,facecolor=color,edgecolor='none'))
        text(x+.14,y,s,10,color,'bold')
    box(.18,6.98,11.64,.83,COLORS['secondary'],'#F4FAF7')
    text(.42,7.65,'数据与工程基础  ·  已完成',13,COLORS['secondary'],'bold')
    text(.42,7.28,'数据核查与预处理  /  仓库专属Conda  /  分问文档与代码归档  /  中文Git提交及推送',10.5)
    xs=[.18,4.18,8.18]
    for x in xs:
        ax.annotate('',xy=(x+1.82,6.66),xytext=(x+1.82,6.96),arrowprops={'arrowstyle':'-|>','color':COLORS['baseline'],'lw':1})
        box(x,2.55,3.64,4.08,COLORS['baseline'])
    x=xs[0]
    text(x+.18,6.44,'第一问 · 感官预测',13,COLORS['primary'],'bold')
    text(x+.18,6.05,'主体完成，评分要求仍有缺口',10.5,COLORS['warning'],'bold')
    label(x+.18,5.62,'已完成',COLORS['secondary'])
    text(x+.18,5.30,'预处理、Ridge/PLS、嵌套验证\n随机及结构化缺失压力测试\n两种相对等级候选、逐维自查',10.5)
    text(x+.18,4.22,'45维Z尺度MAE：0.3529\n比中位数基线降低：7.55%',11,COLORS['primary'])
    label(x+.18,3.48,'未闭合条件',COLORS['warning'])
    text(x+.18,3.15,'真实0–6评分尚未恢复\n两项感官标签缺失',10.5)
    x=xs[1]
    text(x+.18,6.44,'第二问 · 化合物解释',13,COLORS['primary'],'bold')
    text(x+.18,6.05,'统计任务完成，保留解释边界',10.5,COLORS['secondary'],'bold')
    label(x+.18,5.62,'已完成',COLORS['secondary'])
    text(x+.18,5.30,'共表达网络：231节点、266边\n50维 × Top-3＝150条候选\n1000次重采样与五类正反案例',10.5)
    text(x+.18,4.22,'逐项修订、独立复算已通过\n新版图已统一配色并检查',11,COLORS['primary'])
    label(x+.18,3.48,'结论限制',COLORS['accent'])
    text(x+.18,3.15,'部分目标预测弱、候选不稳定\n统计关联不能证明化学因果',10.5)
    x=xs[2]
    text(x+.18,6.44,'第三问 · 生成与迁移',13,COLORS['primary'],'bold')
    text(x+.18,6.05,'详细方案完成，实验未启动',10.5,COLORS['primary'],'bold')
    label(x+.18,5.62,'已完成',COLORS['secondary'])
    text(x+.18,5.30,'共享低维条件生成方案\n受约束最小改动迁移方案\n训练隔离、验证及失败状态设计',10.5)
    label(x+.18,4.22,'尚未执行',COLORS['primary'])
    text(x+.18,3.91,'生成模型训练、生成谱与画像\n跨风格迁移、对照及约束验证',10.5)
    text(x+.18,3.12,'前置核查：单位、阈值与派生量\n未知条件不默认通过',10.5,COLORS['warning'])
    for x in xs:
        ax.annotate('',xy=(x+1.82,2.17),xytext=(x+1.82,2.53),arrowprops={'arrowstyle':'-|>','color':COLORS['baseline'],'lw':1})
    box(.18,.96,11.64,1.19,COLORS['accent'],'#FFFCF3')
    text(.42,1.97,'论文与最终交付  ·  尚未完成',13,COLORS['text'],'bold')
    text(.42,1.60,'已有：分问方法与结果材料、12幅重绘数据图、可追溯代码和实验记录',10.5)
    text(.42,1.27,'待做：第三问实验 → 三问整合 → Word/LaTeX正式排版（三线表）→ 复现与提交检查',10.5)
    text(.28,.64,'下一步：冻结第三问字段合同与实验配置，先运行真实重采样和低维生成基线。',11,COLORS['primary'],'bold')
    # 进度节点内容属于数据标签；图名、日期及完整说明放文档正文。
    save_figure(fig,out,'A题整体完成情况')
    with Image.open(out/'A题整体完成情况.png') as im:
        assert im.width>2000 and im.height>1500
        size=list(im.size)
    dump_json(out/'状态与来源.json',{'snapshot_date_beijing':'2026-10-25','q1':'主体建模完成；真实0–6及两缺标签项未闭合',
              'q2':'统计分析与自查完成；稳定性有限，因果未证实','q3':'详细方案完成；模型实验未启动',
              'paper':'材料已整理；终稿与提交未完成','completion_percentages_used':False,'table_artifacts_created':False,
              'source_hashes':{p.relative_to(ROOT).as_posix():sha256(p) for p in [statepath,chartpath]},
              'code_sha256':sha256(Path(__file__)),'png_dimensions':size,
              'artifacts':{p.name:sha256(p) for p in out.iterdir() if p.suffix in {'.png','.svg','.pdf'}}})
    print(out)


if __name__=='__main__':main()
