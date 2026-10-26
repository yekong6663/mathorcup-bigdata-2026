"""从系统性复审快照绘制当前完成状态；不修改历史进度图。"""
from pathlib import Path
import json
import os
import sys
ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'代码/.conda/cache/matplotlib'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from 数据处理.准备数据 import dump_json, sha256
from 可视化.论文样式 import configure, save_figure, COLORS


def main():
    if Path(sys.prefix).resolve() != (ROOT/'代码/.conda/envs/mathorcup2026').resolve():
        raise RuntimeError('必须使用仓库专属Conda')
    source = ROOT/'结果/A题/00_审查修正/系统性复审_20261026/执行路径核验.json'
    data = json.loads(source.read_text(encoding='utf-8'))
    if not data['passed']:
        raise ValueError('复审核验未通过')
    # 快照标识决定内容；以后完成迁移须显式更新模板，不能继续输出过时文案。
    if data['full_task_completed'] or data['q3_migration_executed']:
        raise ValueError('当前模板须更新以反映新完成阶段')
    q1,q2,q3 = (data[k] for k in ['q1','q2','q3'])
    configure()
    fig, ax = plt.subplots(figsize=(11.8,6.6))
    fig.subplots_adjust(left=.02,right=.98,bottom=.025,top=.98)
    ax.set(xlim=(0,12),ylim=(0,6.5)); ax.set_axis_off()
    cards = [
        ('第一问 · 真实量表预测', COLORS['primary'],
         f"真实0–6来源与250款身份已核实\n嵌套验证、缺失压力测试已完成\n{q1['primary_scope']}维MAE：{q1['mae']:.4f}\n中位数基线：{q1['baseline_mae']:.4f}\n50维中{q1['improved_targets_out_of_50']}维平均误差降低",
         f"待完善：{q1['missing_targets']}项标签缺监督\n高等级预测与缺失机制验证"),
        ('第二问 · 统计候选解释', COLORS['secondary'],
         f"231节点、266条秩关联边\n{q2['candidates']}条候选及稳定性核验\n补充原量表调整敏感性\n复算3组外部混合干预\n24项比较中{q2['holm_significant_contrasts_out_of_24']}项通过Holm校正",
         '待完善：新原量表模型解释\n现有证据未识别单体因果'),
        ('第三问 · 生成与迁移', COLORS['accent'],
         f"已核验{q3['spectra']}条候选谱\n含{q3['bounded_spectra']}条新增有界谱\n6次划分、3种风格、3种方法\nTripel三项分布指标优于基线\n其他风格结果有优有劣",
         '待执行：跨风格迁移\n原量表画像、缺陷与物理验收'),
    ]
    for i,(title,color,body,gap) in enumerate(cards):
        x=.15+4*i
        ax.add_patch(FancyBboxPatch((x,1.65),3.7,4.55,boxstyle='round,pad=.02,rounding_size=.08',
                                   facecolor='white',edgecolor=color,linewidth=1.25))
        ax.text(x+.18,5.96,title,fontsize=13,weight='bold',color=color,va='top')
        ax.text(x+.18,5.35,body,fontsize=11,va='top',linespacing=1.8,color=COLORS['text'])
        ax.plot([x+.18,x+3.52],[2.95,2.95],color=COLORS['baseline'],lw=.6)
        ax.text(x+.18,2.65,gap,fontsize=10.5,va='top',linespacing=1.7,color=COLORS['warning'])
    ax.text(.25,1.25,f"本轮复审：{data['check_count']}项核验通过；新增预测入口通过13项正常及异常用例。",fontsize=11,color=COLORS['primary'])
    ax.text(.25,.85,'下一步：统一原量表接口 → 迁移及缺陷分项验收 → 更新论文与图表 → 交付复现。',fontsize=11,color=COLORS['text'])
    ax.text(.25,.45,'所有完成状态仅限已保存且经核验的结果；不将统计支持、数值有界等同于物理可酿造。',fontsize=10,color=COLORS['baseline'])
    out = source.parent/'图表'
    save_figure(fig,out,'A题当前完成情况')
    svg = out/'A题当前完成情况.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n', encoding='utf-8')
    dump_json(out/'绘图来源.json',{'source':source.relative_to(ROOT).as_posix(),'source_sha256':sha256(source),
        'code_sha256':sha256(Path(__file__)),'embedded_figure_title':False,'table_images_created':False,
        'artifacts':{p.name:sha256(p) for p in out.iterdir() if p.suffix in ['.png','.svg','.pdf']}})


if __name__ == '__main__':
    main()
