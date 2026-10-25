"""论文插图公共样式：名称与说明放正文，图内只留数据标签、图例和坐标。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler
import json
from pathlib import Path

CONFIG = json.loads((Path(__file__).resolve().parents[1]/'配置/论文图表样式_v2.json').read_text(encoding='utf-8'))
COLORS = CONFIG['colors']
# BLUE / ORANGE兼容已有调用名称；当前语义为主要结果 / 警示，不再限定色名。
PRIMARY = BLUE = COLORS['primary']
ORANGE = COLORS['warning']
GRAY = COLORS['baseline']
TEAL = COLORS['secondary']

def configure():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": CONFIG['fonts'],
        "axes.unicode_minus": False, "svg.fonttype": "none", "pdf.fonttype": 42,
        "figure.dpi": 140, "savefig.dpi": CONFIG['png_dpi'], "font.size": CONFIG['font_size'],
        "xtick.labelsize": CONFIG['tick_size'], "ytick.labelsize": CONFIG['tick_size'],
        "axes.linewidth": CONFIG['axes_linewidth'], "lines.linewidth": CONFIG['line_width'],
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": GRAY, "axes.labelcolor": COLORS['text'], "text.color": COLORS['text'],
        "xtick.color": COLORS['text'], "ytick.color": COLORS['text'],
        "axes.prop_cycle": cycler(color=[BLUE, ORANGE, TEAL, GRAY]),
        "legend.frameon": False, "axes.axisbelow": True,
        "grid.color": COLORS['grid'], "grid.linewidth": CONFIG['grid_linewidth'],
        "figure.facecolor": "white", "axes.facecolor": "white",
    })

def save_figure(fig, folder, name):
    # 用户明确要求不把图名嵌入图内；导出时再次验证。
    assert not getattr(fig, "_suptitle", None)
    assert all(not ax.get_title() for ax in fig.axes)
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(folder / f"{name}.{extension}", bbox_inches="tight", dpi=300)
    plt.close(fig)
