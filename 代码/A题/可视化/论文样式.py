"""论文插图公共样式：名称与说明放正文，图内只留数据标签、图例和坐标。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler

BLUE = "#26799E"
ORANGE = "#C77936"
GRAY = "#909AA4"
TEAL = "#378C84"

def configure():
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False, "svg.fonttype": "none", "pdf.fonttype": 42,
        "figure.dpi": 140, "savefig.dpi": 300, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#909AA4", "axes.labelcolor": "#283340",
        "xtick.color": "#46525E", "ytick.color": "#46525E",
        "axes.prop_cycle": cycler(color=[BLUE, ORANGE, TEAL, GRAY]),
        "legend.frameon": False, "axes.axisbelow": True,
        "grid.color": "#E4E8EC", "grid.linewidth": .6,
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
