"""只读冻结模型与折外数组，绘制预处理诊断并复算论文对照表；不训练模型。"""
from pathlib import Path
import os, sys, json, hashlib
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'代码/A题'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'代码/.conda/cache/matplotlib'))
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from 可视化.论文样式 import configure, save_figure

OUT = ROOT/'结果/A题/04_论文图表/预处理与模型对照_v1'
Q1 = ROOT/'结果/A题/01_感官评分/缺失与尾部改进_v1'
BLUE, RED, GREEN, YELLOW = '#3076B5', '#C94F4F', '#38866A', '#D8AD37'


def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def draw_missing_distribution(X, fields):
    """两个扇形图分别展示缺失值构成和酒款构成。"""
    names = {
        'amyl.acetate': '乙酸戊酯', 'aroma_hops_sum': '酒花香聚合列',
        'methylpyrazine': '甲基吡嗪', 'X2.3.butanedione': '双乙酰',
        'X3.methylbutanal': '3-甲基丁醛', 'ethyl.nicotinate': '烟酸乙酯',
        'ethyl.isobutyrate': '异丁酸乙酯', 'furfural': '糠醛',
        'phenylacetaldehyde': '苯乙醛',
    }
    configure()
    plt.rcParams.update({'font.family': ['Times New Roman', 'SimSun'],
                         'font.size': 8.5, 'axes.labelsize': 9,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8})
    totals = np.isnan(X).sum(axis=0)
    order = sorted(np.flatnonzero(totals), key=lambda j: (-totals[j], j))
    assert set(fields[j] for j in order) == set(names)
    counts = np.isnan(X).sum(axis=1)
    values, freq = np.unique(counts, return_counts=True)
    assert len(X) == 250 and int(totals.sum()) == 73
    assert values.tolist() == [0, 1, 2, 3] and freq.tolist() == [187, 55, 6, 2]
    # 上下排列为扇区外标注留出空间，保持小扇区逐项可读。
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.22, 5.5))
    fig.subplots_adjust(left=.02, right=.98, bottom=.02, top=.98, hspace=.18)
    numbers = totals[order]
    blues = ['#174A7E', '#286BA9', '#3984C2', '#519AD0', '#6CADD8',
             '#84BCE0', '#9DCCE8', '#B5DAEF', '#D0E8F5']
    wedges, _ = ax.pie(numbers, colors=blues, startangle=90, counterclock=False,
                       wedgeprops={'edgecolor': 'white', 'linewidth': 1})
    labels = [f'{names[fields[j]]}  {int(n)}（{n/73:.1%}）'
              for j, n in zip(order, numbers)]
    slices, _ = bx.pie(freq, colors=['#174A7E', '#3984C2', '#84BCE0', '#C4E2F2'],
                       startangle=90, counterclock=False,
                       wedgeprops={'edgecolor': 'white', 'linewidth': 1})
    def label_wedges(axis, parts, descriptions, move_right=()):
        by_side = {-1: [], 1: []}
        for wedge, label in zip(parts, descriptions):
            angle = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
            x, y = np.cos(angle), np.sin(angle)
            side = 1 if x >= 0 or any(label.startswith(name) for name in move_right) else -1
            by_side[side].append((y, x, label))
        for side, items in by_side.items():
            items.sort(key=lambda item: item[0])
            positions = np.linspace(-1.0, 1.0, len(items)) if len(items) > 1 else [items[0][0]]
            for (y, x, label), target_y in zip(items, positions):
                radius = 1.10
                start = np.arctan2(y, x)
                end = np.arcsin(target_y / radius)
                if side < 0:
                    end = np.pi - end
                    if start < 0:
                        start += 2*np.pi
                angles = np.linspace(start, end, 50)
                outer_x = side*np.sqrt(radius**2-target_y**2)
                axis.plot([x, radius*x], [y, radius*y], color='#73879A', lw=.7)
                axis.plot(radius*np.cos(angles), radius*np.sin(angles), color='#73879A', lw=.7)
                axis.plot([outer_x, side*1.24], [target_y, target_y], color='#73879A', lw=.7)
                axis.text(side*1.30, target_y, label,
                          ha='left' if side > 0 else 'right', va='center', fontsize=9.5)
        axis.set_xlim(-2.55, 2.55)
        axis.set_ylim(-1.25, 1.25)
    label_wedges(ax, wedges, labels, move_right=('糠醛', '苯乙醛'))
    label_wedges(bx, slices, [f'{int(v)}项缺失  {int(n)}款（{n/250:.1%}）'
                              for v, n in zip(values, freq)])
    save_figure(fig, OUT, '缺失分布图')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = [ROOT/'赛题/A题/附件/1.csv', Q1/'改进候选模型.joblib',
               Q1/'折外预测.npz', Q1/'折外索引.csv', Q1/'场景汇总.csv',
               Q1/'全量训练选择.json']
    before = {p.relative_to(ROOT).as_posix(): digest(p) for p in sources}
    pack = joblib.load(sources[1]); model = pack['model']; fields = pack['features']
    raw = pd.read_csv(sources[0], dtype={'beer': str}).sort_values('beer').reset_index(drop=True)
    X = raw[fields].to_numpy(float)
    filled = model.imputer.transform(X)
    clipped = np.clip(filled, model.lo, model.hi)
    scaled = model.scaler.transform(clipped)
    assert np.allclose(np.nanmedian(X, axis=0), model.imputer.statistics_)
    assert np.allclose(np.quantile(filled, [.01, .99], axis=0), [model.lo, model.hi])
    assert np.isfinite(clipped).all() and np.isfinite(scaled).all()
    assert np.allclose(scaled, model.features(X)[:, :231])
    stats = []
    for j, f in enumerate(fields):
        a = X[:, j]; missing = np.isnan(a)
        stats.append(dict(field=f, observed=int((~missing).sum()), missing_count=int(missing.sum()),
            missing_rate_before=float(missing.mean()), missing_rate_after=0.,
            mean_before=float(np.nanmean(a)), variance_before=float(np.nanvar(a)),
            mean_after=float(clipped[:, j].mean()), variance_after=float(clipped[:, j].var()),
            lower=float(model.lo[j]), upper=float(model.hi[j]),
            clipped_count=int((filled[:, j] != clipped[:, j]).sum()),
            standardized_mean=float(scaled[:, j].mean()), standardized_variance=float(scaled[:, j].var())))
    st = pd.DataFrame(stats)
    st.to_csv(OUT/'逐字段处理统计.csv', index=False, encoding='utf-8-sig')
    np.savez_compressed(OUT/'预处理展示数组.npz', raw=X, filled=filled, clipped=clipped,
                        standardized=scaled, fields=np.array(fields), beer=raw.beer.to_numpy(str))

    configure()
    plt.rcParams.update({'font.family': ['Times New Roman', 'SimSun'],
                         'font.size': 8.5, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8})
    draw_missing_distribution(X, fields)

    # The representative fields were selected by missingness/extreme-tail diagnosis, not prediction performance.
    chosen = [('amyl.acetate', '乙酸戊酯'), ('aroma_hops_sum', '酒花香聚合列'),
              ('X2.methyltetrahydrofuran.3.one', '重尾诊断字段')]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.65), layout='constrained')
    for c, (name, label) in enumerate(chosen):
        j = fields.index(name); a = X[np.isfinite(X[:, j]), j]; b = clipped[:, j]
        ax = axes[c]
        for data, color, lab in [(a, RED, '处理前（已观测）'), (b, BLUE, '填补并截断后')]:
            ordered = np.sort(data)
            ax.step(ordered, np.arange(1, len(data)+1)/len(data), where='post', color=color, lw=1.35, label=lab)
        ax.set_xlabel(label+'（附件坐标）', fontsize=8.5); ax.set_ylabel('累计比例'); ax.set_ylim(-.02, 1.03)
        # Symmetric logarithmic x-axis keeps zeros and negative coordinates; no concentration inversion.
        if np.ptp(a) > 20:
            ax.set_xscale('symlog', linthresh=1)
            ax.set_xticks([-100, 0, 100, 10000], ['$-10^2$', '0', '$10^2$', '$10^4$'])
            ax.set_xlabel('重尾字段（对称对数轴）', fontsize=8.5)
        ax.grid(alpha=.3)
    axes[0].legend(loc='lower right', fontsize=7.5, frameon=False)
    save_figure(fig, OUT, '处理前后分布图'); plt.close(fig)

    selected = ['amyl.acetate','aroma_hops_sum','methylpyrazine','X2.3.butanedione',
        'X3.methylbutanal','ethyl.isobutyrate','furfural','phenylacetaldehyde',
        'ethyl.nicotinate','esters_sum','acids_sum','sulfur_sum']
    labels = ['AA','HOP','MP','DA','MB','EI','FUR','PA','EN','EST','ACID','SUL']
    ids = [fields.index(s) for s in selected]
    ca = pd.DataFrame(X[:, ids]).corr(method='spearman').to_numpy()
    cb = pd.DataFrame(clipped[:, ids]).corr(method='spearman').to_numpy()
    delta = cb-ca; upper = np.triu_indices(len(ids), 1)
    corr = dict(mean_absolute_change=float(np.abs(delta[upper]).mean()),
                maximum_absolute_change=float(np.abs(delta[upper]).max()),
                fields=dict(zip(labels, selected)))
    np.savez_compressed(OUT/'相关展示数组.npz', before=ca, after=cb, difference=delta, fields=np.array(selected))
    cmap = LinearSegmentedColormap.from_list('blue_white_red', [BLUE, '#FFFFFF', RED])
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.65), layout='constrained')
    for ax, matrix, label, vmax in zip(axes, [ca, cb, delta],
            ['处理前（成对有效观测）', '填补并截断后', '相关系数变化（后－前）'], [1., 1., .05]):
        im = ax.imshow(matrix, cmap=cmap, vmin=-vmax, vmax=vmax, interpolation='nearest')
        ax.set_xticks(range(len(ids)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(ids)), labels, fontsize=7)
        ax.set_xlabel(label, fontsize=8.5); ax.tick_params(length=0)
        fig.colorbar(im, ax=ax, shrink=.78, fraction=.046, pad=.03)
    save_figure(fig, OUT, '相关结构对比图'); plt.close(fig)

    # Recompute each saved fold from row indices, not from rounded paper summaries.
    arr = np.load(Q1/'折外预测.npz'); index = pd.read_csv(Q1/'折外索引.csv')
    primary = arr['primary']; rows = []
    for (repeat, fold, scenario, name), sub in index.groupby(['repeat','fold','scenario','model']):
        ii = sub.index.to_numpy(); prediction = arr['prediction'][ii][:, primary]; truth = arr['truth'][ii][:, primary]
        assert len(ii)==50
        rows.append(dict(repeat=int(repeat), fold=int(fold), scenario=scenario, model=name,
                         mae=float(np.abs(prediction-truth).mean())))
    fold = pd.DataFrame(rows); fold.to_csv(OUT/'同折模型误差.csv', index=False, encoding='utf-8-sig')
    pivot = fold.pivot_table(index='model', columns='scenario', values='mae', aggfunc='mean')
    pivot['five_scenario_average'] = pivot.mean(axis=1)
    saved = pd.read_csv(Q1/'场景汇总.csv').pivot(index='model', columns='scenario', values='mae')
    assert np.allclose(pivot[saved.columns].sort_index(), saved.sort_index(), atol=1e-12)
    pivot.to_csv(OUT/'同折模型比较.csv', encoding='utf-8-sig')
    inner = json.loads((Q1/'全量训练选择.json').read_text('utf8'))
    pd.DataFrame(inner['losses']).T.assign(five_scenario_average=lambda a:a.mean(axis=1)).to_csv(
        OUT/'全量内层选参比较.csv', encoding='utf-8-sig')
    for key, value in before.items(): assert digest(ROOT/key)==value, key
    info = dict(scope='frozen_full_deployment_preprocessing_descriptive_only_not_CV_performance',
        n_beers=len(X), n_features=len(fields), missing_before=int(np.isnan(X).sum()),
        missing_rate_before=float(np.isnan(X).mean()), missing_after=int(np.isnan(clipped).sum()),
        clipped_cells=int((filled!=clipped).sum()), clipped_fields=int(np.any(filled!=clipped,axis=0).sum()),
        variance_ddof=0, correlation=corr, selected_fields=[a[0] for a in chosen],
        embedded_statistic_summary_boxes=False,statistics_location='paper_body_and_native_table_5_3',
        source_sha256=before, source_files_unchanged=True, models_retrained=False,
        comparison_protocol='2 repeats x 5 outer folds; same saved identities; 45 targets; 5 scenarios',
        figure_count_before=7, figure_count_after=10, increase_fraction=3/7)
    (OUT/'绘图与复算记录.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    if '--missing-only' in sys.argv:
        source = ROOT/'赛题/A题/附件/1.csv'
        raw = pd.read_csv(source)
        fields = list(raw.columns[3:])
        assert len(fields) == 231
        draw_missing_distribution(raw[fields].to_numpy(float), fields)
        print('已按原始250款酒重绘缺失分布图：73项缺失、63款受影响。')
    else:
        main()
