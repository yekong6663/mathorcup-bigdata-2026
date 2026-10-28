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
    # Missingness: original coordinate labels are retained, ordered only by missing count.
    miss = st[st.missing_count.gt(0)].sort_values('missing_count', ascending=False)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.5, 2.9),
                               gridspec_kw={'width_ratios': [1.55, 1]}, layout='constrained')
    yy = np.arange(len(miss))
    ax.barh(yy, miss.missing_count, color=BLUE, height=.64)
    ax.set_yticks(yy, miss.field, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel('缺失单元格数'); ax.set_xlim(0, 35); ax.grid(axis='x', alpha=.35)
    for y, (_, row) in zip(yy, miss.iterrows()):
        ax.text(row.missing_count+.5, y, f'{row.missing_count} / {row.missing_rate_before:.1%}', va='center', fontsize=8)
    counts = np.isnan(X).sum(axis=1)
    values, freq = np.unique(counts, return_counts=True)
    bx.bar(values, freq, color=GREEN, width=.55)
    bx.set_xlabel('单款啤酒缺失字段数'); bx.set_ylabel('啤酒数量'); bx.set_xticks(values)
    bx.set_ylim(0, max(freq)*1.23); bx.grid(axis='y', alpha=.35)
    for v, n in zip(values, freq): bx.text(v, n+3, str(n), ha='center', fontsize=9)
    bx.text(.98, .95, f'总缺失率 {np.isnan(X).mean():.4%} → 0%\n中位数填补；保留缺失指示',
            transform=bx.transAxes, ha='right', va='top', fontsize=8.5,
            bbox=dict(facecolor='white', edgecolor='none', alpha=.9))
    save_figure(fig, OUT, '缺失分布图'); plt.close(fig)

    # The representative fields were selected by missingness/extreme-tail diagnosis, not prediction performance.
    chosen = [('amyl.acetate', '乙酸戊酯'), ('aroma_hops_sum', '酒花香聚合列'),
              ('X2.methyltetrahydrofuran.3.one', '重尾诊断字段')]
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.7), layout='constrained',
                             gridspec_kw={'height_ratios': [2.5, 1]})
    for c, (name, label) in enumerate(chosen):
        j = fields.index(name); a = X[np.isfinite(X[:, j]), j]; b = clipped[:, j]
        ax, bx = axes[:, c]
        for data, color, lab in [(a, RED, '处理前（已观测）'), (b, BLUE, '填补并截断后')]:
            ordered = np.sort(data)
            ax.step(ordered, np.arange(1, len(data)+1)/len(data), where='post', color=color, lw=1.35, label=lab)
        s = st.set_index('field').loc[name]
        ax.set_xlabel(label+'（附件坐标）', fontsize=8.5); ax.set_ylabel('累计比例'); ax.set_ylim(-.02, 1.03)
        # Symmetric logarithmic x-axis keeps zeros and negative coordinates; no concentration inversion.
        if np.ptp(a) > 20:
            ax.set_xscale('symlog', linthresh=1)
            ax.set_xticks([-100, 0, 100, 10000], ['$-10^2$', '0', '$10^2$', '$10^4$'])
            ax.set_xlabel('重尾字段（对称对数轴）', fontsize=8.5)
        ax.grid(alpha=.3)
        ax.text(.03, .97, f'均值 {s.mean_before:.3g} → {s.mean_after:.3g}\n'
                f'方差 {s.variance_before:.3g} → {s.variance_after:.3g}\n'
                f'缺失率 {s.missing_rate_before:.1%} → 0%',
                transform=ax.transAxes, va='top', fontsize=8.3,
                bbox=dict(facecolor='white', edgecolor='none', alpha=.9))
        boxes = bx.boxplot([a, b], orientation='horizontal', tick_labels=['处理前', '处理后'],
                           patch_artist=True, widths=.48, showfliers=False,
                           medianprops=dict(color='#222222', lw=1.1))
        for patch, color in zip(boxes['boxes'], [RED, BLUE]): patch.set_facecolor(color); patch.set_alpha(.7)
        bx.set_xlabel('附件坐标', fontsize=8); bx.grid(axis='x', alpha=.25)
    axes[0, 0].legend(loc='lower right', fontsize=7.5, frameon=False)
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
        source_sha256=before, source_files_unchanged=True, models_retrained=False,
        comparison_protocol='2 repeats x 5 outer folds; same saved identities; 45 targets; 5 scenarios',
        figure_count_before=7, figure_count_after=10, increase_fraction=3/7)
    (OUT/'绘图与复算记录.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
