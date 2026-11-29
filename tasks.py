"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
import matplotlib

# 统一全局样式：main.py 与 extension.py 产出的所有图共用同一套字体、字号和底色
matplotlib.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#B8C2CC",
    "axes.linewidth": 0.9,
    "axes.titlesize": 13,
    "axes.titleweight": "normal",
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "savefig.dpi": 180
})

from matplotlib.colors import ListedColormap, LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator

# 显示名称：首字母大写，更适合作业图
NAMES = ["Setosa", "Versicolor", "Virginica"]

# 点的颜色：加深一档，保证在浅色背景区域上仍然清晰
POINT_COLORS = ["#2B6CB0", "#C97A10", "#1E8A6B"]

# 背景填充颜色：更浅，视觉更柔和
FILL_COLORS = ["#E5EFF8", "#F7EAD2", "#DEF0E8"]

REGION_CMAP = ListedColormap(FILL_COLORS)

# 每个类别的概率色带由浅到深沿用该类别的标记色，
# 使概率图与区域图在色彩上互相呼应
PROB_CMAPS = [
    LinearSegmentedColormap.from_list("p_setosa", ["#F5F9FD", POINT_COLORS[0]]),
    LinearSegmentedColormap.from_list("p_versicolor", ["#FDF9F1", POINT_COLORS[1]]),
    LinearSegmentedColormap.from_list("p_virginica", ["#F2FAF7", POINT_COLORS[2]])
]

# 发散色图：P=0 橙色（Versicolor），P=0.5 浅灰白，P=1 绿色（Virginica）
PROBE_CMAP = LinearSegmentedColormap.from_list(
    "p_probe", ["#C97A10", "#F2F4F6", "#1E8A6B"]
)


def style_2d(ax):
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.18)

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color("#B8C2CC")
        spine.set_linewidth(0.9)


def style_3d(ax):
    # 统一三维视角与箱体比例，画面更紧凑
    ax.view_init(elev=24, azim=-58)
    ax.set_box_aspect((1, 1, 0.8))

    # 减少刻度数量，避免三个轴的标签相互挤压
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(5))

    # 三个坐标面的底色更柔和
    ax.xaxis.pane.set_facecolor((0.97, 0.98, 0.99, 1.0))
    ax.yaxis.pane.set_facecolor((0.97, 0.98, 0.99, 1.0))
    ax.zaxis.pane.set_facecolor((0.99, 0.99, 0.99, 1.0))

    # 淡化坐标网格线，让数据和平面更突出
    ax.grid(True, color="#C9D2DD", linewidth=0.5, alpha=0.35)
    ax.tick_params(labelsize=9, pad=2)


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y, title=None):
    # 1. 背景分类区域：直接使用网格预测，不平滑，保留随机森林的分段边界
    ax.contourf(
        xx, yy, region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        cmap=REGION_CMAP,
        alpha=1.0
    )

    # 2. 边界线：让区域划分更清楚
    ax.contour(
        xx, yy, region,
        levels=[0.5, 1.5],
        colors="white",
        linewidths=1.4,
        alpha=0.95
    )

    # 3. 真实样本点：颜色更鲜明、边缘更清晰
    for k, name in enumerate(NAMES):
        mask = (y == k)
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            c=POINT_COLORS[k],
            edgecolors="white",
            linewidths=1.0,
            s=58,
            alpha=0.98,
            label=name,
            zorder=3
        )

    # 4. 坐标轴与标题
    ax.set(
        xlabel="Petal length (cm)",
        ylabel="Petal width (cm)",
        title=title or "Predicted regions and observed flowers",
        xlim=(xx.min(), xx.max()),
        ylim=(yy.min(), yy.max())
    )

    style_2d(ax)

    # 5. 图例：白底、半透明、边框淡化
    leg = ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#D0D7DE",
        framealpha=0.92
    )
    leg.get_frame().set_linewidth(0.9)


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names, prefix=""):
    axes = np.asarray(axes).ravel()
    levels = np.linspace(0, 1, 11)

    for k, ax in enumerate(axes):
        name = str(class_names[k]).title()

        # 每个面板使用与对应类别标记色一致的连续色带
        mappable = ax.contourf(
            xx, yy,
            probabilities[..., k],
            levels=levels,
            cmap=PROB_CMAPS[k],
            vmin=0,
            vmax=1
        )

        # 加一些等高线，让层次更清晰
        ax.contour(
            xx, yy,
            probabilities[..., k],
            levels=[0.25, 0.5, 0.75],
            colors="white",
            linewidths=0.7,
            alpha=0.85
        )

        ax.set(
            xlabel="Petal length (cm)",
            ylabel="Petal width (cm)",
            title=f"{prefix} · {name}" if prefix else name,
            xlim=(xx.min(), xx.max()),
            ylim=(yy.min(), yy.max())
        )

        style_2d(ax)

        # 每个面板配一条同 0–1 尺度的专属色条，避免共用色条导致的配色歧义
        cbar = ax.figure.colorbar(
            mappable,
            ax=ax,
            fraction=0.046,
            pad=0.035,
            ticks=[0, 0.5, 1.0]
        )
        cbar.set_label(f"P({name})", labelpad=6)
        cbar.ax.tick_params(labelsize=9)
        cbar.outline.set_linewidth(0.8)


def label_3d(ax):
    ax.set(
        xlabel="Sepal width (cm)",
        ylabel="Petal length (cm)",
        zlabel="Petal width (cm)"
    )
    style_3d(ax)


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    for k in [1, 2]:
        mask = (y == k)
        ax.scatter(
            *X[mask].T,
            c=POINT_COLORS[k],
            edgecolors="white",
            linewidths=0.8,
            s=56,
            alpha=0.98,
            label=NAMES[k],
            depthshade=False
        )

    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    # 加密采样平面，减轻裁剪边缘的锯齿
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min(), X[:, 0].max(), 100),
        np.linspace(X[:, 1].min(), X[:, 1].max(), 100)
    )

    zz = -(w2 * xx + w3 * yy + b) / w4

    lo = X[:, 2].min()
    hi = X[:, 2].max()

    zz = np.where((zz >= lo) & (zz <= hi), zz, np.nan)

    ax.plot_surface(
        xx, yy, zz,
        color="#9AA7B8",
        alpha=0.28,
        linewidth=0,
        antialiased=True,
        shade=True
    )

    ax.set(
        xlim=(X[:, 0].min(), X[:, 0].max()),
        ylim=(X[:, 1].min(), X[:, 1].max()),
        zlim=(lo, hi)
    )

    label_3d(ax)
    ax.set_title("Decision plane P(Virginica)=0.5", pad=10)

    leg = ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#D0D7DE",
        framealpha=0.92
    )
    leg.get_frame().set_linewidth(0.9)


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    x2, x3, x4 = np.meshgrid(
        np.linspace(X[:, 0].min(), X[:, 0].max(), 11),
        np.linspace(X[:, 1].min(), X[:, 1].max(), 15),
        np.linspace(X[:, 2].min(), X[:, 2].max(), 11),
        indexing="ij"
    )

    probes = np.column_stack([
        x2.ravel(),
        x3.ravel(),
        x4.ravel()
    ])

    k = np.flatnonzero(model.classes_ == 2)[0]
    q = model.predict_proba(probes)[:, k]

    ax.scatter(
        *probes.T,
        c=q,
        cmap=PROBE_CMAP,
        vmin=0,
        vmax=1,
        s=18,
        alpha=0.45,
        edgecolors="none",
        linewidths=0,
        depthshade=False
    )

    # 真实样本点：白心深边，和探针区分更明显
    ax.scatter(
        *X.T,
        facecolors="white",
        edgecolors="#1F2937",
        s=42,
        linewidths=0.85,
        alpha=0.98,
        label="Observed flowers",
        depthshade=False
    )

    # 独立色条：不继承探针的透明度，概率刻度保持清晰
    sm = ScalarMappable(cmap=PROBE_CMAP, norm=Normalize(0, 1))
    sm.set_array([])
    cbar = ax.figure.colorbar(
        sm,
        ax=ax,
        shrink=0.64,
        pad=0.10,
        label="P(Virginica)"
    )
    cbar.ax.tick_params(labelsize=9)
    cbar.outline.set_linewidth(0.8)

    label_3d(ax)
    ax.set_title("3D probability probes", pad=12)

    leg = ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#D0D7DE",
        framealpha=0.92
    )
    leg.get_frame().set_linewidth(0.9)


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # 1. 获取当前训练阶段的模型参数
    W, b = state

    # 2. 根据当前参数预测每个网格点的类别
    labels = (grid @ W + b).argmax(axis=1)

    # 3. 将预测结果恢复为二维网格
    labels = labels.reshape(shape)

    # 4. 恢复原始厘米坐标网格
    xx, yy = np.meshgrid(
        np.linspace(0.6, 7.3, shape[1]),
        np.linspace(-0.1, 2.8, shape[0])
    )

    # 5. 复用 Task 1 的绘图函数
    plot_regions(ax, xx, yy, labels, X, y)
