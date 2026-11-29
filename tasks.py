"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
import matplotlib
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator

# 二维探针网格范围，main.py 与 extension.py 共用，避免多处硬编码
GRID_X = (0.6, 7.3, 160)
GRID_Y = (-0.1, 2.8, 120)

NAMES = ["Setosa", "Versicolor", "Virginica"]

# 点与背景填充色：二维图沿用蓝、橙、绿
POINT_COLORS = ["#2B6CB0", "#C97A10", "#1E8A6B"]
FILL_COLORS = ["#E5EFF8", "#F7EAD2", "#DEF0E8"]

REGION_CMAP = ListedColormap(FILL_COLORS)

# 每个类别的概率色带由浅到深沿用该类别的标记色
PROB_CMAPS = [
    LinearSegmentedColormap.from_list("p_setosa", ["#F5F9FD", POINT_COLORS[0]]),
    LinearSegmentedColormap.from_list("p_versicolor", ["#FDF9F1", POINT_COLORS[1]]),
    LinearSegmentedColormap.from_list("p_virginica", ["#F2FAF7", POINT_COLORS[2]])
]

# 发散色图：P=0 橙色（Versicolor），P=0.5 浅灰白，P=1 绿色（Virginica）
PROBE_CMAP = LinearSegmentedColormap.from_list(
    "p_probe", [POINT_COLORS[1], "#F2F4F6", POINT_COLORS[2]]
)


def apply_style():
    """由入口脚本显式调用，避免 import 模块时产生全局副作用。"""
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
    ax.view_init(elev=24, azim=-58)
    ax.set_box_aspect((1, 1, 0.8))

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(5))

    ax.xaxis.pane.set_facecolor((0.97, 0.98, 0.99, 1.0))
    ax.yaxis.pane.set_facecolor((0.97, 0.98, 0.99, 1.0))
    ax.zaxis.pane.set_facecolor((0.99, 0.99, 0.99, 1.0))

    # 淡化坐标网格线
    ax.grid(True, color="#C9D2DD", linewidth=0.5, alpha=0.35)
    ax.tick_params(labelsize=9, pad=2)


def style_legend(ax, loc):
    """统一图例外观，只保留位置差异。"""
    leg = ax.legend(
        loc=loc,
        frameon=True,
        facecolor="white",
        edgecolor="#D0D7DE",
        framealpha=0.92
    )
    leg.get_frame().set_linewidth(0.9)


def make_grid():
    """生成二维探针网格及其坐标矩阵。"""
    xx, yy = np.meshgrid(
        np.linspace(GRID_X[0], GRID_X[1], GRID_X[2]),
        np.linspace(GRID_Y[0], GRID_Y[1], GRID_Y[2])
    )
    return xx, yy, np.c_[xx.ravel(), yy.ravel()]


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y, title=None):
    # 直接使用网格预测，不平滑，保留随机森林的分段边界
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5],
                cmap=REGION_CMAP, alpha=1.0)

    ax.contour(xx, yy, region, levels=[0.5, 1.5],
               colors="white", linewidths=1.4, alpha=0.95)

    for k, name in enumerate(NAMES):
        mask = (y == k)
        ax.scatter(
            X[mask, 0], X[mask, 1],
            c=POINT_COLORS[k], edgecolors="white", linewidths=1.0,
            s=58, alpha=0.98, label=name, zorder=3
        )

    ax.set(
        xlabel="Petal length (cm)",
        ylabel="Petal width (cm)",
        title=title or "Predicted regions and observed flowers",
        xlim=(xx.min(), xx.max()),
        ylim=(yy.min(), yy.max())
    )
    style_2d(ax)
    style_legend(ax, "upper left")


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names, prefix=""):
    axes = np.asarray(axes).ravel()
    levels = np.linspace(0, 1, 11)

    for k, ax in enumerate(axes):
        name = str(class_names[k]).title()

        mappable = ax.contourf(
            xx, yy, probabilities[..., k],
            levels=levels,
            cmap=PROB_CMAPS[k % len(PROB_CMAPS)],
            vmin=0, vmax=1
        )

        ax.contour(
            xx, yy, probabilities[..., k],
            levels=[0.25, 0.5, 0.75],
            colors="white", linewidths=0.7, alpha=0.85
        )

        ax.set(
            xlabel="Petal length (cm)",
            ylabel="Petal width (cm)",
            title=f"{prefix} · {name}" if prefix else name,
            xlim=(xx.min(), xx.max()),
            ylim=(yy.min(), yy.max())
        )
        style_2d(ax)

        # 每面板独立色条，共用 0–1 尺度
        cbar = ax.figure.colorbar(
            mappable, ax=ax, fraction=0.046, pad=0.035, ticks=[0, 0.5, 1.0]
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
            *X[mask].T, c=POINT_COLORS[k],
            edgecolors="white", linewidths=0.8,
            s=56, alpha=0.98, label=NAMES[k], depthshade=False
        )

    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    # 加密采样平面，减轻裁剪边缘的锯齿
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min(), X[:, 0].max(), 100),
        np.linspace(X[:, 1].min(), X[:, 1].max(), 100)
    )

    lo, hi = X[:, 2].min(), X[:, 2].max()
    zz = np.full_like(xx, np.nan, dtype=float)

    # w4 接近 0 时边界几乎竖直，避免除零产生 inf
    if abs(w4) > 1e-12:
        zz = -(w2 * xx + w3 * yy + b) / w4
        zz = np.where((zz >= lo) & (zz <= hi), zz, np.nan)

    ax.plot_surface(
        xx, yy, zz, color="#9AA7B8", alpha=0.28,
        linewidth=0, antialiased=True, shade=True
    )

    ax.set(
        xlim=(X[:, 0].min(), X[:, 0].max()),
        ylim=(X[:, 1].min(), X[:, 1].max()),
        zlim=(lo, hi)
    )
    label_3d(ax)
    ax.set_title("Decision plane P(Virginica)=0.5", pad=10)
    style_legend(ax, "upper right")


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    x2, x3, x4 = np.meshgrid(
        np.linspace(X[:, 0].min(), X[:, 0].max(), 11),
        np.linspace(X[:, 1].min(), X[:, 1].max(), 15),
        np.linspace(X[:, 2].min(), X[:, 2].max(), 11),
        indexing="ij"
    )

    probes = np.column_stack([x2.ravel(), x3.ravel(), x4.ravel()])

    hits = np.flatnonzero(model.classes_ == 2)
    if hits.size == 0:
        raise ValueError("Model classes do not contain Virginica (class 2)")
    q = model.predict_proba(probes)[:, hits[0]]

    ax.scatter(
        *probes.T, c=q, cmap=PROBE_CMAP, vmin=0, vmax=1,
        s=18, alpha=0.45, edgecolors="none", linewidths=0, depthshade=False
    )

    # 真实样本：空心圆
    ax.scatter(
        *X.T, facecolors="white", edgecolors="#1F2937",
        s=42, linewidths=0.85, alpha=0.98,
        label="Observed flowers", depthshade=False
    )

    # 独立色条：不继承探针透明度
    sm = ScalarMappable(cmap=PROBE_CMAP, norm=Normalize(0, 1))
    sm.set_array([])
    cbar = ax.figure.colorbar(
        sm, ax=ax, shrink=0.64, pad=0.10, label="P(Virginica)"
    )
    cbar.ax.tick_params(labelsize=9)
    cbar.outline.set_linewidth(0.8)

    label_3d(ax)
    ax.set_title("3D probability probes", pad=12)
    style_legend(ax, "upper left")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    W, b = state
    labels = (grid @ W + b).argmax(axis=1).reshape(shape)

    xx, yy = np.meshgrid(
        np.linspace(GRID_X[0], GRID_X[1], shape[1]),
        np.linspace(GRID_Y[0], GRID_Y[1], shape[0])
    )
    plot_regions(ax, xx, yy, labels, X, y)
