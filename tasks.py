"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
from matplotlib.colors import ListedColormap

# 显示名称：首字母大写，更适合作业图
NAMES = ["Setosa", "Versicolor", "Virginica"]

# 点的颜色：稍微鲜明一些
POINT_COLORS = ["#3A7FB7", "#D89C12", "#2A9D74"]

# 背景填充颜色：更浅，视觉更柔和
FILL_COLORS = ["#D9E7F2", "#EFE1BA", "#D8EBE2"]

REGION_CMAP = ListedColormap(FILL_COLORS)

def style_2d(ax):
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.18)

    for spine in ax.spines.values():
        spine.set_color("#B8C2CC")
        spine.set_linewidth(0.9)


def style_3d(ax):
    # 统一三维视角
    ax.view_init(elev=24, azim=-58)

    # 三个坐标面的底色更柔和
    ax.xaxis.pane.set_facecolor((0.96, 0.97, 0.99, 1.0))
    ax.yaxis.pane.set_facecolor((0.96, 0.97, 0.99, 1.0))
    ax.zaxis.pane.set_facecolor((0.98, 0.98, 0.98, 1.0))

    ax.grid(True)
# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # 1. 背景分类区域：颜色更浅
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
        linewidths=1.2,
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
            linewidths=0.9,
            s=52,
            alpha=0.95,
            label=name
        )

    # 4. 坐标轴与标题
    ax.set(
        xlabel="Petal length (cm)",
        ylabel="Petal width (cm)",
        title="Predicted regions and observed flowers",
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
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    axes = np.asarray(axes).ravel()
    levels = np.linspace(0, 1, 11)

    mappable = None

    for k, ax in enumerate(axes):
        mappable = ax.contourf(
            xx, yy,
            probabilities[..., k],
            levels=levels,
            cmap="viridis",
            vmin=0,
            vmax=1
        )

        # 加一些等高线，让层次更清晰
        ax.contour(
            xx, yy,
            probabilities[..., k],
            levels=[0.25, 0.5, 0.75],
            colors="white",
            linewidths=0.8,
            alpha=0.9
        )

        ax.set(
            xlabel="Petal length (cm)",
            ylabel="Petal width (cm)",
            title=str(class_names[k]).title(),
            xlim=(xx.min(), xx.max()),
            ylim=(yy.min(), yy.max())
        )

        style_2d(ax)

    # 共享 colorbar，布局更干净
    cbar = axes[0].figure.colorbar(
        mappable,
        ax=axes.tolist(),
        shrink=0.92,
        pad=0.02,
        ticks=[0, 0.25, 0.5, 0.75, 1.0]
    )
    cbar.set_label("Probability")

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
            linewidths=0.7,
            s=48,
            alpha=0.95,
            label=NAMES[k]
        )

    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min(), X[:, 0].max(), 45),
        np.linspace(X[:, 1].min(), X[:, 1].max(), 45)
    )

    zz = -(w2 * xx + w3 * yy + b) / w4

    lo = X[:, 2].min()
    hi = X[:, 2].max()

    zz = np.where((zz >= lo) & (zz <= hi), zz, np.nan)

    ax.plot_surface(
        xx, yy, zz,
        color="#94A3B8",
        alpha=0.35,
        linewidth=0,
        antialiased=True,
        shade=False
    )

    ax.set(
        xlim=(X[:, 0].min(), X[:, 0].max()),
        ylim=(X[:, 1].min(), X[:, 1].max()),
        zlim=(lo, hi),
        title="Decision plane: P(Virginica) = 0.5"
    )

    label_3d(ax)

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

    im = ax.scatter(
        *probes.T,
        c=q,
        cmap="coolwarm",
        vmin=0,
        vmax=1,
        s=13,
        alpha=0.22,
        depthshade=False
    )

    # 真实样本点：白心黑边，和探针区分更明显
    ax.scatter(
        *X.T,
        facecolors="white",
        edgecolors="black",
        s=34,
        linewidths=0.7,
        alpha=0.95,
        label="Observed flowers"
    )

    cbar = ax.figure.colorbar(
        im,
        ax=ax,
        shrink=0.68,
        pad=0.12,
        label="P(Virginica)"
    )

    label_3d(ax)
    ax.set_title("3D probability probes")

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