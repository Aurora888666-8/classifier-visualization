"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
from matplotlib.colors import ListedColormap

NAMES = ["setosa", "versicolor", "virginica"]

COLORS = ["#3B82B6", "#E69F00", "#21966C"]

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # 1. 绘制模型预测的分类区域
    ax.contourf(
        xx, yy, region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        cmap=ListedColormap(COLORS),
        alpha=0.25
    )

    # 2. 绘制真实的鸢尾花样本
    for k, name in enumerate(NAMES):
        mask = y == k

        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            c=COLORS[k],
            edgecolors="black",
            linewidths=0.5,
            s=30,
            label=name
        )

    # 3. 设置坐标轴、标题、范围和图例
    ax.set(
        xlabel="Petal length (cm)",
        ylabel="Petal width (cm)",
        title="Predicted regions and observed flowers",
        xlim=(xx.min(), xx.max()),
        ylim=(yy.min(), yy.max())
    )

    ax.legend(loc="upper left")


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # 1. 所有概率图采用统一的 0~1 概率范围
    levels = np.linspace(0, 1, 11)

    # 2. 分别绘制三个类别
    for k, ax in enumerate(axes):

        im = ax.contourf(
            xx, yy,
            probabilities[..., k],
            levels=levels,
            cmap="viridis",
            vmin=0,
            vmax=1
        )

        # 3. 设置每张子图的坐标轴与标题
        ax.set(
            xlabel="Petal length (cm)",
            ylabel="Petal width (cm)",
            title=str(class_names[k]),
            xlim=(xx.min(), xx.max()),
            ylim=(yy.min(), yy.max())
        )

        # 4. 添加概率颜色条
        ax.figure.colorbar(
            im,
            ax=ax,
            ticks=[0, 0.25, 0.5, 0.75, 1],
            label="Probability"
        )

def label_3d(ax):
    ax.set(
        xlabel="Sepal width (cm)",
        ylabel="Petal length (cm)",
        zlabel="Petal width (cm)"
    )

    ax.view_init(elev=24, azim=-55)

# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # 1. 绘制两种真实花朵样本
    for k in [1, 2]:
        mask = y == k

        ax.scatter(
            *X[mask].T,
            c=COLORS[k],
            edgecolors="black",
            linewidths=0.4,
            s=25,
            label=NAMES[k]
        )

    # 2. 获取逻辑回归的权重和偏置
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    # 3. 创建 x2、x3 的二维坐标网格
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min(), X[:, 0].max(), 40),
        np.linspace(X[:, 1].min(), X[:, 1].max(), 40)
    )

    # 4. 根据决策边界公式计算 x4
    zz = -(w2 * xx + w3 * yy + b) / w4

    # 5. 只显示数据观测范围内的平面
    lo = X[:, 2].min()
    hi = X[:, 2].max()

    zz = np.where(
        (zz >= lo) & (zz <= hi),
        zz,
        np.nan
    )

    # 6. 绘制三维决策平面
    ax.plot_surface(
        xx, yy, zz,
        color="gray",
        alpha=0.35
    )

    # 7. 设置显示范围
    ax.set(
        xlim=(X[:, 0].min(), X[:, 0].max()),
        ylim=(X[:, 1].min(), X[:, 1].max()),
        zlim=(lo, hi),
        title="Decision plane: P(virginica) = 0.5"
    )

    label_3d(ax)
    ax.legend()

# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # 1. 创建三维坐标网格
    x2, x3, x4 = np.meshgrid(
        np.linspace(X[:, 0].min(), X[:, 0].max(), 11),
        np.linspace(X[:, 1].min(), X[:, 1].max(), 15),
        np.linspace(X[:, 2].min(), X[:, 2].max(), 11),
        indexing="ij"
    )

    # 2. 将坐标网格转换为模型输入
    probes = np.column_stack([
        x2.ravel(),
        x3.ravel(),
        x4.ravel()
    ])

    # 3. 找到 virginica 对应的概率列
    k = np.flatnonzero(model.classes_ == 2)[0]

    # 4. 计算每个探针点的预测概率
    q = model.predict_proba(probes)[:, k]

    # 5. 使用不同颜色表示概率
    im = ax.scatter(
        *probes.T,
        c=q,
        cmap="coolwarm",
        vmin=0,
        vmax=1,
        s=10,
        alpha=0.35,
        depthshade=False
    )

    # 6. 使用黑色空心圆标记真实花朵
    ax.scatter(
        *X.T,
        facecolors="none",
        edgecolors="black",
        s=25,
        linewidths=0.6,
        label="Observed flowers"
    )

    # 7. 添加概率颜色条
    ax.figure.colorbar(
        im,
        ax=ax,
        shrink=0.65,
        pad=0.12,
        label="P(virginica)"
    )

    label_3d(ax)
    ax.set_title("3D probability probes")
    ax.legend(loc="upper left")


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