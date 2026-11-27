from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame


# ==================== 1. 加载数据 ====================

iris = load_iris()

X = iris.data[:, 2:4]
y = iris.target


# ==================== 2. 恢复数据划分 ====================

train, val = train_test_split(
    np.arange(len(y)),
    test_size=0.3,
    stratify=y,
    random_state=42
)

scaler = StandardScaler().fit(X[train])


# ==================== 3. 创建探针网格 ====================

xx, yy = np.meshgrid(
    np.linspace(0.6, 7.3, 160),
    np.linspace(-0.1, 2.8, 120)
)

grid = np.c_[xx.ravel(), yy.ravel()]

grid = scaler.transform(grid)


# ==================== 4. 读取训练历史 ====================

with np.load("data/learning_states.npz") as states:
    weights = states["weights"]
    biases = states["biases"]

history = np.genfromtxt(
    "data/learning_history.csv",
    delimiter=",",
    names=True
)


# ==================== 5. 选择训练阶段 ====================

epochs = [0, 15, 300]

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 9),
    layout="constrained"
)


# ==================== 6. 绘制决策区域 ====================

for ax, e in zip(axes.flat[:3], epochs):

    state = (weights[e], biases[e])

    draw_frame(
        ax,
        state,
        grid,
        xx.shape,
        X,
        y
    )

    accuracy = history["val_accuracy"][e]

    ax.set_title(
        f"State {e} | Val: {accuracy:.1%}"
    )


# ==================== 7. 绘制准确率变化 ====================

ax = axes.flat[3]

ax.plot(
    history["epoch"],
    history["train_accuracy"],
    label="Train"
)

ax.plot(
    history["epoch"],
    history["val_accuracy"],
    label="Validation"
)

# 标记选中的三个训练阶段
for e in epochs:
    ax.scatter(
        e,
        history["val_accuracy"][e],
        color="black",
        zorder=3
    )

ax.set(
    xlabel="Epoch",
    ylabel="Accuracy",
    ylim=(0, 1.05),
    title="Accuracy across saved states"
)

ax.legend()

fig.suptitle(
    "Learning replay: decision regions and accuracy"
)


# ==================== 8. 保存实验结果 ====================

Path("outputs").mkdir(exist_ok=True)

fig.savefig(
    "outputs/learning_replay.png",
    dpi=160
)

plt.close(fig)

print("SAVED learning_replay")


# ==================== 9. 验证准确率 ====================

for e in epochs:

    pred = (
        scaler.transform(X)
        @ weights[e]
        + biases[e]
    ).argmax(axis=1)

    train_acc = (
        pred[train] == y[train]
    ).mean()

    val_acc = (
        pred[val] == y[val]
    ).mean()

    print(e, train_acc, val_acc)