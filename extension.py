from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# 样式由 tasks.py 统一定义，保证与核心六图风格一致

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

val_curve = history["val_accuracy"]
best_idx = int(np.argmax(val_curve))  # 首次达到最高验证准确率

initial_epoch = int(history["epoch"][0])
best_epoch = int(history["epoch"][best_idx])
final_epoch = int(history["epoch"][-1])

epochs = [initial_epoch, best_epoch, final_epoch]
stage_names = ["Initial", "Best", "Final"]
stage_acc = [val_curve[0], val_curve[best_idx], val_curve[-1]]
best_acc, final_acc = stage_acc[1], stage_acc[2]

fig, axes = plt.subplots(
    2, 2,
    figsize=(12.5, 8.6),
    layout="constrained"
)


# ==================== 6. 绘制决策区域 ====================

for i, (ax, e) in enumerate(zip(axes.flat[:3], epochs)):
    state = (weights[e], biases[e])

    draw_frame(
        ax,
        state,
        grid,
        xx.shape,
        X,
        y
    )

    ax.set_title(f"{stage_names[i]} (epoch {e})")

    # 只保留第一张的图例，后两张删除重复图例
    if i > 0 and ax.legend_ is not None:
        ax.legend_.remove()


# ==================== 7. 绘制准确率变化 ====================

ax = axes.flat[3]

ax.plot(
    history["epoch"],
    history["train_accuracy"],
    color="#2B6CB0",
    linewidth=2.2,
    label="Train"
)

ax.plot(
    history["epoch"],
    history["val_accuracy"],
    color="#C97A10",
    linewidth=2.2,
    label="Validation"
)

# 标记选中的训练阶段
for e, acc in zip(epochs, stage_acc):
    ax.axvline(e, color="#9AA4AF", linestyle="--", linewidth=1, alpha=0.5)
    ax.scatter(e, acc, color="#1F2937", s=46, zorder=4)

# 标注最高与最终验证准确率：最终轮数更高但验证表现更差
ax.annotate(
    f"Best {best_acc:.1%} (epoch {best_epoch})",
    xy=(best_epoch, best_acc),
    xytext=(best_epoch - 55, best_acc + 0.05),
    arrowprops=dict(arrowstyle="->", color="#475569", linewidth=0.9),
    fontsize=9,
    color="#334155"
)
ax.annotate(
    f"Final {final_acc:.1%} (epoch {final_epoch})",
    xy=(final_epoch, final_acc),
    xytext=(final_epoch - 105, final_acc - 0.13),
    arrowprops=dict(arrowstyle="->", color="#475569", linewidth=0.9),
    fontsize=9,
    color="#334155"
)

ax.set(
    xlabel="Epoch",
    ylabel="Accuracy",
    ylim=(0.2, 1.03),
    title="Accuracy across epochs"
)

ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.25)

# 去掉上、右边框，看起来更简洁
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(frameon=False)


# ==================== 8. 保存实验结果 ====================

Path("outputs").mkdir(exist_ok=True)

fig.savefig(
    "outputs/learning_replay.png",
    dpi=180,
    bbox_inches="tight",
    pad_inches=0.12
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