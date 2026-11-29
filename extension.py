from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import apply_style, make_grid, draw_frame, POINT_COLORS

ROOT = Path(__file__).resolve().parent
STAGE_NAMES = ["Initial", "Best", "Final"]


def main():
    apply_style()

    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X[train])

    xx, yy, grid = make_grid()
    grid = scaler.transform(grid)

    with np.load(ROOT / "data/learning_states.npz") as states:
        weights, biases = states["weights"], states["biases"]

    history = np.genfromtxt(ROOT / "data/learning_history.csv",
                            delimiter=",", names=True)
    val_curve = history["val_accuracy"]
    if val_curve.size == 0:
        raise ValueError("learning_history.csv contains no rows")

    # 首次达到最高验证准确率的状态；使用行索引取权重，不假设 epoch 连续
    best_idx = int(np.argmax(val_curve))
    indices = [0, best_idx, val_curve.size - 1]
    stages = [
        (idx, name, int(history["epoch"][idx]), val_curve[idx])
        for idx, name in zip(indices, STAGE_NAMES)
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6), layout="constrained")

    # 三个状态的决策区域
    for i, (ax, (idx, name, epoch, acc)) in enumerate(zip(axes.flat[:3], stages)):
        draw_frame(ax, (weights[idx], biases[idx]), grid, xx.shape, X, y)
        ax.set_title(f"{name} (epoch {epoch})")
        if i > 0 and ax.legend_ is not None:
            ax.legend_.remove()

    # 学习曲线
    ax = axes.flat[3]
    ax.plot(history["epoch"], history["train_accuracy"],
            color=POINT_COLORS[0], linewidth=2.2, label="Train")
    ax.plot(history["epoch"], history["val_accuracy"],
            color=POINT_COLORS[1], linewidth=2.2, label="Validation")

    for _, _, epoch, acc in stages:
        ax.axvline(epoch, color="#9AA4AF", linestyle="--", linewidth=1, alpha=0.5)
        ax.scatter(epoch, acc, color="#1F2937", s=46, zorder=4)

    # 标注位置按 epoch 跨度计算，避免固定偏移量在小跨度时越界
    span = float(history["epoch"][-1] - history["epoch"][0])
    best_epoch, best_acc = stages[1][2], stages[1][3]
    final_epoch, final_acc = stages[2][2], stages[2][3]
    ax.annotate(
        f"Best {best_acc:.1%} (epoch {best_epoch})",
        xy=(best_epoch, best_acc),
        xytext=(best_epoch - 0.18 * span, min(1.0, best_acc + 0.08)),
        arrowprops=dict(arrowstyle="->", color="#475569", linewidth=0.9),
        fontsize=9, color="#334155"
    )
    ax.annotate(
        f"Final {final_acc:.1%} (epoch {final_epoch})",
        xy=(final_epoch, final_acc),
        xytext=(final_epoch - 0.35 * span, final_acc - 0.13),
        arrowprops=dict(arrowstyle="->", color="#475569", linewidth=0.9),
        fontsize=9, color="#334155"
    )

    lower = min(0.2, float(np.min(np.r_[history["train_accuracy"], val_curve])) - 0.05)
    ax.set(xlabel="Epoch", ylabel="Accuracy", ylim=(lower, 1.03),
           title="Accuracy across epochs")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)

    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    fig.savefig(out_dir / "learning_replay.png", dpi=180,
                bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("SAVED learning_replay")

    # 重新计算三个状态的训练/验证准确率
    X_scaled = scaler.transform(X)
    for idx, _, epoch, _ in stages:
        pred = (X_scaled @ weights[idx] + biases[idx]).argmax(axis=1)
        train_acc = (pred[train] == y[train]).mean()
        val_acc = (pred[val] == y[val]).mean()
        print(epoch, train_acc, val_acc)


if __name__ == "__main__":
    main()
