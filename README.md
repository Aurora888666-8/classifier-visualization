# 分类器可视化

本项目基于 Iris 数据集，使用 NumPy、Matplotlib 与 scikit-learn 对分类器的预测行为进行可视化分析：在二维特征空间比较决策区域与类别概率，在三维空间解释二分类模型的决策平面与概率分布，并回放不同训练阶段的参数变化。

![项目整体流程图](workflow.png)

## 项目结构

| 文件 / 目录 | 说明 |
| --- | --- |
| `main.py` | 数据划分与标准化、模型训练，并调用 `tasks.py` 生成六张核心图 |
| `tasks.py` | 四个绘图函数及公共绘图样式 |
| `extension.py` | 读取保存的模型状态与训练历史，生成学习过程回放图 |
| `data/` | `learning_states.npz`、`learning_history.csv` |
| `outputs/` | 生成的七张 PNG 图片 |
| `task-sources/` | 原始任务说明 PDF |
| `requirements.txt` | 依赖列表 |

## 环境与运行

在项目根目录下执行：

```bash
python -m pip install -r requirements.txt
python main.py
```

初始状态下 `tasks.py` 中的四个绘图函数尚未实现，程序会报告六处未完成的绘图调用（任务一的两个函数分别被两个分类器调用），且不生成完整图片。实现后运行：

```bash
python main.py --completed
python extension.py
```

第一条命令生成六张核心图；若有绘图调用仍抛出 `NotImplementedError`，程序会报错退出。第二条命令生成学习过程回放图。运行后请检查坐标轴、颜色与说明文字是否与图一致。

## 数据与实验设置

- Iris 数据集包含 150 个样本、3 个类别、4 个数值特征，由 scikit-learn 直接加载。
- 二维比较使用花瓣长 `x₃` 和花瓣宽 `x₄`（单位：厘米）。`X[:, 0]` 为花瓣长，`X[:, 1]` 为花瓣宽；分层划分为 105 条训练样本与 45 条验证样本。标准化仅在训练集上拟合，再应用于验证集与探针坐标。
- 三维分析选取 Versicolor 与 Virginica 共 100 个非 Setosa 样本，特征为花萼宽 `x₂`、花瓣长 `x₃`、花瓣宽 `x₄`（厘米），模型以原始单位拟合。
- 学习回放使用 `data/learning_states.npz` 与 `data/learning_history.csv`。历史记录共 301 行，对应 epoch 0–300；epoch `e` 的 `weights[e]` 形状为 `(2, 3)`，`biases[e]` 形状为 `(3,)`，输入为按 `[花瓣长, 花瓣宽]` 排列的标准化特征。

## 可视化任务

### 二维决策区域与类别概率

`plot_regions(ax, xx, yy, region, X, y)` 使用 `contourf()` 绘制预测类别区域，并用 `scatter()` 叠加真实样本点。

`plot_probabilities(axes, xx, yy, probabilities, class_names)` 为每个类别绘制一个概率子图，统一使用 0–1 范围并给出颜色条。概率列按模型的类别顺序对应类别名称。

输出：`outputs/logistic_regions.png`、`outputs/logistic_probabilities.png`、`outputs/forest_regions.png`、`outputs/forest_probabilities.png`。逻辑回归与随机森林的验证准确率分别为 91.11%（41/45）和 95.56%（43/45）。

### 三维决策边界

`plot_boundary_3d(ax, model, X, y)` 在三维特征空间中绘制真实样本点，以及 `P(virginica) = 0.5` 对应的决策平面。特征轴依次为花萼宽、花瓣长和花瓣宽。

输出：`outputs/boundary_3d.png`。

### 三维概率分布

`plot_probability_3d(ax, model, X, y)` 构造带颜色的三维探针网格，按 Virginica 概率着色，并保留真实样本点作为参照。二分类模型的 `classes_` 为 `[1, 2]`，依次对应 Versicolor 和 Virginica，读取概率列时遵循这一顺序。

输出：`outputs/probability_3d.png`。

### 学习过程回放

`draw_frame(ax, state, grid, shape, X, y)` 根据保存的模型参数绘制对应 epoch 的决策区域。程序从历史记录中自动选取初始状态（epoch 0）、首次达到最高验证准确率的状态（epoch 125）和最终状态（epoch 300），并结合准确率曲线说明后续训练未必改善验证表现。三个状态的验证准确率分别为 26.67%、95.56% 和 91.11%。

输出：`outputs/learning_replay.png`。

## 原始任务说明

各任务的原始要求及可选扩展示例见 `task-sources/Task-1.pdf` 至 `Task-4.pdf`。
